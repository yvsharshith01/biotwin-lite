"""BioTwin-Lite AI Digital Twin Engine: State-Space Forecasting, Residual Autoencoder,
Multivariate Anomaly Detection, Decomposition, and Channel Attribution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from biotwin_lite.datasets import CHANNEL_NAMES, N_CHANNELS, TwinStream


def _build_lag_features(values: np.ndarray, lags: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """Construct causal lag predictors [x_{t-1..t-lags}, sin(t), cos(t)] -> x_t."""
    t_len, d = values.shape
    rows_x = []
    rows_y = []
    for t in range(lags, t_len):
        lag_vec = values[t - lags : t][::-1].reshape(-1)
        circ = np.array([np.sin(2 * np.pi * t / 144.0), np.cos(2 * np.pi * t / 144.0)], dtype=np.float32)
        rows_x.append(np.concatenate([lag_vec, circ]))
        rows_y.append(values[t])
    return np.vstack(rows_x), np.vstack(rows_y)


class ResidualAutoencoder:
    """Compact symmetric bottleneck autoencoder trained on Twin residuals & state."""

    def __init__(self, in_dim: int, latent_dim: int = 4, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        h_dim = max(latent_dim * 2, 10)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / in_dim), (h_dim, in_dim)).astype(np.float32)
        self.b1 = np.zeros(h_dim, dtype=np.float32)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / h_dim), (latent_dim, h_dim)).astype(np.float32)
        self.b2 = np.zeros(latent_dim, dtype=np.float32)
        self.W3 = rng.normal(0.0, np.sqrt(2.0 / latent_dim), (h_dim, latent_dim)).astype(np.float32)
        self.b3 = np.zeros(h_dim, dtype=np.float32)
        self.W4 = rng.normal(0.0, np.sqrt(2.0 / h_dim), (in_dim, h_dim)).astype(np.float32)
        self.b4 = np.zeros(in_dim, dtype=np.float32)

    def fit(self, x: np.ndarray, epochs: int = 45, batch_size: int = 128, lr: float = 4e-3, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3, self.W4, self.b4]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        n = x.shape[0]
        step = 0

        for ep in range(epochs):
            perm = rng.permutation(n)
            cur_lr = max(float(lr * 0.5 * (1.0 + np.cos(np.pi * ep / max(epochs, 1)))), 2e-4)
            for s in range(0, n, batch_size):
                xb = x[perm[s : s + batch_size]]
                # Small denoising Gaussian corruption improves manifold learning
                x_in = xb + rng.normal(0.0, 0.05, xb.shape).astype(np.float32)
                bs = float(len(xb))

                a1_pre = x_in @ self.W1.T + self.b1
                a1 = np.tanh(a1_pre)
                z = a1 @ self.W2.T + self.b2
                a3 = np.tanh(z @ self.W3.T + self.b3)
                x_hat = a3 @ self.W4.T + self.b4

                diff = (x_hat - xb) * (2.0 / (bs * xb.shape[1]))
                dW4 = diff.T @ a3 + 1e-4 * self.W4
                db4 = diff.sum(axis=0)
                da3 = diff @ self.W4

                da3_pre = da3 * (1.0 - a3 ** 2)
                dW3 = da3_pre.T @ z + 1e-4 * self.W3
                db3 = da3_pre.sum(axis=0)
                dz = da3_pre @ self.W3

                dW2 = dz.T @ a1 + 1e-4 * self.W2
                db2 = dz.sum(axis=0)
                da1 = dz @ self.W2

                da1_pre = da1 * (1.0 - a1 ** 2)
                dW1 = da1_pre.T @ x_in + 1e-4 * self.W1
                db1 = da1_pre.sum(axis=0)

                grads = [dW1, db1, dW2, db2, dW3, db3, dW4, db4]
                step += 1
                bc1, bc2 = 1.0 - 0.9 ** step, 1.0 - 0.999 ** step
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * (g * g)
                    p -= cur_lr * (m[i] / bc1) / (np.sqrt(v[i] / bc2) + 1e-8)

    def reconstruct_and_latent(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        a1 = np.tanh(x @ self.W1.T + self.b1)
        z = a1 @ self.W2.T + self.b2
        a3 = np.tanh(z @ self.W3.T + self.b3)
        return (a3 @ self.W4.T + self.b4).astype(np.float32), z.astype(np.float32)


@dataclass
class TwinInferenceResult:
    """Per-timestep Digital Twin forecasts, anomaly scores, latent state, & attributions."""

    predicted_values: np.ndarray    # (T, 6) expected values
    channel_z_errors: np.ndarray    # (T, 6) standardized residual per channel
    anomaly_score: np.ndarray       # (T,) BioTwin composite score
    iforest_score: np.ndarray       # (T,) IsolationForest score
    ewma_z_score: np.ndarray        # (T,) Univariate rolling EWMA score
    latent_3d: np.ndarray           # (T, 3) latent manifold coords for 3D visualizer
    threshold: float
    health_index: float             # 0..100 overall stream health


class BioTwinEngine:
    """Multivariate Digital Twin combining VAR Forecaster + Residual Autoencoder."""

    def __init__(self, lags: int = 4, seed: int = 42) -> None:
        self.lags = lags
        self.seed = seed
        self.scaler = StandardScaler()
        self.forecaster = Ridge(alpha=2.0)
        self.ae = ResidualAutoencoder(in_dim=2 * N_CHANNELS, latent_dim=4, seed=seed)
        self.iforest = IsolationForest(n_estimators=120, contamination=0.03, random_state=seed)

        self.res_mean = np.zeros(N_CHANNELS, dtype=np.float32)
        self.res_std = np.ones(N_CHANNELS, dtype=np.float32)
        self.cov_inv = np.eye(N_CHANNELS, dtype=np.float32)
        self.score_threshold: float = 3.2
        self.iforest_threshold: float = 0.52
        self.ewma_threshold: float = 2.8

    def fit(self, train_streams: List[TwinStream], calib_streams: List[TwinStream]) -> None:
        all_vals = np.vstack([s.values for s in train_streams])
        self.scaler.fit(all_vals)

        x_lags, y_targets = [], []
        for s in train_streams:
            z_vals = self.scaler.transform(s.values).astype(np.float32)
            xl, yt = _build_lag_features(z_vals, lags=self.lags)
            x_lags.append(xl)
            y_targets.append(yt)
        x_tr = np.vstack(x_lags)
        y_tr = np.vstack(y_targets)

        self.forecaster.fit(x_tr, y_tr)
        y_hat = self.forecaster.predict(x_tr)
        res = (y_tr - y_hat).astype(np.float32)
        self.res_mean = np.mean(res, axis=0)
        self.res_std = np.maximum(np.std(res, axis=0), 0.08)

        cov = np.cov((res - self.res_mean).T) + 0.05 * np.eye(N_CHANNELS)
        self.cov_inv = np.linalg.inv(cov).astype(np.float32)

        # Train Bottleneck Autoencoder on [instant_state_z, forecast_residual_z]
        ae_in = np.hstack([y_tr, (res - self.res_mean) / self.res_std]).astype(np.float32)
        self.ae.fit(ae_in, epochs=40, batch_size=256, lr=4e-3, seed=self.seed)

        # Fit IsolationForest baseline on [z_t, delta_z_t]
        deltas = np.diff(all_vals, axis=0, prepend=all_vals[:1])
        self.iforest.fit(np.hstack([self.scaler.transform(all_vals), self.scaler.transform(all_vals + deltas) - self.scaler.transform(all_vals)]))

        # Calibrate thresholds on held-out nominal calibration streams (98th percentile)
        cal_twin_scores, cal_if_scores, cal_ewma_scores = [], [], []
        for cs in calib_streams:
            inf = self.infer_stream(cs.values)
            cal_twin_scores.append(inf.anomaly_score)
            cal_if_scores.append(inf.iforest_score)
            cal_ewma_scores.append(inf.ewma_z_score)

        self.score_threshold = float(np.quantile(np.concatenate(cal_twin_scores), 0.985))
        self.iforest_threshold = float(np.quantile(np.concatenate(cal_if_scores), 0.985))
        self.ewma_threshold = float(np.quantile(np.concatenate(cal_ewma_scores), 0.985))

    def infer_stream(self, values: np.ndarray) -> TwinInferenceResult:
        t_len, d = values.shape
        z_vals = self.scaler.transform(values).astype(np.float32)
        xl, yt = _build_lag_features(z_vals, lags=self.lags)

        # Predict 1-step state in standardized space and invert to physical units
        y_hat_z = np.copy(z_vals)
        y_hat_z[self.lags :] = self.forecaster.predict(xl)
        pred_phys = self.scaler.inverse_transform(y_hat_z).astype(np.float32)

        res = np.zeros_like(z_vals)
        res[self.lags :] = yt - y_hat_z[self.lags :]
        res_z = (res - self.res_mean) / self.res_std

        # Mahalanobis distance on cross-channel forecast residual
        mahal = np.sqrt(np.maximum(np.einsum("ti,ij,tj->t", res, self.cov_inv, res), 0.0))

        # Autoencoder reconstruction error on [state, residual]
        ae_in = np.hstack([z_vals, res_z]).astype(np.float32)
        ae_rec, latent = self.ae.reconstruct_and_latent(ae_in)
        ae_err = np.sqrt(np.mean((ae_in - ae_rec) ** 2, axis=1))

        # Composite Digital Twin score (blends Mahalanobis residual + AE manifold error)
        raw_score = 0.55 * mahal + 2.2 * ae_err
        # Short 3-step EWMA smoothing suppresses single-sample white noise without hiding spikes
        twin_score = np.copy(raw_score)
        for i in range(1, t_len):
            twin_score[i] = 0.65 * raw_score[i] + 0.35 * twin_score[i - 1]

        # Baseline 1: Isolation Forest anomaly score
        deltas = np.diff(z_vals, axis=0, prepend=z_vals[:1])
        if_in = np.hstack([z_vals, deltas])
        if_score = (-self.iforest.decision_function(if_in) + 0.5).astype(np.float32)

        # Baseline 2: Univariate Rolling EWMA max |z| across channels
        ewma_z = np.max(np.abs(z_vals), axis=1).astype(np.float32)

        # Health index (100 when nominal, drops smoothly as anomaly fraction & peak rise)
        exceed = np.maximum(0.0, twin_score - 0.85 * self.score_threshold)
        health = float(np.clip(100.0 - 22.0 * np.mean(exceed) - 4.5 * np.max(exceed), 12.0, 99.8))

        return TwinInferenceResult(
            predicted_values=pred_phys,
            channel_z_errors=res_z.astype(np.float32),
            anomaly_score=twin_score.astype(np.float32),
            iforest_score=if_score,
            ewma_z_score=ewma_z,
            latent_3d=latent[:, :3],
            threshold=round(self.score_threshold, 3),
            health_index=round(health, 1),
        )


def decompose_channel(series: np.ndarray, window: int = 25) -> Dict[str, List[float]]:
    """Seasonal-Trend-Residual time-series decomposition via centered moving average."""
    x = series.astype(np.float64)
    n = len(x)
    pad = window // 2
    x_pad = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(window) / float(window)
    trend = np.convolve(x_pad, kernel, mode="valid")[:n]
    detrended = x - trend
    # Diurnal circadian harmonic fit (period=144 samples)
    t = np.arange(n, dtype=np.float64)
    a = np.column_stack([np.sin(2 * np.pi * t / 144.0), np.cos(2 * np.pi * t / 144.0), np.ones(n)])
    coef, _, _, _ = np.linalg.lstsq(a, detrended, rcond=None)
    seasonal = a @ coef
    resid = detrended - seasonal
    return {
        "trend": np.round(trend, 3).tolist(),
        "seasonal": np.round(seasonal, 3).tolist(),
        "residual": np.round(resid, 3).tolist(),
    }


def benchmark_detectors(engine: BioTwinEngine, test_streams: List[TwinStream]) -> Dict[str, Any]:
    """Benchmark BioTwin vs IsolationForest vs Univariate Z-Score across all anomaly regimes."""
    y_all = []
    s_twin, s_if, s_ewma = [], [], []
    per_regime: Dict[str, Dict[str, float]] = {}

    for reg in ("point_spike", "drift_degradation", "coupling_break"):
        subset = [st for st in test_streams if st.regime in ("nominal", reg)]
        yr = np.concatenate([st.anomaly_mask for st in subset])
        st_twin = np.concatenate([engine.infer_stream(st.values).anomaly_score for st in subset])
        st_if = np.concatenate([engine.infer_stream(st.values).iforest_score for st in subset])
        st_ewma = np.concatenate([engine.infer_stream(st.values).ewma_z_score for st in subset])
        per_regime[reg] = {
            "biotwin_roc_auc": round(float(roc_auc_score(yr, st_twin)), 4),
            "iforest_roc_auc": round(float(roc_auc_score(yr, st_if)), 4),
            "univariate_z_roc_auc": round(float(roc_auc_score(yr, st_ewma)), 4),
        }

    for st in test_streams:
        inf = engine.infer_stream(st.values)
        y_all.append(st.anomaly_mask)
        s_twin.append(inf.anomaly_score)
        s_if.append(inf.iforest_score)
        s_ewma.append(inf.ewma_z_score)

    y_flat = np.concatenate(y_all)
    t_flat = np.concatenate(s_twin)
    i_flat = np.concatenate(s_if)
    e_flat = np.concatenate(s_ewma)

    def _eval_model(scores: np.ndarray, thresh: float) -> Dict[str, float]:
        pred = (scores >= thresh).astype(np.int64)
        nom_mask = y_flat == 0
        fpr = float(np.mean(pred[nom_mask]))
        return {
            "roc_auc": round(float(roc_auc_score(y_flat, scores)), 4),
            "pr_auc": round(float(average_precision_score(y_flat, scores)), 4),
            "f1_at_cal_thresh": round(float(f1_score(y_flat, pred)), 4),
            "false_positive_rate_pct": round(fpr * 100.0, 2),
        }

    return {
        "overall": {
            "biotwin_forecaster_ae": _eval_model(t_flat, engine.score_threshold),
            "isolation_forest": _eval_model(i_flat, engine.iforest_threshold),
            "univariate_ewma_z": _eval_model(e_flat, engine.ewma_threshold),
        },
        "by_anomaly_regime": per_regime,
    }
