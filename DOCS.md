# BioTwin-Lite — Complete Technical Architecture & Verification Reference

This document details the exact multivariate modeling, anomaly regimes, saved model artifacts, baseline detectors, and statistical calibration backing **BioTwin-Lite** (`03-biotwin-lite`).

---

## 1. Engineering Problem & Digital Twin Concept
Simple univariate alarms (`HR > 100`) miss dangerous **cross-channel coupling breaks**—for example, a patient or athlete whose resting heart rate surges while `activity_load` stays flat, even though every individual vital remains inside global normal bounds.

**BioTwin-Lite** builds a personalized physiological Digital Twin from `6` coupled streams (`heart_rate_bpm`, `skin_temp_c`, `hrv_rmssd_ms`, `respiration_rpm`, `activity_load`, `spo2_pct`), learns normal cross-channel dynamics exclusively from healthy training runs, and detects subtle multivariate divergence in real time.

---

## 2. Transparency Audit: Data Regimes, Saved Engine & Solvers

### Data Provenance (`src/biotwin_lite/datasets.py`)
* Synthesizes `240`-step coupled telemetry streams (`5-min` bins = `20 h`) governed by circadian $\sin/\cos$ oscillations and AR(1) activity workload coupling (`42` nominal training streams, `12` nominal calibration streams, and `56` held-out test streams).
* Injects 3 strictly labeled fault regimes alongside `nominal`: `point_spike` (transient outliers), `drift_degradation` (gradual thermal/autonomic shift), and `coupling_break` (multivariate decoupling while marginal ranges stay normal).

### Saved ML Checkpoints & Algorithms

| Component | Source Module | Saved Artifact on Disk? | Mathematical / Algorithmic Mechanism |
| :--- | :--- | :---: | :--- |
| **State-Space Lag Forecaster** | `src/biotwin_lite/twin_engine.py` | **Yes:** `artifacts/biotwin_engine.pkl` | `sklearn.linear_model.Ridge` predicting expected vector $\hat{x}_t$ from `4` historical causal lags $[x_{t-1} \dots x_{t-4}]$ plus circadian features $[\sin(t), \cos(t)]$. |
| **Residual Bottleneck Autoencoder** | `src/biotwin_lite/twin_engine.py` | **Yes:** inside `biotwin_engine.pkl` | Custom pure-NumPy denoising autoencoder (`ResidualAutoencoder`, `tanh` activations, 4D latent manifold $z_t$, Adam optimizer with cosine LR + Gaussian input corruption $\sigma=0.05$). |
| **Multivariate Anomaly Scoring** | `src/biotwin_lite/twin_engine.py` | **Yes:** thresholds in `results.json` & `.pkl` | Combines Mahalanobis-normalized forecast residual + latent AE reconstruction error; calibrated quantile threshold `3.11` (`nominal FPR 3.32%`). |
| **Comparison Baselines** | `src/biotwin_lite/twin_engine.py` | Inside `biotwin_engine.pkl` | **Isolation Forest** (`sklearn.ensemble.IsolationForest`, threshold `0.521`) & **Univariate EWMA Z-Score** (threshold `2.873`). |
| **Time-Series Decomposition & Report** | `twin_engine.py`, `report.py` | On-demand via `/api/report` | Additive Seasonal-Trend-Residual decomposition + per-channel residual `z` attribution + Markdown diagnostic exporter. |

---

## 3. Exact Quantitative Benchmarks (`benchmarks/results.json`)

Held-out **56-stream evaluation**:
* **Overall Performance:**
  * **BioTwin Forecaster + AE:** ROC-AUC **`0.9884`** · PR-AUC `0.9273` · F1 **`0.9179`** · Nominal FPR `3.32%`
  * **Univariate EWMA Z-Score:** ROC-AUC `0.9774` · PR-AUC `0.9438` · F1 `0.8556` · Nominal FPR `1.57%`
  * **Isolation Forest:** ROC-AUC `0.9707` · PR-AUC `0.9130` · F1 `0.7925` · Nominal FPR `1.76%`
* **ROC-AUC by Fault Type:** `point_spike` (`0.9983`), `drift_degradation` (**`0.9924`** vs. `0.9723` IForest / `0.9783` EWMA-Z), `coupling_break` (**`0.9952`** vs. `0.9674` IForest / `0.9733` EWMA-Z).

---

## 4. Independent Verification
1. Re-train twin engine & regenerate benchmarks: `python benchmarks/run_benchmarks.py`
2. Run unit & live HTTP server tests: `python -m unittest discover -s tests -v`
3. Launch 3D Digital Twin Studio (`Port 8003`): `$env:PYTHONPATH="src"; python -m biotwin_lite.server`
