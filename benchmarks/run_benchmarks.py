"""Training & anomaly-detection benchmark suite for BioTwin-Lite."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biotwin_lite.datasets import CHANNEL_NAMES, TwinStream, build_twin_dataset
from biotwin_lite.twin_engine import BioTwinEngine, benchmark_detectors


def run_all(save_artifacts: bool = True) -> Dict[str, Any]:
    print("[1/3] Building multi-channel AI Digital Twin telemetry streams...")
    ds = build_twin_dataset(n_train_nominal=42, n_test_per_regime=14, seed=42)
    print(f"      Streams: train={len(ds['train'])}, calib={len(ds['calib'])}, test={len(ds['test'])}")

    print("[2/3] Fitting State-Space VAR Forecaster + Residual Autoencoder + IsolationForest...")
    engine = BioTwinEngine(lags=4, seed=42)
    engine.fit(ds["train"], ds["calib"])

    print("[3/3] Benchmarking detectors across Spike, Drift, & Coupling-Break anomalies...")
    bench = benchmark_detectors(engine, ds["test"])

    results: Dict[str, Any] = {
        "dataset": {
            "train_nominal_streams": len(ds["train"]),
            "calib_nominal_streams": len(ds["calib"]),
            "test_streams": len(ds["test"]),
            "channels": list(CHANNEL_NAMES),
            "calibrated_thresholds": {
                "biotwin": round(engine.score_threshold, 3),
                "isolation_forest": round(engine.iforest_threshold, 3),
                "univariate_ewma_z": round(engine.ewma_threshold, 3),
            },
        },
        "benchmarks": bench,
    }

    if save_artifacts:
        art = ROOT / "artifacts"
        art.mkdir(parents=True, exist_ok=True)
        with (art / "biotwin_engine.pkl").open("wb") as f:
            pickle.dump(engine, f)
        showcase: List[TwinStream] = []
        for reg in ("coupling_break", "drift_degradation", "point_spike", "nominal"):
            showcase.extend([st for st in ds["test"] if st.regime == reg][:2])
        with (art / "showcase_streams.pkl").open("wb") as f:
            pickle.dump(showcase, f)
        (ROOT / "benchmarks" / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved BioTwin-Lite artifacts -> {art}")

    return results


if __name__ == "__main__":
    out = run_all(save_artifacts=True)
    print(json.dumps(out["benchmarks"], indent=2))
