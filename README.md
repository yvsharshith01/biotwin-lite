# BioTwin-Lite — AI Digital Twin for Wearable Telemetry & Anomaly Detection

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Digital Twin](https://img.shields.io/badge/Architecture-VAR%20%2B%20Residual%20AE-10B981?style=flat-square)](src/biotwin_lite/twin_engine.py)
[![3D Hologram](https://img.shields.io/badge/UI-Three.js%203D%20Twin%20Hologram-0EA5E9?style=flat-square)](frontend/index.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=flat-square)](LICENSE)

> **Full Technical Manual:** See [DOCS.md](DOCS.md) for regime definitions, VAR/Ridge + Autoencoder equations, saved model checkpoints, and verification commands.

**BioTwin-Lite** is an AI Digital Twin platform for 6-channel coupled physiological & wearable telemetry (`heart_rate_bpm`, `skin_temp_c`, `hrv_rmssd_ms`, `respiration_rpm`, `activity_load`, `spo2_pct`). It learns healthy cross-channel dynamics using a **State-Space Lag Forecaster (VAR/Ridge)** paired with a **Denoising Bottleneck Residual Autoencoder**, computes **Mahalanobis + latent manifold anomaly scores**, runs **Seasonal-Trend-Residual decomposition**, and renders a **Three.js 3D Digital Twin Hologram** with instant Markdown diagnostic reports.

---

## Headline Benchmarks (`56` Held-Out Test Streams)

Evaluated across `42` nominal train / `12` nominal calibration / `56` held-out test streams spanning `nominal`, `point_spike`, `drift_degradation`, and `coupling_break`:

| Detector | Overall ROC-AUC | PR-AUC | F1 @ Calibrated Cutoff | Nominal FPR |
| :--- | :---: | :---: | :---: | :---: |
| **BioTwin Forecaster + AE (Ours)** | **0.9884** | 0.9273 | **0.9179** | 3.32% |
| **Univariate EWMA Z-Score** | 0.9774 | **0.9438** | 0.8556 | 1.57% |
| **Isolation Forest** | 0.9707 | 0.9130 | 0.7925 | 1.76% |

### ROC-AUC by Anomaly Regime

| Anomaly Regime | BioTwin Forecaster + AE | Isolation Forest | Univariate EWMA Z-Score |
| :--- | :---: | :---: | :---: |
| **`point_spike`** | **0.9983** | 0.9953 | 1.0000 |
| **`drift_degradation`** | **0.9924** | 0.9723 | 0.9783 |
| **`coupling_break`** | **0.9952** | 0.9674 | 0.9733 |

---

## System Architecture

```mermaid
flowchart LR
    A["6-Channel Wearable Stream (240 Steps)<br/>HR · Skin Temp · HRV · Resp · Activity · SpO₂"] --> B["Standardized Lag Matrix +<br/>Circadian Phase [sin(t), cos(t)]"]
    B --> C["State-Space VAR/Ridge Forecaster<br/>Expected Twin Trajectory x̂_t"]
    B --> D["Residual Bottleneck Autoencoder<br/>4D Latent Manifold z_t"]
    C & D --> E["Mahalanobis + AE Composite Score<br/>& Health Index (Cutoff: 3.11)"]
    E --> F["Seasonal-Trend-Residual Decomposition<br/>& Per-Channel z-Attribution"]
    E & F --> G["Starlette API (Port 8003)<br/>Three.js 3D Hologram + .MD Report"]
```

---

## Interactive 3D Digital Twin Dashboard

- **3D AI Digital Twin Hologram ([frontend/index.html](frontend/index.html)):** Inner emerald wireframe core (AI Twin expected state) nested inside an outer morphing physical shell that expands and shifts color on cross-channel divergence, paired with a 3D autoencoder latent trajectory.
- **Observed vs. Twin Expected & Decomposition Views:** Scrub/play through all 6 physiological channels, inject `Nominal`, `Coupling Break`, `Drift`, or `Spike` regimes, and inspect per-channel residual `z`-score attributions.
- **On-Spot Diagnostic Reports (`/api/report`, `/api/report/download`):** Instant 6-channel quantitative summary table (Observed vs. Twin Expected, Residual `z`, 1h Trend $\Delta$, Status Flags) with Markdown copy & download.

---

## Repository Structure

```text
biotwin-lite/
├── artifacts/
│   ├── biotwin_engine.pkl       # Trained VAR/Ridge + Residual Autoencoder engine
│   └── showcase_streams.pkl     # Precomputed test streams across anomaly regimes
├── benchmarks/
│   ├── results.json             # Overall and per-regime ROC-AUC/PR-AUC/F1 benchmarks
│   └── run_benchmarks.py        # Reproducible training & detector comparison runner
├── frontend/                    # Custom HTML, CSS & Three.js 3D Digital Twin UI
├── src/biotwin_lite/
│   ├── datasets.py              # 6-channel circadian telemetry & regime generator
│   ├── twin_engine.py           # VAR/Ridge forecaster, Residual AE & Mahalanobis scorer
│   ├── report.py                # Diagnostic report builder & Markdown exporter
│   └── server.py                # Starlette API & dashboard server (Port 8003)
├── tests/
│   └── test_biotwin_lite.py     # Engine, benchmark & live server tests
├── DOCS.md                      # Complete mathematical & verification manual
├── LICENSE
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train Digital Twin Forecaster + Residual Autoencoder & run benchmarks
python benchmarks/run_benchmarks.py

# 3. Run unit and live-server integration tests
python -m unittest discover -s tests -v

# 4. Launch the 3D Digital Twin Dashboard
# Linux/macOS:
PYTHONPATH=src python -m biotwin_lite.server
# Windows PowerShell:
$env:PYTHONPATH="src"; python -m biotwin_lite.server
# Open http://127.0.0.1:8003
```

---

## Author

Built by **YVS Harshith** — Biomedical Telemetry, Digital Twins & Time-Series Anomaly Detection.
