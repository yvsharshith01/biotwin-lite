"""Multi-channel physiological/wearable time-series dataset for BioTwin-Lite.

Models 6 coupled telemetry channels over 240 continuous time steps (5-min bins = 20h):
  0: heart_rate_bpm   (coupled to circadian phase + activity_load)
  1: skin_temp_c      (circadian thermal rhythm + activity lag)
  2: hrv_rmssd_ms     (inversely coupled to heart_rate & stress)
  3: respiration_rpm  (coupled to activity_load + metabolic demand)
  4: activity_load    (0..100 normalized movement/workload driver)
  5: spo2_pct         (oxygen saturation stability)

Injects realistic anomaly regimes for rigorous evaluation:
  - nominal: Clean physiological/sensor coupling
  - point_spike: Transient multi-channel or single-channel spikes
  - drift_degradation: Progressive thermal/autonomic drift (illness/sensor drift)
  - coupling_break: Cross-channel correlation breakdown (e.g., resting HR surge
    while activity_load stays flat -> caught by multivariate Digital Twin, missed
    by simple univariate thresholds)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

CHANNEL_NAMES: Tuple[str, ...] = (
    "heart_rate_bpm",
    "skin_temp_c",
    "hrv_rmssd_ms",
    "respiration_rpm",
    "activity_load",
    "spo2_pct",
)

CHANNEL_UNITS: Dict[str, str] = {
    "heart_rate_bpm": "bpm",
    "skin_temp_c": "°C",
    "hrv_rmssd_ms": "ms",
    "respiration_rpm": "/min",
    "activity_load": "idx",
    "spo2_pct": "%",
}

CHANNEL_RANGES: Dict[str, Tuple[float, float]] = {
    "heart_rate_bpm": (54.0, 118.0),
    "skin_temp_c": (36.1, 37.6),
    "hrv_rmssd_ms": (22.0, 75.0),
    "respiration_rpm": (12.0, 24.0),
    "activity_load": (0.0, 85.0),
    "spo2_pct": (95.0, 100.0),
}

SEQ_LEN: int = 240
N_CHANNELS: int = len(CHANNEL_NAMES)


@dataclass
class TwinStream:
    """Single multi-channel Digital Twin telemetry stream."""

    stream_id: str
    regime: str                  # "nominal", "point_spike", "drift_degradation", "coupling_break"
    values: np.ndarray           # (T, 6) float32
    anomaly_mask: np.ndarray     # (T,) int64 (0=nominal, 1=anomaly)
    anomaly_start: Optional[int]
    anomaly_end: Optional[int]


def generate_twin_stream(
    stream_id: str,
    regime: str,
    rng: np.random.Generator,
    seq_len: int = SEQ_LEN,
) -> TwinStream:
    """Synthesize a coupled 6-channel time-series stream with optional anomaly."""
    t = np.arange(seq_len, dtype=np.float64)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    circ = np.sin(2.0 * np.pi * t / 144.0 + phase)

    # Autocorrelated activity workload bursts (AR(1) + occasional exercise bouts)
    act = np.zeros(seq_len, dtype=np.float64)
    act_state = rng.uniform(8.0, 18.0)
    bout_c1 = rng.uniform(35.0, 85.0)
    bout_c2 = rng.uniform(135.0, 195.0)
    for i in range(seq_len):
        bout = 38.0 * np.exp(-0.5 * ((i - bout_c1) / 8.0) ** 2) + 28.0 * np.exp(-0.5 * ((i - bout_c2) / 10.0) ** 2)
        act_state = 0.85 * act_state + 0.15 * (12.0 + 7.0 * circ[i] + bout) + rng.normal(0.0, 2.6)
        act[i] = np.clip(act_state, 0.0, 95.0)

    # Coupled physiological responses driven by activity & circadian phase
    hr_base = rng.uniform(61.0, 71.0)
    hr = np.zeros(seq_len, dtype=np.float64)
    hr[0] = hr_base + 0.55 * act[0]
    for i in range(1, seq_len):
        target_hr = hr_base + 4.0 * circ[i] + 0.56 * act[i]
        hr[i] = 0.65 * hr[i - 1] + 0.35 * target_hr + rng.normal(0.0, 1.4)

    temp_base = rng.uniform(36.4, 36.8)
    temp = temp_base + 0.32 * circ + 0.0055 * act + rng.normal(0.0, 0.055, seq_len)

    hrv_base = rng.uniform(44.0, 58.0)
    hrv = np.clip(hrv_base - 0.34 * (hr - hr_base) + 4.5 * circ + rng.normal(0.0, 2.0, seq_len), 14.0, 95.0)

    resp = np.clip(14.0 + 0.095 * act + 0.8 * circ + rng.normal(0.0, 0.45, seq_len), 10.0, 32.0)
    spo2 = np.clip(98.1 - 0.015 * act + rng.normal(0.0, 0.28, seq_len), 94.0, 100.0)

    mask = np.zeros(seq_len, dtype=np.int64)
    a_start: Optional[int] = None
    a_end: Optional[int] = None

    if regime == "point_spike":
        c1 = int(rng.integers(50, seq_len - 50))
        for k in (c1, min(seq_len - 8, c1 + int(rng.integers(25, 45)))):
            hr[k : k + 3] += rng.uniform(28.0, 40.0)
            resp[k : k + 3] += rng.uniform(6.0, 9.5)
            spo2[k : k + 3] -= rng.uniform(2.8, 4.5)
            mask[k : k + 3] = 1
        a_start = c1
        a_end = min(seq_len - 1, c1 + 45)

    elif regime == "drift_degradation":
        a_start = int(rng.integers(85, 145))
        a_end = seq_len - 1
        ramp = np.clip((t - a_start) / 36.0, 0.0, 1.4)
        hr += 18.0 * ramp
        temp += 1.25 * ramp
        hrv -= 16.0 * ramp
        resp += 4.2 * ramp
        spo2 -= 2.4 * ramp
        mask[a_start + 5 :] = 1

    elif regime == "coupling_break":
        # Pure multivariate decoupling: HR (84-94 bpm) & Resp (17-20) mimic mild activity,
        # while activity_load stays flat at rest (4-8) -> invisible to univariate thresholds!
        a_start = int(rng.integers(90, 140))
        a_end = min(seq_len - 1, a_start + int(rng.integers(45, 70)))
        win = slice(a_start, a_end + 1)
        wlen = a_end - a_start + 1
        act[win] = np.clip(rng.normal(5.5, 1.5, wlen), 0.0, 11.0)
        hr[win] = np.clip(rng.normal(89.0, 2.2, wlen), 80.0, 96.0)
        hrv[win] = np.clip(rng.normal(33.0, 2.4, wlen), 26.0, 40.0)
        resp[win] = np.clip(rng.normal(18.5, 0.7, wlen), 16.5, 21.0)
        mask[win] = 1

    values = np.column_stack([
        np.clip(hr, 40.0, 165.0),
        np.clip(temp, 35.0, 40.5),
        np.clip(hrv, 8.0, 110.0),
        np.clip(resp, 8.0, 38.0),
        np.clip(act, 0.0, 100.0),
        np.clip(spo2, 82.0, 100.0),
    ]).astype(np.float32)

    return TwinStream(
        stream_id=stream_id,
        regime=regime,
        values=values,
        anomaly_mask=mask,
        anomaly_start=a_start,
        anomaly_end=a_end,
    )


def build_twin_dataset(
    n_train_nominal: int = 40,
    n_test_per_regime: int = 12,
    seed: int = 42,
) -> Dict[str, List[TwinStream]]:
    """Create nominal training/calibration streams and multi-regime test streams."""
    rng = np.random.default_rng(seed)
    train = [generate_twin_stream(f"TWIN-TR-{i:03d}", "nominal", rng) for i in range(n_train_nominal)]
    calib = [generate_twin_stream(f"TWIN-CAL-{i:03d}", "nominal", rng) for i in range(12)]
    test: List[TwinStream] = []
    for reg in ("nominal", "point_spike", "drift_degradation", "coupling_break"):
        for i in range(n_test_per_regime):
            test.append(generate_twin_stream(f"TWIN-TE-{reg[:3].upper()}-{i:02d}", reg, rng))
    return {"train": train, "calib": calib, "test": test}
