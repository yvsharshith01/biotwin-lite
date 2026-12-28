"""On-spot BioTwin-Lite Digital Twin condition & anomaly diagnostic report generator."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List
import numpy as np

from biotwin_lite.datasets import CHANNEL_NAMES, CHANNEL_RANGES, CHANNEL_UNITS, TwinStream
from biotwin_lite.twin_engine import TwinInferenceResult


def generate_twin_report(
    stream: TwinStream,
    inf: TwinInferenceResult,
    step_idx: int,
) -> Dict[str, Any]:
    """Generate structured + Markdown anomaly & telemetry report at `step_idx`."""
    t_idx = int(np.clip(step_idx, 0, len(stream.values) - 1))
    prev_idx = max(0, t_idx - 12)  # 12 steps = 1h trend delta

    score = float(inf.anomaly_score[t_idx])
    thresh = float(inf.threshold)
    is_anom = score >= thresh

    indicators: List[Dict[str, Any]] = []
    abn_cnt = 0
    crit_cnt = 0

    for ci, cname in enumerate(CHANNEL_NAMES):
        obs = float(stream.values[t_idx, ci])
        exp = float(inf.predicted_values[t_idx, ci])
        z_err = float(inf.channel_z_errors[t_idx, ci])
        delta_1h = round(obs - float(stream.values[prev_idx, ci]), 2)
        lo, hi = CHANNEL_RANGES[cname]

        if abs(z_err) >= 3.0:
            status = "CRITICAL"
            crit_cnt += 1
        elif abs(z_err) >= 1.8 or obs < lo or obs > hi:
            status = "ABNORMAL"
            abn_cnt += 1
        else:
            status = "NORMAL"

        indicators.append({
            "channel": cname,
            "observed": round(obs, 2),
            "twin_expected": round(exp, 2),
            "residual_z": round(z_err, 2),
            "delta_1h": delta_1h,
            "unit": CHANNEL_UNITS[cname],
            "reference_range": f"{lo:g}–{hi:g}",
            "status": status,
        })

    sorted_drivers = sorted(indicators, key=lambda x: abs(x["residual_z"]), reverse=True)
    top_driver = sorted_drivers[0]

    if score >= 1.45 * thresh:
        tier = "CRITICAL_DIVERGENCE"
        tier_label = "Critical Digital Twin Divergence — Active Anomaly"
    elif is_anom:
        tier = "ELEVATED_DRIFT"
        tier_label = "Elevated Residual Alert — Cross-Channel Deviation"
    else:
        tier = "NOMINAL_LOCKED"
        tier_label = "Nominal State — Physical & AI Twin Synchronized"

    recs: List[str] = []
    if is_anom:
        recs.append(
            f"Composite anomaly score ({score:.2f} >= threshold {thresh:.2f}) driven primarily by "
            f"{top_driver['channel']} (observed {top_driver['observed']} vs expected {top_driver['twin_expected']} "
            f"{top_driver['unit']}, z={top_driver['residual_z']:+.2f})."
        )
    hr_i = indicators[0]
    act_i = indicators[4]
    if hr_i["residual_z"] >= 1.8 and act_i["observed"] < 15.0:
        recs.append(
            f"Physiological decoupling detected: resting activity_load ({act_i['observed']}) paired with "
            f"elevated heart_rate_bpm ({hr_i['observed']} vs expected {hr_i['twin_expected']}); inspect autonomic stress or illness onset."
        )
    if indicators[1]["observed"] >= 37.5 or indicators[1]["residual_z"] >= 2.0:
        recs.append(
            f"Thermal upward drift (skin_temp_c {indicators[1]['observed']}°C, 1h Δ {indicators[1]['delta_1h']:+.2f}); "
            "correlate with HRV suppression and respiration rate."
        )
    if indicators[5]["observed"] < 94.5:
        recs.append(
            f"Oxygen saturation dip (spo2_pct {indicators[5]['observed']}%); verify optical sensor contact and respiratory trend."
        )
    if not recs:
        recs.append(
            f"All 6 telemetry channels track Digital Twin expectations (Twin Health Index {inf.health_index}/100); continue passive streaming."
        )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    md_lines = [
        f"# BioTwin-Lite Digital Twin Report — {stream.stream_id}",
        f"- **Generated:** {generated_at} | **Step:** `t = {t_idx} / {len(stream.values) - 1}` | **Regime:** `{stream.regime}`",
        f"- **Status:** **{tier_label}**",
        f"- **Twin Health Index:** **`{inf.health_index} / 100`** | **Composite Anomaly Score:** `{score:.2f}` (Threshold `{thresh:.2f}`)",
        "",
        "## Numerical Channel Indicators (Observed vs. AI Twin Expected)",
        "| Channel | Observed | Twin Expected | Residual (z) | 1h Trend (Δ) | Reference | Status |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ind in indicators:
        sign_d = "+" if ind["delta_1h"] > 0 else ""
        md_lines.append(
            f"| {ind['channel']} | {ind['observed']} {ind['unit']} | {ind['twin_expected']} {ind['unit']} | "
            f"{ind['residual_z']:+.2f}σ | {sign_d}{ind['delta_1h']} | {ind['reference_range']} | **{ind['status']}** |"
        )
    md_lines.extend(["", "## Root-Cause Attribution & Recommendations", *[f"- {r}" for r in recs]])

    return {
        "generated_at": generated_at,
        "stream_id": stream.stream_id,
        "regime": stream.regime,
        "step_idx": t_idx,
        "health_index": inf.health_index,
        "risk_summary": {
            "tier": tier,
            "tier_label": tier_label,
            "anomaly_score": round(score, 3),
            "threshold": round(thresh, 3),
            "iforest_score": round(float(inf.iforest_score[t_idx]), 3),
            "ewma_z_score": round(float(inf.ewma_z_score[t_idx]), 3),
            "top_driver": top_driver["channel"],
        },
        "critical_count": crit_cnt,
        "abnormal_count": abn_cnt,
        "indicators": indicators,
        "recommendations": recs,
        "report_markdown": "\n".join(md_lines),
    }
