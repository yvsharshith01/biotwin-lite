"""Starlette backend serving BioTwin-Lite AI Digital Twin Dashboard."""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from biotwin_lite.datasets import (
    CHANNEL_NAMES,
    CHANNEL_UNITS,
    TwinStream,
    build_twin_dataset,
    generate_twin_stream,
)
from biotwin_lite.report import generate_twin_report
from biotwin_lite.twin_engine import BioTwinEngine, decompose_channel

ROOT = Path(__file__).resolve().parents[2]
ART_DIR = ROOT / "artifacts"
FRONTEND_DIR = ROOT / "frontend"
BENCH_PATH = ROOT / "benchmarks" / "results.json"

_CACHE: Dict[str, Any] = {}


def _load_bundle() -> Dict[str, Any]:
    if "engine" in _CACHE:
        return _CACHE

    engine: Optional[BioTwinEngine] = None
    showcase: List[TwinStream] = []

    if (ART_DIR / "biotwin_engine.pkl").exists():
        with (ART_DIR / "biotwin_engine.pkl").open("rb") as f:
            engine = pickle.load(f)
    if (ART_DIR / "showcase_streams.pkl").exists():
        with (ART_DIR / "showcase_streams.pkl").open("rb") as f:
            showcase = pickle.load(f)

    if engine is None or not showcase:
        ds = build_twin_dataset(n_train_nominal=16, n_test_per_regime=2, seed=77)
        engine = BioTwinEngine(lags=4, seed=77)
        engine.fit(ds["train"], ds["calib"])
        showcase = ds["test"]

    _CACHE.update({
        "engine": engine,
        "showcase": showcase,
        "streams_by_id": {s.stream_id: s for s in showcase},
    })
    return _CACHE


def serialize_stream(stream: TwinStream, active_channel: str = "heart_rate_bpm") -> Dict[str, Any]:
    bundle = _load_bundle()
    engine: BioTwinEngine = bundle["engine"]
    inf = engine.infer_stream(stream.values)

    ch_idx = CHANNEL_NAMES.index(active_channel) if active_channel in CHANNEL_NAMES else 0
    decomp = decompose_channel(stream.values[:, ch_idx])

    channels_payload: Dict[str, Any] = {}
    for i, cname in enumerate(CHANNEL_NAMES):
        channels_payload[cname] = {
            "unit": CHANNEL_UNITS[cname],
            "observed": np.round(stream.values[:, i], 2).tolist(),
            "twin_expected": np.round(inf.predicted_values[:, i], 2).tolist(),
            "residual_z": np.round(inf.channel_z_errors[:, i], 2).tolist(),
        }

    default_step = int(np.argmax(inf.anomaly_score)) if stream.regime != "nominal" else len(stream.values) // 2

    return {
        "stream": {
            "stream_id": stream.stream_id,
            "regime": stream.regime,
            "length": int(len(stream.values)),
            "anomaly_start": stream.anomaly_start,
            "anomaly_end": stream.anomaly_end,
            "anomaly_mask": stream.anomaly_mask.tolist(),
        },
        "health_index": inf.health_index,
        "default_step": default_step,
        "thresholds": {
            "biotwin": round(engine.score_threshold, 3),
            "iforest": round(engine.iforest_threshold, 3),
            "ewma_z": round(engine.ewma_threshold, 3),
        },
        "scores": {
            "biotwin": np.round(inf.anomaly_score, 3).tolist(),
            "iforest": np.round(inf.iforest_score, 3).tolist(),
            "ewma_z": np.round(inf.ewma_z_score, 3).tolist(),
        },
        "latent_3d": np.round(inf.latent_3d, 3).tolist(),
        "channels": channels_payload,
        "decomposition": {
            "channel": CHANNEL_NAMES[ch_idx],
            **decomp,
        },
    }


async def homepage(_request):
    return FileResponse(FRONTEND_DIR / "index.html")


async def health(_request):
    bundle = _load_bundle()
    return JSONResponse({
        "status": "ok",
        "engine_loaded": (ART_DIR / "biotwin_engine.pkl").exists(),
        "showcase_count": len(bundle["showcase"]),
    })


async def list_streams(_request):
    bundle = _load_bundle()
    return JSONResponse({
        "streams": [
            {"stream_id": s.stream_id, "regime": s.regime, "length": len(s.values)}
            for s in bundle["showcase"]
        ]
    })


async def get_stream(request):
    sid = request.path_params["stream_id"]
    ch = request.query_params.get("channel", "heart_rate_bpm")
    bundle = _load_bundle()
    stream = bundle["streams_by_id"].get(sid)
    if stream is None:
        return JSONResponse({"error": "Stream not found"}, status_code=404)
    return JSONResponse(serialize_stream(stream, active_channel=ch))


async def simulate_stream(request):
    body = await request.json()
    regime = str(body.get("regime", "coupling_break"))
    if regime not in ("nominal", "point_spike", "drift_degradation", "coupling_break"):
        regime = "coupling_break"
    ch = str(body.get("channel", "heart_rate_bpm"))
    seed = body.get("seed")
    rng = np.random.default_rng(seed)
    sid = f"SIM-{regime[:4].upper()}-{int(rng.integers(100, 999))}"
    stream = generate_twin_stream(sid, regime, rng)
    bundle = _load_bundle()
    bundle["streams_by_id"][sid] = stream
    return JSONResponse(serialize_stream(stream, active_channel=ch))


def _build_report(sid: str, step_idx: int) -> Optional[Dict[str, Any]]:
    bundle = _load_bundle()
    stream = bundle["streams_by_id"].get(sid)
    if stream is None:
        return None
    inf = bundle["engine"].infer_stream(stream.values)
    return generate_twin_report(stream, inf, step_idx)


async def generate_report_endpoint(request):
    body = await request.json()
    sid = str(body.get("stream_id", ""))
    step_idx = int(body.get("step", 0))
    rep = _build_report(sid, step_idx)
    if rep is None:
        return JSONResponse({"error": "Stream not found"}, status_code=404)
    return JSONResponse(rep)


async def download_report_endpoint(request):
    sid = str(request.query_params.get("stream_id", ""))
    step_idx = int(request.query_params.get("step", "0"))
    rep = _build_report(sid, step_idx)
    if rep is None:
        return JSONResponse({"error": "Stream not found"}, status_code=404)
    fname = f"{rep['stream_id']}_step{rep['step_idx']}_twin_report.md"
    return Response(
        content=rep["report_markdown"],
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{fname}"',
            "Cache-Control": "no-store",
        },
    )


async def get_benchmarks(_request):
    if BENCH_PATH.exists():
        return JSONResponse(json.loads(BENCH_PATH.read_text(encoding="utf-8")))
    return JSONResponse({"error": "Run benchmarks/run_benchmarks.py first"}, status_code=404)


class NoCacheStaticMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/assets/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return response


routes = [
    Route("/", homepage),
    Route("/api/health", health),
    Route("/api/streams", list_streams),
    Route("/api/streams/{stream_id}", get_stream),
    Route("/api/simulate", simulate_stream, methods=["POST"]),
    Route("/api/report", generate_report_endpoint, methods=["POST"]),
    Route("/api/report/download", download_report_endpoint, methods=["GET"]),
    Route("/api/benchmarks", get_benchmarks),
    Mount("/assets", app=StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets"),
]

app = Starlette(
    debug=False,
    routes=routes,
    middleware=[Middleware(NoCacheStaticMiddleware)],
)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8003"))
    print(f"BioTwin-Lite AI Digital Twin -> http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port)
