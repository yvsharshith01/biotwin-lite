"""Unit and live-server integration tests for BioTwin-Lite."""

from __future__ import annotations

import http.client
import json
import socket
import sys
import threading
import time
import unittest
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biotwin_lite.datasets import CHANNEL_NAMES, SEQ_LEN, build_twin_dataset
from biotwin_lite.server import app
from biotwin_lite.twin_engine import BioTwinEngine, benchmark_detectors, decompose_channel


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestBioTwinLiteEngine(unittest.TestCase):
    def test_forecaster_ae_and_benchmarks(self):
        ds = build_twin_dataset(n_train_nominal=18, n_test_per_regime=5, seed=17)
        engine = BioTwinEngine(lags=4, seed=17)
        engine.fit(ds["train"], ds["calib"])

        bench = benchmark_detectors(engine, ds["test"])
        self.assertGreater(bench["overall"]["biotwin_forecaster_ae"]["roc_auc"], 0.92)
        self.assertGreater(bench["by_anomaly_regime"]["coupling_break"]["biotwin_roc_auc"], 0.92)

        nom_inf = engine.infer_stream(ds["test"][0].values)
        self.assertEqual(nom_inf.predicted_values.shape, (SEQ_LEN, len(CHANNEL_NAMES)))
        self.assertEqual(nom_inf.latent_3d.shape, (SEQ_LEN, 3))
        self.assertGreater(nom_inf.health_index, 80.0)

        dec = decompose_channel(ds["test"][0].values[:, 0])
        self.assertEqual(len(dec["trend"]), SEQ_LEN)
        self.assertEqual(len(dec["seasonal"]), SEQ_LEN)
        self.assertEqual(len(dec["residual"]), SEQ_LEN)


class TestLiveTwinServer(unittest.TestCase):
    def test_http_routes_and_report_download(self):
        port = _free_port()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        t = threading.Thread(target=server.run, daemon=True)
        t.start()
        for _ in range(30):
            if server.started:
                break
            time.sleep(0.1)

        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            for path, needle in [
                ("/", "BioTwin"),
                ("/assets/css/twin.css", "--copper"),
                ("/assets/js/scene3d.js", "BioTwinScene3D"),
                ("/assets/js/app.js", "drawChannelOverlay"),
            ]:
                conn.request("GET", path)
                r = conn.getresponse()
                txt = r.read().decode("utf-8")
                self.assertEqual(r.status, 200)
                self.assertIn(needle, txt)

            conn.request("GET", "/api/streams")
            r = conn.getresponse()
            streams = json.loads(r.read())["streams"]
            self.assertGreaterEqual(len(streams), 4)
            sid = streams[0]["stream_id"]

            conn.request("GET", f"/api/streams/{sid}?channel=heart_rate_bpm")
            r = conn.getresponse()
            sdata = json.loads(r.read())
            self.assertEqual(r.status, 200)
            self.assertIn("scores", sdata)
            self.assertIn("latent_3d", sdata)

            conn.request(
                "POST",
                "/api/simulate",
                body=json.dumps({"regime": "coupling_break", "channel": "heart_rate_bpm"}),
                headers={"Content-Type": "application/json"},
            )
            r = conn.getresponse()
            sim_data = json.loads(r.read())
            self.assertEqual(r.status, 200)
            sim_id = sim_data["stream"]["stream_id"]

            conn.request(
                "POST",
                "/api/report",
                body=json.dumps({"stream_id": sim_id, "step": sim_data["default_step"]}),
                headers={"Content-Type": "application/json"},
            )
            r = conn.getresponse()
            rep = json.loads(r.read())
            self.assertEqual(r.status, 200)
            self.assertEqual(len(rep["indicators"]), len(CHANNEL_NAMES))

            conn.request("GET", f"/api/report/download?stream_id={sim_id}&step={sim_data['default_step']}")
            r = conn.getresponse()
            md = r.read().decode("utf-8")
            self.assertEqual(r.status, 200)
            self.assertIn("attachment; filename=", r.getheader("Content-Disposition", ""))
            self.assertIn("Numerical Channel Indicators", md)
            conn.close()
        finally:
            server.should_exit = True
            t.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
