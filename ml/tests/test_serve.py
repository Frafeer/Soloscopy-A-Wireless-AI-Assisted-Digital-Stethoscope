"""Tests for the HTTP server, predict_wav_bytes and the holdout threshold option.
Synthetic data only.

    pytest ml/tests/test_serve.py -q
"""
from __future__ import annotations

import copy
import io
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import soundfile as sf

import config as cfg
import predict as pred
import run_train
from data.features import FEATURE_NAMES
from data.segmentation_auto import AUTO_SETTINGS
from export.model_bundle import load_bundle, save_bundle
from models.adaboost_abstain import AdaBoostAbstain
from serve import make_server
from pipeline import training_pipeline as tp

SR = 1000


def heart(hr=75, seconds=20, noise=0.05, seed=0):
    """Helper: heart."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, noise, int(seconds * SR))
    rr, t = 60.0 / hr, 0.4
    while t + rr < seconds:
        for onset, dur, freq, amp in ((t, 0.13, 60, 1.0), (t + 0.30, 0.10, 90, 0.7)):
            i, m = int(onset * SR), int(dur * SR)
            x[i:i + m] += amp * np.sin(2 * np.pi * freq * np.arange(m) / SR) * np.hanning(m)
        t += rr
    return x


def wav_bytes(x, sr=SR):
    """Helper: wav bytes."""
    buf = io.BytesIO()
    sf.write(buf, x * 0.5, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture()
def bundle_dir(tmp_path):
    """Fixture: bundle dir."""
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 100)
    X = rng.normal(size=(200, len(FEATURE_NAMES)))
    X[:, 0] += 1.5 * y
    model = AdaBoostAbstain(n_estimators=10).fit(X, y)
    return save_bundle(
        tmp_path / "bundle", model, FEATURE_NAMES, 0.4,
        preprocessing={"target_sr": 1000, "bandpass_hz": [25.0, 400.0], "normalization": "iqr",
                       "version": "v1"},
        segmentation={"method": "envelope_auto_v1", "settings": dict(AUTO_SETTINGS)},
        min_cycles=2, min_duration_s=5.0, info={"trained_on_databases": {"a": 100}, "warning": "w"})


class TestPredictBytes:
    """Tests for predict bytes."""
    def test_load_model_reads_a_bundle_folder(self, bundle_dir, tmp_path):
        """Checks that load model reads a bundle folder."""
        assert pred.load_model(bundle_dir).threshold == 0.4
        with pytest.raises(FileNotFoundError):
            pred.load_model(tmp_path / "nothing")

    def test_predict_wav_bytes(self, bundle_dir):
        """Checks that predict wav bytes."""
        b = load_bundle(bundle_dir)
        r = pred.predict_wav_bytes(wav_bytes(heart()), b)
        assert r.label in ("normal", "abnormal") and r.n_cycles > 10
        with pytest.raises(ValueError, match="empty"):
            pred.predict_wav_bytes(b"", b)
        with pytest.raises(ValueError, match="cannot read"):
            pred.predict_wav_bytes(b"not a wav file at all", b)


@pytest.fixture()
def server(bundle_dir):
    """Fixture: server."""
    srv = make_server(load_bundle(bundle_dir), "127.0.0.1", 0,
                      max_bytes=2_000_000, cors=True)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def call(url, data=None, method=None, headers=None):
    """Helper: call."""
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read()), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), dict(e.headers)


class TestServer:
    """Tests for server."""
    def test_health(self, server):
        """Checks that health."""
        status, body, headers = call(server + "/health")
        assert status == 200 and body["status"] == "ok" and body["model"]["threshold"] == 0.4
        assert headers["Access-Control-Allow-Origin"] == "*"

    def test_predict_matches_the_library(self, server, bundle_dir):
        """Checks that predict matches the library."""
        wav = wav_bytes(heart(seed=4))
        status, body, _ = call(server + "/predict", wav, "POST")
        assert status == 200
        expected = pred.predict_wav_bytes(wav, load_bundle(bundle_dir)).to_dict()
        assert body == expected

    def test_unsure_is_a_normal_answer(self, server):
        """Checks that unsure is a normal answer."""
        status, body, _ = call(server + "/predict", wav_bytes(heart(seconds=2)), "POST")
        assert status == 200 and body["label"] == "unsure" and body["score"] is None

    def test_errors(self, server):
        """Checks that errors."""
        assert call(server + "/predict", b"", "POST")[0] == 400
        status, body, _ = call(server + "/predict", b"garbage" * 50, "POST")
        assert status == 400 and "cannot read" in body["error"]
        assert call(server + "/predict", b"x" * 3_000_000, "POST")[0] == 413
        assert call(server + "/nothing")[0] == 404
        assert call(server + "/nothing", b"x", "POST")[0] == 404
        assert call(server + "/predict")[0] == 405

    def test_missing_content_length(self, server):
        """Checks that missing content length."""
        import http.client
        host, port = server.replace("http://", "").split(":")
        conn = http.client.HTTPConnection(host, int(port), timeout=10)
        conn.putrequest("POST", "/predict")
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 411
        conn.close()

    def test_preflight_and_no_cors_by_default(self, bundle_dir):
        """Checks that preflight and no cors by default."""
        srv = make_server(load_bundle(bundle_dir), "127.0.0.1", 0)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            _, _, headers = call(url + "/health")
            assert "Access-Control-Allow-Origin" not in headers
        finally:
            srv.shutdown()
            srv.server_close()

    def test_two_requests_in_parallel(self, server):
        """Checks that two requests in parallel."""
        wav = wav_bytes(heart())
        results = []
        threads = [threading.Thread(target=lambda: results.append(call(server + "/predict", wav,
                                                                      "POST")[1]["score"]))
                   for _ in range(3)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert len(results) == 3 and len(set(results)) == 1


class TestHoldoutThreshold:
    """Tests for holdout threshold."""
    @pytest.fixture()
    def workspace(self, tmp_path, monkeypatch):
        """Fixture: workspace."""
        import pandas as pd
        out = tmp_path / "outputs"
        out.mkdir()
        monkeypatch.setattr(cfg, "OUTPUT_DIR", out)
        monkeypatch.setattr(cfg, "ML_DIR", tmp_path / "ml")
        rng = np.random.default_rng(0)
        rows = []
        for g, n in {"a": 90, "b": 40, "c": 30, "d": 40, "e": 120, "f": 50}.items():
            y = np.tile([0, 1], n // 2)
            X = rng.normal(size=(n, len(FEATURE_NAMES)))
            X[:, 0] += 1.5 * y
            f = pd.DataFrame(X, columns=FEATURE_NAMES)
            f.insert(0, "n_cycles", 10)
            f.insert(0, "sqi_flag", 1)
            f.insert(0, "label", y)
            f.insert(0, "sub_db", g)
            f.insert(0, "recording_id", [f"{g}{i:04d}" for i in range(n)])
            rows.append(f)
        pd.concat(rows).to_csv(out / cfg.TRAINING["features_file"], index=False)
        small = copy.deepcopy(cfg.TRAINING)
        small["adaboost"]["n_estimators"] = 8
        monkeypatch.setattr(cfg, "TRAINING", small)
        return out

    def test_holdout_uses_the_deployed_threshold_and_model(self, workspace, tmp_path):
        """Checks that holdout uses the deployed threshold and model."""
        run_train.main(["--stage", "adaboost", "--run-name", "R", "--quiet"])
        assert run_train.main(["--stage", "export-model", "--run-name", "R",
                               "--threshold", "0.33"]) == 0
        bundle_dir = tmp_path / "ml" / "artifacts" / cfg.DEPLOY["bundle_name"]
        assert run_train.main(["--stage", "holdout", "--run-name", "R", "--model", "adaboost",
                               "--threshold", "0.33", "--confirm-final"]) == 0
        metrics = tp.read_json(workspace / "runs" / "R" / "holdout_metrics.json")
        assert metrics["thresholds"]["adaboost_alone"] == pytest.approx(0.33)
        # the holdout model is the deployed model: same stumps
        final = tp.read_json(workspace / "runs" / "R" / "adaboost_final.json")["model"]
        deployed = json.loads((bundle_dir / "model.json").read_text())
        assert final["stumps"] == deployed["stumps"]
        assert run_train.main(["--stage", "holdout", "--run-name", "R", "--model", "adaboost",
                               "--threshold", "0.33", "--confirm-final"]) == 3

    def test_bad_threshold_choice_is_refused_before_the_holdout_is_used(self, workspace):
        """Checks that bad threshold choice is refused before the holdout is used."""
        run_train.main(["--stage", "adaboost", "--run-name", "R", "--quiet"])
        assert run_train.main(["--stage", "holdout", "--run-name", "R", "--model", "adaboost",
                               "--threshold", "banana", "--confirm-final"]) == 2
        assert not (workspace / "holdout_lock.json").exists()
