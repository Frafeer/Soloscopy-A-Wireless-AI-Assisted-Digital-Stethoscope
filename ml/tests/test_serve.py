"""Tests for the pickle export, the HTTP server and the holdout threshold option.
Synthetic data only.

    pytest ml/tests/test_serve.py -q
"""
from __future__ import annotations

import copy
import io
import json
import pickle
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
from export import pickle_export as pe
from export.model_bundle import load_bundle, save_bundle
from models.adaboost_abstain import AdaBoostAbstain
from serve import make_server
from pipeline import training_pipeline as tp

SR = 1000


def heart(hr=75, seconds=20, noise=0.05, seed=0):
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
    buf = io.BytesIO()
    sf.write(buf, x * 0.5, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture()
def bundle_dir(tmp_path):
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


class TestPickle:
    def test_roundtrip_gives_identical_predictions(self, bundle_dir):
        out = pe.export_pickle(bundle_dir)
        assert out.name == pe.PICKLE_NAME and out.with_name(out.name + ".sha256").exists()
        a, b = load_bundle(bundle_dir), pe.load_pickle(out)
        X = np.random.default_rng(2).normal(size=(40, len(FEATURE_NAMES)))
        np.testing.assert_array_equal(a.model.predict_proba(X), b.model.predict_proba(X))
        assert (a.threshold, a.feature_names, a.preprocessing) == (b.threshold, b.feature_names,
                                                                   b.preprocessing)
        x = heart()
        assert pred.predict_signal(x, SR, a) == pred.predict_signal(x, SR, b)

    def test_pickle_holds_only_plain_data(self, bundle_dir):
        out = pe.export_pickle(bundle_dir)
        payload = pickle.loads(out.read_bytes())               # plain pickle can read it too
        assert payload["format"] == pe.PICKLE_FORMAT and isinstance(payload["model"], dict)
        import pickletools
        ops = {op.name for op, _, _ in pickletools.genops(out.read_bytes())}
        assert not ops & {"GLOBAL", "STACK_GLOBAL", "REDUCE", "INST", "OBJ", "NEWOBJ"}

    def test_refuses_tampered_or_unverified_or_hostile_files(self, bundle_dir, tmp_path):
        out = pe.export_pickle(bundle_dir)
        data = bytearray(out.read_bytes())
        data[-10] ^= 0xFF
        bad = tmp_path / "bad.pkl"
        bad.write_bytes(bytes(data))
        bad.with_name("bad.pkl.sha256").write_text(out.with_name(out.name + ".sha256").read_text())
        with pytest.raises(ValueError, match="checksum"):
            pe.load_pickle(bad)
        lone = tmp_path / "lone.pkl"
        lone.write_bytes(out.read_bytes())
        with pytest.raises(FileNotFoundError, match="unverified"):
            pe.load_pickle(lone)
        # a hostile pickle that would run code is refused even if its checksum is right
        class Evil:
            def __reduce__(self):
                return (print, ("pwned",))
        evil = tmp_path / "evil.pkl"
        evil.write_bytes(pickle.dumps(Evil(), protocol=4))
        with pytest.raises(ValueError, match="plain"):
            pe.load_pickle(evil, verify=False)
        wrong = tmp_path / "wrong.pkl"
        wrong.write_bytes(pickle.dumps({"hello": 1}, protocol=4))
        with pytest.raises(ValueError, match="not a"):
            pe.load_pickle(wrong, verify=False)
        with pytest.raises(FileNotFoundError):
            pe.load_pickle(tmp_path / "none.pkl")

    def test_load_model_accepts_folder_or_pickle(self, bundle_dir, tmp_path):
        out = pe.export_pickle(bundle_dir)
        assert pred.load_model(bundle_dir).threshold == pred.load_model(out).threshold == 0.4
        (tmp_path / "x.txt").write_text("x")
        with pytest.raises(ValueError, match="neither"):
            pred.load_model(tmp_path / "x.txt")

    def test_cli(self, bundle_dir, capsys):
        assert pe.main([str(bundle_dir)]) == 0
        assert "heart_model.pkl" in capsys.readouterr().out
        assert pe.main([str(bundle_dir.parent / "nothing")]) == 2

    def test_predict_wav_bytes(self, bundle_dir):
        b = load_bundle(bundle_dir)
        r = pred.predict_wav_bytes(wav_bytes(heart()), b)
        assert r.label in ("normal", "abnormal") and r.n_cycles > 10
        with pytest.raises(ValueError, match="empty"):
            pred.predict_wav_bytes(b"", b)
        with pytest.raises(ValueError, match="cannot read"):
            pred.predict_wav_bytes(b"not a wav file at all", b)


@pytest.fixture()
def server(bundle_dir):
    srv = make_server(pe.load_pickle(pe.export_pickle(bundle_dir)), "127.0.0.1", 0,
                      max_bytes=2_000_000, cors=True)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def call(url, data=None, method=None, headers=None):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read()), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), dict(e.headers)


class TestServer:
    def test_health(self, server):
        status, body, headers = call(server + "/health")
        assert status == 200 and body["status"] == "ok" and body["model"]["threshold"] == 0.4
        assert headers["Access-Control-Allow-Origin"] == "*"

    def test_predict_matches_the_library(self, server, bundle_dir):
        wav = wav_bytes(heart(seed=4))
        status, body, _ = call(server + "/predict", wav, "POST")
        assert status == 200
        expected = pred.predict_wav_bytes(wav, load_bundle(bundle_dir)).to_dict()
        assert body == expected

    def test_unsure_is_a_normal_answer(self, server):
        status, body, _ = call(server + "/predict", wav_bytes(heart(seconds=2)), "POST")
        assert status == 200 and body["label"] == "unsure" and body["score"] is None

    def test_errors(self, server):
        assert call(server + "/predict", b"", "POST")[0] == 400
        status, body, _ = call(server + "/predict", b"garbage" * 50, "POST")
        assert status == 400 and "cannot read" in body["error"]
        assert call(server + "/predict", b"x" * 3_000_000, "POST")[0] == 413
        assert call(server + "/nothing")[0] == 404
        assert call(server + "/nothing", b"x", "POST")[0] == 404
        assert call(server + "/predict")[0] == 405

    def test_missing_content_length(self, server):
        import http.client
        host, port = server.replace("http://", "").split(":")
        conn = http.client.HTTPConnection(host, int(port), timeout=10)
        conn.putrequest("POST", "/predict")
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 411
        conn.close()

    def test_preflight_and_no_cors_by_default(self, bundle_dir):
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
        wav = wav_bytes(heart())
        results = []
        threads = [threading.Thread(target=lambda: results.append(call(server + "/predict", wav,
                                                                      "POST")[1]["score"]))
                   for _ in range(3)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert len(results) == 3 and len(set(results)) == 1


class TestHoldoutThreshold:
    @pytest.fixture()
    def workspace(self, tmp_path, monkeypatch):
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
        run_train.main(["--stage", "adaboost", "--run-name", "R", "--quiet"])
        assert run_train.main(["--stage", "export-model", "--run-name", "R",
                               "--threshold", "0.33"]) == 0
        bundle_dir = tmp_path / "ml" / "artifacts" / cfg.DEPLOY["bundle_name"]
        assert (bundle_dir / pe.PICKLE_NAME).exists()          # export-model also writes the pkl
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
        run_train.main(["--stage", "adaboost", "--run-name", "R", "--quiet"])
        assert run_train.main(["--stage", "holdout", "--run-name", "R", "--model", "adaboost",
                               "--threshold", "banana", "--confirm-final"]) == 2
        assert not (workspace / "holdout_lock.json").exists()
