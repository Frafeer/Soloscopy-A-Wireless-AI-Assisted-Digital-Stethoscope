"""Tests for export/tflite_exporter.py, export/tflite_model.py and the CNN branch of
predict.py / serve.py. They need TensorFlow (with the TensorFlow Keras backend) and a
TFLite runtime, and are skipped otherwise:

    pip install tensorflow ai-edge-litert
    pytest ml/tests/test_tflite.py -q

Synthetic data only; the CNN is an untrained Potes CNN (its numbers are meaningless,
but conversion fidelity does not depend on training).
"""
from __future__ import annotations

import io
import json
import os
import threading
import urllib.request

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
keras = pytest.importorskip("keras")
pytest.importorskip("ai_edge_litert")
if keras.backend.backend() != "tensorflow":                    # another test loaded Keras first
    pytest.skip("Keras is not running on the TensorFlow backend", allow_module_level=True)

import soundfile as sf

import predict as pred
from data.cnn_data import (BANDS_HZ, MAX_CYCLE_SECONDS, NUMTAPS, cut_cycles, design_band_filters,
                           max_cycle_samples, split_bands)
from data.features import FEATURE_NAMES
from data.segmentation_auto import AUTO_SETTINGS, segment_auto
from export import tflite_exporter as te
from export.model_bundle import load_bundle, save_bundle
from export.tflite_model import TfliteModel
from models.adaboost_abstain import AdaBoostAbstain
from models.potes_cnn import build_potes_cnn
from serve import make_server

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


@pytest.fixture(scope="module")
def keras_path(tmp_path_factory):
    """Fixture: keras path."""
    keras.utils.set_random_seed(0)
    model = build_potes_cnn()
    path = tmp_path_factory.mktemp("cnn") / "potes.keras"
    model.save(path)
    return path


@pytest.fixture(scope="module")
def cycles_x():
    """Fixture: cycles x."""
    return np.random.default_rng(1).normal(size=(30, 4, 2500)).astype(np.float32)


@pytest.fixture(scope="module")
def converted(keras_path, cycles_x, tmp_path_factory):
    """Fixture: converted."""
    out = tmp_path_factory.mktemp("lite") / "potes.tflite"
    report = te.export_and_check(keras_path, out, cycles_x, description={"thr_cnn": 0.5})
    return out, report


class TestExporter:
    """Tests for exporter."""
    def test_float32_conversion_matches_keras(self, converted):
        """Checks that float32 conversion matches keras."""
        out, report = converted
        assert report.passed and report.max_abs_diff < 1e-5 and report.decision_agreement == 1.0
        assert report.input_shape == (1, 4, 2500) and report.output_shape == (1, 1)
        assert out.exists() and 600 < report.size_kb < 1100

    def test_description_file(self, converted):
        """Checks that description file."""
        out, report = converted
        meta = json.loads(out.with_name(out.name + ".json").read_text())
        assert meta["input"]["shape"] == [1, 4, 2500] and meta["dtype"] == "float32"
        assert meta["verification"]["passed"] is True and meta["thr_cnn"] == 0.5

    def test_quantized_versions_are_smaller_and_close(self, keras_path, cycles_x, tmp_path):
        """Checks that quantized versions are smaller and close."""
        sizes = {}
        for mode in ("none", "float16", "dynamic"):
            r = te.export_and_check(keras_path, tmp_path / f"{mode}.tflite", cycles_x, mode)
            sizes[mode] = r.size_kb
            assert r.passed and r.max_abs_diff <= te.DEFAULT_ATOL[mode]
        assert sizes["dynamic"] < sizes["float16"] < sizes["none"]

    def test_a_wrong_model_is_detected(self, keras_path, cycles_x, converted):
        """Checks that a wrong model is detected."""
        out, _ = converted
        keras.utils.set_random_seed(99)
        other = build_potes_cnn()                                   # different weights
        stats = te.compare_models(other, out, cycles_x, atol=1e-5)
        assert stats["passed"] is False and stats["max_abs_diff"] > 1e-3

    def test_errors(self, keras_path, tmp_path):
        """Checks that errors."""
        model = te.load_keras_model(keras_path)
        with pytest.raises(ValueError, match="quantization"):
            te.convert_to_tflite(model, "int4")
        with pytest.raises(FileNotFoundError):
            te.load_keras_model(tmp_path / "none.keras")
        with pytest.raises(ValueError, match="no samples"):
            te.compare_models(model, b"x", np.zeros((0, 4, 2500)), 1e-5)

    def test_sample_cycles_from_npz(self, tmp_path):
        """Checks that sample cycles from npz."""
        np.savez(tmp_path / "c.npz", x=np.random.default_rng(0).normal(size=(50, 4, 2500))
                 .astype(np.float16), y=np.zeros(50))
        x = te.sample_cycles(tmp_path / "c.npz", 10, seed=1)
        assert x.shape == (10, 4, 2500) and x.dtype == np.float32
        assert np.array_equal(x, te.sample_cycles(tmp_path / "c.npz", 10, seed=1))
        with pytest.raises(FileNotFoundError):
            te.sample_cycles(tmp_path / "x.npz")

    def test_cli(self, keras_path, tmp_path, capsys):
        """Checks that cli."""
        out = tmp_path / "cli.tflite"
        code = te.main(["--keras", str(keras_path), "--out", str(out), "--n", "10",
                        "--thr-cnn", "0.42"])
        assert code == 0 and json.loads(out.with_name("cli.tflite.json").read_text())["thr_cnn"] == 0.42
        assert te.main(["--keras", str(tmp_path / "no.keras"), "--out", str(out)]) == 2

    def test_missing_tensorflow_message(self, monkeypatch):
        """Checks that missing tensorflow message."""
        import builtins
        real = builtins.__import__

        def fake(name, *a, **k):
            """Helper: fake."""
            if name == "tensorflow":
                raise ImportError("no")
            return real(name, *a, **k)
        monkeypatch.setattr(builtins, "__import__", fake)
        with pytest.raises(ImportError, match="pip install tensorflow"):
            te._require_tensorflow()


class TestTfliteModel:
    """Tests for tflite model."""
    def test_predict_batches_and_checks_shape(self, converted, cycles_x):
        """Checks that predict batches and checks shape."""
        out, _ = converted
        m = TfliteModel(out)
        p = m.predict(cycles_x[:5])
        assert p.shape == (5,) and ((p >= 0) & (p <= 1)).all()
        np.testing.assert_allclose(p, TfliteModel(out.read_bytes()).predict(cycles_x[:5]))
        with pytest.raises(ValueError, match="shape"):
            m.predict(np.zeros((2, 3, 2500)))
        with pytest.raises(FileNotFoundError):
            TfliteModel(out.with_name("none.tflite"))


@pytest.fixture()
def bundle_dir(tmp_path):
    """Fixture: bundle dir."""
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 100)
    X = rng.normal(size=(200, len(FEATURE_NAMES)))
    X[:, 0] += 1.5 * y
    return save_bundle(
        tmp_path / "bundle", AdaBoostAbstain(n_estimators=10).fit(X, y), FEATURE_NAMES, 0.4,
        preprocessing={"target_sr": 1000, "bandpass_hz": [25.0, 400.0], "normalization": "iqr",
                       "version": "v1"},
        segmentation={"method": "envelope_auto_v1", "settings": dict(AUTO_SETTINGS)},
        min_cycles=2, min_duration_s=5.0)


class TestCnnBranch:
    """Tests for cnn branch."""
    def test_score_equals_a_manual_keras_computation(self, converted, keras_path, bundle_dir):
        """Checks that score equals a manual keras computation."""
        out, _ = converted
        x = heart()
        a = pred.analyse_signal(x, SR, load_bundle(bundle_dir))
        scorer = pred.load_cnn(out)
        got = scorer.score(a.signal, a.cycles, a.sr, [25.0, 400.0])
        bands = split_bands(a.signal, design_band_filters(BANDS_HZ, a.sr, (25.0, 400.0), NUMTAPS))
        cuts, _, _ = cut_cycles(bands, a.cycles, max_cycle_samples(1000, MAX_CYCLE_SECONDS))
        model = te.load_keras_model(keras_path)
        expected = float(np.mean(model.predict(cuts, verbose=0)))
        assert got == pytest.approx(expected, abs=1e-5) and len(cuts) >= 15

    def test_no_usable_cycle_gives_none(self, converted):
        """Checks that no usable cycle gives none."""
        out, _ = converted
        scorer = pred.load_cnn(out)
        assert scorer.score(heart(), [], SR, [25.0, 400.0]) is None

    def test_threshold_from_sidecar_or_error(self, converted, tmp_path):
        """Checks that threshold from sidecar or error."""
        out, _ = converted
        assert pred.load_cnn(out).threshold == 0.5                  # from potes.tflite.json
        lone = tmp_path / "lone.tflite"
        lone.write_bytes(out.read_bytes())
        with pytest.raises(ValueError, match="threshold"):
            pred.load_cnn(lone)
        assert pred.load_cnn(lone, 0.3).threshold == 0.3

    def test_or_rule(self, converted, bundle_dir):
        """Checks that or rule."""
        out, _ = converted
        b = load_bundle(bundle_dir)
        x = heart()
        base = pred.predict_signal(x, SR, b)
        assert base.cnn_score is None
        always = pred.predict_signal(x, SR, b, pred.load_cnn(out, 0.0))      # cnn_score > 0 always
        never = pred.predict_signal(x, SR, b, pred.load_cnn(out, 1.0))       # cnn_score > 1 never
        assert always.label == "abnormal" and always.cnn_score is not None
        assert never.label == base.label and never.score == base.score
        assert 0 <= never.cnn_score <= 1 and never.cnn_score == always.cnn_score

    def test_unsure_cases_do_not_need_the_cnn(self, converted, bundle_dir):
        """Checks that unsure cases do not need the cnn."""
        out, _ = converted
        b = load_bundle(bundle_dir)
        r = pred.predict_signal(heart(seconds=3), SR, b, pred.load_cnn(out, 0.5))
        assert r.label == "unsure" and r.cnn_score is None
        noise = np.random.default_rng(0).normal(size=20000)
        assert pred.predict_signal(noise, SR, b, pred.load_cnn(out, 0.0)).label == "unsure"

    def test_cli_with_cnn(self, converted, bundle_dir, tmp_path, capsys):
        """Checks that cli with cnn."""
        out, _ = converted
        sf.write(tmp_path / "t.wav", heart() * 0.5, SR, subtype="PCM_16")
        code = pred.main([str(tmp_path / "t.wav"), "--bundle", str(bundle_dir), "--cnn", str(out)])
        assert code == 0 and json.loads(capsys.readouterr().out)["cnn_score"] is not None
        assert pred.main([str(tmp_path / "t.wav"), "--bundle", str(bundle_dir), "--cnn",
                          str(tmp_path / "nope.tflite"), "--cnn-threshold", "0.5"]) == 2

    def test_server_reports_and_uses_the_cnn(self, converted, bundle_dir):
        """Checks that server reports and uses the cnn."""
        out, _ = converted
        srv = make_server(load_bundle(bundle_dir), "127.0.0.1", 0, cnn=pred.load_cnn(out, 0.5))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            assert json.loads(urllib.request.urlopen(url + "/health").read())["model"]["cnn"] is True
            buf = io.BytesIO()
            sf.write(buf, heart() * 0.5, SR, format="WAV", subtype="PCM_16")
            body = json.loads(urllib.request.urlopen(urllib.request.Request(
                url + "/predict", data=buf.getvalue(), method="POST")).read())
            assert body["cnn_score"] is not None
        finally:
            srv.shutdown()
            srv.server_close()
