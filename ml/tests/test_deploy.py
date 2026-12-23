"""Tests for the deployable model: model_bundle, predict, build_auto_features and
the export-model stage of run_train. Synthetic data only.

    pytest ml/tests/test_deploy.py -q
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from scipy.signal import resample_poly

import config as cfg
import predict as pred
import run_train
from data.features import FEATURE_NAMES
from data.segmentation_auto import AUTO_SETTINGS
from export.model_bundle import BUNDLE_FORMAT, load_bundle, save_bundle
from models.adaboost_abstain import AdaBoostAbstain
from pipeline import build_auto_features as baf
from pipeline import training_pipeline as tp

SR = 1000


def heart(hr=75, seconds=20, noise=0.05, sys_s=0.30, seed=0):
    """Helper: heart."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, noise, int(seconds * SR))
    rr, t = 60.0 / hr, 0.4
    while t + rr < seconds:
        for onset, dur, freq, amp in ((t, 0.13, 60, 1.0), (t + sys_s, 0.10, 90, 0.7)):
            i, m = int(onset * SR), int(dur * SR)
            x[i:i + m] += amp * np.sin(2 * np.pi * freq * np.arange(m) / SR) * np.hanning(m)
        t += rr
    return x


def trained_model(seed=0, n=200):
    """Helper: trained model."""
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], n // 2)
    X = rng.normal(size=(n, len(FEATURE_NAMES)))
    X[:, 0] += 1.5 * y
    return AdaBoostAbstain(n_estimators=10).fit(X, y)


@pytest.fixture()
def bundle_dir(tmp_path):
    """Fixture: bundle dir."""
    return save_bundle(
        tmp_path / "bundle", trained_model(), FEATURE_NAMES, 0.4,
        preprocessing={"target_sr": 1000, "bandpass_hz": [25.0, 400.0], "normalization": "iqr",
                       "version": "v1"},
        segmentation={"method": "envelope_auto_v1", "settings": dict(AUTO_SETTINGS)},
        min_cycles=2, min_duration_s=5.0, unsure_margin=0.0, info={"note": "test"})


class TestBundle:
    """Tests for bundle."""
    def test_roundtrip_predicts_identically(self, bundle_dir):
        """Checks that roundtrip predicts identically."""
        b = load_bundle(bundle_dir)
        X = np.random.default_rng(1).normal(size=(30, len(FEATURE_NAMES)))
        np.testing.assert_allclose(b.model.predict_proba(X), trained_model().predict_proba(X))
        assert b.feature_names == FEATURE_NAMES and b.threshold == 0.4 and b.info["note"] == "test"

    def test_tampered_model_is_detected(self, bundle_dir):
        """Checks that tampered model is detected."""
        path = bundle_dir / "model.json"
        spec = json.loads(path.read_text())
        spec["bias"] += 1.0
        path.write_text(json.dumps(spec))
        with pytest.raises(ValueError, match="checksum"):
            load_bundle(bundle_dir)

    def test_errors(self, tmp_path, bundle_dir):
        """Checks that errors."""
        with pytest.raises(FileNotFoundError, match="export-model"):
            load_bundle(tmp_path / "nothing")
        meta = json.loads((bundle_dir / "bundle.json").read_text())
        meta["format"] = BUNDLE_FORMAT + 1
        (bundle_dir / "bundle.json").write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="unsupported"):
            load_bundle(bundle_dir)
        model = trained_model()
        common = dict(preprocessing={}, segmentation={}, min_cycles=2, min_duration_s=5)
        with pytest.raises(ValueError, match="features"):
            save_bundle(tmp_path / "b1", model, FEATURE_NAMES[:5], 0.4, **common)
        with pytest.raises(ValueError, match="threshold"):
            save_bundle(tmp_path / "b2", model, FEATURE_NAMES, 1.4, **common)


class TestPredict:
    """Tests for predict."""
    def test_heartbeat_gives_a_label_with_diagnostics(self, bundle_dir):
        """Checks that heartbeat gives a label with diagnostics."""
        b = load_bundle(bundle_dir)
        r = pred.predict_signal(heart(hr=75), SR, b)
        assert r.label in ("normal", "abnormal") and 0 <= r.score <= 1 and r.reason == ""
        assert r.n_cycles >= 15 and abs(r.heart_rate_bpm - 75) < 5 and r.duration_s == 20
        assert r.label == ("abnormal" if r.score > 0.4 else "normal")
        assert set(r.to_dict()) == {"label", "score", "threshold", "reason", "n_cycles",
                                    "heart_rate_bpm", "duration_s", "cnn_score"}
        assert r.cnn_score is None

    def test_other_sampling_rate_is_resampled(self, bundle_dir):
        """Checks that other sampling rate is resampled."""
        b = load_bundle(bundle_dir)
        x = heart(hr=75)
        r1 = pred.predict_signal(x, SR, b)
        r2 = pred.predict_signal(resample_poly(x, 4, 1), 4 * SR, b)
        assert r2.label != "unsure" and abs(r1.heart_rate_bpm - r2.heart_rate_bpm) < 3

    def test_unsure_cases(self, bundle_dir):
        """Checks that unsure cases."""
        b = load_bundle(bundle_dir)
        short = pred.predict_signal(heart(seconds=3), SR, b)
        assert short.label == "unsure" and "at least" in short.reason and short.score is None
        noise = pred.predict_signal(np.random.default_rng(0).normal(size=20000), SR, b)
        assert noise.label == "unsure" and "retake" in noise.reason
        assert pred.predict_signal(np.zeros(20000), SR, b).label == "unsure"
        wide = load_bundle(bundle_dir)
        wide.unsure_margin = 1.0                                  # everything within the band
        close = pred.predict_signal(heart(), SR, wide)
        assert close.label == "unsure" and close.score is not None and "threshold" in close.reason

    def test_bad_input(self, bundle_dir):
        """Checks that bad input."""
        b = load_bundle(bundle_dir)
        with pytest.raises(ValueError):
            pred.predict_signal(np.zeros((10, 2)), SR, b)
        with pytest.raises(ValueError):
            pred.predict_signal(np.array([]), SR, b)
        with pytest.raises(ValueError):
            pred.predict_signal(np.array([1.0, np.nan]), SR, b)

    def test_deterministic_and_file_matches_signal(self, bundle_dir, tmp_path):
        """Checks that deterministic and file matches signal."""
        b = load_bundle(bundle_dir)
        x = heart(seed=3)
        sf.write(tmp_path / "t.wav", x * 0.5, SR, subtype="PCM_16")
        a = pred.predict_file(tmp_path / "t.wav", b)
        assert a == pred.predict_file(tmp_path / "t.wav", b)
        clip, sr = sf.read(tmp_path / "t.wav")
        assert a == pred.predict_signal(clip, sr, b)
        with pytest.raises(FileNotFoundError):
            pred.predict_file(tmp_path / "missing.wav", b)
        (tmp_path / "bad.wav").write_text("not audio")
        with pytest.raises(ValueError, match="cannot read"):
            pred.predict_file(tmp_path / "bad.wav", b)

    def test_stereo_uses_first_channel(self, bundle_dir, tmp_path):
        """Checks that stereo uses first channel."""
        b = load_bundle(bundle_dir)
        x = heart()
        sf.write(tmp_path / "s.wav", np.column_stack([x, np.zeros_like(x)]) * 0.5, SR)
        sf.write(tmp_path / "m.wav", x * 0.5, SR)
        assert pred.predict_file(tmp_path / "s.wav", b) == pred.predict_file(tmp_path / "m.wav", b)

    def test_golden_roundtrip(self, bundle_dir, tmp_path):
        """Checks that golden roundtrip."""
        sf.write(tmp_path / "g.wav", heart() * 0.5, SR, subtype="PCM_16")
        b = load_bundle(bundle_dir)
        golden = pred.write_golden(b, tmp_path / "g.wav", seconds=12)
        assert (golden / "golden.wav").exists() and (golden / "expected.json").exists()
        res = pred.check_golden(load_bundle(bundle_dir))
        assert res == {"label_match": True, "score_difference": 0.0, "n_cycles_match": True}
        with pytest.raises(FileNotFoundError):
            pred.check_golden(load_bundle(save_bundle(
                tmp_path / "nogold", trained_model(), FEATURE_NAMES, 0.4, preprocessing={},
                segmentation={}, min_cycles=2, min_duration_s=5)))

    def test_cli(self, bundle_dir, tmp_path, capsys):
        """Checks that cli."""
        sf.write(tmp_path / "t.wav", heart() * 0.5, SR, subtype="PCM_16")
        assert pred.main([str(tmp_path / "t.wav"), "--bundle", str(bundle_dir)]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["label"] in ("normal", "abnormal")
        assert pred.main([str(tmp_path / "none.wav"), "--bundle", str(bundle_dir)]) == 2


class TestAutoFeatures:
    """Tests for auto features."""
    def test_features_from_signal(self):
        """Checks that features from signal."""
        feats, n = baf.features_from_signal(heart(), SR)
        assert list(feats.index) == FEATURE_NAMES and n >= 15

    def test_failure_is_reported_with_reason(self):
        """Checks that failure is reported with reason."""
        with pytest.raises(baf.RecordingFailure) as exc:
            baf.features_from_signal(np.random.default_rng(0).normal(size=20000), SR)
        assert exc.value.reason == "no_complete_cycles"

    def test_fingerprint_changes_with_settings(self, monkeypatch):
        """Checks that fingerprint changes with settings."""
        before = baf.fingerprint()
        monkeypatch.setitem(cfg.SEGMENTATION, "auto", {"edge_fraction": 0.2})
        assert baf.fingerprint() != before
        assert baf.auto_settings()["edge_fraction"] == 0.2

    def test_resume_check_refuses_mixed_settings(self, tmp_path, monkeypatch):
        """Checks that resume check refuses mixed settings."""
        paths = [tmp_path / n for n in ("f.csv", "x.csv", "m.json")]
        baf.prepare_outputs(*paths, force=False)
        monkeypatch.setitem(cfg.SEGMENTATION, "auto", {"edge_fraction": 0.2})
        with pytest.raises(SystemExit):
            baf.prepare_outputs(*paths, force=False)
        baf.prepare_outputs(*paths, force=True)                   # --force starts over


def synthetic_table(seed=0):
    """Helper: synthetic table."""
    rng = np.random.default_rng(seed)
    rows = []
    for g, n in {"a": 90, "b": 40, "c": 30, "d": 40, "e": 120, "f": 50}.items():
        y = np.tile([0, 1], n // 2)
        X = rng.normal(size=(n, len(FEATURE_NAMES)))
        X[:, 0] += 1.5 * y
        frame = pd.DataFrame(X, columns=FEATURE_NAMES)
        frame.insert(0, "n_cycles", 10)
        frame.insert(0, "sqi_flag", 1)
        frame.insert(0, "label", y)
        frame.insert(0, "sub_db", g)
        frame.insert(0, "recording_id", [f"{g}{i:04d}" for i in range(n)])
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


class TestExportStage:
    """Tests for export stage."""
    @pytest.fixture()
    def workspace(self, tmp_path, monkeypatch):
        """Fixture: workspace."""
        out = tmp_path / "outputs"
        out.mkdir()
        monkeypatch.setattr(cfg, "OUTPUT_DIR", out)
        monkeypatch.setattr(cfg, "ML_DIR", tmp_path / "ml")
        synthetic_table().to_csv(out / cfg.TRAINING["features_file"], index=False)
        synthetic_table(1).to_csv(out / "features_other.csv", index=False)
        small = copy.deepcopy(cfg.TRAINING)
        small["adaboost"]["n_estimators"] = 8
        monkeypatch.setattr(cfg, "TRAINING", small)
        return out

    def test_threshold_from_within_database(self, workspace):
        """Checks that threshold from within database."""
        small = cfg.TRAINING
        data = tp.load_feature_table(workspace / small["features_file"],
                                     small["development_groups"], "b")
        t = tp.threshold_from_within_database(data, small)
        assert 0.0 <= t <= 1.0
        assert t == tp.threshold_from_within_database(data, small)

    def test_full_export_workflow(self, workspace, tmp_path, capsys):
        """Checks that full export workflow."""
        assert run_train.main(["--stage", "adaboost", "--run-name", "R", "--quiet"]) == 0
        sf.write(tmp_path / "g.wav", heart() * 0.5, SR, subtype="PCM_16")
        assert run_train.main(["--stage", "export-model", "--run-name", "R",
                               "--golden-wav", str(tmp_path / "g.wav")]) == 0
        bundle = load_bundle(tmp_path / "ml" / "artifacts" / cfg.DEPLOY["bundle_name"])
        assert bundle.info["trained_on_databases"].keys() == set("acdef")      # no holdout
        assert bundle.info["holdout_included"] is False
        assert bundle.info["threshold_source"] == "within_db"
        assert pred.check_golden(bundle)["label_match"]
        assert pred.main([str(tmp_path / "g.wav"), "--bundle", str(bundle.folder)]) == 0

    def test_options_and_refusals(self, workspace, tmp_path):
        """Checks that options and refusals."""
        run_train.main(["--stage", "adaboost", "--run-name", "R", "--quiet"])
        assert run_train.main(["--stage", "export-model", "--run-name", "R", "--threshold",
                               "0.37"]) == 0
        b = load_bundle(tmp_path / "ml" / "artifacts" / cfg.DEPLOY["bundle_name"])
        assert b.threshold == pytest.approx(0.37) and b.info["threshold_source"] == "0.37"
        assert run_train.main(["--stage", "export-model", "--run-name", "R", "--threshold",
                               "abc"]) == 2
        assert run_train.main(["--stage", "export-model", "--run-name", "R", "--threshold",
                               "1.5"]) == 2
        # holdout data cannot be used for the final model before the holdout test
        assert run_train.main(["--stage", "export-model", "--run-name", "R",
                               "--include-holdout"]) == 2
        # feature table must match the one the run was made with
        assert run_train.main(["--stage", "export-model", "--run-name", "R", "--features-file",
                               "features_other.csv"]) == 2

    def test_include_holdout_after_the_holdout_test(self, workspace, tmp_path):
        """Checks that include holdout after the holdout test."""
        run_train.main(["--stage", "adaboost", "--run-name", "R", "--quiet"])
        assert run_train.main(["--stage", "holdout", "--run-name", "R", "--confirm-final",
                               "--model", "adaboost"]) == 0
        assert run_train.main(["--stage", "export-model", "--run-name", "R",
                               "--include-holdout", "--threshold", "0.5"]) == 0
        b = load_bundle(tmp_path / "ml" / "artifacts" / cfg.DEPLOY["bundle_name"])
        assert "b" in b.info["trained_on_databases"] and b.info["holdout_included"] is True

    def test_features_file_option_in_other_stages(self, workspace):
        """Checks that features file option in other stages."""
        assert run_train.main(["--stage", "adaboost", "--run-name", "O", "--quiet",
                               "--features-file", "features_other.csv"]) == 0
        saved = tp.read_json(workspace / "runs" / "O" / "run_settings.json")
        assert saved["features_file"] == "features_other.csv"


class TestLineEndings:
    """A bundle must load on every operating system, whatever git did to its line endings."""

    def test_loads_after_unix_or_windows_line_endings(self, bundle_dir):
        """Checks that loads after unix or windows line endings."""
        for path in (bundle_dir / "model.json", bundle_dir / "bundle.json"):
            raw = path.read_bytes()
            assert b"\r\n" not in raw                                  # always written with \n
        model = bundle_dir / "model.json"
        model.write_bytes(model.read_bytes().replace(b"\n", b"\r\n"))   # what Windows git checkout does
        assert load_bundle(bundle_dir).threshold == 0.4
        model.write_bytes(model.read_bytes().replace(b"\r\n", b"\n"))
        assert load_bundle(bundle_dir).threshold == 0.4

    def test_bundle_written_on_windows_before_the_fix_still_loads(self, bundle_dir):
        """Old bundles recorded the checksum of the CRLF file; git later stored it with LF."""
        import hashlib
        model = bundle_dir / "model.json"
        crlf = model.read_bytes().replace(b"\n", b"\r\n")
        meta = json.loads((bundle_dir / "bundle.json").read_text())
        meta["model_sha256"] = hashlib.sha256(crlf).hexdigest()
        (bundle_dir / "bundle.json").write_text(json.dumps(meta))
        assert load_bundle(bundle_dir).threshold == 0.4               # model.json itself is LF

    def test_real_changes_are_still_detected_whatever_the_line_endings(self, bundle_dir):
        """Checks that real changes are still detected whatever the line endings."""
        model = bundle_dir / "model.json"
        spec = json.loads(model.read_text())
        spec["bias"] += 0.5
        model.write_bytes(json.dumps(spec, indent=1).replace("\n", "\r\n").encode())
        with pytest.raises(ValueError, match="checksum"):
            load_bundle(bundle_dir)
