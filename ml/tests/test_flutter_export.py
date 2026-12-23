"""Tests for export/flutter_export.py. Synthetic data only.

    pytest ml/tests/test_flutter_export.py -q
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import soundfile as sf

import predict as pred
from data.features import FEATURE_NAMES
from data.segmentation_auto import AUTO_SETTINGS
from export import flutter_export as fe
from export.model_bundle import load_bundle, save_bundle
from models.adaboost_abstain import AdaBoostAbstain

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


@pytest.fixture()
def bundle_dir(tmp_path):
    """Fixture: bundle dir."""
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 150)
    X = rng.normal(size=(300, len(FEATURE_NAMES)))
    X[:, 0] += 1.5 * y
    X[:, 5] -= 1.0 * y
    X[rng.random(X.shape) < 0.05] = np.nan
    return save_bundle(
        tmp_path / "bundle", AdaBoostAbstain(n_estimators=30).fit(X, y), FEATURE_NAMES, 0.4,
        preprocessing={"target_sr": 1000, "bandpass_hz": [25.0, 400.0], "normalization": "iqr",
                       "version": "v1"},
        segmentation={"method": "envelope_auto_v1", "settings": dict(AUTO_SETTINGS)},
        min_cycles=2, min_duration_s=5.0)


def test_independent_scorer_equals_the_model(bundle_dir):
    """The documented rule, applied to model.json only, reproduces predict_proba exactly."""
    bundle = load_bundle(bundle_dir)
    spec = json.loads((bundle_dir / "model.json").read_text())
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, len(FEATURE_NAMES)))
    X[rng.random(X.shape) < 0.1] = np.nan
    proba = bundle.model.predict_proba(X)[:, 1]
    decision = bundle.model.decision_function(X)
    for row, p, d in zip(X, proba, decision):
        out = fe.score_from_spec(spec, [None if math.isnan(v) else float(v) for v in row])
        assert out["probability"] == pytest.approx(p, abs=1e-12)
        assert out["decision_function"] == pytest.approx(d, abs=1e-12)
    with pytest.raises(ValueError, match="expected"):
        fe.score_from_spec(spec, [0.0] * 5)


def test_threshold_rule_is_greater_or_equal(bundle_dir):
    """Checks that threshold rule is greater or equal."""
    spec = json.loads((bundle_dir / "model.json").read_text())
    s = spec["stumps"][0]
    row = [None] * spec["n_features"]
    row[s["feature"]] = s["threshold"]                       # exactly on the cut
    on = fe.score_from_spec(spec, row)["decision_function"]
    row[s["feature"]] = np.nextafter(s["threshold"], -np.inf)
    below = fe.score_from_spec(spec, row)["decision_function"]
    assert on - below == pytest.approx(2 * s["alpha"])


def test_test_vectors_file(bundle_dir, tmp_path):
    """Checks that test vectors file."""
    bundle = load_bundle(bundle_dir)
    path = fe.export_test_vectors(bundle, tmp_path / "v.json", n=20)
    doc = json.loads(path.read_text())
    assert doc["tolerance"] == 1e-9 and len(doc["cases"]) == 20 + 3 + 5
    spec = json.loads((bundle_dir / "model.json").read_text())
    for case in doc["cases"]:
        assert len(case["features"]) == 124
        got = fe.score_from_spec(spec, case["features"])
        assert got["probability"] == pytest.approx(case["probability"], abs=1e-9)
        assert case["label"] == ("abnormal" if case["probability"] > doc["threshold"] else "normal")
    assert any(all(v is None for v in c["features"]) for c in doc["cases"])     # all-missing row
    assert any(None in c["features"] and any(v is not None for v in c["features"])
               for c in doc["cases"])                                          # partly missing
    assert json.loads(path.read_text()) == doc                                 # valid JSON, no NaN


def test_stage_golden(bundle_dir, tmp_path):
    """Checks that stage golden."""
    bundle = load_bundle(bundle_dir)
    sf.write(tmp_path / "g.wav", heart() * 0.5, SR, subtype="PCM_16")
    path = fe.export_stage_golden(bundle, tmp_path / "g.wav", tmp_path / "s.json")
    doc = json.loads(path.read_text())
    assert len(doc["preprocessed"]["head"]) == 2000 and len(doc["cycles"]["items"]) >= 15
    assert set(doc["features"]["values"]) == set(FEATURE_NAMES)
    clip, sr = sf.read(tmp_path / "g.wav")
    result = pred.predict_signal(clip, sr, bundle)
    assert doc["score"] == pytest.approx(result.score) and doc["label"] == result.label
    spec = json.loads((bundle_dir / "model.json").read_text())
    row = [doc["features"]["values"][k] for k in doc["features"]["values"]]
    names = bundle.feature_names
    row = [doc["features"]["values"][k] for k in names]
    assert fe.score_from_spec(spec, row)["probability"] == pytest.approx(doc["score"], abs=1e-9)
    sf.write(tmp_path / "short.wav", heart(seconds=2) * 0.5, SR)
    with pytest.raises(ValueError, match="no features"):
        fe.export_stage_golden(bundle, tmp_path / "short.wav", tmp_path / "x.json")


def test_hand_over_folder_and_cli(bundle_dir, tmp_path, capsys):
    """Checks that hand over folder and cli."""
    sf.write(tmp_path / "g.wav", heart() * 0.5, SR, subtype="PCM_16")
    pred.write_golden(load_bundle(bundle_dir), tmp_path / "g.wav")
    assert fe.main([str(bundle_dir)]) == 0
    out = bundle_dir / "flutter"
    assert {p.name for p in out.iterdir()} == {"model.json", "adaboost_test_vectors.json",
                                               "stages_golden.json"}
    assert (out / "model.json").read_text() == (bundle_dir / "model.json").read_text()
    assert fe.main([str(tmp_path / "nothing")]) == 2
