"""Tests for data.segmentation_auto, evaluation.segmentation_evaluator and the
pure parts of run_segmentation_eval. Synthetic data only.

    pytest ml/tests/test_segmentation_auto.py -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import run_segmentation_eval as rse
from data.features import FEATURE_NAMES, GROUPS, extract_features
from data.segmentation import Cycle
from data.segmentation_auto import (AUTO_SETTINGS, cycles_to_frame_labels, cycles_to_segments,
                                    estimate_timing, segment_auto, shannon_envelope)
from evaluation.segmentation_evaluator import (compare_cycles, feature_agreement, frame_scores,
                                               sound_detection)

SR = 1000


def heart(hr=75, seconds=20, noise=0.05, sys_s=0.30, jitter=0.02, seed=0, lead=0.4):
    """Synthetic PCG: S1 (130 ms, 60 Hz) and S2 (100 ms, 90 Hz) bursts. Returns (signal, truth)
    where truth is a list of (s1_start, s2_start) in samples."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, noise, int(seconds * SR))
    rr, t, truth = 60.0 / hr, lead, []
    while t + rr < seconds:
        for onset, dur, freq, amp in ((t, 0.13, 60, 1.0), (t + sys_s, 0.10, 90, 0.7)):
            i, m = int(onset * SR), int(dur * SR)
            x[i:i + m] += amp * np.sin(2 * np.pi * freq * np.arange(m) / SR) * np.hanning(m)
        truth.append((int(t * SR), int((t + sys_s) * SR)))
        t += rr * (1 + rng.normal(0, jitter))
    return x, truth


class TestEnvelopeAndTiming:
    """Tests for envelope and timing."""
    def test_envelope_scaling_and_silence(self):
        """Checks that envelope scaling and silence."""
        x, _ = heart()
        env = shannon_envelope(x, SR)
        assert env.shape == x.shape and env.min() >= 0
        assert np.percentile(env, 98) == pytest.approx(1.0)
        assert not shannon_envelope(np.zeros(500), SR).any()

    def test_envelope_rejects_bad_input(self):
        """Checks that envelope rejects bad input."""
        with pytest.raises(ValueError):
            shannon_envelope(np.zeros((3, 3)), SR)
        with pytest.raises(ValueError):
            shannon_envelope(np.array([1.0, np.nan]), SR)

    @pytest.mark.parametrize("hr", [50, 70, 90])
    def test_timing_matches_truth(self, hr):
        """Checks that timing matches truth."""
        x, _ = heart(hr=hr, jitter=0.0)
        rr, sys_s, strength = estimate_timing(shannon_envelope(x, SR), SR)
        assert rr == pytest.approx(60 / hr, abs=0.02)
        assert sys_s == pytest.approx(0.30 + 0.015, abs=0.04)    # peak-to-peak spacing
        assert strength > 0.3

    def test_noise_and_short_signals_have_no_timing(self):
        """Checks that noise and short signals have no timing."""
        rng = np.random.default_rng(0)
        assert estimate_timing(shannon_envelope(rng.normal(size=20000), SR), SR) is None
        assert estimate_timing(shannon_envelope(rng.normal(size=500), SR), SR) is None
        assert estimate_timing(np.zeros(20000), SR) is None


class TestSegmentAuto:
    """Tests for segment auto."""
    @pytest.mark.parametrize("hr", [55, 75, 100])
    def test_finds_the_cycles(self, hr):
        """Checks that finds the cycles."""
        x, truth = heart(hr=hr)
        cycles = segment_auto(x, SR)
        starts = np.array([c.s1_start for c in cycles])
        s2 = np.array([c.s2_start for c in cycles])
        found = sum(np.min(np.abs(starts - t[0])) < 60 for t in truth)
        assert found >= len(truth) - 2 and len(cycles) <= len(truth)
        found2 = sum(np.min(np.abs(s2 - t[1])) < 60 for t in truth)
        assert found2 >= len(truth) - 2

    def test_cycles_are_valid_and_ordered(self):
        """Checks that cycles are valid and ordered."""
        x, _ = heart(hr=80)
        cycles = segment_auto(x, SR)
        assert cycles
        for c in cycles:
            assert c.s1_start < c.systole_start < c.s2_start < c.diastole_start < c.end <= len(x)
            assert not c.truncated and 0.3 <= c.length / SR <= 2.5
        for a, b in zip(cycles, cycles[1:]):
            assert b.s1_start > a.s1_start

    def test_noise_silence_and_short_give_no_cycles(self):
        """Checks that noise silence and short give no cycles."""
        rng = np.random.default_rng(1)
        assert segment_auto(rng.normal(size=20000), SR) == []
        assert segment_auto(np.zeros(20000), SR) == []
        assert segment_auto(heart(seconds=1.5)[0], SR) == []

    def test_robust_to_noise_and_missing_beats(self):
        """Checks that robust to noise and missing beats."""
        x, truth = heart(hr=70, noise=0.25)
        assert len(segment_auto(x, SR)) >= 0.7 * len(truth)
        y, truth = heart(hr=70)
        i = int(truth[8][0] - 50), int(truth[9][0] - 50)          # erase one whole beat
        y[i[0]:i[1]] = 0
        cycles = segment_auto(y, SR)
        assert len(truth) - 4 <= len(cycles) <= len(truth) - 1

    def test_feeds_extract_features(self):
        """Checks that feeds extract features."""
        x, _ = heart(hr=75)
        feats = extract_features(x, segment_auto(x, SR), sr=SR)
        assert list(feats.index) == FEATURE_NAMES and feats.notna().mean() > 0.9

    def test_settings_validation_and_override(self):
        """Checks that settings validation and override."""
        with pytest.raises(KeyError):
            segment_auto(heart()[0], SR, {"nonsense": 1})
        x, _ = heart(hr=75)
        assert len(segment_auto(x, SR, {"max_cycle_s": 0.5})) == 0     # nothing that short
        assert AUTO_SETTINGS["max_cycle_s"] == 2.5                     # defaults not mutated

    def test_deterministic(self):
        """Checks that deterministic."""
        x, _ = heart()
        assert segment_auto(x, SR) == segment_auto(x.copy(), SR)


class TestConversions:
    """Tests for conversions."""
    def test_frame_labels_and_segments_roundtrip(self):
        """Checks that frame labels and segments roundtrip."""
        cy = [Cycle(100, 230, 530, 640, 900)]
        lab = cycles_to_frame_labels(cy, 1000)
        assert (lab[:100] == 0).all() and (lab[100:230] == 1).all() and (lab[230:530] == 2).all()
        assert (lab[530:640] == 3).all() and (lab[640:900] == 4).all() and (lab[900:] == 0).all()
        segs = cycles_to_segments(cy, 1000)
        assert [s.state for s in segs] == ["S1", "systole", "S2", "diastole"]
        assert segs[0].start == pytest.approx(0.1) and segs[-1].end == pytest.approx(0.9)

    def test_clipping(self):
        """Checks that clipping."""
        lab = cycles_to_frame_labels([Cycle(-5, 10, 20, 30, 5000)], 100)
        assert lab.shape == (100,) and lab[0] == 1 and lab[-1] == 4


class TestMetrics:
    """Tests for metrics."""
    def test_identical_segmentations_score_one(self):
        """Checks that identical segmentations score one."""
        cy = [Cycle(100, 230, 530, 640, 900), Cycle(900, 1030, 1330, 1440, 1700)]
        out = compare_cycles(cy, cy, 2000, 1000)
        for k in ("accuracy", "coverage", "S1_f1", "systole_f1", "S2_f1", "diastole_f1",
                  "s1_se", "s1_ppv", "s2_se", "s2_ppv"):
            assert out[k] == pytest.approx(1.0), k

    def test_shift_and_missing(self):
        """Checks that shift and missing."""
        ref = [Cycle(100, 230, 530, 640, 900), Cycle(900, 1030, 1330, 1440, 1700)]
        est = [Cycle(150, 280, 580, 690, 900)]                       # first cycle, 50 ms late
        out = compare_cycles(ref, est, 2000, 1000, tol_s=0.1)
        assert out["s1_se"] == 0.5 and out["s1_ppv"] == 1.0          # found 1 of 2, no false ones
        assert out["coverage"] < 0.6
        assert compare_cycles(ref, est, 2000, 1000, tol_s=0.04)["s1_se"] == 0.0

    def test_frame_scores_values(self):
        """Checks that frame scores values."""
        ref = np.array([1, 1, 2, 2, 0])
        est = np.array([1, 2, 2, 2, 1])
        out = frame_scores(ref, est)
        assert out["accuracy"] == pytest.approx(0.75) and out["coverage"] == 1.0
        assert out["S1_precision"] == 1.0 and out["S1_recall"] == 0.5
        assert out["systole_precision"] == pytest.approx(2 / 3)       # the frame outside the reference is ignored
        assert np.isnan(out["S2_f1"])
        with pytest.raises(ValueError):
            frame_scores(ref, est[:3])

    def test_sound_detection_one_to_one(self):
        """Checks that sound detection one to one."""
        ref = [Cycle(100, 150, 300, 350, 600)]
        est = [Cycle(100, 150, 300, 350, 600), Cycle(105, 150, 300, 350, 600)]   # a duplicate
        out = sound_detection(ref, est, 50)
        assert out["s1_se"] == 1.0 and out["s1_ppv"] == 0.5          # one hit, one false
        assert np.isnan(sound_detection([], est, 50)["s1_se"])

    def test_feature_agreement(self):
        """Checks that feature agreement."""
        rng = np.random.default_rng(0)
        idx = [f"r{i}" for i in range(60)]
        ref = pd.DataFrame(rng.normal(size=(60, 4)), index=idx, columns=list("abcd"))
        same = feature_agreement(ref, ref.copy(), {"g1": ["a", "b"], "g2": ["c", "d"]})
        assert same.loc["all", "median_spearman"] == pytest.approx(1.0)
        assert same.loc["all", "median_norm_abs_diff"] == 0.0
        noisy = ref + rng.normal(0, 3, ref.shape)
        noisy.loc[idx[:30], "a"] = np.nan
        out = feature_agreement(ref, noisy, {"g1": ["a", "b"], "g2": ["c", "d"]})
        assert out.loc["all", "median_spearman"] < 0.6
        assert out.loc["g1", "n_features_scored"] == 2
        with pytest.raises(ValueError):
            feature_agreement(ref, ref.iloc[:10], {"g": ["a"]})


class TestRunnerPureParts:
    """Tests for runner pure parts."""
    def _frames(self, n=80):
        """Helper: frames."""
        rng = np.random.default_rng(0)
        y = np.tile([0, 1], n // 2)
        g = np.repeat(["a", "c", "d", "e"], n // 4)
        base = rng.normal(size=(n, len(FEATURE_NAMES)))
        base[:, 0] += 2.0 * y
        frames = {k: pd.DataFrame(base + (rng.normal(0, s, base.shape)), columns=FEATURE_NAMES,
                                  index=[f"r{i}" for i in range(n)])
                  for k, s in (("hand", 0.0), ("springer", 0.2), ("auto", 1.5))}
        frames["auto"].iloc[:5] = np.nan                                  # five failures
        return frames, y, g

    def test_classification_degradation(self):
        """Checks that classification degradation."""
        frames, y, g = self._frames()
        out = rse.classification_degradation(frames, y, g, {"n_estimators": 10})
        assert list(out.index) == ["hand->hand", "hand->springer", "hand->auto", "auto->auto",
                                   "springer->springer"]
        assert out.loc["hand->hand", "n_scored"] == 80 and out.loc["hand->auto", "n_scored"] == 75
        assert out.loc["hand->hand", "auc"] > 0.85
        assert out.loc["hand->auto", "auc"] <= out.loc["hand->springer", "auc"] + 1e-9
        assert out.loc["hand->auto", "hand_same_rows_auc"] > 0.8

    def test_detection_share(self):
        """Checks that detection share."""
        t = pd.DataFrame({"recording_id": list("wxyz"), "sub_db": ["a", "a", "c", "c"],
                          "auto_vs_hand.s1_se": [1, 0.5, 1, np.nan],
                          "auto_vs_hand.s2_se": [1, 0.5, 0.95, np.nan],
                          "n_cycles_auto": [10, 5, 8, 0]})
        out = rse.detection_share(t)
        assert out.loc["a", "share_well_segmented"] == 0.5
        assert out.loc["c", "share_no_cycles"] == 0.5 and out.loc["ALL", "n"] == 4

    def test_select_recordings_is_development_only_and_reproducible(self):
        """Checks that select recordings is development only and reproducible."""
        feats = pd.DataFrame({"recording_id": [f"{d}{i}" for d in "acb" for i in range(30)],
                              "sub_db": np.repeat(list("acb"), 30),
                              "label": np.tile([0, 1], 45)})
        master = feats.assign(wav_path="x")
        a = rse.select_recordings(feats, master, ("a", "c"), 10, 0)
        b = rse.select_recordings(feats, master, ("a", "c"), 10, 0)
        assert a.equals(b) and set(a["sub_db"]) == {"a", "c"} and len(a) == 20
        assert len(rse.select_recordings(feats, master, ("a", "c"), None, 0)) == 60


class TestOverlap:
    """Tests for overlap."""
    def test_fast_rhythm_with_wide_sounds_keeps_cycles(self):
        """Checks that fast rhythm with wide sounds keeps cycles."""
        x, truth = heart(hr=115, sys_s=0.22)                    # S1 and S2 nearly touch
        cycles = segment_auto(x, SR, {"edge_fraction": 0.03})
        assert len(cycles) >= 0.8 * len(truth)
        for c in cycles:
            assert c.s1_start < c.systole_start < c.s2_start < c.diastole_start < c.end

    def test_resolve_overlap(self):
        """Checks that resolve overlap."""
        from data.segmentation_auto import _resolve_overlap
        env = np.array([0, 1, 3, 1, 0.2, 1, 3, 1, 0], dtype=float)
        assert _resolve_overlap(env, 2, 6, 3, 5) == (3, 5)        # no overlap: unchanged
        left, right = _resolve_overlap(env, 2, 6, 6, 2)           # overlap: split at the valley
        assert (left, right) == (4, 5)
