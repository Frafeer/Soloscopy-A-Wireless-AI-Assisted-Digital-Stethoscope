"""Tests for models.ensemble (numpy and pandas only; runs anywhere).

Run from the repository root::

    pytest ml/tests/test_ensemble.py -q
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix

from models.ensemble import (PotesEnsemble, RELEASED_THRESHOLDS, aggregate_cycle_scores,
                             align_scores, se_sp_macc, tune_thresholds)


def random_scores(n: int = 200, seed: int = 0, quality: float = 1.0):
    """Two noisy scorers of a label; a larger quality separates classes more."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    a = 1 / (1 + np.exp(-(quality * (y - 0.4) * 2 + rng.normal(0, 1, n))))
    c = 1 / (1 + np.exp(-(quality * (y - 0.4) * 2 + rng.normal(0, 1, n))))
    return a, c, y


# -------------------------------------------------------------- aggregation
def test_aggregation_methods_on_hand_computed_values():
    """Checks that aggregation methods on hand computed values."""
    ids = ["r1", "r1", "r1", "r2", "r2", "r3"]
    s = [0.1, 0.2, 0.9, 0.4, 0.6, 0.7]
    assert aggregate_cycle_scores(s, ids, "mean").to_dict() == pytest.approx(
        {"r1": 0.4, "r2": 0.5, "r3": 0.7})
    assert aggregate_cycle_scores(s, ids, "median").to_dict() == pytest.approx(
        {"r1": 0.2, "r2": 0.5, "r3": 0.7})
    assert aggregate_cycle_scores(s, ids, "max").to_dict() == pytest.approx(
        {"r1": 0.9, "r2": 0.6, "r3": 0.7})
    frac = aggregate_cycle_scores(s, ids, "fraction", cycle_threshold=0.5)
    assert frac.to_dict() == pytest.approx({"r1": 1 / 3, "r2": 0.5, "r3": 1.0})
    custom = aggregate_cycle_scores(s, ids, lambda v: float(v.min()))
    assert custom.to_dict() == pytest.approx({"r1": 0.1, "r2": 0.4, "r3": 0.7})


def test_aggregation_keeps_first_appearance_order_and_validates_input():
    """Checks that aggregation keeps first appearance order and validates input."""
    out = aggregate_cycle_scores([0.1, 0.2, 0.3], ["z", "a", "z"])
    assert list(out.index) == ["z", "a"]
    with pytest.raises(ValueError):
        aggregate_cycle_scores([0.1, np.nan], ["a", "a"])
    with pytest.raises(ValueError):
        aggregate_cycle_scores([0.1, 0.2], ["a"])
    with pytest.raises(ValueError):
        aggregate_cycle_scores([0.1], ["a"], "bogus")


# ------------------------------------------------------------------ metrics
def test_se_sp_macc_matches_scikit_learn_and_handles_weights():
    """Checks that se sp macc matches scikit learn and handles weights."""
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = np.where(rng.random(300) < 0.8, y, 1 - y)
    tn, fp, fn, tp = confusion_matrix(y, p).ravel()
    se, sp, macc = se_sp_macc(y, p)
    assert se == pytest.approx(tp / (tp + fn)) and sp == pytest.approx(tn / (tn + fp))
    assert macc == pytest.approx((se + sp) / 2)
    # integer weights equal repeating the rows
    w = rng.integers(1, 4, 300)
    rep = np.repeat(np.arange(300), w)
    assert se_sp_macc(y, p, w) == pytest.approx(se_sp_macc(y[rep], p[rep]))
    with pytest.raises(ValueError):
        se_sp_macc([0, 0, 0], [0, 1, 0])


# ------------------------------------------------------------------- tuning
def brute_force(a, c, y, grid, w=None):
    """Reference search: evaluate every pair, apply the documented tie rule."""
    w = np.ones(len(y)) if w is None else w
    best = None
    for i, j in itertools.product(range(len(grid)), repeat=2):
        pred = ((a > grid[i]) | (c > grid[j])).astype(int)
        se, sp, macc = se_sp_macc(y, pred, w)
        key = (round(macc, 12), round(se, 12))
        if best is None or key > best[0]:
            best = (key, i, j, se, sp, macc)
    return best


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_exhaustive_search_equals_brute_force(seed):
    """Checks that exhaustive search equals brute force."""
    a, c, y = random_scores(n=120, seed=seed, quality=0.8)
    grid = np.append(np.linspace(0, 1, 21), np.inf)
    result = tune_thresholds(a, c, y, grid=grid)
    _, i, j, se, sp, macc = brute_force(a, c, y, grid)
    assert (result.thr_abn, result.thr_cnn) == (grid[i], grid[j])
    assert (result.se, result.sp, result.macc) == pytest.approx((se, sp, macc))
    # every cell of the surface matches the brute-force score
    for (p, q) in [(0, 0), (3, 7), (10, 10), (21, 5), (5, 21), (21, 21)]:
        pred = ((a > grid[p]) | (c > grid[q])).astype(int)
        assert result.surface[p, q] == pytest.approx(se_sp_macc(y, pred)[2])


def test_weighted_search_equals_brute_force_and_duplication():
    """Checks that weighted search equals brute force and duplication."""
    a, c, y = random_scores(n=100, seed=4, quality=0.8)
    w = np.random.default_rng(4).integers(1, 4, 100)
    grid = np.append(np.linspace(0, 1, 21), np.inf)
    weighted = tune_thresholds(a, c, y, grid=grid, sample_weight=w)
    _, i, j, *_ = brute_force(a, c, y, grid, w.astype(float))
    assert (weighted.thr_abn, weighted.thr_cnn) == (grid[i], grid[j])
    rep = np.repeat(np.arange(100), w)
    dup = tune_thresholds(a[rep], c[rep], y[rep], grid=grid)
    assert (dup.thr_abn, dup.thr_cnn, dup.macc) == pytest.approx(
        (weighted.thr_abn, weighted.thr_cnn, weighted.macc))


def test_perfect_scores_reach_macc_one_with_highest_sensitivity_tie_break():
    """Checks that perfect scores reach macc one with highest sensitivity tie break."""
    y = np.array([0] * 20 + [1] * 20)
    a = np.where(y == 1, 0.9, 0.1)
    c = np.where(y == 1, 0.8, 0.2)
    result = tune_thresholds(a, c, y)
    assert result.macc == pytest.approx(1.0) and result.se == pytest.approx(1.0)
    # one of the two models alone is already enough; the first grid pair wins ties
    assert result.thr_abn < 0.9 and (result.thr_abn >= 0.1 or result.thr_cnn >= 0.2)


def test_uninformative_second_model_is_switched_off():
    """Checks that uninformative second model is switched off."""
    rng = np.random.default_rng(7)
    y = (rng.random(400) < 0.3).astype(int)
    a = np.where(y == 1, rng.beta(5, 2, 400), rng.beta(2, 5, 400))      # informative
    c = rng.random(400)                                                  # noise
    result = tune_thresholds(a, c, y)
    ens_only_a = max(tune_thresholds(a, np.zeros(400), y).macc, 0)
    assert result.macc >= ens_only_a - 1e-12
    assert result.macc < 0.95


def test_search_is_fast_at_realistic_size():
    """Checks that search is fast at realistic size."""
    a, c, y = random_scores(n=3000, seed=9)
    start = time.time()
    tune_thresholds(a, c, y)
    assert time.time() - start < 5


def test_tuning_rejects_bad_inputs():
    """Checks that tuning rejects bad inputs."""
    a, c, y = random_scores(n=50)
    with pytest.raises(ValueError):
        tune_thresholds(a, c, np.zeros(50))                       # one class
    with pytest.raises(ValueError):
        tune_thresholds(a[:-1], c, y)                             # length mismatch
    bad = a.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError):
        tune_thresholds(bad, c, y)
    with pytest.raises(ValueError):
        tune_thresholds(a, c, y, sample_weight=-np.ones(50))


# ------------------------------------------------------------- the OR rule
def test_or_rule_is_strict_and_inf_switches_a_model_off():
    """Checks that or rule is strict and inf switches a model off."""
    ids = list("abcd")
    a = pd.Series([0.5, 0.4, 0.1, 0.1], index=ids)
    c = pd.Series([0.1, 0.4, 0.5, 0.1], index=ids)
    ens = PotesEnsemble(thr_abn=0.4, thr_cnn=0.4)
    assert ens.predict(a, c).to_dict() == {"a": 1, "b": 0, "c": 1, "d": 0}   # 0.4 is not > 0.4
    assert PotesEnsemble(np.inf, 0.4).predict(a, c).to_dict() == {"a": 0, "b": 0, "c": 1, "d": 0}
    assert PotesEnsemble(0.4, np.inf).predict(a, c).to_dict() == {"a": 1, "b": 0, "c": 0, "d": 0}
    assert (PotesEnsemble().thr_abn, PotesEnsemble().thr_cnn) == RELEASED_THRESHOLDS


def test_decision_score_agrees_with_predict():
    """Checks that decision score agrees with predict."""
    a, c, y = random_scores(n=150, seed=3)
    ids = [f"r{i}" for i in range(150)]
    a, c, y = pd.Series(a, ids), pd.Series(c, ids), pd.Series(y, ids)
    ens = PotesEnsemble().fit(a, c, y)
    assert ((ens.decision_score(a, c) > 0).astype(int) == ens.predict(a, c)).all()


def test_or_of_two_complementary_models_beats_each_alone():
    """Checks that or of two complementary models beats each alone."""
    rng = np.random.default_rng(11)
    n = 600
    y = (rng.random(n) < 0.3).astype(int)
    kind = rng.integers(0, 2, n)                    # abnormal cases: half only A sees, half only C
    a = np.where((y == 1) & (kind == 0), 0.9, 0.1) + rng.normal(0, 0.03, n)
    c = np.where((y == 1) & (kind == 1), 0.9, 0.1) + rng.normal(0, 0.03, n)
    both = tune_thresholds(a, c, y).macc
    only_a = tune_thresholds(a, np.zeros(n), y).macc
    only_c = tune_thresholds(np.zeros(n), c, y).macc
    assert both > only_a + 0.1 and both > only_c + 0.1 and both > 0.97


def test_fit_and_evaluate_report_consistent_numbers():
    """Checks that fit and evaluate report consistent numbers."""
    a, c, y = random_scores(n=300, seed=5)
    ids = [f"r{i}" for i in range(300)]
    a, c, y = pd.Series(a, ids), pd.Series(c, ids), pd.Series(y, ids)
    ens = PotesEnsemble().fit(a, c, y)
    report = ens.evaluate(a, c, y)
    assert report["macc"] == pytest.approx(ens.tuning_.macc)
    assert report["tp"] + report["fn"] == int(y.sum())
    assert report["tn"] + report["fp"] == int((1 - y).sum())
    flagged = report["flagged_by_abn_only"] + report["flagged_by_cnn_only"] + report["flagged_by_both"]
    assert flagged == report["tp"] + report["fp"]


# ---------------------------------------------------------------- alignment
def test_alignment_uses_recording_ids_not_position():
    """Checks that alignment uses recording ids not position."""
    ids = ["r1", "r2", "r3", "r4"]
    a = pd.Series([0.9, 0.1, 0.1, 0.1], index=ids)
    c = pd.Series([0.1, 0.1, 0.9, 0.1], index=ids).iloc[::-1]       # same ids, reversed order
    y = pd.Series([1, 0, 1, 0], index=["r4", "r3", "r2", "r1"])      # yet another order
    table = align_scores(a, c, y)
    assert table["cnn"].to_dict() == {"r1": 0.1, "r2": 0.1, "r3": 0.9, "r4": 0.1}
    assert table["y"].to_dict() == {"r1": 0.0, "r2": 1.0, "r3": 0.0, "r4": 1.0}


def test_alignment_rejects_different_recordings_and_duplicates():
    """Checks that alignment rejects different recordings and duplicates."""
    a = pd.Series([0.1, 0.2], index=["r1", "r2"])
    with pytest.raises(ValueError):
        align_scores(a, pd.Series([0.1, 0.2], index=["r1", "r3"]))
    with pytest.raises(ValueError):
        align_scores(pd.Series([0.1, 0.2], index=["r1", "r1"]), a)


def test_fit_accepts_sample_weights_in_the_same_order_as_the_scores():
    """Checks that fit accepts sample weights in the same order as the scores."""
    a, c, y = random_scores(n=100, seed=6)
    ids = [f"r{i}" for i in range(100)]
    w = np.random.default_rng(6).integers(1, 4, 100)
    plain = PotesEnsemble().fit(pd.Series(a, ids), pd.Series(c, ids), pd.Series(y, ids), w)
    series = PotesEnsemble().fit(pd.Series(a, ids), pd.Series(c, ids), pd.Series(y, ids),
                                 pd.Series(w, ids))
    assert (plain.thr_abn, plain.thr_cnn) == (series.thr_abn, series.thr_cnn)


# ------------------------------------------- why out-of-fold scores matter
def test_thresholds_tuned_on_overfit_scores_generalize_worse_than_out_of_fold_ones():
    """A CNN that memorized its training data looks perfect in-sample.

    Tuned on those scores, the ensemble trusts the CNN and fails on new data.
    Tuned on honest (out-of-fold) scores it learns to rely on AdaBoost.
    """
    rng = np.random.default_rng(21)

    def honest_adaboost(y):
        """Helper: honest adaboost."""
        return 1 / (1 + np.exp(-(1.6 * (y - 0.4) * 2 + rng.normal(0, 1, len(y)))))

    def make_set(n):
        """Helper: make set."""
        return (rng.random(n) < 0.3).astype(int)

    y_train, y_test = make_set(600), make_set(600)
    a_train, a_test = honest_adaboost(y_train), honest_adaboost(y_test)
    cnn_in_sample = np.where(y_train == 1, 0.95, 0.05) + rng.normal(0, 0.01, 600)    # memorized
    cnn_out_of_fold = rng.random(600)                                                 # chance
    cnn_test = rng.random(600)                                                        # chance

    naive = PotesEnsemble().fit(a_train, cnn_in_sample, y_train)
    honest = PotesEnsemble().fit(a_train, cnn_out_of_fold, y_train)
    macc_naive = naive.evaluate(a_test, cnn_test, y_test)["macc"]
    macc_honest = honest.evaluate(a_test, cnn_test, y_test)["macc"]
    assert macc_honest > macc_naive + 0.1
