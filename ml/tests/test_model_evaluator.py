"""Tests for evaluation.model_evaluator.

Run from the repository root::

    pytest ml/tests/test_model_evaluator.py -q
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix, roc_auc_score

from evaluation.model_evaluator import (DEVELOPMENT_GROUPS, HoldoutAlreadyUsed,
                                        always_normal_metrics, compute_metrics,
                                        confusion_frame, evaluate_holdout, lodo_evaluate,
                                        make_sklearn_fit_predict, optimistic_random_split,
                                        threshold_from_oof, threshold_from_scores)
from models.adaboost_abstain import AdaBoostAbstain
from models.ensemble import PotesEnsemble

SPEC = {"a": (120, .70), "b": (80, .20), "c": (30, .80), "d": (40, .50),
        "e": (300, .06), "f": (60, .30)}


def make_labels(seed: int = 0):
    """Labels, database names and ids for six databases of different prevalence."""
    rng = np.random.default_rng(seed)
    ys, gs = [], []
    for group, (n, prevalence) in SPEC.items():
        ys.append((rng.random(n) < prevalence).astype(int))
        gs.append(np.full(n, group))
    y, g = np.concatenate(ys), np.concatenate(gs)
    return y, g, np.array([f"{gr}{i:04d}" for i, gr in enumerate(g)])


def noisy_scores(y: np.ndarray, seed: int = 1, quality: float = 1.5) -> np.ndarray:
    """Helper: noisy scores."""
    rng = np.random.default_rng(seed)
    return 1 / (1 + np.exp(-(quality * (y - 0.4) * 2 + rng.normal(0, 1, len(y)))))


class Recorder:
    """A fit_predict that returns fixed scores and remembers what it was given."""

    def __init__(self, groups: np.ndarray, scores: np.ndarray) -> None:
        """Helper: init."""
        self.groups, self.scores, self.calls = groups, scores, []

    def __call__(self, train_index: np.ndarray, test_index: np.ndarray) -> np.ndarray:
        """Helper: call."""
        self.calls.append((frozenset(self.groups[train_index]), frozenset(self.groups[test_index])))
        return self.scores[test_index]


# ------------------------------------------------------------------ metrics
def test_metrics_match_scikit_learn():
    """Checks that metrics match scikit learn."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    s = rng.random(400) * 0.5 + 0.3 * y
    pred = (s > 0.4).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    m = compute_metrics(y, pred, s)
    assert (m["tp"], m["fn"], m["tn"], m["fp"]) == (tp, fn, tn, fp)
    assert m["se"] == pytest.approx(tp / (tp + fn)) and m["sp"] == pytest.approx(tn / (tn + fp))
    assert m["macc"] == pytest.approx((m["se"] + m["sp"]) / 2)
    assert m["accuracy"] == pytest.approx((tp + tn) / 400)
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, s))
    frame = confusion_frame(m)
    assert frame.loc["true abnormal", "predicted abnormal"] == tp


def test_single_class_gives_nan_for_what_needs_both_classes():
    """Checks that single class gives nan for what needs both classes."""
    m = compute_metrics([1, 1, 1], [1, 0, 1], [0.9, 0.2, 0.8])
    assert m["se"] == pytest.approx(2 / 3) and np.isnan(m["sp"]) and np.isnan(m["macc"])
    assert np.isnan(m["roc_auc"]) and m["accuracy"] == pytest.approx(2 / 3)


def test_always_normal_baseline_numbers():
    """Checks that always normal baseline numbers."""
    y = np.array([0] * 80 + [1] * 20)
    b = always_normal_metrics(y)
    assert (b["se"], b["sp"], b["macc"], b["roc_auc"]) == (0.0, 1.0, 0.5, 0.5)
    assert b["accuracy"] == pytest.approx(0.8)


# --------------------------------------------------------------- thresholds
def brute_threshold(y, s, w=None):
    """Helper: brute threshold."""
    w = np.ones(len(y)) if w is None else w
    unique = np.unique(s)
    cuts = np.concatenate([[-np.inf], (unique[:-1] + unique[1:]) / 2, [np.inf]])
    best, best_cut = None, None
    for cut in cuts:
        flagged = s > cut
        se = (w * flagged * (y == 1)).sum() / (w * (y == 1)).sum()
        sp = 1 - (w * flagged * (y == 0)).sum() / (w * (y == 0)).sum()
        key = (round((se + sp) / 2, 12), round(se, 12))
        if best is None or key > best:
            best, best_cut = key, cut
    return best_cut


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_threshold_search_equals_brute_force(seed):
    """Checks that threshold search equals brute force."""
    y, _, _ = make_labels(seed)
    s = noisy_scores(y, seed)
    assert threshold_from_scores(y, s) == pytest.approx(brute_threshold(y, s))
    w = np.random.default_rng(seed).integers(1, 4, len(y)).astype(float)
    assert threshold_from_scores(y, s, w) == pytest.approx(brute_threshold(y, s, w))


def test_threshold_with_integer_weights_equals_duplicated_rows():
    """Checks that threshold with integer weights equals duplicated rows."""
    y, _, _ = make_labels(3)
    s = noisy_scores(y, 3)
    w = np.random.default_rng(3).integers(1, 4, len(y))
    rep = np.repeat(np.arange(len(y)), w)
    assert threshold_from_scores(y, s, w) == pytest.approx(threshold_from_scores(y[rep], s[rep]))


def test_threshold_rejects_bad_input():
    """Checks that threshold rejects bad input."""
    with pytest.raises(ValueError):
        threshold_from_scores([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        threshold_from_scores([0, 1], [0.1, np.nan])


# --------------------------------------------------------------------- LODO
def test_lodo_numbers_match_manual_computation_and_summary_statistics():
    """Checks that lodo numbers match manual computation and summary statistics."""
    y, g, ids = make_labels(0)
    scores = noisy_scores(y)
    result = lodo_evaluate(Recorder(g, scores), y, g, ids, verbose=False)
    assert list(result.per_fold.index) == list(DEVELOPMENT_GROUPS)
    macc = []
    for group in DEVELOPMENT_GROUPS:
        m = g == group
        expected = compute_metrics(y[m], (scores[m] > 0.5).astype(int), scores[m])
        row = result.per_fold.loc[group]
        assert row["macc"] == pytest.approx(expected["macc"])
        assert row["roc_auc"] == pytest.approx(expected["roc_auc"])
        assert row["baseline_accuracy"] == pytest.approx(1 - y[m].mean())
        macc.append(expected["macc"])
    assert result.summary.loc["mean", "macc"] == pytest.approx(np.mean(macc))
    assert result.summary.loc["sd", "macc"] == pytest.approx(np.std(macc, ddof=1))
    assert result.summary.loc["min", "macc"] == pytest.approx(min(macc))
    dev = np.isin(g, DEVELOPMENT_GROUPS)
    pooled = compute_metrics(y[dev], (scores[dev] > 0.5).astype(int), scores[dev])
    assert result.pooled["macc"] == pytest.approx(pooled["macc"])
    assert "Leave-one-database-out" in result.report()


def test_lodo_never_trains_on_the_held_out_database_or_touches_the_holdout():
    """Checks that lodo never trains on the held out database or touches the holdout."""
    y, g, ids = make_labels(0)
    rec = Recorder(g, noisy_scores(y))
    lodo_evaluate(rec, y, g, ids, verbose=False)
    assert len(rec.calls) == 5
    for train, test in rec.calls:
        assert "b" not in train and "b" not in test
        assert len(test) == 1 and not (train & test)
        assert train | test == set(DEVELOPMENT_GROUPS)


def test_out_of_fold_table_covers_every_development_recording_exactly_once():
    """Checks that out of fold table covers every development recording exactly once."""
    y, g, ids = make_labels(0)
    result = lodo_evaluate(Recorder(g, noisy_scores(y)), y, g, ids, verbose=False)
    dev = np.isin(g, DEVELOPMENT_GROUPS)
    assert sorted(result.oof["recording_id"]) == sorted(ids[dev])
    assert not result.oof["recording_id"].duplicated().any()
    assert not result.oof["recording_id"].str.startswith("b").any()
    assert set(result.oof.columns) >= {"recording_id", "held_out", "y", "score", "prediction"}


def test_small_folds_are_flagged_and_excluded_from_mean_reliable():
    """Checks that small folds are flagged and excluded from mean reliable."""
    y, g, ids = make_labels(0)
    result = lodo_evaluate(Recorder(g, noisy_scores(y)), y, g, ids, verbose=False, min_class_count=10)
    flagged = result.per_fold[result.per_fold["note"] != ""].index
    assert "c" in flagged                       # 30 recordings, only ~6 normal
    reliable = result.per_fold.loc[~result.per_fold.index.isin(flagged), "macc"].mean()
    assert result.summary.loc["mean_reliable", "macc"] == pytest.approx(reliable)


def test_single_class_database_does_not_crash_and_mean_ignores_nan():
    """Checks that single class database does not crash and mean ignores nan."""
    y, g, ids = make_labels(0)
    y = y.copy()
    y[g == "c"] = 1                                      # database c: only abnormal
    result = lodo_evaluate(Recorder(g, noisy_scores(y)), y, g, ids, verbose=False)
    row = result.per_fold.loc["c"]
    assert np.isnan(row["sp"]) and np.isnan(row["roc_auc"]) and row["note"] != ""
    others = result.per_fold.drop(index="c")["macc"].mean()
    assert np.isfinite(result.summary.loc["mean", "se"])
    assert np.isnan(result.per_fold.loc["c", "macc"]) and np.isfinite(others)


def test_nested_threshold_uses_only_training_databases():
    """Checks that nested threshold uses only training databases."""
    y, g, ids = make_labels(0)
    rec = Recorder(g, noisy_scores(y))
    result = lodo_evaluate(rec, y, g, ids, threshold="inner_lodo", verbose=False)
    sizes = [len(train) for train, _ in rec.calls]
    assert len(rec.calls) == 5 + 5 * 4                  # 5 outer fits + 4 inner fits per fold
    assert sizes.count(4) == 5 and sizes.count(3) == 20
    inner_pairs = {(frozenset(set(DEVELOPMENT_GROUPS) - train - test), next(iter(test)))
                   for train, test in rec.calls if len(train) == 3}
    assert len(inner_pairs) == 20                       # every (held-out, inner-test) pair, once
    for train, test in rec.calls:
        assert "b" not in train and "b" not in test
    assert result.per_fold["threshold"].nunique() > 1   # thresholds differ by fold


def test_nested_threshold_equals_tuning_on_the_other_databases_scores():
    """Checks that nested threshold equals tuning on the other databases scores."""
    y, g, ids = make_labels(0)
    scores = noisy_scores(y)
    result = lodo_evaluate(Recorder(g, scores), y, g, ids, threshold="inner_lodo", verbose=False)
    held = "e"
    others = [d for d in DEVELOPMENT_GROUPS if d != held]
    m = np.isin(g, others)
    frame = pd.DataFrame({"y": y[m], "score": scores[m], "held_out": g[m]})
    assert result.per_fold.loc[held, "threshold"] == pytest.approx(threshold_from_oof(frame))


def test_lodo_rejects_bad_inputs():
    """Checks that lodo rejects bad inputs."""
    y, g, ids = make_labels(0)
    rec = Recorder(g, noisy_scores(y))
    with pytest.raises(ValueError):
        lodo_evaluate(rec, y, g, ids, development_groups=("a", "zz"), verbose=False)
    with pytest.raises(ValueError):
        lodo_evaluate(rec, y, g, ids, holdout_group="a", verbose=False)     # overlaps dev
    with pytest.raises(ValueError):
        lodo_evaluate(rec, y, g, ids, threshold="best", verbose=False)
    with pytest.raises(ValueError):
        lodo_evaluate(lambda tr, te: np.zeros(3), y, g, ids, verbose=False)  # wrong shape
    with pytest.raises(ValueError):
        lodo_evaluate(lambda tr, te: np.full(len(te), np.nan), y, g, ids, verbose=False)
    with pytest.raises(ValueError):
        lodo_evaluate(rec, y + 2, g, ids, verbose=False)                     # labels not 0/1


# ------------------------------------------------------------------ holdout
def test_holdout_trains_on_development_only_and_applies_the_given_threshold(tmp_path):
    """Checks that holdout trains on development only and applies the given threshold."""
    y, g, ids = make_labels(0)
    scores = noisy_scores(y)
    rec = Recorder(g, scores)
    result = evaluate_holdout(rec, y, g, threshold=0.45, recording_ids=ids,
                              lock_path=tmp_path / "lock.json")
    (train, test), = rec.calls
    assert train == set(DEVELOPMENT_GROUPS) and test == {"b"}
    m = g == "b"
    expected = compute_metrics(y[m], (scores[m] > 0.45).astype(int), scores[m])
    assert result.metrics["macc"] == pytest.approx(expected["macc"])
    assert result.threshold == 0.45 and len(result.predictions) == m.sum()
    assert result.baseline["macc"] == 0.5
    assert "FINAL TEST" in result.report()


def test_holdout_can_only_be_evaluated_once(tmp_path):
    """Checks that holdout can only be evaluated once."""
    y, g, ids = make_labels(0)
    rec = Recorder(g, noisy_scores(y))
    lock = tmp_path / "outputs" / "holdout_used.json"
    first = evaluate_holdout(rec, y, g, 0.5, ids, lock_path=lock)
    info = json.loads(lock.read_text())
    assert info["holdout_group"] == "b" and info["macc"] == round(first.metrics["macc"], 4)
    with pytest.raises(HoldoutAlreadyUsed, match="already evaluated"):
        evaluate_holdout(rec, y, g, 0.5, ids, lock_path=lock)
    assert len(rec.calls) == 1                           # the second call never trained anything
    evaluate_holdout(rec, y, g, 0.5, ids, lock_path=lock, allow_repeat=True)
    assert len(rec.calls) == 2


def test_holdout_input_checks(tmp_path):
    """Checks that holdout input checks."""
    y, g, ids = make_labels(0)
    rec = Recorder(g, noisy_scores(y))
    with pytest.raises(ValueError):
        evaluate_holdout(rec, y, g, "inner_lodo", ids)                      # must be a number
    with pytest.raises(ValueError):
        evaluate_holdout(rec, y, g, 0.5, ids, holdout_group="a")            # inside development
    with pytest.raises(ValueError):
        evaluate_holdout(rec, y, g, 0.5, ids, development_groups=("a", "c", "d", "e", "zz"))
    assert not list(tmp_path.iterdir())                                     # nothing written on errors


# -------------------------------------------- the point of all of this
def shortcut_data(seed: int = 0):
    """Weak real signal plus a database fingerprint that predicts prevalence."""
    rng = np.random.default_rng(seed)
    spec = {"a": (300, .70, 1.5), "b": (200, .20, 0.0), "c": (40, .80, 2.0),
            "d": (60, .50, -2.0), "e": (800, .05, -1.5), "f": (150, .30, 0.7)}
    xs, ys, gs = [], [], []
    for group, (n, prevalence, signature) in spec.items():
        y = (rng.random(n) < prevalence).astype(int)
        genuine = rng.normal(0, 1, (n, 3)) + 0.7 * y[:, None]
        xs.append(np.hstack([genuine, rng.normal(signature, 0.5, (n, 4))]))
        ys.append(y)
        gs.append(np.full(n, group))
    return np.vstack(xs), np.concatenate(ys), np.concatenate(gs)


def test_random_split_is_optimistic_compared_with_leave_one_database_out():
    """Checks that random split is optimistic compared with leave one database out."""
    X, y, g = shortcut_data(0)
    fit_predict = make_sklearn_fit_predict(lambda: AdaBoostAbstain(n_estimators=30), X, y)
    lodo = lodo_evaluate(fit_predict, y, g, verbose=False)
    random_split = optimistic_random_split(fit_predict, y, g)
    assert random_split["roc_auc"] > lodo.summary.loc["mean", "roc_auc"] + 0.05
    assert lodo.summary.loc["mean", "roc_auc"] > 0.6          # but the real signal is still found


def test_sklearn_wrapper_and_pipeline_into_the_ensemble():
    """Checks that sklearn wrapper and pipeline into the ensemble."""
    X, y, g = shortcut_data(1)
    ids = np.array([f"r{i}" for i in range(len(y))])
    first = lodo_evaluate(make_sklearn_fit_predict(lambda: AdaBoostAbstain(n_estimators=20), X, y),
                          y, g, ids, verbose=False)
    second = lodo_evaluate(make_sklearn_fit_predict(lambda: AdaBoostAbstain(n_estimators=20),
                                                    X[:, ::-1], y), y, g, ids, verbose=False)
    a = first.oof.set_index("recording_id")["score"]
    c = second.oof.set_index("recording_id")["score"].sample(frac=1, random_state=0)   # shuffled order
    truth = first.oof.set_index("recording_id")["y"]
    ensemble = PotesEnsemble().fit(a, c, truth)           # ids line the two score sets up
    assert ensemble.tuning_.macc >= 0.5
    thr = threshold_from_oof(first.oof)
    assert np.isfinite(thr)
    with pytest.raises(ValueError):
        make_sklearn_fit_predict(lambda: AdaBoostAbstain(), X, y, use="nonsense")
