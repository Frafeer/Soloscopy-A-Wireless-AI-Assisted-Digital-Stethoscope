"""Evaluation of heart-sound classifiers: metrics, leave-one-database-out, final test.

Everything here works at RECORDING level and is independent of the model: you
give it a ``fit_predict`` function and it handles the splitting.

``fit_predict(train_index, test_index) -> scores``
    ``train_index`` and ``test_index`` are integer positions into the arrays
    ``y`` and ``groups`` you pass to the evaluator. The function must train on
    the training recordings only and return one score per test recording
    (higher = more likely abnormal). For scikit-learn style models use
    ``make_sklearn_fit_predict``; for the CNN or the ensemble, write a small
    function (for the ensemble, return ``PotesEnsemble.decision_score`` and use
    ``threshold=0.0``).

What the evaluator guarantees:

  * Leave-one-database-out (LODO): every development database is held out once
    and scored by a model trained on the other development databases only.
    Patients never appear on both sides, which a random split cannot promise
    because the datasets have no patient ids.
  * The holdout database (default ``"b"``) is never used for training or in
    LODO. ``evaluate_holdout`` scores it once; a lock file stops accidental
    second looks, because a test set you can look at twice is no longer a test.
  * The out-of-fold scores of the LODO run are returned (``result.oof``). They
    are the honest scores to tune ensemble thresholds on (see
    ``models.ensemble``) and to pick a final decision threshold
    (``threshold_from_oof``).
  * An "always predict normal" baseline is reported next to every result,
    because accuracy alone is misleading when about 80% of recordings are
    normal.

Metrics: sensitivity (Se, abnormal recordings found), specificity (Sp, normal
recordings cleared), their mean (MAcc, the PhysioNet challenge score), accuracy,
ROC-AUC (threshold-free), and the confusion counts (tp, fn, tn, fp). A
database with a single class gets NaN for the metrics that need both.

Aggregating folds: ``mean`` and ``sd`` are unweighted over databases (the SD
uses N-1), as in Liu et al. 2016. A fold with fewer than ``min_class_count``
recordings in either class is flagged as unreliable and also excluded from the
extra ``mean_reliable`` row. ``pooled`` metrics treat all out-of-fold
predictions as one set; they are dominated by the largest database.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

FitPredict = Callable[[np.ndarray, np.ndarray], np.ndarray]
DEVELOPMENT_GROUPS = ("a", "c", "d", "e", "f")
HOLDOUT_GROUP = "b"
METRICS = ("se", "sp", "macc", "accuracy", "roc_auc")
INNER_LODO = "inner_lodo"


class HoldoutAlreadyUsed(RuntimeError):
    """Raised when the holdout database is evaluated a second time."""


# ------------------------------------------------------------------ metrics
def compute_metrics(y_true: ArrayLike, y_pred: ArrayLike,
                    scores: Optional[ArrayLike] = None) -> dict[str, float]:
    """Computes the classification metrics of one set of recordings.

    Args:
        y_true: Labels, 1 = abnormal, 0 = normal.
        y_pred: Predicted labels (0/1).
        scores: Optional continuous scores (higher = more abnormal) for the
            ROC-AUC. Without scores the AUC is NaN.

    Returns:
        Dictionary with ``n``, ``tp``, ``fn``, ``tn``, ``fp``, ``se``, ``sp``,
        ``macc``, ``accuracy`` and ``roc_auc``. Se, Sp, MAcc and ROC-AUC are
        NaN when the set contains only one class.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError("y_true and y_pred must be 1-D and the same length")
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    se = tp / (tp + fn) if tp + fn else float("nan")
    sp = tn / (tn + fp) if tn + fp else float("nan")
    auc = float("nan")
    if scores is not None and tp + fn and tn + fp:
        auc = float(roc_auc_score(y_true, np.asarray(scores, dtype=float)))
    return {"n": len(y_true), "tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "se": se, "sp": sp, "macc": (se + sp) / 2.0,
            "accuracy": (tp + tn) / len(y_true) if len(y_true) else float("nan"),
            "roc_auc": auc}


def always_normal_metrics(y_true: ArrayLike) -> dict[str, float]:
    """Metrics of the baseline that calls every recording normal.

    Args:
        y_true: Labels, 1 = abnormal, 0 = normal.

    Returns:
        The same dictionary as ``compute_metrics``. Se = 0, Sp = 1,
        MAcc = 0.5, ROC-AUC = 0.5 and accuracy = the share of normal
        recordings, which is what a useful model has to beat on MAcc.
    """
    y_true = np.asarray(y_true).astype(int)
    return compute_metrics(y_true, np.zeros_like(y_true), np.zeros(len(y_true)))


def confusion_frame(metrics: dict[str, float]) -> pd.DataFrame:
    """Lays the confusion counts out as a labelled 2 x 2 table.

    Args:
        metrics: Dictionary from ``compute_metrics``.

    Returns:
        DataFrame with rows = true class, columns = predicted class.
    """
    return pd.DataFrame([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]],
                        index=["true normal", "true abnormal"],
                        columns=["predicted normal", "predicted abnormal"])


# ---------------------------------------------------------------- thresholds
def threshold_from_scores(y: ArrayLike, scores: ArrayLike,
                          sample_weight: Optional[ArrayLike] = None) -> float:
    """Finds the decision threshold that maximizes (Se + Sp) / 2.

    A recording is called abnormal when ``score > threshold``. All cut points
    between distinct scores are tried exactly. Ties go to the higher
    sensitivity, then to the lower threshold.

    Args:
        y: Labels, 1 = abnormal.
        scores: Scores, higher = more abnormal.
        sample_weight: Optional non-negative weights.

    Returns:
        The threshold (``-inf`` or ``inf`` if calling everyone, or no one,
        abnormal is best).

    Raises:
        ValueError: On NaN/inf scores or if one class is missing.
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(scores, dtype=float)
    if not np.isfinite(s).all():
        raise ValueError("scores contain NaN or infinity")
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
    wp, wn = w * (y == 1), w * (y == 0)
    if wp.sum() <= 0 or wn.sum() <= 0:
        raise ValueError("need at least one abnormal and one normal recording")
    unique, inverse = np.unique(s, return_inverse=True)
    pos = np.bincount(inverse, weights=wp, minlength=len(unique))
    neg = np.bincount(inverse, weights=wn, minlength=len(unique))
    # cut k = flag the scores in unique[k:] (k = 0: everyone, k = len: no one)
    above_pos = np.concatenate([np.cumsum(pos[::-1])[::-1], [0.0]])
    above_neg = np.concatenate([np.cumsum(neg[::-1])[::-1], [0.0]])
    se = above_pos / wp.sum()
    sp = 1.0 - above_neg / wn.sum()
    macc = (se + sp) / 2.0
    best = np.flatnonzero(macc >= macc.max() - 1e-12)
    k = int(best[np.argmax(se[best])])
    cuts = np.concatenate([[-np.inf], (unique[:-1] + unique[1:]) / 2.0, [np.inf]])
    return float(cuts[k])


def threshold_from_oof(oof: pd.DataFrame, balance_groups: bool = True) -> float:
    """Picks a final decision threshold from out-of-fold development scores.

    Args:
        oof: The ``oof`` table of a ``LodoResult`` (columns ``y``, ``score``,
            ``held_out``).
        balance_groups: Give every database the same total weight, so the
            largest one does not decide the threshold alone.

    Returns:
        The threshold maximizing (Se + Sp) / 2 on the pooled scores.
    """
    weights = None
    if balance_groups:
        weights = 1.0 / oof.groupby("held_out")["y"].transform("size").to_numpy()
    return threshold_from_scores(oof["y"], oof["score"], weights)


# --------------------------------------------------------------- fit_predict
def make_sklearn_fit_predict(model_factory: Callable[[], Any], X: ArrayLike,
                             y: ArrayLike, use: str = "predict_proba") -> FitPredict:
    """Wraps a scikit-learn style model as a ``fit_predict`` function.

    Args:
        model_factory: Function returning a NEW untrained model each call.
        X: ``(n, n_features)`` features, one row per recording (NaN allowed if
            the model accepts it).
        y: ``(n,)`` labels.
        use: ``"predict_proba"`` (score = probability of class 1) or
            ``"decision_function"``.

    Returns:
        A function ``fit_predict(train_index, test_index) -> scores``.

    Raises:
        ValueError: If ``use`` is not one of the two options.
    """
    if use not in ("predict_proba", "decision_function"):
        raise ValueError("use must be 'predict_proba' or 'decision_function'")
    features = np.asarray(X, dtype=float)
    labels = np.asarray(y).astype(int)

    def fit_predict(train_index: np.ndarray, test_index: np.ndarray) -> np.ndarray:
        """Fits a fresh model on the training rows and returns the positive-class score of the test rows."""
        model = model_factory()
        model.fit(features[train_index], labels[train_index])
        if use == "predict_proba":
            return model.predict_proba(features[test_index])[:, 1]
        return model.decision_function(features[test_index])

    return fit_predict


def _scores_for(fit_predict: FitPredict, train_index: np.ndarray,
                test_index: np.ndarray) -> np.ndarray:
    """Calls ``fit_predict`` and checks what it returns."""
    scores = np.asarray(fit_predict(train_index, test_index), dtype=float)
    if scores.shape != (len(test_index),):
        raise ValueError(f"fit_predict returned shape {scores.shape}, expected "
                         f"({len(test_index)},)")
    if not np.isfinite(scores).all():
        raise ValueError("fit_predict returned NaN or infinite scores")
    return scores


def _validate(y: ArrayLike, groups: ArrayLike, development_groups: Sequence[str],
              holdout_group: Optional[str]) -> tuple[np.ndarray, np.ndarray]:
    """Checks inputs shared by all evaluation functions."""
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups).astype(str)
    if y.ndim != 1 or y.shape != groups.shape:
        raise ValueError("y and groups must be 1-D and the same length")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("y must contain only 0 (normal) and 1 (abnormal)")
    missing = set(development_groups) - set(groups)
    if missing:
        raise ValueError(f"development groups not found in `groups`: {sorted(missing)}")
    if holdout_group is not None and holdout_group in development_groups:
        raise ValueError("the holdout group must not be one of the development groups")
    return y, groups


# ------------------------------------------------------------------ results
@dataclass
class LodoResult:
    """Result of ``lodo_evaluate``.

    Attributes:
        per_fold: One row per held-out database with the metrics, the
            threshold used, the always-normal baseline accuracy and a note.
        summary: ``mean``, ``sd``, ``min``, ``max`` and ``mean_reliable`` of the
            metrics across databases.
        pooled: Metrics over all out-of-fold predictions together.
        oof: One row per development recording: ``recording_id``,
            ``held_out``, ``y``, ``score``, ``threshold``, ``prediction``.
    """

    per_fold: pd.DataFrame
    summary: pd.DataFrame
    pooled: dict[str, float]
    oof: pd.DataFrame

    def report(self) -> str:
        """Formats the result as text to read or paste.

        Returns:
            A multi-line string with the per-database table, the summary and
            the pooled metrics.
        """
        cols = ["n", "n_abnormal", "threshold", "se", "sp", "macc", "accuracy", "roc_auc",
                "baseline_accuracy", "note"]
        fmt = {c: "{:.3f}".format for c in ("threshold", "se", "sp", "macc", "accuracy",
                                             "roc_auc", "baseline_accuracy")}
        lines = ["Leave-one-database-out (each row: model trained WITHOUT that database)",
                 self.per_fold[cols].to_string(formatters=fmt, na_rep="n/a"), "",
                 "Across databases (unweighted):",
                 self.summary.to_string(float_format="{:.3f}".format, na_rep="n/a"), "",
                 "Pooled over all out-of-fold predictions: "
                 + ", ".join(f"{k} {self.pooled[k]:.3f}" for k in METRICS),
                 "Baseline 'always normal': Se 0.000, Sp 1.000, MAcc 0.500, ROC-AUC 0.500"]
        return "\n".join(lines)


@dataclass
class HoldoutResult:
    """Result of ``evaluate_holdout``.

    Attributes:
        group: The holdout database.
        threshold: The decision threshold that was applied.
        metrics: Metrics on the holdout database.
        baseline: The always-normal baseline on the same recordings.
        confusion: The labelled 2 x 2 confusion table.
        predictions: One row per holdout recording (id, y, score, prediction).
    """

    group: str
    threshold: float
    metrics: dict[str, float]
    baseline: dict[str, float]
    confusion: pd.DataFrame
    predictions: pd.DataFrame

    def report(self) -> str:
        """Formats the result as text to read or paste.

        Returns:
            A multi-line string with the metrics and the confusion table.
        """
        m, b = self.metrics, self.baseline
        return "\n".join([
            f"FINAL TEST on holdout database '{self.group}' (n = {m['n']}, "
            f"threshold {self.threshold:.3f})",
            f"  Se {m['se']:.3f} | Sp {m['sp']:.3f} | MAcc {m['macc']:.3f} | "
            f"accuracy {m['accuracy']:.3f} | ROC-AUC {m['roc_auc']:.3f}",
            f"  always-normal baseline: accuracy {b['accuracy']:.3f}, MAcc {b['macc']:.3f}",
            self.confusion.to_string()])


# --------------------------------------------------------------------- LODO
def _inner_threshold(fit_predict: FitPredict, y: np.ndarray, groups: np.ndarray,
                     train_groups: Sequence[str], balance_groups: bool) -> float:
    """Chooses a threshold using ONLY the training databases (nested LODO)."""
    if len(train_groups) < 2:
        raise ValueError("inner_lodo needs at least two training databases")
    parts_y, parts_s, parts_g = [], [], []
    for inner in train_groups:
        test_idx = np.flatnonzero(groups == inner)
        train_idx = np.flatnonzero(np.isin(groups, [g for g in train_groups if g != inner]))
        parts_s.append(_scores_for(fit_predict, train_idx, test_idx))
        parts_y.append(y[test_idx])
        parts_g.append(np.full(len(test_idx), inner))
    frame = pd.DataFrame({"y": np.concatenate(parts_y), "score": np.concatenate(parts_s),
                          "held_out": np.concatenate(parts_g)})
    return threshold_from_oof(frame, balance_groups)


def lodo_evaluate(fit_predict: FitPredict, y: ArrayLike, groups: ArrayLike,
                  recording_ids: Optional[ArrayLike] = None,
                  development_groups: Sequence[str] = DEVELOPMENT_GROUPS,
                  holdout_group: Optional[str] = HOLDOUT_GROUP,
                  threshold: Union[float, str] = 0.5,
                  balance_groups: bool = True, min_class_count: int = 10,
                  verbose: bool = True) -> LodoResult:
    """Leave-one-database-out evaluation over the development databases.

    Args:
        fit_predict: Function ``(train_index, test_index) -> scores``.
        y: ``(n,)`` labels, 1 = abnormal.
        groups: ``(n,)`` database of every recording.
        recording_ids: ``(n,)`` ids, kept in the out-of-fold table (default:
            the position as text).
        development_groups: Databases to rotate through. Recordings of other
            databases (such as the holdout) are never used.
        holdout_group: The database reserved for the final test; checked not to
            overlap the development groups.
        threshold: A number (applied to every fold) or ``"inner_lodo"``: for
            each fold, pick the threshold by a nested leave-one-database-out on
            that fold's TRAINING databases only (more honest; needs
            ``len(development_groups) - 1`` extra model fits per fold).
        balance_groups: Used by ``"inner_lodo"``; see ``threshold_from_oof``.
        min_class_count: Folds with fewer recordings of either class than this
            are flagged unreliable.
        verbose: Print one line per fold.

    Returns:
        A ``LodoResult``.

    Raises:
        ValueError: On invalid inputs or an unknown threshold option.
    """
    y, groups = _validate(y, groups, development_groups, holdout_group)
    if isinstance(threshold, str) and threshold != INNER_LODO:
        raise ValueError(f"threshold must be a number or '{INNER_LODO}'")
    ids = (np.arange(len(y)).astype(str) if recording_ids is None
           else np.asarray(recording_ids).astype(str))
    if ids.shape != y.shape:
        raise ValueError("recording_ids must have one entry per recording")

    rows, oof_parts = [], []
    for held_out in development_groups:
        test_idx = np.flatnonzero(groups == held_out)
        train_groups = [g for g in development_groups if g != held_out]
        train_idx = np.flatnonzero(np.isin(groups, train_groups))
        thr = (_inner_threshold(fit_predict, y, groups, train_groups, balance_groups)
               if threshold == INNER_LODO else float(threshold))
        scores = _scores_for(fit_predict, train_idx, test_idx)
        pred = (scores > thr).astype(int)
        m = compute_metrics(y[test_idx], pred, scores)
        base = always_normal_metrics(y[test_idx])
        n_abn = int((y[test_idx] == 1).sum())
        few = [name for name, count in (("abnormal", n_abn), ("normal", len(test_idx) - n_abn))
               if count < min_class_count]
        rows.append({"held_out": held_out, "n": m["n"], "n_abnormal": n_abn,
                     "abnormal_share": n_abn / m["n"], "threshold": thr,
                     **{k: m[k] for k in (*METRICS, "tp", "fn", "tn", "fp")},
                     "baseline_accuracy": base["accuracy"],
                     "note": ("few " + "/".join(few) + " recordings: unreliable") if few else ""})
        oof_parts.append(pd.DataFrame({"recording_id": ids[test_idx], "held_out": held_out,
                                       "y": y[test_idx], "score": scores, "threshold": thr,
                                       "prediction": pred}))
        if verbose:
            print(f"  held out '{held_out}': n={m['n']}, MAcc {m['macc']:.3f}, "
                  f"AUC {m['roc_auc']:.3f}", flush=True)

    per_fold = pd.DataFrame(rows).set_index("held_out")
    oof = pd.concat(oof_parts, ignore_index=True)
    columns = [*METRICS, "baseline_accuracy"]
    reliable = per_fold[per_fold["note"] == ""]
    summary = pd.DataFrame({
        "mean": per_fold[columns].mean(), "sd": per_fold[columns].std(ddof=1),
        "min": per_fold[columns].min(), "max": per_fold[columns].max(),
        "mean_reliable": reliable[columns].mean()}).T
    pooled = compute_metrics(oof["y"], oof["prediction"], oof["score"])
    return LodoResult(per_fold, summary, pooled, oof)


# ------------------------------------------------------------ final holdout
def evaluate_holdout(fit_predict: FitPredict, y: ArrayLike, groups: ArrayLike,
                     threshold: float, recording_ids: Optional[ArrayLike] = None,
                     development_groups: Sequence[str] = DEVELOPMENT_GROUPS,
                     holdout_group: str = HOLDOUT_GROUP,
                     lock_path: Optional[Union[str, Path]] = None,
                     allow_repeat: bool = False) -> HoldoutResult:
    """Scores the final model on the holdout database, exactly once.

    The model is trained on ALL development databases and tested on the
    holdout database. The threshold must be fixed beforehand from development
    data (for example ``threshold_from_oof(lodo_result.oof)``); do not choose
    it by looking at the holdout.

    A lock file is written after the evaluation. If it already exists, the call
    refuses to run again (``HoldoutAlreadyUsed``), because looking at the test
    set twice and adjusting in between invalidates it. ``allow_repeat=True``
    overrides this; say so in your report if you use it.

    Args:
        fit_predict: Function ``(train_index, test_index) -> scores``.
        y: ``(n,)`` labels, 1 = abnormal.
        groups: ``(n,)`` database of every recording.
        threshold: Decision threshold, fixed before this call.
        recording_ids: ``(n,)`` ids for the predictions table.
        development_groups: Databases the final model is trained on.
        holdout_group: The database to test on.
        lock_path: JSON file recording that the holdout has been used. Always
            pass one (e.g. in the outputs folder) for the protection to work.
        allow_repeat: Allow a second evaluation despite the lock.

    Returns:
        A ``HoldoutResult``.

    Raises:
        HoldoutAlreadyUsed: If the lock file exists and ``allow_repeat`` is False.
        ValueError: On invalid inputs.
    """
    y, groups = _validate(y, groups, development_groups, holdout_group)
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        raise ValueError("threshold must be a number fixed from development data")
    lock = Path(lock_path) if lock_path is not None else None
    if lock is not None and lock.exists() and not allow_repeat:
        first = json.loads(lock.read_text())
        raise HoldoutAlreadyUsed(
            f"Holdout '{holdout_group}' was already evaluated on {first.get('used_at')} "
            f"(MAcc {first.get('macc')}). Evaluating it again, then adjusting, "
            f"invalidates it. Pass allow_repeat=True only if you accept that.")
    test_idx = np.flatnonzero(groups == holdout_group)
    if len(test_idx) == 0:
        raise ValueError(f"no recordings of holdout group '{holdout_group}'")
    train_idx = np.flatnonzero(np.isin(groups, list(development_groups)))
    ids = (np.arange(len(y)).astype(str) if recording_ids is None
           else np.asarray(recording_ids).astype(str))

    scores = _scores_for(fit_predict, train_idx, test_idx)
    pred = (scores > float(threshold)).astype(int)
    metrics = compute_metrics(y[test_idx], pred, scores)
    result = HoldoutResult(
        group=holdout_group, threshold=float(threshold), metrics=metrics,
        baseline=always_normal_metrics(y[test_idx]), confusion=confusion_frame(metrics),
        predictions=pd.DataFrame({"recording_id": ids[test_idx], "y": y[test_idx],
                                  "score": scores, "prediction": pred}))
    if lock is not None:
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text(json.dumps({
            "used_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "holdout_group": holdout_group, "threshold": float(threshold),
            "n": metrics["n"], "macc": round(metrics["macc"], 4),
            "se": round(metrics["se"], 4), "sp": round(metrics["sp"], 4),
            "roc_auc": round(metrics["roc_auc"], 4)}, indent=2))
    return result


# -------------------------------------------------------- optimistic version
def optimistic_random_split(fit_predict: FitPredict, y: ArrayLike, groups: ArrayLike,
                            development_groups: Sequence[str] = DEVELOPMENT_GROUPS,
                            test_fraction: float = 0.2, seed: int = 0,
                            threshold: float = 0.5) -> dict[str, float]:
    """Scores a random recording-level split of the development data.

    This number is OPTIMISTIC: with no patient ids, the same patient (and the
    same database signature) is on both sides. It exists only to be compared
    with the LODO result; the gap between the two measures how much a model
    relies on things that do not transfer to a new database.

    Args:
        fit_predict: Function ``(train_index, test_index) -> scores``.
        y: ``(n,)`` labels, 1 = abnormal.
        groups: ``(n,)`` database of every recording.
        development_groups: Databases included.
        test_fraction: Share of recordings held out.
        seed: Random seed.
        threshold: Decision threshold.

    Returns:
        Metrics (see ``compute_metrics``) on the random test part.
    """
    y, groups = _validate(y, groups, development_groups, None)
    index = np.flatnonzero(np.isin(groups, list(development_groups)))
    strata = np.char.add(groups[index], y[index].astype(str))
    try:
        train, test = train_test_split(index, test_size=test_fraction, random_state=seed,
                                       stratify=strata)
    except ValueError:                                  # a (database, class) cell is too small
        train, test = train_test_split(index, test_size=test_fraction, random_state=seed)
    scores = _scores_for(fit_predict, np.sort(train), np.sort(test))
    return compute_metrics(y[np.sort(test)], (scores > threshold).astype(int), scores)
