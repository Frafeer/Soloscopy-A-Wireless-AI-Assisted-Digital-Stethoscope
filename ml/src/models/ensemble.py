"""Potes et al. (2016) decision rule: combine the AdaBoost and CNN scores.

A recording is called ABNORMAL if::

    adaboost_score > thr_abn   OR   cnn_score > thr_cnn

otherwise NORMAL. Both scores are probabilities of "abnormal" for the whole
RECORDING. The AdaBoost score comes from ``AdaBoostAbstain.predict_proba``. The
CNN works on single cardiac cycles, so its per-cycle probabilities are first
aggregated into one score per recording (``aggregate_cycle_scores``).

Choices and assumptions (the paper leaves them open):

  * Aggregation of cycle probabilities: ``"mean"`` by default. The paper does
    not say; the released Potes code averages the cycle outputs. Switchable to
    ``"median"``, ``"max"``, ``"fraction"`` (share of cycles above
    ``cycle_threshold``) or any function you pass in.
  * Comparison is strict (``>``), as in the released code.
  * The released code uses fixed thresholds of 0.4 and 0.4. The paper says the
    thresholds were tuned to maximize the challenge score on the training
    data; ``fit`` does that: an exhaustive search over a grid of both thresholds
    (default 0.005 steps in [0, 1], plus ``inf``, which switches that model
    off) maximizing (Se + Sp) / 2. Ties go to the higher sensitivity, then to
    the lower thresholds.
  * Se and Sp are plain sensitivity and specificity. There is no "unsure"
    output yet (that is a Phase 2 feature).

IMPORTANT, what to tune on. Scores that a model gives to its OWN training data
are too optimistic (a CNN can reach a training AUC of 0.94 and 0.49 on a new
database). Thresholds tuned on such scores trust that model too much. Tune on
OUT-OF-FOLD scores instead: for every development database, scores from a model
trained on the other databases, pooled together. That still uses only
development data, and it makes the thresholds honest.

Databases differ a lot in size and prevalence (one database holds two thirds of
the recordings and is 95% normal). To stop it from dominating the tuning, pass
``sample_weight`` (for example one weight per database-and-class cell).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Union

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

AGGREGATIONS = ("mean", "median", "max", "fraction")
RELEASED_THRESHOLDS = (0.4, 0.4)            # fixed values in the released Potes code
DEFAULT_GRID = np.append(np.linspace(0.0, 1.0, 201), np.inf)


# -------------------------------------------------------------- aggregation
def aggregate_cycle_scores(cycle_scores: ArrayLike, recording_ids: ArrayLike,
                           method: Union[str, Callable[[np.ndarray], float]] = "mean",
                           cycle_threshold: float = 0.5) -> pd.Series:
    """Turns per-cycle probabilities into one score per recording.

    Args:
        cycle_scores: ``(n_cycles,)`` abnormal-probability of every cycle.
        recording_ids: ``(n_cycles,)`` recording id of every cycle.
        method: ``"mean"``, ``"median"``, ``"max"``, ``"fraction"`` (share of
            the recording's cycles with a probability above
            ``cycle_threshold``), or a function mapping an array of one
            recording's cycle scores to a single number.
        cycle_threshold: Cut-off used by ``"fraction"``.

    Returns:
        A Series indexed by recording id (in order of first appearance).

    Raises:
        ValueError: If lengths differ, scores contain NaN/inf, or the method is
            unknown.
    """
    scores = np.asarray(cycle_scores, dtype=float)
    ids = np.asarray(recording_ids)
    if scores.ndim != 1 or len(scores) != len(ids):
        raise ValueError("cycle_scores and recording_ids must be 1-D and the same length")
    if not np.isfinite(scores).all():
        raise ValueError("cycle_scores contain NaN or infinity")
    frame = pd.DataFrame({"id": ids, "score": scores})
    grouped = frame.groupby("id", sort=False)["score"]
    if callable(method):
        out = grouped.apply(lambda s: float(method(s.to_numpy())))
    elif method == "mean":
        out = grouped.mean()
    elif method == "median":
        out = grouped.median()
    elif method == "max":
        out = grouped.max()
    elif method == "fraction":
        out = (frame["score"] > cycle_threshold).groupby(frame["id"], sort=False).mean()
    else:
        raise ValueError(f"unknown aggregation {method!r}; use one of {AGGREGATIONS} "
                         "or a function")
    out.name = "cnn_score"
    return out.astype(float)


# ------------------------------------------------------------------ metrics
def se_sp_macc(y_true: ArrayLike, y_pred: ArrayLike,
               sample_weight: Optional[ArrayLike] = None) -> tuple[float, float, float]:
    """Computes sensitivity, specificity and their mean (the challenge score).

    Args:
        y_true: Labels, 1 = abnormal, 0 = normal.
        y_pred: Predictions, 1 = abnormal, 0 = normal.
        sample_weight: Optional non-negative weights per recording.

    Returns:
        ``(se, sp, macc)`` with ``macc = (se + sp) / 2``.

    Raises:
        ValueError: If there is no abnormal or no normal recording.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    w = np.ones(len(y_true)) if sample_weight is None else np.asarray(sample_weight, float)
    pos, neg = (y_true == 1) * w, (y_true == 0) * w
    if pos.sum() <= 0 or neg.sum() <= 0:
        raise ValueError("need at least one abnormal and one normal recording")
    se = float((pos * (y_pred == 1)).sum() / pos.sum())
    sp = float((neg * (y_pred == 0)).sum() / neg.sum())
    return se, sp, (se + sp) / 2.0


# ------------------------------------------------------------------- tuning
@dataclass
class TuningResult:
    """Outcome of ``tune_thresholds``.

    Attributes:
        thr_abn: Chosen AdaBoost threshold (``inf`` = AdaBoost switched off).
        thr_cnn: Chosen CNN threshold (``inf`` = CNN switched off).
        se: Sensitivity at the chosen thresholds.
        sp: Specificity at the chosen thresholds.
        macc: ``(se + sp) / 2`` at the chosen thresholds.
        grid: The threshold values searched.
        surface: ``(len(grid), len(grid))`` array of ``macc`` for every pair
            (rows: AdaBoost threshold, columns: CNN threshold).
    """

    thr_abn: float
    thr_cnn: float
    se: float
    sp: float
    macc: float
    grid: np.ndarray
    surface: np.ndarray


def tune_thresholds(abn_scores: ArrayLike, cnn_scores: ArrayLike, y: ArrayLike,
                    grid: Optional[ArrayLike] = None,
                    sample_weight: Optional[ArrayLike] = None) -> TuningResult:
    """Finds the threshold pair maximizing (Se + Sp) / 2 for the OR rule.

    Every pair on the grid is evaluated exactly (not sampled), using counting
    tricks, so the search takes milliseconds.

    Args:
        abn_scores: ``(n,)`` AdaBoost abnormal-probabilities, one per recording.
        cnn_scores: ``(n,)`` aggregated CNN scores, one per recording.
        y: ``(n,)`` labels, 1 = abnormal.
        grid: Candidate threshold values for both models (default: 0 to 1 in
            steps of 0.005, plus ``inf``).
        sample_weight: Optional ``(n,)`` weights (e.g. to balance databases).

    Returns:
        A ``TuningResult``.

    Raises:
        ValueError: On NaN/inf scores, mismatched lengths, or a single class.
    """
    a = np.asarray(abn_scores, dtype=float)
    c = np.asarray(cnn_scores, dtype=float)
    y = np.asarray(y).astype(int)
    if not (a.ndim == c.ndim == y.ndim == 1 and len(a) == len(c) == len(y)):
        raise ValueError("abn_scores, cnn_scores and y must be 1-D and the same length")
    if not (np.isfinite(a).all() and np.isfinite(c).all()):
        raise ValueError("scores contain NaN or infinity")
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
    if w.shape != y.shape or (w < 0).any():
        raise ValueError("sample_weight must be non-negative, one value per recording")
    wp, wn = w * (y == 1), w * (y == 0)
    p_total, n_total = wp.sum(), wn.sum()
    if p_total <= 0 or n_total <= 0:
        raise ValueError("need at least one abnormal and one normal recording")

    thresholds = np.unique(DEFAULT_GRID if grid is None else np.asarray(grid, dtype=float))
    n_grid = len(thresholds)
    # model fires at threshold index i  <=>  score > thresholds[i]  <=>  idx > i
    idx_a = np.searchsorted(thresholds, a, side="left")
    idx_c = np.searchsorted(thresholds, c, side="left")

    se = np.empty((n_grid, n_grid))
    sp = np.empty((n_grid, n_grid))
    for i in range(n_grid):
        fired = idx_a > i                                   # AdaBoost already says abnormal
        rest = ~fired
        pos_hist = np.bincount(idx_c[rest], weights=wp[rest], minlength=n_grid + 1)
        neg_hist = np.bincount(idx_c[rest], weights=wn[rest], minlength=n_grid + 1)
        # weight of the remaining recordings with CNN score above threshold j
        tail_pos = pos_hist.sum() - np.cumsum(pos_hist)[:n_grid]
        tail_neg = neg_hist.sum() - np.cumsum(neg_hist)[:n_grid]
        se[i] = ((wp * fired).sum() + tail_pos) / p_total
        sp[i] = 1.0 - ((wn * fired).sum() + tail_neg) / n_total
    macc = (se + sp) / 2.0

    best_value = macc.max()
    candidates = np.flatnonzero(macc.ravel() >= best_value - 1e-12)
    best = int(candidates[np.argmax(se.ravel()[candidates])])      # highest Se, then lowest index
    i, j = divmod(best, n_grid)
    return TuningResult(float(thresholds[i]), float(thresholds[j]), float(se[i, j]),
                        float(sp[i, j]), float(macc[i, j]), thresholds, macc)


# ----------------------------------------------------------------- ensemble
def _as_series(values: ArrayLike, name: str) -> pd.Series:
    """Converts to a float Series, keeping an existing index."""
    if isinstance(values, pd.Series):
        return values.astype(float).rename(name)
    return pd.Series(np.asarray(values, dtype=float), name=name)


def align_scores(abn_scores: ArrayLike, cnn_scores: ArrayLike,
                 y: Optional[ArrayLike] = None) -> pd.DataFrame:
    """Lines the two score sets (and labels) up by recording id.

    Args:
        abn_scores: AdaBoost scores; a Series indexed by recording id, or an
            array (then position is the id).
        cnn_scores: CNN scores, same convention.
        y: Optional labels, same convention.

    Returns:
        A DataFrame with columns ``abn``, ``cnn`` (and ``y``), in the order of
        ``abn_scores``.

    Raises:
        ValueError: If the sets of recordings differ, or an id is repeated.
    """
    columns = {"abn": _as_series(abn_scores, "abn"), "cnn": _as_series(cnn_scores, "cnn")}
    if y is not None:
        columns["y"] = _as_series(y, "y")
    reference = columns["abn"].index
    for name, series in columns.items():
        if series.index.has_duplicates:
            raise ValueError(f"{name}: a recording id appears more than once")
        if set(series.index) != set(reference):
            missing = len(set(reference) ^ set(series.index))
            raise ValueError(f"{name} and abn cover different recordings "
                             f"({missing} ids differ)")
    return pd.DataFrame({name: s.reindex(reference) for name, s in columns.items()})


class PotesEnsemble:
    """Potes's OR rule over an AdaBoost score and a CNN score.

    Args:
        thr_abn: AdaBoost threshold (default: the released code's 0.4).
            ``np.inf`` switches AdaBoost off.
        thr_cnn: CNN threshold (default 0.4). ``np.inf`` switches the CNN off.
        aggregation: How per-cycle CNN scores become a recording score; see
            ``aggregate_cycle_scores``.
        cycle_threshold: Cut-off for ``aggregation="fraction"``.

    Attributes:
        tuning_: The ``TuningResult`` of the last ``fit`` call (None before).
    """

    def __init__(self, thr_abn: float = RELEASED_THRESHOLDS[0],
                 thr_cnn: float = RELEASED_THRESHOLDS[1],
                 aggregation: Union[str, Callable[[np.ndarray], float]] = "mean",
                 cycle_threshold: float = 0.5) -> None:
        """Stores the two thresholds and the way cycle scores are combined.

        Args:
            thr_abn: AdaBoost threshold (abnormal if the score is above it).
            thr_cnn: CNN threshold.
            aggregation: ``mean``, ``median``, ``max``, ``fraction`` or a function.
            cycle_threshold: Cycle cut-off used by ``fraction``.
        """
        self.thr_abn = thr_abn
        self.thr_cnn = thr_cnn
        self.aggregation = aggregation
        self.cycle_threshold = cycle_threshold
        self.tuning_: Optional[TuningResult] = None

    def aggregate(self, cycle_scores: ArrayLike, recording_ids: ArrayLike) -> pd.Series:
        """Aggregates per-cycle CNN scores with this ensemble's method.

        Args:
            cycle_scores: ``(n_cycles,)`` CNN probabilities.
            recording_ids: ``(n_cycles,)`` recording id of every cycle.

        Returns:
            One score per recording (Series indexed by recording id).
        """
        return aggregate_cycle_scores(cycle_scores, recording_ids, self.aggregation,
                                      self.cycle_threshold)

    def fit(self, abn_scores: ArrayLike, cnn_scores: ArrayLike, y: ArrayLike,
            sample_weight: Optional[ArrayLike] = None,
            grid: Optional[ArrayLike] = None) -> "PotesEnsemble":
        """Tunes both thresholds to maximize (Se + Sp) / 2.

        Use OUT-OF-FOLD scores here (see the module docstring).

        Args:
            abn_scores: AdaBoost score per recording.
            cnn_scores: Aggregated CNN score per recording.
            y: Labels per recording (1 = abnormal).
            sample_weight: Optional weight per recording (same order).
            grid: Candidate thresholds (default: see ``tune_thresholds``).

        Returns:
            The fitted ensemble (``thr_abn`` and ``thr_cnn`` are set).

        Raises:
            ValueError: If the inputs do not describe the same recordings.
        """
        table = align_scores(abn_scores, cnn_scores, y)
        weights = None
        if sample_weight is not None:
            weights = _as_series(sample_weight, "w")
            weights = weights.reindex(table.index) if isinstance(sample_weight, pd.Series) \
                else weights.set_axis(table.index)
        self.tuning_ = tune_thresholds(table["abn"], table["cnn"], table["y"], grid, weights)
        self.thr_abn, self.thr_cnn = self.tuning_.thr_abn, self.tuning_.thr_cnn
        return self

    def predict(self, abn_scores: ArrayLike, cnn_scores: ArrayLike) -> pd.Series:
        """Applies the OR rule.

        Args:
            abn_scores: AdaBoost score per recording.
            cnn_scores: Aggregated CNN score per recording.

        Returns:
            Series of 0 (normal) / 1 (abnormal), indexed by recording id.
        """
        table = align_scores(abn_scores, cnn_scores)
        flagged = (table["abn"] > self.thr_abn) | (table["cnn"] > self.thr_cnn)
        return flagged.astype(int).rename("prediction")

    def decision_score(self, abn_scores: ArrayLike, cnn_scores: ArrayLike) -> pd.Series:
        """Continuous score for ROC curves: the larger margin over a threshold.

        Positive means "abnormal". A switched-off model (``inf`` threshold)
        never contributes.

        Args:
            abn_scores: AdaBoost score per recording.
            cnn_scores: Aggregated CNN score per recording.

        Returns:
            Series, ``max(abn - thr_abn, cnn - thr_cnn)``.
        """
        table = align_scores(abn_scores, cnn_scores)
        return np.maximum(table["abn"] - self.thr_abn,
                          table["cnn"] - self.thr_cnn).rename("margin")

    def evaluate(self, abn_scores: ArrayLike, cnn_scores: ArrayLike, y: ArrayLike,
                 sample_weight: Optional[ArrayLike] = None) -> dict[str, Any]:
        """Scores the rule on labelled recordings.

        Args:
            abn_scores: AdaBoost score per recording.
            cnn_scores: Aggregated CNN score per recording.
            y: Labels per recording (1 = abnormal).
            sample_weight: Optional weight per recording (same order).

        Returns:
            Dictionary with ``se``, ``sp``, ``macc``, the confusion counts
            (``tp``, ``fn``, ``tn``, ``fp``) and how many recordings each model
            flagged (``flagged_by_abn_only``, ``flagged_by_cnn_only``,
            ``flagged_by_both``).
        """
        table = align_scores(abn_scores, cnn_scores, y)
        by_abn = (table["abn"] > self.thr_abn).to_numpy()
        by_cnn = (table["cnn"] > self.thr_cnn).to_numpy()
        pred = (by_abn | by_cnn).astype(int)
        truth = table["y"].astype(int).to_numpy()
        weights = None if sample_weight is None else np.asarray(sample_weight, float)
        se, sp, macc = se_sp_macc(truth, pred, weights)
        return {
            "se": se, "sp": sp, "macc": macc,
            "tp": int(((pred == 1) & (truth == 1)).sum()),
            "fn": int(((pred == 0) & (truth == 1)).sum()),
            "tn": int(((pred == 0) & (truth == 0)).sum()),
            "fp": int(((pred == 1) & (truth == 0)).sum()),
            "flagged_by_abn_only": int((by_abn & ~by_cnn).sum()),
            "flagged_by_cnn_only": int((~by_abn & by_cnn).sum()),
            "flagged_by_both": int((by_abn & by_cnn).sum()),
        }
