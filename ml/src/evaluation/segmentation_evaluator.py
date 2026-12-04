"""Metrics for comparing two segmentations of the same recording, and for
measuring how much the Potes features change when the segmentation changes.

Everything here is pure computation on arrays and tables (no files, no
printing), so it can be tested with synthetic data. ``run_segmentation_eval.py``
does the file work and the reporting.

Definitions (the Potes paper does not evaluate segmentation; Springer et al.
2015 did, with their own tolerance, which I do not remember exactly, so the
tolerance is a parameter and the default of 100 ms is my choice):

  * Frame scores: for every sample that the REFERENCE labels, was the same
    state predicted? Precision, recall and F1 per state; samples the estimate
    leaves unlabelled count as misses. ``coverage`` is the share of reference
    samples that the estimate labelled at all.
  * Sound detection: the start of every S1 and S2 of the reference is a target;
    an estimated start within ``tol`` samples is a hit (each estimated start can
    be used once). ``se`` = hits / reference sounds, ``ppv`` = hits / estimated
    sounds.
  * Feature agreement: for each feature, Spearman correlation between the
    values from the two segmentations over the recordings, and the median
    absolute difference divided by the reference feature's inter-quartile range.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from data.segmentation import Cycle
from data.segmentation_auto import STATE_CODES, cycles_to_frame_labels

__all__ = ["frame_scores", "sound_detection", "compare_cycles", "feature_agreement"]

STATE_NAMES = {code: name for name, code in STATE_CODES.items()}


def frame_scores(reference: np.ndarray, estimate: np.ndarray) -> dict[str, float]:
    """Sample-wise agreement of two label arrays (0 = unlabelled).

    Args:
        reference: ``int`` state codes of the reference (1 S1, 2 systole, 3 S2, 4 diastole).
        estimate: State codes of the estimate, same length.

    Returns:
        Dictionary with ``coverage``, ``accuracy`` (over reference-labelled
        samples) and, per state name, ``<state>_precision``, ``<state>_recall``,
        ``<state>_f1`` (NaN where undefined).

    Raises:
        ValueError: If the arrays differ in length.
    """
    reference, estimate = np.asarray(reference), np.asarray(estimate)
    if reference.shape != estimate.shape:
        raise ValueError("reference and estimate must have the same length")
    labelled = reference > 0
    n_ref = int(labelled.sum())
    out: dict[str, float] = {
        "coverage": float((estimate[labelled] > 0).mean()) if n_ref else float("nan"),
        "accuracy": float((estimate[labelled] == reference[labelled]).mean()) if n_ref
        else float("nan")}
    for code, name in STATE_NAMES.items():
        tp = float(((reference == code) & (estimate == code)).sum())
        n_true = float((reference == code).sum())
        n_pred = float(((estimate == code) & labelled).sum())
        precision = tp / n_pred if n_pred else float("nan")
        recall = tp / n_true if n_true else float("nan")
        f1 = (2 * precision * recall / (precision + recall)
              if n_pred and n_true and (precision + recall) > 0 else float("nan"))
        out.update({f"{name}_precision": precision, f"{name}_recall": recall, f"{name}_f1": f1})
    return out


def _match(reference: np.ndarray, estimate: np.ndarray, tol: float) -> int:
    """Number of one-to-one matches within ``tol`` between two sorted onset lists."""
    i = j = hits = 0
    while i < len(reference) and j < len(estimate):
        d = estimate[j] - reference[i]
        if abs(d) <= tol:
            hits += 1
            i += 1
            j += 1
        elif d < 0:
            j += 1
        else:
            i += 1
    return hits


def sound_detection(reference: Sequence[Cycle], estimate: Sequence[Cycle], tol_samples: float
                    ) -> dict[str, float]:
    """Hit rate of S1 and S2 starts within a tolerance.

    Args:
        reference: Reference cycles.
        estimate: Estimated cycles.
        tol_samples: Tolerance in samples.

    Returns:
        ``s1_se``, ``s1_ppv``, ``s2_se``, ``s2_ppv`` (NaN when a list is empty),
        plus ``n_ref_cycles`` and ``n_est_cycles``.
    """
    out: dict[str, float] = {"n_ref_cycles": float(len(reference)),
                             "n_est_cycles": float(len(estimate))}
    for key, attr in (("s1", "s1_start"), ("s2", "s2_start")):
        ref = np.sort([getattr(c, attr) for c in reference]).astype(float)
        est = np.sort([getattr(c, attr) for c in estimate]).astype(float)
        hits = _match(ref, est, tol_samples)
        out[f"{key}_se"] = hits / len(ref) if len(ref) else float("nan")
        out[f"{key}_ppv"] = hits / len(est) if len(est) else float("nan")
    return out


def compare_cycles(reference: Sequence[Cycle], estimate: Sequence[Cycle], n_samples: int,
                   sr: float, tol_s: float = 0.1) -> dict[str, float]:
    """All segmentation metrics of one recording.

    Args:
        reference: Reference cycles (indices into the signal).
        estimate: Estimated cycles.
        n_samples: Length of the signal.
        sr: Sampling rate in Hz.
        tol_s: Tolerance for sound detection in seconds.

    Returns:
        Merged output of ``frame_scores`` and ``sound_detection``.
    """
    out = frame_scores(cycles_to_frame_labels(reference, n_samples),
                       cycles_to_frame_labels(estimate, n_samples))
    out.update(sound_detection(reference, estimate, tol_s * sr))
    return out


def feature_agreement(reference: pd.DataFrame, other: pd.DataFrame,
                      groups: Mapping[str, Sequence[str]], min_pairs: int = 10
                      ) -> pd.DataFrame:
    """How closely features from another segmentation follow the reference ones.

    Args:
        reference: Features (rows = recordings, columns = features) from the
            reference segmentation.
        other: Same index and columns, from the other segmentation (NaN where
            that segmentation failed).
        groups: Feature-group name -> list of feature names (for example
            ``data.features.GROUPS``).
        min_pairs: A feature needs this many recordings with values in both
            tables to be scored.

    Returns:
        DataFrame indexed by group with ``median_spearman``,
        ``median_norm_abs_diff`` (smaller is better) and ``n_features_scored``;
        plus an ``all`` row.

    Raises:
        ValueError: If the tables do not share index and columns.
    """
    if not reference.index.equals(other.index) or list(reference.columns) != list(other.columns):
        raise ValueError("reference and other must have the same index and columns")
    rows = {}
    per_feature = {}
    for name in reference.columns:
        a, b = reference[name], other[name]
        both = a.notna() & b.notna()
        if both.sum() < min_pairs or a[both].nunique() < 2 or b[both].nunique() < 2:
            continue
        rho = spearmanr(a[both], b[both])[0]
        iqr = a[both].quantile(0.75) - a[both].quantile(0.25)
        diff = (a[both] - b[both]).abs().median() / iqr if iqr > 0 else np.nan
        per_feature[name] = (float(rho), float(diff))
    for group, names in {**groups, "all": list(reference.columns)}.items():
        vals = [per_feature[n] for n in names if n in per_feature]
        rows[group] = {
            "median_spearman": float(np.nanmedian([v[0] for v in vals])) if vals else np.nan,
            "median_norm_abs_diff": float(np.nanmedian([v[1] for v in vals])) if vals else np.nan,
            "n_features_scored": len(vals)}
    return pd.DataFrame(rows).T
