"""Hooks for training the CNN folds outside the repo's own runner (Google Colab).

The CNN is trained in Colab, where a TPU/GPU is available, but which recordings
go where is decided locally by ``training_pipeline.make_cnn_fold_plan``. This
module is the bridge on the Colab side:

  * ``run_cnn_fold``       trains ONE fold of the plan and returns the
                           per-cycle probabilities of that fold's test
                           recordings;
  * ``save_cycle_scores``  collects the folds into the CSV that
                           ``training_pipeline.load_cnn_scores`` reads.

Keras is not imported here: ``train_fn`` and ``predict_fn`` (for example
``potes_cnn.train_model`` and ``potes_cnn.predict_cycles``) are passed in. That
keeps this file importable and testable without Keras installed.

Nothing here depends on the holdout database except the ``final`` fold, which
exists in the plan only if it was created with ``--with-final``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

__all__ = ["run_cnn_fold", "save_cycle_scores", "SCORE_COLUMNS"]

SCORE_COLUMNS = ("recording_id", "fold", "score")


def _rows_of(recording_id: np.ndarray, ids: Sequence[str], what: str) -> np.ndarray:
    """Indices of the cycles belonging to the given recordings.

    Raises:
        ValueError: If some of the recordings have no cycle in the arrays.
    """
    wanted = np.asarray(ids, dtype=str)
    rows = np.flatnonzero(np.isin(recording_id, wanted))
    absent = set(wanted.tolist()) - set(np.unique(recording_id[rows]).tolist())
    if absent:
        raise ValueError(f"{len(absent)} {what} recording(s) of the plan have no cycles in the "
                         f"npz file, e.g. {sorted(absent)[:3]}. Was the plan made from this file?")
    return rows


def run_cnn_fold(fold: Mapping[str, Any], x: np.ndarray, y: np.ndarray,
                 recording_id: np.ndarray, train_fn: Callable, predict_fn: Callable,
                 train_kwargs: Mapping[str, Any], checkpoint_path: Optional[Union[str, Path]] = None
                 ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Trains one fold of the plan and scores its test recordings.

    Args:
        fold: One entry of ``plan["folds"]`` (``name``, ``train_ids``, ``val_ids``,
            ``test_ids``).
        x: ``(n_cycles, 4, 2500)`` cycles of the whole ``cnn_cycles.npz``.
        y: ``(n_cycles,)`` labels, 0 normal / 1 abnormal.
        recording_id: ``(n_cycles,)`` recording id of every cycle.
        train_fn: ``train_model(x_train, y_train, x_val, y_val, recording_ids_train,
            recording_ids_val, checkpoint_path=..., **train_kwargs)`` returning
            ``(model, history)``.
        predict_fn: ``predict_cycles(model, x)`` returning one probability per cycle.
        train_kwargs: Training settings from ``plan["train_kwargs"]``.
        checkpoint_path: Where ``train_fn`` saves the best model (optional).

    Returns:
        ``(scores, info)``. ``scores`` has one row per test cycle with columns
        ``recording_id``, ``fold``, ``score``. ``info`` holds the fold name, the
        number of cycles used, epochs run, best validation loss and the
        recording-level AUC on the test recordings (``nan`` if one class only;
        for your eyes only, the pipeline recomputes everything from the scores).

    Raises:
        ValueError: If the plan's recordings do not match the arrays, or a
            recording appears in two of train/validation/test.
    """
    recording_id = np.asarray(recording_id).astype(str)
    train = _rows_of(recording_id, fold["train_ids"], "training")
    val = _rows_of(recording_id, fold["val_ids"], "validation")
    test = _rows_of(recording_id, fold["test_ids"], "test")
    sets = [set(fold["train_ids"]), set(fold["val_ids"]), set(fold["test_ids"])]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError(f"fold {fold['name']}: train, validation and test overlap")

    kwargs = dict(train_kwargs)
    if kwargs.get("weighting") == "class_recording":
        kwargs["recording_ids_train"] = recording_id[train]
        kwargs["recording_ids_val"] = recording_id[val]
    if checkpoint_path is not None:
        kwargs["checkpoint_path"] = str(checkpoint_path)
    model, history = train_fn(x[train], y[train], x[val], y[val], **kwargs)

    probability = np.asarray(predict_fn(model, x[test]), dtype=float)
    scores = pd.DataFrame({"recording_id": recording_id[test], "fold": fold["name"],
                           "score": probability})
    per_recording = scores.groupby("recording_id")["score"].mean()
    labels = pd.Series(y[test], index=recording_id[test]).groupby(level=0).first()
    labels = labels.reindex(per_recording.index)
    auc = (float(roc_auc_score(labels, per_recording)) if labels.nunique() == 2 else float("nan"))
    hist = getattr(history, "history", history) or {}
    info = {"fold": fold["name"], "n_train_cycles": int(len(train)),
            "n_val_cycles": int(len(val)), "n_test_cycles": int(len(test)),
            "epochs_run": len(hist.get("loss", [])),
            "best_val_loss": (float(min(hist["val_loss"])) if hist.get("val_loss") else float("nan")),
            "test_recording_auc": auc}
    return scores, info


def save_cycle_scores(parts: Sequence[pd.DataFrame], path: Union[str, Path]) -> pd.DataFrame:
    """Writes the folds' cycle scores into one CSV for ``load_cnn_scores``.

    Args:
        parts: The ``scores`` frames returned by ``run_cnn_fold`` (one per fold).
        path: Destination, normally ``cnn_cycle_scores.csv``.

    Returns:
        The combined frame.

    Raises:
        ValueError: If there is nothing to save, a column is missing, or a score
            is NaN or outside [0, 1].
    """
    if not parts:
        raise ValueError("no fold results to save")
    table = pd.concat(parts, ignore_index=True)
    if list(table.columns) != list(SCORE_COLUMNS):
        raise ValueError(f"columns must be {SCORE_COLUMNS}, got {list(table.columns)}")
    score = table["score"].to_numpy(dtype=float)
    if not np.isfinite(score).all() or score.min() < 0 or score.max() > 1:
        raise ValueError("scores must be probabilities in [0, 1] without NaN")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table
