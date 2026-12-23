"""Training pipeline: AdaBoost-abstain LODO, CNN hooks, ensemble, final holdout.

This file holds the logic; ``run_train.py`` is the command-line front end that
reads ``config.py`` and calls it. Nothing here builds a path or prints, so it
can be tested with small synthetic data. All settings arrive in one dictionary
(``config.TRAINING``).

The order of work (each step is a function below, and a ``--stage`` of
``run_train.py``):

  1. ``run_adaboost_stage``   leave-one-database-out (LODO) over a, c, d, e, f
                              with the AdaBoost-abstain model on the 124
                              features. Saves out-of-fold (OOF) scores and FIXES
                              the AdaBoost final threshold from them.
  2. ``make_cnn_fold_plan``   writes which recordings each CNN training run uses
                              (6 runs: 5 LODO folds and, only on request, the
                              final model). The CNN is trained in Colab.
  3. ``load_cnn_scores``      reads the per-cycle CNN probabilities that Colab
                              produced and turns them into one score per
                              recording.
  4. ``run_ensemble_stage``   Potes's OR rule on OOF scores: thresholds for each
                              fold are tuned on the OTHER databases' OOF scores.
                              Saves the final threshold pair.
  5. ``run_holdout_stage``    trains on a, c, d, e, f, scores database b ONCE
                              with thresholds read from step 1 or 4, saves the
                              result and the lock file.

  Extra, for understanding the results (never touches the holdout):
     ``run_diagnose_stage``   compares leave-one-database-out with a Potes-style
                              random split inside the databases, with and
                              without equal database weights and without
                              database ``e`` in training.

Choices the Potes paper does not make (assumptions made here, all in config):
  * LODO instead of Potes's random 80/20 split per database. The paper's
    numbers come from random splits, which cannot be compared with LODO numbers
    (see Liu et al. 2016, Table 10: LODO scores are much lower).
  * AdaBoost gets NaN features as they are: the stumps abstain, so nothing is
    imputed (this is the point of AdaBoost-abstain).
  * Unsure recordings (sqi_flag == 0) are kept by default.
  * Optional ``adaboost_weighting = "equal_database"``: every database gets the
    same total weight in training, so the biggest database (e, 77% of the
    recordings) cannot dominate. Potes does not do this.
  * Optional ``train_exclude_groups``: databases left out of AdaBoost training
    (they can still be tested). For sensitivity checks only.
  * "Within-database" evaluation: stratified K-fold over (database, class);
    each fold's model trains on the other folds of ALL databases. This is the
    closest we can get to Potes's random 80/20 per database. It is LEAKY: the
    files give no patient ids, so recordings (and segments) of one person land
    on both sides. Use it to see what Potes's protocol rewards, not as an
    estimate of real-world accuracy.
  * The CNN validation set for early stopping is a random, stratified share of
    the TRAINING RECORDINGS (cycles of one recording never get split). This
    mimics Potes's random inner split but it means validation recordings come
    from the same databases as the training ones, so early stopping cannot
    warn about a database shortcut; only the LODO score can.
  * Ensemble thresholds for a fold are tuned on the OOF scores of the other
    databases. Those scores come from models that did see the held-out
    database, so the ensemble LODO is very slightly optimistic. The AdaBoost
    and CNN numbers are not affected.
  * Database weights when tuning: every database gets equal total weight.
  * A recording with features but without CNN cycles (all cycles too long) gets
    CNN score 0.0, i.e. the CNN stays silent and AdaBoost decides alone. It is
    counted and reported.
  * The holdout is looked at once: the primary model (``final_model`` in
    config) goes through ``evaluate_holdout``, which writes the lock file. The
    other models are scored on the same single look with thresholds that were
    frozen earlier, for information only.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from evaluation.model_evaluator import (HoldoutResult, LodoResult, compute_metrics,
                                        evaluate_holdout, lodo_evaluate,
                                        threshold_from_oof, threshold_from_scores)
from models.adaboost_abstain import AdaBoostAbstain
from models.ensemble import aggregate_cycle_scores, tune_thresholds
from tracking.mlflow_logger import NullLogger

META_COLUMNS = ("recording_id", "sub_db", "label", "sqi_flag", "n_cycles")
MARGIN_FLOOR = -1e6            # replaces -inf in the ensemble margin (a switched-off model)
PLAN_VERSION = 1
FINAL_MODELS = ("ensemble", "adaboost")

# file names inside a run folder (one place, so run_train.py and the tests agree)
ADABOOST_OOF = "adaboost_lodo_oof.csv"
ADABOOST_FINAL = "adaboost_final_threshold.json"
CNN_PLAN = "cnn_fold_plan.json"
ENSEMBLE_FINAL = "ensemble_final_thresholds.json"


# ===================================================================== data
@dataclass
class FeatureData:
    """The feature table in the shape the evaluator wants.

    Attributes:
        X: ``(n, n_features)`` feature values (NaN = missing, allowed).
        y: ``(n,)`` labels, 1 = abnormal, 0 = normal.
        groups: ``(n,)`` database letter of each recording.
        ids: ``(n,)`` recording ids.
        sqi: ``(n,)`` sqi_flag (1 usable, 0 unsure) or None if the table has none.
        feature_names: Column names of ``X``.
    """

    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    ids: np.ndarray
    sqi: Optional[np.ndarray]
    feature_names: list[str]

    def summary(self) -> dict[str, Any]:
        """Counts per database and class, for the run log.

        Returns:
            Dictionary with the number of recordings and features and, per
            database, ``n`` and ``n_abnormal``.
        """
        per_db = {}
        for g in sorted(set(self.groups)):
            m = self.groups == g
            per_db[g] = {"n": int(m.sum()), "n_abnormal": int(self.y[m].sum())}
        return {"n_recordings": int(len(self.y)), "n_features": len(self.feature_names),
                "per_database": per_db,
                "n_missing_values": int(self.X.isna().to_numpy().sum())}


def load_feature_table(path: Union[str, Path], development_groups: Sequence[str],
                       holdout_group: str, feature_names: Optional[Sequence[str]] = None,
                       exclude_unsure: bool = False) -> FeatureData:
    """Reads ``features_124.csv`` and checks it.

    Args:
        path: The feature table written by ``build_features_table.py``. Its
            ``label`` column is already 0 (normal) / 1 (abnormal).
        development_groups: Databases used for development.
        holdout_group: The holdout database. Rows of any other database are
            ignored.
        feature_names: Columns to use as features. Default: every column that
            is not an identifier (recording_id, sub_db, label, sqi_flag,
            n_cycles).
        exclude_unsure: Drop rows with ``sqi_flag == 0``.

    Returns:
        A ``FeatureData``.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: On missing columns, repeated ids, labels other than 0/1,
            infinite feature values, or a missing database.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it first:  python ml/src/pipeline/build_features_table.py")
    table = pd.read_csv(path, dtype={"recording_id": str, "sub_db": str})
    missing = [c for c in ("recording_id", "sub_db", "label") if c not in table]
    if missing:
        raise ValueError(f"{path.name} lacks required column(s): {missing}")
    if table["recording_id"].duplicated().any():
        raise ValueError(f"{path.name} contains a recording id more than once")
    names = (list(feature_names) if feature_names is not None
             else [c for c in table.columns if c not in META_COLUMNS])
    absent = [c for c in names if c not in table]
    if absent:
        raise ValueError(f"{path.name} lacks {len(absent)} feature column(s), e.g. {absent[:3]}")
    if not names:
        raise ValueError("no feature columns found")

    keep = table["sub_db"].isin([*development_groups, holdout_group])
    if exclude_unsure:
        if "sqi_flag" not in table:
            raise ValueError("exclude_unsure=True but the table has no sqi_flag column")
        keep &= table["sqi_flag"] == 1
    table = table[keep].reset_index(drop=True)
    if not set(table["label"].unique()) <= {0, 1}:
        raise ValueError("label must contain only 0 (normal) and 1 (abnormal)")
    found = set(table["sub_db"])
    lost = [g for g in (*development_groups, holdout_group) if g not in found]
    if lost:
        raise ValueError(f"no recordings for database(s) {lost} in {path.name}")

    X = table[names].astype(float)
    if np.isinf(X.to_numpy()).any():
        raise ValueError("feature table contains infinite values; AdaBoostAbstain accepts "
                         "NaN (missing) but not inf")
    return FeatureData(
        X=X, y=table["label"].to_numpy(dtype=int), groups=table["sub_db"].to_numpy(dtype=str),
        ids=table["recording_id"].to_numpy(dtype=str),
        sqi=table["sqi_flag"].to_numpy() if "sqi_flag" in table else None,
        feature_names=list(names))


# ================================================================== helpers
def _json_default(value: Any) -> Any:
    """Lets ``json`` write numpy numbers, arrays, tuples and paths."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (set, tuple)):
        return list(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot write {type(value).__name__} to JSON")


def write_json(path: Union[str, Path], data: Any) -> None:
    """Writes ``data`` as readable JSON (creating the folder).

    Args:
        path: Destination file.
        data: JSON-compatible data (numpy values and tuples are converted).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")


def read_json(path: Union[str, Path]) -> Any:
    """Reads a JSON file.

    Args:
        path: The file.

    Returns:
        The parsed content.

    Raises:
        FileNotFoundError: With a hint about which stage creates the file.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier stage that creates it.")
    return json.loads(path.read_text(encoding="utf-8"))


def _adaboost_params(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Returns the AdaBoostAbstain keyword arguments from the settings."""
    return dict(settings["adaboost"])


def _threshold_option(value: Any) -> Union[float, str]:
    """Validates ``adaboost_threshold``: a number or ``"inner_lodo"``."""
    if isinstance(value, str):
        if value != "inner_lodo":
            raise ValueError("adaboost_threshold must be a number or 'inner_lodo'")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("adaboost_threshold must be a number or 'inner_lodo'")
    return float(value)


def _balance_weights(held_out: Sequence[str]) -> np.ndarray:
    """Weights that give every database the same total weight.

    Args:
        held_out: Database of each recording.

    Returns:
        ``1 / (size of the recording's database)`` per recording.
    """
    series = pd.Series(np.asarray(held_out).astype(str))
    return (1.0 / series.groupby(series).transform("size")).to_numpy()


def _grid(step: float) -> np.ndarray:
    """Threshold grid 0..1 with the given step, plus ``inf`` (model off)."""
    if not 0 < step <= 0.5:
        raise ValueError("ensemble grid_step must be in (0, 0.5]")
    return np.append(np.linspace(0.0, 1.0, int(round(1.0 / step)) + 1), np.inf)


def _metric_row(y: np.ndarray, pred: np.ndarray, score: np.ndarray) -> dict[str, float]:
    """Metrics of one set of recordings (see ``compute_metrics``)."""
    return compute_metrics(y, pred, score)


def _log_metric_dict(logger: NullLogger, prefix: str, m: Mapping[str, float]) -> None:
    """Logs se / sp / macc / roc_auc / accuracy of one result under ``prefix``."""
    logger.log_metrics({f"{prefix}.{k}": m[k] for k in ("se", "sp", "macc", "accuracy", "roc_auc")
                        if k in m})


# =============================================================== 1. AdaBoost
def _fit_adaboost(data: FeatureData, settings: Mapping[str, Any],
                  train_index: np.ndarray) -> AdaBoostAbstain:
    """Trains AdaBoost-abstain on the given rows, applying the weighting options.

    Rows of databases in ``train_exclude_groups`` are dropped. With
    ``adaboost_weighting == "equal_database"`` every remaining database gets the
    same total weight; with ``"none"`` (default) all recordings weigh the same.

    Args:
        data: The feature table.
        settings: ``config.TRAINING``.
        train_index: Positions of the candidate training rows.

    Returns:
        The fitted model.

    Raises:
        ValueError: On an unknown weighting option.
    """
    mode = settings.get("adaboost_weighting", "none")
    if mode not in ("none", "equal_database"):
        raise ValueError("adaboost_weighting must be 'none' or 'equal_database'")
    excluded = set(settings.get("train_exclude_groups", ()))
    idx = np.asarray(train_index)
    if excluded:
        idx = idx[~np.isin(data.groups[idx], list(excluded))]
    weights = _balance_weights(data.groups[idx]) if mode == "equal_database" else None
    return AdaBoostAbstain(**_adaboost_params(settings)).fit(
        data.X.to_numpy(dtype=float)[idx], data.y[idx], sample_weight=weights)


def run_adaboost_lodo(data: FeatureData, settings: Mapping[str, Any],
                      verbose: bool = True) -> LodoResult:
    """Leave-one-database-out evaluation of AdaBoost-abstain.

    The holdout database is never used. Missing feature values go to the model
    as NaN (the stumps abstain).

    Args:
        data: The feature table.
        settings: ``config.TRAINING``.
        verbose: Let the evaluator print one line per fold.

    Returns:
        The evaluator's ``LodoResult`` (per-fold table, summary, pooled
        metrics, out-of-fold scores).
    """
    X = data.X.to_numpy(dtype=float)
    y = data.y

    def fit_predict(train_index: np.ndarray, test_index: np.ndarray) -> np.ndarray:
        """Trains AdaBoost (with the weighting options) on the training rows and returns the abnormal probability of the test rows."""
        model = _fit_adaboost(data, settings, train_index)
        return model.predict_proba(X[test_index])[:, 1]

    return lodo_evaluate(
        fit_predict, y, data.groups, data.ids,
        development_groups=tuple(settings["development_groups"]),
        holdout_group=settings["holdout_group"],
        threshold=_threshold_option(settings["adaboost_threshold"]),
        balance_groups=bool(settings["balance_groups"]),
        min_class_count=int(settings["min_class_count"]), verbose=verbose)


def choose_final_threshold(oof: pd.DataFrame, settings: Mapping[str, Any]) -> float:
    """Fixes the AdaBoost-only threshold for the holdout, from development data.

    Args:
        oof: Out-of-fold table of a LODO run (columns ``y``, ``score``, ``held_out``).
        settings: ``config.TRAINING`` (``final_threshold``, ``balance_groups``).

    Returns:
        The number from the settings, or the threshold maximizing (Se + Sp) / 2
        on the pooled OOF scores when the setting is ``"oof"``.

    Raises:
        ValueError: If the setting is neither ``"oof"`` nor a number.
    """
    option = settings["final_threshold"]
    if option == "oof":
        return float(threshold_from_oof(oof, bool(settings["balance_groups"])))
    if isinstance(option, bool) or not isinstance(option, (int, float)):
        raise ValueError("final_threshold must be 'oof' or a number")
    return float(option)


def lodo_report_text(result: LodoResult, final_threshold: float, optimistic: dict[str, float]
                     ) -> str:
    """Text report of an AdaBoost LODO run.

    Args:
        result: The LODO result.
        final_threshold: The threshold fixed for the holdout.
        optimistic: Metrics of the OOF scores at ``final_threshold`` (tuned on
            the same scores, therefore optimistic).

    Returns:
        A multi-line string.
    """
    return "\n".join([
        "AdaBoost-abstain, 124 features", result.report(), "",
        f"Final threshold fixed for the holdout: {final_threshold:.4f}",
        "  at this threshold the pooled OOF scores give (OPTIMISTIC, it was tuned on them): "
        f"Se {optimistic['se']:.3f}, Sp {optimistic['sp']:.3f}, MAcc {optimistic['macc']:.3f}"])


def run_adaboost_stage(data: FeatureData, settings: Mapping[str, Any], run_dir: Union[str, Path],
                       logger: Optional[NullLogger] = None, verbose: bool = True
                       ) -> dict[str, Any]:
    """Stage 1: LODO, final threshold, saved results.

    Writes into ``run_dir``: ``adaboost_lodo_per_fold.csv``, ``..._summary.csv``,
    ``..._oof.csv``, ``..._pooled.json``, ``..._report.txt``,
    ``adaboost_final_threshold.json`` and ``run_settings.json``.

    Args:
        data: The feature table.
        settings: ``config.TRAINING``.
        run_dir: Folder of this run (created).
        logger: Optional MLflow logger.
        verbose: Let the evaluator print one line per fold.

    Returns:
        Dictionary with ``result`` (the ``LodoResult``), ``final_threshold`` and
        ``report`` (text).
    """
    logger = logger or NullLogger()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.log_params({"data": data.summary(), "training": settings})

    result = run_adaboost_lodo(data, settings, verbose)
    threshold = choose_final_threshold(result.oof, settings)
    pred = (result.oof["score"].to_numpy() > threshold).astype(int)
    optimistic = _metric_row(result.oof["y"].to_numpy(), pred, result.oof["score"].to_numpy())
    report = lodo_report_text(result, threshold, optimistic)

    result.per_fold.to_csv(run_dir / "adaboost_lodo_per_fold.csv")
    result.summary.to_csv(run_dir / "adaboost_lodo_summary.csv")
    result.oof.to_csv(run_dir / ADABOOST_OOF, index=False)
    write_json(run_dir / "adaboost_lodo_pooled.json", result.pooled)
    (run_dir / "adaboost_lodo_report.txt").write_text(report + "\n", encoding="utf-8")
    write_json(run_dir / ADABOOST_FINAL, {
        "threshold": threshold, "source": str(settings["final_threshold"]),
        "n_oof_recordings": int(len(result.oof))})
    write_json(run_dir / "run_settings.json", {"training": settings, "data": data.summary()})

    for held_out, row in result.per_fold.iterrows():
        _log_metric_dict(logger, f"adaboost.lodo.{held_out}", row.to_dict())
    for stat in ("mean", "sd", "mean_reliable"):
        _log_metric_dict(logger, f"adaboost.lodo.{stat}", result.summary.loc[stat].to_dict())
    _log_metric_dict(logger, "adaboost.lodo.pooled", result.pooled)
    logger.log_metrics({"adaboost.final_threshold": threshold})
    return {"result": result, "final_threshold": threshold, "report": report}


# ================================================================= 2. CNN plan
def cnn_recordings_from_npz(path: Union[str, Path]) -> pd.DataFrame:
    """Lists the recordings that have CNN cycles, without loading the big array.

    Args:
        path: ``cnn_cycles.npz`` written by ``data/cnn_data.py``.

    Returns:
        DataFrame ``recording_id``, ``sub_db``, ``y`` (one row per recording)
        and ``n_cycles``.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a recording has more than one label or database.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it first:  python ml/src/data/cnn_data.py")
    with np.load(path, allow_pickle=False) as npz:       # arrays are read one by one, lazily
        frame = pd.DataFrame({"recording_id": npz["recording_id"].astype(str),
                              "sub_db": npz["sub_db"].astype(str), "y": npz["y"].astype(int)})
    grouped = frame.groupby("recording_id", sort=False)
    if (grouped["y"].nunique() > 1).any() or (grouped["sub_db"].nunique() > 1).any():
        raise ValueError("a recording has several labels or databases in the npz file")
    out = grouped.agg(sub_db=("sub_db", "first"), y=("y", "first"),
                      n_cycles=("y", "size")).reset_index()
    return out


def _split_train_val(recordings: pd.DataFrame, val_fraction: float, seed: int
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Splits RECORDINGS (not cycles) into training and validation, stratified.

    Args:
        recordings: Rows ``recording_id``, ``sub_db``, ``y``.
        val_fraction: Share of recordings used for validation.
        seed: Random seed.

    Returns:
        ``(train_ids, val_ids)`` sorted arrays of recording ids.

    Raises:
        ValueError: If the validation part would contain one class only.
    """
    index = np.arange(len(recordings))
    strata = (recordings["sub_db"].astype(str) + recordings["y"].astype(str)).to_numpy()
    try:
        train, val = train_test_split(index, test_size=val_fraction, random_state=seed,
                                      stratify=strata)
    except ValueError:                       # a (database, class) cell has fewer than 2 members
        train, val = train_test_split(index, test_size=val_fraction, random_state=seed)
    if recordings["y"].to_numpy()[val].min() == recordings["y"].to_numpy()[val].max():
        raise ValueError("the validation recordings contain one class only; "
                         "increase cnn.val_fraction")
    ids = recordings["recording_id"].to_numpy()
    return np.sort(ids[train]), np.sort(ids[val])


def make_cnn_fold_plan(recordings: pd.DataFrame, settings: Mapping[str, Any],
                       include_final: bool = False) -> dict[str, Any]:
    """Decides which recordings each CNN training run uses.

    One fold per development database (``lodo_<db>``: train on the other
    development databases, test on this one) and, only if ``include_final``,
    ``final`` (train on all development databases, test on the holdout). Inside
    each training set a stratified random share of RECORDINGS is set aside for
    early stopping (``cnn.val_fraction``).

    Leave ``include_final`` False until the LODO work is finished: the final
    fold makes Colab score the holdout database.

    Args:
        recordings: Rows ``recording_id``, ``sub_db``, ``y`` (0/1), one per
            recording that has CNN cycles.
        settings: ``config.TRAINING``.
        include_final: Add the ``final`` fold.

    Returns:
        A JSON-compatible dictionary (see ``save_cnn_fold_plan``).

    Raises:
        ValueError: If a development database is missing from ``recordings``.
    """
    dev = tuple(settings["development_groups"])
    holdout = settings["holdout_group"]
    cnn = settings["cnn"]
    present = set(recordings["sub_db"])
    lost = [g for g in dev if g not in present]
    if lost:
        raise ValueError(f"no CNN recordings for database(s) {lost}")

    def build(name: str, held_out: str, train_groups: Sequence[str]) -> dict[str, Any]:
        """Builds one CNN fold: a stratified random train/validation split of the training recordings, and the test recordings of the held-out database."""
        pool = recordings[recordings["sub_db"].isin(train_groups)].reset_index(drop=True)
        train_ids, val_ids = _split_train_val(pool, float(cnn["val_fraction"]),
                                              int(cnn["split_seed"]))
        test_ids = recordings.loc[recordings["sub_db"] == held_out, "recording_id"]
        return {"name": name, "held_out": held_out, "train_groups": list(train_groups),
                "train_ids": train_ids.tolist(), "val_ids": val_ids.tolist(),
                "test_ids": sorted(test_ids.astype(str).tolist())}

    folds = [build(f"lodo_{g}", g, [d for d in dev if d != g]) for g in dev]
    if include_final:
        if holdout not in present:
            raise ValueError(f"no CNN recordings for holdout database {holdout!r}")
        folds.append(build("final", holdout, list(dev)))
    return {"version": PLAN_VERSION, "development_groups": list(dev), "holdout_group": holdout,
            "val_fraction": cnn["val_fraction"], "split_seed": cnn["split_seed"],
            "train_kwargs": dict(cnn["train"]), "scores_file": cnn["scores_file"],
            "folds": folds}


def save_cnn_fold_plan(plan: Mapping[str, Any], path: Union[str, Path]) -> None:
    """Writes the plan that Colab reads.

    Args:
        plan: Result of ``make_cnn_fold_plan``.
        path: Destination ``cnn_fold_plan.json``.
    """
    write_json(path, plan)


def load_cnn_scores(path: Union[str, Path], plan: Mapping[str, Any],
                    settings: Mapping[str, Any], folds: Optional[Sequence[str]] = None
                    ) -> pd.DataFrame:
    """Turns Colab's per-cycle probabilities into one score per recording.

    The CSV has one row per cardiac cycle: ``recording_id``, ``fold`` (a fold
    name of the plan) and ``score`` (the CNN's abnormal-probability). Every
    recording in a fold's ``test_ids`` must have at least one cycle, and no other
    recording may appear in that fold.

    Args:
        path: The CSV written in Colab.
        plan: The plan the Colab run followed.
        settings: ``config.TRAINING`` (``cnn.aggregation``, ``cnn.cycle_threshold``).
        folds: Fold names to read (default: every fold of the plan that
            appears in the file, except ``final``).

    Returns:
        DataFrame ``recording_id``, ``fold``, ``held_out``, ``cnn_score``.

    Raises:
        FileNotFoundError: If the CSV does not exist.
        ValueError: On missing columns, scores outside [0, 1] or NaN, recordings
            that do not belong to the fold, or recordings without scores.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Train the CNN in Colab with the plan and copy the "
            f"scores file here.")
    raw = pd.read_csv(path, dtype={"recording_id": str, "fold": str})
    missing = [c for c in ("recording_id", "fold", "score") if c not in raw]
    if missing:
        raise ValueError(f"{path.name} lacks column(s) {missing}")
    if not np.isfinite(raw["score"].to_numpy(dtype=float)).all():
        raise ValueError("CNN scores contain NaN or infinity")
    if (raw["score"] < 0).any() or (raw["score"] > 1).any():
        raise ValueError("CNN scores must be probabilities in [0, 1]")

    by_name = {f["name"]: f for f in plan["folds"]}
    wanted = list(folds) if folds is not None else [
        n for n in by_name if n != "final" and n in set(raw["fold"])]
    if not wanted:
        raise ValueError("the scores file contains none of the plan's folds")
    unknown = sorted(set(raw["fold"]) - set(by_name))
    if unknown:
        raise ValueError(f"{path.name} has fold name(s) not in the plan: {unknown}")

    parts = []
    for name in wanted:
        if name not in by_name:
            raise ValueError(f"fold {name!r} is not in the plan")
        expected = set(by_name[name]["test_ids"])
        rows = raw[raw["fold"] == name]
        got = set(rows["recording_id"])
        if got - expected:
            raise ValueError(f"fold {name}: {len(got - expected)} recording(s) are not in its "
                             f"test set, e.g. {sorted(got - expected)[:3]}")
        if expected - got:
            raise ValueError(f"fold {name}: {len(expected - got)} test recording(s) have no "
                             f"CNN score, e.g. {sorted(expected - got)[:3]}")
        agg = aggregate_cycle_scores(rows["score"].to_numpy(), rows["recording_id"].to_numpy(),
                                     settings["cnn"]["aggregation"],
                                     float(settings["cnn"]["cycle_threshold"]))
        part = agg.rename("cnn_score").rename_axis("recording_id").reset_index()
        part["fold"] = name
        part["held_out"] = by_name[name]["held_out"]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)[["recording_id", "fold", "held_out", "cnn_score"]]


# ============================================================== 3. Ensemble
@dataclass
class EnsembleLodoResult:
    """Result of ``run_ensemble_lodo``.

    Attributes:
        per_fold: One row per (held-out database, model) with the thresholds
            used and the metrics. Models: ``ensemble``, ``adaboost``, ``cnn``
            (each single model with its own threshold, tuned the same way).
        summary: Mean and SD over databases, per model.
        oof: One row per recording: ids, database, label, both scores, the
            ensemble margin and prediction.
        final: Thresholds fixed for the holdout (tuned on all development OOF
            scores): ``thr_abn``, ``thr_cnn`` (OR rule), ``thr_abn_alone``,
            ``thr_cnn_alone``, and the tuning ``se``, ``sp``, ``macc``.
        n_missing_cnn: Recordings that had no CNN score and got 0.0.
    """

    per_fold: pd.DataFrame
    summary: pd.DataFrame
    oof: pd.DataFrame
    final: dict[str, float]
    n_missing_cnn: int

    def report(self) -> str:
        """Formats the result as text.

        Returns:
            A multi-line string.
        """
        cols = ["n", "thr_abn", "thr_cnn", "se", "sp", "macc", "roc_auc"]
        fmt = {c: "{:.3f}".format for c in cols[1:]}
        lines = ["Ensemble LODO (thresholds of a fold are tuned on the OTHER databases' "
                 "out-of-fold scores)"]
        for model in ("ensemble", "adaboost", "cnn"):
            block = self.per_fold[self.per_fold["model"] == model].set_index("held_out")
            lines += ["", f"[{model}]", block[cols].to_string(formatters=fmt, na_rep="n/a")]
        lines += ["", "Across databases (unweighted mean, SD with N-1):",
                  self.summary.to_string(float_format="{:.3f}".format, na_rep="n/a"), "",
                  f"Recordings without a CNN score (set to 0.0): {self.n_missing_cnn}",
                  "Final thresholds fixed for the holdout: "
                  + ", ".join(f"{k} {v:.3f}" for k, v in self.final.items())]
        return "\n".join(lines)


def _margin(abn: np.ndarray, cnn: np.ndarray, thr_abn: float, thr_cnn: float) -> np.ndarray:
    """Continuous score of the OR rule: positive means abnormal.

    ``max(abn - thr_abn, cnn - thr_cnn) > 0`` is exactly
    ``abn > thr_abn or cnn > thr_cnn``. ``-inf`` (both models off) is replaced
    by a large negative number so that it can be scored.
    """
    return np.maximum(np.maximum(abn - thr_abn, cnn - thr_cnn), MARGIN_FLOOR)


def run_ensemble_lodo(abn_oof: pd.DataFrame, cnn_scores: pd.DataFrame,
                      settings: Mapping[str, Any]) -> EnsembleLodoResult:
    """Potes's OR rule evaluated leave-one-database-out, on out-of-fold scores.

    Args:
        abn_oof: AdaBoost OOF table (``recording_id``, ``held_out``, ``y``,
            ``score``), from ``run_adaboost_stage``.
        cnn_scores: Recording-level CNN OOF scores from ``load_cnn_scores``
            (``recording_id``, ``held_out``, ``cnn_score``).
        settings: ``config.TRAINING``.

    Returns:
        An ``EnsembleLodoResult``.

    Raises:
        ValueError: If a recording's database differs between the two score
            tables.
    """
    table = abn_oof[["recording_id", "held_out", "y", "score"]].rename(columns={"score": "abn"})
    table["recording_id"] = table["recording_id"].astype(str)
    cnn = cnn_scores[["recording_id", "held_out", "cnn_score"]].rename(
        columns={"held_out": "cnn_held_out"})
    table = table.merge(cnn, on="recording_id", how="left")
    clash = table["cnn_held_out"].notna() & (table["cnn_held_out"] != table["held_out"])
    if clash.any():
        raise ValueError(f"{int(clash.sum())} recording(s) belong to different databases in "
                         "the AdaBoost and CNN score tables")
    missing = table["cnn_score"].isna()
    table["cnn_missing"] = missing
    table["cnn"] = table["cnn_score"].fillna(0.0)
    table = table.drop(columns=["cnn_held_out", "cnn_score"])
    weights = (_balance_weights(table["held_out"]) if settings["balance_groups"]
               else np.ones(len(table)))
    grid = _grid(float(settings["ensemble"]["grid_step"]))
    dev = tuple(settings["development_groups"])
    min_count = int(settings["min_class_count"])

    rows = []
    margins = np.zeros(len(table))
    preds = np.zeros(len(table), dtype=int)
    for g in dev:
        test = (table["held_out"] == g).to_numpy()
        rest = ~test
        a, c, y = table["abn"].to_numpy(), table["cnn"].to_numpy(), table["y"].to_numpy()
        tuned = tune_thresholds(a[rest], c[rest], y[rest], grid, weights[rest])
        thr_a_alone = threshold_from_scores(y[rest], a[rest], weights[rest])
        thr_c_alone = threshold_from_scores(y[rest], c[rest], weights[rest])
        margin = _margin(a[test], c[test], tuned.thr_abn, tuned.thr_cnn)
        margins[test] = margin
        preds[test] = (margin > 0).astype(int)
        n_abn = int(y[test].sum())
        note = ("unreliable (few " + ("abnormal" if n_abn < min_count else "normal") + ")"
                if min(n_abn, int(test.sum()) - n_abn) < min_count else "")
        variants = {
            "ensemble": (preds[test], margin, tuned.thr_abn, tuned.thr_cnn),
            "adaboost": ((a[test] > thr_a_alone).astype(int), a[test], thr_a_alone, np.nan),
            "cnn": ((c[test] > thr_c_alone).astype(int), c[test], np.nan, thr_c_alone)}
        for model, (pred, score, ta, tc) in variants.items():
            m = _metric_row(y[test], pred, score)
            rows.append({"held_out": g, "model": model, "thr_abn": ta, "thr_cnn": tc,
                         **{k: m[k] for k in ("n", "se", "sp", "macc", "accuracy", "roc_auc",
                                              "tp", "fn", "tn", "fp")}, "note": note})

    per_fold = pd.DataFrame(rows)
    value_cols = ["se", "sp", "macc", "roc_auc"]
    summary = pd.concat(
        {"mean": per_fold.groupby("model")[value_cols].mean(),
         "sd": per_fold.groupby("model")[value_cols].std(ddof=1)}, axis=1)
    summary.columns = [f"{stat}_{col}" for stat, col in summary.columns]
    summary = summary.loc[["ensemble", "adaboost", "cnn"]]

    a, c, y = table["abn"].to_numpy(), table["cnn"].to_numpy(), table["y"].to_numpy()
    final_tuned = tune_thresholds(a, c, y, grid, weights)
    final = {"thr_abn": final_tuned.thr_abn, "thr_cnn": final_tuned.thr_cnn,
             "thr_abn_alone": threshold_from_scores(y, a, weights),
             "thr_cnn_alone": threshold_from_scores(y, c, weights),
             "tuning_se": final_tuned.se, "tuning_sp": final_tuned.sp,
             "tuning_macc": final_tuned.macc}
    oof = table.assign(margin=margins, prediction=preds)
    return EnsembleLodoResult(per_fold, summary, oof, final, int(missing.sum()))


def run_ensemble_stage(abn_oof: pd.DataFrame, cnn_scores: pd.DataFrame,
                       settings: Mapping[str, Any], run_dir: Union[str, Path],
                       logger: Optional[NullLogger] = None) -> EnsembleLodoResult:
    """Stage 4: ensemble LODO plus the final threshold pair, saved.

    Writes ``ensemble_lodo_per_fold.csv``, ``ensemble_lodo_summary.csv``,
    ``ensemble_lodo_oof.csv``, ``ensemble_lodo_report.txt`` and
    ``ensemble_final_thresholds.json`` into ``run_dir``.

    Args:
        abn_oof: AdaBoost out-of-fold table.
        cnn_scores: Recording-level CNN scores of the LODO folds.
        settings: ``config.TRAINING``.
        run_dir: Run folder.
        logger: Optional MLflow logger.

    Returns:
        The ``EnsembleLodoResult``.
    """
    logger = logger or NullLogger()
    run_dir = Path(run_dir)
    result = run_ensemble_lodo(abn_oof, cnn_scores, settings)
    result.per_fold.to_csv(run_dir / "ensemble_lodo_per_fold.csv", index=False)
    result.summary.to_csv(run_dir / "ensemble_lodo_summary.csv")
    result.oof.to_csv(run_dir / "ensemble_lodo_oof.csv", index=False)
    (run_dir / "ensemble_lodo_report.txt").write_text(result.report() + "\n", encoding="utf-8")
    write_json(run_dir / ENSEMBLE_FINAL, {**result.final, "n_missing_cnn": result.n_missing_cnn,
                                          "aggregation": settings["cnn"]["aggregation"]})
    for _, row in result.per_fold.iterrows():
        _log_metric_dict(logger, f"{row['model']}.lodo.{row['held_out']}", row.to_dict())
    for model, row in result.summary.iterrows():
        logger.log_metrics({f"{model}.lodo.{k}": v for k, v in row.items()})
    logger.log_metrics({f"ensemble.final.{k}": v for k, v in result.final.items()})
    return result



# =========================================== 5. Diagnosis (never uses holdout)
def run_within_database_cv(data: FeatureData, settings: Mapping[str, Any]
                           ) -> pd.DataFrame:
    """Potes-style evaluation: random folds inside every development database.

    Recordings of each (database, class) cell are spread over ``K`` folds
    (``within_db.n_folds``). For fold ``k`` one model is trained on the other
    folds of ALL development databases and scores fold ``k``. Each development
    recording is scored exactly once. The holdout database is not used.

    LEAKY by construction (no patient ids are available): see the module docstring.

    Args:
        data: The feature table.
        settings: ``config.TRAINING`` (``within_db.n_folds``, ``within_db.seed``).

    Returns:
        DataFrame ``recording_id``, ``held_out`` (the recording's database),
        ``y``, ``score``, ``fold``.
    """
    cfg_w = settings.get("within_db", {})
    k, seed = int(cfg_w.get("n_folds", 5)), int(cfg_w.get("seed", 0))
    dev = np.flatnonzero(np.isin(data.groups, list(settings["development_groups"])))
    strata = np.char.add(data.groups[dev].astype(str), data.y[dev].astype(str))
    X = data.X.to_numpy(dtype=float)
    score = np.full(len(dev), np.nan)
    fold_of = np.full(len(dev), -1)
    splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for number, (tr, te) in enumerate(splitter.split(np.zeros(len(dev)), strata)):
        model = _fit_adaboost(data, settings, dev[tr])
        score[te] = model.predict_proba(X[dev[te]])[:, 1]
        fold_of[te] = number
    return pd.DataFrame({"recording_id": data.ids[dev], "held_out": data.groups[dev],
                         "y": data.y[dev], "score": score, "fold": fold_of})


def threshold_from_within_database(data: FeatureData, settings: Mapping[str, Any]) -> float:
    """Decision threshold from the within-database split (Potes-style, leaky).

    Leave-one-database-out scores are shortcut-driven and can give a threshold
    that calls (almost) everything one class. The within-database out-of-fold
    scores give a sensible operating point (about equal sensitivity and
    specificity inside the training databases), which is what a prototype needs.
    It says nothing about a new device.

    Args:
        data: The feature table.
        settings: ``config.TRAINING``.

    Returns:
        The threshold maximizing (Se + Sp) / 2 on the pooled out-of-fold scores,
        databases weighted equally if ``balance_groups`` is set.
    """
    oof = run_within_database_cv(data, settings)
    return float(threshold_from_oof(oof, bool(settings["balance_groups"])))


def _per_database_metrics(oof: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """MAcc and ROC-AUC of every database in an OOF table at one threshold."""
    rows = {}
    for g, part in oof.groupby("held_out"):
        pred = (part["score"].to_numpy() > threshold).astype(int)
        m = _metric_row(part["y"].to_numpy(), pred, part["score"].to_numpy())
        rows[g] = {"macc": m["macc"], "roc_auc": m["roc_auc"], "n": m["n"]}
    return pd.DataFrame(rows).T


def run_diagnose_stage(data: FeatureData, settings: Mapping[str, Any],
                       run_dir: Union[str, Path], logger: Optional[NullLogger] = None,
                       verbose: bool = False) -> dict[str, Any]:
    """Explains the leave-one-database-out result by comparing variants.

    Variants (all AdaBoost-abstain, threshold ``adaboost_threshold`` if it is a
    number, else 0.5; the holdout database is never used):

      1. leave-one-database-out, all recordings weigh the same
      2. leave-one-database-out, equal weight per database
      3. leave-one-database-out, equal weight per database, without database
         ``diagnose_exclude_group`` (default ``e``) in training
      4. random split inside databases, all recordings weigh the same
      5. random split inside databases, equal weight per database

    Writes ``diagnose_macc.csv``, ``diagnose_auc.csv`` and
    ``diagnose_report.txt`` into ``run_dir``.

    Args:
        data: The feature table.
        settings: ``config.TRAINING``.
        run_dir: Run folder (created).
        logger: Optional MLflow logger.
        verbose: Let the evaluator print one line per fold.

    Returns:
        Dictionary with ``macc`` and ``auc`` (DataFrames: variant x database,
        plus ``mean``) and ``report`` (text).
    """
    logger = logger or NullLogger()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    thr = settings["adaboost_threshold"]
    thr = 0.5 if isinstance(thr, str) else float(thr)
    leave_out = settings.get("diagnose_exclude_group", "e")

    def variant(**over: Any) -> dict[str, Any]:
        """Returns a copy of the settings with some values replaced (one diagnosis variant)."""
        out = copy.deepcopy(dict(settings))
        out.update(over)
        out["adaboost_threshold"] = thr
        return out

    plan = [
        ("1 leave-one-db-out", "lodo", variant(adaboost_weighting="none", train_exclude_groups=())),
        ("2 leave-one-db-out, equal db weight", "lodo",
         variant(adaboost_weighting="equal_database", train_exclude_groups=())),
        (f"3 leave-one-db-out, equal weight, no {leave_out} in training", "lodo",
         variant(adaboost_weighting="equal_database", train_exclude_groups=(leave_out,))),
        ("4 random split inside dbs", "within",
         variant(adaboost_weighting="none", train_exclude_groups=())),
        ("5 random split inside dbs, equal db weight", "within",
         variant(adaboost_weighting="equal_database", train_exclude_groups=())),
    ]
    macc_rows, auc_rows = {}, {}
    for name, kind, cfg_v in plan:
        if kind == "lodo":
            table = run_adaboost_lodo(data, cfg_v, verbose).per_fold[["macc", "roc_auc"]]
        else:
            table = _per_database_metrics(run_within_database_cv(data, cfg_v), thr)
        macc_rows[name], auc_rows[name] = table["macc"], table["roc_auc"]
    macc, auc = pd.DataFrame(macc_rows).T, pd.DataFrame(auc_rows).T
    macc["mean"], auc["mean"] = macc.mean(axis=1), auc.mean(axis=1)
    macc.to_csv(run_dir / "diagnose_macc.csv")
    auc.to_csv(run_dir / "diagnose_auc.csv")

    fmt = "{:.3f}".format
    report = "\n".join([
        "Diagnosis: why does leave-one-database-out fail?",
        f"(AdaBoost-abstain, threshold {thr}; holdout database untouched)", "",
        "MAcc = (Se + Sp) / 2   [0.5 = guessing]", macc.to_string(float_format=fmt), "",
        "ROC-AUC   [0.5 = guessing]", auc.to_string(float_format=fmt), "",
        "How to read it:",
        " - 4/5 much higher than 1/2/3: the model succeeds when the database was seen in",
        "   training. Rows 4/5 are leaky (no patient ids), so they overstate real accuracy.",
        " - 2 better than 1: the biggest database was dominating.",
        " - 3 better than 2: database e was misleading the model.",
        " - all of 1/2/3 near 0.5: the 124 features do not transfer between devices."])
    (run_dir / "diagnose_report.txt").write_text(report + "\n", encoding="utf-8")
    for name in macc.index:
        logger.log_metrics({f"diagnose.{name[0]}.macc_mean": macc.loc[name, "mean"],
                            f"diagnose.{name[0]}.auc_mean": auc.loc[name, "mean"]})
    return {"macc": macc, "auc": auc, "report": report}


# ================================================================= 4. Holdout
def _fit_final_adaboost(data: FeatureData, settings: Mapping[str, Any],
                        train_index: np.ndarray) -> AdaBoostAbstain:
    """Trains the final AdaBoost on the given development rows."""
    return _fit_adaboost(data, settings, train_index)


def _holdout_report(primary: str, result: HoldoutResult, extra: pd.DataFrame,
                    thresholds: Mapping[str, float]) -> str:
    """Text report of the single holdout look."""
    m, b = result.metrics, result.baseline
    lines = [f"FINAL TEST on holdout database '{result.group}' (n = {m['n']}), one look",
             f"Primary model (decided in config before this look): {primary}",
             f"  Se {m['se']:.3f} | Sp {m['sp']:.3f} | MAcc {m['macc']:.3f} | "
             f"accuracy {m['accuracy']:.3f} | ROC-AUC {m['roc_auc']:.3f}",
             f"  always-normal baseline: accuracy {b['accuracy']:.3f}, MAcc {b['macc']:.3f}",
             result.confusion.to_string(), "",
             "Thresholds (all fixed from development data before this look): "
             + ", ".join(f"{k} {v:.3f}" for k, v in thresholds.items()), "",
             "All models on the same look (information only):",
             extra.to_string(index=False, float_format="{:.3f}".format, na_rep="n/a")]
    return "\n".join(lines)


def run_holdout_stage(data: FeatureData, settings: Mapping[str, Any], run_dir: Union[str, Path],
                      lock_path: Union[str, Path], model: str,
                      cnn_holdout: Optional[pd.DataFrame] = None,
                      logger: Optional[NullLogger] = None,
                      adaboost_threshold: Optional[float] = None) -> dict[str, Any]:
    """Final test on the holdout database, exactly once.

    Thresholds are READ from the files written by the earlier stages
    (``adaboost_final_threshold.json``, ``ensemble_final_thresholds.json``), so
    they were fixed before the holdout was scored. The AdaBoost model is trained
    on all development databases. The primary model goes through
    ``evaluate_holdout`` (which writes ``lock_path`` and refuses a second look);
    the other models are scored on the same predictions for information.

    Writes ``holdout_report.txt``, ``holdout_predictions.csv``,
    ``holdout_metrics.json`` and ``adaboost_final.json`` (the trained stumps, as
    plain numbers) into ``run_dir``.

    Args:
        data: The feature table.
        settings: ``config.TRAINING``.
        run_dir: Run folder holding the earlier stages' results.
        lock_path: Lock file of the holdout database (one per dataset, NOT per
            run, so a new run name cannot bypass it).
        model: ``"ensemble"`` or ``"adaboost"``: the primary model.
        cnn_holdout: Recording-level CNN scores of the ``final`` fold (from
            ``load_cnn_scores``). Required when ``model == "ensemble"``.
        logger: Optional MLflow logger.
        adaboost_threshold: Threshold for the AdaBoost model, fixed from
            development data by the caller (for example the one the deployed
            model uses). ``None``: read ``adaboost_final_threshold.json``.

    Returns:
        Dictionary with ``result`` (``HoldoutResult``), ``extra`` (all models'
        metrics), ``thresholds`` and ``report``.

    Raises:
        ValueError: On an unknown model, or a missing CNN score table.
        HoldoutAlreadyUsed: If the lock file exists.
        FileNotFoundError: If a threshold file is missing.
    """
    if model not in FINAL_MODELS:
        raise ValueError(f"model must be one of {FINAL_MODELS}")
    if model == "ensemble" and cnn_holdout is None:
        raise ValueError("the ensemble needs the CNN scores of the 'final' fold")
    logger = logger or NullLogger()
    run_dir = Path(run_dir)
    dev = tuple(settings["development_groups"])
    holdout = settings["holdout_group"]

    thr_adaboost = (float(adaboost_threshold) if adaboost_threshold is not None
                    else float(read_json(run_dir / ADABOOST_FINAL)["threshold"]))
    thresholds = {"adaboost_alone": thr_adaboost}
    if model == "ensemble":
        ens = read_json(run_dir / ENSEMBLE_FINAL)
        thresholds.update({"thr_abn": float(ens["thr_abn"]), "thr_cnn": float(ens["thr_cnn"]),
                           "cnn_alone": float(ens["thr_cnn_alone"])})
        cnn_lookup = cnn_holdout.set_index("recording_id")["cnn_score"]

    captured: dict[str, Any] = {}

    def fit_predict(train_index: np.ndarray, test_index: np.ndarray) -> np.ndarray:
        """Trains the final AdaBoost on the development rows, keeps it, and returns the score that decides (AdaBoost probability, or the ensemble margin)."""
        fitted = _fit_final_adaboost(data, settings, train_index)
        abn = fitted.predict_proba(data.X.to_numpy(dtype=float)[test_index])[:, 1]
        captured["model"], captured["abn"] = fitted, abn
        if model == "adaboost":
            return abn
        test_ids = data.ids[test_index]
        cnn = cnn_lookup.reindex(test_ids)
        captured["n_missing_cnn"] = int(cnn.isna().sum())
        cnn = cnn.fillna(0.0).to_numpy(dtype=float)
        captured["cnn"] = cnn
        return _margin(abn, cnn, thresholds["thr_abn"], thresholds["thr_cnn"])

    result = evaluate_holdout(
        fit_predict, data.y, data.groups, 0.0 if model == "ensemble" else thr_adaboost,
        recording_ids=data.ids, development_groups=dev, holdout_group=holdout,
        lock_path=lock_path)

    test_index = np.flatnonzero(data.groups == holdout)
    y = data.y[test_index]
    abn = captured["abn"]
    comparison = [{"model": "adaboost alone", "threshold": thr_adaboost,
                   **_pick(_metric_row(y, (abn > thr_adaboost).astype(int), abn))}]
    predictions = pd.DataFrame({"recording_id": data.ids[test_index], "y": y, "abn_score": abn})
    if model == "ensemble":
        cnn = captured["cnn"]
        comparison.insert(0, {"model": "ensemble (OR rule)", "threshold": np.nan,
                              **_pick(result.metrics)})
        comparison.append({"model": "cnn alone", "threshold": thresholds["cnn_alone"],
                           **_pick(_metric_row(y, (cnn > thresholds["cnn_alone"]).astype(int),
                                               cnn))})
        predictions["cnn_score"] = cnn
        predictions["margin"] = result.predictions["score"].to_numpy()
        predictions["prediction"] = result.predictions["prediction"].to_numpy()
    else:
        predictions["prediction"] = result.predictions["prediction"].to_numpy()
        comparison[0] = {"model": "adaboost alone", "threshold": thr_adaboost,
                         **_pick(result.metrics)}
    extra = pd.DataFrame(comparison)

    report = _holdout_report(model, result, extra, thresholds)
    (run_dir / "holdout_report.txt").write_text(report + "\n", encoding="utf-8")
    predictions.to_csv(run_dir / "holdout_predictions.csv", index=False)
    extra.to_csv(run_dir / "holdout_all_models.csv", index=False)
    write_json(run_dir / "holdout_metrics.json", {
        "primary_model": model, "metrics": result.metrics, "baseline": result.baseline,
        "thresholds": thresholds, "n_missing_cnn": captured.get("n_missing_cnn", 0)})
    write_json(run_dir / "adaboost_final.json", {
        "feature_names": data.feature_names, "model": captured["model"].to_dict()})

    _log_metric_dict(logger, f"holdout.{model}", result.metrics)
    logger.log_metrics({f"holdout.threshold.{k}": v for k, v in thresholds.items()})
    return {"result": result, "extra": extra, "thresholds": thresholds, "report": report}


def _pick(metrics: Mapping[str, float]) -> dict[str, float]:
    """Keeps the headline metrics of a metrics dictionary."""
    return {k: metrics[k] for k in ("n", "se", "sp", "macc", "accuracy", "roc_auc")}
