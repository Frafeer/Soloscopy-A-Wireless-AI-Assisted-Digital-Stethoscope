"""Evaluate the automatic segmenter against hand-corrected labels and Springer's
algorithm, and measure how much the Potes features degrade.

Run from the repository root with the venv active::

    python ml/src/run_segmentation_eval.py              # 40 random recordings per database
    python ml/src/run_segmentation_eval.py --per-db 100
    python ml/src/run_segmentation_eval.py --all        # every development recording (slow)

Only the development databases are used (the holdout database is not touched).
Three segmentations are compared on the same recordings:

  hand      annotations/hand_corrected  (what the features table was built from)
  springer  annotations/springer_alg    (Springer's algorithm, before hand correction)
  auto      data/segmentation_auto.py   (what the app can do without labels)

Results go to ``<outputs>/<dataset>/<eval_name>/``: ``per_recording.csv``,
``summary_by_db.csv``, ``feature_agreement.csv``, ``classification.csv`` and
``report.txt`` (also printed).

Exit codes: 0 success, 2 bad input.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import config as cfg
from data import segmentation as seg
from data.features import GROUPS, NotEnoughCycles, extract_features
from data.preprocessing import preprocess
from data.segmentation_auto import segment_auto
from evaluation.segmentation_evaluator import compare_cycles, feature_agreement
from models.adaboost_abstain import AdaBoostAbstain
from pipeline.build_features_table import MIN_CYCLES

VARIANTS = ("hand", "springer", "auto")
PAIRS = (("auto", "hand"), ("springer", "hand"), ("auto", "springer"))   # (estimate, reference)


def springer_cycles(recording_id: str, db: str, sr: int, n_samples: int,
                    duration_s: float) -> list[seg.Cycle]:
    """Cycles from Springer's algorithm output for one recording.

    Args:
        recording_id: e.g. ``"a0001"``.
        db: Database letter, e.g. ``"a"``.
        sr: Sampling rate the cycle indices should refer to.
        n_samples: Signal length at that rate.
        duration_s: Recording length in seconds.

    Returns:
        Complete cycles.

    Raises:
        FileNotFoundError: If the annotation file is missing.
    """
    s = cfg.SEGMENTATION
    text = s["springer_pattern"].format(springer_dir=s["springer_dir"], db=db, id=recording_id)
    ds = cfg.DATASET_CONFIG
    segments = seg.load_segments(
        cfg.resolve_path(text), annotation_format=ds["annotation_format"],
        annotation_sr=ds["annotation_sr"], index_base=ds["annotation_index_base"],
        duration_s=duration_s)
    return seg.segments_to_cycles(segments, sr=sr, n_samples=n_samples, drop_truncated=True)


def process_recording(row: pd.Series, tol_s: float, auto_settings: Optional[Mapping[str, Any]]
                      ) -> tuple[dict[str, float], dict[str, Optional[pd.Series]]]:
    """Runs the three segmentations on one recording.

    Args:
        row: Master-table row.
        tol_s: Sound-detection tolerance in seconds.
        auto_settings: Overrides for ``segmentation_auto.AUTO_SETTINGS``.

    Returns:
        ``(metrics, features)``. ``metrics`` holds the cycle counts and, per
        compared pair, the metrics from ``compare_cycles`` prefixed
        ``"<estimate>_vs_<reference>."``. ``features`` maps each variant to its
        124 features, or None if that segmentation gave too few cycles.
    """
    rid, db = str(row["recording_id"]), str(row["sub_db"])
    audio, sr = sf.read(cfg.resolve_path(row["wav_path"]))
    if audio.ndim > 1:
        audio = audio[:, 0]
    signal, out_sr = preprocess(audio, sr, target_sr=cfg.TARGET_SR, low=cfg.BANDPASS_HZ[0],
                                high=cfg.BANDPASS_HZ[1], normalization=cfg.NORMALIZATION)
    n = len(signal)
    cycles = {
        "hand": seg.get_cycles(rid, sr=out_sr, n_samples=n, drop_truncated=True),
        "springer": springer_cycles(rid, db, out_sr, n, len(audio) / sr),
        "auto": segment_auto(signal, out_sr, auto_settings)}
    metrics: dict[str, float] = {f"n_cycles_{k}": float(len(v)) for k, v in cycles.items()}
    for est, ref in PAIRS:
        for key, value in compare_cycles(cycles[ref], cycles[est], n, out_sr, tol_s).items():
            metrics[f"{est}_vs_{ref}.{key}"] = value
    features: dict[str, Optional[pd.Series]] = {}
    for name, cy in cycles.items():
        try:
            features[name] = extract_features(signal, cy, sr=out_sr, min_cycles=MIN_CYCLES)
        except NotEnoughCycles:
            features[name] = None
    return metrics, features


def classification_degradation(features: Mapping[str, pd.DataFrame], y: np.ndarray,
                               groups: np.ndarray, adaboost: Mapping[str, Any],
                               n_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """How a classifier is affected by the segmentation behind its features.

    Five-fold random cross-validation, stratified by (database, class), is used
    because it is the Potes-style protocol; it is optimistic (no patient ids).
    In each fold AdaBoost-abstain is trained on the training recordings'
    features and scores the test recordings. Schemes:

      * ``hand->hand``      the reference
      * ``hand->springer``  trained on hand labels, features from Springer's output
      * ``hand->auto``      trained on hand labels, features from the auto segmenter
                            (what happens if the app uses a model built from hand labels)
      * ``auto->auto``      trained and tested on auto features (retrained for the app)
      * ``springer->springer``

    A recording whose test segmentation gave too few cycles has no score
    (``n_scored`` counts the others). ``hand_same_rows_auc`` is the reference AUC on
    exactly the rows that the scheme scored, so the comparison is fair.

    Args:
        features: ``{"hand", "springer", "auto"}`` -> DataFrame (rows = recordings,
            NaN rows where the segmentation failed), all with the same index.
        y: 0/1 labels in the same row order.
        groups: Database letter per row.
        adaboost: ``AdaBoostAbstain`` keyword arguments.
        n_folds: Number of folds.
        seed: Shuffle seed.

    Returns:
        DataFrame, one row per scheme: ``n_scored``, ``auc`` (pooled),
        ``mean_db_auc`` (mean over databases with at least 5 of each class),
        ``hand_same_rows_auc``.
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    X = {k: v.to_numpy(float) for k, v in features.items()}
    present = {k: ~np.isnan(v).all(axis=1) for k, v in X.items()}
    schemes = {"hand->hand": ("hand", "hand"), "hand->springer": ("hand", "springer"),
               "hand->auto": ("hand", "auto"), "auto->auto": ("auto", "auto"),
               "springer->springer": ("springer", "springer")}
    scores = {name: np.full(len(y), np.nan) for name in schemes}
    strata = np.char.add(groups.astype(str), y.astype(str))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")           # sklearn warns about tiny strata
        splits = list(StratifiedKFold(n_folds, shuffle=True, random_state=seed)
                      .split(np.zeros(len(y)), strata))
    for train, test in splits:
        models: dict[str, AdaBoostAbstain] = {}
        for train_name in ("hand", "auto", "springer"):
            rows = train[present[train_name][train]]
            if len(np.unique(y[rows])) == 2:
                models[train_name] = AdaBoostAbstain(**adaboost).fit(X[train_name][rows], y[rows])
        for name, (train_name, test_name) in schemes.items():
            if train_name not in models:
                continue
            rows = test[present[test_name][test]]
            if len(rows):
                scores[name][rows] = models[train_name].predict_proba(X[test_name][rows])[:, 1]

    def auc(score: np.ndarray, mask: np.ndarray) -> float:
        """ROC-AUC over the rows selected by ``mask`` (NaN if only one class is present)."""
        return float(roc_auc_score(y[mask], score[mask])) if len(np.unique(y[mask])) == 2 \
            else float("nan")

    def mean_db(score: np.ndarray, mask: np.ndarray) -> float:
        """Mean per-database AUC over the databases with at least 5 recordings of each class."""
        vals = []
        for g in np.unique(groups):
            m = mask & (groups == g)
            if min(int(y[m].sum()), int(m.sum() - y[m].sum())) >= 5:
                vals.append(auc(score, m))
        return float(np.mean(vals)) if vals else float("nan")

    rows_out = {}
    for name in schemes:
        mask = ~np.isnan(scores[name])
        rows_out[name] = {"n_scored": int(mask.sum()), "auc": auc(scores[name], mask),
                          "mean_db_auc": mean_db(scores[name], mask),
                          "hand_same_rows_auc": auc(scores["hand->hand"], mask)}
    return pd.DataFrame(rows_out).T


def summarise_metrics(table: pd.DataFrame) -> pd.DataFrame:
    """Per-database medians of the segmentation metrics.

    Args:
        table: ``per_recording.csv`` as a DataFrame (``sub_db`` plus metric columns).

    Returns:
        Medians per database and overall, for a short list of headline metrics
        of the three pairs.
    """
    heads = ["coverage", "accuracy", "S1_f1", "systole_f1", "S2_f1", "diastole_f1",
             "s1_se", "s1_ppv", "s2_se", "s2_ppv"]
    cols = [f"{e}_vs_{r}.{h}" for e, r in PAIRS for h in heads]
    cols = [c for c in cols if c in table]
    by = table.groupby("sub_db")[cols].median()
    by.loc["ALL"] = table[cols].median()
    return by


def detection_share(table: pd.DataFrame, threshold: float = 0.9) -> pd.DataFrame:
    """Per database: how often the auto segmenter finds (almost) all the sounds.

    Medians can hide failures, so this counts recordings.

    Args:
        table: ``per_recording.csv`` as a DataFrame.
        threshold: A recording counts as well segmented if both its S1 and S2
            detection sensitivity (auto vs hand) reach this value.

    Returns:
        Per database and overall: number of recordings, mean S1 and S2
        sensitivity, share well segmented, share with no usable cycle at all.
    """
    t = table.assign(
        good=(table["auto_vs_hand.s1_se"] >= threshold) & (table["auto_vs_hand.s2_se"] >= threshold),
        none=table["n_cycles_auto"] == 0)
    agg = {"n": ("recording_id", "size"), "mean_s1_se": ("auto_vs_hand.s1_se", "mean"),
           "mean_s2_se": ("auto_vs_hand.s2_se", "mean"), "share_well_segmented": ("good", "mean"),
           "share_no_cycles": ("none", "mean")}
    by = t.groupby("sub_db").agg(**agg)
    by.loc["ALL"] = t.agg({"recording_id": "size", "auto_vs_hand.s1_se": "mean",
                           "auto_vs_hand.s2_se": "mean", "good": "mean", "none": "mean"}).to_numpy()
    return by


def build_report(table: pd.DataFrame, summary: pd.DataFrame, agree: Mapping[str, pd.DataFrame],
                 classification: pd.DataFrame, yield_: pd.Series, tol_s: float) -> str:
    """Formats the results as text.

    Args:
        table: Per-recording results.
        summary: Output of ``summarise_metrics``.
        agree: ``{"springer": ..., "auto": ...}`` -> ``feature_agreement`` tables.
        classification: Output of ``classification_degradation``.
        yield_: Share of recordings with usable features, per variant.
        tol_s: Sound-detection tolerance used.

    Returns:
        A multi-line string.
    """
    fmt = "{:.3f}".format
    lines = [f"Segmentation evaluation on {len(table)} development recordings "
             f"(per database: {table['sub_db'].value_counts().sort_index().to_dict()})",
             f"Sound detection tolerance: {tol_s * 1000:.0f} ms. Medians over recordings.", ""]
    for est, ref in PAIRS:
        cols = [c for c in summary.columns if c.startswith(f"{est}_vs_{ref}.")]
        block = summary[cols].rename(columns=lambda c: c.split(".", 1)[1])
        lines += [f"[{est} compared with {ref}]", block.to_string(float_format=fmt, na_rep="n/a"), ""]
    lines += ["Auto segmenter, recording by recording (means, not medians; 'well segmented' = "
              "both S1 and S2 sensitivity >= 0.9):",
              detection_share(table).to_string(float_format=fmt), ""]
    lines += ["Usable features (>= {} complete cycles) per segmentation:".format(MIN_CYCLES),
              yield_.to_string(float_format=fmt), ""]
    for name, frame in agree.items():
        lines += [f"Feature agreement, {name} features vs hand features "
                  "(Spearman: 1 = identical ranking; norm. diff: 0 = identical values)",
                  frame.to_string(float_format=fmt, na_rep="n/a"), ""]
    lines += ["Classification (5-fold random split, AdaBoost-abstain; optimistic, see docstring):",
              classification.to_string(float_format=fmt, na_rep="n/a"), "",
              "Read it: hand->auto vs hand->hand on the same rows is the cost of running the "
              "app without labels with a model trained on hand-label features; auto->auto is "
              "the cost after retraining on auto features. With few recordings the AUC "
              "differences are noise: use --per-db 100 or --all before concluding."]
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parses command-line arguments."""
    s = cfg.SEGMENTATION
    p = argparse.ArgumentParser(description="Evaluate the automatic segmenter.")
    p.add_argument("--per-db", type=int, default=s["per_db"],
                   help="random recordings per database (default %(default)s)")
    p.add_argument("--all", action="store_true", help="use every development recording")
    p.add_argument("--seed", type=int, default=s["seed"])
    p.add_argument("--tol-ms", type=float, default=s["tolerance_s"] * 1000)
    return p.parse_args(argv)


def select_recordings(features: pd.DataFrame, master: pd.DataFrame, development: tuple[str, ...],
                      per_db: Optional[int], seed: int) -> pd.DataFrame:
    """Chooses the recordings to evaluate (development databases only).

    Args:
        features: ``features_124.csv`` (defines which recordings have hand cycles).
        master: Master table.
        development: Development database letters.
        per_db: Random recordings per database, or None for all.
        seed: Random seed.

    Returns:
        Master-table rows with an added ``label`` from the features table.
    """
    feats = features[features["sub_db"].isin(development)]
    rng = np.random.default_rng(seed)
    parts = []
    for _, part in feats.groupby("sub_db"):
        ids = part["recording_id"].to_numpy()
        if per_db is not None and len(ids) > per_db:
            ids = rng.choice(ids, per_db, replace=False)
        parts.append(pd.Series(ids))
    chosen = pd.concat(parts, ignore_index=True)
    out = master.set_index("recording_id").loc[chosen].reset_index()
    out["label"] = features.set_index("recording_id").loc[out["recording_id"], "label"].to_numpy()
    return out


def main(argv: Optional[list[str]] = None) -> int:
    """Runs the evaluation.

    Args:
        argv: Argument list; ``sys.argv[1:]`` if None.

    Returns:
        Exit code (0 success, 2 bad input).
    """
    args = parse_args(argv)
    t = cfg.TRAINING
    try:
        features = pd.read_csv(cfg.output_path(t["features_file"]),
                               dtype={"recording_id": str, "sub_db": str})
        master = pd.read_csv(cfg.OUT_CSV_FILE, dtype={"recording_id": str, "sub_db": str})
        chosen = select_recordings(features, master, tuple(t["development_groups"]),
                                   None if args.all else args.per_db, args.seed)
    except (FileNotFoundError, KeyError) as exc:
        print(f"Cannot continue: {exc}")
        return 2
    print(f"{len(chosen)} recordings from databases {sorted(set(chosen['sub_db']))}")

    tol_s = args.tol_ms / 1000.0
    rows, feats = [], {v: [] for v in VARIANTS}
    start = time.time()
    for k, (_, row) in enumerate(chosen.iterrows(), 1):
        try:
            metrics, f = process_recording(row, tol_s, cfg.SEGMENTATION.get("auto"))
        except (FileNotFoundError, ValueError) as exc:
            print(f"  skipped {row['recording_id']}: {str(exc).splitlines()[0]}")
            continue
        rows.append({"recording_id": row["recording_id"], "sub_db": row["sub_db"],
                     "label": row["label"], **metrics})
        for v in VARIANTS:
            feats[v].append(f[v])
        if k % 25 == 0 or k == len(chosen):
            print(f"  {k}/{len(chosen)}  ({time.time() - start:.0f} s)")
    table = pd.DataFrame(rows)
    names = list(feats["hand"][0].index)
    frames = {v: pd.DataFrame([x.to_numpy() if x is not None else np.full(len(names), np.nan)
                               for x in feats[v]], index=table["recording_id"], columns=names)
              for v in VARIANTS}
    yield_ = pd.Series({v: float((~frames[v].isna().all(axis=1)).mean()) for v in VARIANTS},
                       name="share with usable features")
    agree = {v: feature_agreement(frames["hand"], frames[v], GROUPS) for v in ("springer", "auto")}
    classification = classification_degradation(
        frames, table["label"].to_numpy(), table["sub_db"].to_numpy(), t["adaboost"])
    summary = summarise_metrics(table)
    report = build_report(table, summary, agree, classification, yield_, tol_s)

    out = Path(cfg.OUTPUT_DIR / cfg.SEGMENTATION["eval_name"])
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_recording.csv", index=False)
    summary.to_csv(out / "summary_by_db.csv")
    pd.concat(agree, names=["features_from"]).to_csv(out / "feature_agreement.csv")
    classification.to_csv(out / "classification.csv")
    (out / "report.txt").write_text(report + "\n", encoding="utf-8")
    print("\n" + report + f"\n\nResults in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
