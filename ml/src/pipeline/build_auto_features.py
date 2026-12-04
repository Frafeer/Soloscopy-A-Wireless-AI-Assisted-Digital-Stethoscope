"""Builds ``features_124_auto.csv``: the Potes features computed with the
AUTOMATIC segmenter instead of the hand-corrected labels.

Why: the app has no labels. A model trained on hand-label features and run on
auto-segmented features loses accuracy (see run_segmentation_eval.py); a model
trained on auto-segmented features loses less. So the deployable model should be
trained on this table.

The table has the same columns as ``features_124.csv`` (recording_id, sub_db,
label, sqi_flag, n_cycles, then the 124 features), so every stage of
``run_train.py`` can use it with ``--features-file features_124_auto.csv``.

Same recordings as the hand table (master-table rows with
``has_annotation == 1``), same preprocessing. The annotation files are NOT used.
A recording where the segmenter finds fewer than ``MIN_CYCLES`` complete cycles
is logged in ``feature_failures_auto.csv``; in the app such a recording is
reported as "retake the recording".

Resumable: results are saved in small chunks; run again to continue. A settings
fingerprint in ``features_124_auto.meta.json`` stops you from mixing rows made
with different settings (use ``--force`` to start over).

Usage (from the repository root)::

    python ml/src/pipeline/build_auto_features.py
    python ml/src/pipeline/build_auto_features.py --limit 50
    python ml/src/pipeline/build_auto_features.py --force
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import soundfile as sf

import config as cfg
from data.features import FEATURE_NAMES, FEATURE_SETTINGS, NotEnoughCycles, extract_features
from data.preprocessing import preprocess
from data.segmentation_auto import AUTO_SETTINGS, segment_auto
from pipeline.build_features_table import (MIN_CYCLES, PREPROCESS_VERSION, RecordingFailure,
                                           append_rows, map_label)

FEATURES_NAME = "features_124_auto.csv"
FAILURES_NAME = "feature_failures_auto.csv"
META_NAME = "features_124_auto.meta.json"
SEGMENTER_VERSION = "envelope_auto_v1"      # bump when segmentation_auto.py changes behaviour


def auto_settings() -> dict[str, Any]:
    """Segmenter settings in force: defaults plus ``config.SEGMENTATION['auto']``.

    Returns:
        The merged settings dictionary.
    """
    return {**AUTO_SETTINGS, **cfg.SEGMENTATION.get("auto", {})}


def fingerprint() -> dict[str, Any]:
    """Everything that changes the feature values, for the resume check.

    Returns:
        A JSON-compatible dictionary.
    """
    return {"dataset": cfg.DATASET, "target_sr": cfg.TARGET_SR,
            "bandpass_hz": list(cfg.BANDPASS_HZ), "normalization": cfg.NORMALIZATION,
            "preprocess_version": PREPROCESS_VERSION, "min_cycles": MIN_CYCLES,
            "segmenter": SEGMENTER_VERSION, "segmenter_settings": auto_settings(),
            "feature_settings": json.loads(json.dumps(FEATURE_SETTINGS, default=str))}


def features_from_signal(signal: np.ndarray, sr: float) -> tuple[pd.Series, int]:
    """Auto-segments a preprocessed signal and extracts the features.

    Args:
        signal: Preprocessed 1-D signal.
        sr: Its sampling rate in Hz.

    Returns:
        ``(features, n_cycles)``.

    Raises:
        RecordingFailure: With reason ``"no_complete_cycles"`` if the segmenter
            finds fewer than ``MIN_CYCLES`` complete cycles.
    """
    cycles = segment_auto(signal, sr, auto_settings())
    try:
        return extract_features(signal, cycles, sr=sr, min_cycles=MIN_CYCLES), len(cycles)
    except NotEnoughCycles as exc:
        raise RecordingFailure("no_complete_cycles", str(exc)) from exc


def process_one(row: pd.Series) -> dict[str, Any]:
    """Builds one table row for one master-table row.

    Args:
        row: A master-table row (``recording_id``, ``wav_path``, ``label``, ...).

    Returns:
        Dictionary with the identifying columns, ``label``, ``n_cycles`` and the
        124 features.

    Raises:
        RecordingFailure: If the label is bad, the audio cannot be read or no
            complete cycle is found.
    """
    label = map_label(row["label"])
    try:
        audio, sr = sf.read(cfg.resolve_path(row["wav_path"]))
    except (OSError, RuntimeError, FileNotFoundError) as exc:
        raise RecordingFailure("audio_unreadable", str(exc)) from exc
    if audio.ndim > 1:
        audio = audio[:, 0]
    signal, out_sr = preprocess(audio, sr, target_sr=cfg.TARGET_SR, low=cfg.BANDPASS_HZ[0],
                                high=cfg.BANDPASS_HZ[1], normalization=cfg.NORMALIZATION)
    feats, n_cycles = features_from_signal(signal, out_sr)
    result: dict[str, Any] = {"recording_id": str(row["recording_id"])}
    for col in ("sub_db", "sqi_flag"):
        if col in row.index:
            result[col] = row[col]
    result["label"] = label
    result["n_cycles"] = n_cycles
    result.update(feats.to_dict())
    return result


def prepare_outputs(features_path: Path, failures_path: Path, meta_path: Path,
                    force: bool) -> None:
    """Starts fresh or checks that the existing results match the current settings.

    Args:
        features_path: The feature table.
        failures_path: The failure log.
        meta_path: The settings fingerprint file.
        force: Delete the previous results first.

    Raises:
        SystemExit: If previous results were made with different settings.
    """
    current = fingerprint()
    if force:
        for path in (features_path, failures_path, meta_path):
            path.unlink(missing_ok=True)
    elif meta_path.exists() and json.loads(meta_path.read_text()) != current:
        raise SystemExit("Existing results were made with different settings. "
                         "Run again with --force to start over.")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(current, indent=2))


def main(argv: Optional[list[str]] = None) -> int:
    """Builds (or resumes building) the auto-segmented feature table.

    Args:
        argv: Argument list; ``sys.argv[1:]`` if None.

    Returns:
        Exit code: 0 success, 2 bad input, 130 interrupted.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--limit", type=int, help="process at most N new recordings")
    p.add_argument("--force", action="store_true", help="delete previous results first")
    p.add_argument("--chunk-size", type=int, default=25, help="recordings between saves")
    args = p.parse_args(argv)

    features_path, failures_path = cfg.output_path(FEATURES_NAME), cfg.output_path(FAILURES_NAME)
    prepare_outputs(features_path, failures_path, cfg.output_path(META_NAME), args.force)
    try:
        table = pd.read_csv(cfg.OUT_CSV_FILE, dtype={"recording_id": str})
    except FileNotFoundError:
        print(f"Cannot continue: {cfg.OUT_CSV_FILE} not found (build the master table first).")
        return 2
    table = table[table["has_annotation"] == 1].reset_index(drop=True)
    done: set[str] = set()
    for path in (features_path, failures_path):
        if path.exists():
            done |= set(pd.read_csv(path, usecols=["recording_id"], dtype=str)["recording_id"])
    todo = table[~table["recording_id"].isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"{len(table)} recordings selected, {len(done)} already done, {len(todo)} to do")

    meta_cols = ["recording_id", *[c for c in ("sub_db", "label", "sqi_flag") if c in table or c == "label"],
                 "n_cycles"]
    columns = [*meta_cols, *FEATURE_NAMES]
    rows: list[dict[str, Any]] = []
    fails: list[dict[str, Any]] = []
    start = time.time()
    try:
        for k, (_, row) in enumerate(todo.iterrows(), 1):
            try:
                rows.append(process_one(row))
            except RecordingFailure as exc:
                fails.append({"recording_id": row["recording_id"], "sub_db": row.get("sub_db", ""),
                              "reason": exc.reason, "detail": exc.detail})
            if k % args.chunk_size == 0 or k == len(todo):
                append_rows(features_path, rows, columns)
                append_rows(failures_path, fails, ["recording_id", "sub_db", "reason", "detail"])
                rows, fails = [], []
                print(f"  {k}/{len(todo)}  ({time.time() - start:.0f} s)")
    except KeyboardInterrupt:
        append_rows(features_path, rows, columns)
        append_rows(failures_path, fails, ["recording_id", "sub_db", "reason", "detail"])
        print("Interrupted; progress saved. Run again to continue.")
        return 130
    if features_path.exists():
        feats = pd.read_csv(features_path)
        print(f"\nFeature table: {len(feats)} recordings -> {features_path}")
        print("  per database:", dict(sorted(Counter(feats["sub_db"]).items())))
    if failures_path.exists():
        f = pd.read_csv(failures_path)
        print(f"Failures: {len(f)} (by reason {dict(Counter(f['reason']))})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
