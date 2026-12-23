"""Builds the feature table: one row of Potes features per recording.

For every master-table row with ``has_annotation == 1`` the script loads the
audio, preprocesses it, parses the cardiac cycles, extracts the 124 features
and appends the result to ``features_124.csv`` in the dataset's output folder.
Recordings that cannot be processed are logged to ``feature_failures.csv`` with
a reason. Nothing here is specific to one dataset: paths, label coding and
preprocessing settings all come from ``config``.

The script is resumable. Results are written in small chunks, so an
interruption (Ctrl+C, crash, power cut) loses very little. Running it again
skips every recording that already has a result or a logged failure. A
settings fingerprint stored in ``features_124.meta.json`` stops you from
mixing rows computed with different settings.

Usage (from the repository root)::

    python ml/src/pipeline/build_features_table.py
    python ml/src/pipeline/build_features_table.py --limit 50
    python ml/src/pipeline/build_features_table.py --ids a0001 b0075
    python ml/src/pipeline/build_features_table.py --retry-failures
    python ml/src/pipeline/build_features_table.py --force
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
from data.features import (FEATURE_NAMES, FEATURE_SETTINGS, GROUPS,
                           NotEnoughCycles, extract_features)
from data.preprocessing import preprocess
from data.segmentation import get_cycles

PREPROCESS_VERSION = "v1"   # bump this whenever the preprocessing code changes
MIN_CYCLES = 2              # fewer complete cycles than this: recording fails
OPTIONAL_COLUMNS = ("sub_db", "sqi_flag")   # copied from the master table if present
FEATURES_NAME = "features_124.csv"
FAILURES_NAME = "feature_failures.csv"
META_NAME = "features_124.meta.json"


class RecordingFailure(Exception):
    """A recording that cannot produce features.

    Attributes:
        reason: Short machine-readable category, e.g. ``"no_complete_cycles"``.
        detail: Human-readable explanation.
    """

    def __init__(self, reason: str, detail: str = "") -> None:
        """Builds the message ``"<reason>: <detail>"``.

        Args:
            reason: Short cause, for example ``no_complete_cycles``.
            detail: Free text with more information.
        """
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


# --------------------------------------------------------------- settings
def settings_fingerprint() -> dict[str, Any]:
    """Collects every setting that changes the feature values.

    Returns:
        A JSON-serialisable dictionary. Two runs may share one output file
        only if their fingerprints are equal.
    """
    return {
        "dataset": cfg.DATASET,
        "target_sr": cfg.TARGET_SR,
        "bandpass_hz": list(cfg.BANDPASS_HZ),
        "normalization": cfg.NORMALIZATION,
        "preprocess_version": PREPROCESS_VERSION,
        "min_cycles": MIN_CYCLES,
        "feature_settings": json.loads(json.dumps(FEATURE_SETTINGS)),
    }


def prepare_outputs(features_path: Path, failures_path: Path, meta_path: Path,
                    force: bool, retry_failures: bool) -> None:
    """Checks that existing outputs match the current settings.

    Args:
        features_path: The feature table.
        failures_path: The failure log.
        meta_path: The settings fingerprint file.
        force: Delete all previous outputs and start from scratch.
        retry_failures: Delete only the failure log so failed recordings are
            attempted again.

    Raises:
        SystemExit: If previous outputs were made with different settings and
            ``force`` is false.
    """
    current = settings_fingerprint()
    if force:
        for path in (features_path, failures_path, meta_path):
            path.unlink(missing_ok=True)
    elif meta_path.exists():
        previous = json.loads(meta_path.read_text())
        if previous != current:
            changed = sorted(k for k in current if previous.get(k) != current[k])
            raise SystemExit(
                "Existing results were made with different settings "
                f"({', '.join(changed)}). Run again with --force to rebuild "
                "everything, or restore the old settings."
            )
    if retry_failures:
        failures_path.unlink(missing_ok=True)
    meta_path.write_text(json.dumps(current, indent=2))


def read_ids(path: Path) -> set[str]:
    """Reads the recording ids stored in a results CSV.

    Args:
        path: A CSV with a ``recording_id`` column. May not exist yet.

    Returns:
        The set of ids, empty if the file does not exist.
    """
    if not path.exists():
        return set()
    return set(pd.read_csv(path, usecols=["recording_id"])["recording_id"].astype(str))


# ------------------------------------------------------------ one recording
def map_label(raw: Any) -> int:
    """Maps a raw dataset label to 0 (normal) or 1 (abnormal).

    Args:
        raw: The label as stored in the master table.

    Returns:
        0 or 1, according to ``config.DATASETS[...]['label_map']``.

    Raises:
        RecordingFailure: If the label is missing or not in the map.
    """
    label_map = cfg.DATASET_CONFIG["label_map"]
    try:
        return int(label_map[int(raw)])
    except (KeyError, ValueError, TypeError) as exc:
        raise RecordingFailure("bad_label", f"label {raw!r} not in label_map") from exc


def process_one(row: pd.Series) -> dict[str, Any]:
    """Computes the table row for one recording.

    Args:
        row: One row of the master table.

    Returns:
        A dictionary with the identifying columns, ``label``, ``n_cycles`` and
        the 124 features.

    Raises:
        RecordingFailure: If the recording cannot produce features.
    """
    rid = str(row["recording_id"])
    label = map_label(row["label"])

    try:
        wav_path = cfg.resolve_path(row["wav_path"])
    except FileNotFoundError as exc:
        raise RecordingFailure("file_missing", str(exc).splitlines()[0]) from exc
    try:
        audio, sr = sf.read(wav_path)
    except Exception as exc:  # unreadable or corrupted audio
        raise RecordingFailure("unreadable_audio", f"{type(exc).__name__}: {exc}") from exc
    if audio.ndim > 1:
        audio = audio[:, 0]
    expected = row.get("sample_rate")
    if expected is not None and not pd.isna(expected) and sr != expected:
        raise RecordingFailure(
            "sample_rate_mismatch",
            f"file is {sr} Hz but the master table says {int(expected)} Hz")

    signal, out_sr = preprocess(
        audio, sr, target_sr=cfg.TARGET_SR,
        low=cfg.BANDPASS_HZ[0], high=cfg.BANDPASS_HZ[1],
        normalization=cfg.NORMALIZATION)

    try:
        cycles = get_cycles(rid, sr=out_sr, n_samples=len(signal), drop_truncated=True)
    except FileNotFoundError as exc:
        raise RecordingFailure("annotation_missing", str(exc).splitlines()[0]) from exc
    except Exception as exc:
        raise RecordingFailure("annotation_error", f"{type(exc).__name__}: {exc}") from exc
    if not cycles:
        raise RecordingFailure("no_complete_cycles",
                               "no complete cycle (recording is all noise or too short)")

    try:
        features = extract_features(signal, cycles, sr=out_sr, min_cycles=MIN_CYCLES)
    except NotEnoughCycles as exc:
        raise RecordingFailure("too_few_cycles", str(exc)) from exc

    result: dict[str, Any] = {"recording_id": rid}
    for column in OPTIONAL_COLUMNS:
        if column in row.index:
            result[column] = row[column]
    result["label"] = label
    result["n_cycles"] = len(cycles)
    result.update(features.to_dict())
    return result


# ------------------------------------------------------------------ output
def append_rows(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    """Appends rows to a CSV, writing the header only when the file is new.

    Args:
        path: Destination CSV.
        rows: Rows to append (may be empty).
        columns: Column names and order.
    """
    if rows:
        pd.DataFrame(rows, columns=columns).to_csv(
            path, mode="a", header=not path.exists(), index=False)


def print_summary(features_path: Path, failures_path: Path, elapsed: float,
                  n_target: int, n_skipped: int, n_attempted: int) -> None:
    """Prints a summary of the whole feature table and failure log.

    Args:
        features_path: The feature table.
        failures_path: The failure log.
        elapsed: Seconds spent in this run.
        n_target: Recordings selected from the master table.
        n_skipped: Of those, how many were already done before this run.
        n_attempted: How many were processed during this run.
    """
    print("\n" + "=" * 64)
    print(f"Dataset: {cfg.DATASET} | selected {n_target} | already done {n_skipped} "
          f"| processed now {n_attempted} | {elapsed / 60:.1f} min")
    if features_path.exists():
        feats = pd.read_csv(features_path)
        print(f"\nFeature table: {len(feats)} recordings x {len(FEATURE_NAMES)} features "
              f"-> {features_path}")
        if "sub_db" in feats:
            print("  per database:", dict(sorted(Counter(feats["sub_db"]).items())))
        print("  label counts (0 normal, 1 abnormal):",
              {int(k): int(v) for k, v in sorted(Counter(feats["label"]).items())})
        print(f"  complete cycles per recording: median {int(feats['n_cycles'].median())}, "
              f"min {int(feats['n_cycles'].min())}, max {int(feats['n_cycles'].max())}")
        values = feats[FEATURE_NAMES]
        print(f"  inf values: {int(np.isinf(values.to_numpy(dtype=float)).sum())}")
        for group, names in GROUPS.items():
            block = feats[names]
            print(f"  NaN in {group:5s}: {int(block.isna().sum().sum()):5d} values, "
                  f"{int(block.isna().any(axis=1).sum()):4d} recordings affected")
    if failures_path.exists():
        fails = pd.read_csv(failures_path)
        print(f"\nFailures: {len(fails)} -> {failures_path}")
        print("  by reason:", dict(Counter(fails["reason"])))
        if "sub_db" in fails:
            print("  by database:", dict(sorted(Counter(fails["sub_db"]).items())))
    else:
        print("\nFailures: none")
    print("=" * 64)


# -------------------------------------------------------------------- main
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parses command-line arguments.

    Args:
        argv: Argument list; ``sys.argv[1:]`` if None.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ids", nargs="*", help="only these recording ids")
    parser.add_argument("--limit", type=int, help="process at most N new recordings")
    parser.add_argument("--retry-failures", action="store_true",
                        help="attempt previously failed recordings again")
    parser.add_argument("--force", action="store_true",
                        help="delete previous results and start over")
    parser.add_argument("--chunk-size", type=int, default=25,
                        help="recordings between saves (default 25)")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """Builds (or resumes building) the feature table.

    Args:
        argv: Argument list; ``sys.argv[1:]`` if None.

    Returns:
        Process exit code: 0 on success, 130 if interrupted by the user.
    """
    args = parse_args(argv)
    features_path = cfg.output_path(FEATURES_NAME)
    failures_path = cfg.output_path(FAILURES_NAME)
    meta_path = cfg.output_path(META_NAME)
    prepare_outputs(features_path, failures_path, meta_path, args.force, args.retry_failures)

    table = pd.read_csv(cfg.OUT_CSV_FILE)
    if "has_annotation" in table:
        table = table[table["has_annotation"] == 1]
    if args.ids:
        table = table[table["recording_id"].isin(args.ids)]
    n_target = len(table)

    done = read_ids(features_path) | read_ids(failures_path)
    todo = table[~table["recording_id"].astype(str).isin(done)]
    n_skipped = n_target - len(todo)
    if args.limit:
        todo = todo.head(args.limit)

    meta_columns = ["recording_id", *[c for c in ("sub_db", "label", "sqi_flag")
                                      if c == "label" or c in table], "n_cycles"]
    feature_columns = meta_columns + FEATURE_NAMES
    fail_columns = ["recording_id", *(["sub_db"] if "sub_db" in table else []),
                    "reason", "detail"]

    print(f"{n_target} recordings selected, {n_skipped} already done, "
          f"{len(todo)} to process.")
    ok_rows: list[dict[str, Any]] = []
    fail_rows: list[dict[str, Any]] = []
    started = time.time()
    attempted = 0
    interrupted = False

    def flush() -> None:
        """Appends the rows collected so far to the result and failure CSV files and empties the buffers."""
        append_rows(features_path, ok_rows, feature_columns)
        append_rows(failures_path, fail_rows, fail_columns)
        ok_rows.clear()
        fail_rows.clear()

    try:
        for _, row in todo.iterrows():
            try:
                ok_rows.append(process_one(row))
            except RecordingFailure as failure:
                entry = {"recording_id": str(row["recording_id"]),
                         "reason": failure.reason, "detail": failure.detail}
                if "sub_db" in table:
                    entry["sub_db"] = row["sub_db"]
                fail_rows.append(entry)
            except Exception as exc:  # never let one bad file stop the run
                entry = {"recording_id": str(row["recording_id"]), "reason": "error",
                         "detail": f"{type(exc).__name__}: {exc}"}
                if "sub_db" in table:
                    entry["sub_db"] = row["sub_db"]
                fail_rows.append(entry)
            attempted += 1
            if len(ok_rows) + len(fail_rows) >= args.chunk_size:
                flush()
            if attempted % 100 == 0:
                rate = attempted / (time.time() - started)
                print(f"  {attempted}/{len(todo)} done, "
                      f"about {(len(todo) - attempted) / rate / 60:.1f} min left")
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted. Saving progress; run the script again to resume.")
    finally:
        flush()

    print_summary(features_path, failures_path, time.time() - started,
                  n_target, n_skipped, attempted)
    return 130 if interrupted else 0


if __name__ == "__main__":
    sys.exit(main())
