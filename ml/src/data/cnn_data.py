"""Builds the CNN input arrays: one 4-band, zero-padded array per cardiac cycle.

For every master-table row with ``has_annotation == 1`` the script:

  1. loads and preprocesses the recording (same settings as the feature table),
  2. splits the whole recording into four frequency bands (zero-phase FIR),
  3. cuts every complete cardiac cycle (S1 start to the next S1 start),
  4. zero-pads each cycle to 2.5 s (2500 samples at 1000 Hz),
  5. gives each cycle the label of its recording.

Everything is stored in one compressed ``cnn_cycles.npz`` in the dataset's
output folder, ready to upload to Colab. Arrays in the file:

    x             (n_cycles, 4, max_len)  band signals, band order = ``band_edges_hz``
    y             (n_cycles,)             int8 label of the recording (0 normal, 1 abnormal)
    recording_id  (n_cycles,)             string
    sub_db        (n_cycles,)             string (empty if the master table has no such column)
    cycle_length  (n_cycles,)             int16, unpadded length in samples
    cycle_index   (n_cycles,)             int16, position of the cycle inside its recording
    band_edges_hz (4, 2)                  the bands
    sampling_rate ()                      sampling rate of the arrays in Hz
    settings_json ()                      every setting used, as JSON text

Band splitting follows the released Potes code: short FIR filters (61 taps,
Hamming window) applied forwards and backwards. The lowest band becomes a
low-pass and the highest a high-pass when they touch the edges of the
preprocessing band-pass, because the signal is already limited there. A filter
this short has wide transition regions (about 50 Hz), so neighbouring bands
overlap; that is a property of the original design.

Cycles longer than the pad length (2.5 s, i.e. heart rate below 24 bpm) are
dropped by default and counted in the summary.

Memory: the arrays are held in RAM and concatenated once at the end, so peak
memory is about twice the final array size. ``float16`` (default) halves it.

Usage (from the repository root)::

    python ml/src/data/cnn_data.py
    python ml/src/data/cnn_data.py --limit 50
    python ml/src/data/cnn_data.py --dtype float32

Loading in Colab (no project code needed)::

    d = np.load("cnn_cycles.npz")
    x = d["x"].astype("float32")       # (n_cycles, 4, 2500)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from typing import Any, Optional

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import filtfilt, firwin

import config as cfg
from data.preprocessing import preprocess
from data.segmentation import Cycle, get_cycles

BANDS_HZ = ((25.0, 45.0), (45.0, 80.0), (80.0, 200.0), (200.0, 400.0))
MAX_CYCLE_SECONDS = 2.5      # pad length; Potes: the longest cycle in their data
NUMTAPS = 61                 # FIR length (order 60), as in the released code
MIN_CYCLES = 2               # same rule as the feature table: same recordings in both
OUTPUT_NAME = "cnn_cycles.npz"
FAILURES_NAME = "cnn_cycles_failures.csv"


class SkipRecording(Exception):
    """A recording that cannot contribute cycles.

    Attributes:
        reason: Short machine-readable category, e.g. ``"no_complete_cycles"``.
        detail: Human-readable explanation.
    """

    def __init__(self, reason: str, detail: str = "") -> None:
        """Builds the error message ``"<reason>: <detail>"``.

        Args:
            reason: Short cause, for example ``no_cycles``.
            detail: Free text with more information.
        """
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


# ------------------------------------------------------------------ filters
def max_cycle_samples(sr: int, seconds: float = MAX_CYCLE_SECONDS) -> int:
    """Returns the padded cycle length in samples.

    Args:
        sr: Sampling rate in Hz.
        seconds: Padded cycle length in seconds.

    Returns:
        ``round(seconds * sr)``, e.g. 2500 for 2.5 s at 1000 Hz.
    """
    return int(round(seconds * sr))


def design_band_filters(bands_hz: tuple[tuple[float, float], ...], sr: float,
                        passband_hz: tuple[float, float],
                        numtaps: int = NUMTAPS) -> list[np.ndarray]:
    """Designs one FIR filter per band.

    A band whose lower edge sits at the bottom of ``passband_hz`` becomes a
    low-pass, one whose upper edge sits at the top becomes a high-pass, and all
    others are band-pass. (The signal is already band-limited to ``passband_hz``
    by preprocessing, so this gives the same band content.)

    Args:
        bands_hz: ``(low, high)`` edges of each band in Hz.
        sr: Sampling rate in Hz.
        passband_hz: ``(low, high)`` of the preprocessing band-pass.
        numtaps: Number of FIR taps (odd).

    Returns:
        One array of filter taps per band.

    Raises:
        ValueError: If a band is not inside ``(0, sr/2)`` or ``numtaps`` is even.
    """
    if numtaps % 2 == 0:
        raise ValueError("numtaps must be odd")
    filters = []
    for low, high in bands_hz:
        if not 0 <= low < high < sr / 2 + 1e-9:
            raise ValueError(f"band ({low}, {high}) Hz does not fit below {sr / 2} Hz")
        if low <= passband_hz[0] + 1e-9:
            taps = firwin(numtaps, high, fs=sr)                              # low-pass
        elif high >= passband_hz[1] - 1e-9:
            taps = firwin(numtaps, low, pass_zero=False, fs=sr)              # high-pass
        else:
            taps = firwin(numtaps, [low, high], pass_zero=False, fs=sr)      # band-pass
        filters.append(taps)
    return filters


def split_bands(signal: np.ndarray, filters: list[np.ndarray]) -> np.ndarray:
    """Filters a signal into bands, forwards and backwards (zero phase).

    Args:
        signal: 1-D preprocessed signal.
        filters: FIR taps from ``design_band_filters``.

    Returns:
        ``(n_bands, len(signal))`` array.

    Raises:
        SkipRecording: If the signal is too short for the filters.
    """
    try:
        return np.stack([filtfilt(taps, [1.0], signal) for taps in filters])
    except ValueError as exc:
        raise SkipRecording("signal_too_short", str(exc)) from exc


# ------------------------------------------------------------------- cycles
def cut_cycles(bands: np.ndarray, cycles: list[Cycle], max_len: int,
               too_long: str = "drop") -> tuple[np.ndarray, np.ndarray, int]:
    """Cuts cycles out of the band signals and zero-pads them.

    Args:
        bands: ``(n_bands, n_samples)`` band signals.
        cycles: Complete cycles; each spans ``s1_start`` to ``end``.
        max_len: Padded length in samples.
        too_long: ``"drop"`` removes cycles longer than ``max_len``;
            ``"truncate"`` keeps their first ``max_len`` samples.

    Returns:
        ``(array, lengths, n_dropped)``: the ``(k, n_bands, max_len)`` array,
        the unpadded length of each kept cycle (truncated ones report
        ``max_len``), and how many cycles were dropped for being too long.

    Raises:
        ValueError: If ``too_long`` is not ``"drop"`` or ``"truncate"``.
    """
    if too_long not in ("drop", "truncate"):
        raise ValueError("too_long must be 'drop' or 'truncate'")
    kept = []
    n_dropped = 0
    for cycle in cycles:
        length = cycle.end - cycle.s1_start
        if length > max_len:
            if too_long == "drop":
                n_dropped += 1
                continue
            length = max_len
        kept.append((cycle.s1_start, length))
    out = np.zeros((len(kept), bands.shape[0], max_len), dtype=np.float32)
    lengths = np.zeros(len(kept), dtype=np.int16)
    for i, (start, length) in enumerate(kept):
        out[i, :, :length] = bands[:, start:start + length]
        lengths[i] = length
    return out, lengths, n_dropped


def map_label(raw: Any) -> int:
    """Maps a raw dataset label to 0 (normal) or 1 (abnormal).

    Args:
        raw: The label as stored in the master table.

    Returns:
        0 or 1, according to the dataset's ``label_map`` in ``config``.

    Raises:
        SkipRecording: If the label is missing or not in the map.
    """
    try:
        return int(cfg.DATASET_CONFIG["label_map"][int(raw)])
    except (KeyError, ValueError, TypeError) as exc:
        raise SkipRecording("bad_label", f"label {raw!r} not in label_map") from exc


def process_recording(row: pd.Series, filters: list[np.ndarray], max_len: int,
                      too_long: str, dtype: str) -> dict[str, Any]:
    """Builds the CNN arrays for one recording.

    Args:
        row: One row of the master table.
        filters: Band filters from ``design_band_filters``.
        max_len: Padded cycle length in samples.
        too_long: ``"drop"`` or ``"truncate"`` (see ``cut_cycles``).
        dtype: Storage dtype of the cycle array, e.g. ``"float16"``.

    Returns:
        Dictionary with ``x``, ``lengths``, ``label`` and ``n_dropped``.

    Raises:
        SkipRecording: If the recording cannot contribute cycles.
    """
    rid = str(row["recording_id"])
    label = map_label(row["label"])
    try:
        wav_path = cfg.resolve_path(row["wav_path"])
    except FileNotFoundError as exc:
        raise SkipRecording("file_missing", str(exc).splitlines()[0]) from exc
    try:
        audio, sr = sf.read(wav_path)
    except Exception as exc:  # unreadable or corrupted audio
        raise SkipRecording("unreadable_audio", f"{type(exc).__name__}: {exc}") from exc
    if audio.ndim > 1:
        audio = audio[:, 0]
    expected = row.get("sample_rate")
    if expected is not None and not pd.isna(expected) and sr != expected:
        raise SkipRecording("sample_rate_mismatch",
                            f"file is {sr} Hz but the master table says {int(expected)} Hz")

    signal, out_sr = preprocess(
        audio, sr, target_sr=cfg.TARGET_SR,
        low=cfg.BANDPASS_HZ[0], high=cfg.BANDPASS_HZ[1],
        normalization=cfg.NORMALIZATION)
    try:
        cycles = get_cycles(rid, sr=out_sr, n_samples=len(signal), drop_truncated=True)
    except FileNotFoundError as exc:
        raise SkipRecording("annotation_missing", str(exc).splitlines()[0]) from exc
    except Exception as exc:
        raise SkipRecording("annotation_error", f"{type(exc).__name__}: {exc}") from exc
    if not cycles:
        raise SkipRecording("no_complete_cycles",
                            "no complete cycle (recording is all noise or too short)")
    if len(cycles) < MIN_CYCLES:
        raise SkipRecording("too_few_cycles", f"{len(cycles)} complete cycle(s)")

    bands = split_bands(signal, filters)
    x, lengths, n_dropped = cut_cycles(bands, cycles, max_len, too_long)
    if len(x) == 0:
        raise SkipRecording("all_cycles_too_long", f"{n_dropped} cycle(s) over {max_len} samples")
    return {"x": x.astype(dtype), "lengths": lengths, "label": label, "n_dropped": n_dropped}


# ------------------------------------------------------------------ dataset
def settings_dict(max_len: int, too_long: str, dtype: str) -> dict[str, Any]:
    """Collects every setting that shapes the arrays.

    Args:
        max_len: Padded cycle length in samples.
        too_long: ``"drop"`` or ``"truncate"``.
        dtype: Storage dtype of the cycle array.

    Returns:
        A JSON-serialisable dictionary, stored inside the npz file.
    """
    return {
        "dataset": cfg.DATASET,
        "target_sr": cfg.TARGET_SR,
        "preprocess_bandpass_hz": list(cfg.BANDPASS_HZ),
        "normalization": cfg.NORMALIZATION,
        "bands_hz": [list(b) for b in BANDS_HZ],
        "fir_numtaps": NUMTAPS,
        "max_len": max_len,
        "too_long": too_long,
        "min_cycles": MIN_CYCLES,
        "dtype": dtype,
        "axes": "(cycle, band, sample)",
    }


def build_cnn_dataset(table: pd.DataFrame, max_len: int, too_long: str = "drop",
                      dtype: str = "float16", report_every: int = 100
                      ) -> tuple[dict[str, np.ndarray], list[dict[str, str]], int]:
    """Processes every recording of a master table.

    Args:
        table: Master-table rows to process.
        max_len: Padded cycle length in samples.
        too_long: ``"drop"`` or ``"truncate"`` (see ``cut_cycles``).
        dtype: Storage dtype of the cycle array.
        report_every: Print progress every this many recordings.

    Returns:
        ``(arrays, failures, n_dropped)``: the dictionary of arrays to save,
        a list of ``{recording_id, sub_db, reason, detail}`` rows for skipped
        recordings, and the number of cycles dropped for being too long.
    """
    filters = design_band_filters(BANDS_HZ, cfg.TARGET_SR, cfg.BANDPASS_HZ)
    has_group = "sub_db" in table
    chunks: list[np.ndarray] = []
    lengths: list[np.ndarray] = []
    ids: list[str] = []
    groups: list[str] = []
    labels: list[int] = []
    positions: list[np.ndarray] = []
    failures: list[dict[str, str]] = []
    n_dropped = 0
    started = time.time()

    for done, (_, row) in enumerate(table.iterrows(), start=1):
        rid = str(row["recording_id"])
        group = str(row["sub_db"]) if has_group else ""
        try:
            result = process_recording(row, filters, max_len, too_long, dtype)
        except SkipRecording as skip:
            failures.append({"recording_id": rid, "sub_db": group,
                             "reason": skip.reason, "detail": skip.detail})
        except Exception as exc:  # never let one bad file stop the run
            failures.append({"recording_id": rid, "sub_db": group, "reason": "error",
                             "detail": f"{type(exc).__name__}: {exc}"})
        else:
            k = len(result["x"])
            chunks.append(result["x"])
            lengths.append(result["lengths"])
            positions.append(np.arange(k, dtype=np.int16))
            ids.extend([rid] * k)
            groups.extend([group] * k)
            labels.extend([result["label"]] * k)
            n_dropped += result["n_dropped"]
        if done % report_every == 0:
            rate = done / (time.time() - started)
            print(f"  {done}/{len(table)} recordings, about "
                  f"{(len(table) - done) / rate / 60:.1f} min left")

    n_bands = len(BANDS_HZ)
    arrays = {
        "x": np.concatenate(chunks) if chunks else np.zeros((0, n_bands, max_len), dtype=dtype),
        "y": np.asarray(labels, dtype=np.int8),
        "recording_id": np.asarray(ids, dtype=str),
        "sub_db": np.asarray(groups, dtype=str),
        "cycle_length": np.concatenate(lengths) if lengths else np.zeros(0, dtype=np.int16),
        "cycle_index": np.concatenate(positions) if positions else np.zeros(0, dtype=np.int16),
    }
    return arrays, failures, n_dropped


def save_dataset(path: str, arrays: dict[str, np.ndarray], settings: dict[str, Any]) -> None:
    """Writes the arrays and their metadata to a compressed npz file.

    Args:
        path: Destination file.
        arrays: Arrays from ``build_cnn_dataset``.
        settings: Dictionary from ``settings_dict``.
    """
    np.savez_compressed(
        path, **arrays,
        band_edges_hz=np.asarray(BANDS_HZ, dtype=float),
        sampling_rate=np.asarray(cfg.TARGET_SR),
        settings_json=np.asarray(json.dumps(settings)),
    )


def load_dataset(path: str) -> dict[str, np.ndarray]:
    """Loads a file written by ``save_dataset``.

    Args:
        path: The npz file.

    Returns:
        Dictionary of all arrays (``x`` is returned as stored; cast it with
        ``astype("float32")`` before training).
    """
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def print_summary(arrays: dict[str, np.ndarray], failures: list[dict[str, str]],
                  n_dropped: int, n_recordings: int, max_len: int, path: str,
                  elapsed: float) -> None:
    """Prints array shapes, sizes, counts and failures.

    Args:
        arrays: Arrays from ``build_cnn_dataset``.
        failures: Skipped recordings.
        n_dropped: Cycles dropped for being too long.
        n_recordings: Recordings processed.
        max_len: Padded cycle length in samples.
        path: The saved file (its size on disk is reported).
        elapsed: Seconds spent.
    """
    import os

    x = arrays["x"]
    print("\n" + "=" * 64)
    print(f"Dataset: {cfg.DATASET} | {n_recordings} recordings | {elapsed / 60:.1f} min")
    print("\nArrays in the file:")
    for key, value in arrays.items():
        print(f"  {key:13s} shape {str(value.shape):22s} dtype {str(value.dtype):8s} "
              f"{value.nbytes / 1e6:9.1f} MB in memory")
    if os.path.exists(path):
        print(f"\nFile on disk (compressed): {os.path.getsize(path) / 1e6:.1f} MB -> {path}")
    if len(x):
        recs = len(set(arrays["recording_id"]))
        print(f"\n{len(x)} cycles from {recs} recordings "
              f"(median {int(np.median(arrays['cycle_length']))} samples, "
              f"max {int(arrays['cycle_length'].max())}, pad length {max_len})")
        print("  cycles per label (0 normal, 1 abnormal):",
              {int(k): int(v) for k, v in sorted(Counter(arrays["y"]).items())})
        if arrays["sub_db"].size and arrays["sub_db"][0] != "":
            print("  cycles per database:",
                  dict(sorted(Counter(map(str, arrays["sub_db"])).items())))
        print(f"  zero padding: {100 * (1 - arrays['cycle_length'].mean() / max_len):.0f}% "
              f"of every cycle array")
    print(f"  cycles dropped for being longer than {max_len} samples: {n_dropped}")
    if failures:
        print(f"\nSkipped recordings: {len(failures)}")
        print("  by reason:", dict(Counter(f["reason"] for f in failures)))
    print("=" * 64)


# --------------------------------------------------------------------- main
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parses command-line arguments.

    Args:
        argv: Argument list; ``sys.argv[1:]`` if None.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Build the CNN cycle arrays.")
    parser.add_argument("--ids", nargs="*", help="only these recording ids")
    parser.add_argument("--limit", type=int, help="process at most N recordings")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"],
                        help="storage dtype of the cycle array (default float16)")
    parser.add_argument("--too-long", default="drop", choices=["drop", "truncate"],
                        help="what to do with cycles longer than the pad length")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """Builds the CNN dataset and saves it.

    Args:
        argv: Argument list; ``sys.argv[1:]`` if None.

    Returns:
        Process exit code (0 on success).
    """
    args = parse_args(argv)
    table = pd.read_csv(cfg.OUT_CSV_FILE)
    if "has_annotation" in table:
        table = table[table["has_annotation"] == 1]
    if args.ids:
        table = table[table["recording_id"].isin(args.ids)]
    if args.limit:
        table = table.head(args.limit)

    max_len = max_cycle_samples(cfg.TARGET_SR)
    print(f"{len(table)} recordings to process; pad length {max_len} samples "
          f"({MAX_CYCLE_SECONDS} s at {cfg.TARGET_SR} Hz).")
    started = time.time()
    arrays, failures, n_dropped = build_cnn_dataset(table, max_len, args.too_long, args.dtype)

    path = cfg.output_path(OUTPUT_NAME)
    print("Saving (compressing can take a minute)...")
    save_dataset(str(path), arrays, settings_dict(max_len, args.too_long, args.dtype))
    if failures:
        pd.DataFrame(failures).to_csv(cfg.output_path(FAILURES_NAME), index=False)
    print_summary(arrays, failures, n_dropped, len(table), max_len, str(path),
                  time.time() - started)
    return 0


if __name__ == "__main__":
    sys.exit(main())
