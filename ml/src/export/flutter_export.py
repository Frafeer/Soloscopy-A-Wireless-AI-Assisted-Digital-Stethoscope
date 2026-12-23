"""Files that let the app team run the AdaBoost-abstain model in Flutter and check it.

The model itself needs no conversion: ``model.json`` (inside the bundle) is plain
JSON. This module adds what is needed to port it safely:

  * ``score_from_spec``       an independent scorer that reads ONLY ``model.json``
                              and follows the rule documented in
                              ``docs/flutter_deployment_proposal.md`` (the Dart code
                              must do the same);
  * ``export_test_vectors``   feature rows and the exact scores the Python model
                              gives (``adaboost_test_vectors.json``), for Dart unit tests;
  * ``export_stage_golden``   for one recording: the preprocessed signal start,
                              the heart cycles, the 124 features and the score
                              (``stages_golden.json``), so that a Dart port of the
                              earlier stages can be tested step by step.

Command line (from the repository root)::

    python ml/src/export/flutter_export.py ml/artifacts/heart_adaboost

writes ``<bundle>/flutter/`` with ``model.json``, ``adaboost_test_vectors.json`` and,
if the bundle has a golden recording, ``stages_golden.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import soundfile as sf

from export.model_bundle import Bundle, load_bundle

__all__ = ["score_from_spec", "export_test_vectors", "export_stage_golden", "export_flutter_files"]


def score_from_spec(spec: Mapping[str, Any], row: Sequence[Optional[float]]) -> dict[str, float]:
    """Scores one feature row using only the contents of ``model.json``.

    The rule (what the Dart code must do)::

        total = bias
        for each stump: v = row[feature]
            skip the stump if v is missing (null / NaN)
            total += alpha  if v >= threshold
            total -= alpha  otherwise
        probability = 1 / (1 + exp(-clip(probability_scale * total, -500, 500)))

    Args:
        spec: Parsed ``model.json``.
        row: The 124 feature values in ``bundle.json`` order; ``None`` or NaN = missing.

    Returns:
        ``{"decision_function": total, "probability": p}``.

    Raises:
        ValueError: If the row length differs from ``spec["n_features"]``.
    """
    if len(row) != spec["n_features"]:
        raise ValueError(f"row has {len(row)} values, expected {spec['n_features']}")
    total = float(spec["bias"])
    for stump in spec["stumps"]:
        v = row[stump["feature"]]
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        total += stump["alpha"] if v >= stump["threshold"] else -stump["alpha"]
    z = max(-500.0, min(500.0, spec["probability_scale"] * total))
    return {"decision_function": total, "probability": 1.0 / (1.0 + math.exp(-z))}


def _json_value(v: float) -> Optional[float]:
    """NaN becomes null; everything else becomes a plain float."""
    return None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v)


def export_test_vectors(bundle: Bundle, path: Union[str, Path], n: int = 60, seed: int = 0
                        ) -> Path:
    """Writes feature rows with the exact scores of the Python model.

    The rows mix random values (about 8% missing), an all-missing row, an
    all-below and an all-above row, and rows where a feature equals a stump
    threshold exactly (to test the ``>=`` rule).

    Args:
        bundle: A loaded bundle.
        path: Destination JSON file.
        n: Number of random rows.
        seed: Random seed.

    Returns:
        The path written.
    """
    spec = bundle.model.to_dict()
    rng = np.random.default_rng(seed)
    d = spec["n_features"]
    thresholds = np.zeros(d)
    for s in spec["stumps"]:
        thresholds[s["feature"]] = s["threshold"]
    scale = np.maximum(np.abs(thresholds), 1.0)
    rows = rng.normal(thresholds, scale, size=(n, d))
    rows[rng.random(rows.shape) < 0.08] = np.nan
    extra = [np.full(d, np.nan), thresholds - 10 * scale, thresholds + 10 * scale]
    for s in spec["stumps"][:5]:
        r = rows[0].copy()
        r[s["feature"]] = s["threshold"]                     # exactly on the threshold
        extra.append(r)
    x = np.vstack([rows, extra])
    proba = bundle.model.predict_proba(x)[:, 1]
    decision = bundle.model.decision_function(x)
    cases = [{"features": [_json_value(v) for v in row], "decision_function": float(dec),
              "probability": float(p), "label": "abnormal" if p > bundle.threshold else "normal"}
             for row, dec, p in zip(x, decision, proba)]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "format": "soloscopy-adaboost-test-vectors", "version": 1, "tolerance": 1e-9,
        "threshold": bundle.threshold, "feature_names": bundle.feature_names,
        "note": "features null = missing; label = abnormal when probability > threshold",
        "cases": cases}, indent=1), encoding="utf-8")
    return out


def export_stage_golden(bundle: Bundle, wav_path: Union[str, Path], path: Union[str, Path],
                        head: int = 2000) -> Path:
    """Writes the intermediate results of the pipeline for one recording.

    A Dart port of preprocessing, segmentation and feature extraction can compare
    itself with this file stage by stage: ``preprocessed_head`` first, then
    ``cycles``, then ``features``, then ``score``.

    Args:
        bundle: A loaded bundle.
        wav_path: The recording (its first channel is used).
        path: Destination JSON file.
        head: How many preprocessed samples to store.

    Returns:
        The path written.

    Raises:
        ValueError: If the recording is too short or has no usable cycles.
    """
    from predict import analyse_signal
    audio, sr = sf.read(wav_path)
    if audio.ndim > 1:
        audio = audio[:, 0]
    a = analyse_signal(audio, sr, bundle)
    if a.too_short or a.features is None:
        raise ValueError("this recording gives no features; choose a longer, cleaner one")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "format": "soloscopy-stage-golden", "version": 1, "file": Path(wav_path).name,
        "input": {"sampling_rate_hz": float(sr), "n_samples": int(len(audio)),
                  "note": "the stored golden.wav is 16-bit PCM; read it as int16 / 32768"},
        "preprocessing": bundle.preprocessing,
        "preprocessed": {"sampling_rate_hz": float(a.sr), "n_samples": int(len(a.signal)),
                         "head": [float(v) for v in a.signal[:head]], "tolerance": 1e-6},
        "cycles": {"note": "sample indices into the preprocessed signal: "
                           "s1_start, systole_start, s2_start, diastole_start, end",
                   "tolerance_samples": 2,
                   "items": [[c.s1_start, c.systole_start, c.s2_start, c.diastole_start, c.end]
                             for c in a.cycles]},
        "features": {"tolerance_relative": 1e-4,
                     "values": {k: _json_value(v) for k, v in a.features.items()}},
        "score": a.score, "threshold": bundle.threshold,
        "label": "abnormal" if a.score > bundle.threshold else "normal"}, indent=1),
        encoding="utf-8")
    return out


def export_flutter_files(bundle_folder: Union[str, Path], out_dir: Optional[Union[str, Path]] = None
                         ) -> Path:
    """Writes the Flutter hand-over folder for a bundle.

    Args:
        bundle_folder: A bundle folder.
        out_dir: Destination (default ``<bundle>/flutter``).

    Returns:
        The destination folder.
    """
    folder = Path(bundle_folder)
    bundle = load_bundle(folder)
    out = Path(out_dir) if out_dir else folder / "flutter"
    out.mkdir(parents=True, exist_ok=True)
    # same content, always "\n" line endings (a bundle made on Windows may have "\r\n")
    (out / "model.json").write_bytes((folder / "model.json").read_bytes().replace(b"\r\n", b"\n"))
    export_test_vectors(bundle, out / "adaboost_test_vectors.json")
    golden = folder / "golden" / "golden.wav"
    if golden.exists():
        export_stage_golden(bundle, golden, out / "stages_golden.json")
    return out


def main(argv: Optional[list[str]] = None) -> int:
    """Command line entry point.

    Args:
        argv: Argument list; ``sys.argv[1:]`` if None.

    Returns:
        Exit code: 0 success, 2 bad input.
    """
    parser = argparse.ArgumentParser(description="Write the Flutter hand-over files.")
    parser.add_argument("bundle", help="bundle folder, e.g. ml/artifacts/heart_adaboost")
    parser.add_argument("--out", help="destination folder (default: <bundle>/flutter)")
    args = parser.parse_args(argv)
    try:
        out = export_flutter_files(args.bundle, args.out)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Cannot continue: {exc}")
        return 2
    for f in sorted(out.iterdir()):
        print(f"  {f}  ({f.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
