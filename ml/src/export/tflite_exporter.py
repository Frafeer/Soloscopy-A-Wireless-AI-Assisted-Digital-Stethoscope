"""Converts the Potes CNN (Keras) to TensorFlow Lite and proves the result matches.

Needs FULL TensorFlow (``pip install tensorflow``). On Windows, TensorFlow wheels
exist only for Python 3.9 to 3.12; if your venv is newer, run the conversion in
Colab (``notebooks/colab_export_tflite.py``) or in a separate Python 3.12 venv.
Running the finished ``.tflite`` needs only ``ai-edge-litert`` (see
``export/tflite_model.py``).

Command line (from the repository root)::

    python ml/src/export/tflite_exporter.py --keras ml/artifacts/potes_cnn.keras \
           --out ml/artifacts/potes_cnn.tflite --samples ml/outputs/physionet2016/cnn_cycles.npz

Steps: load the Keras model -> convert -> run the SAME cycles through Keras and
through the ``.tflite`` -> compare. The conversion "passes" when the largest
difference between the two probabilities is below ``atol``. A small JSON file
(``<out>.json``) is written next to the model with the shapes, the verification
result and whatever extra description you pass (band edges, threshold ...), so the
app team sees exactly what the model expects.

Quantization (my choices; the paper has nothing on deployment):
  * ``none``     float32, exact, about 0.8 MB. Default and recommended: the model is small.
  * ``float16``  weights stored in half precision, about half the size, tiny error.
  * ``dynamic``  weights stored as 8-bit integers, about a quarter of the size, larger error.
The default tolerances are 1e-5, 5e-3 and 5e-2 respectively.

IMPORTANT: the CNN evaluated in this project is no better than chance on unseen
recording devices. This converter exists so that the model CAN be deployed if a
better one is trained; it is not an endorsement of the current weights.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np

from export.tflite_model import TfliteModel

__all__ = ["ConversionReport", "QUANTIZATION_MODES", "DEFAULT_ATOL", "load_keras_model",
           "convert_to_tflite", "compare_models", "export_and_check", "sample_cycles"]

QUANTIZATION_MODES = ("none", "float16", "dynamic")
DEFAULT_ATOL = {"none": 1e-5, "float16": 5e-3, "dynamic": 5e-2}


@dataclass
class ConversionReport:
    """Outcome of ``export_and_check``.

    Attributes:
        tflite_path: The written model.
        size_kb: File size in kilobytes.
        quantization: ``none``, ``float16`` or ``dynamic``.
        input_shape: One-sample input shape of the TFLite model (batch included).
        output_shape: One-sample output shape.
        n_checked: Number of cycles compared.
        max_abs_diff: Largest ``|keras - tflite|`` over the cycles.
        mean_abs_diff: Mean of the same.
        decision_agreement: Share of cycles with the same decision at 0.5.
        atol: Tolerance used.
        passed: ``max_abs_diff <= atol``.
    """

    tflite_path: str
    size_kb: float
    quantization: str
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    n_checked: int
    max_abs_diff: float
    mean_abs_diff: float
    decision_agreement: float
    atol: float
    passed: bool


def _require_tensorflow() -> Any:
    """Imports TensorFlow or explains how to get it."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            "converting to TFLite needs TensorFlow:  pip install tensorflow   "
            "(Windows: Python 3.9-3.12 only; otherwise run the conversion in Colab)") from exc
    return tf


def load_keras_model(path: Union[str, Path]) -> Any:
    """Loads a saved Keras model for inference.

    Args:
        path: A ``.keras`` file (for example a checkpoint from Colab).

    Returns:
        The model (not compiled).

    Raises:
        FileNotFoundError: If the file does not exist.
        ImportError: If Keras/TensorFlow is missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    _require_tensorflow()
    import keras
    return keras.saving.load_model(str(path), compile=False)


def convert_to_tflite(model: Any, quantization: str = "none") -> bytes:
    """Converts a Keras model to TFLite flatbuffer bytes.

    Args:
        model: A Keras model with one input and one output.
        quantization: ``none``, ``float16`` or ``dynamic`` (see the module docstring).

    Returns:
        The ``.tflite`` file content.

    Raises:
        ValueError: On an unknown quantization mode.
        ImportError: If TensorFlow is missing.
    """
    if quantization not in QUANTIZATION_MODES:
        raise ValueError(f"quantization must be one of {QUANTIZATION_MODES}")
    tf = _require_tensorflow()
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantization != "none":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if quantization == "float16":
        converter.target_spec.supported_types = [tf.float16]
    return converter.convert()


def compare_models(model: Any, tflite: Union[bytes, str, Path], x: np.ndarray,
                   atol: float) -> dict[str, float]:
    """Runs the same samples through Keras and TFLite and measures the difference.

    Args:
        model: The Keras model.
        tflite: The ``.tflite`` bytes or path.
        x: ``(n, ...)`` samples in the model's input shape.
        atol: Largest accepted absolute difference.

    Returns:
        ``max_abs_diff``, ``mean_abs_diff``, ``decision_agreement`` (same decision
        at 0.5) and ``passed``.

    Raises:
        ValueError: If ``x`` is empty.
    """
    x = np.asarray(x, dtype=np.float32)
    if len(x) == 0:
        raise ValueError("no samples to compare")
    keras_out = np.asarray(model.predict(x, verbose=0), dtype=np.float64).ravel()
    lite_out = TfliteModel(tflite).predict(x)
    diff = np.abs(keras_out - lite_out)
    return {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
            "decision_agreement": float(np.mean((keras_out > 0.5) == (lite_out > 0.5))),
            "passed": bool(diff.max() <= atol)}


def sample_cycles(npz_path: Union[str, Path], n: int = 200, seed: int = 0) -> np.ndarray:
    """Draws random real cycles from ``cnn_cycles.npz`` for the comparison.

    Args:
        npz_path: The dataset written by ``data/cnn_data.py``.
        n: Number of cycles.
        seed: Random seed.

    Returns:
        ``(n, 4, 2500)`` float32 array.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    with np.load(path, allow_pickle=False) as data:
        x = data["x"]
        rows = np.sort(np.random.default_rng(seed).choice(len(x), min(n, len(x)), replace=False))
        return np.asarray(x[rows], dtype=np.float32)


def export_and_check(keras_path: Union[str, Path], out_path: Union[str, Path], x: np.ndarray,
                     quantization: str = "none", atol: Optional[float] = None,
                     description: Optional[Mapping[str, Any]] = None) -> ConversionReport:
    """Converts a Keras model, verifies it and writes the model and its description.

    The ``.tflite`` is written even when the check fails (so it can be
    inspected); look at ``report.passed``.

    Args:
        keras_path: The ``.keras`` model.
        out_path: Destination ``.tflite``; ``<out_path>.json`` is written beside it.
        x: Cycles used for the comparison, ``(n, 4, 2500)``.
        quantization: ``none``, ``float16`` or ``dynamic``.
        atol: Tolerance (default depends on ``quantization``).
        description: Extra facts stored in the JSON (band edges, threshold ...).

    Returns:
        The ``ConversionReport``.
    """
    model = load_keras_model(keras_path)
    blob = convert_to_tflite(model, quantization)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    tol = DEFAULT_ATOL[quantization] if atol is None else float(atol)
    stats = compare_models(model, blob, x, tol)
    lite = TfliteModel(blob)
    report = ConversionReport(
        tflite_path=str(out), size_kb=round(len(blob) / 1024, 1), quantization=quantization,
        input_shape=lite.input_shape, output_shape=lite.output_shape, n_checked=int(len(x)),
        atol=tol, **stats)
    out.with_name(out.name + ".json").write_text(json.dumps({
        "format": "soloscopy-tflite-cnn", "version": 1, "dtype": "float32",
        "input": {"shape": list(lite.input_shape), "meaning": "one cardiac cycle: 4 bands x 2500 "
                                                              "samples at 1000 Hz, zero-padded"},
        "output": {"shape": list(lite.output_shape),
                   "meaning": "probability that the cycle is abnormal (sigmoid)"},
        "verification": asdict(report), **dict(description or {})}, indent=2, default=str),
        encoding="utf-8")
    return report


def main(argv: Optional[list[str]] = None) -> int:
    """Command line entry point.

    Args:
        argv: Argument list; ``sys.argv[1:]`` if None.

    Returns:
        Exit code: 0 conversion passed, 1 conversion done but the check failed,
        2 bad input or missing TensorFlow.
    """
    parser = argparse.ArgumentParser(description="Convert the Potes CNN to TFLite and verify it.")
    parser.add_argument("--keras", required=True, help="the trained .keras model")
    parser.add_argument("--out", required=True, help="output .tflite path")
    parser.add_argument("--samples", help="cnn_cycles.npz to draw real test cycles from "
                                          "(default: random noise cycles)")
    parser.add_argument("--n", type=int, default=200, help="cycles to compare")
    parser.add_argument("--quantization", choices=QUANTIZATION_MODES, default="none")
    parser.add_argument("--atol", type=float, help="tolerance (default by quantization)")
    parser.add_argument("--thr-cnn", type=float,
                        help="CNN threshold of the ensemble, stored in the JSON for predict.py")
    args = parser.parse_args(argv)
    try:
        if args.samples:
            x = sample_cycles(args.samples, args.n)
        else:
            x = np.random.default_rng(0).normal(size=(args.n, 4, 2500)).astype(np.float32)
        description: dict[str, Any] = {"cycle_samples": 2500, "sampling_rate_hz": 1000,
                                       "aggregation": "mean of the cycle probabilities"}
        try:
            from data.cnn_data import BANDS_HZ, MAX_CYCLE_SECONDS, NUMTAPS
            description.update({"bands_hz": BANDS_HZ, "fir_numtaps": NUMTAPS,
                                "max_cycle_seconds": MAX_CYCLE_SECONDS})
        except ImportError:
            pass
        if args.thr_cnn is not None:
            description["thr_cnn"] = args.thr_cnn
        report = export_and_check(args.keras, args.out, x, args.quantization, args.atol,
                                  description)
    except (FileNotFoundError, ImportError, ValueError) as exc:
        print(f"Cannot continue: {exc}")
        return 2
    print(json.dumps(asdict(report), indent=2))
    if not report.passed:
        print("The TFLite model differs from Keras by more than the tolerance; do not use it.")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
