"""Predict from a .wav file: normal, abnormal or unsure (retake the recording).

Command line (from the repository root, venv active)::

    python ml/src/predict.py recording.wav
    python ml/src/predict.py recording.wav --bundle ml/artifacts/heart_adaboost
    python ml/src/predict.py recording.wav --bundle ml/artifacts/heart_adaboost/heart_model.pkl

From Python (a service, a notebook, a test)::

    from export.model_bundle import load_bundle
    from predict import predict_file, predict_signal
    bundle = load_bundle("ml/artifacts/heart_adaboost")
    result = predict_file("recording.wav", bundle)       # a Prediction
    result.label, result.score

Pipeline: resample and filter exactly as in training (settings stored in the
bundle) -> automatic S1/S2 segmentation (no ECG, no labels) -> the 124 Potes
features -> AdaBoost-abstain -> threshold.

The answer is ``unsure`` (retake the recording) when: the recording is shorter
than ``min_duration_s``; fewer than ``min_cycles`` complete heart cycles were
found; or the score is within ``unsure_margin`` of the threshold. These rules
are stored in the bundle.

This is a research prototype: its accuracy on a recording device it was not
trained on is close to chance (see the leave-one-database-out results), so the
output must not be used for diagnosis.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import soundfile as sf

from data.features import NotEnoughCycles, extract_features
from data.preprocessing import preprocess
from data.segmentation_auto import segment_auto
from export.model_bundle import Bundle, load_bundle
from export.pickle_export import load_pickle

__all__ = ["Prediction", "load_model", "predict_signal", "predict_file", "predict_wav_bytes",
           "write_golden", "check_golden"]


@dataclass
class Prediction:
    """Result for one recording.

    Attributes:
        label: ``"normal"``, ``"abnormal"`` or ``"unsure"``.
        score: Probability of abnormal (None if no features could be computed).
        threshold: Threshold used.
        reason: Why the label is ``unsure`` (empty otherwise).
        n_cycles: Complete heart cycles found.
        heart_rate_bpm: Median heart rate from the found cycles (None if none).
        duration_s: Length of the recording in seconds.
    """

    label: str
    score: Optional[float]
    threshold: float
    reason: str
    n_cycles: int
    heart_rate_bpm: Optional[float]
    duration_s: float

    def to_dict(self) -> dict[str, Any]:
        """The result as a plain dictionary (JSON-ready)."""
        return asdict(self)


def predict_signal(audio: np.ndarray, sr: float, bundle: Bundle) -> Prediction:
    """Classifies one recording.

    Args:
        audio: Mono audio samples (any sampling rate; floats or integers).
        sr: Sampling rate of ``audio`` in Hz.
        bundle: A loaded bundle (see ``export.model_bundle.load_bundle``).

    Returns:
        A ``Prediction``.

    Raises:
        ValueError: If ``audio`` is not 1-D, is empty or contains NaN/infinity.
    """
    audio = np.asarray(audio, dtype=float)
    if audio.ndim != 1 or len(audio) == 0:
        raise ValueError("audio must be a non-empty 1-D array (use one channel)")
    if not np.isfinite(audio).all():
        raise ValueError("audio contains NaN or infinity")
    duration = len(audio) / float(sr)
    threshold = bundle.threshold

    def unsure(reason: str, score: Optional[float] = None, n: int = 0,
               bpm: Optional[float] = None) -> Prediction:
        return Prediction("unsure", score, threshold, reason, n, bpm, duration)

    if duration < bundle.min_duration_s:
        return unsure(f"recording is {duration:.1f} s; at least {bundle.min_duration_s:.0f} s "
                      "are needed (retake the recording)")
    p = bundle.preprocessing
    signal, out_sr = preprocess(audio, sr, target_sr=p["target_sr"], low=p["bandpass_hz"][0],
                                high=p["bandpass_hz"][1], normalization=p["normalization"])
    cycles = segment_auto(signal, out_sr, bundle.segmentation["settings"])
    bpm = (60.0 / float(np.median([c.length for c in cycles]) / out_sr)) if cycles else None
    try:
        feats = extract_features(signal, cycles, sr=out_sr, min_cycles=bundle.min_cycles)
    except NotEnoughCycles:
        return unsure("no clear heartbeat pattern found (too noisy or too quiet); "
                      "retake the recording", None, len(cycles), bpm)
    x = feats[bundle.feature_names].to_numpy(dtype=float).reshape(1, -1)
    score = float(bundle.model.predict_proba(x)[0, 1])
    if abs(score - threshold) < bundle.unsure_margin:
        return unsure("score is too close to the decision threshold", score, len(cycles), bpm)
    return Prediction("abnormal" if score > threshold else "normal", score, threshold, "",
                      len(cycles), bpm, duration)


def load_model(path: Union[str, Path]) -> Bundle:
    """Loads a model from a bundle folder or from a ``.pkl`` file.

    Args:
        path: A bundle folder (JSON files) or ``heart_model.pkl``.

    Returns:
        The ``Bundle``.

    Raises:
        FileNotFoundError: If the path or a required file is missing.
        ValueError: If the content is damaged or unsupported.
    """
    path = Path(path)
    if path.is_dir():
        return load_bundle(path)
    if path.suffix.lower() in (".pkl", ".pickle"):
        return load_pickle(path)
    raise ValueError(f"{path} is neither a bundle folder nor a .pkl file")


def predict_wav_bytes(data: bytes, bundle: Bundle) -> Prediction:
    """Classifies a .wav file given as bytes (for a server or an upload).

    Args:
        data: The content of a .wav (or other libsndfile-readable) file.
        bundle: A loaded bundle.

    Returns:
        A ``Prediction``.

    Raises:
        ValueError: If ``data`` is empty or cannot be read as audio.
    """
    if not data:
        raise ValueError("empty audio data")
    try:
        audio, sr = sf.read(io.BytesIO(data))
    except (RuntimeError, OSError, ValueError) as exc:
        raise ValueError(f"cannot read the data as audio: {exc}") from exc
    if audio.ndim > 1:
        audio = audio[:, 0]
    return predict_signal(audio, sr, bundle)


def predict_file(path: Union[str, Path], bundle: Bundle) -> Prediction:
    """Classifies a .wav file (the first channel if it has several).

    Args:
        path: Path of the audio file.
        bundle: A loaded bundle.

    Returns:
        A ``Prediction``.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file cannot be read as audio.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    try:
        audio, sr = sf.read(path)
    except (RuntimeError, OSError) as exc:
        raise ValueError(f"cannot read {path.name} as audio: {exc}") from exc
    if audio.ndim > 1:
        audio = audio[:, 0]
    return predict_signal(audio, sr, bundle)


def write_golden(bundle: Bundle, wav_path: Union[str, Path], seconds: float = 20.0) -> Path:
    """Saves a test recording and the prediction it must give, inside the bundle.

    The app team can run the same recording through their implementation and
    compare with ``expected.json`` (``docs/interface_contract.md`` asks for such
    golden files).

    Args:
        bundle: A loaded bundle (its ``folder`` must be set).
        wav_path: A recording to use.
        seconds: Keep at most this many seconds (keeps the file small).

    Returns:
        The ``golden`` folder.

    Raises:
        ValueError: If the bundle has no folder.
    """
    if bundle.folder is None:
        raise ValueError("the bundle must be loaded from a folder")
    audio, sr = sf.read(wav_path)
    if audio.ndim > 1:
        audio = audio[:, 0]
    audio = audio[: int(seconds * sr)]
    golden = bundle.folder / "golden"
    golden.mkdir(exist_ok=True)
    sf.write(golden / "golden.wav", audio, sr, subtype="PCM_16")
    clip, clip_sr = sf.read(golden / "golden.wav")             # predict from what is stored
    expected = predict_signal(clip, clip_sr, bundle).to_dict()
    (golden / "expected.json").write_text(json.dumps(
        {"file": "golden.wav", "prediction": expected, "score_tolerance": 1e-6}, indent=2),
        encoding="utf-8")
    return golden


def check_golden(bundle: Bundle) -> dict[str, Any]:
    """Re-runs the golden recording and compares with the stored answer.

    Args:
        bundle: A loaded bundle with a ``golden`` folder.

    Returns:
        ``{"label_match": bool, "score_difference": float, "n_cycles_match": bool}``.

    Raises:
        FileNotFoundError: If the bundle has no golden files.
    """
    if bundle.folder is None or not (bundle.folder / "golden" / "expected.json").exists():
        raise FileNotFoundError("this bundle has no golden files")
    spec = json.loads((bundle.folder / "golden" / "expected.json").read_text(encoding="utf-8"))
    now = predict_file(bundle.folder / "golden" / spec["file"], bundle)
    want = spec["prediction"]
    diff = (abs(now.score - want["score"]) if now.score is not None and want["score"] is not None
            else 0.0 if now.score == want["score"] else float("inf"))
    return {"label_match": now.label == want["label"], "score_difference": float(diff),
            "n_cycles_match": now.n_cycles == want["n_cycles"]}


def main(argv: Optional[list[str]] = None) -> int:
    """Command-line entry point.

    Args:
        argv: Argument list; ``sys.argv[1:]`` if None.

    Returns:
        Exit code: 0 success, 2 bad input.
    """
    import config as cfg

    parser = argparse.ArgumentParser(description="Classify a heart sound recording.")
    parser.add_argument("wav", help="path of a .wav file")
    parser.add_argument("--bundle", default=str(cfg.ML_DIR / "artifacts" / cfg.DEPLOY["bundle_name"]),
                        help="bundle folder or .pkl file (default: ml/artifacts/<bundle_name>)")
    args = parser.parse_args(argv)
    try:
        result = predict_file(args.wav, load_model(args.bundle))
    except (FileNotFoundError, ValueError) as exc:
        print(f"Cannot continue: {exc}")
        return 2
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
