"""Predict from a .wav file: normal, abnormal or unsure (retake the recording).

Command line (from the repository root, venv active)::

    python ml/src/predict.py recording.wav
    python ml/src/predict.py recording.wav --bundle ml/artifacts/heart_adaboost

From Python (a service, a notebook, a test)::

    from export.model_bundle import load_bundle
    from predict import predict_file, predict_signal
    bundle = load_bundle("ml/artifacts/heart_adaboost")
    result = predict_file("recording.wav", bundle)       # a Prediction
    result.label, result.score

Pipeline: resample and filter exactly as in training (settings stored in the
bundle) -> automatic S1/S2 segmentation (no ECG, no labels) -> the 124 Potes
features -> AdaBoost-abstain -> threshold.

Optional CNN branch (Potes ensemble): give ``cnn=load_cnn("potes_cnn.tflite")`` (or
``--cnn`` on the command line). The recording is then called abnormal when the
AdaBoost score is above its threshold OR the mean CNN cycle probability is above
the CNN threshold (Potes's OR rule). The CNN was trained on hand-labelled cycles,
the app cuts cycles automatically, so expect an extra mismatch; and in the
project's tests the CNN was no better than chance on unseen devices.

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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
import soundfile as sf

from data.features import NotEnoughCycles, extract_features
from data.preprocessing import preprocess
from data.segmentation_auto import segment_auto
from export.model_bundle import Bundle, load_bundle, write_text_lf

__all__ = ["Prediction", "Analysis", "CnnScorer", "load_cnn", "load_model", "analyse_signal",
           "predict_signal", "predict_file", "predict_wav_bytes", "write_golden", "check_golden"]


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
        cnn_score: Mean CNN cycle probability when the CNN branch is used and had
            usable cycles, otherwise None.
    """

    label: str
    score: Optional[float]
    threshold: float
    reason: str
    n_cycles: int
    heart_rate_bpm: Optional[float]
    duration_s: float
    cnn_score: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        """The result as a plain dictionary (JSON-ready)."""
        return asdict(self)


@dataclass
class Analysis:
    """Everything the pipeline computes for one recording (also used for golden files).

    Attributes:
        duration_s: Length of the recording.
        too_short: True if it is shorter than the bundle's minimum (nothing else is computed).
        signal: Preprocessed signal (None if too short).
        sr: Sampling rate of ``signal``.
        cycles: Complete heart cycles found (sample indices into ``signal``).
        heart_rate_bpm: Median heart rate from the cycles, or None.
        features: The 124 features in the bundle's order, or None if too few cycles.
        score: AdaBoost probability of abnormal, or None.
    """

    duration_s: float
    too_short: bool = False
    signal: Optional[np.ndarray] = None
    sr: Optional[float] = None
    cycles: list = field(default_factory=list)
    heart_rate_bpm: Optional[float] = None
    features: Optional[pd.Series] = None
    score: Optional[float] = None


def analyse_signal(audio: np.ndarray, sr: float, bundle: Bundle) -> Analysis:
    """Runs the pipeline up to the AdaBoost score and keeps every intermediate result.

    Args:
        audio: Mono audio samples (any sampling rate; floats or integers).
        sr: Sampling rate of ``audio`` in Hz.
        bundle: A loaded bundle.

    Returns:
        An ``Analysis``.

    Raises:
        ValueError: If ``audio`` is not 1-D, is empty or contains NaN/infinity.
    """
    audio = np.asarray(audio, dtype=float)
    if audio.ndim != 1 or len(audio) == 0:
        raise ValueError("audio must be a non-empty 1-D array (use one channel)")
    if not np.isfinite(audio).all():
        raise ValueError("audio contains NaN or infinity")
    duration = len(audio) / float(sr)
    if duration < bundle.min_duration_s:
        return Analysis(duration, too_short=True)
    p = bundle.preprocessing
    signal, out_sr = preprocess(audio, sr, target_sr=p["target_sr"], low=p["bandpass_hz"][0],
                                high=p["bandpass_hz"][1], normalization=p["normalization"])
    cycles = segment_auto(signal, out_sr, bundle.segmentation["settings"])
    bpm = (60.0 / float(np.median([c.length for c in cycles]) / out_sr)) if cycles else None
    result = Analysis(duration, False, signal, out_sr, cycles, bpm)
    try:
        result.features = extract_features(signal, cycles, sr=out_sr, min_cycles=bundle.min_cycles)
    except NotEnoughCycles:
        return result
    x = result.features[bundle.feature_names].to_numpy(dtype=float).reshape(1, -1)
    result.score = float(bundle.model.predict_proba(x)[0, 1])
    return result


class CnnScorer:
    """Scores a recording with the Potes CNN (a ``.tflite`` model).

    Cuts the preprocessed signal into the four Potes bands, cuts the heart cycles
    out of the bands (zero-padded to 2.5 s), runs the CNN on every cycle and
    averages the probabilities. Band edges, FIR length and cycle length are the
    ones in ``data.cnn_data``, the same as in training.

    Args:
        model: Path of the ``.tflite`` file (or its bytes).
        threshold: CNN threshold of the ensemble (recording is abnormal if the
            mean cycle probability is above it).
        aggregation: ``mean``, ``median``, ``max`` or ``fraction`` (see
            ``models.ensemble.aggregate_cycle_scores``); the project default is ``mean``.

    Raises:
        ImportError: If no TFLite runtime is installed.
        FileNotFoundError: If the model file is missing.
    """

    def __init__(self, model: Union[str, Path, bytes], threshold: float,
                 aggregation: str = "mean") -> None:
        """Loads the TFLite model and stores the threshold.

        Args:
            model: Path of the ``.tflite`` file, or its bytes.
            threshold: CNN threshold of the ensemble.
            aggregation: How cycle probabilities are combined.
        """
        from export.tflite_model import TfliteModel
        self.model = TfliteModel(model)
        self.threshold = float(threshold)
        self.aggregation = aggregation
        self._filters: dict[tuple, list] = {}

    def score(self, signal: np.ndarray, cycles: list, sr: float, passband_hz: Sequence[float]
              ) -> Optional[float]:
        """Mean CNN probability over the usable cycles of one recording.

        Args:
            signal: Preprocessed signal.
            cycles: Complete cycles of that signal (from ``segment_auto``).
            sr: Sampling rate of ``signal`` (1000 Hz in the project).
            passband_hz: The preprocessing band-pass ``(low, high)``.

        Returns:
            A probability in [0, 1], or None if no cycle fits the 2.5 s window.
        """
        from data.cnn_data import (BANDS_HZ, MAX_CYCLE_SECONDS, NUMTAPS, SkipRecording,
                                   cut_cycles, design_band_filters, max_cycle_samples, split_bands)
        from models.ensemble import aggregate_cycle_scores
        key = (float(sr), tuple(passband_hz))
        if key not in self._filters:
            self._filters[key] = design_band_filters(BANDS_HZ, sr, tuple(passband_hz), NUMTAPS)
        try:
            bands = split_bands(signal, self._filters[key])
        except SkipRecording:
            return None
        cuts, _, _ = cut_cycles(bands, cycles, max_cycle_samples(int(sr), MAX_CYCLE_SECONDS),
                                too_long="drop")
        if len(cuts) == 0:
            return None
        probabilities = self.model.predict(cuts)
        agg = aggregate_cycle_scores(probabilities, np.zeros(len(probabilities), dtype=int),
                                     self.aggregation)
        return float(agg.iloc[0])


def load_cnn(path: Union[str, Path], threshold: Optional[float] = None,
             aggregation: str = "mean") -> CnnScorer:
    """Loads the CNN branch.

    Args:
        path: The ``.tflite`` file written by ``export/tflite_exporter.py``.
        threshold: CNN threshold; if None it is read from the ``thr_cnn`` entry of
            ``<path>.json`` (written by ``tflite_exporter.py --thr-cnn``).
        aggregation: How cycle probabilities are combined.

    Returns:
        A ``CnnScorer``.

    Raises:
        FileNotFoundError: If the model file is missing.
        ValueError: If no threshold is given or found.
    """
    path = Path(path)
    if threshold is None:
        sidecar = path.with_name(path.name + ".json")
        if sidecar.exists():
            threshold = json.loads(sidecar.read_text(encoding="utf-8")).get("thr_cnn")
    if threshold is None:
        raise ValueError("no CNN threshold: pass --cnn-threshold or export the model with "
                         "tflite_exporter.py --thr-cnn")
    return CnnScorer(path, float(threshold), aggregation)


def predict_signal(audio: np.ndarray, sr: float, bundle: Bundle,
                   cnn: Optional[CnnScorer] = None) -> Prediction:
    """Classifies one recording.

    Args:
        audio: Mono audio samples (any sampling rate; floats or integers).
        sr: Sampling rate of ``audio`` in Hz.
        bundle: A loaded bundle (see ``export.model_bundle.load_bundle``).
        cnn: Optional CNN branch; the recording is abnormal if the AdaBoost score
            exceeds the bundle threshold OR the CNN score exceeds the CNN threshold.
            ``unsure_margin`` applies to the AdaBoost score only when no CNN score is used.

    Returns:
        A ``Prediction``.

    Raises:
        ValueError: If ``audio`` is not 1-D, is empty or contains NaN/infinity.
    """
    a = analyse_signal(audio, sr, bundle)
    threshold = bundle.threshold

    def unsure(reason: str) -> Prediction:
        """Builds an ``unsure`` prediction that carries the reason."""
        return Prediction("unsure", a.score, threshold, reason, len(a.cycles),
                          a.heart_rate_bpm, a.duration_s)

    if a.too_short:
        return unsure(f"recording is {a.duration_s:.1f} s; at least {bundle.min_duration_s:.0f} s "
                      "are needed (retake the recording)")
    if a.score is None:
        return unsure("no clear heartbeat pattern found (too noisy or too quiet); "
                      "retake the recording")
    cnn_score = (cnn.score(a.signal, a.cycles, a.sr, bundle.preprocessing["bandpass_hz"])
                 if cnn is not None else None)
    if cnn_score is None and abs(a.score - threshold) < bundle.unsure_margin:
        return unsure("score is too close to the decision threshold")
    abnormal = a.score > threshold or (cnn_score is not None and cnn_score > cnn.threshold)
    return Prediction("abnormal" if abnormal else "normal", a.score, threshold, "",
                      len(a.cycles), a.heart_rate_bpm, a.duration_s, cnn_score)


def load_model(path: Union[str, Path]) -> Bundle:
    """Loads a model from a bundle folder (``bundle.json`` + ``model.json``).

    Args:
        path: The bundle folder, for example ``ml/artifacts/heart_adaboost``.

    Returns:
        The ``Bundle``.

    Raises:
        FileNotFoundError: If the folder or a required file is missing.
        ValueError: If the content is damaged (checksum) or in an unsupported format.
    """
    return load_bundle(Path(path))


def predict_wav_bytes(data: bytes, bundle: Bundle, cnn: Optional[CnnScorer] = None) -> Prediction:
    """Classifies a .wav file given as bytes (for a server or an upload).

    Args:
        data: The content of a .wav (or other libsndfile-readable) file.
        bundle: A loaded bundle.
        cnn: Optional CNN branch (see ``predict_signal``).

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
    return predict_signal(audio, sr, bundle, cnn)


def predict_file(path: Union[str, Path], bundle: Bundle,
                 cnn: Optional[CnnScorer] = None) -> Prediction:
    """Classifies a .wav file (the first channel if it has several).

    Args:
        path: Path of the audio file.
        bundle: A loaded bundle.
        cnn: Optional CNN branch (see ``predict_signal``).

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
    return predict_signal(audio, sr, bundle, cnn)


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
    write_text_lf(golden / "expected.json", json.dumps(
        {"file": "golden.wav", "prediction": expected, "score_tolerance": 1e-6}, indent=2))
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
                        help="bundle folder (default: ml/artifacts/<bundle_name>)")
    parser.add_argument("--cnn", help="optional Potes CNN (.tflite) for the OR-rule ensemble")
    parser.add_argument("--cnn-threshold", type=float,
                        help="CNN threshold (default: thr_cnn in <cnn>.json)")
    args = parser.parse_args(argv)
    try:
        cnn = load_cnn(args.cnn, args.cnn_threshold) if args.cnn else None
        result = predict_file(args.wav, load_model(args.bundle), cnn)
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"Cannot continue: {exc}")
        return 2
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
