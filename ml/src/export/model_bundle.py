"""A deployable model: everything ``predict.py`` needs, in one folder.

Folder layout (all plain JSON, readable and language-neutral)::

    <bundle>/
        bundle.json    how to turn a recording into a prediction (see below)
        model.json     the AdaBoost-abstain stumps (``AdaBoostAbstain.to_dict``)
        golden/        optional: a .wav and the prediction it must give

``bundle.json`` records the preprocessing (sample rate, filter band,
normalisation), the segmentation method and its settings, the feature order,
the decision threshold, the quality rules and how the model was trained. A
checksum of ``model.json`` is stored so a damaged or swapped file is detected.

The Potes paper does not describe deployment or an "unsure" rule beyond
"too noisy to decide"; the rules here (``min_duration_s``, ``min_cycles``,
``unsure_margin``) are my choices and are stored in the bundle so they can be
changed without touching code.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from models.adaboost_abstain import AdaBoostAbstain

__all__ = ["BUNDLE_FORMAT", "Bundle", "save_bundle", "load_bundle"]

BUNDLE_FORMAT = 1
LABELS = {"0": "normal", "1": "abnormal"}


@dataclass
class Bundle:
    """A loaded deployable model.

    Attributes:
        model: The fitted ``AdaBoostAbstain``.
        feature_names: Feature order the model expects.
        threshold: Probability above which a recording is called abnormal.
        unsure_margin: Scores closer than this to the threshold are called unsure.
        min_cycles: Fewer complete cycles than this: unsure (retake).
        min_duration_s: Recordings shorter than this: unsure (retake).
        preprocessing: ``target_sr``, ``bandpass_hz``, ``normalization``, ``version``.
        segmentation: ``method`` and ``settings`` of the automatic segmenter.
        info: Free-text training information (databases, run, date ...).
        folder: Where it was loaded from.
    """

    model: AdaBoostAbstain
    feature_names: list[str]
    threshold: float
    unsure_margin: float
    min_cycles: int
    min_duration_s: float
    preprocessing: dict[str, Any]
    segmentation: dict[str, Any]
    info: dict[str, Any] = field(default_factory=dict)
    folder: Optional[Path] = None


def _sha256(path: Path) -> str:
    """Checksum of a text file that does not depend on its line endings.

    Windows tools write ``\\r\\n``, git and other systems may convert to ``\\n``;
    both must give the same checksum, so ``\\r\\n`` is read as ``\\n`` first.
    """
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _sha256_crlf(path: Path) -> str:
    """Checksum of the same file with Windows line endings (bundles written before
    this fix recorded this value when they were made on Windows)."""
    text = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(text).hexdigest()


def write_text_lf(path: Path, text: str) -> None:
    """Writes text with ``\\n`` line endings on every operating system.

    ``Path.write_text`` would write ``\\r\\n`` on Windows, so the same bundle would
    differ byte for byte between machines.
    """
    path.write_bytes(text.encode("utf-8"))


def save_bundle(folder: Union[str, Path], model: AdaBoostAbstain, feature_names: Sequence[str],
                threshold: float, preprocessing: Mapping[str, Any],
                segmentation: Mapping[str, Any], min_cycles: int, min_duration_s: float,
                unsure_margin: float = 0.0, info: Optional[Mapping[str, Any]] = None) -> Path:
    """Writes a bundle folder.

    Args:
        folder: Destination folder (created; existing bundle files are replaced).
        model: Fitted model.
        feature_names: Feature order of the training matrix.
        threshold: Decision threshold on the abnormal probability, in [0, 1].
        preprocessing: ``target_sr``, ``bandpass_hz``, ``normalization``, ``version``.
        segmentation: ``method`` and ``settings`` of the automatic segmenter.
        min_cycles: Minimum complete cycles for a usable recording.
        min_duration_s: Minimum recording length in seconds.
        unsure_margin: Half-width of the "unsure" band around the threshold.
        info: Training information to keep with the model.

    Returns:
        The folder path.

    Raises:
        ValueError: If the feature count does not match the model or a number
            is out of range.
    """
    folder = Path(folder)
    spec = model.to_dict()
    if spec["n_features"] != len(feature_names):
        raise ValueError(f"model has {spec['n_features']} features but {len(feature_names)} "
                         "names were given")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if unsure_margin < 0 or min_cycles < 1 or min_duration_s < 0:
        raise ValueError("unsure_margin, min_cycles and min_duration_s must be non-negative "
                         "(min_cycles at least 1)")
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / "model.json"
    write_text_lf(model_path, json.dumps(spec, indent=1))
    meta = {"format": BUNDLE_FORMAT, "organ": "heart", "labels": LABELS,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "feature_names": list(feature_names), "threshold": float(threshold),
            "unsure_margin": float(unsure_margin), "min_cycles": int(min_cycles),
            "min_duration_s": float(min_duration_s), "preprocessing": dict(preprocessing),
            "segmentation": dict(segmentation), "model_file": "model.json",
            "model_sha256": _sha256(model_path), "info": dict(info or {})}
    write_text_lf(folder / "bundle.json", json.dumps(meta, indent=2, default=str))
    return folder


def load_bundle(folder: Union[str, Path]) -> Bundle:
    """Loads and checks a bundle.

    Args:
        folder: A folder written by ``save_bundle``.

    Returns:
        The ``Bundle``.

    Raises:
        FileNotFoundError: If ``bundle.json`` or the model file is missing.
        ValueError: On an unknown format version, a checksum mismatch, or a
            feature count that does not match the model.
    """
    folder = Path(folder)
    meta_path = folder / "bundle.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found; build one with run_train.py "
                                "--stage export-model")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"unsupported bundle format {meta.get('format')!r} "
                         f"(this code reads {BUNDLE_FORMAT})")
    model_path = folder / meta["model_file"]
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found")
    if meta["model_sha256"] not in (_sha256(model_path), _sha256_crlf(model_path)):
        raise ValueError("model.json does not match its recorded checksum (damaged or replaced)")
    model = AdaBoostAbstain.from_dict(json.loads(model_path.read_text(encoding="utf-8")))
    if model.n_features_in_ != len(meta["feature_names"]):
        raise ValueError("model and feature list disagree on the number of features")
    return Bundle(model=model, feature_names=list(meta["feature_names"]),
                  threshold=float(meta["threshold"]), unsure_margin=float(meta["unsure_margin"]),
                  min_cycles=int(meta["min_cycles"]), min_duration_s=float(meta["min_duration_s"]),
                  preprocessing=meta["preprocessing"], segmentation=meta["segmentation"],
                  info=meta.get("info", {}), folder=folder)
