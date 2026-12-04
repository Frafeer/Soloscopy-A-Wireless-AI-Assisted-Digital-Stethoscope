"""Save and load the deployable model as a single ``.pkl`` file.

``heart_model.pkl`` holds the same information as the JSON bundle
(``bundle.json`` + ``model.json``) in one file, for tools that expect a pickle
(for example a Python server). Command line (from the repository root)::

    python ml/src/export/pickle_export.py ml/artifacts/heart_adaboost
    -> ml/artifacts/heart_adaboost/heart_model.pkl and heart_model.pkl.sha256

Design choices (mine; pickle is not part of the Potes paper):

  * The pickle contains ONLY plain Python data (dictionaries, lists, numbers,
    text), not project classes. It therefore loads on any machine with the same
    Python major version, without the project code being importable, and
    ``load_pickle`` can refuse everything except plain data.
  * Pickle can run arbitrary code when loading an untrusted file. Two guards:
    a ``.sha256`` file next to the pickle is checked BEFORE the file is read,
    and the loader is restricted to plain data types. Never load a ``.pkl``
    from a source you do not trust.
  * The JSON bundle stays the source of truth (it is readable and works from
    Flutter/Dart too); the pickle is generated from it.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Optional, Union

from export.model_bundle import BUNDLE_FORMAT, Bundle, load_bundle
from models.adaboost_abstain import AdaBoostAbstain

__all__ = ["PICKLE_NAME", "export_pickle", "load_pickle"]

PICKLE_NAME = "heart_model.pkl"
PICKLE_FORMAT = "soloscopy-heart-pkl"
PICKLE_VERSION = 1


class _PlainDataUnpickler(pickle.Unpickler):
    """Unpickler that refuses to load any class or function."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(
            f"this pickle wants {module}.{name}; only plain data is allowed")


def _digest(data: bytes) -> str:
    """SHA-256 of some bytes, as hex text."""
    return hashlib.sha256(data).hexdigest()


def export_pickle(bundle_folder: Union[str, Path], out_path: Optional[Union[str, Path]] = None
                  ) -> Path:
    """Writes ``heart_model.pkl`` and its checksum file from a JSON bundle.

    Args:
        bundle_folder: A bundle folder (see ``export.model_bundle``).
        out_path: Destination file (default: ``<bundle_folder>/heart_model.pkl``).

    Returns:
        Path of the pickle. The checksum is written next to it as
        ``<name>.sha256``.

    Raises:
        FileNotFoundError: If the bundle is missing.
        ValueError: If the bundle is damaged (checked by ``load_bundle``).
    """
    folder = Path(bundle_folder)
    load_bundle(folder)                                    # validates format and checksum
    meta = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
    spec = json.loads((folder / meta["model_file"]).read_text(encoding="utf-8"))
    payload = {"format": PICKLE_FORMAT, "version": PICKLE_VERSION, "bundle": meta, "model": spec}
    data = pickle.dumps(payload, protocol=4)
    out = Path(out_path) if out_path else folder / PICKLE_NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    out.with_name(out.name + ".sha256").write_text(_digest(data) + "\n", encoding="utf-8")
    return out


def load_pickle(path: Union[str, Path], verify: bool = True) -> Bundle:
    """Loads a ``.pkl`` written by ``export_pickle``.

    Args:
        path: The pickle file.
        verify: Check the ``.sha256`` file first (default). Switch off only for
            a file you made yourself a moment ago.

    Returns:
        A ``Bundle`` (``folder`` is the pickle's folder).

    Raises:
        FileNotFoundError: If the pickle, or its checksum file when ``verify``,
            is missing.
        ValueError: If the checksum does not match, the content is not plain
            data, or the format/version is not supported.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    data = path.read_bytes()
    if verify:
        sidecar = path.with_name(path.name + ".sha256")
        if not sidecar.exists():
            raise FileNotFoundError(f"{sidecar} not found; refusing to load an unverified pickle")
        if sidecar.read_text(encoding="utf-8").split()[0] != _digest(data):
            raise ValueError(f"{path.name} does not match its checksum (damaged or replaced)")
    try:
        payload = _PlainDataUnpickler(io.BytesIO(data)).load()
    except (pickle.UnpicklingError, EOFError, AttributeError, ValueError) as exc:
        raise ValueError(f"cannot read {path.name} as a plain-data pickle: {exc}") from exc
    if (not isinstance(payload, dict) or payload.get("format") != PICKLE_FORMAT
            or payload.get("version") != PICKLE_VERSION):
        raise ValueError(f"{path.name} is not a {PICKLE_FORMAT} v{PICKLE_VERSION} file")
    meta, spec = payload["bundle"], payload["model"]
    if meta.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"unsupported bundle format {meta.get('format')!r}")
    model = AdaBoostAbstain.from_dict(spec)
    if model.n_features_in_ != len(meta["feature_names"]):
        raise ValueError("model and feature list disagree on the number of features")
    return Bundle(model=model, feature_names=list(meta["feature_names"]),
                  threshold=float(meta["threshold"]), unsure_margin=float(meta["unsure_margin"]),
                  min_cycles=int(meta["min_cycles"]), min_duration_s=float(meta["min_duration_s"]),
                  preprocessing=meta["preprocessing"], segmentation=meta["segmentation"],
                  info=meta.get("info", {}), folder=path.parent)


def main(argv: Optional[list[str]] = None) -> int:
    """Command line: convert a JSON bundle folder to a pickle.

    Args:
        argv: Argument list; ``sys.argv[1:]`` if None.

    Returns:
        Exit code: 0 success, 2 bad input.
    """
    parser = argparse.ArgumentParser(description="Write heart_model.pkl from a bundle folder.")
    parser.add_argument("bundle", help="bundle folder, e.g. ml/artifacts/heart_adaboost")
    parser.add_argument("--out", help="output file (default: inside the bundle folder)")
    args = parser.parse_args(argv)
    try:
        out = export_pickle(args.bundle, args.out)
        load_pickle(out)                                   # prove that it reads back
    except (FileNotFoundError, ValueError) as exc:
        print(f"Cannot continue: {exc}")
        return 2
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB) and {out.name}.sha256")
    return 0


if __name__ == "__main__":
    sys.exit(main())
