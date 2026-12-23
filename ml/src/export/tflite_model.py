"""Runs a ``.tflite`` model with whichever TFLite runtime is installed.

Kept separate from the converter (``tflite_exporter.py``) because RUNNING a
model needs only a small runtime, while CONVERTING one needs full TensorFlow.
The server (``serve.py``) and ``predict.py`` use this file only.

Runtimes tried, in this order (first one that imports wins):
  1. ``ai_edge_litert``   ``pip install ai-edge-litert``   (small, recommended)
  2. ``tflite_runtime``   (older name of the same thing)
  3. ``tensorflow``       (large; its ``tf.lite.Interpreter`` is deprecated)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

__all__ = ["TfliteModel", "find_interpreter_class"]


def find_interpreter_class() -> Any:
    """Returns the ``Interpreter`` class of the first available TFLite runtime.

    Returns:
        The class.

    Raises:
        ImportError: With the install command if no runtime is available.
    """
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass
    try:
        import tensorflow as tf
        return tf.lite.Interpreter
    except ImportError as exc:
        raise ImportError("no TFLite runtime found. Run:  pip install ai-edge-litert") from exc


class TfliteModel:
    """A single-input, single-output ``.tflite`` model, run one sample at a time.

    Args:
        model: Path of a ``.tflite`` file, or the file's bytes.

    Attributes:
        input_shape: Shape the model expects for ONE sample, batch included
            (for the Potes CNN ``(1, 4, 2500)``).
        output_shape: Shape of the output for one sample (``(1, 1)``).

    Raises:
        ImportError: If no TFLite runtime is installed.
        FileNotFoundError: If a path is given and does not exist.
    """

    def __init__(self, model: Union[str, Path, bytes]) -> None:
        """Loads the model and allocates its tensors.

        Args:
            model: Path of a ``.tflite`` file, or the file content as bytes.

        Raises:
            ImportError: If no TFLite runtime is installed.
            FileNotFoundError: If a path is given and does not exist.
        """
        cls = find_interpreter_class()
        if isinstance(model, (bytes, bytearray)):
            self._interp = cls(model_content=bytes(model))
        else:
            path = Path(model)
            if not path.exists():
                raise FileNotFoundError(f"{path} not found")
            self._interp = cls(model_path=str(path))
        self._interp.allocate_tensors()
        self._in = self._interp.get_input_details()[0]
        self._out = self._interp.get_output_details()[0]
        self.input_shape = tuple(int(v) for v in self._in["shape"])
        self.output_shape = tuple(int(v) for v in self._out["shape"])

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Runs the model on a batch, one sample at a time.

        Args:
            x: ``(n, ...)`` array whose trailing shape matches ``input_shape[1:]``.

        Returns:
            ``(n,)`` float array (the single output value of each sample).

        Raises:
            ValueError: If the sample shape does not match the model.
        """
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != len(self.input_shape) or tuple(x.shape[1:]) != self.input_shape[1:]:
            raise ValueError(f"expected samples of shape {self.input_shape[1:]}, "
                             f"got {tuple(x.shape[1:])}")
        out = np.empty(len(x), dtype=np.float64)
        for i in range(len(x)):
            self._interp.set_tensor(self._in["index"], x[i:i + 1])
            self._interp.invoke()
            out[i] = float(self._interp.get_tensor(self._out["index"]).ravel()[0])
        return out
