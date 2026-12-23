"""Optional experiment tracking with MLflow.

The pipeline always talks to a *logger* object with the same few methods. When
tracking is off (the default) that object is ``NullLogger`` and every call does
nothing, so the training code never needs an ``if mlflow:`` anywhere. When it
is on, it is ``MlflowLogger``, which forwards to MLflow.

MLflow is imported only when ``MlflowLogger`` is created, so the project runs
without it installed. If you switch logging on without installing it you get a
clear error telling you the command to run.

Both loggers are context managers::

    with make_logger(settings, run_name) as logger:
        logger.log_params({"n_estimators": 100})
        logger.log_metrics({"macc": 0.81})
        logger.log_artifacts(run_folder)

Choices made here (no paper involved):
  * Metric values that are NaN or infinite are skipped, because MLflow rejects
    them (a database with one class has NaN AUC, for example).
  * Parameters are logged once per run; MLflow refuses to change a parameter
    after it has been set, so a second call with a different value is ignored
    with the first value kept.
  * Nested dictionaries are flattened to ``"a.b"`` keys; lists become text.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Optional, Union

__all__ = ["NullLogger", "MlflowLogger", "make_logger", "flatten_params", "clean_metrics"]

MAX_PARAM_CHARS = 500          # MLflow's limit for one parameter value is longer; this is safe


def flatten_params(params: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Flattens a nested dictionary into ``{"a.b": "value"}``.

    Args:
        params: Possibly nested dictionary of settings.
        prefix: Text put in front of every key (used for recursion).

    Returns:
        A flat dictionary whose values are all strings (cut to a safe length).
    """
    flat: dict[str, str] = {}
    for key, value in params.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flat.update(flatten_params(value, name))
        else:
            flat[name] = str(value)[:MAX_PARAM_CHARS]
    return flat


def clean_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Keeps only the entries MLflow can store.

    Args:
        metrics: Name -> value.

    Returns:
        The entries whose value is a finite number, as floats.
    """
    clean: dict[str, float] = {}
    for name, value in metrics.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            clean[str(name)] = number
    return clean


class NullLogger:
    """Logger that does nothing; used when tracking is switched off."""

    enabled = False

    def __enter__(self) -> "NullLogger":
        """Returns itself so that ``with`` works."""
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        """Does nothing and never hides an exception (returns False)."""
        return False

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Ignores the parameters."""

    def log_metrics(self, metrics: Mapping[str, Any], step: Optional[int] = None) -> None:
        """Ignores the metrics."""

    def log_artifact(self, path: Union[str, Path]) -> None:
        """Ignores the file."""

    def log_artifacts(self, directory: Union[str, Path]) -> None:
        """Ignores the folder."""

    def set_tags(self, tags: Mapping[str, Any]) -> None:
        """Ignores the tags."""


class MlflowLogger(NullLogger):
    """Logger that writes to MLflow.

    Args:
        experiment: Experiment name (created if missing).
        run_name: Name shown for this run.
        tracking_uri: Where MLflow stores runs, e.g. ``sqlite:///C:/.../mlflow.db``.
            (Recent MLflow versions refuse the old plain-folder store, so use a
            SQLite file.) ``None`` keeps MLflow's default.
        artifact_root: Folder URI where uploaded files go when the experiment
            is created (``None``: MLflow's default ``mlartifacts`` next to the
            current directory).

    Raises:
        ImportError: If MLflow is not installed.
    """

    enabled = True

    def __init__(self, experiment: str, run_name: Optional[str] = None,
                 tracking_uri: Optional[str] = None,
                 artifact_root: Optional[str] = None) -> None:
        """Connects to MLflow and selects (or creates) the experiment.

        Args:
            experiment: Experiment name.
            run_name: Name shown for this run.
            tracking_uri: Where MLflow stores runs (a SQLite URI).
            artifact_root: Folder URI for uploaded files.

        Raises:
            ImportError: If MLflow is not installed.
        """
        try:
            import mlflow
        except ImportError as exc:
            raise ImportError(
                "MLflow logging is switched on but the 'mlflow' package is not "
                "installed. Run:  pip install mlflow   (or run without --mlflow)."
            ) from exc
        self._mlflow = mlflow
        self.run_name = run_name
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        if artifact_root and mlflow.MlflowClient().get_experiment_by_name(experiment) is None:
            mlflow.create_experiment(experiment, artifact_location=artifact_root)
        mlflow.set_experiment(experiment)
        self._logged_params: dict[str, str] = {}

    def __enter__(self) -> "MlflowLogger":
        """Starts an MLflow run."""
        self._mlflow.start_run(run_name=self.run_name)
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        """Ends the run, marked FAILED if an exception is passing through."""
        self._mlflow.end_run(status="FAILED" if exc_type is not None else "FINISHED")
        return False

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Logs settings; a key that was already logged keeps its first value."""
        new = {k: v for k, v in flatten_params(params).items() if k not in self._logged_params}
        self._logged_params.update(new)
        if new:
            self._mlflow.log_params(new)

    def log_metrics(self, metrics: Mapping[str, Any], step: Optional[int] = None) -> None:
        """Logs the finite numeric entries of ``metrics``."""
        clean = clean_metrics(metrics)
        if clean:
            self._mlflow.log_metrics(clean, step=step)

    def log_artifact(self, path: Union[str, Path]) -> None:
        """Uploads one file to the run."""
        self._mlflow.log_artifact(str(path))

    def log_artifacts(self, directory: Union[str, Path]) -> None:
        """Uploads every file of a folder (not the ``.keras`` checkpoints)."""
        folder = Path(directory)
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix not in (".keras", ".h5", ".npz"):
                relative = path.parent.relative_to(folder)
                self._mlflow.log_artifact(str(path), None if str(relative) == "." else str(relative))

    def set_tags(self, tags: Mapping[str, Any]) -> None:
        """Attaches free-text tags to the run."""
        self._mlflow.set_tags({str(k): str(v) for k, v in tags.items()})


def make_logger(settings: Mapping[str, Any], run_name: Optional[str] = None,
                enabled: Optional[bool] = None) -> NullLogger:
    """Builds the right logger from ``config.MLFLOW``.

    Args:
        settings: The ``MLFLOW`` dictionary of ``config.py`` (keys ``enabled``,
            ``experiment``, ``tracking_uri``, ``artifact_root``).
        run_name: Name for this run.
        enabled: Overrides ``settings["enabled"]`` when not None (the
            ``--mlflow`` command-line flag).

    Returns:
        A ``MlflowLogger`` if tracking is on, otherwise a ``NullLogger``.

    Raises:
        ImportError: If tracking is on and MLflow is not installed.
    """
    on = settings.get("enabled", False) if enabled is None else enabled
    if not on:
        return NullLogger()
    return MlflowLogger(settings["experiment"], run_name, settings.get("tracking_uri"),
                        settings.get("artifact_root"))
