"""Command-line entry point for training and evaluation.

Run from the repository root with the venv active. One run = one folder
``ml/outputs/<dataset>/runs/<run name>/`` holding every result of that run.

Typical order (each line is one stage)::

    1. python ml/src/run_train.py --stage adaboost
         leave-one-database-out for AdaBoost-abstain; prints the run name
    2. python ml/src/run_train.py --stage cnn-plan --run-name RUN
         writes RUN/cnn_fold_plan.json for Colab
         (Colab trains the CNN folds and writes cnn_cycle_scores.csv;
          copy it to RUN/cnn/)
    3. python ml/src/run_train.py --stage ensemble --run-name RUN
         OR rule on the out-of-fold scores
    4. python ml/src/run_train.py --stage cnn-plan --run-name RUN --with-final
         ONLY when everything else is frozen; adds the fold that trains on all
         development databases (Colab then also scores the holdout database)
    5. python ml/src/run_train.py --stage holdout --run-name RUN --confirm-final
         the one and only test on database b
         (AdaBoost only, as deployed:  --model adaboost --features-file features_124_auto.csv)

Extra, any time after step 1 (never touches database b)::

    python ml/src/run_train.py --stage diagnose --run-name RUN
         compares leave-one-database-out with a random split inside the
         databases, with/without equal database weights; writes
         diagnose_report.txt

Deployable model (for the app)::

    python ml/src/run_train.py --stage adaboost --features-file features_124_auto.csv
    python ml/src/run_train.py --stage export-model --run-name RUN \
           --features-file features_124_auto.csv --golden-wav some.wav
         trains on the development databases with the AUTO-segmented features and
         writes ml/artifacts/<bundle_name>/ (model.json, bundle.json, golden/)
         (--threshold within_db|lodo_oof|NUMBER chooses the decision threshold)

Options:
    --features-file NAME      use another feature table in the outputs folder
                              (default: config TRAINING["features_file"])
    --include-holdout         export-model only: also train on the holdout
                              database (allowed only after the holdout test
                              was done, i.e. the lock file exists)
    --golden-wav FILE         export-model only: store this recording and its
                              expected answer in the bundle
    --mlflow / --no-mlflow    switch MLflow tracking on or off for this run
                              (default: config.MLFLOW["enabled"])
    --quiet                   no per-fold progress lines

Exit codes: 0 success, 2 bad input (message says what to fix), 3 the holdout was
already used (see the lock file).
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import config as cfg
from evaluation.model_evaluator import HoldoutAlreadyUsed
from pipeline import training_pipeline as tp
from tracking.mlflow_logger import make_logger

STAGES = ("adaboost", "diagnose", "cnn-plan", "ensemble", "holdout", "export-model")


def lock_file() -> Path:
    """Path of the holdout lock file (one per dataset, shared by all runs).

    Returns:
        ``<outputs>/<dataset>/holdout_lock.json``.
    """
    return cfg.output_path("holdout_lock.json")


def run_folder(name: str) -> Path:
    """Path of a run folder.

    Args:
        name: Run name.

    Returns:
        ``<outputs>/<dataset>/runs/<name>`` (not created).
    """
    return cfg.OUTPUT_DIR / "runs" / name


def new_run_name() -> str:
    """Makes a run name from the current time, e.g. ``run_20261203_141500``."""
    return datetime.now().strftime("run_%Y%m%d_%H%M%S")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parses command-line arguments.

    Args:
        argv: Argument list; ``sys.argv[1:]`` if None.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Train and evaluate the Potes pipeline.")
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--run-name", help="run folder name (stage 'adaboost' makes one if omitted)")
    parser.add_argument("--with-final", action="store_true",
                        help="cnn-plan: add the fold that trains on all development "
                             "databases and scores the holdout")
    parser.add_argument("--confirm-final", action="store_true",
                        help="holdout: required; confirms you want to use up the one test")
    parser.add_argument("--model", choices=tp.FINAL_MODELS,
                        help="holdout: primary model (default: config final_model)")
    parser.add_argument("--features-file", help="feature table name (default: from config)")
    parser.add_argument("--threshold", help="export-model and holdout --model adaboost: "
                                            "'within_db', 'lodo_oof' or a number "
                                            "(default: config DEPLOY threshold_source)")
    parser.add_argument("--include-holdout", action="store_true",
                        help="export-model: also train on the holdout database (needs the lock file)")
    parser.add_argument("--golden-wav", help="export-model: recording for the golden test files")
    parser.add_argument("--mlflow", dest="mlflow", action="store_true", default=None)
    parser.add_argument("--no-mlflow", dest="mlflow", action="store_false")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def features_name(args: argparse.Namespace) -> str:
    """Name of the feature table in use (``--features-file`` or the config default)."""
    return args.features_file or cfg.TRAINING["features_file"]


def load_data(args: Optional[argparse.Namespace] = None) -> tp.FeatureData:
    """Loads the feature table named in the config (or by ``--features-file``).

    Args:
        args: Parsed arguments (None: use the config default).

    Returns:
        The ``FeatureData`` for the configured databases.
    """
    from data.features import FEATURE_NAMES   # imported here: pulls in librosa

    t = cfg.TRAINING
    name = features_name(args) if args is not None else t["features_file"]
    return tp.load_feature_table(
        cfg.output_path(name), t["development_groups"], t["holdout_group"],
        feature_names=FEATURE_NAMES, exclude_unsure=bool(t["exclude_unsure"]))


def stage_adaboost(args: argparse.Namespace, run_name: str) -> int:
    """Runs stage 1 (AdaBoost leave-one-database-out)."""
    data = load_data(args)
    print(f"{data.summary()['n_recordings']} recordings, {len(data.feature_names)} features, "
          f"run '{run_name}'")
    with make_logger(cfg.MLFLOW, run_name, args.mlflow) as logger:
        out = tp.run_adaboost_stage(data, cfg.TRAINING, run_folder(run_name), logger,
                                    verbose=not args.quiet)
        logger.log_artifacts(run_folder(run_name))
    settings_path = run_folder(run_name) / "run_settings.json"
    saved = tp.read_json(settings_path)
    saved["features_file"] = features_name(args)
    tp.write_json(settings_path, saved)
    print("\n" + out["report"])
    print(f"\nResults in {run_folder(run_name)}")
    print("Next: python ml/src/run_train.py --stage cnn-plan --run-name " + run_name)
    return 0


def stage_diagnose(args: argparse.Namespace, run_name: str) -> int:
    """Runs the diagnosis (variants of the AdaBoost evaluation)."""
    data = load_data(args)
    with make_logger(cfg.MLFLOW, run_name, args.mlflow) as logger:
        out = tp.run_diagnose_stage(data, cfg.TRAINING, run_folder(run_name), logger,
                                    verbose=False)
        logger.log_artifacts(run_folder(run_name))
    print(out["report"])
    print(f"\nResults in {run_folder(run_name)}")
    return 0


def stage_cnn_plan(args: argparse.Namespace, run_name: str) -> int:
    """Runs stage 2 (write the CNN fold plan for Colab)."""
    t = cfg.TRAINING
    recordings = tp.cnn_recordings_from_npz(cfg.output_path(t["cnn_cycles_file"]))
    plan = tp.make_cnn_fold_plan(recordings, t, include_final=args.with_final)
    path = run_folder(run_name) / tp.CNN_PLAN
    tp.save_cnn_fold_plan(plan, path)
    print(f"Wrote {path}")
    for fold in plan["folds"]:
        print(f"  {fold['name']:9s} train {len(fold['train_ids']):5d}  validation "
              f"{len(fold['val_ids']):4d}  test {len(fold['test_ids']):5d} recordings")
    print("\nIn Colab: upload this file and cnn_cycles.npz, run notebooks/colab_cnn_lodo.py, "
          f"then copy cnn_cycle_scores.csv into {run_folder(run_name) / 'cnn'}")
    if args.with_final:
        print("The 'final' fold scores the holdout database. Use it once the LODO work is done.")
    return 0


def read_cnn(run_name: str, folds: Optional[list[str]] = None):
    """Reads the plan and the recording-level CNN scores of a run.

    Args:
        run_name: The run.
        folds: Fold names to read (default: all LODO folds).

    Returns:
        DataFrame from ``training_pipeline.load_cnn_scores``.
    """
    plan = tp.read_json(run_folder(run_name) / tp.CNN_PLAN)
    path = run_folder(run_name) / "cnn" / cfg.TRAINING["cnn"]["scores_file"]
    return tp.load_cnn_scores(path, plan, cfg.TRAINING, folds)


def stage_ensemble(args: argparse.Namespace, run_name: str) -> int:
    """Runs stage 3 (ensemble leave-one-database-out)."""
    import pandas as pd

    folder = run_folder(run_name)
    abn_oof = pd.read_csv(folder / tp.ADABOOST_OOF, dtype={"recording_id": str})
    cnn_scores = read_cnn(run_name)
    with make_logger(cfg.MLFLOW, run_name, args.mlflow) as logger:
        result = tp.run_ensemble_stage(abn_oof, cnn_scores, cfg.TRAINING, folder, logger)
        logger.log_artifacts(folder)
    print(result.report())
    print(f"\nResults in {folder}")
    return 0


def stage_holdout(args: argparse.Namespace, run_name: str) -> int:
    """Runs stage 5 (the single holdout look)."""
    if not args.confirm_final:
        print("The holdout database can be scored only once. If the settings are final, "
              "run again with --confirm-final.")
        return 2
    model = args.model or cfg.TRAINING["final_model"]
    data = load_data(args)
    cnn_holdout = read_cnn(run_name, ["final"]) if model == "ensemble" else None
    adaboost_threshold = None
    if model == "adaboost":                  # same threshold rule as the deployed model
        source = str(args.threshold or cfg.DEPLOY["threshold_source"])
        try:
            adaboost_threshold = resolve_threshold(source, data, run_folder(run_name))
        except ValueError as exc:
            print(f"Cannot continue: {exc}")
            return 2
        print(f"AdaBoost threshold {adaboost_threshold:.4f} (source: {source}, development data only)")
    with make_logger(cfg.MLFLOW, run_name, args.mlflow) as logger:
        out = tp.run_holdout_stage(data, cfg.TRAINING, run_folder(run_name), lock_file(),
                                   model, cnn_holdout, logger,
                                   adaboost_threshold=adaboost_threshold)
        logger.log_artifacts(run_folder(run_name))
    print(out["report"])
    print(f"\nResults in {run_folder(run_name)}; lock file {lock_file()}")
    return 0


def resolve_threshold(source: str, data: tp.FeatureData, folder: Path) -> float:
    """Turns a threshold choice into a number, using development data only.

    Args:
        source: ``"within_db"`` (random split inside the databases),
            ``"lodo_oof"`` (the run's leave-one-database-out threshold) or a number.
        data: The feature table.
        folder: Run folder (for ``lodo_oof``).

    Returns:
        The threshold, in [0, 1].

    Raises:
        ValueError: If the choice is not understood or the number is outside [0, 1].
    """
    if source == "lodo_oof":
        value = float(tp.read_json(folder / tp.ADABOOST_FINAL)["threshold"])
    elif source == "within_db":
        value = tp.threshold_from_within_database(data, cfg.TRAINING)
    else:
        try:
            value = float(source)
        except ValueError as exc:
            raise ValueError(f"threshold must be 'within_db', 'lodo_oof' or a number, "
                             f"not {source!r}") from exc
    if not 0.0 <= value <= 1.0:
        raise ValueError("the threshold must be between 0 and 1")
    return value


def stage_export_model(args: argparse.Namespace, run_name: str) -> int:
    """Trains the deployable AdaBoost model and writes the bundle for the app.

    The threshold comes from the run's AdaBoost stage (run it first with the
    same ``--features-file``); the model is trained on the development databases
    (plus the holdout database with ``--include-holdout``, allowed only after
    the holdout test).
    """
    import numpy as np
    from data.segmentation_auto import AUTO_SETTINGS
    from export.model_bundle import load_bundle, save_bundle
    from pipeline.build_auto_features import SEGMENTER_VERSION, auto_settings
    from pipeline.build_features_table import MIN_CYCLES, PREPROCESS_VERSION
    from predict import check_golden, write_golden

    folder = run_folder(run_name)
    saved = tp.read_json(folder / "run_settings.json")
    if saved.get("features_file", cfg.TRAINING["features_file"]) != features_name(args):
        print(f"Run '{run_name}' was made with {saved.get('features_file')}, but you chose "
              f"{features_name(args)}. Use the same --features-file for both stages.")
        return 2
    if args.include_holdout and not lock_file().exists():
        print("--include-holdout is allowed only after the holdout test (no lock file yet). "
              "Do the holdout test first, or leave the flag out.")
        return 2
    data = load_data(args)
    source = str(args.threshold or cfg.DEPLOY["threshold_source"])
    try:
        threshold = resolve_threshold(source, data, folder)
    except ValueError as exc:
        print(f"Cannot continue: {exc}")
        return 2
    groups = list(cfg.TRAINING["development_groups"]) + (
        [cfg.TRAINING["holdout_group"]] if args.include_holdout else [])
    rows = np.flatnonzero(np.isin(data.groups, groups))
    model = tp._fit_adaboost(data, cfg.TRAINING, rows)
    per_db = {g: int((data.groups[rows] == g).sum()) for g in groups}
    lodo = tp.read_json(folder / "adaboost_lodo_pooled.json")
    bundle_dir = cfg.ML_DIR / "artifacts" / cfg.DEPLOY["bundle_name"]
    save_bundle(
        bundle_dir, model, data.feature_names, threshold,
        preprocessing={"target_sr": cfg.TARGET_SR, "bandpass_hz": list(cfg.BANDPASS_HZ),
                       "normalization": cfg.NORMALIZATION, "version": PREPROCESS_VERSION},
        segmentation={"method": SEGMENTER_VERSION, "settings": auto_settings()},
        min_cycles=MIN_CYCLES, min_duration_s=float(cfg.DEPLOY["min_duration_s"]),
        unsure_margin=float(cfg.DEPLOY["unsure_margin"]),
        info={"trained_on_databases": per_db, "features_file": features_name(args),
              "run": run_name, "adaboost_weighting": cfg.TRAINING.get("adaboost_weighting", "none"),
              "n_estimators": cfg.TRAINING["adaboost"]["n_estimators"],
              "threshold_source": source,
              "lodo_pooled_oof_auc": lodo.get("roc_auc"),
              "holdout_included": bool(args.include_holdout),
              "warning": "research prototype; accuracy on an unseen recording device is close "
                         "to chance in leave-one-database-out tests; not for diagnosis"})
    loaded = load_bundle(bundle_dir)
    print(f"Bundle written to {bundle_dir}  ({len(model.to_dict()['stumps'])} stumps, "
          f"threshold {threshold:.3f}, trained on {per_db})")
    from export.pickle_export import export_pickle
    pkl = export_pickle(bundle_dir)
    print(f"Pickle written to {pkl}")
    if args.golden_wav:
        golden = write_golden(loaded, args.golden_wav)
        print(f"Golden files in {golden}: {check_golden(load_bundle(bundle_dir))}")
    print("To give the bundle to the app team through git, allow it in .gitignore "
          "(see the note in the instructions).")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Runs the chosen stage.

    Args:
        argv: Argument list; ``sys.argv[1:]`` if None.

    Returns:
        Process exit code (see the module docstring).
    """
    args = parse_args(argv)
    if args.stage != "adaboost" and not args.run_name:
        print("--run-name is required for this stage (the name printed by the adaboost stage).")
        return 2
    run_name = args.run_name or new_run_name()
    if args.stage != "adaboost" and not run_folder(run_name).exists():
        print(f"Run folder {run_folder(run_name)} does not exist.")
        return 2
    try:
        if args.stage == "adaboost":
            return stage_adaboost(args, run_name)
        if args.stage == "export-model":
            return stage_export_model(args, run_name)
        if args.stage == "diagnose":
            return stage_diagnose(args, run_name)
        if args.stage == "cnn-plan":
            return stage_cnn_plan(args, run_name)
        if args.stage == "ensemble":
            return stage_ensemble(args, run_name)
        return stage_holdout(args, run_name)
    except HoldoutAlreadyUsed as exc:
        print(exc)
        return 3
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"Cannot continue: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
