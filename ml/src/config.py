"""Central configuration: every path and dataset setting lives here.

Rules for the whole project:
  * No other file builds a path or hard-codes a dataset detail (sample rate,
    database letters, label coding, annotation format). They read it from here.
  * Paths are derived from THIS file's location, never from the folder you
    happen to run a command in, so the repo works on any computer.
  * Slashes in stored paths do not matter: resolve_path() accepts both.

Machine-specific settings (set once per computer, no code edits needed):
    SOLOSCOPY_DATA_DIR    folder holding the raw dataset(s)   default: ml/data
    SOLOSCOPY_OUTPUT_DIR  folder for results                  default: ml/outputs
    SOLOSCOPY_DATASET     which dataset is active             default: physionet2016
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- locations
ML_DIR = Path(__file__).resolve().parents[1]      # .../ml
PROJECT_ROOT = ML_DIR.parent                      # the repository root
SRC_DIR = ML_DIR / "src"

DATA_DIR = Path(os.environ.get("SOLOSCOPY_DATA_DIR", ML_DIR / "data")).expanduser().resolve()
OUTPUT_ROOT = Path(os.environ.get("SOLOSCOPY_OUTPUT_DIR", ML_DIR / "outputs")).expanduser().resolve()

# ----------------------------------------------------------------- datasets
# One entry per dataset. To add a dataset, add an entry here (and, if its
# annotation files have a new format, register a loader in data/segmentation.py).
DATASETS = {
    "physionet2016": {
        # Annotation files: MATLAB .mat, one row per state START sample.
        "annotation_format": "physionet2016_mat",
        "annotation_sr": 2000,          # annotation indices are samples at this rate
        "annotation_index_base": 1,     # MATLAB counts from 1 (verify with the overlay plot)
        "label_map": {-1: 0, 1: 1},     # raw label -> 0 normal / 1 abnormal
    },
    "physionet2022": {
        # UNVERIFIED (written from memory): .tsv files with columns
        # start_seconds, end_seconds, label (1=S1, 2=systole, 3=S2, 4=diastole, 0=none).
        "annotation_format": "tsv_seconds",
        "annotation_sr": None,          # times are already in seconds
        "annotation_index_base": 0,
        "label_map": {},                # fill in when the 2022 labels are chosen
    },
}

DATASET = os.environ.get("SOLOSCOPY_DATASET", "physionet2016")
if DATASET not in DATASETS:
    raise KeyError(f"Unknown dataset {DATASET!r}. Known: {list(DATASETS)}")
DATASET_CONFIG = DATASETS[DATASET]

# Per-dataset results folder, so one dataset never overwrites another.
OUTPUT_DIR = OUTPUT_ROOT / DATASET
OUT_CSV_FILE = OUTPUT_DIR / "master_table.csv"

# Names kept for older scripts (data_loader.py uses DATA_PATH).
DATA_PATH = DATA_DIR

# ------------------------------------------------------------ preprocessing
TARGET_SR = 1000                # every recording is resampled to this rate (Hz)
BANDPASS_HZ = (25.0, 400.0)
NORMALIZATION = "iqr"           # "iqr", "zscore" or None


# ------------------------------------------------------------------ helpers
def resolve_path(path):
    """Turn a path stored in a table into a real file path on THIS computer.

    Accepts forward or back slashes, absolute paths, and paths stored
    relative to either the ml/ folder (older tables, e.g. 'data/training-a/x.wav')
    or the data folder (e.g. 'training-a/x.wav'). Raises a clear error that
    lists every place it looked.
    """
    text = str(path).replace("\\", "/")
    p = Path(text)
    if p.is_absolute() and p.exists():
        return p
    rel = text[2:] if text.startswith("./") else text
    candidates = [ML_DIR / rel, DATA_DIR / rel]
    if rel.startswith("data/"):
        candidates.append(DATA_DIR / rel[len("data/"):])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    tried = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not find {path!r}. Looked in:\n  {tried}\n"
        f"If your dataset is somewhere else, set the SOLOSCOPY_DATA_DIR "
        f"environment variable to that folder."
    )


def output_path(*parts):
    """Path inside this dataset's output folder; its parent folder is created."""
    p = OUTPUT_DIR.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# =====================================================================
# Settings for training, tracking, segmentation and deployment
# =====================================================================

# ----------------------------------------------------------------- training
# Everything the training pipeline (pipeline/training_pipeline.py) and
# run_train.py need. Change a value here, never inside those files.
TRAINING = {
    # --- data -----------------------------------------------------------
    "features_file": "features_124.csv",      # made by build_features_table.py
    "cnn_cycles_file": "cnn_cycles.npz",      # made by data/cnn_data.py
    "development_groups": ("a", "c", "d", "e", "f"),   # leave-one-database-out rotates over these
    "holdout_group": "b",                     # touched ONCE, at the very end
    "exclude_unsure": False,    # True: drop recordings with sqi_flag == 0.
                                # Potes does not say; they trained on all 3,240 labelled
                                # recordings, so the default keeps the unsure ones.
    "min_class_count": 10,      # a database with fewer recordings of a class is flagged unreliable

    # --- AdaBoost-abstain branch ---------------------------------------
    "adaboost": {
        "n_estimators": 100,    # Potes tuned this but do not report the value; 100 = released code
        "tol": None,            # None = always run n_estimators rounds
        "eps": 1e-10,
        "probability_scale": 1.0,
    },
    # Threshold applied to the AdaBoost probability in the LODO table.
    #   0.5          = sign(H(x)), the plain AdaBoost rule (no tuning at all)
    #   "inner_lodo" = tuned inside every fold on its training databases only (slow, most honest)
    "adaboost_threshold": 0.5,
    # Threshold used on the holdout for an AdaBoost-only result.
    #   "oof" = best (Se+Sp)/2 on the out-of-fold LODO scores (development data only)
    #   or a number, e.g. 0.4
    "final_threshold": "oof",
    "balance_groups": True,     # every database gets equal weight when tuning thresholds

    # --- options against the "database shortcut" ---------------------------
    # "none": every recording weighs the same in training.
    # "equal_database": every database gets the same total weight in training.
    # KEEP "none": the model in ml/artifacts/heart_adaboost and the one-time test on
    # database b (2026-12-04, run AUTO) were trained with "none". Changing this and
    # re-exporting would deploy a model that was never tested on b (b cannot be used
    # again). In development "equal_database" was not better (diagnose report).
    "adaboost_weighting": "none",
    "train_exclude_groups": (),      # databases left out of AdaBoost training, e.g. ("e",)
    "within_db": {"n_folds": 5, "seed": 0},   # random split inside databases (Potes-style, leaky)
    "diagnose_exclude_group": "e",   # database dropped in variant 3 of the diagnose stage

    # --- CNN branch (trained in Colab, see notebooks/colab_cnn_lodo.py) --
    "cnn": {
        "val_fraction": 0.15,   # share of TRAINING RECORDINGS used for early stopping
        "split_seed": 0,
        "aggregation": "mean",  # cycle probabilities -> recording score: mean/median/max/fraction
        "cycle_threshold": 0.5, # only used by aggregation="fraction"
        "scores_file": "cnn_cycle_scores.csv",   # Colab output, goes in <run folder>/cnn/
        # Passed to potes_cnn.train_model in Colab (names must match its signature):
        "train": {
            "weighting": "class",
            "learning_rate": 7e-4,
            "batch_size": 1024,
            "max_epochs": 200,
            "patience": 15,
            "l2": 1e-3,
            "seed": 0,
        },
    },

    # --- Ensemble (the OR rule) -----------------------------------------
    "ensemble": {
        "grid_step": 0.005,     # both thresholds are searched on a 0..1 grid of this step
    },

    # Which model's holdout result is THE final result of the project.
    # Decide it now, before looking at b: "ensemble" (Potes) or "adaboost".
    "final_model": "ensemble",
}

# ------------------------------------------------------------------- mlflow
# Optional experiment tracking. Off by default. Switch on per run with
# `--mlflow` or permanently with enabled=True. Needs: pip install mlflow
MLFLOW = {
    "enabled": False,
    "experiment": "soloscopy-potes2016",
    # A local SQLite file (recent MLflow versions no longer accept a plain folder).
    "tracking_uri": "sqlite:///" + (OUTPUT_ROOT / "mlflow.db").as_posix(),
    "artifact_root": (OUTPUT_ROOT / "mlartifacts").as_uri(),
}
# View results (from the repo root, venv active):
#   mlflow ui --backend-store-uri sqlite:///<path to ml/outputs/mlflow.db>


# ------------------------------------------------------------- segmentation
# Automatic segmentation (data/segmentation_auto.py) and its evaluation
# (run_segmentation_eval.py).
SEGMENTATION = {
    "springer_dir": "data/annotations/springer_alg",
    "springer_pattern": "{springer_dir}/training-{db}-Aut/{id}_StateAns0.mat",
    "tolerance_s": 0.1,        # an S1/S2 start within this of the reference counts as found
    "per_db": 40,              # random recordings per database in a default evaluation run
    "seed": 0,
    "eval_name": "segmentation_eval",    # results folder inside the dataset's outputs folder
    "auto": {},                # overrides of data.segmentation_auto.AUTO_SETTINGS, e.g. {"edge_fraction": 0.3}
}


# ------------------------------------------------------------------- deploy
# The deployable model and its quality rules (export/model_bundle.py, predict.py).
DEPLOY = {
    "bundle_name": "heart_adaboost",   # folder inside ml/artifacts/
    "min_duration_s": 5.0,             # shorter recordings are called "unsure" (Challenge minimum is ~5 s)
    "unsure_margin": 0.0,              # scores within this of the threshold are "unsure" (0 = off)
    # Where the decision threshold comes from:
    #   "within_db": best (Se+Sp)/2 in a random split inside the databases (sensible operating point)
    #   "lodo_oof":  best on the leave-one-database-out scores (shortcut-driven; can be useless)
    "threshold_source": "within_db",
}
