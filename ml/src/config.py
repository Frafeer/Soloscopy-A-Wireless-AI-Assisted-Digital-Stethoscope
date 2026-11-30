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
