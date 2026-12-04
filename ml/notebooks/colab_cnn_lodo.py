# Colab script: train the Potes CNN folds of one run and write cnn_cycle_scores.csv
#
# Use: in Colab make a new notebook and paste each "# %%" block into its own cell,
# top to bottom. (Or upload this file and run it with `%run colab_cnn_lodo.py`.)
#
# Before you start (on your PC):
#   python ml/src/run_train.py --stage cnn-plan --run-name RUN
# then upload  ml/outputs/physionet2016/runs/RUN/cnn_fold_plan.json  and
# cnn_cycles.npz to your Google Drive folder  MyDrive/Soloscopy/  .
#
# When it finishes, download MyDrive/Soloscopy/RUN/cnn_cycle_scores.csv and put it in
#   ml/outputs/physionet2016/runs/RUN/cnn/cnn_cycle_scores.csv
# then run:  python ml/src/run_train.py --stage ensemble --run-name RUN

# %% 1. Settings -- the only cell you edit
RUN_NAME = "RUN"                                   # same name as on your PC
DRIVE_DIR = "/content/drive/MyDrive/Soloscopy"     # where you uploaded the two files
REPO_URL = "https://github.com/Frafeer/Soloscopy-A-Wireless-AI-Assisted-Digital-Stethoscope.git"

# %% 2. Environment (Keras must pick the backend BEFORE it is imported)
import os
os.environ["KERAS_BACKEND"] = "jax"

from google.colab import drive
drive.mount("/content/drive")

if not os.path.exists("/content/repo"):
    !git clone {REPO_URL} /content/repo
%cd /content/repo
!git pull -q
!pip install -q -e ml

# %% 3. Load the plan, the cycles and the model code
import json
import numpy as np
from pathlib import Path

import importlib.util, sys

SRC = "/content/repo/ml/src"
if SRC not in sys.path:
    sys.path.insert(0, SRC)

def load_module(name, relative_path):
    """Loads a repo file by path (as in your earlier notebook; avoids name clashes)."""
    spec = importlib.util.spec_from_file_location(name, f"{SRC}/{relative_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

potes_cnn = load_module("potes_cnn", "models/potes_cnn.py")
hooks = load_module("cnn_colab_hooks", "pipeline/cnn_colab_hooks.py")
train_model, predict_cycles = potes_cnn.train_model, potes_cnn.predict_cycles
run_cnn_fold, save_cycle_scores = hooks.run_cnn_fold, hooks.save_cycle_scores

work = Path(DRIVE_DIR) / RUN_NAME
(work / "folds").mkdir(parents=True, exist_ok=True)
plan = json.loads((Path(DRIVE_DIR) / "cnn_fold_plan.json").read_text())
data = np.load(Path(DRIVE_DIR) / "cnn_cycles.npz", allow_pickle=False)
x, y, recording_id = data["x"], data["y"], data["recording_id"].astype(str)
print(f"{len(x)} cycles, {len(set(recording_id))} recordings, folds: "
      f"{[f['name'] for f in plan['folds']]}")
print("training settings from the plan:", plan["train_kwargs"])

# %% 4. Train every fold. Safe to re-run: finished folds are skipped.
import pandas as pd

infos = []
for fold in plan["folds"]:
    part_file = work / "folds" / f"{fold['name']}.csv"
    info_file = work / "folds" / f"{fold['name']}.json"
    if part_file.exists() and info_file.exists():
        print(f"{fold['name']}: already done, skipping")
        infos.append(json.loads(info_file.read_text()))
        continue
    print(f"=== {fold['name']}: train on {fold['train_groups']}, test on {fold['held_out']} ===")
    scores, info = run_cnn_fold(
        fold, x, y, recording_id, train_model, predict_cycles, plan["train_kwargs"],
        checkpoint_path=work / "folds" / f"{fold['name']}.keras")
    scores.to_csv(part_file, index=False)           # saved to Drive right away
    info_file.write_text(json.dumps(info))
    infos.append(info)
    print(info)

# %% 5. Combine and save the file the pipeline reads
parts = [pd.read_csv(work / "folds" / f"{f['name']}.csv", dtype={"recording_id": str})
         for f in plan["folds"]]
table = save_cycle_scores(parts, work / plan["scores_file"])
print(f"Saved {len(table)} cycle scores to {work / plan['scores_file']}")
print(pd.DataFrame(infos)[["fold", "epochs_run", "best_val_loss", "test_recording_auc"]])
# test_recording_auc is the quick sanity check: ~0.5 means the CNN learned nothing that
# carries over to an unseen database. The real evaluation is run_train.py --stage ensemble.
