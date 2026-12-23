# Colab script: convert the trained Potes CNN to TFLite and check it against Keras.
#
# Why Colab: converting needs full TensorFlow, which does not install on newer Python
# versions on Windows. Paste each "# %%" block into its own Colab cell, top to bottom.
# IMPORTANT: use a FRESH runtime (Runtime > Disconnect and delete runtime). Keras picks its
# backend (jax or tensorflow) once per session, and the conversion needs "tensorflow".
#
# Before: put the trained model (a .keras file, for example the final fold) and
# cnn_cycles.npz in your Drive folder. After: download potes_cnn.tflite and
# potes_cnn.tflite.json into ml/artifacts/ of the repo.

# %% 1. Settings
DRIVE_DIR = "/content/drive/MyDrive/Soloscopy"
KERAS_FILE = "RUN/folds/final.keras"          # relative to DRIVE_DIR
THR_CNN = None                                 # e.g. 0.45 from the ensemble stage, or None
REPO_URL = "https://github.com/Frafeer/Soloscopy-A-Wireless-AI-Assisted-Digital-Stethoscope.git"

# %% 2. Environment (backend BEFORE anything imports keras)
import os
os.environ["KERAS_BACKEND"] = "tensorflow"
from google.colab import drive
drive.mount("/content/drive")
if not os.path.exists("/content/repo"):
    !git clone {REPO_URL} /content/repo
!pip install -q tensorflow ai-edge-litert librosa soundfile

# %% 3. Convert and check
import sys
sys.path.insert(0, "/content/repo/ml/src")
import json
from pathlib import Path
from dataclasses import asdict
from export import tflite_exporter as te

x = te.sample_cycles(Path(DRIVE_DIR) / "cnn_cycles.npz", n=300)     # real cycles
extra = {"cycle_samples": 2500, "sampling_rate_hz": 1000, "aggregation": "mean"}
try:
    from data.cnn_data import BANDS_HZ, MAX_CYCLE_SECONDS, NUMTAPS
    extra.update({"bands_hz": BANDS_HZ, "fir_numtaps": NUMTAPS, "max_cycle_seconds": MAX_CYCLE_SECONDS})
except ImportError:
    pass
if THR_CNN is not None:
    extra["thr_cnn"] = THR_CNN
out = Path(DRIVE_DIR) / "potes_cnn.tflite"
report = te.export_and_check(Path(DRIVE_DIR) / KERAS_FILE, out, x, "none", description=extra)
print(json.dumps(asdict(report), indent=2))
assert report.passed, "TFLite differs from Keras: do not use this file"
