"""Builds ``master_table.csv``: one row per recording of the PhysioNet/CinC 2016 training data.

Run as a script (``python ml/src/data/data_loader.py``). It reads every ``training-*`` folder under
the data path, joins ``REFERENCE-SQI`` (label and signal-quality flag) with the ``.wav`` files
(sample rate, number of samples, duration), looks for the hand-corrected annotation of each
recording, marks database ``b`` as ``holdout`` and the others as ``dev``, and writes the table
to ``config.OUT_CSV_FILE``. Every later step finds recordings through this table.
"""
from pathlib import Path
import pandas as pd
import soundfile as sf
import sys

# Resolves to .../ml/src so `import config` works when running this file directly
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
import config as cfg

path = Path(cfg.DATA_PATH)
rel_path = path.parent

dfs = []

rec_id = []
sub_db = []
label = []
wav_path = []
sample_rate = []
n_samples = []
duration_sec = []

sqi_flag = []
annotation_path = []
has_annotation = []
if path.exists():
    for folder in path.iterdir():
            for csv_file in folder.glob("REFERENCE-SQI*"):
                dfs.append(
                    pd.read_csv(
                        csv_file,
                        header=None,
                        names=["recording_id", "label", "sqi_flag"],
                    )
                )
            for file in folder.glob("*.wav"):
                rec_id.append(file.name.removesuffix(".wav"))
                sub_db.append(file.name[0])
                wav_path.append(file.relative_to(rel_path).as_posix())
                audio_file = sf.info(file)
                sample_rate.append(audio_file.samplerate)
                n_samples.append(audio_file.frames)
                duration_sec.append(audio_file.duration)

else:
    print("Path doesn't exist")


df = pd.DataFrame(
    {
        "recording_id": rec_id,
        "sub_db": sub_db,
        "wav_path": wav_path,
        "sample_rate": sample_rate,
        "n_samples": n_samples,
        "duration_sec": duration_sec,
    }
)

concated_dfs = pd.concat(dfs, ignore_index=True)
df = pd.merge(df, concated_dfs, "left", "recording_id")


annot_path = path / "annotations" / "hand_corrected"
for i in range(df.shape[0]):
    if Path(
        annot_path
        / f'training-{df["recording_id"][i][0]}_StateAns'
        / f'{df["recording_id"][i]}_StateAns.mat'
    ).exists():
        annotation_path.append(
            Path(
                annot_path
                / f'training-{df["recording_id"][i][0]}_StateAns'
                / f'{df["recording_id"][i]}_StateAns.mat'
            ).relative_to(rel_path).as_posix()
        )
        has_annotation.append(1)
    else:
        annotation_path.append(pd.NA)
        has_annotation.append(0)

df['annotation_path'] = annotation_path
df['has_annotation'] = has_annotation

df["split"] = df["sub_db"].map(lambda d: "holdout" if d == "b" else "dev")

df.to_csv(cfg.OUT_CSV_FILE, index=False)
