"""Diagnostic: is the AdaBoost LODO result caused by a database shortcut?

Run from the repo root:  python ml/notebooks/db_shortcut_check.py RUN_FOLDER_NAME
Reads only development databases (never b). Writes nothing.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

root = Path("ml/outputs/physionet2016")
run = root / "runs" / sys.argv[1]
META = ["recording_id", "sub_db", "label", "sqi_flag", "n_cycles"]
feat = pd.read_csv(root / "features_124.csv", dtype={"recording_id": str, "sub_db": str})
feat = feat[feat["sub_db"] != "b"].reset_index(drop=True)
cols = [c for c in feat.columns if c not in META]
X = feat[cols].to_numpy(float)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
model = HistGradientBoostingClassifier(max_iter=100)

print("1) LODO predictions vs reality (a shortcut shows as predicted rate far from true rate)")
oof = pd.read_csv(run / "adaboost_lodo_oof.csv", dtype={"recording_id": str})
t = oof.groupby("held_out").agg(true_abnormal=("y", "mean"),
                                predicted_abnormal=("prediction", "mean"),
                                mean_score=("score", "mean"))
print(t.round(3).to_string())

print("\n2) Can the features tell the DATABASE apart? (accuracy vs always-guess-biggest)")
pred = cross_val_predict(model, X, feat["sub_db"], cv=cv)
print(f"   database accuracy {np.mean(pred == feat['sub_db']):.3f} | "
      f"majority baseline {feat['sub_db'].value_counts(normalize=True).iloc[0]:.3f}")

print("\n3) Within each database, random 5-fold (Potes-style): do features carry label signal?")
for g, part in feat.groupby("sub_db"):
    y = part["label"].to_numpy()
    if min(y.sum(), len(y) - y.sum()) < 5:
        print(f"   {g}: too few of one class"); continue
    k = min(5, int(min(y.sum(), len(y) - y.sum())))
    p = cross_val_predict(model, part[cols].to_numpy(float), y,
                          cv=StratifiedKFold(k, shuffle=True, random_state=0),
                          method="predict_proba")[:, 1]
    print(f"   {g}: AUC {roc_auc_score(y, p):.3f}  (n={len(y)})")
