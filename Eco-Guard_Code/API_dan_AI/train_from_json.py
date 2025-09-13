#!/usr/bin/env python3
# train_from_json.py
"""
Train a RandomForest classifier on sensor samples (ph, tds, turbidity).
Default input: /mnt/data/water_500.json

Usage:
  python train_from_json.py              # uses /mnt/data/water_500.json
  python train_from_json.py --input myfile.json
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

# ----------------- helper functions -----------------
def normalize_label(x):
    """Normalize label values to integers:
       1 => good/baik
       0 => bad/buruk
       2 => maybe/unknown
       If x is numeric and in {0,1,2} return as is.
    """
    if pd.isna(x):
        return None
    # numeric
    try:
        xi = int(float(x))
        if xi in (0,1,2):
            return xi
    except Exception:
        pass
    # string
    s = str(x).strip().lower()
    if s in ("good","baik","1","true","yes","ok"):
        return 1
    if s in ("bad","buruk","0","false","no"):
        return 0
    if s in ("maybe","unknown","suspect","2"):
        return 2
    return None

def rule_label(ph, tds, ntu):
    """Rule-based label:
       Good if 6.5 <= ph <= 8.5 and ntu <= 25 and tds <= 600
    """
    try:
        ph = float(ph); tds = float(tds); ntu = float(ntu)
    except Exception:
        return None
    if 6.5 <= ph <= 8.5 and ntu <= 25 and tds <= 600:
        return 1
    return 0

# ----------------- main training pipeline -----------------
def main(args):
    path = args.input
    if not os.path.exists(path):
        raise SystemExit(f"Input file not found: {path}")

    print(f"[{datetime.utcnow().isoformat()}] Loading data from: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # data can be a list of objects or dict
    if isinstance(data, dict):
        # try to detect top-level array under a key
        # else wrap single object into list
        # e.g. {"data": [...]} or single object
        found = False
        for v in data.values():
            if isinstance(v, list) and all(isinstance(i, dict) for i in v):
                data = v
                found = True
                break
        if not found:
            data = [data]

    # convert to DataFrame
    df = pd.DataFrame(data)
    print("Raw columns:", list(df.columns))
    # Keep at least ph, tds, turbidity columns (try common variants)
    col_candidates = {
        "ph": ["ph", "pH", "PH"],
        "tds": ["tds", "TDS"],
        "turbidity": ["turbidity", "ntu", "Turbidity", "NTU", "turb"]
    }

    def find_col(pref_list):
        for p in pref_list:
            if p in df.columns:
                return p
        return None

    c_ph = find_col(col_candidates["ph"])
    c_tds = find_col(col_candidates["tds"])
    c_turb = find_col(col_candidates["turbidity"])

    if not (c_ph and c_tds and c_turb):
        missing = []
        if not c_ph: missing.append("ph")
        if not c_tds: missing.append("tds")
        if not c_turb: missing.append("turbidity/ntu")
        raise SystemExit("Missing required columns in JSON: " + ", ".join(missing))

    # keep only needed columns + optional label
    keep_cols = [c_ph, c_tds, c_turb]
    label_col = None
    for cand in ("label", "Label", "label_raw", "classification"):
        if cand in df.columns:
            label_col = cand
            break
    optional_cols = []
    if label_col:
        optional_cols.append(label_col)
    # also keep device/timestamp if exist
    for cand in ("device", "timestamp", "device_timestamp", "device_timestamp_raw"):
        if cand in df.columns:
            optional_cols.append(cand)
    df2 = df[keep_cols + optional_cols].copy()
    df2 = df2.rename(columns={c_ph: "ph", c_tds: "tds", c_turb: "turbidity"})
    print("Using columns:", list(df2.columns))

    # convert numeric and drop rows with missing essential values
    df2["ph"] = pd.to_numeric(df2["ph"], errors="coerce")
    df2["tds"] = pd.to_numeric(df2["tds"], errors="coerce")
    df2["turbidity"] = pd.to_numeric(df2["turbidity"], errors="coerce")
    before = len(df2)
    df2 = df2.dropna(subset=["ph","tds","turbidity"]).reset_index(drop=True)
    dropped = before - len(df2)
    print(f"Dropped {dropped} rows that lacked ph/tds/turbidity; remaining {len(df2)} rows")

    # Build label
    if label_col:
        print(f"Normalizing existing label column: {label_col}")
        df2["label_norm"] = df2[label_col].apply(normalize_label)
        missing_labels = df2["label_norm"].isna().sum()
        if missing_labels > 0:
            print(f"  Note: {missing_labels} rows had labels that couldn't be normalized and will be filled by rule")
            # fill missing with rule
            df2.loc[df2["label_norm"].isna(), "label_norm"] = df2.loc[df2["label_norm"].isna()].apply(
                lambda r: rule_label(r["ph"], r["tds"], r["turbidity"]), axis=1
            )
    else:
        print("No label column found — creating rule-based labels from your rule.")
        df2["label_norm"] = df2.apply(lambda r: rule_label(r["ph"], r["tds"], r["turbidity"]), axis=1)

    # If there are 'maybe' labels (2), drop them for binary classifier training
    if (df2["label_norm"] == 2).any():
        n_maybe = int((df2["label_norm"] == 2).sum())
        print(f"Found {n_maybe} 'maybe' labels (value 2). These will be dropped for binary classification.")
        df2 = df2[df2["label_norm"] != 2].reset_index(drop=True)

    # Now check class distribution
    counts = df2["label_norm"].value_counts().to_dict()
    print("Class distribution (label -> count):", counts)
    if len(counts) == 0:
        raise SystemExit("No data left after cleaning.")
    if len(counts) == 1:
        raise SystemExit("Only one class available in data. Need at least 2 classes to train classifier.")

    # features and target
    X = df2[["ph","tds","turbidity"]].values
    y = df2["label_norm"].values

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {len(y_train)}, Test size: {len(y_test)}")

    # pipeline & model
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"))
    ])

    print("Training RandomForestClassifier ...")
    pipeline.fit(X_train, y_train)

    # evaluate
    print("Evaluating on test set...")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    creport = classification_report(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print("Confusion matrix:\n", cm)
    print("Classification report:\n", creport)

    # ROC AUC if binary labels {0,1}
    try:
        if set(y_test) <= {0,1}:
            y_proba = pipeline.predict_proba(X_test)[:,1]
            auc = roc_auc_score(y_test, y_proba)
            print(f"ROC AUC: {auc:.4f}")
    except Exception:
        pass

    # save model and cleaned CSV
    out_model = args.output_model
    out_csv = args.output_csv
    joblib.dump(pipeline, out_model)
    df2.to_csv(out_csv, index=False)
    print(f"Saved trained pipeline to: {out_model}")
    print(f"Saved cleaned training data to: {out_csv}")

    # example predict usage saved to sample_predict.json
    sample = X_test[:5]
    preds = pipeline.predict(sample)
    probs = pipeline.predict_proba(sample)[:,1] if hasattr(pipeline, "predict_proba") else None
    print("Example predictions for first 5 test rows:")
    for i, row in enumerate(sample):
        print(f"  sample {i}: ph={row[0]:.3f}, tds={row[1]:.3f}, turbidity={row[2]:.3f} -> pred={int(preds[i])}" +
              (f", prob={probs[i]:.3f}" if probs is not None else ""))

##########################################################################
# jalankan ini untuk mendeteksi overlap exact antara train/test split
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("training_clean.csv")
X = df[['ph','tds','turbidity']].values
y = df['label_norm'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# buat DataFrame dari array untuk compare
import numpy as np
df_train = pd.DataFrame(X_train, columns=['ph','tds','turbidity'])
df_test  = pd.DataFrame(X_test, columns=['ph','tds','turbidity'])

# gabung keys sebagai string untuk cepat compare
s_train = set(df_train.apply(lambda r: f"{r['ph']}_{r['tds']}_{r['turbidity']}", axis=1))
s_test  = set(df_test.apply(lambda r: f"{r['ph']}_{r['tds']}_{r['turbidity']}", axis=1))
overlap = s_train.intersection(s_test)
print("Jumlah overlap exact antara train & test:", len(overlap))

print(df.columns.tolist())
# pastikan only ph,tds,turbidity dipakai sebagai fitur

import joblib
model = joblib.load("water_rf_classifier.joblib")
clf = model.named_steps['clf']
print("classes:", clf.classes_)
print("feature importances:", clf.feature_importances_)

df = pd.read_csv("training_clean.csv")
print(df.sort_values('tds', ascending=False).head(10))
print(df.sort_values('turbidity', ascending=False).head(10))

#########################################################################

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=str, default="/mnt/data/water_500.json", help="Path to input json file")
    p.add_argument("--output-model", type=str, default="water_rf_classifier.joblib", help="Output model file")
    p.add_argument("--output-csv", type=str, default="training_clean.csv", help="Save cleaned CSV")
    args = p.parse_args()
    main(args)
