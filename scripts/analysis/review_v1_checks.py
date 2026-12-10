"""
Post-hoc review checks of version 1.

Reproduces the figures quoted in the review notes of the documentation:

1. Composition of the hold-out fold (does it contain the adversarial ADLs?)
   and per-fold performance of Models A, B and C.
2. Indirect evidence about scene dependence of Model B (same posture,
   different type of sequence).
3. Location of Model B's false positives on the hold-out split.
4. Sequence-level bootstrap of the F1-score difference between Models C and B
   on the hold-out split.
5. Accelerometer-loss test on Model A (retrained on the deployment training
   split), with and without the derived `SV_total` signal.

Requires the files already versioned in the repository (no images, no
embeddings and no saved models are needed).

Usage:
    python scripts/analysis/review_v1_checks.py
"""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd

from src.models.binary.train import create_binary_target
from src.models.tabular.train import build_model, FEATURE_SETS
from src.models.tabular.utils import load_dataset

FUSION_OOF_PATH = ROOT_DIR / "experiments/fusion/oof_predictions.csv"
DEPLOYMENT_PREDICTIONS_PATH = (
    ROOT_DIR / "experiments/deployment/deployment_predictions.csv"
)
SPLIT_PATH = ROOT_DIR / "data/splits/deployment_split.json"

# ADL sequences in which the person deliberately lies down on the floor.
ADVERSARIAL_ADLS = {f"adl-{i:02d}" for i in list(range(30, 36)) + list(range(38, 41))}

BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 0


def confusion(y_true, y_pred):
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    return tp, fp, fn, tn


def f1_from(tp, fp, fn):
    return 2 * tp / max(2 * tp + fp + fn, 1)


def check_holdout_composition_and_folds():
    print("\n=== 1. HOLD-OUT COMPOSITION AND PER-FOLD PERFORMANCE ===")

    oof = pd.read_csv(FUSION_OOF_PATH)
    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        split = json.load(f)

    test_sequences = set(split["test_sequences"])
    print(f"Adversarial ADLs in the hold-out split: "
          f"{sorted(test_sequences & ADVERSARIAL_ADLS) or 'none'}")
    print(f"Adversarial ADLs in the training split: "
          f"{len(set(split['train_sequences']) & ADVERSARIAL_ADLS)} of "
          f"{len(ADVERSARIAL_ADLS)}")

    y = (oof["binary_target"] == "fall").astype(int)
    for model in "ABC":
        oof[f"pred_{model}"] = (oof[f"prob_{model}"] >= 0.5).astype(int)

    print("\nF1-score per fold (out-of-fold predictions):")
    rows = []
    for fold, group in oof.groupby("fold"):
        row = {"fold": fold}
        for model in "ABC":
            tp, fp, fn, _ = confusion(
                (group["binary_target"] == "fall").astype(int),
                group[f"pred_{model}"],
            )
            row[f"F1_{model}"] = round(f1_from(tp, fp, fn), 3)
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))

    adl = oof[oof["class"] == "adl"]
    print("\nFalse positives in ADL frames (all 70 sequences):")
    for model in "ABC":
        fp = adl[adl[f"pred_{model}"] == 1]
        print(f"  Model {model}: {len(fp)} / {len(adl)}  "
              f"(adl-38: {(fp['sequence_name'] == 'adl-38').sum()})")


def check_scene_dependence():
    print("\n=== 2. MODEL B: SAME POSTURE, DIFFERENT TYPE OF SEQUENCE ===")

    oof = pd.read_csv(FUSION_OOF_PATH)
    oof["pred_A"] = (oof["prob_A"] >= 0.5).astype(int)
    oof["pred_B"] = (oof["prob_B"] >= 0.5).astype(int)

    groups = {
        "Lying on the ground after a fall": (
            (oof["class"] == "fall") & (oof["posture_label"] == 1)
        ),
        "Lying on the ground in ADL": (
            (oof["class"] == "adl") & (oof["posture_label"] == 1)
        ),
        "Upright before the fall": (
            (oof["class"] == "fall") & (oof["posture_label"] == -1)
        ),
        "Upright in ADL": (
            (oof["class"] == "adl") & (oof["posture_label"] == -1)
        ),
    }

    rows = []
    for name, mask in groups.items():
        g = oof[mask]
        rows.append({
            "frames": name,
            "n": len(g),
            "mean_prob_B": round(g["prob_B"].mean(), 3),
            "flagged_by_B": int(g["pred_B"].sum()),
            "flagged_by_A": int(g["pred_A"].sum()),
        })
    print(pd.DataFrame(rows).to_string(index=False))


def check_holdout_false_positives_and_bootstrap():
    print("\n=== 3. HOLD-OUT: MODEL B FALSE POSITIVES AND BOOTSTRAP ===")

    d = pd.read_csv(DEPLOYMENT_PREDICTIONS_PATH)
    y = (d["binary_target"] == "fall").to_numpy()
    preds = {m: (d[f"prediction_{m}"] == "fall").to_numpy() for m in "ABC"}

    for model in "ABC":
        fp = d[preds[model] & ~y]
        where = fp.groupby(["sequence_name", "posture_label"]).size().to_dict()
        print(f"Model {model} false positives (sequence, posture): {where}")

    sequences = d["sequence_name"].to_numpy()
    index = {s: np.where(sequences == s)[0] for s in np.unique(sequences)}
    fall_seqs = sorted(s for s in index if s.startswith("fall"))
    adl_seqs = sorted(s for s in index if s.startswith("adl"))

    def f1(model, ix):
        p, t = preds[model][ix], y[ix]
        return f1_from(int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum()))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    results = {m: [] for m in "ABC"}
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = list(rng.choice(fall_seqs, len(fall_seqs))) + list(
            rng.choice(adl_seqs, len(adl_seqs))
        )
        ix = np.concatenate([index[s] for s in sample])
        for model in "ABC":
            results[model].append(f1(model, ix))

    print("\nSequence-level bootstrap (resampling falls and ADLs separately):")
    for model in "ABC":
        low, high = np.percentile(results[model], [2.5, 97.5])
        print(f"  F1 Model {model}: 95% interval [{low:.3f}, {high:.3f}]")
    difference = np.array(results["C"]) - np.array(results["B"])
    low, high = np.percentile(difference, [2.5, 97.5])
    print(f"  F1 difference (C - B): 95% interval [{low:.3f}, {high:.3f}]")


def check_accelerometer_loss():
    print("\n=== 4. MODEL A: ACCELEROMETER-LOSS TEST ===")

    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        split = json.load(f)

    df = load_dataset()
    y = create_binary_target(df)
    features = FEATURE_SETS["combined"]

    train_mask = df["sequence_name"].isin(split["train_sequences"])
    test_mask = df["sequence_name"].isin(split["test_sequences"])

    model = build_model("random_forest")
    model.fit(df.loc[train_mask, features], y.loc[train_mask])

    y_test = (y.loc[test_mask].astype(str) == "fall").astype(int).to_numpy()

    scenarios = {
        "Normal data": [],
        "Ax, Ay, Az missing (as in the documentation)": ["Ax", "Ay", "Az"],
        "Ax, Ay, Az and SV_total missing": ["Ax", "Ay", "Az", "SV_total"],
    }

    rows = []
    for name, columns in scenarios.items():
        X_test = df.loc[test_mask, features].copy()
        for column in columns:
            X_test[column] = np.nan
        pred = (np.asarray(model.predict(X_test)).astype(str) == "fall").astype(int)
        tp, fp, fn, tn = confusion(y_test, pred)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        rows.append({
            "scenario": name,nasia asmr beach
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "F1": round(f1_from(tp, fp, fn) * 100, 2),
        })
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    check_holdout_composition_and_folds()
    check_scene_dependence()
    check_holdout_false_positives_and_bootstrap()
    check_accelerometer_loss()


if __name__ == "__main__":
    main()
