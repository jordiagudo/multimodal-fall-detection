from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

A_PATH = Path("experiments/tabular/a3/a3_1/oof_predictions.csv")
B_PATH = Path("experiments/visual/oof_predictions.csv")

OUTPUT_DIR = Path("experiments/fusion")
OUTPUT_PATH = OUTPUT_DIR / "oof_predictions.csv"

THRESHOLD = 0.5
WEIGHT_A = 0.5
WEIGHT_B = 0.5


# ============================================================
# LOAD AND SELECT MODELS
# ============================================================

def load_predictions():
    a = pd.read_csv(A_PATH)
    b = pd.read_csv(B_PATH)

    # Model A: A3.1 Random Forest with combined features
    a = a[
        (a["model"] == "random_forest")
        & (a["feature_set"] == "combined")
    ].copy()

    # Model B: visual Random Forest
    b = b[b["model"] == "random_forest"].copy()

    keys = ["sequence_name", "frame_index"]

    metadata = [
        "class",
        "posture_label",
        "binary_target",
        "fold",
    ]

    a = a[keys + metadata + ["fall_probability"]].rename(
        columns={"fall_probability": "prob_A"}
    )

    b = b[keys + metadata + ["fall_probability"]].rename(
        columns={"fall_probability": "prob_B"}
    )

    return a, b, keys, metadata


# ============================================================
# ALIGNMENT AND VALIDATION
# ============================================================

def align_predictions(a, b, keys, metadata):
    merged = a.merge(
        b,
        on=keys,
        how="outer",
        suffixes=("_A", "_B"),
        indicator=True,
        validate="one_to_one",
    )

    if not (merged["_merge"] == "both").all():
        raise ValueError("A and B do not contain exactly the same frames.")

    for col in metadata:
        col_a = f"{col}_A"
        col_b = f"{col}_B"

        if not (merged[col_a] == merged[col_b]).all():
            raise ValueError(f"Mismatch in metadata column: {col}")

    if not merged[["prob_A", "prob_B"]].notna().all().all():
        raise ValueError("Missing probabilities detected.")

    if not np.isfinite(merged[["prob_A", "prob_B"]].to_numpy()).all():
        raise ValueError("Non-finite probabilities detected.")

    for col in ["prob_A", "prob_B"]:
        if not merged[col].between(0, 1).all():
            raise ValueError(f"Probabilities outside [0, 1]: {col}")

    merged = merged.drop(columns="_merge")

    # Keep one copy of the shared metadata
    for col in metadata:
        merged[col] = merged[f"{col}_A"]
        merged = merged.drop(columns=[f"{col}_A", f"{col}_B"])

    return merged.sort_values(
        ["sequence_name", "frame_index"]
    ).reset_index(drop=True)


# ============================================================
# LATE FUSION
# ============================================================

def fuse_predictions(df):
    df["prob_C"] = (
        WEIGHT_A * df["prob_A"]
        + WEIGHT_B * df["prob_B"]
    )

    df["predicted_class"] = np.where(
        df["prob_C"] >= THRESHOLD,
        "fall",
        "no_fall",
    )

    return df


# ============================================================
# MAIN
# ============================================================

def main():
    a, b, keys, metadata = load_predictions()

    print("=== LATE FUSION: MODEL A + MODEL B ===")
    print(f"Model A samples: {len(a)}")
    print(f"Model B samples: {len(b)}")

    df = align_predictions(a, b, keys, metadata)

    print(f"Aligned samples: {len(df)}")
    print("Alignment and metadata checks passed.")

    df = fuse_predictions(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("\n=== FUSION CONFIGURATION ===")
    print(f"Weight A: {WEIGHT_A}")
    print(f"Weight B: {WEIGHT_B}")
    print(f"Decision threshold: {THRESHOLD}")

    print("\n=== FUSED PROBABILITY ===")
    print(df["prob_C"].describe().to_string())

    print("\n=== PREDICTED CLASS DISTRIBUTION ===")
    print(df["predicted_class"].value_counts().to_string())

    print("\n=== TARGET CLASS DISTRIBUTION ===")
    print(df["binary_target"].value_counts().to_string())

    print("\n=== SAMPLES PER FOLD ===")
    print(df.groupby("fold").size().to_string())

    print(f"\nPredictions saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
