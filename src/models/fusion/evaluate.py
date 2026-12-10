from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)

from src.models.fusion.late_fusion import (
    load_predictions,
    align_predictions,
    fuse_predictions,
    THRESHOLD,
)


OUTPUT_DIR = Path("experiments/fusion")


def calculate_metrics(y_true, y_pred, probabilities):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "pr_auc": average_precision_score(
            y_true, probabilities
        ),
    }


def evaluate_models(df):
    results = []

    configurations = {
        "model_A": "prob_A",
        "model_B": "prob_B",
        "model_C": "prob_C",
    }

    y_true = (df["binary_target"] == "fall").astype(int)

    for fold in sorted(df["fold"].unique()):
        fold_df = df[df["fold"] == fold]
        y_fold = y_true.loc[fold_df.index]

        for model_name, probability_col in configurations.items():
            probabilities = fold_df[probability_col]
            predictions = (probabilities >= THRESHOLD).astype(int)

            metrics = calculate_metrics(
                y_fold,
                predictions,
                probabilities,
            )

            results.append({
                "model": model_name,
                "fold": fold,
                **metrics,
            })

    return pd.DataFrame(results)


def print_fold_results(metrics):
    print("\n=== FOLD METRICS ===")

    for model in metrics["model"].unique():
        subset = metrics[metrics["model"] == model]

        print(f"\n{model.upper()}")
        print(
            subset[
                ["fold", "accuracy", "precision",
                 "recall", "f1", "pr_auc"]
            ].round(4).to_string(index=False)
        )

    print("\n=== MEAN ± STD ACROSS FOLDS ===")

    summary = (
        metrics.groupby("model")[
            ["accuracy", "precision", "recall", "f1", "pr_auc"]
        ]
        .agg(["mean", "std"])
    )

    print(summary.round(4).to_string())

    summary.to_csv(OUTPUT_DIR / "summary.csv")


def evaluate_stages(df):
    print("\n=== STAGE-LEVEL ANALYSIS ===")

    fall_sequences = df[df["class"] == "fall"].copy()
    adl_sequences = df[df["class"] == "adl"].copy()

    configurations = {
        "model_A": "prob_A",
        "model_B": "prob_B",
        "model_C": "prob_C",
    }

    rows = []

    for model_name, probability_col in configurations.items():
        predictions = (
            df[probability_col] >= THRESHOLD
        )

        fall_predictions = predictions.loc[fall_sequences.index]
        adl_predictions = predictions.loc[adl_sequences.index]

        pre_fall = fall_sequences["posture_label"] == -1
        transition = fall_sequences["posture_label"] == 0
        post_fall = fall_sequences["posture_label"] == 1

        pre_fall_fp = fall_predictions.loc[pre_fall].sum()
        pre_fall_total = pre_fall.sum()

        transition_detected = fall_predictions.loc[transition].sum()
        transition_total = transition.sum()

        post_fall_detected = fall_predictions.loc[post_fall].sum()
        post_fall_total = post_fall.sum()

        adl_fp = adl_predictions.sum()
        adl_total = len(adl_sequences)

        rows.append({
            "model": model_name,
            "pre_fall_false_alarms": pre_fall_fp,
            "pre_fall_total": pre_fall_total,
            "pre_fall_fpr": pre_fall_fp / pre_fall_total,
            "transition_detected": transition_detected,
            "transition_total": transition_total,
            "transition_recall": transition_detected / transition_total,
            "post_fall_detected": post_fall_detected,
            "post_fall_total": post_fall_total,
            "post_fall_recall": post_fall_detected / post_fall_total,
            "adl_false_positives": adl_fp,
            "adl_total": adl_total,
            "adl_fpr": adl_fp / adl_total,
        })

    stage_results = pd.DataFrame(rows)

    print(stage_results.round(4).to_string(index=False))

    stage_results.to_csv(
        OUTPUT_DIR / "stage_metrics.csv",
        index=False,
    )


def main():
    a, b, keys, metadata = load_predictions()
    df = align_predictions(a, b, keys, metadata)

    df = fuse_predictions(df)

    # Reuse the same OOF probabilities for A and B.
    df["pred_A"] = (df["prob_A"] >= THRESHOLD).astype(int)
    df["pred_B"] = (df["prob_B"] >= THRESHOLD).astype(int)
    df["pred_C"] = (df["prob_C"] >= THRESHOLD).astype(int)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics = evaluate_models(df)
    metrics.to_csv(
        OUTPUT_DIR / "fold_metrics.csv",
        index=False,
    )

    print_fold_results(metrics)
    evaluate_stages(df)

    print("\nEvaluation files saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
