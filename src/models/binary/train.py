
from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from src.models.tabular.train import (
    FEATURE_SETS,
    N_SPLITS,
    RANDOM_STATE,
    build_model,
)
from src.models.tabular.utils import (
    GROUP_COLUMN,
    load_dataset,
)


ROOT_DIR = Path(__file__).resolve().parents[3]
RESULTS_DIR = ROOT_DIR / "experiments" / "tabular" / "a3" / "a3_1"


def create_binary_target(df):
    """Create binary fall/no_fall labels from original sequence and posture labels."""

    required_columns = {"class", "posture_label"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    valid_classes = {"fall", "adl"}
    if not set(df["class"].unique()).issubset(valid_classes):
        raise ValueError("Unexpected values in original class column.")

    valid_postures = {-1, 0, 1}
    if not set(df["posture_label"].dropna().unique()).issubset(valid_postures):
        raise ValueError("Unexpected posture_label values.")

    target = pd.Series("no_fall", index=df.index, name="binary_target")

    fall_mask = (
        (df["class"] == "fall")
        & (df["posture_label"].isin([0, 1]))
    )

    target.loc[fall_mask] = "fall"

    return target


def calculate_metrics(y_true, y_pred, y_prob):
    """Calculate binary classification metrics."""

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, pos_label="fall", zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, pos_label="fall", zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, pos_label="fall", zero_division=0
        ),
        "pr_auc": average_precision_score(
            (y_true == "fall").astype(int), y_prob
        ),
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()

    # Keep original labels for stratified folds and later error analysis.
    original_target = df["class"]
    groups = df[GROUP_COLUMN]

    # New binary target used for model training and evaluation.
    y = create_binary_target(df)

    print("\n=== A3.1 BINARY TARGET DISTRIBUTION ===")
    print(y.value_counts().to_string())

    print("\n=== TARGET BY ORIGINAL CLASS ===")
    print(pd.crosstab(df["class"], y).to_string())

    print("\n=== CROSS-VALIDATION SUMMARY ===")

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Use the original A1 target to preserve exactly the same folds.
    splits = list(
        splitter.split(df, original_target, groups)
    )

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        train_groups = set(groups.iloc[train_idx])
        val_groups = set(groups.iloc[val_idx])

        overlap = train_groups.intersection(val_groups)

        if overlap:
            raise RuntimeError(
                f"Data leakage detected in fold {fold}: {overlap}"
            )

        print(
            f"Fold {fold}: "
            f"{len(train_groups)} train sequences, "
            f"{len(val_groups)} validation sequences | "
            f"Validation targets: "
            f"{y.iloc[val_idx].value_counts().to_dict()}"
        )

    all_fold_metrics = []
    all_predictions = []

    model_names = ["logistic_regression", "random_forest"]

    for model_name in model_names:
        for feature_set_name, features in FEATURE_SETS.items():

            print(
                f"\n=== {model_name.upper()} | "
                f"{feature_set_name.upper()} ==="
            )

            for fold, (train_idx, val_idx) in enumerate(
                splits, start=1
            ):
                X_train = df.iloc[train_idx][features]
                X_val = df.iloc[val_idx][features]

                y_train = y.iloc[train_idx]
                y_val = y.iloc[val_idx]

                model = build_model(model_name)
                model.fit(X_train, y_train)

                y_pred = model.predict(X_val)

                fall_index = list(
                    model.named_steps["classifier"].classes_
                ).index("fall")

                y_prob = model.predict_proba(X_val)[:, fall_index]

                metrics = calculate_metrics(
                    y_val, y_pred, y_prob
                )

                all_fold_metrics.append({
                    "model": model_name,
                    "feature_set": feature_set_name,
                    "fold": fold,
                    **metrics,
                })

                fold_predictions = df.iloc[val_idx][
                    [
                        GROUP_COLUMN,
                        "frame_index",
                        "class",
                        "posture_label",
                    ]
                ].copy()

                fold_predictions["binary_target"] = y_val.to_numpy()
                fold_predictions["model"] = model_name
                fold_predictions["feature_set"] = feature_set_name
                fold_predictions["fold"] = fold
                fold_predictions["predicted_class"] = y_pred
                fold_predictions["fall_probability"] = y_prob

                all_predictions.append(fold_predictions)

                print(
                    f"Fold {fold}: "
                    f"F1={metrics['f1']:.3f} | "
                    f"Recall={metrics['recall']:.3f} | "
                    f"Precision={metrics['precision']:.3f} | "
                    f"PR-AUC={metrics['pr_auc']:.3f}"
                )

    fold_df = pd.DataFrame(all_fold_metrics)
    predictions_df = pd.concat(
        all_predictions, ignore_index=True
    )

    fold_path = RESULTS_DIR / "fold_metrics.csv"
    predictions_path = RESULTS_DIR / "oof_predictions.csv"

    fold_df.to_csv(fold_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    summary = (
        fold_df.groupby(["model", "feature_set"])[
            ["accuracy", "precision", "recall", "f1", "pr_auc"]
        ]
        .agg(["mean", "std"])
        .round(4)
    )

    summary_path = RESULTS_DIR / "summary.csv"
    summary.to_csv(summary_path)

    print("\n=== FINAL A3.1 CROSS-VALIDATION RESULTS ===")
    print(summary)

    print("\nSaved results:")
    print(f"- {fold_path.relative_to(ROOT_DIR)}")
    print(f"- {predictions_path.relative_to(ROOT_DIR)}")
    print(f"- {summary_path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
