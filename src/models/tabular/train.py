
from pathlib import Path

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.tabular.utils import (
    ACCELERATION_FEATURES,
    GEOMETRIC_FEATURES,
    GROUP_COLUMN,
    TARGET_COLUMN,
    load_dataset,
)


ROOT_DIR = Path(__file__).resolve().parents[3]

RESULTS_DIR = ROOT_DIR / "experiments" / "tabular" / "results"

RANDOM_STATE = 42
N_SPLITS = 5

FEATURE_SETS = {
    "geometric": GEOMETRIC_FEATURES,
    "acceleration": ACCELERATION_FEATURES,
    "combined": GEOMETRIC_FEATURES + ACCELERATION_FEATURES,
}


def build_model(model_name):
    """Create a preprocessing and classification pipeline."""

    if model_name == "logistic_regression":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE,
            )),
        ])

    if model_name == "random_forest":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced_subsample",
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ])

    raise ValueError(f"Unknown model: {model_name}")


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

    y = df[TARGET_COLUMN]
    groups = df[GROUP_COLUMN]

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Generate the splits once so every experiment uses identical folds.
    splits = list(splitter.split(df, y, groups))

    print("\n=== CROSS-VALIDATION SUMMARY ===")
    print(f"Number of folds: {len(splits)}")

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
            f"Validation classes: "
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

                # Extract probability corresponding to the "fall" class.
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
                    [GROUP_COLUMN, "frame_index", TARGET_COLUMN]
                ].copy()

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

    # Save individual fold results.
    fold_path = RESULTS_DIR / "fold_metrics.csv"
    fold_df.to_csv(fold_path, index=False)

    # Save out-of-fold predictions for later error analysis.
    predictions_path = RESULTS_DIR / "oof_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)

    # Aggregate metrics across folds.
    summary = (
        fold_df.groupby(["model", "feature_set"])[
            ["accuracy", "precision", "recall", "f1", "pr_auc"]
        ]
        .agg(["mean", "std"])
        .round(4)
    )

    summary_path = RESULTS_DIR / "summary.csv"
    summary.to_csv(summary_path)

    print("\n=== FINAL CROSS-VALIDATION RESULTS ===")
    print(summary)

    print("\nSaved results:")
    print(f"- {fold_path.relative_to(ROOT_DIR)}")
    print(f"- {predictions_path.relative_to(ROOT_DIR)}")
    print(f"- {summary_path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
