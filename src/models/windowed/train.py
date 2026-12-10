
from pathlib import Path

import pandas as pd

from src.models.tabular.utils import (
    GROUP_COLUMN,
    TARGET_COLUMN,
    load_dataset,
)
from src.models.tabular.train import (
    RANDOM_STATE,
    N_SPLITS,
    FEATURE_SETS,
    build_model,
    calculate_metrics,
)


ROOT_DIR = Path(__file__).resolve().parents[3]

WINDOW_DIR = ROOT_DIR / "data" / "processed" / "windows"
RESULTS_DIR = ROOT_DIR / "experiments" / "tabular" / "a2" / "results"

WINDOW_SIZES = [5, 10, 15]
STRIDE = 1

STATISTICS = [
    "mean",
    "std",
    "min",
    "max",
    "range",
    "slope",
]


def get_window_feature_sets():
    """
    Build feature sets using the statistics extracted from each window.

    Each original feature is represented by six temporal statistics.
    """

    return {
        name: [
            f"{feature}_{stat}"
            for feature in base_features
            for stat in STATISTICS
        ]
        for name, base_features in FEATURE_SETS.items()
    }


def create_sequence_fold_mapping(df):
    """
    Reproduce the exact sequence-level folds used in A1.

    Each sequence is assigned to the fold in which it was used
    for validation in the original frame-level experiment.
    """

    y = df[TARGET_COLUMN]
    groups = df[GROUP_COLUMN]

    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    splits = list(splitter.split(df, y, groups))

    sequence_to_fold = {}

    print("\n=== REUSING A1 SEQUENCE FOLDS ===")

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):

        train_groups = set(groups.iloc[train_idx])
        val_groups = set(groups.iloc[val_idx])

        if train_groups.intersection(val_groups):
            raise RuntimeError(
                f"Sequence leakage in fold {fold}"
            )

        for sequence in val_groups:
            sequence_to_fold[sequence] = fold

        print(
            f"Fold {fold}: "
            f"{len(train_groups)} train sequences, "
            f"{len(val_groups)} validation sequences"
        )

    if len(sequence_to_fold) != df[GROUP_COLUMN].nunique():
        raise RuntimeError(
            "Some sequences were not assigned to a fold"
        )

    return sequence_to_fold


def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    original_df = load_dataset()

    sequence_to_fold = create_sequence_fold_mapping(original_df)

    window_feature_sets = get_window_feature_sets()

    model_names = [
        "logistic_regression",
        "random_forest",
    ]

    all_fold_metrics = []
    all_predictions = []

    print("\n=== A2 WINDOWED MODEL TRAINING ===")

    for window_size in WINDOW_SIZES:

        window_path = (
            WINDOW_DIR
            / f"windows_{window_size}frames_stride{STRIDE}.csv"
        )

        if not window_path.exists():
            raise FileNotFoundError(
                f"Window dataset not found: {window_path}"
            )

        windows = pd.read_csv(window_path)

        # Assign each window to the fold of its original sequence.
        windows["fold"] = windows[GROUP_COLUMN].map(
            sequence_to_fold
        )

        if windows["fold"].isna().any():
            raise RuntimeError(
                f"Some windows in W={window_size} "
                "have no fold assignment"
            )

        print(
            f"\nWindow size {window_size}: "
            f"{len(windows)} windows, "
            f"{windows[GROUP_COLUMN].nunique()} sequences"
        )

        for model_name in model_names:

            for feature_set_name, features in window_feature_sets.items():

                print(
                    f"\n--- {model_name.upper()} | "
                    f"{feature_set_name.upper()} | "
                    f"W={window_size} ---"
                )

                for fold in range(1, N_SPLITS + 1):

                    train_windows = windows[
                        windows["fold"] != fold
                    ]

                    val_windows = windows[
                        windows["fold"] == fold
                    ]

                    train_groups = set(
                        train_windows[GROUP_COLUMN]
                    )

                    val_groups = set(
                        val_windows[GROUP_COLUMN]
                    )

                    if train_groups.intersection(val_groups):
                        raise RuntimeError(
                            f"Sequence leakage in fold {fold}"
                        )

                    X_train = train_windows[features]
                    X_val = val_windows[features]

                    y_train = train_windows[TARGET_COLUMN]
                    y_val = val_windows[TARGET_COLUMN]

                    model = build_model(model_name)

                    model.fit(X_train, y_train)

                    y_pred = model.predict(X_val)

                    fall_index = list(
                        model.named_steps["classifier"].classes_
                    ).index("fall")

                    y_prob = model.predict_proba(X_val)[
                        :, fall_index
                    ]

                    metrics = calculate_metrics(
                        y_val,
                        y_pred,
                        y_prob,
                    )

                    all_fold_metrics.append({
                        "window_size": window_size,
                        "model": model_name,
                        "feature_set": feature_set_name,
                        "fold": fold,
                        **metrics,
                    })

                    prediction_columns = [
                        GROUP_COLUMN,
                        "window_start_frame",
                        "window_end_frame",
                        "window_start_ms",
                        "window_end_ms",
                        "window_duration_ms",
                        TARGET_COLUMN,
                    ]

                    fold_predictions = val_windows[
                        prediction_columns
                    ].copy()

                    fold_predictions["window_size"] = window_size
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
        all_predictions,
        ignore_index=True,
    )

    fold_path = RESULTS_DIR / "fold_metrics.csv"
    predictions_path = RESULTS_DIR / "oof_predictions.csv"
    summary_path = RESULTS_DIR / "summary.csv"

    fold_df.to_csv(fold_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    summary = (
        fold_df.groupby(
            ["window_size", "model", "feature_set"]
        )[
            ["accuracy", "precision", "recall", "f1", "pr_auc"]
        ]
        .agg(["mean", "std"])
        .round(4)
    )

    summary.to_csv(summary_path)

    print("\n=== FINAL A2 CROSS-VALIDATION RESULTS ===")
    print(summary)

    print("\nSaved results:")
    print(f"- {fold_path.relative_to(ROOT_DIR)}")
    print(f"- {predictions_path.relative_to(ROOT_DIR)}")
    print(f"- {summary_path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
