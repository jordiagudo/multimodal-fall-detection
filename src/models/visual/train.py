from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.models.tabular.train import (
    N_SPLITS,
    RANDOM_STATE,
    build_model,
    calculate_metrics,
)


ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_PATH = (
    ROOT_DIR / "data" / "processed" / "visual_dataset.csv"
)

EMBEDDINGS_PATH = (
    ROOT_DIR / "data" / "processed"
    / "visual_embeddings_resnet18.npz"
)

RESULTS_DIR = ROOT_DIR / "experiments" / "visual"


def load_visual_data():
    """Load embeddings and verify their metadata alignment."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(EMBEDDINGS_PATH)

    df = pd.read_csv(DATASET_PATH)

    data = np.load(EMBEDDINGS_PATH)

    embeddings = data["embeddings"]

    # Verify that the embeddings correspond to the exact
    # same samples and order as the visual dataset index.
    metadata_checks = {
        "sequence_name": "sequence_name",
        "frame_index": "frame_index",
        "class": "original_class",
        "posture_label": "posture_label",
        "binary_target": "binary_target",
    }

    for csv_column, npz_key in metadata_checks.items():
        csv_values = df[csv_column].to_numpy()
        npz_values = data[npz_key]

        if not np.array_equal(csv_values, npz_values):
            raise RuntimeError(
                f"Metadata mismatch: {csv_column} vs {npz_key}"
            )

    if embeddings.shape != (len(df), 512):
        raise RuntimeError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise RuntimeError("Non-finite embedding values found.")

    return df, embeddings


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== VISUAL MODEL B: RESNET18 EMBEDDINGS ===")

    df, X = load_visual_data()

    y = df["binary_target"]
    original_target = df["class"]
    groups = df["sequence_name"]

    print(f"Samples: {len(df)}")
    print(f"Sequences: {groups.nunique()}")
    print(f"Embedding dimensions: {X.shape[1]}")

    print("\n=== BINARY TARGET DISTRIBUTION ===")
    print(y.value_counts().to_string())

    print("\n=== TARGET BY ORIGINAL CLASS ===")
    print(pd.crosstab(original_target, y).to_string())

    # Reproduce the exact A3.1 split strategy:
    # stratification by original class, grouping by sequence.
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    splits = list(
        splitter.split(X, original_target, groups)
    )

    print("\n=== CROSS-VALIDATION SUMMARY ===")

    for fold, (train_idx, val_idx) in enumerate(
        splits, start=1
    ):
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

    model_names = [
        "logistic_regression",
        "random_forest",
    ]

    for model_name in model_names:
        print(f"\n=== {model_name.upper()} ===")

        for fold, (train_idx, val_idx) in enumerate(
            splits, start=1
        ):
            X_train = X[train_idx]
            X_val = X[val_idx]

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
                "fold": fold,
                **metrics,
            })

            fold_predictions = df.iloc[val_idx][
                [
                    "sequence_name",
                    "frame_index",
                    "class",
                    "posture_label",
                    "binary_target",
                ]
            ].copy()

            fold_predictions["model"] = model_name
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

    fold_df.to_csv(fold_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    summary = (
        fold_df.groupby("model")[
            ["accuracy", "precision", "recall", "f1", "pr_auc"]
        ]
        .agg(["mean", "std"])
        .round(4)
    )

    summary_path = RESULTS_DIR / "summary.csv"
    summary.to_csv(summary_path)

    print("\n=== FINAL VISUAL CROSS-VALIDATION RESULTS ===")
    print(summary)

    print("\nSaved results:")
    print(f"- {fold_path.relative_to(ROOT_DIR)}")
    print(f"- {predictions_path.relative_to(ROOT_DIR)}")
    print(f"- {summary_path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
