
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]

A1_PATH = (
    ROOT_DIR
    / "experiments/tabular/results/oof_predictions.csv"
)

A2_PATH = (
    ROOT_DIR
    / "experiments/tabular/a2/results/oof_predictions.csv"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "experiments/tabular/a2/analysis"
)

MODEL = "random_forest"
FEATURE_SET = "combined"
WINDOW_SIZES = [5, 10, 15]

# Sequences that were particularly difficult in A1.
DIFFICULT_SEQUENCES = [
    "adl-31",
    "adl-32",
    "adl-38",
    "fall-03",
    "fall-07",
    "fall-09",
    "fall-17",
    "fall-18",
]


def aggregate_predictions(df, prefix):
    """
    Aggregate frame/window predictions into sequence-level indicators.

    These indicators are descriptive, not event-level metrics.
    """

    required = {
        "sequence_name",
        "class",
        "predicted_class",
        "fall_probability",
        "fold",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{prefix}: missing columns: {sorted(missing)}"
        )

    # Each sequence must belong to exactly one validation fold.
    fold_counts = df.groupby("sequence_name")["fold"].nunique()

    if (fold_counts != 1).any():
        raise RuntimeError(
            f"{prefix}: a sequence appears in multiple folds"
        )

    result = (
        df.groupby("sequence_name")
        .agg(
            true_class=("class", "first"),
            fold=("fold", "first"),
            n_samples=("fall_probability", "size"),
            mean_probability=("fall_probability", "mean"),
            median_probability=("fall_probability", "median"),
            p90_probability=(
                "fall_probability",
                lambda x: x.quantile(0.90),
            ),
            max_probability=("fall_probability", "max"),
            predicted_fall_fraction=(
                "predicted_class",
                lambda x: (x == "fall").mean(),
            ),
        )
    )

    result = result.add_prefix(f"{prefix}_")

    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not A1_PATH.exists():
        raise FileNotFoundError(A1_PATH)

    if not A2_PATH.exists():
        raise FileNotFoundError(A2_PATH)

    a1 = pd.read_csv(A1_PATH)
    a2 = pd.read_csv(A2_PATH)

    # Select the A1 reference experiment.
    a1 = a1[
        (a1["model"] == MODEL)
        & (a1["feature_set"] == FEATURE_SET)
    ].copy()

    print("=== A1 REFERENCE ===")
    print(f"Predictions: {len(a1)}")
    print(f"Sequences: {a1['sequence_name'].nunique()}")

    comparison = aggregate_predictions(a1, "a1")

    for window_size in WINDOW_SIZES:

        current_a2 = a2[
            (a2["model"] == MODEL)
            & (a2["feature_set"] == FEATURE_SET)
            & (a2["window_size"] == window_size)
        ].copy()

        print(f"\n=== A2 WINDOW {window_size} ===")
        print(f"Predictions: {len(current_a2)}")
        print(
            f"Sequences: "
            f"{current_a2['sequence_name'].nunique()}"
        )

        a2_summary = aggregate_predictions(
            current_a2,
            f"a2_w{window_size}",
        )

        comparison = comparison.join(
            a2_summary,
            how="outer",
        )

        # Positive differences mean A2 assigns higher values than A1.
        comparison[
            f"delta_w{window_size}_mean_probability"
        ] = (
            comparison[f"a2_w{window_size}_mean_probability"]
            - comparison["a1_mean_probability"]
        )

        comparison[
            f"delta_w{window_size}_fall_fraction"
        ] = (
            comparison[
                f"a2_w{window_size}_predicted_fall_fraction"
            ]
            - comparison["a1_predicted_fall_fraction"]
        )

    comparison = comparison.sort_values(
        ["a1_true_class", "a1_mean_probability"],
        ascending=[True, False],
    )

    output_path = OUTPUT_DIR / "sequence_comparison.csv"
    comparison.to_csv(output_path)

    # Display the sequences that were difficult in A1.
    available_difficult = [
        sequence
        for sequence in DIFFICULT_SEQUENCES
        if sequence in comparison.index
    ]

    print("\n=== DIFFICULT SEQUENCES ===")

    display_columns = [
        "a1_true_class",
        "a1_mean_probability",
        "a1_p90_probability",
        "a1_predicted_fall_fraction",
    ]

    for window_size in WINDOW_SIZES:
        display_columns.extend([
            f"a2_w{window_size}_mean_probability",
            f"a2_w{window_size}_p90_probability",
            f"a2_w{window_size}_predicted_fall_fraction",
            f"delta_w{window_size}_mean_probability",
        ])

    print(
        comparison.loc[
            available_difficult,
            display_columns,
        ].round(3).to_string()
    )

    print("\n=== CLASS-LEVEL SUMMARY ===")

    summary_columns = [
        "a1_mean_probability",
        "a1_predicted_fall_fraction",
    ]

    for window_size in WINDOW_SIZES:
        summary_columns.extend([
            f"a2_w{window_size}_mean_probability",
            f"a2_w{window_size}_predicted_fall_fraction",
        ])

    print(
        comparison.groupby("a1_true_class")[summary_columns]
        .mean()
        .round(3)
    )

    print(f"\nSaved comparison to: {output_path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()

