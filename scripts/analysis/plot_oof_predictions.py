
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = ROOT_DIR / "data" / "processed" / "urfall_multimodal.csv"
PREDICTIONS_PATH = (
    ROOT_DIR / "experiments" / "tabular" / "results" / "oof_predictions.csv"
)
OUTPUT_DIR = ROOT_DIR / "experiments" / "tabular" / "figures"

SEQUENCES = [
    "adl-31",
    "adl-32",
    "adl-38",
    "fall-03",
    "fall-07",
    "fall-09",
    "fall-18",
]

FEATURES = [
    "HeightWidthRatio",
    "HHmaxRatio",
    "H_mm",
    "D_mm",
    "SV_total",
]


def main():
    # Load original features and out-of-fold predictions
    df = pd.read_csv(DATASET_PATH)
    predictions = pd.read_csv(PREDICTIONS_PATH)

    # Keep only the best preliminary configuration
    predictions = predictions[
        (predictions["model"] == "random_forest")
        & (predictions["feature_set"] == "combined")
    ].copy()

    # Keep only the selected sequences
    df = df[df["sequence_name"].isin(SEQUENCES)].copy()
    predictions = predictions[
        predictions["sequence_name"].isin(SEQUENCES)
    ].copy()

    # Merge using sequence and frame identifiers
    merged = df.merge(
        predictions[
            ["sequence_name", "frame_index", "fall_probability"]
        ],
        on=["sequence_name", "frame_index"],
        how="inner",
        validate="one_to_one",
    )

    if merged.empty:
        raise ValueError("No matching frames found between dataset and predictions.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # One row per sequence, one column per feature + probability
    ncols = len(FEATURES) + 1

    fig, axes = plt.subplots(
        nrows=len(SEQUENCES),
        ncols=ncols,
        figsize=(21, 17),
        sharex=True,
        sharey="col",
    )

    for row, sequence in enumerate(SEQUENCES):
        sequence_df = merged[
            merged["sequence_name"] == sequence
        ].sort_values("frame_index")

        if sequence_df.empty:
            print(f"Warning: no predictions found for {sequence}")
            continue

        sequence_class = sequence_df["class"].iloc[0]
        frames = sequence_df["frame_index"]

        # Plot original features
        for col, feature in enumerate(FEATURES):
            ax = axes[row, col]
            ax.plot(
                frames,
                sequence_df[feature],
                linewidth=1.1,
            )
            ax.grid(True, alpha=0.3)

            if row == 0:
                ax.set_title(feature, fontsize=10)

            if row == len(SEQUENCES) - 1:
                ax.set_xlabel("Frame")

            if col == 0:
                ax.set_ylabel(
                    f"{sequence}\n({sequence_class})",
                    fontsize=9,
                )

        # Plot Random Forest fall probability
        ax = axes[row, -1]

        ax.plot(
            frames,
            sequence_df["fall_probability"],
            linewidth=1.2,
        )

        ax.axhline(
            0.5,
            linestyle="--",
            linewidth=1,
            label="Threshold = 0.5",
        )

        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)

        if row == 0:
            ax.set_title("Fall probability (RF)", fontsize=10)
            ax.legend(fontsize=8)

        if row == len(SEQUENCES) - 1:
            ax.set_xlabel("Frame")

    fig.suptitle(
        "Temporal Features and Out-of-Fold Fall Probabilities",
        fontsize=15,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.97])

    output_path = OUTPUT_DIR / "oof_temporal_analysis.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")

    print(f"Figure saved to: {output_path}")
    print(f"Sequences plotted: {merged['sequence_name'].nunique()}")
    print(f"Matched frames: {len(merged)}")

    plt.show()


if __name__ == "__main__":
    main()
