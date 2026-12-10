
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT_DIR / "data" / "processed" / "urfall_multimodal.csv"
OUTPUT_DIR = ROOT_DIR / "experiments" / "tabular" / "figures"

# Sequences selected from the cross-validation error analysis
SEQUENCES = [
    "adl-31",
    "adl-32",
    "adl-38",
    "fall-03",
    "fall-07",
    "fall-09",
    "fall-18",
]

# Features to visualize
FEATURES = [
    "HeightWidthRatio",
    "HHmaxRatio",
    "H_mm",
    "D_mm",
    "SV_total",
]

def main():
    df = pd.read_csv(DATASET_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Check that all required columns are available
    required_columns = [
        "sequence_name",
        "frame_index",
        "class",
    ] + FEATURES

    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    # Keep only the selected sequences
    selected = df[df["sequence_name"].isin(SEQUENCES)].copy()

    # Create a grid: one row per sequence, one column per feature
    fig, axes = plt.subplots(
        nrows=len(SEQUENCES),
        ncols=len(FEATURES),
        figsize=(18, 17),
        sharex="row",
    )

    for row, sequence in enumerate(SEQUENCES):
        sequence_df = selected[
            selected["sequence_name"] == sequence
        ].sort_values("frame_index")

        if sequence_df.empty:
            print(f"Warning: sequence {sequence} not found")
            continue

        sequence_class = sequence_df["class"].iloc[0]

        for col, feature in enumerate(FEATURES):
            ax = axes[row, col]

            ax.plot(
                sequence_df["frame_index"],
                sequence_df[feature],
                linewidth=1.2,
            )

            ax.grid(True, alpha=0.3)

            if row == 0:
                ax.set_title(feature, fontsize=11)

            if col == 0:
                ax.set_ylabel(
                    f"{sequence}\n({sequence_class})",
                    fontsize=10,
                )

            if row == len(SEQUENCES) - 1:
                ax.set_xlabel("Frame index")

    fig.suptitle(
        "Temporal Feature Analysis – Selected UR Fall Sequences",
        fontsize=15,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.97])

    output_path = OUTPUT_DIR / "problematic_sequences_temporal.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")

    print(f"Figure saved to: {output_path}")

    plt.show()


if __name__ == "__main__":
    main()
