
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parents[1]

A1_PATH = ROOT_DIR / "experiments/tabular/results/oof_predictions.csv"
A2_PATH = ROOT_DIR / "experiments/tabular/a2/results/oof_predictions.csv"
DATA_PATH = ROOT_DIR / "data/processed/urfall_multimodal.csv"

OUTPUT_DIR = ROOT_DIR / "experiments/tabular/a2/analysis"
OUTPUT_PATH = OUTPUT_DIR / "temporal_probabilities.png"

SEQUENCES = [
    "adl-31",
    "adl-38",
    "fall-03",
    "fall-17",
    "fall-18",
]

WINDOW_SIZES = [5, 10, 15]


def load_predictions():
    a1 = pd.read_csv(A1_PATH)
    a2 = pd.read_csv(A2_PATH)
    data = pd.read_csv(DATA_PATH)

    # Keep only our reference configuration.
    a1 = a1[
        (a1["model"] == "random_forest")
        & (a1["feature_set"] == "combined")
    ].copy()

    a2 = a2[
        (a2["model"] == "random_forest")
        & (a2["feature_set"] == "combined")
    ].copy()

    # Recover the original timestamps for A1.
    timestamps = data[
        ["sequence_name", "frame_index", "timestamp_ms"]
    ].copy()

    a1 = a1.merge(
        timestamps,
        on=["sequence_name", "frame_index"],
        how="left",
        validate="many_to_one",
    )

    if a1["timestamp_ms"].isna().any():
        raise ValueError("Some A1 predictions have no matching timestamp.")

    # Use the same temporal origin for A1 and A2.
    sequence_starts = (
        data.groupby("sequence_name")["timestamp_ms"]
        .min()
    )

    a1["time_seconds"] = (
        a1["timestamp_ms"]
        - a1["sequence_name"].map(sequence_starts)
    ) / 1000.0

    # Place each A2 prediction at the midpoint of its window.
    a2["window_midpoint_ms"] = (
        a2["window_start_ms"] + a2["window_end_ms"]
    ) / 2.0

    a2["time_seconds"] = (
        a2["window_midpoint_ms"]
        - a2["sequence_name"].map(sequence_starts)
    ) / 1000.0

    return a1, a2


def plot_sequence(ax, sequence, a1, a2):
    a1_seq = a1[a1["sequence_name"] == sequence].sort_values(
        "time_seconds"
    )

    ax.plot(
        a1_seq["time_seconds"],
        a1_seq["fall_probability"],
        label="A1 - frame",
        linewidth=1.5,
        alpha=0.85,
    )

    for window_size in WINDOW_SIZES:
        a2_seq = a2[
            (a2["sequence_name"] == sequence)
            & (a2["window_size"] == window_size)
        ].sort_values("time_seconds")

        # Scatter only: no artificial interpolation between windows.
        ax.scatter(
            a2_seq["time_seconds"],
            a2_seq["fall_probability"],
            label=f"A2 - W{window_size}",
            s=13,
            alpha=0.65,
        )

    true_class = a1_seq["class"].iloc[0]

    ax.axhline(
        0.5,
        linestyle="--",
        linewidth=1,
        color="grey",
        alpha=0.8,
    )

    ax.set_title(f"{sequence.upper()} — true class: {true_class}")
    ax.set_ylabel("Fall probability")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, alpha=0.2)


def main():
    a1, a2 = load_predictions()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        len(SEQUENCES),
        1,
        figsize=(14, 16),
        sharey=True,
    )

    for ax, sequence in zip(axes, SEQUENCES):
        plot_sequence(ax, sequence, a1, a2)

    axes[-1].set_xlabel("Time since sequence start (seconds)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
    )

    fig.suptitle(
        "A1 vs A2 — Temporal fall probability",
        fontsize=15,
        y=0.995,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.97])

    fig.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight")
    plt.show()

    print(f"\nSaved plot to: {OUTPUT_PATH}")

    print("\n=== PREDICTION COUNTS ===")
    for sequence in SEQUENCES:
        n_a1 = len(a1[a1["sequence_name"] == sequence])
        print(f"{sequence}: A1={n_a1}", end="")

        for window_size in WINDOW_SIZES:
            n_a2 = len(
                a2[
                    (a2["sequence_name"] == sequence)
                    & (a2["window_size"] == window_size)
                ]
            )
            print(f" | W{window_size}={n_a2}", end="")

        print()


if __name__ == "__main__":
    main()
