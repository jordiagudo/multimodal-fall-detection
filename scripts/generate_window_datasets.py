from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.models.tabular.utils import load_dataset
from src.models.tabular.windowing import generate_window_dataset


ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "windows"

WINDOW_SIZES = [5, 10, 15]
STRIDE = 1
MAX_GAP_MS = 50.0


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()

    print("=== WINDOW DATASET GENERATION ===")
    print(f"Original frames: {len(df)}")
    print(f"Original sequences: {df['sequence_name'].nunique()}")

    for window_size in WINDOW_SIZES:

        print(f"\nGenerating windows: size={window_size}, stride={STRIDE}")

        windows = generate_window_dataset(
            df,
            window_size=window_size,
            stride=STRIDE,
            max_gap_ms=MAX_GAP_MS,
        )

        output_path = (
            OUTPUT_DIR
            / f"windows_{window_size}frames_stride{STRIDE}.csv"
        )

        windows.to_csv(output_path, index=False)

        feature_columns = [
            column for column in windows.columns
            if column not in [
                "window_size",
                "window_start_frame",
                "window_end_frame",
                "window_start_ms",
                "window_end_ms",
                "window_duration_ms",
                "sequence_name",
                "class",
            ]
        ]

        missing_windows = (
            windows[feature_columns].isna().any(axis=1).sum()
        )

        print(f"Generated windows: {len(windows)}")
        print(f"Represented sequences: {windows['sequence_name'].nunique()}")
        print(f"ADL windows: {(windows['class'] == 'adl').sum()}")
        print(f"Fall windows: {(windows['class'] == 'fall').sum()}")
        print(f"Windows with missing features: {missing_windows}")
        print(f"Saved to: {output_path.relative_to(ROOT_DIR)}")

    print("\nAll window datasets generated successfully.")


if __name__ == "__main__":
    main()
