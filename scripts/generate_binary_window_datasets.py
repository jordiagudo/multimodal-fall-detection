
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.models.tabular.utils import DATASET_PATH
from src.models.binary.windowed.windowing import (
    create_binary_target,
    generate_window_dataset,
)

OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "binary_windows"

WINDOW_SIZES = [5, 10, 15]
STRIDE = 1
MAX_GAP_MS = 50.0


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATASET_PATH)
    df = create_binary_target(df)

    print("=== A3.2 BINARY WINDOW GENERATION ===")
    print(f"Original frames: {len(df)}")
    print(f"Original sequences: {df['sequence_name'].nunique()}")

    print("\n=== FRAME-LEVEL TARGET DISTRIBUTION ===")
    print(df["binary_target"].value_counts().to_string())

    for window_size in WINDOW_SIZES:
        windows = generate_window_dataset(
            df,
            window_size=window_size,
            stride=STRIDE,
            max_gap_ms=MAX_GAP_MS,
        )

        output_path = (
            OUTPUT_DIR
            / f"binary_windows_{window_size}frames_stride{STRIDE}.csv"
        )

        windows.to_csv(output_path, index=False)

        print(f"\n=== WINDOW SIZE: {window_size} ===")
        print(f"Windows: {len(windows)}")
        print(f"Sequences: {windows['sequence_name'].nunique()}")

        print("\nTarget distribution:")
        print(windows["binary_target"].value_counts().to_string())

        print("\nTarget by final posture:")
        print(
            windows.groupby(
                ["class", "posture_label", "binary_target"]
            ).size().to_string()
        )

        print(f"\nSaved: {output_path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
