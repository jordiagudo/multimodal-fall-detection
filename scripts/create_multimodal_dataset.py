"""

El super merge

"""

from pathlib import Path

import pandas as pd


# Resolve paths relative to the repository root
ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

FALLS_FILE = PROCESSED_DIR / "falls_visual_features.csv"
ADLS_FILE = PROCESSED_DIR / "adls_visual_features.csv"
OUTPUT_FILE = PROCESSED_DIR / "urfall_multimodal.csv"


def load_dataset(path, class_label):
    """Load a merged dataset and assign its binary class label."""

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path)

    df["class"] = class_label
    return df


def main():
    print("Creating unified UR Fall multimodal dataset...\n")

    falls = load_dataset(FALLS_FILE, "fall")
    adls = load_dataset(ADLS_FILE, "adl")

    print(f"Fall samples: {len(falls)}")
    print(f"ADL samples: {len(adls)}")

    # Combine both classes
    df = pd.concat([falls, adls], ignore_index=True)

    # Define a consistent column order
    columns = [
        "sequence_name",
        "frame_index",
        "class",
        "posture_label",
        "HeightWidthRatio",
        "MajorMinorRatio",
        "BoundingBoxOccupancy",
        "MaxStdXZ",
        "HHmaxRatio",
        "H_mm",
        "D_mm",
        "P40",
        "timestamp_ms",
        "SV_total",
        "Ax",
        "Ay",
        "Az",
    ]

    missing_columns = set(columns) - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df = df[columns]

    # Validate sequence/frame uniqueness
    duplicates = df.duplicated(
        subset=["sequence_name", "frame_index"]
    ).sum()

    if duplicates:
        raise ValueError(
            f"Found {duplicates} duplicated sequence/frame pairs."
        )

    # Save the unified dataset
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"\nDataset saved to: {OUTPUT_FILE.relative_to(ROOT_DIR)}")
    print(f"Total samples: {len(df)}")

    print("\nClass distribution:")
    print(df["class"].value_counts().to_string())

    print("\nNumber of sequences per class:")
    print(
        df.groupby("class")["sequence_name"]
        .nunique()
        .to_string()
    )

    print("\nMissing values:")
    print(df.isna().sum().to_string())

    print("\nDataset creation completed successfully.")


if __name__ == "__main__":
    main()
