
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_PATH = (
    ROOT_DIR / "data" / "processed" / "urfall_multimodal.csv"
)

GEOMETRIC_FEATURES = [
    "HeightWidthRatio",
    "MajorMinorRatio",
    "BoundingBoxOccupancy",
    "MaxStdXZ",
    "HHmaxRatio",
    "H_mm",
    "D_mm",
    "P40",
]

ACCELERATION_FEATURES = [
    "SV_total",
    "Ax",
    "Ay",
    "Az",
]

TARGET_COLUMN = "class"
GROUP_COLUMN = "sequence_name"


def load_dataset():
    """Load and validate the processed UR Fall dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    required_columns = (
        GEOMETRIC_FEATURES
        + ACCELERATION_FEATURES
        + [TARGET_COLUMN, GROUP_COLUMN]
    )

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    return df


def inspect_dataset(df):
    """Print a concise dataset summary."""

    print("\n=== DATASET SUMMARY ===")

    print(f"Samples: {len(df)}")
    print(f"Sequences: {df[GROUP_COLUMN].nunique()}")

    print("\nClass distribution:")
    print(df[TARGET_COLUMN].value_counts())

    print("\nSequences per class:")
    print(
        df.groupby(TARGET_COLUMN)[GROUP_COLUMN].nunique()
    )

    print("\nMissing values:")
    print(
        df[GEOMETRIC_FEATURES + ACCELERATION_FEATURES]
        .isna()
        .sum()
    )

    print("\nFeatures loaded successfully.")
