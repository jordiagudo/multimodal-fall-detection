#!/usr/bin/env python3

"""

Merge del data.csv juntament amb el csv de extracted features que proporcion l'autor de UR Fall

"""

import csv
from collections import defaultdict
from pathlib import Path


# Dataset structure
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "ur_fall"
FEATURES_DIR = DATASET_ROOT / "provided_features"
SEQUENCES_DIR = DATASET_ROOT / "sequences"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

# The authors' feature CSV files do not contain a header.
FEATURE_COLUMNS = [
    "sequence_name",
    "frame_index",
    "posture_label",
    "HeightWidthRatio",
    "MajorMinorRatio",
    "BoundingBoxOccupancy",
    "MaxStdXZ",
    "HHmaxRatio",
    "H_mm",
    "D_mm",
    "P40",
]

OUTPUT_COLUMNS = FEATURE_COLUMNS + ["timestamp_ms"]


def read_data_csv(csv_path):
    """Read frame index and timestamp from a sequence's data.csv."""

    frame_timestamps = {}

    with csv_path.open("r", newline="") as file:
        reader = csv.reader(file)

        for line_number, row in enumerate(reader, start=1):
            if not row:
                continue

            if len(row) not in (2, 3):
                raise ValueError(
                    f"Unexpected number of columns in {csv_path}, "
                    f"line {line_number}: found {len(row)}"
                )

            frame_index = int(row[0])
            timestamp_ms = int(row[1])

            if frame_index in frame_timestamps:
                raise ValueError(
                    f"Duplicate frame {frame_index} in {csv_path}"
                )

            frame_timestamps[frame_index] = timestamp_ms

    return frame_timestamps


def merge_class_features(class_name):
    """Merge all sequences belonging to one class."""

    features_filename = f"urfall-cam0-{class_name}.csv"
    features_path = FEATURES_DIR / features_filename

    if not features_path.exists():
        raise FileNotFoundError(f"Features file not found: {features_path}")

    # Group feature rows by sequence.
    sequences = defaultdict(list)

    with features_path.open("r", newline="") as file:
        reader = csv.reader(file)

        for line_number, row in enumerate(reader, start=1):
            if not row:
                continue

            if len(row) != len(FEATURE_COLUMNS):
                raise ValueError(
                    f"Unexpected number of columns in {features_path}, "
                    f"line {line_number}: found {len(row)}, "
                    f"expected {len(FEATURE_COLUMNS)}"
                )

            feature = dict(zip(FEATURE_COLUMNS, row))
            sequence_name = feature["sequence_name"]
            frame_index = int(feature["frame_index"])

            sequences[sequence_name].append((frame_index, feature))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{class_name}_visual_features.csv"

    total_features = 0
    total_merged = 0

    with output_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()

        for sequence_name, features in sorted(sequences.items()):

            # Prevent unexpected paths in sequence names.
            if Path(sequence_name).name != sequence_name:
                raise ValueError(f"Invalid sequence name: {sequence_name}")

            data_path = (
                SEQUENCES_DIR
                / sequence_name
                / f"{sequence_name}-data.csv"
            )

            if not data_path.exists():
                raise FileNotFoundError(
                    f"Missing data.csv for sequence {sequence_name}: "
                    f"{data_path}"
                )

            frame_timestamps = read_data_csv(data_path)

            seen_frames = set()

            for frame_index, feature in features:

                if frame_index in seen_frames:
                    raise ValueError(
                        f"Duplicate feature frame {frame_index} "
                        f"in sequence {sequence_name}"
                    )

                seen_frames.add(frame_index)

                if frame_index not in frame_timestamps:
                    raise ValueError(
                        f"Feature frame {frame_index} in {sequence_name} "
                        f"has no corresponding entry in {data_path}"
                    )

                merged_row = feature.copy()
                merged_row["timestamp_ms"] = (
                    frame_timestamps[frame_index]
                )

                writer.writerow(merged_row)
                total_merged += 1

            total_features += len(features)

            print(
                f"{sequence_name}: "
                f"{len(features)} feature frames matched"
            )

    if total_features != total_merged:
        raise RuntimeError(
            f"Row count mismatch for {class_name}: "
            f"{total_features} features, {total_merged} merged"
        )

    print(f"\n{class_name.upper()} completed")
    print(f"Feature rows: {total_features}")
    print(f"Merged rows:  {total_merged}")
    print(f"Output:       {output_path}")


def main():
    merge_class_features("falls")
    print()
    merge_class_features("adls")


if __name__ == "__main__":
    main()
