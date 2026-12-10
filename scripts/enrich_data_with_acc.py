
#!/usr/bin/env python3

"""

Complete the data files with the accelerometer data provided by the UR Fall authors.

"""

import csv
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEQUENCES_DIR = PROJECT_ROOT / "data" / "raw" / "ur_fall" / "sequences"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "sequences"

OUTPUT_COLUMNS = [
    "frame_index",
    "timestamp_ms",
    "SV_total",
    "Ax",
    "Ay",
    "Az",
]



def read_acc_csv(csv_path):
    """Read accelerometer data and average samples with identical timestamps."""

    timestamps = []
    sv_total = []
    ax_values = []
    ay_values = []
    az_values = []

    with csv_path.open("r", newline="") as file:
        reader = csv.reader(file)

        for line_number, row in enumerate(reader, start=1):
            if not row:
                continue

            if len(row) != 5:
                raise ValueError(
                    f"Unexpected number of columns in {csv_path}, "
                    f"line {line_number}: found {len(row)}, expected 5"
                )

            # Original column order: timestamp, SV_total, Ax, Az, Ay
            timestamps.append(float(row[0]))
            sv_total.append(float(row[1]))
            ax_values.append(float(row[2]))
            az_values.append(float(row[3]))
            ay_values.append(float(row[4]))

    timestamps = np.asarray(timestamps)
    sv_total = np.asarray(sv_total)
    ax_values = np.asarray(ax_values)
    ay_values = np.asarray(ay_values)
    az_values = np.asarray(az_values)

    if len(timestamps) < 2:
        raise ValueError(f"Not enough accelerometer samples in {csv_path}")

    # Check that timestamps are ordered.
    if not np.all(np.diff(timestamps) >= 0):
        raise ValueError(
            f"Accelerometer timestamps are not ordered: {csv_path}"
        )

    # Group samples with identical timestamps and calculate their mean.
    unique_timestamps, inverse_indices, counts = np.unique(
        timestamps,
        return_inverse=True,
        return_counts=True,
    )

    def average_by_timestamp(values):
        sums = np.bincount(inverse_indices, weights=values)
        return sums / counts

    sv_total = average_by_timestamp(sv_total)
    ax_values = average_by_timestamp(ax_values)
    ay_values = average_by_timestamp(ay_values)
    az_values = average_by_timestamp(az_values)

    duplicated_samples = len(timestamps) - len(unique_timestamps)

    if duplicated_samples > 0:
        print(
            f"  {csv_path.parent.name}: "
            f"{duplicated_samples} duplicate timestamps averaged"
        )

    return (
        unique_timestamps,
        sv_total,
        ax_values,
        ay_values,
        az_values,
    )



def process_sequence(sequence_dir):
    """Enrich the camera data of one sequence."""

    sequence_name = sequence_dir.name

    data_path = sequence_dir / f"{sequence_name}-data.csv"
    acc_path = sequence_dir / f"{sequence_name}-acc.csv"

    if not data_path.exists():
        raise FileNotFoundError(f"Missing data file: {data_path}")

    if not acc_path.exists():
        raise FileNotFoundError(f"Missing accelerometer file: {acc_path}")

    acc_timestamps, acc_sv, acc_ax, acc_ay, acc_az = read_acc_csv(acc_path)

    # Read camera frame information.
    frames = []

    with data_path.open("r", newline="") as file:
        reader = csv.reader(file)

        for line_number, row in enumerate(reader, start=1):
            if not row:
                continue

            if len(row) not in (2, 3):
                raise ValueError(
                    f"Unexpected number of columns in {data_path}, "
                    f"line {line_number}: found {len(row)}"
                )

            frame_index = int(row[0])
            timestamp_ms = float(row[1])

            existing_sv = float(row[2]) if len(row) == 3 else None

            frames.append((frame_index, timestamp_ms, existing_sv))

    if not frames:
        raise ValueError(f"No frames found in {data_path}")

    frame_timestamps = np.asarray([frame[1] for frame in frames])

    if not np.all(np.diff(frame_timestamps) > 0):
        raise ValueError(
            f"Camera timestamps are not strictly increasing: {data_path}"
        )

    # Identify frames covered by the accelerometer.
    covered_frames = (
        (frame_timestamps >= acc_timestamps.min())
        & (frame_timestamps <= acc_timestamps.max())
    )

    missing_frames = np.count_nonzero(~covered_frames)

    # Linear interpolation at each camera timestamp.
    # Values outside accelerometer coverage are marked as missing.
    interpolated_sv = np.interp(
        frame_timestamps, acc_timestamps, acc_sv
    )
    interpolated_ax = np.interp(
        frame_timestamps, acc_timestamps, acc_ax
    )
    interpolated_ay = np.interp(
        frame_timestamps, acc_timestamps, acc_ay
    )
    interpolated_az = np.interp(
        frame_timestamps, acc_timestamps, acc_az
    )

    # np.interp clamps outside values to the nearest endpoint.
    # Replace those artificial endpoint values with NaN.
    for values in (
        interpolated_sv,
        interpolated_ax,
        interpolated_ay,
        interpolated_az,
    ):
        values[~covered_frames] = np.nan

    is_fall = sequence_name.startswith("fall-")

    output_path = (
        OUTPUT_DIR / sequence_name / f"{sequence_name}-data.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()

        for i, (frame_index, timestamp_ms, existing_sv) in enumerate(frames):

            # Falls already contain an interpolated SV_total.
            # ADLs need it to be added.
            final_sv = (
                existing_sv if is_fall else interpolated_sv[i]
            )

            writer.writerow({
                "frame_index": frame_index,
                "timestamp_ms": timestamp_ms,
                "SV_total": (
                    final_sv
                    if final_sv is not None and not np.isnan(final_sv)
                    else None
                ),
                "Ax": (
                    interpolated_ax[i]
                    if not np.isnan(interpolated_ax[i])
                    else None
                ),
                "Ay": (
                    interpolated_ay[i]
                    if not np.isnan(interpolated_ay[i])
                    else None
                ),
                "Az": (
                    interpolated_az[i]
                    if not np.isnan(interpolated_az[i])
                    else None
                ),
            })

    # Compare the existing fall SV_total against our interpolation.
    if is_fall:
        differences = [
            abs(frame[2] - interpolated_sv[i])
            for i, frame in enumerate(frames)
        ]
        max_sv_difference = max(differences)
        sv_info = f" | max SV difference: {max_sv_difference:.6f}"
    else:
        sv_info = ""

    print(
        f"{sequence_name}: {len(frames)} frames processed"
        f"{sv_info}"
    )

    if missing_frames > 0:
        print(
            f"  WARNING: {missing_frames} frames without "
            f"accelerometer coverage"
        )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sequence_dirs = sorted(
        path for path in SEQUENCES_DIR.iterdir()
        if path.is_dir()
        and path.name.startswith(("fall-", "adl-"))
    )

    if not sequence_dirs:
        raise RuntimeError(f"No sequences found in {SEQUENCES_DIR}")

    print(f"Found {len(sequence_dirs)} sequences\n")

    for sequence_dir in sequence_dirs:
        process_sequence(sequence_dir)

    print("\nAll sequences processed successfully.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
