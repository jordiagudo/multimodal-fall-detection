import numpy as np
import pandas as pd

from src.models.tabular.utils import (
    GEOMETRIC_FEATURES,
    ACCELERATION_FEATURES,
    TARGET_COLUMN,
    GROUP_COLUMN,
)

FEATURES = GEOMETRIC_FEATURES + ACCELERATION_FEATURES

METADATA_COLUMNS = [
    "window_size",
    "window_start_frame",
    "window_end_frame",
    "window_start_ms",
    "window_end_ms",
    "window_duration_ms",
    "sequence_name",
    "class",
]


def extract_window_features(window):
    """Extract statistical and temporal features from one window."""

    features = {}

    timestamps = (
        window["timestamp_ms"].to_numpy(dtype=float) / 1000.0
    )

    # Relative time in seconds, starting at zero.
    times = timestamps - timestamps[0]

    for column in FEATURES:
        values = window[column].to_numpy(dtype=float)

        valid = np.isfinite(values)

        if valid.sum() == 0:
            features[f"{column}_mean"] = np.nan
            features[f"{column}_std"] = np.nan
            features[f"{column}_min"] = np.nan
            features[f"{column}_max"] = np.nan
            features[f"{column}_range"] = np.nan
            features[f"{column}_slope"] = np.nan
            continue

        valid_values = values[valid]
        valid_times = times[valid]

        features[f"{column}_mean"] = np.mean(valid_values)
        features[f"{column}_std"] = np.std(valid_values)
        features[f"{column}_min"] = np.min(valid_values)
        features[f"{column}_max"] = np.max(valid_values)
        features[f"{column}_range"] = (
            np.max(valid_values) - np.min(valid_values)
        )

        if len(valid_values) >= 2:
            slope = np.polyfit(
                valid_times,
                valid_values,
                deg=1,
            )[0]
        else:
            slope = np.nan

        features[f"{column}_slope"] = slope

    return features


def generate_window_dataset(
    df,
    window_size,
    stride=1,
    max_gap_ms=50.0,
):
    """
    Convert frame-level data into a window-level dataset.

    Windows never cross sequence boundaries or temporal gaps.
    """

    if window_size < 2:
        raise ValueError("window_size must be at least 2")

    if stride < 1:
        raise ValueError("stride must be at least 1")

    required = (
        FEATURES
        + [TARGET_COLUMN, GROUP_COLUMN, "frame_index", "timestamp_ms"]
    )

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    windows = []

    for sequence_name, group in df.groupby(GROUP_COLUMN):

        group = group.sort_values("frame_index").reset_index(drop=True)

        if group[TARGET_COLUMN].nunique() != 1:
            raise ValueError(
                f"Inconsistent labels in sequence {sequence_name}"
            )

        frame_indices = group["frame_index"].to_numpy()
        timestamps = group["timestamp_ms"].to_numpy(dtype=float)

        for start in range(
            0,
            len(group) - window_size + 1,
            stride,
        ):

            end = start + window_size
            window = group.iloc[start:end]

            frame_diffs = np.diff(frame_indices[start:end])
            time_diffs = np.diff(timestamps[start:end])

            # Do not create windows across missing frames or large gaps.
            if not np.all(frame_diffs == 1):
                continue

            if not np.all(time_diffs <= max_gap_ms):
                continue

            row = extract_window_features(window)

            row.update({
                "window_size": window_size,
                "window_start_frame": int(frame_indices[start]),
                "window_end_frame": int(frame_indices[end - 1]),
                "window_start_ms": float(timestamps[start]),
                "window_end_ms": float(timestamps[end - 1]),
                "window_duration_ms": float(
                    timestamps[end - 1] - timestamps[start]
                ),
                GROUP_COLUMN: sequence_name,
                TARGET_COLUMN: window[TARGET_COLUMN].iloc[0],
            })

            windows.append(row)

    return pd.DataFrame(windows)
