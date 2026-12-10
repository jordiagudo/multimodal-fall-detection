
import numpy as np
import pandas as pd

from src.models.tabular.utils import (
    GEOMETRIC_FEATURES,
    ACCELERATION_FEATURES,
    GROUP_COLUMN,
)

# Same sensor features used in A1 and A2.
FEATURES = GEOMETRIC_FEATURES + ACCELERATION_FEATURES

# Each feature produces six temporal statistics.
STATISTICS = ("mean", "std", "min", "max", "range", "slope")

TARGET_COLUMN = "binary_target"
MAX_GAP_MS = 50.0


def create_binary_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create the binary target used in A3.

    ADL frames and pre-fall frames (-1) are no_fall.
    Fall-transition (0) and post-fall (1) frames are fall.

    posture_label is used only to construct the target.
    It is never included among the model features.
    """
    required = {"class", "posture_label"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    result = df.copy()

    result[TARGET_COLUMN] = "no_fall"

    result.loc[
        (result["class"] == "fall")
        & result["posture_label"].isin([0, 1]),
        TARGET_COLUMN,
    ] = "fall"

    return result


def extract_window_features(window: pd.DataFrame) -> dict:
    """
    Extract six statistics for each sensor feature:
    mean, standard deviation, minimum, maximum, range and slope.

    Slope is computed against relative timestamps in seconds.
    Missing values are ignored when computing each statistic.
    """
    features = {}

    timestamps = (
        window["timestamp_ms"].to_numpy(dtype=float)
        - float(window["timestamp_ms"].iloc[0])
    ) / 1000.0

    for column in FEATURES:
        values = window[column].to_numpy(dtype=float)
        valid = np.isfinite(values)

        valid_values = values[valid]
        valid_times = timestamps[valid]

        if len(valid_values) == 0:
            statistics = {
                "mean": np.nan,
                "std": np.nan,
                "min": np.nan,
                "max": np.nan,
                "range": np.nan,
                "slope": np.nan,
            }

        else:
            statistics = {
                "mean": float(np.mean(valid_values)),
                "std": float(np.std(valid_values)),
                "min": float(np.min(valid_values)),
                "max": float(np.max(valid_values)),
                "range": float(
                    np.max(valid_values) - np.min(valid_values)
                ),
                "slope": np.nan,
            }

            if len(valid_values) >= 2 and len(np.unique(valid_times)) >= 2:
                statistics["slope"] = float(
                    np.polyfit(valid_times, valid_values, 1)[0]
                )

        for statistic, value in statistics.items():
            features[f"{column}_{statistic}"] = value

    return features


def generate_window_dataset(
    df: pd.DataFrame,
    window_size: int,
    stride: int = 1,
    max_gap_ms: float = MAX_GAP_MS,
) -> pd.DataFrame:
    """
    Generate causal sliding windows.

    The target of each window is the binary target of its final frame.
    Windows never cross sequence boundaries, missing frame indices
    or temporal gaps larger than max_gap_ms.
    """
    if window_size < 2:
        raise ValueError("window_size must be >= 2")

    if stride < 1:
        raise ValueError("stride must be >= 1")

    required = (
        FEATURES
        + [
            GROUP_COLUMN,
            "frame_index",
            "timestamp_ms",
            "class",
            "posture_label",
            TARGET_COLUMN,
        ]
    )

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    rows = []

    for sequence_name, sequence in df.groupby(GROUP_COLUMN):
        sequence = sequence.sort_values("frame_index").reset_index(drop=True)

        if sequence["class"].nunique() != 1:
            raise ValueError(
                f"Inconsistent original class in {sequence_name}"
            )

        for start in range(
            0,
            len(sequence) - window_size + 1,
            stride,
        ):
            window = sequence.iloc[start : start + window_size]

            frame_indices = window["frame_index"].to_numpy()
            timestamps = window["timestamp_ms"].to_numpy(dtype=float)

            # Require consecutive frame indices.
            if not np.all(np.diff(frame_indices) == 1):
                continue

            # Do not cross temporal discontinuities.
            if np.any(np.diff(timestamps) > max_gap_ms):
                continue

            # The label belongs to the final frame (causal prediction).
            final_frame = window.iloc[-1]

            row = extract_window_features(window)

            row.update({
                "window_size": window_size,
                "start_frame": int(frame_indices[0]),
                "end_frame": int(frame_indices[-1]),
                "start_timestamp_ms": float(timestamps[0]),
                "end_timestamp_ms": float(timestamps[-1]),
                "duration_ms": float(timestamps[-1] - timestamps[0]),
                GROUP_COLUMN: sequence_name,
                "class": final_frame["class"],
                "posture_label": final_frame["posture_label"],
                TARGET_COLUMN: final_frame[TARGET_COLUMN],
            })

            rows.append(row)

    result = pd.DataFrame(rows)

    if result.empty:
        raise ValueError(
            f"No windows generated for window_size={window_size}"
        )

    return result
