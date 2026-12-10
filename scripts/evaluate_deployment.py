import json
import time
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

from src.models.binary.train import create_binary_target
from src.models.deployment.inference import FallDetector

A_DATA_PATH = ROOT_DIR / "data/processed/urfall_multimodal.csv"
B_DATA_PATH = ROOT_DIR / "data/processed/visual_dataset.csv"
SPLIT_PATH = ROOT_DIR / "data/splits/deployment_split.json"

OUTPUT_DIR = ROOT_DIR / "experiments/deployment"


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate_frames(y_true, probabilities, predictions):
    y_binary = (y_true == "fall").astype(int)
    pred_binary = (predictions == "fall").astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_binary, pred_binary, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, pos_label="fall",
                            zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, pos_label="fall",
                         zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, pos_label="fall",
                     zero_division=0)
        ),
        "pr_auc": float(average_precision_score(y_binary, probabilities)),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
    }


def evaluate_sequences(df, prediction_column):
    results = []

    for sequence, group in df.groupby("sequence_name", sort=False):
        group = group.sort_values("frame_index")
        is_fall_sequence = group["class"].iloc[0] == "fall"

        predicted = group[prediction_column] == "fall"

        result = {
            "sequence_name": sequence,
            "class": group["class"].iloc[0],
            "frames": len(group),
            "positive_frames": int(predicted.sum()),
        }

        if is_fall_sequence:
            transition = group["posture_label"] == 0
            post_fall = group["posture_label"] == 1
            pre_fall = group["posture_label"] == -1

            transition_hits = predicted & transition
            valid_hits = predicted & (transition | post_fall)

            transition_detected = bool(transition_hits.any())
            fall_detected = bool(valid_hits.any())

            transition_start = group.loc[
                transition, "timestamp_ms"
            ].min()

            # Ignore predictions before the actual transition.
            after_transition = group[
                (group["timestamp_ms"] >= transition_start)
                & predicted
            ]

            if len(after_transition):
                first_detection = after_transition.iloc[0]
                latency = float(
                    first_detection["timestamp_ms"] - transition_start
                )

                if first_detection["posture_label"] == 0:
                    detection_phase = "transition"
                else:
                    detection_phase = "post_fall"
            else:
                latency = None
                detection_phase = "missed"

            result.update({
                "fall_detected": fall_detected,
                "transition_detected": transition_detected,
                "latency_ms": latency,
                "detection_phase": detection_phase,
                "pre_fall_false_positive_frames": int(
                    (predicted & pre_fall).sum()
                ),
                "transition_frames_detected": int(transition_hits.sum()),
            })

        else:
            result.update({
                "false_alarm": bool(predicted.any()),
                "false_alarm_frames": int(predicted.sum()),
            })

        results.append(result)

    return pd.DataFrame(results)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(SPLIT_PATH) as f:
        split = json.load(f)

    test_sequences = split["test_sequences"]

    # Load and reconstruct the exact binary target used in training.
    df_a = pd.read_csv(A_DATA_PATH)
    df_a["binary_target"] = create_binary_target(df_a)

    df_b = pd.read_csv(B_DATA_PATH)

    # Restrict both modalities to the deployment test sequences.
    df_a = df_a[df_a["sequence_name"].isin(test_sequences)].copy()
    df_b = df_b[df_b["sequence_name"].isin(test_sequences)].copy()

    # Check that both modalities contain exactly the same frames.
    keys = ["sequence_name", "frame_index"]

    alignment = df_a[keys].merge(
        df_b[keys],
        on=keys,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    if not (alignment["_merge"] == "both").all():
        raise ValueError("The two modalities are not frame-aligned.")

    # Check that the metadata and targets also agree.
    metadata = df_a[
        keys + ["class", "posture_label", "binary_target"]
    ].merge(
        df_b[
            keys + ["class", "posture_label", "binary_target"]
        ],
        on=keys,
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )

    for column in ["class", "posture_label", "binary_target"]:
        if not (
            metadata[f"{column}_a"] == metadata[f"{column}_b"]
        ).all():
            raise ValueError(f"Metadata mismatch in {column}.")

    # Attach image paths to the tabular dataset.
    df = df_a.merge(
        df_b[keys + ["image_path"]],
        on=keys,
        how="inner",
        validate="one_to_one",
    )

    sequence_order = {name: i for i, name in enumerate(test_sequences)}

    df["_sequence_order"] = df["sequence_name"].map(sequence_order)
    df = df.sort_values(
        ["_sequence_order", "frame_index"]
    ).reset_index(drop=True)

    images = [
        str((ROOT_DIR / path).resolve())
        if not Path(path).is_absolute()
        else path
        for path in df["image_path"]
    ]

    missing_images = [path for path in images if not Path(path).is_file()]
    if missing_images:
        raise FileNotFoundError(
            f"Missing image files, first example: {missing_images[0]}"
        )

    print("=== DEPLOYMENT EVALUATION ===")
    print("Test sequences:", len(test_sequences))
    print("Test frames:", len(df))
    print("Fall sequences:", (df.groupby("sequence_name")["class"]
                              .first() == "fall").sum())
    print("ADL sequences:", (df.groupby("sequence_name")["class"]
                             .first() == "adl").sum())
    print("Frame alignment: OK")

    detector = FallDetector()

    features = df[detector.features_a]
    y_true = df["binary_target"].to_numpy()

    # Model A
    synchronize(detector.device)
    start = time.perf_counter()
    probabilities_a, predictions_a = detector.predict_a_batch(features)
    synchronize(detector.device)
    time_a = time.perf_counter() - start

    # Model B
    synchronize(detector.device)
    start = time.perf_counter()
    probabilities_b, predictions_b = detector.predict_b_batch(
        images, batch_size=64
    )
    synchronize(detector.device)
    time_b = time.perf_counter() - start

    # Model C: complete late-fusion inference.
    synchronize(detector.device)
    start = time.perf_counter()
    probabilities_c, predictions_c = detector.predict_c_batch(
        features, images, batch_size=64
    )
    synchronize(detector.device)
    time_c = time.perf_counter() - start

    # Check that C uses exactly the same A/B predictions.
    expected_c = (
        detector.fusion_weight_a * probabilities_a
        + detector.fusion_weight_b * probabilities_b
    )

    if not np.allclose(probabilities_c, expected_c, atol=1e-6):
        raise ValueError("Unexpected Model C fusion probabilities.")

    df["prediction_A"] = predictions_a
    df["prediction_B"] = predictions_b
    df["prediction_C"] = predictions_c

    df["probability_A"] = probabilities_a
    df["probability_B"] = probabilities_b
    df["probability_C"] = probabilities_c

    # Frame-level metrics.
    metrics = {}

    for model in ["A", "B", "C"]:
        metrics[model] = evaluate_frames(
            y_true,
            df[f"probability_{model}"].to_numpy(),
            df[f"prediction_{model}"].to_numpy(),
        )

    # Sequence-level metrics and detection latency.
    sequence_results = {}

    for model in ["A", "B", "C"]:
        results = evaluate_sequences(df, f"prediction_{model}")
        sequence_results[model] = results

        fall_results = results[results["class"] == "fall"]
        adl_results = results[results["class"] == "adl"]

        detected_falls = int(fall_results["fall_detected"].sum())
        transition_detections = int(
            fall_results["transition_detected"].sum()
        )
        false_alarm_sequences = int(adl_results["false_alarm"].sum())

        latencies = fall_results["latency_ms"].dropna()

        metrics[model].update({
            "fall_sequences_detected": detected_falls,
            "fall_sequences_total": len(fall_results),
            "transition_sequences_detected": transition_detections,
            "adl_sequences_with_false_alarm": false_alarm_sequences,
            "adl_sequences_total": len(adl_results),
            "mean_detection_latency_ms": (
                float(latencies.mean()) if len(latencies) else None
            ),
            "median_detection_latency_ms": (
                float(latencies.median()) if len(latencies) else None
            ),
        })

    # Runtime measurements include image loading, transforms and inference.
    runtime = {}

    for model, elapsed in [
        ("A", time_a),
        ("B", time_b),
        ("C", time_c),
    ]:
        runtime[model] = {
            "total_seconds": elapsed,
            "milliseconds_per_frame": elapsed / len(df) * 1000,
            "frames_per_second": len(df) / elapsed,
        }

    # Save detailed frame predictions.
    prediction_columns = [
        "sequence_name", "frame_index", "timestamp_ms",
        "class", "posture_label", "binary_target",
        "prediction_A", "probability_A",
        "prediction_B", "probability_B",
        "prediction_C", "probability_C",
    ]

    df[prediction_columns].to_csv(
        OUTPUT_DIR / "deployment_predictions.csv",
        index=False,
    )

    # Save sequence-level results.
    for model, results in sequence_results.items():
        results.to_csv(
            OUTPUT_DIR / f"sequence_results_{model}.csv",
            index=False,
        )

    report = {
        "test_sequences": test_sequences,
        "test_frames": len(df),
        "threshold": detector.threshold,
        "fusion_weights": {
            "A": detector.fusion_weight_a,
            "B": detector.fusion_weight_b,
        },
        "frame_metrics": metrics,
        "runtime": runtime,
    }

    with open(OUTPUT_DIR / "deployment_metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    # Print concise results.
    print("\n=== FRAME-LEVEL METRICS ===")
    for model, values in metrics.items():
        print(f"\nModel {model}")
        for key in [
            "accuracy", "precision", "recall", "f1", "pr_auc",
            "true_positives", "false_positives",
            "false_negatives", "true_negatives",
        ]:
            print(f"{key}: {values[key]}")

    print("\n=== SEQUENCE-LEVEL RESULTS ===")
    for model, values in metrics.items():
        print(f"\nModel {model}")
        print(
            "Falls detected:",
            f"{values['fall_sequences_detected']}/"
            f"{values['fall_sequences_total']}",
        )
        print(
            "Detected during transition:",
            f"{values['transition_sequences_detected']}/"
            f"{values['fall_sequences_total']}",
        )
        print(
            "ADL sequences with false alarms:",
            f"{values['adl_sequences_with_false_alarm']}/"
            f"{values['adl_sequences_total']}",
        )
        print(
            "Mean detection latency:",
            values["mean_detection_latency_ms"],
            "ms",
        )
        print(
            "Median detection latency:",
            values["median_detection_latency_ms"],
            "ms",
        )

    print("\n=== INFERENCE RUNTIME ===")
    for model, values in runtime.items():
        print(f"\nModel {model}")
        print(f"Total: {values['total_seconds']:.3f} s")
        print(
            f"Per frame: {values['milliseconds_per_frame']:.3f} ms"
        )
        print(f"Throughput: {values['frames_per_second']:.2f} FPS")

    print("\nSaved results to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
