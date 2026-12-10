from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT_DIR / "data" / "processed" / "urfall_multimodal.csv"
IMAGE_ROOT = ROOT_DIR / "data" / "raw" / "ur_fall" / "sequences"
OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "visual_dataset.csv"


def main():
    df = pd.read_csv(CSV_PATH)

    required = {
        "sequence_name",
        "frame_index",
        "class",
        "posture_label",
    }

    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing CSV columns: {missing_columns}")

    df["binary_target"] = "no_fall"
    df.loc[
        (df["class"] == "fall")
        & (df["posture_label"].isin([0, 1])),
        "binary_target",
    ] = "fall"

    rows = []
    missing_images = []

    for _, row in df.iterrows():
        sequence_name = row["sequence_name"]
        frame_index = int(row["frame_index"])

        image_dir = IMAGE_ROOT / sequence_name / (
            f"{sequence_name}-cam0-rgb"
        )
        image_pattern = (
            f"{sequence_name}-cam0-rgb-{frame_index:03d}.*"
        )

        matches = list(image_dir.glob(image_pattern))
        if len(matches) != 1:
            missing_images.append(
                (sequence_name, frame_index, len(matches))
            )
            continue
        image_path = matches[0].relative_to(ROOT_DIR)

        rows.append({
            "sequence_name": sequence_name,
            "frame_index": frame_index,
            "image_path": str(image_path),
            "class": row["class"],
            "posture_label": row["posture_label"],
            "binary_target": (
                "fall"
                if row["class"] == "fall"
                and row["posture_label"] in [0, 1]
                else "no_fall"
            ),
        })
    if missing_images:
        print("Missing or ambiguous images:")
        for item in missing_images[:20]:
            print(item)
        raise RuntimeError(
            f"Found {len(missing_images)} missing/ambiguous images."
        )

    visual_df = pd.DataFrame(rows)

    if visual_df.duplicated(
        subset=["sequence_name", "frame_index"]
    ).any():
        raise RuntimeError("Duplicate sequence/frame entries found.")

    if visual_df["image_path"].duplicated().any():
        raise RuntimeError("An image is assigned to multiple rows.")

    visual_df.to_csv(OUTPUT_PATH, index=False)

    print("=== VISUAL DATASET INDEX ===")
    print(f"Total samples: {len(visual_df)}")
    print(f"Sequences: {visual_df['sequence_name'].nunique()}")
    print("\nTarget distribution:")
    print(visual_df["binary_target"].value_counts().to_string())

    print("\nSamples per original class:")
    print(
        visual_df.groupby(["class", "binary_target"])
        .size()
        .to_string()
    )

    print(f"\nSaved: {OUTPUT_PATH.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
