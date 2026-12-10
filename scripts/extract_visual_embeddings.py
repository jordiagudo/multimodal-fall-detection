from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights


ROOT_DIR = Path(__file__).resolve().parents[1]

INPUT_CSV = ROOT_DIR / "data" / "processed" / "visual_dataset.csv"
OUTPUT_FILE = (
    ROOT_DIR / "data" / "processed"
    / "visual_embeddings_resnet18.npz"
)

BATCH_SIZE = 64
NUM_WORKERS = 4


class VisualDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        image_path = ROOT_DIR / row["image_path"]

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        return index, image


def main():
    print("=== RESNET18 VISUAL FEATURE EXTRACTION ===")

    df = pd.read_csv(INPUT_CSV)

    print(f"Samples: {len(df)}")
    print(f"Sequences: {df['sequence_name'].nunique()}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load pretrained ResNet18 weights.
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)

    # Replace the final classification layer with an identity layer.
    # The output is now a 512-dimensional embedding.
    model.fc = nn.Identity()

    model = model.to(device)
    model.eval()

    # Use the preprocessing associated with the pretrained weights.
    transform = weights.transforms()

    dataset = VisualDataset(df, transform)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    embedding_batches = []

    with torch.inference_mode():
        for batch_idx, (indices, images) in enumerate(loader):
            images = images.to(
                device,
                non_blocking=True,
            )

            embeddings = model(images)

            embedding_batches.append(
                embeddings.cpu().numpy()
            )

            if (batch_idx + 1) % 20 == 0:
                processed = min(
                    (batch_idx + 1) * BATCH_SIZE,
                    len(dataset),
                )
                print(
                    f"Processed {processed}/{len(dataset)} images"
                )

    embeddings = np.concatenate(
        embedding_batches,
        axis=0,
    )

    if embeddings.shape != (len(df), 512):
        raise RuntimeError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise RuntimeError("Non-finite values found in embeddings.")

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez(
        OUTPUT_FILE,
        embeddings=embeddings.astype(np.float32),
        sequence_name=df["sequence_name"].to_numpy(dtype=str),
        frame_index=df["frame_index"].to_numpy(),
        original_class=df["class"].to_numpy(dtype=str),
        posture_label=df["posture_label"].to_numpy(),
        binary_target=df["binary_target"].to_numpy(dtype=str),
    )

    print("\n=== EXTRACTION COMPLETED ===")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embedding dtype: {embeddings.dtype}")
    print(f"Output: {OUTPUT_FILE.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
