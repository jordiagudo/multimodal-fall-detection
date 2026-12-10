from pathlib import Path
import json

import joblib
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

from src.models.binary.train import create_binary_target
from src.models.tabular.train import build_model, FEATURE_SETS
from src.models.tabular.utils import load_dataset
from src.models.visual.train import load_visual_data


ROOT_DIR = Path(__file__).resolve().parents[3]
SPLIT_PATH = ROOT_DIR / "data" / "splits" / "deployment_split.json"
ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "models"


def load_deployment_split():
    """Load and validate the fixed deployment train/test split."""

    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        split = json.load(f)

    train_sequences = set(split["train_sequences"])
    test_sequences = set(split["test_sequences"])

    if train_sequences & test_sequences:
        raise RuntimeError("Train/test sequence overlap detected.")

    if train_sequences | test_sequences == set():
        raise RuntimeError("Empty deployment split.")

    if len(train_sequences) != 56 or len(test_sequences) != 14:
        raise RuntimeError(
            "Unexpected split size: "
            f"{len(train_sequences)} train, "
            f"{len(test_sequences)} test."
        )

    return split, train_sequences, test_sequences


def train_model_a(train_sequences):
    print("\n=== TRAINING DEPLOYMENT MODEL A ===")

    df = load_dataset()

    # Reproduce the A3.1 binary target.
    y = create_binary_target(df)
    features = FEATURE_SETS["combined"]

    # Keep only training sequences.
    mask = df["sequence_name"].isin(train_sequences)

    X_train = df.loc[mask, features]
    y_train = y.loc[mask]

    model = build_model("random_forest")
    model.fit(X_train, y_train)

    output_path = ARTIFACTS_DIR / "model_A_random_forest.joblib"
    joblib.dump(model, output_path)

    print(f"Training samples: {len(X_train)}")
    print(f"Training sequences: {df.loc[mask, 'sequence_name'].nunique()}")
    print(f"Features: {len(features)}")
    print(f"Target distribution:\n{y_train.value_counts().to_string()}")
    print(f"Classes: {model.named_steps['classifier'].classes_}")
    print(f"Saved: {output_path.relative_to(ROOT_DIR)}")

    return {
        "features": features,
        "training_samples": len(X_train),
        "training_sequences": int(df.loc[mask, "sequence_name"].nunique()),
    }


def train_model_b(train_sequences):
    print("\n=== TRAINING DEPLOYMENT MODEL B ===")

    df, embeddings = load_visual_data()

    # Keep the embedding rows aligned with their metadata.
    mask = df["sequence_name"].isin(train_sequences).to_numpy()

    X_train = embeddings[mask]
    y_train = df.loc[mask, "binary_target"]

    model = build_model("random_forest")
    model.fit(X_train, y_train)

    output_path = ARTIFACTS_DIR / "model_B_random_forest.joblib"
    joblib.dump(model, output_path)

    print(f"Training samples: {len(X_train)}")
    print(f"Training sequences: {df.loc[mask, 'sequence_name'].nunique()}")
    print(f"Embedding dimensions: {X_train.shape[1]}")
    print(f"Target distribution:\n{y_train.value_counts().to_string()}")
    print(f"Classes: {model.named_steps['classifier'].classes_}")
    print(f"Saved: {output_path.relative_to(ROOT_DIR)}")

    return {
        "training_samples": len(X_train),
        "training_sequences": int(df.loc[mask, "sequence_name"].nunique()),
        "embedding_dimensions": int(X_train.shape[1]),
    }


def save_resnet18():
    print("\n=== SAVING RESNET18 FEATURE EXTRACTOR ===")

    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.fc = nn.Identity()
    model.eval()

    output_path = ARTIFACTS_DIR / "resnet18_feature_extractor.pth"
    torch.save(model.state_dict(), output_path)

    preprocessing = {
        "weights": "ResNet18_Weights.DEFAULT",
        "transform": str(weights.transforms()),
        "embedding_dimensions": 512,
    }

    return preprocessing


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    split, train_sequences, test_sequences = load_deployment_split()

    print("=== DEPLOYMENT DATA SPLIT ===")
    print(f"Train sequences: {len(train_sequences)}")
    print(f"Test sequences:  {len(test_sequences)}")
    print(f"Source fold: {split['fold']}")

    model_a_info = train_model_a(train_sequences)
    model_b_info = train_model_b(train_sequences)
    preprocessing = save_resnet18()

    metadata = {
        "purpose": "Deployment prototype trained on the deployment training split",
        "split": {
            "source": split["source"],
            "fold": split["fold"],
            "training_sequences": sorted(train_sequences),
            "test_sequences": sorted(test_sequences),
        },
        "model_A": {
            "classifier": "RandomForestClassifier",
            "feature_set": "combined",
            "features": model_a_info["features"],
            "target": "A3.1 binary target",
            "training_samples": model_a_info["training_samples"],
            "training_sequences": model_a_info["training_sequences"],
        },
        "model_B": {
            "classifier": "RandomForestClassifier",
            "feature_extractor": "ResNet18",
            "pretrained_weights": "ImageNet",
            "embedding_dimensions": model_b_info["embedding_dimensions"],
            "target": "A3.1 binary target",
            "training_samples": model_b_info["training_samples"],
            "training_sequences": model_b_info["training_sequences"],
            "preprocessing": preprocessing,
        },
        "fusion": {
            "method": "arithmetic_mean",
            "weight_A": 0.5,
            "weight_B": 0.5,
            "threshold": 0.5,
        },
    }

    metadata_path = ARTIFACTS_DIR / "metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print("\n=== DEPLOYMENT MODELS READY ===")

    for path in sorted(ARTIFACTS_DIR.iterdir()):
        print(f"{path.name}: {path.stat().st_size / (1024 ** 2):.2f} MB")


if __name__ == "__main__":
    main()
