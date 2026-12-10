
from pathlib import Path

import pandas as pd
import joblib
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

from src.models.tabular.train import FEATURE_SETS


ROOT_DIR = Path(__file__).resolve().parents[3]
ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "models"


class FallDetector:
    """Inference interface for deployment models A, B and C."""

    def __init__(self, device=None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        model_a_path = ARTIFACTS_DIR / "model_A_random_forest.joblib"
        model_b_path = ARTIFACTS_DIR / "model_B_random_forest.joblib"
        resnet_path = ARTIFACTS_DIR / "resnet18_feature_extractor.pth"

        for path in [model_a_path, model_b_path, resnet_path]:
            if not path.exists():
                raise FileNotFoundError(path)

        self.model_a = joblib.load(model_a_path)
        self.model_b = joblib.load(model_b_path)

        self.fall_index_a = list(
            self.model_a.named_steps["classifier"].classes_
        ).index("fall")

        self.fall_index_b = list(
            self.model_b.named_steps["classifier"].classes_
        ).index("fall")

        weights = ResNet18_Weights.DEFAULT
        self.transform = weights.transforms()

        self.feature_extractor = resnet18(weights=None)
        self.feature_extractor.fc = nn.Identity()

        state_dict = torch.load(
            resnet_path,
            map_location=self.device,
            weights_only=True,
        )
        self.feature_extractor.load_state_dict(state_dict)
        self.feature_extractor.to(self.device)
        self.feature_extractor.eval()

        self.features_a = FEATURE_SETS["combined"]

        self.fusion_weight_a = 0.5
        self.fusion_weight_b = 0.5
        self.threshold = 0.5

        print(f"FallDetector loaded on {self.device}")

    def _fall_probability(self, model, X, fall_index):
        probabilities = model.predict_proba(X)
        return float(probabilities[0, fall_index])

    def predict_a(self, features):
        """Predict using geometric and acceleration features."""

        if isinstance(features, dict):
            missing = set(self.features_a) - set(features)
            if missing:
                raise ValueError(
                    f"Missing Model A features: {sorted(missing)}"
                )
            values = [features[name] for name in self.features_a]
        else:
            values = list(features)

        if len(values) != len(self.features_a):
            raise ValueError(
                f"Expected {len(self.features_a)} features, "
                f"received {len(values)}."
            )

        X = pd.DataFrame([values], columns=self.features_a)

        probability = self._fall_probability(
            self.model_a,
            X,
            self.fall_index_a,
        )

        return {
            "model": "A",
            "fall_probability": probability,
            "prediction": "fall" if probability >= self.threshold else "no_fall",
        }

    def _extract_embedding(self, image):
        """Convert an RGB image into a 512-dimensional ResNet18 embedding."""

        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        elif isinstance(image, Image.Image):
            image = image.convert("RGB")
        else:
            raise TypeError(
                "Image must be a path, NumPy array or PIL image."
            )

        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            embedding = self.feature_extractor(tensor)

        return embedding.cpu().numpy()

    def predict_b(self, image):
        """Predict using the RGB image branch."""

        embedding = self._extract_embedding(image)

        probability = self._fall_probability(
            self.model_b,
            embedding,
            self.fall_index_b,
        )

        return {
            "model": "B",
            "fall_probability": probability,
            "prediction": "fall" if probability >= self.threshold else "no_fall",
        }

    def predict_c(self, features, image):
        """Predict using 50/50 late fusion of models A and B."""

        result_a = self.predict_a(features)
        result_b = self.predict_b(image)

        probability = (
            self.fusion_weight_a * result_a["fall_probability"]
            + self.fusion_weight_b * result_b["fall_probability"]
        )

        return {
            "model": "C",
            "fall_probability": probability,
            "prediction": "fall" if probability >= self.threshold else "no_fall",
            "model_a_probability": result_a["fall_probability"],
            "model_b_probability": result_b["fall_probability"],
        }

    def predict_a_batch(self, features_df):
        """Run Model A on a batch of tabular samples."""

        X = features_df[self.features_a]

        probabilities = self.model_a.predict_proba(X)
        fall_probabilities = probabilities[:, self.fall_index_a]

        predictions = np.where(
            fall_probabilities >= self.threshold,
            "fall",
            "no_fall",
        )

        return fall_probabilities, predictions

    def predict_b_batch(self, images, batch_size=64):
        """Run Model B on a batch of image paths."""

        all_probabilities = []

        for start in range(0, len(images), batch_size):
            batch_paths = images[start:start + batch_size]

            tensors = []

            for path in batch_paths:
                with Image.open(path) as image:
                    tensors.append(
                        self.transform(image.convert("RGB"))
                    )

            batch_tensor = torch.stack(tensors).to(self.device)

            with torch.inference_mode():
                embeddings = self.feature_extractor(batch_tensor)

            embeddings = embeddings.cpu().numpy()

            probabilities = self.model_b.predict_proba(embeddings)
            fall_probabilities = probabilities[:, self.fall_index_b]

            all_probabilities.extend(fall_probabilities.tolist())

        all_probabilities = np.asarray(all_probabilities)

        predictions = np.where(
            all_probabilities >= self.threshold,
            "fall",
            "no_fall",
        )

        return all_probabilities, predictions

    def predict_c_batch(self, features_df, images, batch_size=64):
        """Run late fusion on batches of tabular and visual samples."""

        if len(features_df) != len(images):
            raise ValueError("Model A and B batch sizes do not match.")

        probabilities_a, _ = self.predict_a_batch(features_df)
        probabilities_b, _ = self.predict_b_batch(images, batch_size)

        probabilities_c = (
            self.fusion_weight_a * probabilities_a
            + self.fusion_weight_b * probabilities_b
        )

        predictions_c = np.where(
            probabilities_c >= self.threshold,
            "fall",
            "no_fall",
        )

        return probabilities_c, predictions_c


if __name__ == "__main__":
    detector = FallDetector()
    print("Inference interface initialized successfully.")
