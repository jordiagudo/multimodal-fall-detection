import json
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]

OOF_PATH = ROOT_DIR / "experiments" / "tabular" / "a3" / "a3_1" / "oof_predictions.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "splits" / "deployment_split.json"

TEST_FOLD = 3


def main():
    df = pd.read_csv(OOF_PATH)

    test = (
        df[df["fold"] == TEST_FOLD][["sequence_name", "class"]]
        .drop_duplicates()
        .sort_values("sequence_name")
    )

    test_sequences = test["sequence_name"].tolist()
    all_sequences = sorted(df["sequence_name"].unique().tolist())
    train_sequences = sorted(set(all_sequences) - set(test_sequences))

    split = {
        "description": (
            "Deployment hold-out split based on original "
            "cross-validation fold 3"
        ),
        "source": str(OOF_PATH.relative_to(ROOT_DIR)),
        "fold": TEST_FOLD,
        "train_sequences": train_sequences,
        "test_sequences": test_sequences,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(split, indent=2) + "\n")

    print("=== DEPLOYMENT SPLIT ===")
    print(f"Saved: {OUTPUT_PATH.relative_to(ROOT_DIR)}")
    print(f"Train: {len(train_sequences)} sequences")
    print(f"Test:  {len(test_sequences)} sequences")

    print("\n=== TEST SEQUENCES ===")
    print(test.to_string(index=False))


if __name__ == "__main__":
    main()
