"""
Scene-dependence control for Model B.

Question: can the ResNet18 embeddings tell apart fall recordings from ADL
recordings when nobody is falling or lying down?

Only frames with the person upright (`posture_label == -1`) are used, from both
the fall sequences (before the fall) and the ADL sequences. The target is the
type of recording (`original_class`), not the presence of a fall. The same
classifier and the same sequence-grouped, stratified cross-validation strategy
as in the rest of the project are used, so frames of one sequence are never in
training and test at the same time.

Interpretation:
- ROC-AUC close to 1.0: the embeddings contain information about the recording
  (room, lighting, camera), since no fall is happening in these frames. This is
  evidence that Model B can use the scene as a shortcut.
- ROC-AUC close to 0.5: the embeddings of upright frames do not separate the two
  types of recording, and the scene-dependence hypothesis loses support.

A permutation control is included: the recording type is shuffled among the
sequences and the same procedure is repeated. It shows what a chance-level
result looks like and checks that the procedure itself does not leak
information.

Requires only `data/processed/visual_embeddings_resnet18.npz`, which is
generated locally with `scripts/extract_visual_embeddings.py`.

Usage:
    python scripts/analysis/scene_control_check.py
    python scripts/analysis/scene_control_check.py --permutations 10 --stride 1
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.models.tabular.train import N_SPLITS, RANDOM_STATE, build_model

EMBEDDINGS_PATH = ROOT_DIR / "data/processed/visual_embeddings_resnet18.npz"
OUTPUT_PATH = ROOT_DIR / "experiments/visual/scene_control_results.json"

UPRIGHT_POSTURE = -1
PERMUTATION_SEED = 0


def load_upright_frames(stride):
    """Load the embeddings of upright frames (optionally every `stride`-th)."""

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(
            f"Embeddings not found: {EMBEDDINGS_PATH}\n"
            "Generate them first with: python scripts/extract_visual_embeddings.py"
        )

    data = np.load(EMBEDDINGS_PATH, allow_pickle=False)

    mask = data["posture_label"] == UPRIGHT_POSTURE
    if stride > 1:
        mask &= (data["frame_index"] % stride) == 0

    embeddings = data["embeddings"][mask]
    sequences = data["sequence_name"][mask]
    is_fall_recording = (data["original_class"][mask] == "fall").astype(int)

    return embeddings, sequences, is_fall_recording


def cross_validate(X, y, groups):
    """Sequence-grouped, stratified cross-validation. Returns OOF probabilities."""

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    probabilities = np.zeros(len(y), dtype=float)
    fold_aucs = []

    for train_idx, test_idx in splitter.split(X, y, groups):
        model = build_model("random_forest")
        model.fit(X[train_idx], y[train_idx])

        positive_column = list(model.classes_).index(1)
        probabilities[test_idx] = model.predict_proba(X[test_idx])[:, positive_column]

        if len(np.unique(y[test_idx])) == 2:
            fold_aucs.append(roc_auc_score(y[test_idx], probabilities[test_idx]))

    return probabilities, fold_aucs


def summarise(y, probabilities, groups):
    """Frame-level and sequence-level metrics of the recording-type classifier."""

    sequence_names = np.unique(groups)
    sequence_prob = np.array([probabilities[groups == s].mean() for s in sequence_names])
    sequence_true = np.array([y[groups == s][0] for s in sequence_names])

    return {
        "frame_roc_auc": float(roc_auc_score(y, probabilities)),
        "frame_balanced_accuracy": float(
            balanced_accuracy_score(y, (probabilities >= 0.5).astype(int))
        ),
        "sequence_roc_auc": float(roc_auc_score(sequence_true, sequence_prob)),
        "sequence_accuracy": float(((sequence_prob >= 0.5) == sequence_true).mean()),
    }


def permute_sequence_labels(y, groups, rng):
    """Shuffle the recording type among sequences, keeping each sequence intact."""

    sequence_names = np.unique(groups)
    labels = np.array([y[groups == s][0] for s in sequence_names])
    shuffled = rng.permutation(labels)
    mapping = dict(zip(sequence_names, shuffled))
    return np.array([mapping[s] for s in groups])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--permutations", type=int, default=5,
        help="Number of permutation controls (default: 5).",
    )
    parser.add_argument(
        "--stride", type=int, default=1,
        help="Use every N-th frame to speed up the run (default: 1, all frames).",
    )
    args = parser.parse_args()

    start = time.time()
    X, groups, y = load_upright_frames(args.stride)

    print("\n=== SCENE-DEPENDENCE CONTROL (UPRIGHT FRAMES ONLY) ===")
    print(f"Frames used: {len(y)} (stride {args.stride})")
    print(f"  from fall recordings: {int(y.sum())} "
          f"({len(np.unique(groups[y == 1]))} sequences)")
    print(f"  from ADL recordings:  {int((1 - y).sum())} "
          f"({len(np.unique(groups[y == 0]))} sequences)")

    probabilities, fold_aucs = cross_validate(X, y, groups)
    result = summarise(y, probabilities, groups)
    result["fold_roc_auc"] = [round(a, 4) for a in fold_aucs]

    print("\nTarget: type of recording (fall vs ADL), sequence-grouped CV")
    print(f"  Frame-level ROC-AUC:        {result['frame_roc_auc']:.4f}")
    print(f"  Frame-level balanced acc.:  {result['frame_balanced_accuracy']:.4f}")
    print(f"  Sequence-level ROC-AUC:     {result['sequence_roc_auc']:.4f}")
    print(f"  Sequence-level accuracy:    {result['sequence_accuracy']:.4f}")
    print(f"  ROC-AUC per fold:           {result['fold_roc_auc']}")

    rng = np.random.default_rng(PERMUTATION_SEED)
    permutation_aucs = []
    for i in range(args.permutations):
        y_perm = permute_sequence_labels(y, groups, rng)
        p_perm, _ = cross_validate(X, y_perm, groups)
        auc = float(roc_auc_score(y_perm, p_perm))
        permutation_aucs.append(auc)
        print(f"  Permutation {i + 1}/{args.permutations}: frame ROC-AUC = {auc:.4f}")

    if permutation_aucs:
        print(f"\nPermutation control (chance level): "
              f"mean {np.mean(permutation_aucs):.4f}, "
              f"range [{min(permutation_aucs):.4f}, {max(permutation_aucs):.4f}]")

    result["permutation_frame_roc_auc"] = [round(a, 4) for a in permutation_aucs]
    result["settings"] = {
        "stride": args.stride,
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "frames": int(len(y)),
        "fall_recording_frames": int(y.sum()),
        "adl_recording_frames": int((1 - y).sum()),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"\nResults saved to: {OUTPUT_PATH}")
    print(f"Elapsed time: {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
