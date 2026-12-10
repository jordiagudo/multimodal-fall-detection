
#!/usr/bin/env python3

"""

Data inspection.

"""

from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "raw" / "ur_fall"
SEQUENCES = DATASET / "sequences"

OUTPUT = ROOT / "reports" / "urfall_inspection.png"


def get_frames(sequence, modality):
    """Return sorted PNG paths for a given modality."""
    folder = SEQUENCES / sequence / f"{sequence}-{modality}"
    return sorted(folder.glob("*.png"))


def depth_scale(sequence, camera):
    """Return the official depth scale factor."""
    if sequence.startswith("adl"):
        return 7000

    return 6000 if camera == 0 else 3640


def inspect_image(sequence, modality, ax):
    """Load and display one representative image."""
    frames = get_frames(sequence, modality)

    if not frames:
        ax.set_title(f"{sequence}: {modality} not found")
        ax.axis("off")
        return

    # Select a frame around the middle of the sequence.
    frame_path = frames[len(frames) // 2]

    with Image.open(frame_path) as image:
        array = np.array(image)

    print(f"\n{frame_path.name}")
    print(f"  Shape: {array.shape}")
    print(f"  Dtype: {array.dtype}")
    print(f"  Min: {array.min()}")
    print(f"  Max: {array.max()}")
    print(f"  Total frames: {len(frames)}")

    if modality.endswith("-d"):
        camera = int(modality[3])
        scale = depth_scale(sequence, camera)

        # Convert raw depth pixels into millimeters.
        depth_mm = array.astype(np.float32) * scale / 65535.0

        # Ignore zero values when displaying the depth map.
        display = np.ma.masked_where(array == 0, depth_mm)

        ax.imshow(display, cmap="viridis")
        ax.set_title(
            f"{sequence} - {modality}\n"
            f"Depth (mm), scale={scale}"
        )
    else:
        ax.imshow(array)
        ax.set_title(f"{sequence} - {modality}")

    ax.axis("off")


def inspect_accelerometer(sequence, ax):
    """Load and plot the accelerometer signal."""
    path = SEQUENCES / sequence / f"{sequence}-acc.csv"

    data = np.loadtxt(path, delimiter=",")

    timestamps = data[:, 0]
    total = data[:, 1]
    acc_x = data[:, 2]
    acc_z = data[:, 3]
    acc_y = data[:, 4]

    print(f"\n{path.name}")
    print(f"  Shape: {data.shape}")
    print(f"  Timestamp range: {timestamps.min()} - "
          f"{timestamps.max()} ms")

    ax.plot(timestamps, acc_x, label="Ax")
    ax.plot(timestamps, acc_y, label="Ay")
    ax.plot(timestamps, acc_z, label="Az")
    ax.plot(timestamps, total, label="SV_total", alpha=0.7)

    ax.set_title(f"{sequence} - Accelerometer")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Acceleration (g)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)


def main():
    fig, axes = plt.subplots(3, 2, figsize=(14, 13))

    # Fall: frontal and overhead cameras.
    inspect_image("fall-01", "cam0-rgb", axes[0, 0])
    inspect_image("fall-01", "cam0-d", axes[0, 1])

    inspect_image("fall-01", "cam1-rgb", axes[1, 0])
    inspect_image("fall-01", "cam1-d", axes[1, 1])

    # ADL: only camera 0 is available.
    inspect_image("adl-01", "cam0-rgb", axes[2, 0])
    inspect_image("adl-01", "cam0-d", axes[2, 1])

    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=150)
    print(f"\nImage comparison saved to: {OUTPUT}")

    # Plot accelerometer signals separately.
    fig_acc, ax_acc = plt.subplots(figsize=(12, 4))

    inspect_accelerometer("fall-01", ax_acc)

    fig_acc.tight_layout()
    acc_output = ROOT / "reports" / "urfall_accelerometer.png"
    fig_acc.savefig(acc_output, dpi=150)

    print(f"Accelerometer plot saved to: {acc_output}")

    plt.show()


if __name__ == "__main__":
    main()
