
#!/usr/bin/env python3
"""

Extraction of the zip files in ur_fall/downloads.

"""

from pathlib import Path
import argparse
import shutil
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "ur_fall"
DOWNLOADS_DIR = DATASET_DIR / "downloads"
SEQUENCES_DIR = DATASET_DIR / "sequences"

NUM_FALLS = 30
NUM_ADLS = 40

# ZIP modalities available for each sequence type.
FALL_MODALITIES = (
    "cam0-d",
    "cam0-rgb",
    "cam1-d",
    "cam1-rgb",
)

ADL_MODALITIES = (
    "cam0-d",
    "cam0-rgb",
)


def sequence_names():
    """Return all expected sequence names and their ZIP modalities."""
    sequences = {}

    for i in range(1, NUM_FALLS + 1):
        name = f"fall-{i:02d}"
        sequences[name] = FALL_MODALITIES

    for i in range(1, NUM_ADLS + 1):
        name = f"adl-{i:02d}"
        sequences[name] = ADL_MODALITIES

    return sequences


def validate_archive(archive_path):
    """Reject ZIP entries that could write outside the destination."""
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            member_path = Path(member.filename)

            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(
                    f"Unsafe path in archive {archive_path.name}: "
                    f"{member.filename}"
                )

        return archive.namelist()


def process_sequence(name, modalities, dry_run=False):
    """Extract image archives and copy the original CSV files."""
    sequence_dir = SEQUENCES_DIR / name
    expected_files = [
        DOWNLOADS_DIR / f"{name}-{modality}.zip"
        for modality in modalities
    ]
    expected_files += [
        DOWNLOADS_DIR / f"{name}-data.csv",
        DOWNLOADS_DIR / f"{name}-acc.csv",
    ]

    missing = [path.name for path in expected_files if not path.is_file()]

    if missing:
        print(f"[MISSING] {name}: {', '.join(missing)}")
        return False, 0

    image_count = 0

    if dry_run:
        print(f"[DRY RUN] {name}: {len(modalities)} ZIP + 2 CSV")
        return True, 0

    sequence_dir.mkdir(parents=True, exist_ok=True)

    for archive_path in expected_files[:len(modalities)]:
        try:
            members = validate_archive(archive_path)

            with zipfile.ZipFile(archive_path) as archive:
                archive.extractall(sequence_dir)

            png_count = sum(
                member.lower().endswith(".png")
                for member in members
            )
            image_count += png_count

        except (zipfile.BadZipFile, OSError, ValueError) as error:
            print(f"[ERROR] {archive_path.name}: {error}")
            return False, image_count

    for csv_path in expected_files[len(modalities):]:
        shutil.copy2(csv_path, sequence_dir / csv_path.name)

    print(f"[OK] {name}: {image_count} images extracted, 2 CSV copied")
    return True, image_count


def main():
    parser = argparse.ArgumentParser(
        description="Unpack the UR Fall dataset."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check expected files without extracting anything.",
    )
    args = parser.parse_args()

    if not DOWNLOADS_DIR.is_dir():
        raise SystemExit(f"Downloads directory not found: {DOWNLOADS_DIR}")

    SEQUENCES_DIR.mkdir(parents=True, exist_ok=True)

    sequences = sequence_names()
    successful = 0
    failed = 0
    total_images = 0

    print(f"Dataset: {DATASET_DIR}")
    print(f"Sequences to process: {len(sequences)}")
    print(f"Dry run: {args.dry_run}")
    print("-" * 60)

    for name, modalities in sequences.items():
        ok, image_count = process_sequence(
            name, modalities, dry_run=args.dry_run
        )

        if ok:
            successful += 1
            total_images += image_count
        else:
            failed += 1

    print("-" * 60)
    print(f"Successful sequences: {successful}")
    print(f"Failed sequences:     {failed}")

    if not args.dry_run:
        print(f"PNG images extracted: {total_images}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
