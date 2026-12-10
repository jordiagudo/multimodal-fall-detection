# Data Preprocessing – UR Fall Dataset

## 1. Overview

This document describes the preprocessing pipeline implemented for the UR Fall Detection Dataset. The objective is to prepare the original recordings and the geometric features provided by the dataset authors, synchronise the inertial measurements with the camera frames, and generate a unified multimodal dataset for model development.

The preprocessing pipeline combines three sources of information:

- **Geometric features:** frame-level features provided by the dataset authors and derived from depth maps.
- **Inertial measurements:** accelerometer readings recorded during each sequence.
- **Temporal information:** frame indices and timestamps used to associate visual and inertial data.

The original dataset files are preserved unchanged. All processed files are generated under `data/processed/`.

### Main outputs

| File | Description |
|---|---|
| `falls_visual_features.csv` | Geometric features from all fall sequences |
| `adls_visual_features.csv` | Geometric features from all ADL sequences |
| `urfall_multimodal.csv` | Unified dataset combining geometric and inertial information |

The resulting dataset contains **11,524 frame-level samples**: 2,995 from fall sequences and 8,529 from activities of daily living (ADL).

## 2. Preprocessing Pipeline

### 2.1. Accelerometer Synchronisation

**Script:** `scripts/enrich_data_with_acc.py`

The first stage enriches the temporal data associated with each camera frame with the corresponding accelerometer measurements.

The accelerometer and camera operate at different sampling frequencies. Therefore, accelerometer readings must be synchronised with the timestamps associated with the video frames.

Linear interpolation is used to estimate the accelerometer values at each frame timestamp.

An important distinction exists between the original fall and ADL files:

- **Fall sequences:** their original `data.csv` files already contain `frame_index`, `timestamp_ms` and `SV_total`. The original `SV_total` values are preserved, while the directional acceleration components (`Ax`, `Ay` and `Az`) are added through interpolation.
- **ADL sequences:** their original `data.csv` files contain only `frame_index` and `timestamp_ms`. Therefore, all four inertial features (`SV_total`, `Ax`, `Ay` and `Az`) are obtained through interpolation from the corresponding accelerometer recordings.

The enriched files are stored individually under:

`data/processed/sequences/<sequence_name>/<sequence_name>-data.csv`

Each output file contains the frame index, timestamp and available inertial measurements.

### 2.2. Aggregation of Geometric Features

**Script:** `scripts/merge_visual_features.py`

The second stage combines the geometric features supplied by the dataset authors into two aggregated CSV files.

The features are associated with their corresponding temporal records using:

- `sequence_name`
- `frame_index`

This produces two datasets:

- `falls_visual_features.csv`
- `adls_visual_features.csv`

The resulting files contain:

| Class | Number of samples |
|---|---:|
| Fall | 2,995 |
| ADL | 8,529 |
| **Total** | **11,524** |

Each sample corresponds to a frame for which geometric feature information is available.

### 2.3. Creation of the Unified Multimodal Dataset

**Script:** `scripts/create_multimodal_dataset.py`

The third stage combines the aggregated geometric features with the enriched temporal and inertial information.

The resulting file is:

`data/processed/urfall_multimodal.csv`

Each row represents one frame and contains the following information:

| Feature group | Columns |
|---|---|
| Sequence identification | `sequence_name`, `frame_index` |
| Class information | `class`, `posture_label` |
| Geometric features | `HeightWidthRatio`, `MajorMinorRatio`, `BoundingBoxOccupancy`, `MaxStdXZ`, `HHmaxRatio`, `H`, `D`, `P40` |
| Temporal information | `timestamp_ms` |
| Inertial features | `SV_total`, `Ax`, `Ay`, `Az` |

The `class` column identifies each sample as either `fall` or `adl`.

The original `posture_label` is retained for reference and analysis, but it is **not used as a model input**, since it contains posture-related information that could introduce label leakage into the classification process.

The unified dataset provides a common frame-level representation for experiments combining geometric and inertial information.

## 3. Data Quality Issues and Processing Decisions

During preprocessing and validation, several inconsistencies in the original recordings were identified. The following sections describe the issues and the decisions adopted to handle them.

### 3.1. Duplicate Accelerometer Timestamps

Some ADL accelerometer recordings contain multiple measurements with the same timestamp.

Before interpolation, measurements sharing a timestamp are grouped together, and the mean of each acceleration component is calculated.

This produces a unique timestamp for each interpolated measurement and avoids ambiguity during temporal synchronisation.

### 3.2. Incomplete Temporal Coverage

In some sequences, the accelerometer recording does not cover the complete duration of the camera recording.

Two relevant cases were identified:

**ADL-25**

- Camera recording: approximately 0–3,637 ms.
- Accelerometer recording: approximately -90–3,161 ms.
- The last 15 frames (frames 96–110) fall outside the available accelerometer time range.
- Consequently, all four inertial features (`SV_total`, `Ax`, `Ay` and `Az`) are missing for these frames.

**Fall-10**

- The original `data.csv` contains temporal records until the end of the sequence.
- The accelerometer recording ends at approximately 3,300 ms.
- The last 31 frames (frames 100–130) fall outside the available accelerometer time range.
- The original `SV_total` values from `data.csv` are preserved, but the directional components (`Ax`, `Ay` and `Az`) cannot be interpolated for these frames.

No extrapolation is performed beyond the available accelerometer time range. Frames are retained in the processed dataset, and unavailable measurements are represented as missing values.

This decision preserves the original temporal structure without introducing estimated values outside the recorded sensor interval.

### 3.3. Differences in `SV_total` Between Fall and ADL Sequences

The source of the `SV_total` feature differs between the two classes:

- For fall sequences, the original `SV_total` values from `data.csv` are preserved.
- For ADL sequences, `SV_total` is calculated through interpolation of the accelerometer recordings.

This difference is taken into account when interpreting and comparing the resulting inertial features.

The original fall values are not overwritten by newly interpolated values. Comparisons between the original and interpolated fall measurements can be used to assess their consistency.

It is also important to distinguish between the mean of acceleration magnitudes and the magnitude of the mean acceleration vector. These quantities are not generally equivalent.

### 3.4. Incomplete Temporal Records in ADL-37

The original camera recording and the geometric feature file for `adl-37` contain frames up to frame 350. However, its original `data.csv` only contains temporal records up to frame 330.

Visual inspection showed that frames 331–350 correspond to a static image, but these frames do not have corresponding temporal records in `data.csv`.

For this reason, processing is limited to frame 330. Frames 331–350 are not included in the unified dataset because there is no temporal information available to associate them with the other measurements.

The original files remain unchanged.

### 3.5. Missing Values in the Final Dataset

After synchronisation and merging, the unified dataset contains the following missing inertial values:

| Feature | Missing samples |
|---|---:|
| `SV_total` | 15 |
| `Ax` | 46 |
| `Ay` | 46 |
| `Az` | 46 |

These missing values originate from the incomplete accelerometer coverage in `adl-25` and `fall-10`:

- **ADL-25:** 15 frames have no available accelerometer measurements. All four inertial features are missing.
- **Fall-10:** 31 frames retain their original `SV_total` values, but the directional components (`Ax`, `Ay` and `Az`) are missing.

Missing values are stored as blank fields in the CSV files and are interpreted as `NaN` when loaded with pandas.

No frames are removed solely because of missing inertial measurements. Their handling is left to the individual modelling and evaluation procedures.

## 4. General Processing Criteria

The preprocessing pipeline follows these criteria:

1. **Preservation of original data:** original dataset files are never modified.
2. **Reproducibility:** processing operations are implemented in scripts so that the generated datasets can be recreated.
3. **Temporal synchronisation:** accelerometer measurements are associated with camera frames using their timestamps.
4. **No extrapolation:** measurements are not estimated outside the available accelerometer time range.
5. **Preservation of missing values:** unavailable sensor measurements remain explicitly missing rather than being replaced with arbitrary values.
6. **Traceability:** sequence names and frame indices are retained to identify the origin of each sample.
7. **Sequence-level separation:** subsequent train/test splitting must be performed by sequence rather than randomly by frame, preventing frames from the same recording from appearing in both sets.

## 5. Current Pipeline Status

The following preprocessing stages have been implemented:

| Stage | Script | Status |
|---|---|---|
| Dataset inspection and validation | `scripts/inspect_urfall.py` | Completed |
| Accelerometer synchronisation | `scripts/enrich_data_with_acc.py` | Completed |
| Geometric feature aggregation | `scripts/merge_visual_features.py` | Completed |
| Unified multimodal dataset generation | `scripts/create_multimodal_dataset.py` | Completed |

The resulting `urfall_multimodal.csv` is used as the main tabular dataset for the geometric and inertial modelling experiments.

Additional processing steps, such as RGB image preparation and visual embedding extraction, are part of the visual modelling pipeline and are documented alongside the corresponding experiments.
