**English** | [Català](README.ca.md) | [Español](README.es.md)
 
# Multimodal Fall Detection
 
An experimental multimodal fall detection project exploring how visual, geometric and inertial information can be combined to identify falls in indoor environments.
 
The project uses the public **UR Fall Detection Dataset** to investigate three complementary approaches: a feature-based model, a visual model and a late-fusion model. Beyond classification performance, the project focuses on understanding model behaviour, analysing failure cases and identifying limitations that may affect real-world deployment.
 
This repository contains the data processing pipeline, model implementations, experiments and final inference implementation.
 
> **Project status:** version 1 is complete and development is currently paused. The main open issues (the dependence of the visual model on the recording, and the evaluation on all five folds) and the planned next steps are documented in `development_log.md` (V1.9). No further work is scheduled.

## 0. Why this project exists

This project has three purposes:

- **Practice.** It is a hands-on way to practise building a complete machine learning pipeline, from data preparation and modelling to evaluation and inference, on a real multimodal dataset.
- **An individual portfolio piece.** It is a project I built on my own and can show as part of my CV.
- **Showing how I work.** This is the main purpose. The results matter less than the process: how I document decisions, how I question my own results, and how I handle problems when they appear. That is why the repository keeps a development log, the limitations of every model, and a post-hoc review of version 1 in which I found a weakness in my own results (the visual model identifies the recording, see "Results at a glance") and tested it with a control experiment. Where I took a shortcut because of limited time, it is written down.

## 1. Project Overview
 
Three complementary models have been implemented:
 
| Model | Input | Approach |
|---|---|---|
| **Model A – Geometric and Inertial** | 8 depth-derived geometric features + 4 accelerometer features | Random Forest |
| **Model B – Visual** | RGB images | ImageNet-pretrained ResNet18 feature extractor + Random Forest |
| **Model C – Late Fusion** | Predictions from Models A and B | Arithmetic mean of predicted probabilities |
 
All three models operate at **frame level**. Model A uses numerical features associated with each frame, Model B extracts visual information from the corresponding RGB image, and Model C combines their predictions.
 
The current implementation is an experimental prototype, not a complete real-time monitoring system. It does not include continuous video acquisition, temporal tracking, alarm management or deployment on a target device.
 
### Main workflow
 
1. Review and prepare the UR Fall dataset.
2. Synchronise accelerometer measurements with camera frames.
3. Build a unified multimodal dataset.
4. Train and evaluate the geometric/inertial and visual models.
5. Combine their predictions through late fusion.
6. Train the final models using a sequence-level train/test split.
7. Evaluate performance, inference time and failure cases.
8. Review the results post hoc and test the main suspected weakness (see below).
 
The main dataset used in this project is the **UR Fall Detection Dataset**, which contains recordings of participants performing simulated falls and activities of daily living (ADL) in controlled indoor settings. The fall and ADL sequences appear to have been recorded in different rooms (see `reports/urfall_inspection.png`).
 
### Results at a glance (version 1)
 
The main reference is the five-fold, sequence-grouped cross-validation over all 70 sequences (frame level, mean ± standard deviation across folds):
 
| Metric | Model A | Model B | Model C |
|---|---:|---:|---:|
| F1-score | 0.679 ± 0.173 | **0.944 ± 0.014** | 0.871 ± 0.088 |
| Precision | 0.709 ± 0.293 | **0.966 ± 0.015** | 0.912 ± 0.170 |
| Recall | 0.715 ± 0.044 | **0.924 ± 0.036** | 0.849 ± 0.031 |
| PR-AUC | 0.751 ± 0.184 | **0.988 ± 0.006** | 0.963 ± 0.030 |
 
**These figures must be read with an important reservation about Model B.** A control experiment (`scripts/analysis/scene_control_check.py`) trained a classifier to tell fall recordings from ADL recordings using only frames in which the person is upright, so nobody is falling or lying down. With the ResNet18 embeddings it separates the two types of recording perfectly in sequences it has never seen (ROC-AUC of 1.00 in all five folds, against about 0.52 in a permutation control). The visual embeddings therefore identify the recording, and Model B can use that as a shortcut. This is consistent with Model B flagging none of the 1,450 ADL frames in which the person lies on the floor, whereas the geometric Model A flags 472 of them. It does not show how much of Model B's performance comes from the shortcut: within the fall recordings, Model B still separates pre-fall frames from post-fall frames (mean fall probability of 0.22 versus 0.93), which the recording alone cannot explain. The metrics of Model B, and its advantage over Models A and C, should therefore not be read as fall detection alone, and they probably overestimate its performance in a new environment.
 
The final models were also evaluated on a held-out split of 14 sequences (F1-score of 82.3%, 95.0% and 93.0% for Models A, B and C; 5, 12 and 0 false positives). This hold-out result is secondary and should be read with the following limitations in mind:
 
- The hold-out fold was chosen after seeing the cross-validation results, as the fold with the best potential. It is the best fold for Models A and C, and it contains none of the nine ADL sequences in which the person deliberately lies down on the floor. The "0 false positives" of Model C on this split is therefore not representative. Over all 70 sequences, Model C produces 135 false positives in ADL frames, and 113 of them are in `adl-38`.
- On the hold-out split, the difference between Models B and C is within the uncertainty of a 14-sequence test set. A sequence-level bootstrap gives a 95% interval of −0.05 to +0.01 for the F1-score difference (C − B).
- Splits are made by sequence, not by person, because participant identities are not available in the processed data.
 
The open issues of version 1 are documented in `Conclusions_model_B.md` and `development_log.md`.
 
### Documentation
 
- `development_log.md`: chronological record of the decisions and observations made during the project.
- `Conclusions_model_A.md`, `Conclusions_model_B.md`, `Conclusions_model_C.md`: analysis of each model.
- `Conclusions_deployment.md` and `reports/evaluation_v1.md`: evaluation of the final models on the held-out split.
- `data/dataset_info.md`, `data/dataset_review.md`, `data/processed/preprocessing_info.md`: dataset description, dataset review and preprocessing details.
 
## 2. Repository Structure
 
The repository is organised around data preparation, model implementations, experiments and generated artifacts.
 
```text
.
├── data/
│   ├── dataset_info.md
│   ├── dataset_review.md
│   ├── raw/
│   ├── processed/
│   └── splits/
│
├── src/
│   └── models/
│       ├── binary/
│       ├── windowed/
│       ├── tabular/
│       ├── visual/
│       ├── fusion/
│       └── deployment/
│
├── scripts/
│   ├── unpack_urfall.py
│   ├── inspect_urfall.py
│   ├── enrich_data_with_acc.py
│   ├── merge_visual_features.py
│   ├── create_multimodal_dataset.py
│   ├── generate_visual_dataset.py
│   ├── extract_visual_embeddings.py
│   ├── evaluate_deployment.py
│   └── analysis/
│       ├── review_v1_checks.py
│       └── scene_control_check.py
│
├── experiments/
│   ├── tabular/
│   ├── visual/
│   │   └── scene_control_results.json
│   ├── fusion/
│   └── deployment/
│
├── artifacts/
│   └── models/
│
├── reports/
│   ├── urfall_inspection.png
│   └── evaluation_v1.md
│
├── development_log.md
├── Conclusions_model_A.md
├── Conclusions_model_B.md
├── Conclusions_model_C.md
├── Conclusions_deployment.md
├── requirements.txt
├── README.md
├── README.ca.md
└── README.es.md
```
 
The main directories are:
 
- `data/`: dataset documentation, processed data and train/test splits.
- `src/models/`: model implementations, training and inference.
- `scripts/`: data processing, feature extraction and evaluation utilities.
- `scripts/analysis/`: plots of out-of-fold predictions and the post-hoc checks of version 1 (see section 3).
- `experiments/`: experimental results, predictions and analysis.
- `artifacts/`: trained models and other generated files.
- `reports/`: figures, visualisations and the evaluation report.
 
Only the main files are shown in the tree; the directories also contain other files that are not listed.
 
Detailed information about preprocessing, data issues and generated files is available in [data/processed/preprocessing_info.md](data/processed/preprocessing_info.md).
 
## 3. Installation and Reproduction
 
### Requirements
 
- Python 3.10
- `pip`
- Git
- PyTorch and Torchvision
- A CUDA-compatible GPU is recommended for faster visual feature extraction and training.
 
### Clone the repository
 
```bash
git clone https://github.com/jordiagudo/multimodal-fall-detection.git
cd multimodal-fall-detection
```
 
### Create a virtual environment
 
```bash
python3 -m venv .venv
source .venv/bin/activate
 
pip install --upgrade pip
pip install -r requirements.txt
```
 
PyTorch and Torchvision may require a specific installation depending on the operating system and CUDA version. Refer to the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).
 
### Prepare the dataset
 
Download the UR Fall Detection Dataset from its [official source](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) and place the original files in the directory expected by the project.
 
The original dataset files are not included in this repository.
 
Check the expected structure:
 
```bash
python scripts/unpack_urfall.py --dry-run
```
 
If the validation succeeds, extract the files:
 
```bash
python scripts/unpack_urfall.py
```
 
### Run preprocessing
 
Execute the preprocessing scripts in the following order:
 
```bash
python scripts/inspect_urfall.py
python scripts/enrich_data_with_acc.py
python scripts/merge_visual_features.py
python scripts/create_multimodal_dataset.py
python scripts/generate_visual_dataset.py
```
 
### Extract visual embeddings
 
Before training Models B and C, generate the ResNet18 embeddings:
 
```bash
python scripts/extract_visual_embeddings.py
```
 
### Train and evaluate the final models
 
```bash
python -m src.models.deployment.train_final
python scripts/evaluate_deployment.py
```
 
The final trained models are stored in `artifacts/models/`, and evaluation outputs are generated in `experiments/deployment/`.
 
The `FallDetector` class in `src/models/deployment/inference.py` loads the trained models and performs predictions. Its constructor loads the three artifacts, so the final training must have been run first, even if only one model is going to be used.
 
```python
from src.models.deployment.inference import FallDetector
 
detector = FallDetector()
 
# Model A: geometric and acceleration features (illustrative values, not a real observation)
features = {
    "HeightWidthRatio": 0.8, "MajorMinorRatio": 1.2, "BoundingBoxOccupancy": 0.5,
    "MaxStdXZ": 0.3, "HHmaxRatio": 0.9, "H_mm": 1200, "D_mm": 2000, "P40": 0.4,
    "SV_total": 1.0, "Ax": 0.1, "Ay": 0.2, "Az": 0.3,
}
print(detector.predict_a(features))
 
# Model B: RGB image
print(detector.predict_b("path/to/image.png"))
 
# Model C: late fusion of both modalities
print(detector.predict_c(features, "path/to/image.png"))
```
 
Batch versions are available (`predict_a_batch`, `predict_b_batch`, `predict_c_batch`). In `predict_c_batch`, the features and images must be aligned and correspond to the same frames. Single-frame predictions are not a temporal fall detection.
 
### Post-hoc analysis scripts (review of version 1)
 
Two scripts reproduce the figures quoted in the review notes of the documentation. Run them from the repository root:
 
```bash
python3 scripts/analysis/review_v1_checks.py
python3 scripts/analysis/scene_control_check.py
```
 
- `review_v1_checks.py`: hold-out composition, per-fold performance, indirect evidence of scene dependence, bootstrap of the B–C difference and accelerometer-loss test. It only needs files that are already in the repository.
- `scene_control_check.py`: control experiment on upright frames only. It needs `data/processed/visual_embeddings_resnet18.npz` and writes `experiments/visual/scene_control_results.json`. Use `--stride 3` to run it faster, and `--permutations N` to change the number of permutation controls (5 by default).
 
## 4. Generated Files and Excluded Data
 
The following files and directories are generated locally and are not included in the repository:
 
| File or directory | Description |
|---|---|
| `data/raw/ur_fall/` | Original downloaded dataset |
| `data/processed/visual_embeddings_resnet18.npz` | Extracted visual embeddings |
| `data/processed/windows/` | Generated temporal-window datasets |
| `data/processed/binary_windows/` | Generated binary-labelled windows |
| `artifacts/models/` | Trained models and ResNet18 weights |
| `.venv/` | Python virtual environment |
| `__pycache__/` | Python cache files |
 
Cloning the repository is therefore not sufficient to run inference immediately. The dataset must first be prepared, and the required model artifacts must be generated through the training process.
 
## 5. Dataset Citation and Usage Conditions
 
This project uses the UR Fall Detection Dataset introduced in the following publication:
 
Kwolek, B., & Kepski, M. (2014). *Human fall detection on embedded platform using depth maps and wireless accelerometer*. Computer Methods and Programs in Biomedicine, 117(3), 489–501.
 
[Publisher manuscript (PDF)](http://home.agh.edu.pl/~bkw/research/pdf/2014/KwolekKepski_CMBP2014.pdf)
 
Users of the dataset should cite the original publication when using it in their work.
 
**Usage conditions:** The dataset is distributed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0) and is intended for non-commercial academic use. For commercial use, permission must be requested directly from the dataset authors.
 
The original dataset files are not redistributed as part of this repository. Users must obtain the dataset from its [official source](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) and comply with its licensing conditions.
 
The files in `data/processed/` are derived from the dataset (they include the geometric features provided by the dataset authors and interpolated accelerometer measurements). As adapted material, they remain under the same CC BY-NC-SA 4.0 license, with attribution to the original authors.
 