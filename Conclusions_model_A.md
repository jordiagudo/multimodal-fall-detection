# Conclusions - Model A: Fall Detection Using Tabular Features
 
## 1. Methodological Approach
 
### 1.1. Model Description
 
The first fall detection approach (Model A) is based on traditional classifiers using geometric and dynamic features extracted from the UR Fall dataset.
 
Two classification algorithms were considered:
 
- **Logistic Regression:** an interpretable linear baseline used to assess whether the available features can reasonably separate falls from activities of daily living (ADL).
- **Random Forest:** a non-linear model based on ensembles of decision trees, capable of capturing interactions between features without requiring prior scaling.
 
Three feature configurations were investigated:
 
1. **Geometric:** information about the shape, dimensions and occupancy of the person's bounding box.
2. **Acceleration:** features derived from inertial measurements.
3. **Combined:** integration of geometric and acceleration features.
 
### 1.2. Validation and Data Handling
 
All experiments use a **5-fold Stratified Group Cross-Validation** strategy, with samples grouped by sequence.
 
This ensures that all frames or windows belonging to the same sequence are assigned to the same fold, preventing information from a single recording from appearing in both the training and validation sets.
 
The same partitions are maintained across experiments to facilitate comparison.
 
Missing values are handled through median imputation within the training pipeline. Logistic Regression also uses feature scaling.
 
The main metrics are Accuracy, Precision, Recall, F1-score and PR-AUC. The mean and standard deviation across the five folds are reported.
 
It should be noted that observations from the same sequence are temporally correlated. In particular, overlapping windows do not constitute independent observations.
 
---
 
## 2. A1 — Frame-Level Classification Baseline
 
### 2.1. Objective and Methodology
 
A1 establishes the initial baseline by independently classifying each frame.
 
Logistic Regression and Random Forest were compared using the three feature configurations described above.
 
In this initial approach, the original dataset labels are used, assigning a single class to each entire sequence: `fall` or `adl`.
 
### 2.2. Results
 
The best configuration was Random Forest using combined features:
 
| Metric | Mean | Standard deviation |
|---|---:|---:|
| Accuracy | 0.8211 | 0.0958 |
| Precision | 0.7072 | 0.2569 |
| Recall | 0.6322 | 0.1501 |
| F1-score | 0.6433 | 0.1700 |
| PR-AUC | 0.7367 | 0.2005 |
 
The results indicate that combining geometric and acceleration information provides the best overall performance among the configurations studied.
 
### 2.3. Identified Limitations
 
The prediction analysis revealed several limitations:
 
- Some ADL sequences generate frequent false positives, particularly those involving body configurations similar to a fall.
- Some fall sequences are difficult to recognise, such as FALL-03, FALL-07, FALL-09 and FALL-17.
- The model treats each frame independently, without explicitly considering the temporal evolution of the movement.
- The original labels are assigned at sequence level. Therefore, every frame in a fall sequence is labelled as `fall`, including frames before the event and those after it.
 
This last limitation is particularly important: A1's metrics represent frame classification according to the overall sequence label, not precise detection of when a fall occurs.
 
These observations motivated the introduction of temporal information and a more precise definition of the labels.
 
---
 
## 3. A2 — Classification Using Temporal Windows
 
### 3.1. Objective and Methodology
 
A2 investigates whether grouping consecutive frames makes it possible to capture temporal information that is not available through independent frame classification.
 
Sliding windows of 5, 10 and 15 frames were generated, with a one-frame shift between consecutive windows (`stride = 1`).
 
Six temporal descriptors were calculated for each original feature:
 
- Mean.
- Standard deviation.
- Minimum.
- Maximum.
- Range.
- Temporal slope.
 
This represents each window through statistics describing both the feature values and their evolution over the analysed interval.
 
The same classifiers, feature sets and sequence-level partitions used in A1 were maintained.
 
The original sequence labels (`fall` / `adl`) are still used in this experiment.
 
### 3.2. Results
 
The best configuration according to F1-score was Random Forest using combined features and 5-frame windows:
 
| Metric | Mean | Standard deviation |
|---|---:|---:|
| Accuracy | 0.8585 | 0.0916 |
| Precision | 0.8026 | 0.2488 |
| Recall | 0.6470 | 0.1430 |
| F1-score | 0.7003 | 0.1712 |
| PR-AUC | 0.8235 | 0.1770 |
 
The configuration using 10-frame windows achieves the highest mean PR-AUC (0.8327 ± 0.1766).
 
### 3.3. Main Observations
 
Adding temporal context improves the overall results compared with A1, particularly precision and F1-score.
 
The analysis of probabilities for each sequence also reveals behaviours that are not visible through the global metrics alone:
 
- Predictions are more stable over time than those from A1.
- FALL-17 shows a noticeable improvement, particularly during the second half of the sequence.
- FALL-03 remains difficult to detect, whereas FALL-18 is consistently recognised.
- ADL-31 continues to generate false alarms.
- ADL-38 shows a partial reduction in fall probability, but maintains high values during part of the sequence.
 
### 3.4. Identified Limitations
 
Despite the improvement, A2 retains a fundamental limitation: windows still inherit the overall sequence label.
 
Therefore, windows from a fall sequence are also classified as `fall` before the fall actually occurs.
 
A2 incorporates temporal statistics, but does not have an explicit temporal memory mechanism.
 
These results show that temporal context provides value, but also indicate that the problem definition needs to be revisited to distinguish between the different phases of a fall.
 
---
 
## 4. A3 — Redefining Temporal Labels
 
### 4.1. Objective
 
A3 introduces a more precise binary definition to distinguish normal activities from the phases associated with a fall.
 
The dataset's `posture_label` information is used to construct a new target variable, without incorporating this label as an input feature for the model.
 
The new classification is:
 
| Original label | New label | Interpretation |
|---|---|---|
| ADL, any posture | `no_fall` | Daily activity |
| Fall, posture -1 | `no_fall` | Pre-fall phase |
| Fall, posture 0 | `fall` | Fall transition |
| Fall, posture 1 | `fall` | Post-fall phase |
 
This definition allows the model to learn to distinguish between periods preceding a fall and the movement associated with the event.
 
The frame-level distribution is:
 
| Class | Number of frames |
|---|---:|
| `no_fall` | 9,721 |
| `fall` | 1,803 |
 
Of the positive frames, 900 correspond to the transition and 903 to the post-fall phase.
 
A3 is divided into two complementary approaches: frame-level binary classification (A3.1) and binary classification using temporal windows (A3.2).
 
---
 
## 5. A3.1 — Frame-Level Binary Classification
 
### 5.1. Methodology
 
A3.1 applies the new binary definition while retaining the frame-level classification structure used in A1.
 
The same classifiers, feature sets and sequence-level partitions are used.
 
The partitions are generated based on the original class (`fall` / `adl`) to preserve the same folds as in previous experiments. However, the variable used to train and evaluate the classifier is the new binary label (`binary_target`).
 
### 5.2. Results
 
The best configuration is again Random Forest using combined features:
 
| Metric | Mean |
|---|---:|
| Accuracy | 0.8942 |
| Precision | 0.7092 |
| Recall | 0.7153 |
| F1-score | 0.6793 |
| PR-AUC | 0.7513 |
 
### 5.3. Analysis by Fall Stage
 
The new definition makes it possible to study transition detection and post-fall detection separately.
 
| Stage | Recall |
|---|---:|
| Fall transition | 44.3% |
| Post-fall | 96.1% |
 
The results reveal a significant difference between the two phases.
 
The model recognises the post-fall body configuration very well, but struggles to identify the transition movement.
 
This indicates that a substantial part of the overall performance comes from detecting the person once they are already on the floor, rather than recognising the falling process itself.
 
This limitation motivates experiment A3.2, which combines the new binary definition with the temporal window representation.
 
---
 
## 6. A3.2 — Binary Classification Using Temporal Windows
 
### 6.1. Objective and Methodology
 
A3.2 combines the two improvements introduced previously:
 
- The binary label definition from A3.1.
- Temporal feature extraction using windows from A2.
 
Three datasets were generated using windows of 5, 10 and 15 frames, with `stride = 1`.
 
Each window's label corresponds to the state of its last frame. This makes it possible to simulate causal classification: the decision is made using the information available up to the end of the window.
 
The two classifiers and three feature configurations were maintained, together with the same five sequence-grouped folds.
 
### 6.2. Main Results
 
The best configuration is Random Forest using combined features and 10-frame windows:
 
| Metric | Mean | Standard deviation |
|---|---:|---:|
| Accuracy | 0.9280 | 0.0445 |
| Precision | 0.8322 | 0.2769 |
| Recall | 0.7647 | 0.0479 |
| F1-score | 0.7724 | 0.1653 |
| PR-AUC | 0.8927 | 0.1011 |
 
### 6.3. Comparison Between Window Sizes
 
| Metric | W5 | W10 | W15 |
|---|---:|---:|---:|
| F1-score | 0.7691 | **0.7724** | 0.7549 |
| Precision | 0.8295 | **0.8322** | 0.8301 |
| Recall | 0.7588 | **0.7647** | 0.7369 |
| PR-AUC | 0.8740 | **0.8927** | 0.8925 |
 
The differences between W5 and W10 are small, but W10 provides the best overall balance.
 
W15 does not provide a clear improvement and results in lower recall. For this reason, W10 is provisionally selected as the main configuration.
 
### 6.4. Comparison with A3.1
 
| Metric | A3.1 (frames) | A3.2 (W10) |
|---|---:|---:|
| Accuracy | 0.8942 | **0.9280** |
| Precision | 0.7092 | **0.8322** |
| Recall | 0.7153 | **0.7647** |
| F1-score | 0.6793 | **0.7724** |
| PR-AUC | 0.7513 | **0.8927** |
 
A3.2 improves all four main metrics compared with A3.1.
 
This improvement suggests that temporal information helps characterise patterns associated with a fall more effectively.
 
However, the comparison should be interpreted cautiously: A3.1 is evaluated at frame level, whereas A3.2 is evaluated at window level. Furthermore, overlapping windows are correlated observations. Therefore, the metrics do not represent exactly the same evaluation unit.
 
### 6.5. Detection by Fall Stage
 
One of the main objectives of A3.2 is to improve fall transition detection, which showed limited results in A3.1.
 
| Stage | A3.1 | A3.2 W5 | A3.2 W10 | A3.2 W15 |
|---|---:|---:|---:|---:|
| Transition (`posture_label = 0`) | 44.3% | 58.1% | **58.6%** | 57.0% |
| Post-fall (`posture_label = 1`) | 96.1% | 91.6% | **92.5%** | 86.2% |
 
W10 increases transition recall by approximately 14 percentage points compared with A3.1.
 
Post-fall detection remains high, although it is slightly lower than that of the frame-level model.
 
This analysis shows that the improvement in A3.2 is not limited to recognising the final posture: it also increases the ability to identify windows associated with the fall transition.
 
The values correspond to windows grouped according to the label of their last frame, not to independent fall events.
 
---
 
## 7. Cross-Experiment Analysis: Adversarial ADLs and False Positives
 
### 7.1. Identifying Adversarial Scenarios
 
Visual inspection of the ADL sequences made it possible to identify two types of activities in which the person lies down:
 
- **ADL-36 and ADL-37:** the person lies on a bed.
- **ADL-30 to ADL-35 and ADL-38 to ADL-40:** the person deliberately lies down on the floor in a controlled manner.
 
The second group represents a particularly challenging scenario for fall detection.
 
Although labelled as ADL, these sequences can generate geometric configurations and dynamic patterns similar to those of an actual fall.
 
For this reason, they are considered **adversarial ADL scenarios**.
 
The original dataset labels have been preserved without modification. No samples were removed or relabelled to artificially improve the metrics.
 
### 7.2. False Positives in A3.2
 
The distribution of false positives from the best A3.2 model (Random Forest + Combined + W10) was analysed using out-of-fold predictions.
 
| Activity group | False positives | Rate |
|---|---:|---:|
| Adversarial ADLs (30–35, 38–40) | 373 / 2,274 | 16.40% |
| Remaining ADLs | 21 / 5,887 | 0.36% |
 
The false-positive rate for adversarial ADLs is approximately 46 times higher than that of the remaining activities.
 
This difference shows that errors are not distributed uniformly across daily activities.
 
The sequences with the highest number of false positives are:
 
| Sequence | False positives | Total windows | Rate |
|---|---:|---:|---:|
| ADL-38 | 139 | 318 | 43.7% |
| ADL-32 | 89 | 191 | 46.6% |
| ADL-31 | 68 | 241 | 28.2% |
| ADL-35 | 37 | 271 | 13.7% |
| ADL-33 | 33 | 191 | 17.3% |
 
These five sequences account for 366 of the 373 false positives among adversarial ADLs.
 
### 7.3. Error Distribution Across Folds
 
| Fold | False positives | ADL windows | Rate |
|---|---:|---:|---:|
| 1 | 7 | 1,093 | 0.6% |
| 2 | 0 | 1,724 | 0.0% |
| 3 | 0 | 1,302 | 0.0% |
| 4 | 317 | 2,214 | 14.3% |
| 5 | 70 | 1,828 | 3.8% |
 
Fold 4 contains most of the false positives, mainly due to the adversarial ADL sequences ADL-31, ADL-32 and ADL-38.
 
This concentration explains a large part of the variability in results across folds.
 
### 7.4. Interpretation
 
The analysis makes it possible to distinguish between two situations:
 
- Conventional daily activities have a very low false-positive rate.
- Voluntary activities involving lying down on the floor are much more difficult to distinguish from a fall.
 
These errors remain false positives with respect to the dataset labels and represent a genuine model limitation. However, they also reveal an inherent ambiguity in the problem: two actions with different intentions can produce very similar geometric and dynamic patterns.
 
In a real home monitoring system, this limitation could be addressed by incorporating contextual information and confirmation mechanisms before escalating an alert.
 
For example, the system could analyse subsequent immobility, ask the user whether they are all right, or request confirmation before notifying a caregiver.
 
---
 
## 8. Overall Conclusions for Model A
 
The experiments provide several conclusions.
 
### 8.1. Value of Temporal Information
 
A2 shows that grouping consecutive frames and extracting temporal statistics improves the results compared with independent frame classification.
 
A3.2 reinforces this conclusion: combining temporal information with a more precise label definition provides a clear improvement over A3.1.
 
### 8.2. Importance of Label Definition
 
The binary relabelling introduced in A3 makes it possible to distinguish frames preceding a fall from those associated with the transition and the subsequent posture.
 
This distinction is essential to prevent the system from learning to treat an entire fall sequence as a positive event, regardless of when the fall actually occurs.
 
### 8.3. Detection Limitations
 
Despite the improvement achieved by A3.2, transition recall is 58.6% with W10.
 
This means that a significant proportion of transition windows are still not correctly recognised.
 
Furthermore, confusion with adversarial ADLs shows that geometric and acceleration features are not always sufficient to distinguish an accidental fall from a similar voluntary movement.
 
### 8.4. Model Selection
 
The provisionally selected configuration is:
 
**Random Forest + Combined Features + 10-Frame Windows.**
 
This configuration provides the best overall balance among the alternatives studied in A3.2 and improves the main metrics compared with previous experiments.
 
The selection remains provisional until multimodal evaluation and inference tests using new data have been completed.
 
**Update — model used in the final pipeline.** The model finally used in Model C and in the final evaluation is not this configuration but **A3.1** (Random Forest + Combined Features, frame level). This was a decision taken under tight time constraints. The mean improvement of W10 over A3.1 (F1-score 0.772 vs 0.679, precision 0.832 vs 0.709, PR-AUC 0.893 vs 0.751) was judged not conclusive, since the fold-to-fold standard deviations are large (about 0.17 for F1-score and 0.28 for precision), and it was preferred not to add complexity to the pipeline. In addition, A3.1 produces frame-level predictions that can be combined directly with Model B (see `Conclusions_model_C.md`, section 2), whereas the windowed model is evaluated per window (see section 6.4). The windowed configuration was therefore not evaluated in the multimodal fusion or in the final evaluation, and remains a candidate for future work, especially because of its higher transition recall.
 
### 8.5. Dataset Limitations and Real-World Applicability
 
The results must be interpreted in the context of the characteristics of the UR Fall dataset.
 
The experimental sequences do not cover the full variability of a real domestic environment, particularly regarding:
 
- Diversity in age, body type and physical abilities.
- Use of canes, walkers or other assistive devices.
- Occlusions caused by furniture or other objects.
- Different lighting conditions and camera positions.
- Different fall speeds and types.
- Daily activities with patterns similar to those of a fall.
 
Therefore, the current results constitute an experimental proof of feasibility, but not a validation of a system ready for deployment in a home environment.