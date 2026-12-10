# Conclusions – Deployment Evaluation
 
## 1. Objective
 
After developing and evaluating the three fall detection approaches (Models A, B and C), a unified inference interface was implemented and an additional evaluation focused on potential deployment was prepared.
 
The objective of this phase is to assess the models' behaviour on sequences that were not used to train the final models, measure their performance and latency, and investigate what happens when one of the information sources is unavailable.
 
This phase also makes it possible to analyse errors at sequence level rather than only at frame level. This distinction is important in a real-world application: the system must detect a fall as an event and do so as early as possible.
 
---
 
## 2. Deployment Model Preparation
 
### 2.1. Training and Test Split
 
A dedicated deployment split was created from the partitions used in the previous cross-validation experiments.
 
**Fold 3** was selected, containing:
 
- **56 training sequences:** 32 ADL and 24 fall sequences.
- **14 test sequences:** 8 ADL and 6 fall sequences.
 
The test sequences are:
 
| Type | Sequences |
|---|---|
| ADL | adl-01, adl-05, adl-06, adl-09, adl-18, adl-22, adl-25, adl-27 |
| Falls | fall-08, fall-14, fall-16, fall-21, fall-22, fall-26 |
 
The final models were trained exclusively on the 56 training sequences. The 14 test sequences were reserved for evaluating these final models.
 
This split ensures that the final models have not directly learned from the sequences used to calculate the deployment results.
 
**Methodological limitation:** the 14 sequences come from the same dataset and had already appeared as validation data in the previous cross-validation experiments. Therefore, although they were not used to train the final models, they do not constitute a fully independent external benchmark or a new data collection.
 
**Selection of the fold:** fold 3 was chosen after the cross-validation results were known, as the fold with the best potential for the system, and under tight time constraints. This introduces a selection bias in favour of the models: fold 3 is the fold with the highest F1-score for Models A and C (see `scripts/analysis/review_v1_checks.py`). In addition, none of the nine ADL sequences in which the person deliberately lies down on the floor (`adl-30` to `adl-35` and `adl-38` to `adl-40`) is in the test set, so the hardest negative examples are only present in training. For these reasons, the cross-validation over all 70 sequences is the main reference of this project, and the results of this hold-out split must be considered secondary.
 
### 2.2. Training the Final Models
 
Two independent branches were trained:
 
- **Model A:** Random Forest using the geometric and acceleration features from the multimodal dataset.
- **Model B:** Random Forest operating on 512-dimensional visual embeddings extracted using ResNet18.
 
For Model B, ResNet18 with ImageNet-pretrained weights is used as a feature extractor. Its final classification layer is replaced with a 512-dimensional embedding output. The backbone remains frozen: no fine-tuning was performed on fall detection data.
 
Both models were trained using the same 9,768 samples:
 
| Class | Training samples |
|---|---:|
| No fall | 8,249 |
| Fall | 1,519 |
| **Total** | **9,768** |
 
The trained models and visual feature extractor were saved as local artifacts under `artifacts/models/`, a directory excluded from version control.
 
### 2.3. Inference Interface
 
The `FallDetector` class was implemented to load the final models and perform inference using either branch or both branches.
 
The interface provides:
 
- `predict_a()` and `predict_a_batch()`: inference using Model A.
- `predict_b()` and `predict_b_batch()`: inference using Model B.
- `predict_c()` and `predict_c_batch()`: fusion of predictions from both models.
 
The interface supports both single-sample inference and batch inference. It also provides the fall probabilities estimated by each model, rather than only the final classification.
 
### 2.4. Fusion Strategy
 
Model C uses a late fusion strategy based on the arithmetic mean of the probabilities produced by the two branches:
 
\[
P_C(\text{fall}) =
0.5 P_A(\text{fall}) + 0.5 P_B(\text{fall})
\]
 
The final prediction is positive when the combined probability is equal to or greater than 0.5.
 
This strategy makes it possible to combine heterogeneous information sources without directly merging geometric, dynamic and visual features into a single representation space.
 
The 50/50 weights were kept as a fixed configuration. They were not optimised using the test set.
 
---
 
## 3. Deployment Evaluation
 
### 3.1. Test Set Characteristics
 
The evaluation was carried out on the 14 selected sequences, comprising a total of 1,756 frames:
 
| Class | Frames |
|---|---:|
| Fall | 284 |
| No fall | 1,472 |
| **Total** | **1,756** |
 
Classification was evaluated at frame level, while event detection and latency were also analysed at sequence level.
 
The same data and frame alignment were used for all three models. The correspondence between `sequence_name`, `frame_index` and the labels was checked before calculating the results.
 
### 3.2. Frame-Level Results
 
| Metric | Model A | Model B | Model C |
|---|---:|---:|---:|
| Accuracy | 95.05% | **98.41%** | 97.89% |
| Precision | 97.58% | 95.71% | **100.00%** |
| Recall / Sensitivity | 71.13% | **94.37%** | 86.97% |
| F1-score | 82.28% | **95.04%** | 93.03% |
| PR-AUC | 0.919 | 0.993 | **0.994** |
 
The confusion matrices are:
 
| Model | TP | FP | FN | TN |
|---|---:|---:|---:|---:|
| A | 202 | 5 | 82 | 1,467 |
| B | 268 | 12 | 16 | 1,460 |
| C | 247 | 0 | 37 | 1,472 |
 
Model B achieves the highest F1-score and the best balance between sensitivity and precision. It detects 268 of the 284 fall frames, with 12 false positives.
 
Model C achieves 100% precision on this test set: it produces no false positives. However, its sensitivity is lower than Model B's, as it fails to detect 37 fall frames.
 
Model A achieves high precision but considerably lower sensitivity. Nevertheless, it produces only five false positives.
 
These results confirm that the visual branch is particularly effective at identifying fall frames in this dataset. The 50/50 fusion reduces incorrect positive predictions compared with Model B, but also loses part of the sensitivity achieved by the latter.
 
Three observations help to interpret these results:
 
- **The 12 false positives of Model B are all pre-fall frames** of two fall sequences (nine in `fall-08` and three in `fall-14`). None of them is in an ADL sequence. The boundary between the pre-fall and transition labels is an annotation and may be ambiguous, so some of these frames may be early detections rather than errors. They have not been inspected visually.
- **The absence of false positives in Model C is not representative.** The test set contains none of the adversarial ADL sequences. In the cross-validation over all 70 sequences, Model C produces 135 false positives in ADL frames (113 of them in `adl-38`) and Model A produces 752.
- **The difference between Models B and C is within the uncertainty of the test set.** A sequence-level bootstrap (5,000 resamples) gives a 95% interval of −0.050 to +0.010 for the F1-score difference between C and B. Only Model A is clearly below the other two (95% interval of its F1-score: 0.760 to 0.875).
 
### 3.3. Sequence-Level Results
 
To evaluate event detection, a fall was considered detected if the model produced at least one positive prediction during the fall transition or the post-fall phase. Positive predictions during the pre-fall phase were not counted as valid detections.
 
| Result | Model A | Model B | Model C |
|---|---:|---:|---:|
| Detected falls | 6/6 | 6/6 | 6/6 |
| Falls detected during the transition | 6/6 | 6/6 | 6/6 |
| ADL sequences with false alarms | 1/8 | 0/8 | 0/8 |
 
All three models detect the six falls in the test set at sequence level. Furthermore, all three produce at least one detection during the transition phase of every fall.
 
This is a positive result, but it must be interpreted alongside the frame-level metrics: detecting a fall at some point in a sequence does not necessarily mean detecting it continuously or from the beginning of the transition.
 
Model A generates false alarms in one of the eight ADL sequences, whereas Models B and C generate none.
 
Note that this criterion is permissive: a single positive frame during the transition or post-fall phase is enough to count a fall as detected, and no temporal persistence is required. Likewise, a single false-positive frame is enough for an ADL sequence to count as having a false alarm.
 
### 3.4. Detection Latency
 
Detection latency was calculated as the time elapsed between the beginning of the fall transition and the first frame classified as a fall from that point onwards.
 
| Latency | Model A | Model B | Model C |
|---|---:|---:|---:|
| Mean | 344.7 ms | **83.3 ms** | 183.7 ms |
| Median | 250.5 ms | **66.5 ms** | 200.5 ms |
 
Model B achieves the lowest detection latency. On this test set, it detects falls approximately 83 ms after the beginning of the transition, on average.
 
Model C has intermediate latency, while Model A is the slowest.
 
The latency of Model B is 0 ms in three of the six sequences (`fall-08`, `fall-14` and `fall-26`), which means that its first positive frame coincides with the beginning of the transition. In `fall-08` and `fall-14`, Model B also produced positive predictions before the transition (nine and three pre-fall frames). Those frames are counted as false positives and not as early detections, and they are not included in the latency.
 
These values are particularly relevant for an assistance system for older adults: faster detection may allow verification or assistance procedures to begin sooner.
 
It should be noted that latency was measured on recorded sequences, not in a complete real-time test with a person and connected sensors.
 
### 3.5. Inference Time
 
The time required to process the 1,756 frames in the test set was measured:
 
| Model | Total time | Time per frame | Throughput |
|---|---:|---:|---:|
| A | 0.059 s | 0.034 ms | 29,771 FPS |
| B | 21.408 s | 12.191 ms | 82 FPS |
| C | 20.424 s | 11.631 ms | 86 FPS |
 
Model A has a very low computational cost. The main inference cost comes from Model B, which must process the images with ResNet18 to obtain visual embeddings.
 
The measured time for Model B is below the 33.3 ms available per frame in a 30 FPS stream. Therefore, on the hardware used and with GPU acceleration, the model's computational cost appears compatible with this processing rate.
 
However, this comparison does not guarantee real-time operation on the final device. It does not include data acquisition, sensor communication, transmission, alert management or other system tasks.
 
Model C's time was measured as a complete inference involving both branches. The small difference compared with Model B should be interpreted cautiously, as it may be influenced by variability in GPU load and measurements.
 
The timings include image loading, transforms and ResNet18 inference. They were measured in batches of 64 frames, running the models in the order A, B, C and without a warm-up pass. This has three consequences. First, the figures are batch throughput, not the latency of a single frame in a 30 FPS stream, which would be processed one frame at a time. Second, the fact that Model C appears faster than Model B (which it includes) may be explained by GPU warm-up and by the images already being in the operating system cache when Model C was run, rather than by a real difference; this has not been verified. Third, the GPU model was not recorded, so the figures cannot be compared with other hardware.
 
---
 
## 4. Failure Analysis
 
### 4.1. Differences Between Fall Phases
 
The models' behaviour was analysed separately during the transition and post-fall phases.
 
| Sequence | Model A: missed transition frames | Model B: missed transition frames | Model C: missed transition frames |
|---|---:|---:|---:|
| fall-08 | 25/30 | 0/30 | 4/30 |
| fall-14 | 9/30 | 0/30 | 7/30 |
| fall-16 | 7/30 | 7/30 | 6/30 |
| fall-21 | 16/30 | 5/30 | 9/30 |
| fall-22 | 15/30 | 4/30 | 8/30 |
| fall-26 | 10/30 | 0/30 | 3/30 |
 
Across these six sequences, none of the three models fails to detect frames during the post-fall phase.
 
The main challenge is therefore detecting the transition. Once the person is already lying on the floor, visual and geometric features are easier to distinguish from normal activities. During the falling movement, however, postures and changes in position can be more ambiguous.
 
Model A is particularly vulnerable during this phase, with a high number of missed frames in `fall-08`, `fall-21` and `fall-22`.
 
Model B behaves more consistently, although it also misses some transition frames in `fall-16`, `fall-21` and `fall-22`.
 
Model C generally falls between the two individual models, which is consistent with the probability-averaging strategy used.
 
### 4.2. False Alarms During Normal Activities
 
Model A's false alarms are concentrated in a single sequence:
 
- `adl-27`: five frames incorrectly classified as falls.
- Maximum fall probability among these frames: 0.819.
 
Models B and C produce no false positives in any of the eight ADL sequences in the test set. The 12 false positives of Model B are pre-fall frames of fall sequences (see section 3.2). Note also that the test set contains none of the adversarial ADL sequences, so this analysis does not include the situations in which the geometric branch is expected to fail the most.
 
This suggests that certain postures or movements during normal activities may be confused with a fall by the geometric and dynamic branch. It would be useful to visually inspect this sequence and examine its features to identify the specific cause.
 
The particular movement responsible for these incorrect predictions has not yet been verified.
 
### 4.3. Disagreements Between Branches
 
The predictions of the three models were compared frame by frame:
 
| Comparison | Frames with different predictions |
|---|---:|
| A vs B | 85 |
| A vs C | 50 |
| B vs C | 35 |
 
Most disagreements occur in fall sequences, particularly in `fall-08`.
 
This indicates that the two branches do not provide exactly the same information and may react differently to certain postures and movement phases.
 
Fusion can change some decisions made by each individual branch, but a 50/50 average does not guarantee an overall improvement. In this experiment, Model C reduces false alarms compared with Model B, but also loses some sensitivity and increases latency.
 
One possible direction for future work would be to investigate adaptive weights, probability calibration or fusion strategies that take the confidence of each modality into account.
 
---
 
## 5. Sensor and Modality Availability Analysis
 
### 5.1. Accelerometer Loss
 
An explicit test was performed to simulate the loss of the accelerometer axis data.
 
To do so, the three dynamic variables (`Ax`, `Ay`, `Az`) were replaced with missing values (`NaN`) in every sample of the test set. The geometric features were left unchanged. The derived total acceleration signal (`SV_total`), which is computed from the same accelerometer, was not removed, so this test simulates the loss of the three axis components and not the loss of all acceleration information.
 
The pipeline was able to perform inference without errors thanks to the model's missing-value imputation mechanism.
 
The results are:
 
| Model A metric | Normal data | Without Ax, Ay, Az |
|---|---:|---:|
| TP | 202 | 214 |
| FP | 5 | 7 |
| FN | 82 | 70 |
| TN | 1,467 | 1,465 |
| Precision | 97.58% | 96.83% |
| Recall | 71.13% | 75.35% |
| F1-score | 82.28% | 84.75% |
 
On this test set, removing the accelerometer data produces a small improvement in recall and F1-score, at the cost of two additional false alarms.
 
This result is interesting because it shows that the geometric branch can continue providing useful information without the acceleration variables.
 
However, it cannot be concluded that the accelerometer is unnecessary or detrimental. The result may depend on the specific characteristics of the dataset, the data distribution and the behaviour of the imputer. The test should be repeated with more data and under different conditions before making a design decision.
 
**Re-run (review of version 1).** The script that produced the table above was not kept in the repository. The test was reproduced with `scripts/analysis/review_v1_checks.py`, which retrains Model A on the deployment training split; the normal-data baseline matches exactly (TP 202, FP 5, FN 82, TN 1,467). With `Ax`, `Ay` and `Az` missing, the re-run gives TP 213, FP 8, FN 71 and TN 1,464 (precision 96.38%, recall 75.00%, F1-score 84.36%). This is one or two frames away from the table above and leads to the same conclusion. When `SV_total` is also removed, so that no acceleration information is left, performance clearly decreases: TP 185, FP 10, FN 99 and TN 1,462 (precision 94.87%, recall 65.14%, F1-score 77.24%, compared with 82.28% with the normal data). Therefore, the apparent robustness to the loss of the accelerometer holds only while `SV_total` remains available.
 
### 5.2. Camera Loss
 
Model B depends on RGB images, whereas Model A uses geometric and acceleration features.
 
Therefore, if the RGB camera becomes unavailable, Model B cannot continue performing inference. Model A provides a possible alternative branch, provided that its own data sources remain available.
 
In the deployment evaluation, Model A achieved:
 
- Frame-level recall: 71.13%.
- F1-score: 82.28%.
- Detected fall sequences: 6/6.
- ADL sequences with false alarms: 1/8.
 
These results provide an estimate of the behaviour of this alternative on the test set.
 
No physical camera failure was simulated, and no automatic mechanism to detect camera loss was implemented. This is therefore an analysis of branch availability, rather than a complete validation of fault tolerance.
 
### 5.3. Branch Availability
 
The scenarios considered can be summarised as follows:
 
| Scenario | Available branch | Expected behaviour |
|---|---|---|
| All sensors available | A + B | Fusion C can be used |
| Accelerometer axes unavailable (`SV_total` retained) | A with imputation + B | A has been verified to continue operating; B does not depend on the accelerometer. If `SV_total` is also lost, the performance of A decreases (section 5.1) |
| RGB camera unavailable | A | A can be used as an alternative |
| Geometric/dynamic branch unavailable | B | B can be used as an alternative |
| Both branches unavailable | None | No prediction is possible |
 
A real implementation would require a modality-monitoring mechanism to detect missing, corrupted or outdated data and select the available branch.
 
It would also be important to distinguish between the loss of the RGB camera and the loss of the sensor providing geometric information. These are different information sources and should not be considered equivalent.
 
---
 
## 6. Differences Between the Dataset and a Real Home Environment
 
Despite the positive results, the UR Fall dataset has important limitations when compared with the intended application scenario: an older adult living at home.
 
Some relevant differences include:
 
### 6.1. People and Physical Diversity
 
The sequences in the dataset do not necessarily represent the diversity of older adults who would use the system.
 
Age, height, body type, reduced mobility, use of walkers or canes, and other conditions may significantly change visual and dynamic features.
 
Therefore, the system should be validated with people of different ages and physical abilities.
 
### 6.2. Environment and Recording Conditions
 
Camera conditions, lighting, sensor position and room layout in a controlled dataset may differ considerably from those found in a real home.
 
A home environment may include:
 
- Changes in lighting throughout the day.
- Shadows, reflections and backlighting.
- Furniture that partially occludes the person.
- Different distances and orientations relative to the camera.
- Pets or other people appearing in the image.
- Changes in furniture arrangement.
 
These factors may particularly affect the visual model and geometric feature extraction.
 
### 6.3. Daily Activities
 
The normal activities of an older adult may be more varied than those represented in the dataset.
 
For example, bending down to pick up an object, sitting down quickly, lying on a sofa, leaning against furniture or temporarily losing balance may produce patterns similar to those of a fall.
 
This makes it particularly important to have more challenging ADL examples and data recorded in real homes.
 
### 6.4. Sensor Quality and Availability
 
In a real deployment, issues may arise that are not reproduced in a recorded dataset:
 
- Sensor disconnections or interruptions.
- Missing or corrupted data.
- Desynchronisation between the camera and accelerometer.
- Changes in device position.
- Variations in sampling frequency.
- Processing limitations on the final device.
 
Furthermore, the accelerometer information used in this project is not necessarily equivalent to the data that could be obtained from a mobile or wearable device carried by an older adult.
 
It would be necessary to investigate how to integrate these sensors into the actual system and ensure that their data remain synchronised.
 
### 6.5. Privacy and User Acceptance
 
The use of cameras inside a home raises privacy and user acceptance concerns.
 
One possible development direction would be to investigate complementary sensors such as mmWave radar or WiFi CSI, which could provide information about movement and presence without requiring conventional RGB image capture.
 
These modalities would also require specific datasets and validation before they could be integrated into the detector.
 
---
 
## 7. Conclusions and Potential Improvements
 
The deployment experiments show that all three models can detect the six falls in the test set at sequence level, including at least one detection during the transition phase.
 
Model B achieves the best overall performance in this experiment, with an F1-score of 95.04%, a recall of 94.37% and a mean detection latency of 83.3 ms.
 
Model C eliminates false alarms on this test set (which contains none of the hardest ADL sequences, see section 2.1), but reduces sensitivity compared with Model B. This confirms that modality fusion can be useful for changing the trade-off between sensitivity and false alarms, but does not necessarily improve every metric at the same time.
 
Although Model A performs worse at detecting transitions, it has a very low computational cost and can act as an alternative branch when visual information is unavailable.
 
The accelerometer-loss test also shows that Model A can continue operating using geometric features and imputing the missing dynamic variables. Performance does not deteriorate on this particular test set when only `Ax`, `Ay` and `Az` are removed, although this behaviour should be validated with more data. It does decrease when `SV_total` is also removed (section 5.1).
 
These results should also be read together with two open issues of version 1: the hold-out split is secondary to the cross-validation (section 2.1), and Model B may be partly recognising the recording scene rather than the fall (see `Conclusions_model_B.md`). Both are planned to be addressed in the next phase.
 
Based on the observations, the following future work directions are proposed:
 
1. **Improve early detection:** investigate temporal models or prediction strategies that can identify fall patterns before the person reaches the floor.
 
2. **Improve multimodal fusion:** investigate adaptive weights, probability calibration or mechanisms that take the confidence of each branch into account.
 
3. **Add temporal persistence:** prevent a single positive prediction from immediately triggering an alarm by using hysteresis or temporal windows. The reduction in false alarms would need to be balanced against the additional latency.
 
4. **Train with missing modalities:** incorporate samples with partially or completely missing sensors during training to improve robustness to real failures.
 
5. **Expand daily activity coverage:** include movements that are difficult to distinguish from falls, such as sitting down quickly, bending down or lying down.
 
6. **Validate in real environments:** record data in homes and with people of different ages and physical abilities.
 
7. **Investigate complementary sensors:** explore mmWave radar or WiFi CSI as additional information sources that could reduce dependence on RGB cameras.
 
8. **Control for the recording scene:** check whether the visual model can separate fall and ADL recordings from the background alone, and repeat the visual experiments with the background controlled.
 
9. **Evaluate on all five folds:** repeat the final evaluation on each of the five folds, instead of a single hold-out split, and report the mean and standard deviation.
 
Overall, this phase has made it possible to move from individual experiments to an initial integrated inference interface, with an evaluation on sequences not used for final training, performance and latency measurements, and an initial analysis of modality availability.
 
The results are promising for a prototype, but external validation under real domestic conditions would still be required before considering the system ready for assistive use.