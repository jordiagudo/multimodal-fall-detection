# Evaluation V1 — Deployment-Oriented Evaluation
 
## 1. Evaluation Overview
 
### 1.1 Objective
 
This document presents the final evaluation of the three fall detection approaches developed during the project.
 
The objective is to compare their performance not only in terms of frame-level classification, but also from a deployment-oriented perspective. In particular, the evaluation considers:
 
- Frame-level classification performance.
- Fall event detection.
- Detection latency.
- Computational cost and inference throughput.
- Prediction disagreements between models.
- Behaviour under reduced sensor availability.
- Limitations when transferring the system from a controlled dataset to real domestic environments.
 
Three model configurations are evaluated:
 
- **Model A:** Random Forest using combined geometric and accelerometer features.
- **Model B:** ResNet18-based visual feature extraction with a downstream classifier.
- **Model C:** Late fusion of Models A and B.
 
The evaluation focuses on the behaviour of the implemented inference models. It does not represent a complete end-to-end deployment test involving continuous sensor acquisition, real-time synchronization, alert generation, or integration into a physical device.
 
---
 
## 2. Experimental Setup
 
### 2.1 Dataset partition
 
The evaluation uses fold 3 of the sequence-grouped cross-validation partition.
 
| Partition | ADL sequences | Fall sequences | Total |
|---|---:|---:|---:|
| Training | 32 | 24 | 56 |
| Evaluation | 8 | 6 | 14 |
 
The evaluation sequences were:
 
**ADL sequences**
- `adl-01`
- `adl-05`
- `adl-06`
- `adl-09`
- `adl-18`
- `adl-22`
- `adl-25`
- `adl-27`
 
**Fall sequences**
- `fall-08`
- `fall-14`
- `fall-16`
- `fall-21`
- `fall-22`
- `fall-26`
 
The final models were trained using 9,768 samples:
 
| Class | Samples |
|---|---:|
| no_fall | 8,249 |
| fall | 1,519 |
| **Total** | **9,768** |
 
The evaluation partition contains 1,756 frames:
 
| Class | Frames |
|---|---:|
| no_fall | 1,472 |
| fall | 284 |
| **Total** | **1,756** |
 
An important methodological consideration is that these 14 sequences had previously been used as validation data during cross-validation. They were not included in the training of the final models, but they should not be considered an independent external test set. Consequently, the results provide a comparative evaluation within UR Fall rather than evidence of generalization to unseen datasets or real domestic environments.
 
Fold 3 was selected after the cross-validation results were known, as the fold with the best potential for the system, and under tight time constraints. This introduces a selection bias in favour of the models: fold 3 is the fold with the highest F1-score for Models A and C (see `scripts/analysis/review_v1_checks.py`). In addition, none of the nine ADL sequences in which the person deliberately lies down on the floor (`adl-30` to `adl-35` and `adl-38` to `adl-40`) is in the evaluation partition, so the hardest negative examples are only present in training. The cross-validation over all 70 sequences is therefore the main reference of the project, and the results below must be considered secondary.
 
 
### 2.2 Model configurations
 
The three evaluated configurations use different input representations.
 
| Model | Input | Approach |
|---|---|---|
| A | Geometric and accelerometer features | Random Forest |
| B | RGB images | Frozen ResNet18 feature extraction and Random Forest classifier |
| C | Model A and Model B predictions | Late fusion |
 
**Model A — Structured features**
 
Model A uses a Random Forest classifier trained with the combined feature set, consisting of geometric and accelerometer information.
 
The final model uses 12 input features:
 
- `HeightWidthRatio`
- `MajorMinorRatio`
- `BoundingBoxOccupancy`
- `MaxStdXZ`
- `HHmaxRatio`
- `H_mm`
- `D_mm`
- `P40`
- `SV_total`
- `Ax`
- `Ay`
- `Az`
 
Its final training configuration uses the A3.1 binary target definition. The original posture annotation is retained as metadata but is not used as an input feature.
 
The model operates at frame level: each input sample corresponds to an individual frame from the unified multimodal dataset. The Random Forest is trained directly on these frame-level feature vectors, without generating temporal windows or applying temporal aggregation.
 
**Model B — Visual features**
 
Model B uses a ResNet18 backbone pretrained on ImageNet to extract 512-dimensional image embeddings.
 
The ResNet18 backbone is frozen and its final classification layer is replaced with an identity operation. It is therefore used exclusively as a feature extractor and is not fine-tuned on UR Fall.
 
The resulting embeddings are passed to a Random Forest classifier trained to produce fall probabilities.
 
**Model C — Late fusion**
 
Model C combines the predicted fall probabilities from Models A and B using an arithmetic mean:
 
\[
P_C(\text{fall}) =
0.5P_A(\text{fall}) + 0.5P_B(\text{fall})
\]
 
The final prediction uses a threshold of 0.5.
 
The fusion weights are fixed and are not optimized using the evaluation sequences.
 
### 2.3 Evaluation methodology
 
The evaluation is performed at two complementary levels:
 
- **Frame level:** each frame is classified as `fall` or `no_fall`.
- **Event level:** each fall sequence is considered a separate event, and the evaluation checks whether the model produces at least one positive prediction during the fall transition.
 
This distinction is important. A model can detect a fall event while still missing many individual frames during the transition. Conversely, good frame-level metrics do not necessarily guarantee that a fall will be detected early enough to be useful.
 
---
 
## 3. Frame-Level Performance
 
### 3.1 Classification metrics
 
The following table summarizes the performance of the three configurations over the 1,756 evaluation frames.
 
| Metric | Model A | Model B | Model C |
|---|---:|---:|---:|
| Accuracy | 95.05% | **98.41%** | 97.89% |
| Precision | 97.58% | 95.71% | **100.00%** |
| Recall | 71.13% | **94.37%** | 86.97% |
| F1-score | 82.28% | **95.04%** | 93.03% |
| PR-AUC | 0.919 | 0.993 | **0.994** |
| False positives | 5 | 12 | **0** |
| False negatives | 82 | **16** | 37 |
 
### 3.2 Interpretation
 
**Model A**
 
Model A achieves high precision (97.58%), meaning that most frames classified as falls are indeed positive according to the dataset labels.
 
However, its recall is considerably lower (71.13%). It misses 82 of the 284 fall-labelled frames.
 
This indicates that the structured-feature approach is relatively conservative: when it predicts a fall, it is usually correct, but it does not identify all fall-related frames.
 
Its main advantage is its very low computational cost, discussed in Section 6.
 
**Model B**
 
Model B achieves the strongest overall F1-score (95.04%) and recall (94.37%) among the three configurations.
 
It identifies most fall-labelled frames while maintaining relatively high precision (95.71%). It produces 16 false negatives and 12 false positives.
 
These results suggest that the visual representation captures useful information for distinguishing falls from daily activities in the evaluated sequences.
 
However, this performance should be interpreted in the context of the dataset size and recording conditions. It does not establish equivalent performance in different rooms, camera configurations, or real domestic environments.
 
The 12 false positives of Model B are all pre-fall frames of two fall sequences (nine in `fall-08` and three in `fall-14`); none is in an ADL sequence. The boundary between the pre-fall and transition labels is an annotation and may be ambiguous, so some of these frames may be early detections rather than errors. They have not been inspected visually. A control experiment has shown that the ResNet18 embeddings identify the type of recording perfectly from upright frames alone, so Model B may be partly recognising the recording rather than the fall (see `Conclusions_model_B.md`).
 
**Model C**
 
The fused model achieves 100% precision and produces no false positives in the evaluation set.
 
Nevertheless, its recall (86.97%) is lower than that of Model B, resulting in 37 false negatives.
 
The fusion therefore provides a different trade-off: it eliminates false alarms in this particular evaluation set but misses more fall-labelled frames than the visual model alone.
 
The absence of false positives is not representative, because this evaluation set contains none of the adversarial ADL sequences. In the cross-validation over all 70 sequences, Model C produces 135 false positives in ADL frames (113 of them in `adl-38`), and Model A produces 752.
 
### 3.3 Main finding
 
Model B provides the strongest overall frame-level classification performance according to F1-score and recall.
 
Model C is particularly interesting when minimizing false positives is important, although this comes at the cost of lower sensitivity.
 
Model A provides a lightweight alternative with high precision but substantially lower recall.
 
No single model is best across every metric. The appropriate configuration would depend on the intended application and the relative cost of false alarms, missed falls, and computational requirements.
 
On this evaluation partition, the difference between Models B and C is within the uncertainty of a 14-sequence test set: a sequence-level bootstrap (5,000 resamples) gives a 95% interval of −0.050 to +0.010 for the F1-score difference between C and B. Only Model A is clearly lower (95% interval of its F1-score: 0.760 to 0.875). The comparison between B and C is better supported by the cross-validation over all 70 sequences, where Model B is clearly ahead (see `Conclusions_model_C.md`).
 
---
 
## 4. Event-Level Evaluation
 
### 4.1 Fall event detection
 
Frame-level metrics do not fully describe the ability of a system to detect complete fall events.
 
For this reason, the six fall sequences in the evaluation partition were inspected individually.
 
All three models produced at least one positive prediction during the fall transition in all six sequences.
 
| Model | Detected fall events | Detection rate |
|---|---:|---:|
| Model A | 6 / 6 | 100% |
| Model B | 6 / 6 | 100% |
| Model C | 6 / 6 | 100% |
 
This is a promising result, but the number of evaluated events is small. It should not be interpreted as evidence that the models will detect every fall in real-world conditions.
 
Furthermore, detecting at least one positive frame during a transition does not mean that the entire transition was correctly classified or that the system detected the event sufficiently early.
 
### 4.2 False alarms during ADL sequences
 
The eight ADL sequences were also inspected for false alarms.
 
| Model | ADL sequences with false alarms | False-alarm sequences |
|---|---:|---|
| Model A | 1 / 8 | `adl-27` |
| Model B | 0 / 8 | None |
| Model C | 0 / 8 | None |
 
Model A produced false-positive predictions in five frames of `adl-27`. The maximum predicted fall probability among these frames was 0.819.
 
The specific activity responsible for these false positives was not independently identified, so no particular movement or behaviour can be attributed to this error.
 
Models B and C did not produce false alarms in the evaluated ADL sequences.
 
This result is consistent with the frame-level precision figures, although the small number of ADL sequences limits the strength of the conclusion. In addition, none of the adversarial ADL sequences is part of this evaluation set, so the situations in which the geometric branch is expected to fail the most are not represented.
 
Event-level criteria are permissive: a single positive frame during the transition or post-fall phase is enough to count a fall as detected, and a single false-positive frame is enough for an ADL sequence to count as having a false alarm. No temporal persistence is required.
 
### 4.3 Missed frames during fall transitions
 
The following table shows the number of missed fall-labelled frames within the first 30 frames of each fall transition.
 
| Fall sequence | Model A | Model B | Model C |
|---|---:|---:|---:|
| `fall-08` | 25 | 0 | 4 |
| `fall-14` | 9 | 0 | 7 |
| `fall-16` | 7 | 7 | 6 |
| `fall-21` | 16 | 5 | 9 |
| `fall-22` | 15 | 4 | 8 |
| `fall-26` | 10 | 0 | 3 |
 
None of the three models missed all post-fall frames in these six sequences.
 
The results show that event detection and transition classification are not equivalent. A model can detect an event while missing a substantial proportion of the frames during the transition.
 
Model B performs particularly well in several sequences, including `fall-08`, `fall-14`, and `fall-26`. However, its performance is not uniform across all events.
 
The results also suggest that the fused model does not consistently improve transition detection over the visual model.
 
---
 
## 5. Detection Latency
 
### 5.1 Methodology
 
Detection latency measures the time between the beginning of the annotated fall transition and the first positive prediction produced by the model.
 
This provides a more practical perspective than simply counting detected events, since a positive prediction occurring early in the transition may be more useful than one occurring only after the person has reached the ground.
 
The following values summarize the latency measured across the evaluated fall events.
 
### 5.2 Results
 
| Metric | Model A | Model B | Model C |
|---|---:|---:|---:|
| Mean latency | 344.7 ms | **83.3 ms** | 183.7 ms |
| Median latency | 250.5 ms | **66.5 ms** | 200.5 ms |
 
### 5.3 Interpretation
 
Model B achieves the lowest mean and median detection latency.
 
Its median latency of 66.5 ms indicates that, in the evaluated sequences, it typically produced its first positive prediction shortly after the annotated transition began.
 
Model C presents intermediate latency, while Model A has the highest latency.
 
These results are consistent with the stronger transition-frame recall observed for Model B.
 
The latency of Model B is 0 ms in three of the six sequences (`fall-08`, `fall-14` and `fall-26`), which means that its first positive frame coincides with the beginning of the transition. In `fall-08` and `fall-14`, Model B also produced positive predictions before the transition (nine and three pre-fall frames). Those frames are counted as false positives and not as early detections, and they are not included in the latency.
 
However, latency should be interpreted carefully:
 
- It is measured from the annotated beginning of the fall transition, not from the beginning of a complete real-world incident.
- It does not include sensor acquisition, communication, processing outside the model, or alert delivery.
- It is based on only six fall events.
- A positive prediction is not necessarily equivalent to a reliable or confirmed alarm.
 
Therefore, these values describe model-level detection behaviour under the evaluated conditions, not end-to-end system response time.
 
---
 
## 6. Inference Performance
 
### 6.1 Methodology
 
The computational performance of the three configurations was measured over the same 1,756 evaluation frames.
 
The measurements focus on inference execution time and throughput.
 
They do not include the complete processing pipeline required by a real deployment, such as camera acquisition, accelerometer synchronization, geometric feature extraction, communication, or alert management.
 
The timings do include image loading, transforms and ResNet18 inference. They were measured in batches of 64 frames, running the models in the order A, B, C and without a warm-up pass. The figures are therefore batch throughput, not the latency of a single frame in a stream processed one frame at a time. The GPU model was not recorded.
 
### 6.2 Results
 
| Metric | Model A | Model B | Model C |
|---|---:|---:|---:|
| Total inference time | 0.059 s | 21.408 s | 20.424 s |
| Average time per frame | 0.034 ms | 12.191 ms | 11.631 ms |
| Throughput | 29,771 FPS | 82 FPS | 86 FPS |
 
### 6.3 Interpretation
 
**Model A — Lightweight inference**
 
Model A has an extremely low computational cost compared with the visual approaches.
 
Its measured inference time is negligible in comparison with the other models, making it an interesting option for environments with limited computational resources.
 
However, its lower recall must also be considered when assessing its suitability.
 
**Model B — Visual inference**
 
Model B requires substantially more computation due to the ResNet18 feature extraction stage.
 
Its measured average inference time is approximately 12.2 ms per frame.
 
For reference, a 30 FPS video stream has a frame interval of approximately 33.3 ms. The measured inference time is below this interval on the hardware used for the experiment.
 
This suggests that the visual model could be compatible with a 30 FPS inference workload on the tested hardware, assuming the remaining processing stages do not exceed the available time budget.
 
It does not guarantee that the complete system will operate at 30 FPS, particularly on a lower-powered target device.
 
**Model C — Fused inference**
 
Model C has a measured average inference time of 11.631 ms per frame, slightly lower than Model B.
 
Although the fused configuration executes both model branches, this small difference should not be interpreted as evidence that fusion is computationally more efficient.
 
Measurement variability and execution overhead may explain the difference. In particular, the models were run in the order A, B, C without a warm-up pass, so Model B may have absorbed the GPU warm-up and the first read of the image files from disk, whereas Model C found the images already in the operating system cache; this has not been verified. A more controlled benchmarking procedure would be needed to establish the exact computational cost of the fused approach.
 
### 6.4 Deployment considerations
 
The measurements were obtained on the development hardware and should not be directly extrapolated to a mobile or embedded device.
 
A deployment-oriented benchmark should also consider:
 
- CPU and GPU availability.
- Memory consumption.
- Model loading and initialization time.
- Image preprocessing and resizing (included in the measurements above, but only in batch mode).
- Sensor acquisition and synchronization.
- Geometric feature extraction.
- Continuous inference over long periods.
- Communication and alert generation.
 
Consequently, the reported throughput represents model inference performance rather than complete system throughput.
 
---
 
## 7. Prediction Analysis
 
### 7.1 Model disagreements
 
To understand how the individual models contribute to the fused approach, their predictions were compared frame by frame.
 
| Model comparison | Disagreeing frames |
|---|---:|
| Model A vs Model B | 85 |
| Model A vs Model C | 50 |
| Model B vs Model C | 35 |
 
Most disagreements occurred within fall sequences, particularly `fall-08`.
 
This indicates that the models do not make identical decisions and that their errors are not entirely redundant.
 
The fusion process changes some of these decisions, but it does not necessarily correct every error.
 
### 7.2 Interpretation of late fusion
 
The arithmetic-mean fusion strategy provides a simple way to combine the structured and visual approaches.
 
However, the evaluation demonstrates that combining models does not automatically improve every performance metric.
 
Model C achieves the highest precision and PR-AUC, but its recall and F1-score are lower than those of Model B.
 
This behaviour is consistent with the fact that the fused probability can move some predictions below the classification threshold, even when one of the individual models assigns a high fall probability.
 
The fixed 0.5/0.5 weighting is a baseline rather than an optimized fusion strategy.
 
Future work could investigate:
 
- Validation-based fusion weight selection.
- Calibration of individual model probabilities.
- Adaptive weighting according to sensor availability or prediction confidence.
- More advanced fusion mechanisms.
- Temporal consistency constraints.
 
Any optimization should be performed using training or validation data, keeping the final evaluation data separate.
 
---
 
## 8. Sensor Availability and Ablation
 
### 8.1 Motivation
 
A practical multimodal system should be able to handle situations in which one or more sensors become unavailable or produce incomplete measurements.
 
This section investigates how the implemented models behave under selected input-availability conditions.
 
The experiments are controlled modifications of the available data. They do not represent physical sensor disconnection tests or a complete fault-tolerant deployment system.
 
### 8.2 Loss of directional accelerometer components
 
The first experiment evaluates Model A after replacing the directional accelerometer components `Ax`, `Ay`, and `Az` with missing values.
 
The geometric features remain available, and the derived `SV_total` signal is retained.
 
Therefore, this experiment represents the loss of directional acceleration components, not complete accelerometer failure.
 
The model's existing missing-value handling is used to process the modified input.
 
#### Results
 
| Metric | Original input | Directional components missing |
|---|---:|---:|
| True positives | 202 | 214 |
| False positives | 5 | 7 |
| False negatives | 82 | 70 |
| True negatives | 1,467 | 1,465 |
| Precision | 97.58% | 96.83% |
| Recall | 71.13% | 75.35% |
| F1-score | 82.28% | 84.75% |
 
#### Interpretation
 
In this particular evaluation, removing the directional acceleration components results in a small increase in recall and F1-score, accompanied by a slight decrease in precision.
 
This does not demonstrate that accelerometer information is unnecessary or harmful.
 
Several factors limit the interpretation:
 
- `SV_total` remains available.
- Only one evaluation partition is considered.
- The model's missing-value handling influences the resulting predictions.
- The experiment does not simulate all possible accelerometer failures.
- The dataset may not contain enough diversity to establish the general importance of each sensor component.
 
A more complete investigation would compare different combinations of available inertial signals across multiple independent recordings.
 
**Re-run (review of version 1).** The script that produced the table above was not kept in the repository. The test was reproduced with `scripts/analysis/review_v1_checks.py`, which retrains Model A on the deployment training split; the original-input baseline matches exactly (TP 202, FP 5, FN 82, TN 1,467). With the directional components missing, the re-run gives TP 213, FP 8, FN 71 and TN 1,464 (precision 96.38%, recall 75.00%, F1-score 84.36%). This is one or two frames away from the table above and leads to the same conclusion. When `SV_total` is also removed, so that no acceleration information is left, performance clearly decreases: TP 185, FP 10, FN 99 and TN 1,462 (precision 94.87%, recall 65.14%, F1-score 77.24%, compared with 82.28% with the original input). The apparent robustness to the loss of the directional components therefore holds only while `SV_total` remains available.
 
### 8.3 Loss of the RGB modality
 
Model B depends on RGB images, whereas Model A uses geometric features extracted from depth information together with accelerometer features.
 
Consequently, the loss of RGB information prevents Model B from operating normally, but does not necessarily prevent Model A from producing predictions.
 
The structured-feature branch can remain available as long as its geometric and inertial inputs are still accessible.
 
This distinction is important: loss of the RGB modality is not equivalent to complete camera failure. In particular, Model A depends on depth-derived geometric information.
 
The experiment therefore describes modality availability at the model-input level rather than demonstrating full camera fault tolerance.
 
### 8.4 Modality availability overview
 
The expected behaviour of the implemented architecture under selected availability conditions can be summarized as follows:
 
| Available inputs | Expected behaviour |
|---|---|
| Geometric, inertial, and RGB information | Models A and B available; Model C can perform fusion |
| Geometric and inertial information, without RGB | Model A remains available |
| RGB information, without geometric or inertial inputs | Model B remains available |
| Directional accelerometer components missing, but other Model A inputs available | Model A can use its existing missing-value handling |
| Neither branch has sufficient valid inputs | No reliable prediction can be produced |
 
A practical implementation would need to monitor missing, corrupted, stale, or unsynchronized sensor inputs and explicitly define how the system responds to each condition.
 
---
 
## 9. Deployment Considerations and Limitations
 
The evaluation demonstrates that the proposed approaches can distinguish fall-related activity from ADL recordings within the UR Fall dataset.
 
However, several limitations must be considered before transferring the system to a real domestic environment.
 
### 9.1 Dataset diversity
 
UR Fall contains a limited number of recordings, and the official dataset page does not report participant information.
 
It does not necessarily represent the movement patterns, physical capabilities, or mobility conditions of the intended population.
 
Additional recordings should include:
 
- A wider range of participants and body types.
- Different mobility capabilities and walking aids.
- More diverse fall directions and movement patterns.
- A wider variety of daily activities.
- Different indoor environments and room layouts.
 
### 9.2 Difficult daily activities
 
Some daily activities can resemble falls in terms of posture or movement.
 
Examples include:
 
- Bending down to pick up objects.
- Sitting down quickly.
- Lying on a bed or sofa.
- Leaning close to the floor.
- Deliberately lying on the floor.
 
These activities are particularly relevant because a fall detection system must distinguish actual falls from normal but unusual movements.
 
The dataset also contains deliberately challenging ADL sequences involving lying on the floor. Such recordings should be retained as difficult negative examples rather than automatically discarded simply because they resemble falls.
 
### 9.3 Environmental and visual variability
 
Visual models may be sensitive to environmental characteristics that are not directly related to the person's movement.
 
Potential sources of variation include:
 
- Lighting conditions and shadows.
- Camera placement and orientation.
- Occlusions caused by furniture.
- Changes in room layout.
- Multiple people or pets.
- Different floor and background appearances.
 
A control experiment on upright frames shows that the visual embeddings identify the type of recording (fall or ADL) perfectly, even though no fall is present in those frames (see `Conclusions_model_B.md`). Further evaluation should determine how much of the performance of the visual models depends on this signature, for example by masking the background or by evaluating on recordings from a different environment.
 
### 9.4 Sensor reliability
 
A real system must handle more than complete sensor loss.
 
Potential problems include:
 
- Missing or corrupted measurements.
- Timestamp inconsistencies.
- Sensor desynchronization.
- Changes in sampling frequency.
- Incorrect camera positioning.
- Partial occlusions.
- Incomplete feature extraction.
 
The current experiments provide an initial investigation of missing input information, but they do not cover the full range of sensor failures.
 
### 9.5 Accelerometer representativeness
 
The accelerometer measurements available in UR Fall are part of the original recording setup.
 
They should not automatically be assumed to behave like measurements from a wearable device or a mobile device carried by an older person.
 
Sensor placement, orientation, sampling frequency, and attachment conditions can significantly affect the resulting measurements.
 
Additional experiments would be required before transferring the inertial approach to a different hardware configuration.
 
### 9.6 Privacy and alternative sensing technologies
 
Continuous RGB monitoring can introduce privacy concerns in domestic environments.
 
Alternative sensing technologies, including millimetre-wave radar and Wi-Fi Channel State Information (CSI), could be investigated as complementary or privacy-oriented alternatives.
 
These approaches would require their own data collection, preprocessing, and evaluation procedures. Their suitability cannot be established from the current UR Fall experiments alone.
 
### 9.7 End-to-end deployment requirements
 
The current prototype focuses on model inference and comparative evaluation.
 
A complete fall detection system would additionally require:
 
- Continuous sensor acquisition.
- Reliable multimodal synchronization.
- Online feature extraction.
- Temporal decision logic.
- False-alarm management.
- Alert generation and communication.
- Monitoring of sensor availability.
- Hardware-specific optimization.
- Validation in realistic domestic environments.
 
The current results should therefore be understood as an evaluation of the implemented detection models, not as evidence of a complete, deployment-ready fall detection product.
 
---
 
## 10. Conclusions and Future Work
 
### 10.1 Conclusions
 
The evaluation provides several relevant findings.
 
**Model B achieves the strongest overall detection performance.**
 
The ResNet18-based visual approach obtains the highest F1-score and recall among the three configurations. It also achieves the lowest measured detection latency in the evaluated fall events. This result must be read together with the control experiment of the review of version 1: the visual embeddings identify the type of recording perfectly from upright frames alone, so the model may be partly recognising the recording rather than the fall (see `Conclusions_model_B.md`).
 
**Model C offers a different precision-recall trade-off.**
 
The late fusion approach produces no false positives in the evaluation set and achieves the highest precision. However, its recall is lower than Model B's, showing that simple fusion does not necessarily improve every metric.
 
**Model A provides a lightweight alternative.**
 
The Random Forest using geometric and accelerometer features has a substantially lower computational cost than the visual approaches. Nevertheless, its lower recall indicates that it misses more fall-related frames.
 
**Event-level detection is promising but requires further validation.**
 
All three models detect at least part of each of the six evaluated fall transitions. However, the small number of events and the lack of an independent external test set prevent strong conclusions about real-world reliability.
 
**Sensor availability requires further investigation.**
 
The directional accelerometer ablation shows that Model A can retain its predictive capability when those components are missing in the evaluated data. However, the derived acceleration magnitude remains available, and the experiment does not demonstrate complete sensor independence.
 
Overall, Model B provides the strongest performance within the evaluated dataset, Model C offers a potentially useful alternative when false positives are particularly costly, and Model A remains attractive from a computational perspective.
 
None of the three configurations has yet demonstrated sufficient generalization to be considered validated for real domestic deployment.
 
### 10.2 Future work
 
Several directions could improve the system and provide stronger evidence of its practical suitability.
 
**More representative evaluation data**
 
- Collect recordings from more participants.
- Include a wider range of daily activities and fall scenarios.
- Evaluate in different rooms and domestic environments.
- Use independent datasets and recordings not involved in model development.
 
**Improved temporal modelling**
 
- Investigate temporal models that use information across multiple frames.
- Build on the exploratory window-based experiments conducted during development, while evaluating whether explicit temporal modelling improves detection.
- Develop event-level decision strategies.
- Introduce temporal persistence or hysteresis to reduce isolated false predictions.
- Study earlier detection during the fall transition.
 
The final Model A currently classifies individual frames using the A3.1 binary target. The window-based A2 and A3.2 approaches were exploratory experiments and were not part of the final deployment configuration.
 
**Improved multimodal fusion**
 
- Investigate adaptive fusion weights.
- Calibrate the probability outputs of individual models.
- Explore confidence-based or learned fusion mechanisms.
- Evaluate fusion behaviour when individual modalities become unavailable.
 
**Robustness to missing modalities**
 
- Train models with simulated missing sensor inputs.
- Evaluate different combinations of available sensor components.
- Investigate corrupted, delayed, and unsynchronized measurements.
- Define explicit fallback strategies for each branch.
 
**Visual robustness and privacy**
 
- Reduce the influence of the recording on the visual model (the control experiment showed that upright frames alone separate fall and ADL recordings perfectly), for example by masking the background using the depth information or by evaluating on recordings from a different environment.
- Evaluate person-focused visual representations.
- Repeat the evaluation on all five folds instead of a single hold-out split.
- Explore depth-based and alternative sensing approaches.
- Study mmWave radar and Wi-Fi CSI as potential privacy-oriented modalities.
 
**Deployment and hardware optimization**
 
- Benchmark inference on the intended target hardware.
- Measure complete pipeline latency rather than model inference alone.
- Evaluate memory consumption and sustained operation.
- Integrate sensor monitoring, event management, and alert generation.
 
### 10.3 Final assessment
 
The project establishes a working multimodal fall detection prototype and provides an initial comparison between structured-feature, visual, and late-fusion approaches.
 
The results are encouraging within the UR Fall dataset, particularly for the visual model. However, the limited dataset diversity, small number of evaluated fall events, and absence of independent real-world validation remain significant limitations.
 
The prototype should therefore be considered a foundation for further research and development rather than a system ready for unsupervised use in real domestic environments.