# Development Log
 
This document records the main development stages, experiments, design decisions, and methodological changes made throughout the development of the multimodal fall detection system.
 
It is intended to provide a chronological overview of the project, complementing the technical descriptions in the other documentation files. While the final evaluation report focuses on the implemented system and its measured performance, this log preserves the reasoning and experimentation that led to the final approach.
 
The development is organized into successive versions. These labels represent development milestones rather than necessarily separate software releases.
 
---
 
## V1.1 — UR Fall Dataset Review and Selection
 
### Objective
 
Identify a publicly available dataset suitable for developing and evaluating a fall detection system using multiple sensing modalities.
 
### Dataset exploration
 
Several publicly available datasets were considered during the initial research, including:
 
- UR Fall Detection.
- UP-Fall Detection.
- SisFall.
- UMAFall.
- RADHOME.
- mm-ADL.
- Other publicly available fall detection datasets.
 
The datasets were compared according to their available sensing modalities, data format, annotations, accessibility, and suitability for multimodal experimentation.
 
The **UR Fall Detection dataset** was selected as the initial development dataset because it provides synchronized information from RGB cameras, depth cameras, and a three-axis accelerometer. This combination made it possible to investigate both visual and inertial approaches within a single dataset.
 
### Dataset characteristics
 
The selected dataset contains:
 
- 30 fall sequences.
- 40 activities of daily living (ADL) sequences.
- RGB and depth recordings from Kinect sensors.
- Three-axis accelerometer measurements.
 
Fall sequences include two camera perspectives, whereas ADL sequences contain one perspective.
 
The dataset also provides geometric features extracted from depth information, which can be used as an additional input for machine learning models.
 
### Decision and limitations
 
UR Fall was selected as the primary dataset for the project, and the subsequent experiments were developed around its available modalities.
 
However, the dataset is relatively small and does not represent the full diversity of real domestic environments or the population targeted by a practical fall detection system. These limitations were considered throughout the development and are discussed further in the dataset and evaluation documentation.
 
---
 
## V1.2 — Data Inspection and Preprocessing
 
### Objective
 
Inspect the original dataset, understand the structure and synchronization of its different modalities, and generate a unified dataset suitable for model development.
 
### Initial data inspection
 
The original dataset contains separate files for RGB images, depth maps, accelerometer measurements, and additional metadata.
 
An initial inspection was performed to understand:
 
- The structure and naming conventions of the sequences.
- The number of frames and available recordings.
- The differences between fall and ADL sequences.
- The timestamps and sampling frequencies of the camera and accelerometer data.
- The availability and meaning of the provided geometric features.
- Missing values and inconsistencies across recordings.
 
This inspection revealed that the different modalities did not always have identical temporal coverage or the same data structure.
 
For example, the original `data.csv` files did not contain exactly the same columns for fall and ADL sequences. Accelerometer measurements were also not always available throughout the complete duration of a recording.
 
### Preprocessing pipeline
 
A preprocessing pipeline was developed to combine the available information into a unified frame-level dataset.
 
The main operations included:
 
1. **Accelerometer synchronization:** accelerometer measurements were interpolated to the camera frame timestamps.
2. **Geometric feature integration:** the provided depth-derived features were merged using the sequence identifier and frame index.
3. **ADL and fall integration:** both types of sequences were combined into a common dataset.
4. **Missing-value preservation:** missing measurements were retained rather than artificially extrapolated.
5. **Data consistency checks:** duplicated timestamps and incomplete temporal coverage were inspected and handled.
 
The original data were preserved, and the processed dataset was generated separately to maintain traceability and reproducibility.
 
### Result
 
The resulting unified dataset contains 11,524 frame-level samples:
 
| Sequence type | Samples |
|---|---:|
| Fall | 2,995 |
| ADL | 8,529 |
| **Total** | **11,524** |
 
The processed dataset includes the available geometric features, accelerometer measurements, sequence identifiers, frame information, and labels.
 
### Important observations
 
Some recordings contain incomplete accelerometer coverage. In particular, missing directional measurements were identified in parts of `fall-10` and `adl-25`.
 
The `adl-37` sequence also presents a discrepancy between the available camera-derived features and the temporal records in the original metadata. Processing was limited to the frames for which the corresponding temporal information was available.
 
These cases were documented rather than silently discarded or filled with extrapolated values.
 
Further details about the dataset structure and preprocessing decisions are provided in the corresponding documentation files.
 
---
 
 
## V1.3 — Model A Development and Temporal Experiments
 
### Objective
 
Develop an initial machine learning approach based on geometric and inertial information, establish baseline performance, and investigate whether temporal context improves fall detection.
 
### Initial approach: frame-level classification
 
The first approach focused on traditional machine learning models using the geometric features extracted from depth maps and the accelerometer measurements.
 
Two classifiers were initially considered:
 
- **Logistic Regression:** a linear baseline offering relatively simple and interpretable decision boundaries.
- **Random Forest:** a nonlinear ensemble method capable of modelling more complex relationships between input features.
 
Three feature configurations were investigated:
 
1. Geometric features only.
2. Accelerometer features only.
3. Combined geometric and accelerometer features.
 
To evaluate generalization across different recordings, five-fold Stratified Group Cross-Validation was used. Grouping by sequence ensured that frames from the same recording were not distributed across training and validation folds.
 
Missing values were handled within the training pipeline to avoid using information from validation data during preprocessing.
 
### Initial results
 
The best initial configuration was a Random Forest using combined geometric and accelerometer features.
 
| Metric | Mean | Standard deviation |
|---|---:|---:|
| Accuracy | 0.8211 | 0.0958 |
| Precision | 0.7072 | 0.2569 |
| Recall | 0.6322 | 0.1501 |
| F1-score | 0.6433 | 0.1700 |
| PR-AUC | 0.7367 | 0.2005 |
 
The results showed that the model could identify a relevant proportion of fall-related frames, but performance varied considerably between validation folds.
 
Some sequences were particularly challenging. Difficult ADL sequences included `adl-31`, `adl-32`, and `adl-38`, while challenging fall sequences included `fall-03`, `fall-07`, `fall-09`, and `fall-17`.
 
An important limitation of this initial formulation was the use of sequence-level labels: every frame belonging to a fall sequence inherited the fall label, including frames recorded before or after the actual fall event. Consequently, the model was not explicitly learning the temporal distinction between normal activity, the fall transition, and the post-fall state.
 
### Temporal feature experiments
 
To investigate whether short-term motion information could improve classification, a second experiment introduced sliding windows.
 
Windows of 5, 10, and 15 frames were evaluated using a stride of one frame. For each window, statistical features were extracted, including:
 
- Mean.
- Standard deviation.
- Minimum and maximum.
- Range.
- Slope.
 
The same classifier families, feature configurations, and sequence-grouped validation strategy were retained to make the comparison more consistent.
 
The best F1-score was obtained using a Random Forest with combined features and a 5-frame window.
 
| Metric | Mean | Standard deviation |
|---|---:|---:|
| Accuracy | 0.8585 | 0.0916 |
| Precision | 0.8026 | 0.2488 |
| Recall | 0.6470 | 0.1430 |
| F1-score | 0.7003 | 0.1712 |
| PR-AUC | 0.8235 | 0.1770 |
 
The 10-frame configuration achieved the highest reported mean PR-AUC, at 0.8327 ± 0.1766.
 
The results suggested that incorporating short-term temporal information could improve the representation of movement patterns. Nevertheless, overlapping windows are highly correlated, and the approach did not provide a persistent temporal state or explicit event-level reasoning.
 
These window-based experiments were exploratory and were not used in the final Model A deployment configuration.
 
### Further temporal formulation
 
A subsequent experiment explored a more meaningful temporal labelling strategy based on the available posture annotations.
 
The intended distinction was between:
 
- Normal activity and pre-fall frames.
- Fall transition frames.
- Post-fall frames.
 
A binary formulation was also investigated in which the fall class included both the transition and post-fall states, while the no-fall class included ADL and pre-fall frames.
 
For the A3.2 formulation, windows were labelled according to their last frame. This was intended to simulate a real-time prediction setting in which the model only uses information available up to the current frame.
 
Windows of 5, 10, and 15 frames were considered, again with a stride of one frame and sequence-grouped cross-validation.
 
The summary table of this experiment is stored in `experiments/tabular/a3/a3_2/summary.csv` and analysed in `Conclusions_model_A.md` (section 6). With 10-frame windows, the mean F1-score was 0.772 and the mean PR-AUC 0.893, compared with 0.679 and 0.751 for A3.1 at frame level, although the fold-to-fold variability was large (standard deviation of about 0.17 for the F1-score). An earlier version of this log stated that the complete results were not preserved; the stored results were found during the review of version 1 (see V1.9).
 
Importantly, this A3.2 window-based formulation was not used for the final deployment model. The final Model A uses the A3.1 binary target with individual frame-level samples, without temporal-window generation or aggregation. This was a decision taken under tight time constraints (see `Conclusions_model_A.md`, section 8.4).
 
### Decision and lessons learned
 
The initial experiments established a useful baseline and highlighted the importance of temporal labelling.
 
They also showed that frame-level classification metrics alone do not fully describe the behaviour of a fall detection system. In particular, identifying a fall-related frame is not equivalent to detecting a fall event reliably or early enough to be useful.
 
Although temporal windows were investigated during development, the final Model A retained a frame-level architecture. This distinction is important when interpreting the final model's behaviour: it classifies each frame independently and does not explicitly maintain temporal information between consecutive frames.
 
These observations motivated the subsequent refinement of the labelling strategy and the exploration of a complementary visual model.
 
 
---
 
## V1.4 — Redefinition of Fall Labels
 
### Objective
 
Improve the definition of the target classes so that the models focus on the actual fall event rather than simply identifying frames belonging to a recording containing a fall.
 
### Motivation
 
The initial sequence-level labelling strategy assigned the fall label to every frame of a fall sequence. This included frames recorded before the fall occurred.
 
Such a formulation can introduce ambiguity into the learning task: the model is expected to classify normal pre-fall activity as a fall simply because it belongs to a fall recording.
 
To address this issue, the available posture annotations were used to distinguish different temporal stages.
 
### Revised binary labelling
 
The A3.1 binary formulation used the following mapping:
 
| Original posture label | Meaning | Binary label |
|---|---|---|
| -1 | Pre-fall | no_fall |
| 0 | Fall transition | fall |
| 1 | Post-fall | fall |
| ADL sequence | Normal daily activity | no_fall |
 
This definition treats the fall transition and the post-fall state as positive samples.
 
Pre-fall frames remain negative, since the system should not classify a person as having fallen before the event occurs.
 
The original `posture_label` was retained as metadata but excluded from the model input to avoid target leakage.
 
### Impact on the learning task
 
This change made the binary classification task more consistent with the intended application.
 
The A3.1 formulation was used for the final Model A training pipeline. It operates on individual frames, with each frame assigned its corresponding binary target. No temporal windows are generated as part of this final training procedure.
 
A separate A3.2 experiment also investigated the same binary distinction using temporal windows labelled according to their last frame. This was an exploratory approach to incorporating temporal context and simulating online prediction, but it was not used for the final deployment model.
 
The binary target definition does not by itself solve the problem of early fall prediction. A model can still detect a fall only after the transition has progressed sufficiently or after the person has reached the ground.
 
The distinction between detecting a fall event and predicting an imminent fall therefore remains important when interpreting the results.
 
 
---
 
 
 
## V1.5 — Model B Development Using Transfer Learning
 
### Objective
 
Investigate whether visual information from RGB images can complement the geometric and inertial features used by Model A.
 
### Motivation
 
Model A relies on structured features extracted from depth information and accelerometer measurements. Although this approach is computationally lightweight, it depends on the quality and availability of those features.
 
A visual model was therefore explored as an alternative approach capable of learning image representations directly from RGB data.
 
### Architecture
 
Model B uses a ResNet18 convolutional neural network pretrained on ImageNet as a feature extractor.
 
Rather than training the entire network from scratch, the pretrained backbone was kept frozen and its final classification layer was replaced with an identity operation.
 
For each input RGB frame, ResNet18 generates a 512-dimensional feature embedding. These embeddings were precomputed and used as input to a downstream Random Forest classifier trained to distinguish between fall and no-fall samples.
 
Therefore, the final Model B consists of two components:
 
- A frozen ResNet18 network pretrained on ImageNet, used for visual feature extraction.
- A Random Forest classifier trained on the resulting 512-dimensional embeddings.
 
The ResNet18 backbone was not fine-tuned on the UR Fall dataset.
 
### Rationale
 
Transfer learning was selected because the available fall detection dataset is relatively small for training a deep convolutional network from scratch.
 
Using a pretrained visual backbone provides a richer initial representation while reducing the amount of data and computational resources required for training.
 
It also allows the visual representation to be evaluated independently of the structured-feature approach used by Model A.
 
### Limitations
 
The visual model depends on RGB image availability and the visual characteristics of the recorded environment.
 
As the backbone was pretrained on ImageNet and not fine-tuned on fall detection data, its learned representations may not be optimal for distinguishing falls from visually similar daily activities.
 
The model's performance may also be influenced by background information, camera placement, lighting, occlusions, and differences between recording environments.
 
 
 
---
 
## V1.6 — Late Fusion Experiment
 
### Objective
 
Investigate whether combining the predictions of the structured-feature model and the visual model improves overall fall detection performance.
 
### Fusion strategy
 
A late fusion approach was implemented by combining the predicted fall probabilities from Model A and Model B.
 
The fused probability was calculated as the arithmetic mean:
 
\[
P_C(\text{fall}) =
0.5P_A(\text{fall}) + 0.5P_B(\text{fall})
\]
 
The resulting probability was classified using a threshold of 0.5.
 
The fusion weights were fixed at 0.5 for both models and were not optimized using the final evaluation sequences.
 
### Rationale
 
Late fusion was selected because the two models operate on different input representations:
 
- Model A processes geometric and inertial features.
- Model B processes visual features extracted from RGB images.
 
Combining their predictions allows the system to exploit complementary information without requiring a shared feature representation or jointly training both branches.
 
### Considerations
 
The fusion strategy is deliberately simple and provides a baseline for multimodal integration.
 
However, equal weighting does not necessarily represent the optimal contribution of each model. The models may have different confidence distributions, error patterns, and sensitivities to particular activities or sensor failures.
 
Consequently, fusion should be evaluated against the individual models rather than assumed to improve every metric.
 
The resulting combined model is referred to as Model C.
 
---
 
## V1.7 — Implementation of the `FallDetector` Interface
 
### Objective
 
Provide a unified inference interface for the individual models and their late fusion, making it easier to evaluate their behaviour under a common deployment-oriented workflow.
 
### Implementation
 
A `FallDetector` interface was implemented to expose the three model configurations through a common API.
 
The interface supports:
 
- Model A prediction.
- Model B prediction.
- Model C fused prediction.
- Individual frame inference.
- Batch inference.
- Fall probability estimation.
 
The interface separates the model-specific inference logic from the evaluation scripts and provides a consistent way to compare the different approaches.
 
### Design considerations
 
The implementation was intended to simplify experimentation and make the individual models interchangeable from the perspective of the evaluation code.
 
It also provides a foundation for future integration into a larger application.
 
However, a unified inference interface should not be confused with a complete real-time deployment system. Sensor acquisition, synchronization, continuous video processing, alert management, user interaction, and hardware-specific optimization remain separate challenges.
 
---
 
 
 
## V1.8 — Final Training and Deployment-Oriented Evaluation
 
### Objective
 
Train the final model configurations, select a consistent evaluation set, and compare the individual and fused approaches in terms of detection performance, event behaviour, inference latency, and sensor availability.
 
### Data split
 
The final evaluation used fold 3 of the sequence-grouped cross-validation split.
 
The resulting partition contained:
 
- 56 training sequences: 32 ADL and 24 fall sequences.
- 14 evaluation sequences: 8 ADL and 6 fall sequences.
 
The final models were trained using 9,768 samples:
 
| Class | Samples |
|---|---:|
| no_fall | 8,249 |
| fall | 1,519 |
| **Total** | **9,768** |
 
The 14 evaluation sequences had previously been used as validation data in the cross-validation experiments. They were not used to train the final models, but they do not constitute an independent external test set or a new data collection.
 
### Final model configurations
 
The three model configurations were evaluated using a common inference interface.
 
**Model A — Geometric and accelerometer features**
 
Model A uses a Random Forest classifier trained with the A3.1 binary target and a combined set of geometric and accelerometer features.
 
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
 
The unified multimodal dataset contains individual frame-level samples, identified by their sequence name and frame index. During final training, the selected feature columns and binary targets are taken directly from these rows and used to train the Random Forest.
 
Consequently, the final Model A does not use sliding windows or temporal aggregation. Each frame is treated as an individual sample.
 
**Model B — Visual features**
 
Model B uses a frozen ResNet18 backbone pretrained on ImageNet to extract 512-dimensional embeddings from RGB frames.
 
A Random Forest classifier is trained using these embeddings and their corresponding binary fall labels. The ResNet18 backbone is used exclusively as a feature extractor and is not fine-tuned on the UR Fall dataset.
 
**Model C — Late fusion**
 
Model C combines the predicted fall probabilities from Model A and Model B using an equally weighted arithmetic mean.
 
The fusion weights are fixed at 0.5 for both models and are not optimized using the final evaluation sequences.
 
### Evaluation scope
 
The evaluation included:
 
1. Frame-level classification metrics.
2. Fall event detection across the evaluation sequences.
3. Detection latency measured from the beginning of the fall transition.
4. Inference time and throughput.
5. Prediction disagreements between models.
6. Behaviour under simulated sensor modality loss.
 
### Main observations
 
The visual approach (Model B) achieved the strongest overall frame-level F1-score and recall among the three configurations.
 
Model C produced no false positives on the evaluated frames, but its recall was lower than Model B's. This illustrates the trade-off between reducing false alarms and maintaining sensitivity to falls.
 
Model A was substantially faster than the visual approaches, making it an interesting lightweight alternative when computational resources are limited.
 
All three models detected at least part of each of the six fall events in the evaluation set. However, this result should be interpreted cautiously because the number of evaluated fall sequences is small.
 
### Sensor availability experiments
 
Additional experiments investigated how the models behave when input modalities are unavailable.
 
For the inertial ablation, the directional accelerometer components (`Ax`, `Ay`, and `Az`) were replaced with missing values, while the geometric features and the derived `SV_total` signal remained available.
 
This experiment therefore evaluates the loss of directional acceleration components, not complete accelerometer failure.
 
The RGB availability experiment considered the implications of losing the visual modality. Since Model A relies on depth-derived geometric features rather than RGB images, it can remain available if those geometric features and its other inputs are still provided.
 
These experiments represent controlled input-availability tests, not physical sensor disconnection tests or a complete fault-tolerant deployment evaluation.
 
### Outcome
 
The final evaluation established the relative strengths and limitations of the three approaches:
 
- Model A offers low inference cost but lower fall sensitivity.
- Model B provides the strongest overall detection performance in the evaluated dataset, at a higher computational cost.
- Model C reduces false positives in the evaluated set, but does not outperform Model B in every metric.
 
The results also highlighted the importance of evaluating event-level behaviour, sensor availability, and real inference cost rather than relying exclusively on classification accuracy.
 
### Remaining work
 
The system is a research prototype and has not been validated in real domestic environments.
 
Further work should investigate:
 
- Evaluation with additional subjects and independent recordings.
- More diverse ADL activities, particularly those visually or dynamically similar to falls.
- Temporal models and event-level decision strategies.
- Adaptive or learned multimodal fusion.
- Training strategies that explicitly account for missing modalities.
- Robustness to occlusion, lighting changes, camera placement, and sensor synchronization.
- Performance on the hardware intended for deployment.
- Integration of the complete sensing, inference, and alert pipeline.
- Control for the recording scene in the visual model (see V1.9).
- Evaluation on all five folds instead of a single hold-out split (see V1.9).
 
The detailed quantitative results and deployment considerations are presented in the evaluation report.
 
## V1.9 — Review of Version 1 (post-hoc)
 
### Objective
 
Before starting the next phase, the whole of version 1 was reviewed: documentation, code and stored results. The figures quoted in the documents were checked against the stored result files, and the analyses that support the observations below were collected in `scripts/analysis/review_v1_checks.py`. A control experiment on the scene dependence of Model B was added afterwards in `scripts/analysis/scene_control_check.py`.
 
This entry is written after the fact. The observations below were **not** known when the decisions of V1.1–V1.8 were taken, and the documents of those versions have been corrected only where they contradicted the stored results.
 
### Decisions taken during version 1 and their recorded rationale
 
The project had to be completed in a very short time, and several decisions were taken accordingly. The rationale below is the one given by the author of the project.
 
| Decision | Rationale | Consequence |
|---|---|---|
| Fold 3 as the hold-out split | Chosen after seeing the cross-validation results, as the fold with the best potential for the system. | Selection bias in favour of the models. It is the best fold for Models A and C, and it contains none of the adversarial ADL sequences. |
| A3.1 (frame level) as the final Model A instead of the 10-frame window | The improvement of the windowed model did not seem conclusive given the fold-to-fold variability, and the pipeline was kept simple. | The windowed model was not evaluated in the fusion or in the final evaluation. |
| 50/50 average and 0.5 threshold for Model C | A first test of the initial hypothesis that combining both modalities would improve the results. Model B turned out to be much better than Model A, but the fusion was evaluated anyway to check the hypothesis. | Model C does not improve Model B in the cross-validation. No other fusion strategy was explored. |
| Scene dependence of Model B left as a hypothesis | The concern was identified in the analysis of Model B (V1.5), but no experiment was run to test it. | Tested after the fact (observation 2). The embeddings identify the recording perfectly. |
 
### Observations
 
1. **The hold-out split is the easiest fold.** It contains none of the nine ADL sequences in which the person deliberately lies down on the floor. The "0 false positives" of Model C on this split is not representative: over all 70 sequences, Model C produces 135 false positives in ADL frames and Model A produces 752. The difference between Models B and C on the hold-out split is within the uncertainty of a 14-sequence test set. The cross-validation over all 70 sequences is therefore the main reference.
2. **Model B's embeddings identify the recording.** Fall and ADL sequences appear to have been recorded in different rooms (`reports/urfall_inspection.png`). For frames with the same posture, Model B assigns a mean fall probability of 0.93 after a fall but 0.02 in ADL sequences (person lying on the ground), and 0.22 versus 0.014 for upright frames. The geometric Model A, which does not use the image, flags 472 of those 1,450 ADL frames, whereas Model B flags none. This was the indirect evidence. A control experiment was then run (`scripts/analysis/scene_control_check.py`): using only upright frames, in which nobody is falling or lying down, a Random Forest on the ResNet18 embeddings separates fall recordings from ADL recordings perfectly in sequences it has not seen (ROC-AUC of 1.00 at frame and sequence level, in all five folds; about 0.52 in a permutation control). The recording is therefore available to Model B as a shortcut. The experiment does not show how much of Model B's performance depends on it: within the fall recordings, Model B still separates pre-fall from post-fall frames (0.22 versus 0.93). It does not identify which element of the recording is responsible either (room, lighting, camera, clothing, person). Details in `Conclusions_model_B.md`.
3. **The accelerometer-loss test was only partial.** The test removed `Ax`, `Ay` and `Az` but kept `SV_total`. Re-running it gives results one or two frames away from the documented table. Removing `SV_total` as well decreases the F1-score of Model A from 82.28% to 77.24%. The script that produced the original table had not been kept.
4. **Timing figures are batch throughput.** They include image loading and were measured in batches of 64 without a warm-up pass, so the comparison between Models B and C is not reliable.
5. **Documentation corrections.** One figure in `Conclusions_model_B.md` was wrong (10 of 30 sequences, not 11, reach full detection in the transition). The statement that the A3.2 results were not preserved was wrong. The final Model A choice and the participant information were also clarified (the number of participants is not stated on the official dataset page).
 
### Next phase (planned)
 
1. Reduce the dependence of Model B on the recording, now that it has been confirmed (for example, by masking the background using the depth information, or by evaluating on recordings from a different environment). Training only on upright frames to see whether the recordings can be separated has already been done (observation 2).
2. Evaluate on all five folds and report the mean and standard deviation, instead of a single hold-out split.
3. Revisit the temporal window model (A3.2) and temporal persistence for the event-level decision.
 
 