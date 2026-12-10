# Conclusions - Model B: Visual Fall Detection
 
## 1. Objective
 
Model B investigates the feasibility of using RGB visual information for fall detection, as a complement to the geometric and inertial feature-based models developed in Model A.
 
To this end, a transfer learning architecture was implemented using ImageNet-pretrained ResNet18 as a visual feature extractor, together with two supervised classifiers: Logistic Regression and Random Forest.
 
The experiment was conducted using the 11,524 RGB images from `cam0`, aligned with the unified multimodal dataset from UR Fall, and using the same binary label definition introduced in A3.
 
## 2. Main Results
 
The results obtained through sequence-grouped cross-validation show particularly high performance, especially with Random Forest.
 
| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.9552 ± 0.0360 | **0.9818 ± 0.0118** |
| Precision | 0.8215 ± 0.1884 | **0.9663 ± 0.0146** |
| Recall | **0.9347 ± 0.0180** | 0.9239 ± 0.0357 |
| F1-score | 0.8633 ± 0.1173 | **0.9441 ± 0.0136** |
| PR-AUC | 0.9692 ± 0.0226 | **0.9884 ± 0.0056** |
 
Random Forest achieves the best results in four out of five metrics, with relatively low variability across folds. Logistic Regression achieves slightly higher recall, but its behaviour is less consistent, particularly in terms of precision and F1-score.
 
One particularly notable result is that Random Forest produces no false positives across the 8,529 ADL samples analysed, including adversarial scenarios in which people are lying on the floor without having experienced a fall.
 
## 3. Analysis of Behaviour Across Fall Phases
 
The analysis of out-of-fold predictions provides further insight into the behaviour of the Random Forest classifier:
 
| Phase | Samples | Result |
|---|---:|---:|
| Pre-fall | 1,192 | 4.4% false alarms |
| Transition | 900 | 83.1% detection |
| Post-fall | 903 | 100% detection |
 
These results indicate that the model does not simply identify a person lying on the floor after a fall. It also recognises a significant proportion of the frames corresponding to the transition, while maintaining a relatively low false-alarm rate during the preceding period.
 
However, transition detection varies across sequences. For example, fall-03 reaches only 36.7% detection, while fall-06 reaches 46.7%. In contrast, 10 of the 30 sequences achieve 100% detection during this phase.
 
This shows that, despite the very high overall metrics, there are still specific situations in which the model struggles to identify the falling process.
 
## 4. Interpretation of the Results
 
The results suggest that the visual embeddings extracted using ResNet18 contain highly useful information for distinguishing between the situations present in the dataset.
 
One possible explanation is that the pretrained representations capture patterns related to the shape, orientation and spatial configuration of the human body, as well as the relationship between the person and their surroundings.
 
The difference between Logistic Regression and Random Forest also suggests that the visual representations may contain non-linear relationships that the linear classifier cannot adequately exploit.
 
However, the very high results also raise questions about what information the model is actually using. The embeddings may contain contextual scene features, such as the background, lighting, perspective or arrangement of objects.
 
If these features are correlated with the dataset labels, the model may be exploiting correlations specific to the acquisition conditions rather than learning exclusively visual patterns related to falls. This phenomenon is known as *shortcut learning*.
 
This hypothesis was not tested during the original development. It was tested afterwards, during the review of version 1, with the control experiment described at the end of this section.
 
**Post-hoc observation (review of version 1).** The existing out-of-fold predictions already provide indirect evidence in favour of this hypothesis, although they do not prove it. Fall and ADL sequences appear to have been recorded in different rooms (see `reports/urfall_inspection.png`), and Model B assigns very different probabilities to frames with the same posture depending on the type of sequence they come from:
 
| Frames | Number of frames | Mean fall probability (Model B) |
|---|---:|---:|
| Person lying on the ground after a fall | 903 | 0.93 |
| Person lying on the ground in an ADL sequence | 1,450 | 0.02 |
| Person upright before the fall (fall sequences) | 1,192 | 0.22 |
| Person upright in ADL sequences | 6,260 | 0.014 |
 
Model B flags none of the 1,450 ADL frames with the person lying on the ground (`posture_label == 1`), whereas the geometric Model A flags 472 of them. The posture is the same as after a fall, so a difference of this size is more consistent with the model recognising the recording than with it recognising the fall. The numbers can be reproduced with `scripts/analysis/review_v1_checks.py`.
 
**Control experiment (review of version 1).** To test the hypothesis directly, a classifier was trained to separate fall recordings from ADL recordings using only the frames in which the person is upright (`posture_label == -1`). In these frames nobody is falling or lying down, so the posture does not carry the label. The same ResNet18 embeddings, the same Random Forest and the same sequence-grouped five-fold cross-validation as in Model B were used (`scripts/analysis/scene_control_check.py`; results in `experiments/visual/scene_control_results.json`).

| | Result |
|---|---:|
| Frames used | 7,452 (1,192 from 30 fall sequences, 6,260 from 40 ADL sequences) |
| Frame-level ROC-AUC | 1.000 |
| Frame-level balanced accuracy | 1.000 |
| Sequence-level ROC-AUC | 1.000 |
| Sequence-level accuracy | 100% |
| ROC-AUC per fold | 1.0 in all five folds |
| Permutation control (5 repetitions, labels shuffled among sequences) | mean 0.52, range 0.37–0.67 |

The classifier identifies the type of recording perfectly in sequences it has never seen, in every fold, using frames in which there is no fall. The permutation control stays around chance level, so the result is not an artefact of the procedure. The ResNet18 embeddings therefore contain information that identifies the recording, and that information is enough to separate the fall sequences from the ADL sequences.

What this shows and what it does not:

- It shows that a recording signature is available to Model B as a shortcut. This is consistent with the table above, in which Model B flags none of the 1,450 ADL frames with the person lying on the ground, whereas the geometric Model A flags 472 of them.
- It does not show how much of Model B's performance comes from the shortcut. Within the fall recordings, Model B still separates pre-fall frames from post-fall frames (mean fall probability of 0.22 versus 0.93), which the recording alone cannot explain. Model B therefore uses information about the person as well.
- It does not show which element of the recording is responsible. The room, the lighting, the camera position, the clothing and the person are all constant within a recording and may differ between the two types of recording. The activity of the person (walking, sitting, bending) may also differ, although a perfect separation in every frame is much more consistent with the environment than with the activity.

Consequence: the absence of false positives in the ADL sequences in which the person lies on the floor cannot be credited to the model's ability to tell a fall from lying down deliberately. The metrics of Model B probably overestimate its performance in a new environment. A further experiment that controls for the scene (for example, masking the background using the depth information, or evaluating on recordings from a different environment) is still pending.
 
## 5. Limitations
 
Despite the promising results, several limitations should be considered:
 
- **Limited number of sequences:** the 11,524 images come from only 70 sequences. Frames from the same sequence exhibit temporal and visual dependencies.
- **Generalisation across environments:** sequence-grouped validation prevents frames from the same sequence from appearing in both training and validation, but does not guarantee independence from acquisition conditions shared across different sequences.
- **Contextual correlations:** the embeddings identify the type of recording perfectly from upright frames alone (see section 4). The extent to which Model B relies on this signature to detect falls has not been determined, and its metrics probably overestimate its ability to detect falls in a new environment.
- **Lack of explicit temporal information:** each frame is classified independently, without directly analysing trajectory, velocity or movement evolution.
- **Differences from real-world environments:** the dataset does not necessarily represent the diversity of people, homes, lighting conditions, occlusions and fall types that would be encountered in a real application.
 
Therefore, the results should be interpreted as a proof of feasibility on the UR Fall dataset, rather than a direct estimate of the performance that could be expected in production.
 
## 6. Conclusions
 
Model B, a frozen ResNet18 feature extractor combined with a Random Forest classifier, achieves a mean F1-score of 0.9441 and a PR-AUC of 0.9884. However, the control experiment shows that these embeddings also identify the type of recording perfectly from upright frames alone, so these figures cannot be attributed to fall detection alone.
 
The phase-based analysis shows that the model detects 83.1% of transition frames and 100% of post-fall frames, with a 4.4% false-alarm rate during the pre-fall phase. Because the model separates pre-fall from post-fall frames within the fall recordings, it is not using the recording alone, but these figures describe the separation of the situations in this dataset rather than the detection of falls in a new environment.
 
Nevertheless, variability across sequences and the demonstrated dependence of the embeddings on the recording prevent us from concluding that the model has learned a generalisable representation of falls.

Consequently, Model B is considered a promising approach that justifies further exploration of visual information, but additional validation under different conditions is required. In particular, its results on the adversarial ADL sequences should not be read as the ability to tell a fall from lying down deliberately.