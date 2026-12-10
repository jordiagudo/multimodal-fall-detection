# UR Fall Detection Dataset
 
## 1. General Description
 
The **UR Fall Detection Dataset** was selected for the development of the fall detection prototype. It is a multimodal dataset that enables the study of fall detection by combining visual and inertial information.
 
The dataset contains recordings of participants performing the activities, with a total of:
 
- **30 fall sequences** (*fall*).
- **40 activities of daily living sequences** (*Activities of Daily Living, ADLs*).
 
The data were recorded in controlled indoor settings using Microsoft Kinect sensors and accelerometers. This provides access to different sources of information:
 
- RGB images.
- Depth maps.
- Three-axis acceleration signals.
 
### Reason for Selection
 
This dataset was selected mainly because it provides visual and inertial information associated with the same activity sequences. This makes it particularly interesting for developing and studying a multimodal detection system.
 
Furthermore, depth maps make it possible to investigate the geometry and movement of a person without relying exclusively on the visual appearance of RGB images.
 
Despite its limitations in terms of participant information and recording conditions, it is considered a suitable basis for developing an initial experimental prototype.
 
## 2. File Structure
 
The original data have been downloaded and organised under `data/raw/ur_fall/`.
 
```text
data/raw/ur_fall/
 
├── downloads/
│   ├── fall-01-cam0-d.zip
│   ├── fall-01-cam0-rgb.zip
│   ├── fall-01-cam1-d.zip
│   ├── fall-01-cam1-rgb.zip
│   ├── fall-01-data.csv
│   ├── fall-01-acc.csv
│   ├── ...
│   ├── adl-01-cam0-d.zip
│   ├── adl-01-cam0-rgb.zip
│   ├── adl-01-data.csv
│   ├── adl-01-acc.csv
│   └── ...
│
├── sequences/
│   ├── fall-01/
│   │   ├── fall-01-cam0-d/
│   │   ├── fall-01-cam0-rgb/
│   │   ├── fall-01-cam1-d/
│   │   ├── fall-01-cam1-rgb/
│   │   ├── fall-01-data.csv
│   │   └── fall-01-acc.csv
│   ├── ...
│   └── adl-01/
│       ├── adl-01-cam0-d/
│       ├── adl-01-cam0-rgb/
│       ├── adl-01-data.csv
│       └── adl-01-acc.csv
│
└── provided_features/
    ├── urfall-cam0-adls.csv
    └── urfall-cam0-falls.csv
```
 
Sequences are identified using a prefix:
 
- `fall-XX`: fall sequence.
- `adl-XX`: daily activity sequence.
 
The number `XX` identifies the corresponding sequence.
 
### 2.1. RGB Images and Depth Maps
 
The ZIP files contain the images from each camera, stored in PNG format.
 
| Suffix | Content |
|---|---|
| `cam0-rgb` | RGB images from camera 0 |
| `cam0-d` | Depth maps from camera 0 |
| `cam1-rgb` | RGB images from camera 1 |
| `cam1-d` | Depth maps from camera 1 |
 
RGB images have a resolution of **640 × 480 pixels** and three colour channels.
 
Depth maps also have a resolution of **640 × 480 pixels**, but are 16-bit monochrome images. Their pixel values represent distance information rather than colour intensity.
 
Depth can be obtained from the pixel value using the conversion specified in the original documentation:
 
\[
d(x,y)=\frac{C_i \cdot P(x,y)}{65535}
\]
 
where:
 
- \(P(x,y)\) is the original pixel value.
- \(C_i\) is a constant that depends on the camera and sequence type.
- \(d(x,y)\) is the estimated distance in millimetres.
 
The constants specified for the dataset are:
 
| Sequence Type | Camera | \(C_i\) |
|---|---:|---:|
| Fall | cam0 | 6000 |
| Fall | cam1 | 3640 |
| ADL | cam0 | 7000 |
 
**Camera Availability:**
 
- Camera 0 provides RGB and depth information for all sequences.
- Camera 1 provides a second RGB and depth perspective, but is only available for fall sequences.
 
This difference is important for system design: camera 0 will be the primary visual source, since it is the only perspective available for both falls and ADLs.
 
### 2.2. `acc.csv` File: Accelerometer Data
 
Each sequence has an `acc.csv` file containing the original accelerometer measurements.
 
The file contains five columns:
 
| Column | Content |
|---|---|
| 1 | Timestamp (ms) |
| 2 | Total acceleration magnitude (`SV_total`) |
| 3 | Acceleration along the X axis |
| 4 | Acceleration along the Z axis |
| 5 | Acceleration along the Y axis |
 
The acceleration components are expressed in gravitational units (g).
 
The total acceleration magnitude is calculated from the three components:
 
\[
SV_{total}=\sqrt{A_x^2+A_y^2+A_z^2}
\]
 
The number of measurements in this file is higher than the number of camera frames, since the accelerometer records information at a different sampling frequency from the camera frame rate.
 
### 2.3. `data.csv` File: Synchronisation Information
 
Each sequence also has a `data.csv` file, with one row associated with each camera frame.
 
This file contains three columns:
 
| Column | Content |
|---|---|
| 1 | Frame index |
| 2 | Frame timestamp (ms) |
| 3 | Interpolated total acceleration magnitude (`SV_total`) |
 
The third column contains an estimate of the total acceleration magnitude at the timestamp corresponding to each frame.
 
Therefore, this file provides a temporal correspondence between camera frames and accelerometer signals. It is particularly useful for studying synchronisation between the two modalities.
 
For example, if a frame has a timestamp of 33 ms, its associated `SV_total` value represents an estimate of the acceleration at that instant, even if the original `acc.csv` file does not necessarily contain an exact measurement at that timestamp.
 
This correspondence makes it possible to work with common time windows without requiring both data sources to have the same number of samples.
 
### 2.4. Features Provided by the Dataset Authors
 
In addition to the original recordings, the dataset includes two CSV files:
 
- `urfall-cam0-adls.csv`
- `urfall-cam0-falls.csv`
 
These files contain features previously extracted from the depth maps of camera 0. The features are described in the dataset's original documentation and are listed below, from left to right:
 
- Sequence name — the camera name is omitted because all samples come from the front camera (`fall-01-cam0-d` corresponds to `fall-01`, `adl-01-cam0-d` corresponds to `adl-01`, and so on).
- Frame number — corresponding to the frame number within the sequence.
- Label — describes the human posture in the depth frame: `-1` means the person is not lying down, `1` means the person is lying on the ground, and `0` represents a temporary pose in which the person is falling. Frames labelled `0` are not used in the original classification.
- `HeightWidthRatio` — ratio between the height and width of the bounding box.
- `MajorMinorRatio` — ratio between the major and minor axes, computed from the segmented person blob.
- `BoundingBoxOccupancy` — proportion of the bounding box occupied by the person's pixels.
- `MaxStdXZ` — standard deviation of pixels from the centroid along the horizontal (X) axis and depth (Z) axis, respectively. It is computed from the segmented person transformed into a 3D point cloud.
- `HHmaxRatio` — ratio between the person's height in the frame and their height while standing.
- `H` — actual height (in mm).
- `D` — distance between the person's centre and the floor (in mm).
- `P40` — ratio between the number of point-cloud points belonging to a 40 cm-high cuboid positioned on the floor and the number of points belonging to a cuboid with a height equal to the person's height.
 
These features will be considered reference material for understanding the geometric features that can be extracted from depth images and for investigating potential baseline models.
 
## 3. Initial Exploration and Validation
 
An initial exploration of the dataset has been carried out to verify its integrity and understand the available modalities.
 
The checks performed include:
 
- Verification of all 30 fall sequences and 40 ADL sequences.
- Verification that the expected files are present for each sequence.
- Verification that the number of RGB and depth images matches within each camera.
- Verification of image resolution and data types.
- Visual inspection of RGB images and depth maps.
- Initial inspection of accelerometer files and timestamps.
 
The inspected images have a consistent resolution of 640 × 480 pixels. It has also been verified that people are visible in the depth maps, making them suitable for investigating spatial and motion feature extraction.
 
Synchronisation between the cameras and accelerometer is based on timestamps and the interpolated values provided in `data.csv`. The consistency of this correspondence will continue to be investigated during exploratory analysis.
 
## 4. Implemented Processing Strategy
 
Following the initial dataset inspection, the processing strategy evolved into an experimental multimodal pipeline based on two independent detection approaches and a late fusion stage.
 
Rather than training a single end-to-end model, the implementation explores different representations of the available data and evaluates their individual contributions to fall detection.
 
### 4.1. Geometric and Inertial Branch (Model A)
 
The first approach combines geometric features extracted from the depth maps with accelerometer measurements.
 
The visual features provided by the dataset authors describe the person's shape, position, and spatial relationship with the floor. These include:
 
- Bounding box height-to-width ratio.
- Major-to-minor axis ratio.
- Bounding box occupancy.
- Spatial distribution of the segmented person.
- Relative and absolute height.
- Distance between the person's centre and the floor.
- Distribution of point-cloud measurements near the floor.
 
These features are combined with inertial measurements from the accelerometer:
 
- Total acceleration magnitude (`SV_total`).
- Acceleration along the X, Y, and Z axes.
 
A Random Forest classifier is trained using these features to distinguish fall-related frames from non-fall frames.
 
This approach provides a lightweight baseline based on interpretable geometric and inertial information, without requiring direct processing of RGB images or depth maps during inference.
 
### 4.2. Visual Branch (Model B)
 
The second approach investigates fall detection using RGB images directly.
 
A pretrained ResNet18 model is used as a feature extractor. Its classification head is replaced by an embedding representation, producing a 512-dimensional feature vector for each input image.
 
These embeddings are then used to train a Random Forest classifier for binary fall detection.
 
This approach makes it possible to investigate the discriminative information available in RGB images without training a deep neural network from scratch.
 
It also provides a basis for studying the limitations of appearance-based fall detection, including potential sensitivity to environmental conditions and background information.
 
### 4.3. Multimodal Fusion (Model C)
 
The third approach combines the predictions generated by Models A and B through a late fusion strategy.
 
Each model independently estimates the probability of a fall. Their predictions are then combined using an equally weighted arithmetic mean:
 
\[
P_{\mathrm{fusion}} =
\frac{P_A + P_B}{2}
\]
 
The resulting probability is used to obtain the final binary classification.
 
This approach allows the contribution of geometric, inertial, and visual information to be investigated without requiring a jointly trained multimodal architecture.
 
### 4.4. Data Preparation and Evaluation Considerations
 
The processed dataset is organised at frame level, while preserving the original sequence identifiers and timestamps.
 
The target classification is binary:
 
- `fall`: frames associated with the fall event, including the transition and post-fall phases.
- `no_fall`: frames associated with daily activities and the pre-fall phase.
 
The original `posture_label` is retained for data analysis but excluded from model input features to avoid directly exposing posture information to the classifiers.
 
Data splitting is performed at sequence level to prevent frames from the same recording from appearing in both training and test sets.
 
The three approaches are evaluated independently before comparing their performance and investigating the contribution of late fusion.
 
The evaluation considers not only frame-level classification metrics but also sequence-level detection behaviour and inference latency.
 
The resulting models represent an experimental prototype. Real-time acquisition, temporal post-processing, alarm generation, and deployment on resource-constrained devices are outside the scope of the current implementation.
 
## 5. Known Limitations
 
Several limitations of the dataset must be taken into account:
 
- **Limited participant information:** the official dataset page does not report the number or characteristics of the participants, so participant diversity cannot be assessed and is probably limited, restricting the ability to generalise the results.
- **Simulated falls:** falls were recorded in a controlled environment and may not represent the full variability of real falls in a home setting.
- **Controlled conditions:** lighting, environment, and sensor placement may differ from those of a real domestic installation.
- **Different recording scenes:** fall and ADL sequences appear to have been recorded in different rooms (see `reports/urfall_inspection.png`, which compares `fall-01` and `adl-01`). The recording scene can therefore act as a confounding factor for models that use RGB images.
- **Asymmetric camera availability:** camera 1 is only available for fall sequences.
- **Class imbalance:** there are 30 fall sequences and 40 ADL sequences. The number of sequences alone is not sufficient to guarantee a robust evaluation.
- **Generalisation:** windows from the same sequence or participant must not appear simultaneously in the training and test sets. In this project the splits are made by sequence; participant identities are not available in the processed data, so participant-level separation could not be applied.
 
For these reasons, the results will be interpreted as an experimental evaluation of a prototype, rather than as clinical validation or evidence of a system ready for real-world deployment.
 
## 6. References
 
- Official dataset page: https://fenix.ur.edu.pl/~mkepski/ds/uf.html
- The original files and associated documentation are available on the official project page.