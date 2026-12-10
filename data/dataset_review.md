# Preliminary Review of Public Datasets for Fall Detection
 
> **Status note:** this review was written at the start of the project, before any dataset had been downloaded, and is kept as written at the time (hence the future tense). Outcome: UR Fall was used as the only dataset in all experiments, and the inspection described in section 5 was carried out (see `dataset_info.md` and `development_log.md`). The other datasets were not integrated, so the licence entries marked as pending verification were never checked. The UR Fall licence (CC BY-NC-SA 4.0) was verified on the official page.
 
## 1. Objective
 
The objective of this preliminary review is to identify public datasets for human fall detection that use different sensing modalities, including RGB cameras, depth cameras, wearable inertial sensors, and millimeter-wave (mmWave) radars.
 
The datasets are compared according to their sensing modalities, number of participants, types of falls and activities of daily living (ADLs) recorded, acquisition conditions, and usage licenses.
 
## 2. Dataset Comparison
 
| Dataset | Sensors / Modalities | Participants | Falls and ADLs | Recording Conditions | License |
|---|---|---:|---|---|---|
| **UP-Fall** | 2 RGB cameras, 5 wearable IMUs (accelerometer, gyroscope, and light sensor), EEG, and 6 infrared sensors. | 17 | 5 types of simulated falls and 6 types of ADLs. 3 repetitions per activity. | Controlled indoor laboratory environment at Universidad Panamericana. Young and healthy participants. | Dataset-specific license pending verification. |
| **UR Fall Detection** | 2 Microsoft Kinect cameras (RGB + depth) and accelerometers (PS Move and x-IMU). | Not specified on the official page. | 30 fall recordings and 40 ADL recordings. | Controlled indoor recordings. Two camera perspectives for falls and one for ADLs. Simulated falls. | CC BY-NC-SA 4.0. |
| **SisFall** | Wearable device with 2 accelerometers and 1 gyroscope. | 38 | 15 types of falls and 19 types of ADLs. 1,798 fall recordings and 2,707 ADL recordings. | Controlled recordings using a device placed at the waist. Includes young and older adult participants. Falls are simulated. | Dataset-specific license pending verification. |
| **UMAFall** | Inertial sensors from smartphones and wearable devices: accelerometer, gyroscope, and magnetometer at multiple body positions. | 19 | 3 types of falls and 12 types of ADLs. 746 recorded sequences. | Experimental recordings using five sensor placements. Includes complementary video clips documenting the movements. | CC BY 4.0 (version 8). |
| **RADHOME** | Contactless millimeter-wave (mmWave) radar. | 10 | 6 activity transitions, including walking, falling, and requesting help after a fall. 1,200 samples. | Indoor environment. Radar positioned at a height of 0.8–1 m, with a detection range of 2–5 m. | CC BY 4.0. |
| **mm-ADL** | Point clouds obtained using millimeter-wave radar. | 11 | Daily activities and fall-related movements, including walking, sitting, lying down, and fall-and-recovery sequences. | Controlled indoor environment (4 × 8 m). Activity annotations derived from a temporally aligned camera; RGB video is not distributed. | CC BY 4.0. |
| **Kaggle Fall Detection Dataset** | RGB images with bounding box annotations. | Not specified. | 3 classes: falling, walking, and sitting. One study using this dataset reports 463 annotated images. | Image-based dataset. Limited information is available about the acquisition conditions and participants. | Pending verification on the original Kaggle page. |
 
## 3. Dataset Analysis
 
### 3.1. Multimodal Datasets Based on Cameras and Inertial Sensors
 
The **UR Fall Detection Dataset** provides a particularly suitable combination of RGB visual information, depth data, and accelerometer measurements. Its relatively small size makes it practical for rapid experimentation and the development of multimodal fusion algorithms.
 
However, the dataset only contains 30 fall sequences, and the number of participants is not specified on the official page. Furthermore, the ADL sequences do not include the second camera perspective. These limitations must be considered when designing the evaluation protocol.
 
The **UP-Fall** dataset provides a considerably more comprehensive multimodal acquisition system, combining cameras, wearable sensors, EEG, and infrared sensors. It includes 17 young and healthy participants performing simulated falls and daily activities.
 
Its main limitation for this project is its considerable data volume: approximately 812 GB for the consolidated dataset and 171 GB for the feature dataset.
 
### 3.2. Datasets Based on Wearable Inertial Sensors
 
**SisFall** is particularly interesting due to its number of participants and activity recordings. It includes both young and older adults, although the older participants mainly performed daily activities rather than simulated falls.
 
**UMAFall** provides multiple body sensor placements and combines acceleration, angular velocity, and magnetic field measurements. It offers an interesting opportunity to study how sensor placement influences fall detection performance.
 
Neither dataset provides an RGB video stream directly synchronized with inertial measurements that can be used with the proposed camera-inertial fusion architecture.
 
### 3.3. Radar-Based Datasets
 
**RADHOME** and **mm-ADL** represent alternative approaches to contactless fall detection.
 
RADHOME focuses on activity transitions using mmWave radar, including falls and subsequent behaviours such as requesting help.
 
mm-ADL provides observations in the form of point clouds and temporal activity annotations, enabling the implementation of custom segmentation and evaluation algorithms.
 
Both datasets are relevant for exploring privacy-preserving sensing technologies, although they fall outside the scope of the current camera-inertial prototype.
 
### 3.4. Complementary Visual Dataset
 
The **Kaggle Fall Detection Dataset** provides annotated images of people falling, walking, or sitting.
 
Despite its limitations in terms of dataset size and documentation of acquisition conditions, it could be used as a complementary resource for preliminary image classification or object detection experiments.
 
It will not be considered a primary evaluation dataset, since it does not provide multimodal recordings, temporal information, or sufficient documentation to establish independent participant-level data splits.
 
## 4. Dataset Selection
 
The preliminary dataset selection for the prototype is as follows:
 
**Primary Dataset: UR Fall Detection Dataset**
 
UR Fall has been selected because it provides both visual information (RGB and depth) and accelerometer measurements, enabling the implementation of a multimodal fall detection pipeline.
 
Its relatively small size also makes it a practical choice given the development time and available computational resources.
 
**Alternative Dataset: UP-Fall**
 
UP-Fall will be considered if UR Fall proves insufficient for the planned experiments. Its more comprehensive acquisition system offers additional multimodal analysis possibilities, although its storage requirements represent a significant limitation.
 
**Complementary Datasets: UMAFall and SisFall**
 
These datasets may be used for additional experiments involving inertial signals or to analyse the generalisation limitations of the selected approach. They will not be directly combined with UR Fall, since their sensor configurations and acquisition protocols differ.
 
**Exploratory Datasets: RADHOME and mm-ADL**
 
These datasets will be retained as references for alternative radar-based approaches, but will not be included in the main implementation.
 
**Complementary Visual Resource: Kaggle Fall Detection Dataset**
 
This dataset may be used for a small complementary visual experiment, provided that its annotations and licensing conditions are verified beforehand.
 
## 5. Limitations and Next Steps
 
Several limitations have been identified:
 
- Most available datasets rely on simulated falls rather than real incidents.
- Participant populations are generally small and mainly consist of young and healthy adults.
- Sensor configurations and recording protocols vary considerably between datasets.
- Some datasets do not provide synchronized visual and inertial information.
- Specific licensing and redistribution conditions must be verified before using the data.
 
The next step is to download and inspect the selected UR Fall sequences, verifying file formats, depth representation, accelerometer signals, annotations, and synchronization information.
 
The final dataset selection will be confirmed after this inspection.
 
---
 
## References and Dataset Sources
 
- UP-Fall: https://pmc.ncbi.nlm.nih.gov/articles/PMC6539235/
- UR Fall: https://fenix.ur.edu.pl/~mkepski/ds/uf.html
- SisFall: https://pmc.ncbi.nlm.nih.gov/articles/PMC5298771/
- UMAFall: https://doi.org/10.6084/m9.figshare.4214283
- RADHOME: https://data.mendeley.com/datasets/8dgmsnp9ph/2
- mm-ADL: https://zenodo.org/records/22405011
- Kaggle Fall Detection: https://www.kaggle.com/datasets/uttejkumarkandagatla/fall-detection-dataset