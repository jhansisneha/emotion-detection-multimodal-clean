# Emotion Detection Using Multimodal Analysis
📘 [Project Report](./Group11_EmotionDetectionUsingMultiModalAnalysis.pdf)

This project is part of a graduate-level course at George Mason University (CS688 - Machine Learning). It focuses on detecting human emotions through multimodal data sources such as facial expressions, sleep patterns, and wearable signals. The system integrates both deep learning and traditional ML techniques to recommend music based on the detected emotional state.

---

## 📌 Features

- **Facial Emotion Detection** using OpenCV and the FER-2013 dataset  
- **Sleep Pattern Analysis** using EEG data (Sleep-EDF)  
- **Multimodal Emotion Classification** with feature fusion from facial and physiological data  
- **Music Recommendation System** based on detected emotions  
- Implemented using **Jupyter Notebooks**, **Keras**, **scikit-learn**, and **matplotlib**

## Reproducing the music recommendation workflow

The original training notebooks expect local copies of their training datasets and model files. To run inference with the included checkpoints, follow [Run multimodal inference](#run-multimodal-inference).

To run the Spotify integration, set `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET` in your environment using your own Spotify application. Playlist creation requires authorization from the Spotify account that will receive the playlist.

## Run multimodal inference

The demo runs all three models locally with a public-domain face crop, synthetic ECG and respiration, and derived sleep-stage percentages. Clone the repository to get the three trained models and the sample inputs. Use Python 3.11.

From the repository root, create a virtual environment and install the dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-inference.txt
```

Run the demo:

```powershell
.\.venv\Scripts\python.exe Emotion_Detection.py --demo
```

Omit `--demo` to use the webcam and input dialogs. Each modality can be skipped. Sleep inference uses the archived notebook's demo scaling because the original training scaler was not saved.

The physiology and sleep checkpoints are stored in `demo/models/`. The face checkpoint stores the original trained weights without optimizer state. The script assembles and verifies the face checkpoint from the files in `demo/models/face/`. All three models run locally.

### Demo data

- `demo/face-sample.png` is cropped from a [public-domain NASA photograph of Eileen Collins distributed by scikit-image](https://scikit-image.org/docs/0.25.x/api/skimage.data.html#skimage.data.astronaut).
- `demo/sleep-stage-percentages.csv` contains six derived sleep-stage percentage columns. Contains information from [Sleep-EDF Database Expanded v1.0.0](https://physionet.org/content/sleep-edfx/1.0.0/), available under the [Open Data Commons Attribution License v1.0](https://physionet.org/content/sleep-edfx/view-license/1.0.0/).

### Screenshots

These screenshots show the original project evaluation on 24 records.

| Run with 50% accuracy | Run with 58% accuracy |
| --- | --- |
| ![Original evaluation output showing 50% accuracy](docs/screenshots/evaluation-50.png) | ![Original evaluation output showing 58% accuracy](docs/screenshots/evaluation-58.png) |
