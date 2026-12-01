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

The notebooks expect a trained `best_model.keras` file and external input data. The trained model is not included in this checkout. The linked report and saved notebook outputs can be viewed without those files.

To run the Spotify integration, set `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET` in your environment using your own Spotify application. Playlist creation requires authorization from the Spotify account that will receive the playlist.

## Run multimodal inference

The inference script was tested with Python 3.11 on Windows. From the repository root, create a virtual environment and install the dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-inference.txt
```

Copy your project's trained artifacts and reference data into these paths relative to the repository root:

```text
best_model.keras
best_emotion_model.pth
fer-2013/test/happy/*.jpg
sleep-edf-database-expanded-1.0.0-20241127T213628Z-001/
  sleep-edf-database-expanded-1.0.0/
    multi_label_model.joblib
    aggregated_sleep_data.csv
```

Load model files only from sources you trust. The FER-2013 image is used only by the demo. The demo also uses synthetic physiology and a row from the Sleep-EDF reference data.

```powershell
.\.venv\Scripts\python.exe Emotion_Detection.py --demo
```

Omit `--demo` to use the webcam and input dialogs. Each modality can be skipped. Sleep inference uses the archived notebook's demo scaling because the original training scaler was not saved.
