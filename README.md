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

### Example runs

The screenshots below show the actual inference output in a documentation viewer.

**Full multimodal demo.** Run `Emotion_Detection.py --demo` to use the included face crop, synthetic physiology, and Sleep-EDF data. This example returned **Happy**.

![Application run with face, physiology, and sleep scores followed by the Happy result](docs/screenshots/run-full-demo.jpg)

**Manual-input example.** With the webcam skipped, this run used ECG and respiration pairs `0.85, 0.65; 0.90, 0.67; 0.80, 0.64` and sleep-stage percentages `10, 5, 40, 10, 10, 25` in Wake, NREM 1–4, and REM order. The example values were supplied automatically to the input prompts. This run returned **Relaxed**.

![Application run with physiology and sleep scores followed by the Relaxed result](docs/screenshots/run-manual-inputs.jpg)

### Screenshots

The [evaluation notebook](TestingScript.ipynb) reports **50.0%** for face-only analysis (12 of 24 correct) and **58.3%** for multimodal analysis (14 of 24 correct). The multimodal run combined facial expression scores with physiological and sleep signals, which can provide additional information when a facial expression is ambiguous.

The reported scores differ by **8.3 percentage points**. The runs used different 24-record inputs with different label distributions. In the multimodal run, 15 of 24 records were labeled *Stressed*, so predicting that label for every record would have scored 62.5%. Establishing a statistically significant improvement from adding modalities would require testing both approaches on the same held-out records.

FER-2013, the facial model’s training dataset, also has uneven demographic representation. An independent analysis using FairFace estimated that **66.7%** of the FER-2013 subset it examined was classified as White. This limits how confidently the facial model can be expected to generalize across groups. The project evaluation did not measure accuracy by demographic group, so the effect of that imbalance on these scores is unknown. [Demographic analysis of FER-2013](https://cs.earlham.edu/~charliep/seniors/martin.pdf#page=3)

| Face only · 50.0% | Multimodal · 58.3% |
| --- | --- |
| ![Face-only evaluation with 12 of 24 correct](docs/screenshots/evaluation-50.png) | ![Multimodal evaluation with 14 of 24 correct](docs/screenshots/evaluation-58.png) |
