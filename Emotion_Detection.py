"""Run the CS 688 project using its three saved inference models."""

import argparse
import hashlib
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
DEMO_DIR = PROJECT_DIR / "demo"
MODEL_DIR = DEMO_DIR / "models"
FACE_MODEL_SHA256 = "fb3ba56d43acb63fe85f1fd5443724af35dba1b03e69e9eeba5393868ca2cada"
SLEEP_FEATURES = ("prop_W", "prop_1", "prop_2", "prop_3", "prop_4", "prop_R")
SLEEP_LABELS = ("happiness", "sadness", "anger", "surprise", "fear")
FACE_LABELS = ("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")
LSTM_LABELS = ("Baseline", "Stress", "Amusement", "Meditation")
COMMON_EMOTIONS = ("Happy", "Sad", "Neutral", "Angry", "Relaxed", "Stressed", "Bored")
MODALITIES = {
    "Face": (0.6, {
        "Happy": "Happy", "Sad": "Stressed", "Neutral": "Bored",
        "Angry": "Stressed", "Surprise": "Happy",
    }),
    "Physiology": (0.2, {
        "Baseline": "Bored", "Stress": "Stressed", "Amusement": "Happy",
        "Meditation": "Relaxed",
    }),
    "Sleep": (0.2, {
        "happiness": "Happy", "sadness": "Sad", "anger": "Angry",
        "surprise": "Happy", "fear": "Stressed",
    }),
}


@lru_cache(maxsize=1)
def load_face_model():
    from tensorflow.keras.models import load_model

    local_model = MODEL_DIR / "best_model.keras"
    if local_model.is_file():
        return load_model(local_model, compile=False)

    parts = sorted((MODEL_DIR / "face").glob("part-*.bin"))
    if not parts:
        raise FileNotFoundError("The tracked face model files are missing from demo/models/face.")

    # Keras loads a complete archive. Assemble the tracked pieces in a temporary directory.
    with TemporaryDirectory(prefix="emotion-face-model-") as temp:
        model_path = Path(temp) / local_model.name
        digest = hashlib.sha256()
        with model_path.open("wb") as model_file:
            for part in parts:
                data = part.read_bytes()
                model_file.write(data)
                digest.update(data)
        if digest.hexdigest() != FACE_MODEL_SHA256:
            raise OSError("The face model is incomplete or damaged. Restore demo/models/face from GitHub.")

        return load_model(model_path, compile=False)


@lru_cache(maxsize=1)
def load_lstm_model():
    import torch
    from torch import nn

    class EmotionLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(
                2, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.5,
            )
            self.attention = nn.Sequential(nn.Linear(128, 1), nn.Tanh())
            self.fc = nn.Linear(128, len(LSTM_LABELS))

        def forward(self, inputs):
            outputs, _ = self.lstm(inputs)
            weights = torch.softmax(self.attention(outputs), dim=1)
            return self.fc(torch.sum(weights * outputs, dim=1))

    # The bundled checkpoint contains a fitted scikit-learn scaler as well as weights.
    checkpoint = torch.load(
        MODEL_DIR / "best_emotion_model.pth", map_location="cpu", weights_only=False,
    )
    model = EmotionLSTM()
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), checkpoint["scaler"]


@lru_cache(maxsize=1)
def load_sleep_reference():
    import pandas as pd

    return pd.read_csv(DEMO_DIR / "sleep-stage-percentages.csv", usecols=list(SLEEP_FEATURES))


@lru_cache(maxsize=1)
def load_sleep_model():
    import joblib
    from sklearn.preprocessing import StandardScaler

    model = joblib.load(MODEL_DIR / "multi_label_model.joblib")
    # The training scaler was never exported. Use the archived notebook's demo scaling.
    return model, StandardScaler().fit(load_sleep_reference())


def predict_face(face_gray):
    import cv2

    resized = cv2.resize(face_gray, (48, 48), interpolation=cv2.INTER_AREA)
    rgb = np.repeat(resized[..., None], 3, axis=-1).astype(np.float32) / 255
    scores = load_face_model()(rgb[None], training=False).numpy()[0]
    return dict(zip(FACE_LABELS, map(float, scores)))


def detect_face_emotion():
    import cv2

    camera = cv2.VideoCapture(0)
    preview = 'Emotion detection: C to capture, Esc to skip'
    shown = False
    try:
        if not camera.isOpened():
            print("Webcam unavailable. Continuing with the other inputs.")
            return {}
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if cascade.empty():
            raise RuntimeError("OpenCV could not load its face detector.")
        print("Press C to capture a face or Esc to skip the webcam.")
        while True:
            available, frame = camera.read()
            if not available:
                print("Could not read the webcam. Continuing with the other inputs.")
                return {}
            cv2.imshow(preview, frame)
            shown = True
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("q")):
                return {}
            try:
                if cv2.getWindowProperty(preview, cv2.WND_PROP_VISIBLE) < 1:
                    return {}
            except cv2.error:
                return {}
            if key in (ord("c"), ord("C")):
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
                if len(faces):
                    x, y, width, height = max(faces, key=lambda face: face[2] * face[3])
                    return predict_face(gray[y:y + height, x:x + width])
                print("No face found. Try another capture or press Esc to skip.")
    finally:
        camera.release()
        if shown:
            cv2.destroyAllWindows()


def detect_lstm_emotion(input_data):
    import torch

    samples = np.asarray(input_data, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 2 or samples.shape[0] == 0:
        raise ValueError("Enter one or more ECG and respiration pairs.")
    if not np.isfinite(samples).all():
        raise ValueError("ECG and respiration values must be finite.")
    model, scaler = load_lstm_model()
    scaled = scaler.transform(samples).astype(np.float32)
    with torch.inference_mode():
        scores = model(torch.from_numpy(scaled[None])).softmax(dim=1)[0].tolist()
    return dict(zip(LSTM_LABELS, scores))


def detect_sleep_emotion(input_data):
    import pandas as pd

    values = np.asarray(input_data, dtype=np.float64)
    if values.shape != (len(SLEEP_FEATURES),) or not (
        np.isfinite(values).all() and ((0 <= values) & (values <= 100)).all()
    ):
        raise ValueError("Enter six sleep-stage values between 0 and 100 percent.")
    model, scaler = load_sleep_model()
    features = pd.DataFrame([values], columns=list(SLEEP_FEATURES))
    scaled = pd.DataFrame(scaler.transform(features), columns=features.columns)
    probabilities = model.predict_proba(scaled)
    results = {}
    for label, classes, scores in zip(SLEEP_LABELS, model.classes_, probabilities):
        positive = np.flatnonzero(classes == 1)
        results[label] = float(scores[0, positive[0]]) if positive.size else 0.0
    return results


def report_results(results):
    combined = dict.fromkeys(COMMON_EMOTIONS, 0.0)
    active_weight = 0.0
    for modality, scores in results.items():
        if not scores:
            continue
        detail = " (demo preprocessing)" if modality == "Sleep" else ""
        print(f"{modality}{detail}: " + ", ".join(
            f"{label} {score:.1%}" for label, score in scores.items()
        ))
        weight, mapping = MODALITIES[modality]
        total = sum(score for label, score in scores.items() if label in mapping)
        if total <= 0:
            continue
        active_weight += weight
        for label, score in scores.items():
            if label in mapping:
                combined[mapping[label]] += weight * score / total

    if not active_weight:
        print("No emotion result. At least one usable input is required.")
        return None

    combined = {label: score / active_weight for label, score in combined.items()}
    print("Combined: " + ", ".join(f"{label} {score:.1%}" for label, score in combined.items()))
    result = max(combined, key=combined.get)
    print(f"Detected emotion: {result}")
    return result


def parse_physiology(text):
    samples = [[float(value) for value in pair.split(",")] for pair in text.split(";")]
    if any(len(pair) != 2 or not all(np.isfinite(pair)) for pair in samples):
        raise ValueError("Enter ECG and respiration pairs, separated by semicolons.")
    return samples


def parse_sleep(text):
    values = [float(value) for value in text.split(",")]
    if len(values) != len(SLEEP_FEATURES) or not all(0 <= value <= 100 for value in values):
        raise ValueError("Enter six sleep-stage values between 0 and 100 percent.")
    return values


def run_emotion_detection(parent=None):
    import tkinter as tk
    from tkinter import messagebox, simpledialog

    root = None
    if parent is None:
        root = parent = tk.Tk()
        root.withdraw()

    def ask(title, prompt, parse):
        while True:
            text = simpledialog.askstring(title, prompt, parent=parent)
            if text is None or not text.strip():
                return None
            try:
                return parse(text)
            except ValueError as error:
                messagebox.showerror(title, str(error), parent=parent)

    try:
        face = {}
        if messagebox.askyesno("Webcam", "Use the webcam to capture a photo?", parent=parent):
            face = detect_face_emotion()
        physiology = ask(
            "Physiology",
            "Enter ECG and respiration pairs (e.g. 0.85, 0.65). Separate multiple pairs "
            "with semicolons. Cancel to skip. The model was trained on 256-sample windows.",
            parse_physiology,
        )
        sleep = ask(
            "Sleep", "Enter six percentages in this order: Wake, NREM 1, 2, 3, 4, REM. "
            "Example: 10, 5, 40, 10, 10, 25. Cancel to skip.", parse_sleep,
        )
        return report_results({
            "Face": face,
            "Physiology": detect_lstm_emotion(physiology) if physiology is not None else {},
            "Sleep": detect_sleep_emotion(sleep) if sleep is not None else {},
        })
    finally:
        if root is not None:
            root.destroy()


def run_demo():
    import cv2

    face_path = DEMO_DIR / "face-sample.png"
    face = cv2.imdecode(np.frombuffer(face_path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if face is None:
        raise ValueError(f"Could not decode {face_path.name}")

    print("Demo: NASA portrait crop, synthetic physiology, and a Sleep-EDF record.")
    time = np.arange(256, dtype=np.float64) / 700
    physiology = np.column_stack((0.8 * np.sin(2 * np.pi * 1.2 * time),
                                  0.6 * np.sin(2 * np.pi * 0.25 * time)))
    sleep = load_sleep_reference().dropna().iloc[0].to_numpy()
    return report_results({
        "Face": predict_face(face),
        "Physiology": detect_lstm_emotion(physiology),
        "Sleep": detect_sleep_emotion(sleep),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Run all three models on sample inputs.")
    args = parser.parse_args()
    try:
        if args.demo:
            return 0 if run_demo() else 1
        run_emotion_detection()
    except FileNotFoundError as error:
        parser.exit(1, f"{error}\nSee the README for demo model setup.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
