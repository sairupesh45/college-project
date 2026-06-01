# ==============================================================
# COUGH DETECTION SYSTEM (Training + Browser-Based Streamlit App)
# ==============================================================

import os
import json
import numpy as np
import librosa
import streamlit as st
import tempfile
import joblib
import sounddevice as sd
from scipy.io.wavfile import write
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ==============================================================
# 1️⃣ LOAD DATASET (JSON + WAV files)
# ==============================================================
def load_json_wav_dataset(data_dir, sr=22050, duration=3, n_mfcc=40, limit_files=None):
    """
    Loads cough audio dataset where each JSON file contains metadata and
    a WAV file exists with the same name. Returns MFCC features and labels.
    """
    features, labels = [], []
    files = [f for f in os.listdir(data_dir) if f.endswith(".json")]
    if limit_files:
        files = files[:limit_files]

    for i, file in enumerate(files):
        json_path = os.path.join(data_dir, file)
        wav_path = os.path.join(data_dir, file.replace(".json", ".wav"))

        if not os.path.exists(wav_path):
            print(f"⚠️ Skipping {wav_path}, audio missing")
            continue

        try:
            with open(json_path, "r") as f:
                meta = json.load(f)
            label = meta.get("status", None)
            if label is None:
                print(f"⚠️ Skipping {file}, no status found")
                continue

            audio, _ = librosa.load(wav_path, sr=sr, duration=duration)
            if len(audio) < sr * duration:
                audio = np.pad(audio, (0, sr * duration - len(audio)))
            else:
                audio = audio[:sr * duration]

            mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
            features.append(np.mean(mfccs.T, axis=0))
            labels.append(label)

            print(f"[{i+1}/{len(files)}] Processed {wav_path} → {label}")

        except Exception as e:
            print(f"⚠️ Error processing {file}: {e}")

    return np.array(features), np.array(labels)

# ==============================================================
# 2️⃣ TRAIN MODEL
# ==============================================================
def train_cough_classifier(data_dir, save_model=True, limit_files=None):
    print("🔹 Loading dataset...")
    X, y = load_json_wav_dataset(data_dir, limit_files=limit_files)
    print(f"✅ Loaded {len(X)} samples")

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print("\n📊 Training Complete")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    if save_model:
        joblib.dump(clf, "cough_rf_model.pkl")
        joblib.dump(scaler, "scaler.pkl")
        joblib.dump(le, "label_encoder.pkl")
        print("💾 Model, scaler, and encoder saved!")

    return clf, scaler, le

# ==============================================================
# 3️⃣ STREAMLIT INTERFACE
# ==============================================================
def run_streamlit_app():
    st.set_page_config(page_title="Cough Detection", layout="centered")
    st.title("🎤 Real-Time Cough Detection System")
    st.markdown("""
    Record or upload a cough sound to detect if it's **COVID-related or Healthy**  
    *(Demo Model — For educational use only)*
    """)

    @st.cache_resource
    def load_model():
        clf = joblib.load("cough_rf_model.pkl")
        scaler = joblib.load("scaler.pkl")
        le = joblib.load("label_encoder.pkl")
        return clf, scaler, le

    try:
        clf, scaler, le = load_model()
    except:
        st.error("❌ Model files not found. Please train the model first.")
        return

    def extract_features(file_path, sr=22050, duration=3, n_mfcc=40):
        audio, _ = librosa.load(file_path, sr=sr, duration=duration)
        if len(audio) < sr * duration:
            audio = np.pad(audio, (0, sr * duration - len(audio)))
        else:
            audio = audio[:sr * duration]
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        return np.mean(mfccs.T, axis=0).reshape(1, -1)

    # --------------------- Recording Section ---------------------
    st.subheader("🎙️ Record your Cough")
    sample_rate = 22050
    duration = st.slider("Recording Duration (seconds)", 1, 10, 3)

    if st.button("🎤 Start Recording"):
        st.info("Recording... Please cough into your microphone.")
        recording = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='int16')
        sd.wait()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            write(f.name, sample_rate, recording)
            tmp_path = f.name

        st.audio(tmp_path, format='audio/wav')
        st.info("Analyzing your cough...")

        features = extract_features(tmp_path)
        features_scaled = scaler.transform(features)
        pred = clf.predict(features_scaled)
        label = le.inverse_transform(pred)[0]
        st.success(f"🩺 Detection Result: **{label}**")
        os.remove(tmp_path)

    st.write("---")
    st.subheader("📁 Or Upload a Cough Audio File (.wav)")
    uploaded = st.file_uploader("Choose a file", type=["wav"])
    if uploaded:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            f.write(uploaded.read())
            tmp_path = f.name
        st.audio(tmp_path)
        features = extract_features(tmp_path)
        features_scaled = scaler.transform(features)
        pred = clf.predict(features_scaled)
        label = le.inverse_transform(pred)[0]
        st.success(f"🩺 Detection Result: **{label}**")
        os.remove(tmp_path)

# ==============================================================
# 4️⃣ MAIN EXECUTION CONTROL
# ==============================================================
if __name__ == "__main__":
    MODE = "streamlit"  # options: "train" or "streamlit"

    if MODE == "train":
        DATA_DIR = r"C:\Users\sairu\Downloads\archive\public_dataset"
        train_cough_classifier(DATA_DIR, limit_files=None)
    else:
        run_streamlit_app()
