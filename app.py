import streamlit as st
import numpy as np
import librosa
import joblib
import tempfile
from audiorecorder import audiorecorder
from pydub import AudioSegment

# -------------------- Setup --------------------
st.set_page_config(page_title="Cough Sound Disease Detection", layout="centered")
st.title("🩺 Cough Sound-Based Disease Detection")
st.write("Detect **Normal**, **Pneumonia**, or **Tuberculosis** from cough audio using a trained ML model.")

# -------------------- Load Model --------------------
@st.cache_resource
def load_model():
    clf = joblib.load("cough_rf_model.pkl")
    scaler = joblib.load("scaler.pkl")
    le = joblib.load("label_encoder.pkl")
    return clf, scaler, le

clf, scaler, le = load_model()

# -------------------- Feature Extraction --------------------
def extract_features(file_path, sr=22050, duration=3, n_mfcc=40):
    audio, _ = librosa.load(file_path, sr=sr, duration=duration)
    if len(audio) < sr * duration:
        pad_width = sr * duration - len(audio)
        audio = np.pad(audio, (0, pad_width))
    else:
        audio = audio[:sr * duration]
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    mfccs_scaled = np.mean(mfccs.T, axis=0)
    return mfccs_scaled.reshape(1, -1)

# -------------------- Audio Input --------------------\
st.subheader("🎤 Record or Upload Your Cough Sound")

tab1, tab2 = st.tabs(["🎙️ Record Audio", "📁 Upload Audio"])

with tab1:
    audio = audiorecorder("Click to Record", "Click to Stop")
    if len(audio) > 0:
        st.audio(audio.export().read(), format="audio/wav")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            audio.export(tmp.name, format="wav")
            file_path = tmp.name
        st.success("✅ Audio recorded successfully!")

with tab2:
    uploaded_file = st.file_uploader("Upload a cough audio file (.wav)", type=["wav"])
    if uploaded_file is not None:
        st.audio(uploaded_file, format="audio/wav")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(uploaded_file.read())
            file_path = tmp.name
        st.success("✅ File uploaded successfully!")

# -------------------- Prediction --------------------
if 'file_path' in locals() and st.button("🔍 Analyze Cough Sound"):
    st.info("Processing and predicting... please wait a moment ⏳")

    # Extract features
    features = extract_features(file_path)
    features_scaled = scaler.transform(features)

    # Predict
    prediction = clf.predict(features_scaled)
    predicted_label = le.inverse_transform(prediction)[0]
    proba = clf.predict_proba(features_scaled)[0]

    # Display results
    st.subheader("🧠 Prediction Result")
    st.write(f"### ✅ Detected: **{predicted_label.upper()}**")
    st.progress(float(np.max(proba)))
    st.write(f"Confidence: **{np.max(proba)*100:.2f}%**")

    # Optional: Display all class probabilities
    st.write("#### Class Probabilities:")
    for label, p in zip(le.classes_, proba):
        st.write(f"- {label.capitalize()}: {p*100:.2f}%")

    st.success("Analysis complete!")

else:
    st.caption("⬆️ Record or upload an audio file to start analysis.")
