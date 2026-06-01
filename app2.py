
import streamlit as st
import numpy as np
import pandas as pd
import librosa
import joblib
import tempfile
import os
import io
from audiorecorder import audiorecorder
from pydub import AudioSegment

# -------------------- Setup FFmpeg paths for pydub --------------------
AudioSegment.converter = r"C:\ffmpeg\bin\ffmpeg.exe"
AudioSegment.ffprobe = r"C:\ffmpeg\bin\ffprobe.exe"

st.set_page_config(page_title="Cough & Asthma Detection", layout="centered")

st.title("🫁 Cough & Asthma Detection System")
st.markdown("""
This Streamlit app provides two ML-based health demos:
1. 🎤 Cough Detection: Predict if your cough is COVID-19 related or Healthy.
2. 💨 Asthma Prediction: Predict the likelihood of asthma based on symptoms.
> ⚠ Disclaimer: These models are for educational/demo purposes only.  
> They are not medical diagnostic tools.
""")

# -----------------------------------------------------------------------
# Tab setup
# -----------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["🎤 Cough Detection", "💨 Asthma Prediction","❤️ Risk Estimation"])

# ============================ TAB 1: COUGH DETECTION ============================
with tab1:

    st.header("🎙 Real-Time Cough Detection (COVID vs Healthy)")

    # -------- Load cough detection model --------
    @st.cache_resource
    def load_cough_model():
        clf = joblib.load("cough_rf_model.pkl")
        scaler = joblib.load("scaler.pkl")
        le = joblib.load("label_encoder.pkl")
        return clf, scaler, le

    try:
        cough_clf, cough_scaler, cough_le = load_cough_model()
    except Exception as e:
        st.error("Cough model files not found. Make sure cough_rf_model.pkl, scaler.pkl, and label_encoder.pkl exist.")
        st.stop()

    # -------- Process audio --------
    def process_audio(file_path, sr=22050, duration=3, n_mfcc=40):
        audio, _ = librosa.load(file_path, sr=sr, duration=duration)
        if len(audio) < sr * duration:
            pad_width = sr * duration - len(audio)
            audio = np.pad(audio, (0, pad_width))
        else:
            audio = audio[:sr * duration]
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        mfccs_scaled = np.mean(mfccs.T, axis=0)
        return mfccs_scaled.reshape(1, -1)

    st.subheader("🎧 Record or Upload your cough audio")
    audio = audiorecorder("🎙 Start Recording", "⏹ Stop Recording")

    # -------- Record from mic --------
    # -------- Record from mic --------
if audio is not None and len(audio) > 0:
    st.info("Recording received, analyzing...")

    # audio is already an AudioSegment object
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
        audio.export(f.name, format="wav")
        tmp_path = f.name

    st.audio(tmp_path)

    features = process_audio(tmp_path)
    features_scaled = cough_scaler.transform(features)
    pred = cough_clf.predict(features_scaled)
    label = cough_le.inverse_transform(pred)[0]

    st.success(f"🩺 Cough Detection Result: {label}")
    os.remove(tmp_path)

    # -------- Upload existing file --------
    st.write("---")
    st.subheader("📁 Upload an existing cough audio (.wav)")
    uploaded_file = st.file_uploader("Choose a cough audio file", type=["wav"])
    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            f.write(uploaded_file.read())
            tmp_path = f.name

        st.audio(tmp_path)
        st.info("Processing uploaded audio...")

        features = process_audio(tmp_path)
        features_scaled = cough_scaler.transform(features)
        pred = cough_clf.predict(features_scaled)
        label = cough_le.inverse_transform(pred)[0]

        st.success(f"🩺 Cough Detection Result: {label}")
        os.remove(tmp_path)

# ============================ TAB 2: ASTHMA PREDICTION ============================
with tab2:
    st.header("💨 Asthma Prediction (Symptom-Based)")

    # -------- Load asthma model --------
    @st.cache_resource
    def load_asthma_model():
        clf = joblib.load("asthma_rf_model.joblib")
        scaler = joblib.load("scaler.joblib")
        return clf, scaler

    try:
        asthma_clf, asthma_scaler = load_asthma_model()
    except Exception as e:
        st.error("Asthma model files not found. Run train_model.py to generate asthma_rf_model.joblib and scaler.joblib.")
        st.stop()

    # -------- Input fields --------
    st.write("### Select Symptoms and Demographics:")
    col1, col2 = st.columns(2)

    with col1:
        tiredness = st.checkbox("Tiredness")
        dry_cough = st.checkbox("Dry Cough")
        difficulty_breathing = st.checkbox("Difficulty in Breathing")
        sore_throat = st.checkbox("Sore Throat")
        none_sympton = st.checkbox("No Symptoms")

    with col2:
        pains = st.checkbox("Pains")
        nasal_congestion = st.checkbox("Nasal Congestion")
        runny_nose = st.checkbox("Runny Nose")
        none_experiencing = st.checkbox("None Experiencing")

    st.markdown("#### Age Group:")
    age_0_9 = st.checkbox("Age 0-9")
    age_10_19 = st.checkbox("Age 10-19")
    age_20_24 = st.checkbox("Age 20-24")
    age_25_59 = st.checkbox("Age 25-59")
    age_60p = st.checkbox("Age 60+")

    st.markdown("#### Gender:")
    gender_f = st.checkbox("Female")
    gender_m = st.checkbox("Male")

    feature_order = [
        "Tiredness","Dry-Cough","Difficulty-in-Breathing","Sore-Throat","None_Sympton",
        "Pains","Nasal-Congestion","Runny-Nose","None_Experiencing",
        "Age_0-9","Age_10-19","Age_20-24","Age_25-59","Age_60+",
        "Gender_Female","Gender_Male"
    ]

    input_values = [
        int(tiredness), int(dry_cough), int(difficulty_breathing), int(sore_throat), int(none_sympton),
        int(pains), int(nasal_congestion), int(runny_nose), int(none_experiencing),
        int(age_0_9), int(age_10_19), int(age_20_24), int(age_25_59), int(age_60p),
        int(gender_f), int(gender_m)
    ]

    X_input = pd.DataFrame([input_values], columns=feature_order)

    if st.button("🔍 Predict Asthma"):
        X_scaled = asthma_scaler.transform(X_input)
        prob = asthma_clf.predict_proba(X_scaled)[0]
        pred = asthma_clf.predict(X_scaled)[0]

        st.write("Prediction (1 = likely asthma, 0 = unlikely):", int(pred))
        st.write(f"Probability for class 0: {prob[0]:.3f} — class 1: {prob[1]:.3f}")

        if pred == 1:
            st.warning("⚠ Model flagged possible asthma (demo). Consult a healthcare professional.")
        else:
            st.success("✅ Model did NOT flag asthma (demo). If symptomatic, seek medical advice.")

    st.markdown("---")
    st.markdown("Notes: This is a demonstration app. For accurate diagnosis, clinical evaluation is required.")

# ❤️ HEART / RESPIRATORY RISK ESTIMATION MODULE 
with tab3:

    st.write("---")
    st.subheader("❤️ Respiratory / Heart Risk Estimation (Symptoms Based)")

    st.markdown("Select symptoms to estimate stress/risk level:")

    # Inputs
    dry_cough = st.selectbox("Dry Cough", ["No", "Yes"])
    breathing = st.selectbox("Difficulty in Breathing", ["No", "Yes"])
    fatigue = st.selectbox("Fatigue / Tiredness", ["No", "Yes"])
    chest_pain = st.selectbox("Chest Pain", ["No", "Yes"])

    # Convert to numeric
    score = 0
    if dry_cough == "Yes":
        score += 1
    if breathing == "Yes":
        score += 2
    if fatigue == "Yes":
        score += 1
    if chest_pain == "Yes":
        score += 2

    # Prediction button
    if st.button("🧠 Analyze Risk Level"):
        if score <= 1:
            result = "Low Risk"
            color = "green"
        elif score <= 3:
            result = "Moderate Risk"
            color = "orange"
        else:
            result = "High Risk"
            color = "red"

        st.markdown(f"### 🩺 Risk Level: :{color}[{result}]")
        st.info("⚠️ This is a basic estimation and not a medical diagnosis.")