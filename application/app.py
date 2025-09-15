import streamlit as st
import numpy as np
import librosa
import pickle
import os

st.title("🐦 Bird Voice Classification App")
st.write("Upload an audio file to predict the bird species.")

# --- Load Model Safely ---
model = None
model_path = "bird_voice_model.pkl"

if os.path.exists(model_path):
    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
    except Exception as e:
        st.error(f"⚠️ Error loading model: {e}")
else:
    st.error("❌ Model file 'bird_voice_model.pkl' not found. Please upload it in the app folder.")
    

# --- File Uploader ---
uploaded_file = st.file_uploader("Upload an audio file", type=["wav", "mp3", "ogg"])

def extract_features(audio_path):
    """Extract MFCC features from audio file."""
    y, sr = librosa.load(audio_path, sr=None)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfccs_scaled = np.mean(mfccs.T, axis=0)
    return mfccs_scaled

# --- Prediction ---
if uploaded_file is not None:
    if model is None:
        st.warning("Model not available. Cannot make predictions.")
    else:
        with open("temp_audio.wav", "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.audio(uploaded_file, format="audio/wav")

        try:
            features = extract_features("temp_audio.wav")
            features = features.reshape(1, -1)
            prediction = model.predict(features)
            st.success(f"✅ Predicted Bird Species: **{prediction[0]}**")
        except Exception as e:
            st.error(f"⚠️ Error processing audio: {e}")
