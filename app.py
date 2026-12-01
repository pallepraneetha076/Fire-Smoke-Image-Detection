import streamlit as st
import tensorflow as tf
import os
import urllib.request
import hashlib

st.title("Fire and Smoke Detection")

MODEL_URL = "https://github.com/pallepraneetha076/Fire-Smoke-Detection/releases/download/v1.0.0/fire_smoke_detection_model.keras"
MODEL_PATH = "fire_smoke_detection_model.keras"

EXPECTED_SHA256 = "8f96af84d8ac65bf9adeafee9deaf3a5a1137cfbc0b0396d541752a20959d7ae"

st.write("TensorFlow:", tf.__version__)

try:
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading model..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    with open(MODEL_PATH, "rb") as f:
        file_hash = hashlib.sha256(f.read()).hexdigest()

    if file_hash != EXPECTED_SHA256:
        st.error("Model file verification failed.")
    else:
        model = tf.keras.models.load_model(MODEL_PATH)
        st.success("Model downloaded and loaded successfully!")
        st.write("Model input shape:", model.input_shape)
        st.write("Model output shape:", model.output_shape)

except Exception as e:
    st.error(f"Model loading failed: {e}")