import os
import hashlib
import urllib.request
import threading

import streamlit as st
import numpy as np
import tensorflow as tf
import cv2

from PIL import Image, UnidentifiedImageError

from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
    VideoProcessorBase
)


# =========================================================
# APPLICATION CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Fire & Smoke Detection",
    page_icon="🔥",
    layout="wide"
)

MODEL_URL = (
    "https://github.com/pallepraneetha076/"
    "Fire-Smoke-Detection/releases/download/v1.0.0/"
    "fire_smoke_detection_model.keras"
)

MODEL_PATH = "fire_smoke_detection_model.keras"

EXPECTED_SHA256 = (
    "8f96af84d8ac65bf9adeafee9deaf3a5a"
    "1137cfbc0b0396d541752a20959d7ae"
)

CLASS_NAMES = ["Fire", "Neutral", "Smoke"]
IMG_SIZE = (224, 224)

# Prevent simultaneous TensorFlow model calls from
# image upload and webcam processing.
MODEL_LOCK = threading.Lock()


# =========================================================
# PAGE DESIGN – DARK NAVY BLUE DASHBOARD
# =========================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #061326, #0B1E35, #071629);
    color: #F3F7FF;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1320px;
    padding: 2rem 2.5rem 3rem;
}

h1, h2, h3, h4, p, label {
    color: #F3F7FF !important;
}

h1 {
    font-weight: 900 !important;
}

h2, h3 {
    font-weight: 800 !important;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #142F50, #0D2039);
    border: 1px solid #28517A;
    border-radius: 17px;
    padding: 20px;
}

[data-testid="stMetricLabel"] {
    color: #AFC4DE !important;
}

[data-testid="stMetricValue"] {
    color: #60C9FF !important;
    font-weight: 900 !important;
}

[data-testid="stFileUploader"] {
    background: #102641;
    border: 2px dashed #397EBA;
    border-radius: 15px;
    padding: 18px;
}

[data-testid="stFileUploader"] section {
    background: transparent !important;
}

[data-testid="stFileUploader"] button {
    background: #1C4E7B !important;
    color: white !important;
}

.stButton > button {
    background: linear-gradient(105deg, #2477E8, #168FCB);
    color: white !important;
    border: 1px solid #3A83BD;
    border-radius: 12px;
    padding: 12px 20px;
    font-weight: 800;
}

.stButton > button:hover {
    background: #1764D0;
    border-color: #69DFFF;
}

[data-testid="stAlert"] {
    background: #142B49 !important;
    border: 1px solid #31577D !important;
    border-radius: 13px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #EAF4FF !important;
}

[data-testid="stImage"] img {
    border-radius: 14px;
    border: 1px solid #315779;
}

.stProgress > div > div {
    background: #1B3553;
}

.stProgress > div > div > div {
    background: linear-gradient(90deg, #2477E8, #42DDF5);
}

hr {
    border-color: #294967 !important;
    margin: 30px 0;
}

.stCaption {
    color: #A8BCD5 !important;
}

.warning {
    background: #142B49;
    border: 1px solid #31577D;
    border-left: 5px solid #2477E8;
    border-radius: 13px;
    padding: 20px;
    color: #EAF4FF;
    line-height: 1.8;
}

.warning strong {
    color: #60C9FF;
}

@media (max-width: 768px) {
    .block-container {
        padding: 1rem;
    }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# HEADER
# =========================================================

st.markdown(
    """
    <h1 style="text-align:center;">
        🔥 Fire and Smoke Detection System
    </h1>
    <p style="text-align:center; color:#AFC4DE;">
        Deep Learning Based Image Classification Using VGG16
    </p>
    """,
    unsafe_allow_html=True
)

st.write("")

st.info(
    "Detect Fire, Smoke, or Neutral scenes using image upload "
    "or live webcam monitoring."
)


# =========================================================
# MODEL DOWNLOAD AND VERIFICATION
# =========================================================

def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def download_model():

    if os.path.exists(MODEL_PATH):
        existing_hash = calculate_sha256(MODEL_PATH)

        if existing_hash == EXPECTED_SHA256:
            return

        os.remove(MODEL_PATH)

    temporary_path = MODEL_PATH + ".download"

    try:
        request = urllib.request.Request(
            MODEL_URL,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        with urllib.request.urlopen(
            request, timeout=300
        ) as response:

            with open(temporary_path, "wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)

                    if not chunk:
                        break

                    output.write(chunk)

        downloaded_hash = calculate_sha256(
            temporary_path
        )

        if downloaded_hash != EXPECTED_SHA256:
            raise ValueError(
                "Downloaded model failed SHA256 verification. "
                "Check the model release and expected hash."
            )

        os.replace(temporary_path, MODEL_PATH)

    except Exception:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)

        raise


# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource(show_spinner="Loading trained AI model...")
def load_trained_model():

    download_model()

    trained_model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return trained_model


try:
    model = load_trained_model()

except Exception as error:
    st.error(
        "The AI model could not be loaded. "
        "Please refresh the page and try again."
    )

    with st.expander("Technical error details"):
        st.code(str(error))

    st.stop()


# =========================================================
# IMAGE PREPROCESSING
# =========================================================

def prepare_image(image):

    image = image.convert("RGB")

    resized_image = image.resize(IMG_SIZE)

    image_array = np.asarray(
        resized_image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =========================================================
# IMAGE CLASSIFICATION
# =========================================================

def predict_image(image_array):

    with MODEL_LOCK:
        predictions = model.predict(
            image_array,
            verbose=0
        )

    probabilities = np.asarray(
        predictions[0]
    )

    if probabilities.size != len(CLASS_NAMES):
        raise ValueError(
            "The model output does not match "
            "the expected three classes."
        )

    if not np.all(np.isfinite(probabilities)):
        raise ValueError(
            "The model returned invalid predictions."
        )

    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = (
        float(probabilities[predicted_index]) * 100
    )

    return predicted_class, confidence, probabilities


# =========================================================
# GRAD-CAM MODEL CREATION
# =========================================================

def create_gradcam_models(trained_model):

    base_model = None

    # Find the nested VGG16 model.
    for layer in trained_model.layers:

        if isinstance(layer, tf.keras.Model):
            try:
                layer.get_layer("block5_conv3")
                base_model = layer
                break

            except ValueError:
                continue

    if base_model is None:
        raise ValueError(
            "Could not find the VGG16 model containing "
            "block5_conv3. Check the trained model architecture."
        )

    conv_layer = base_model.get_layer("block5_conv3")

    feature_extractor = tf.keras.Model(
        inputs=base_model.input,
        outputs=conv_layer.output
    )

    # Build the model layers after block5_conv3.
    conv_input = tf.keras.Input(
        shape=tuple(conv_layer.output.shape[1:])
    )

    x = conv_input
    found_conv = False

    for layer in base_model.layers:

        if layer.name == "block5_conv3":
            found_conv = True
            continue

        if found_conv:
            x = layer(x)

    # Continue through the outer model's classification layers.
    found_base = False

    for layer in trained_model.layers:

        if layer is base_model:
            found_base = True
            continue

        if found_base:
            x = layer(x)

    tail_model = tf.keras.Model(
        inputs=conv_input,
        outputs=x
    )

    return feature_extractor, tail_model


# =========================================================
# GRAD-CAM GENERATION
# =========================================================

def generate_gradcam(image_array, predicted_index):

    feature_extractor, tail_model = create_gradcam_models(
        model
    )

    input_tensor = tf.convert_to_tensor(
        image_array,
        dtype=tf.float32
    )

    with MODEL_LOCK:
        with tf.GradientTape() as tape:

            conv_features = feature_extractor(
                input_tensor,
                training=False
            )

            tape.watch(conv_features)

            predictions = tail_model(
                conv_features,
                training=False
            )

            class_score = predictions[:, predicted_index]

        gradients = tape.gradient(
            class_score,
            conv_features
        )

    if gradients is None:
        raise ValueError(
            "Could not calculate Grad-CAM gradients."
        )

    # Average gradients over the spatial dimensions.
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_features = conv_features[0]

    # Weight feature maps using their gradients.
    heatmap = tf.reduce_sum(
        conv_features * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    maximum_value = tf.reduce_max(heatmap)

    heatmap = heatmap / (
        maximum_value + tf.keras.backend.epsilon()
    )

    heatmap = heatmap.numpy()

    # Resize heatmap to image dimensions.
    heatmap = cv2.resize(
        heatmap,
        IMG_SIZE
    )

    heatmap_uint8 = np.uint8(
        255 * heatmap
    )

    # Apply colour map.
    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    original_image = np.uint8(
        np.clip(image_array[0], 0, 255)
    )

    # Overlay the heatmap on the original image.
    overlay = cv2.addWeighted(
        original_image,
        0.6,
        colored_heatmap,
        0.4,
        0
    )

    return colored_heatmap, overlay


# =========================================================
# LIVE WEBCAM VIDEO PROCESSOR
# =========================================================

class FireSmokeVideoProcessor(VideoProcessorBase):

    def __init__(self):

        self.frame_count = 0
        self.last_class = "Waiting for camera..."
        self.last_confidence = 0.0
        self.last_error = None

        self.lock = threading.Lock()

    def recv(self, frame):

        # Convert incoming video frame to BGR format.
        image = frame.to_ndarray(format="bgr24")

        self.frame_count += 1

        # Run AI inference every fifth frame.
        if self.frame_count % 5 == 0:

            try:
                # Convert BGR to RGB.
                rgb_image = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

                # Resize to model input dimensions.
                resized_image = cv2.resize(
                    rgb_image,
                    IMG_SIZE
                )

                image_array = np.asarray(
                    resized_image,
                    dtype=np.float32
                )

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                # Run model inference.
                with MODEL_LOCK:
                    predictions = model(
                        image_array,
                        training=False
                    )

                probabilities = np.asarray(
                    predictions[0]
                )

                if (
                    probabilities.size == len(CLASS_NAMES)
                    and np.all(np.isfinite(probabilities))
                ):

                    predicted_index = int(
                        np.argmax(probabilities)
                    )

                    predicted_class = CLASS_NAMES[
                        predicted_index
                    ]

                    confidence = float(
                        probabilities[predicted_index] * 100
                    )

                    with self.lock:
                        self.last_class = predicted_class
                        self.last_confidence = confidence
                        self.last_error = None

                else:
                    with self.lock:
                        self.last_error = "Invalid model prediction"

            except Exception as error:
                with self.lock:
                    self.last_error = str(error)

        # Read the latest prediction safely.
        with self.lock:
            predicted_class = self.last_class
            confidence = self.last_confidence
            error_message = self.last_error

        # Select display colour.
        if predicted_class == "Fire":
            display_color = (0, 0, 255)
            label = "FIRE DETECTED"

        elif predicted_class == "Smoke":
            display_color = (0, 165, 255)
            label = "SMOKE DETECTED"

        elif predicted_class == "Neutral":
            display_color = (0, 200, 0)
            label = "NEUTRAL SCENE"

        else:
            display_color = (255, 255, 255)
            label = predicted_class

        # Display prediction on webcam frame.
        cv2.rectangle(
            image,
            (10, 10),
            (image.shape[1] - 10, 90),
            (6, 19, 38),
            -1
        )

        cv2.putText(
            image,
            label,
            (25, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            display_color,
            2,
            cv2.LINE_AA
        )

        if predicted_class in CLASS_NAMES:

            confidence_text = (
                f"Confidence: {confidence:.2f}%"
            )

            cv2.putText(
                image,
                confidence_text,
                (25, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

        if error_message:

            cv2.putText(
                image,
                "Prediction error - check server logs",
                (20, image.shape[0] - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
                cv2.LINE_AA
            )

        return type(frame).from_ndarray(
            image,
            format="bgr24"
        )


# =========================================================
# IMAGE UPLOAD SECTION
# =========================================================

st.markdown("---")

st.subheader("📷 Upload an Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        original_image = Image.open(
            uploaded_file
        ).convert("RGB")

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ):

        st.error(
            "Invalid or damaged image. "
            "Please upload a valid JPG or PNG."
        )

        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            original_image,
            caption="Uploaded Image",
            use_container_width=True
        )

    try:
        image_array = prepare_image(
            original_image
        )

        with st.spinner("Analysing image..."):

            predicted_class, confidence, probabilities = (
                predict_image(image_array)
            )

        with col2:

            st.subheader("Classification Result")

            if predicted_class == "Fire":
                st.error("🔥 FIRE DETECTED")

            elif predicted_class == "Smoke":
                st.warning("🌫️ SMOKE DETECTED")

            else:
                st.success("✅ NEUTRAL SCENE")

            st.metric(
                label="Prediction Confidence",
                value=f"{confidence:.2f}%"
            )

            st.write("### Class Probabilities")

            for index, class_name in enumerate(CLASS_NAMES):

                st.progress(
                    float(
                        np.clip(
                            probabilities[index],
                            0,
                            1
                        )
                    ),
                    text=(
                        f"{class_name}: "
                        f"{probabilities[index] * 100:.2f}%"
                    )
                )

    except Exception as error:

        st.error(
            "Image classification failed. "
            "Please try another image."
        )

        with st.expander("Technical error details"):
            st.code(str(error))

        st.stop()

    # =====================================================
    # GRAD-CAM VISUALIZATION
    # =====================================================

    st.markdown("---")

    st.subheader("🧠 Explainable AI – Grad-CAM")

    st.write(
        "Grad-CAM highlights image regions that contributed "
        "to the model's prediction. It is an explanation "
        "visualization, not proof that the prediction is correct."
    )

    try:
        with st.spinner(
            "Generating Grad-CAM visualization..."
        ):

            heatmap, overlay = generate_gradcam(
                image_array,
                int(np.argmax(probabilities))
            )

        grad_col1, grad_col2 = st.columns(2)

        with grad_col1:
            st.image(
                heatmap,
                caption="Grad-CAM Heatmap",
                use_container_width=True
            )

        with grad_col2:
            st.image(
                overlay,
                caption="Grad-CAM Overlay",
                use_container_width=True
            )

    except Exception as error:

        st.warning(
            "The image was classified successfully, "
            "but Grad-CAM visualization could not be generated."
        )

        with st.expander("Grad-CAM technical details"):
            st.code(str(error))


# =========================================================
# LIVE WEBCAM DETECTION SECTION
# =========================================================

st.markdown("---")

st.subheader("🎥 Live Webcam Detection")

st.write(
    "Start your camera to perform continuous Fire, Smoke, "
    "and Neutral scene classification."
)

st.info(
    "Allow camera permission in your browser when prompted. "
    "AI predictions are updated periodically to reduce CPU usage."
)

webrtc_ctx = webrtc_streamer(
    key="fire-smoke-live-detection",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=FireSmokeVideoProcessor,
    rtc_configuration={
        "iceServers": [
            {
                "urls": [
                    "stun:stun.l.google.com:19302"
                ]
            }
        ]
    },
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)

if webrtc_ctx.state.playing:

    st.success(
        "🟢 Webcam is running. Analysing live video frames."
    )

else:

    st.caption(
        "Click START to activate webcam detection. "
        "Click STOP to end the session."
    )


# =========================================================
# FIRE SAFETY WARNING
# =========================================================

st.markdown("---")

st.subheader("🚨 Fire Safety Reminder")

st.markdown("""
<div class="warning">

<strong>IMPORTANT SAFETY WARNING</strong><br><br>

This application is an academic deep learning prototype.
It is not a certified fire alarm, smoke detector, or
life-safety system.

AI predictions may be incorrect. Never depend on this
application to confirm that a location is safe.

If you suspect a real fire:

<ul>
    <li>Move away from the danger immediately.</li>
    <li>Warn nearby people and evacuate safely.</li>
    <li>Contact emergency services.</li>
    <li>Never delay evacuation to upload or analyse an image.</li>
</ul>

<strong>India Emergency Numbers:</strong><br>
112 – Emergency Response<br>
101 – Fire Services

</div>
""", unsafe_allow_html=True)


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "Fire and Smoke Detection Using Deep Learning | "
    "VGG16 Transfer Learning | Grad-CAM | Live Webcam | Streamlit"
)

st.caption(
    "Developed for academic and educational purposes."
)