import os
import sys
import streamlit as st
from PIL import Image
import torch
import cv2
import tempfile
import numpy as np

# === Path Fixing ===
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
ACTION_RECOGNITION_DIR = os.path.join(ROOT_DIR, "action_recognition")

if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
if ACTION_RECOGNITION_DIR not in sys.path:
    sys.path.append(ACTION_RECOGNITION_DIR)

# === Import Local Modules ===
from action_recognition.action_recognition_model import ActionRecognitionModel
from action_recognition.infer import run_inference

# === Streamlit App ===
st.set_page_config(page_title="Campus Safety Action Recognition", layout="wide")
st.title("🎥 Campus Safety – Action Recognition System")

# --- Load Model ---
@st.cache_resource
def load_model():
    model_path = os.path.join(ACTION_RECOGNITION_DIR, "action_recognition_model.pth")
    model = ActionRecognitionModel(num_classes=4)
    model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    model.eval()
    return model

model = load_model()

# --- Sidebar Options ---
mode = st.sidebar.selectbox("Choose Mode", ["Upload Image", "Use Webcam"])

# ------------------- IMAGE UPLOAD MODE -------------------
if mode == "Upload Image":
    uploaded_file = st.file_uploader("Upload a frame/image", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        prediction = run_inference(model, image)
        st.success(f"🧠 Detected Action: **{prediction}**")

# ------------------- WEBCAM MODE -------------------
elif mode == "Use Webcam":
    st.info("🎥 Turn on your webcam and click **Start Detection**")

    start = st.button("Start Detection")

    if start:
        cap = cv2.VideoCapture(0)
        stframe = st.empty()

        labels = ["Normal", "Fight", "Accident", "Crowd"]
        transform_size = (128, 128)

        while True:
            ret, frame = cap.read()
            if not ret:
                st.error("❌ Unable to access webcam.")
                break

            # Convert to PIL for model
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            action = run_inference(model, img)

            # Display label on frame
            cv2.putText(frame, f"Action: {action}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

            stframe.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                          channels="RGB", use_column_width=True)

            # Stop if user presses the stop button
            stop = st.button("Stop Detection")
            if stop:
                break

        cap.release()
        st.success("✅ Webcam stopped.")
