import streamlit as st
import pydicom
import numpy as np
import tensorflow as tf
from PIL import Image
import os

# ===============================
# 1️⃣ LOAD MODEL (Relative Path)
# ===============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "alzheimers_cnn_model.h5")

if not os.path.exists(MODEL_PATH):
    st.error(f"❌ Model file not found at:\n{MODEL_PATH}\n\nPlease train the model first.")
    st.stop()

model = tf.keras.models.load_model(MODEL_PATH)

# ===============================
# 2️⃣ LABEL MAP
# ===============================
label_map = {
    0: "Alzheimer's Disease (AD)",
    1: "Mild Cognitive Impairment (MCI)",
    2: "Normal Control (NC)"
}

# ===============================
# 3️⃣ PREPROCESS FUNCTION
# ===============================
def preprocess_image(file):
    ext = file.name.lower().split('.')[-1]

    if ext == 'dcm':
        dicom = pydicom.dcmread(file)
        pixel_array = dicom.pixel_array

        # Normalize safely
        pixel_array = pixel_array.astype(np.float32)
        pixel_array -= np.min(pixel_array)
        pixel_array /= (np.max(pixel_array) + 1e-8)

        image = (pixel_array * 255).astype(np.uint8)
        image_resized = Image.fromarray(image).resize((128, 128)).convert("L")

    elif ext in ['jpg', 'jpeg', 'png']:
        image = Image.open(file).convert("L")
        image_resized = image.resize((128, 128))

    else:
        raise ValueError("Unsupported file format.")

    image_array = np.array(image_resized).reshape(1, 128, 128, 1) / 255.0
    return image_resized, image_array

# ===============================
# 4️⃣ STREAMLIT UI
# ===============================
st.set_page_config(page_title="Alzheimer's MRI Classifier", layout="centered")

st.title("🧠 Alzheimer's Disease Detection from MRI")
st.markdown("Upload a **DICOM (.dcm)** or **JPG/PNG** MRI image to predict the disease stage.")

uploaded_file = st.file_uploader("📤 Upload MRI Image", type=["dcm", "jpg", "jpeg", "png"])

# ===============================
# 5️⃣ PREDICTION
# ===============================
if uploaded_file:
    try:
        image_display, processed_image = preprocess_image(uploaded_file)

        st.image(image_display, caption="🖼️ MRI Image Preview", width=300)

        prediction = model.predict(processed_image)
        predicted_index = np.argmax(prediction)
        predicted_class = label_map[predicted_index]
        confidence = float(np.max(prediction) * 100)

        st.success(f"🧬 Prediction: {predicted_class}")
        st.info(f"🔢 Model Confidence: {confidence:.2f}%")

    except Exception as e:
        st.error(f"❌ Error processing file:\n{e}")