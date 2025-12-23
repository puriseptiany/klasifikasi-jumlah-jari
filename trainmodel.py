import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ===== CONFIG =====
dataset_dir = "dataset"
img_height, img_width = 128, 128
batch_size = 16
epochs = 50
num_classes = 6
model_file = "finger_model_best.h5"

# ===== DATA AUGMENTATION =====
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

t…
[9:02 pm, 23/12/2025] puriseptiany_: import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import tensorflow as tf
from gtts import gTTS
import tempfile
import os
import cv2

# =========================
# CONFIG
# =========================
IMG_SIZE = 128
MODEL_FILE = "finger_model.h5"

st.set_page_config(page_title="KLASIFIKASI JUMLAH JARI", layout="centered")
st.markdown("""
    <h1 style='text-align:center; color:#4CAF50;'>KLASIFIKASI JUMLAH JARI</h1>
    <p style='text-align:center; font-size:16px; color:#555;'>Upload atau gunakan kamera untuk klasifikasi jari</p>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_FILE)
    return model

model = load_model()

# =========================
# PREDICTION FUNCTION
# =========================
def predict_image(img, model):
    img = ImageOps.fit(img, (IMG_SIZE, IMG_SIZE))
    img_array = np.array(img)/255.0
    img_array = img_array.reshape(1, IMG_SIZE, IMG_SIZE, 3)
    pred = model.predict(img_array, verbose=0)[0]
    class_idx = np.argmax(pred)
    confidence = np.max(pred)
    return class_idx, confidence

# =========================
# TEXT-TO-SPEECH FUNCTION (Hanya untuk Upload)
# =========================
def speak(text):
    tts = gTTS(text=str(text), lang="id")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
        tts.save(fp.name)
        st.audio(fp.name)
    os.remove(fp.name)

# =========================
# MODE SELECTION
# =========================
mode = st.radio("Pilih Mode:", ["📤 Upload Gambar", "🎥 Kamera Realtime"])

# =========================
# UPLOAD IMAGE
# =========================
if mode == "📤 Upload Gambar":
    uploaded_file = st.file_uploader("Pilih gambar tangan", type=["jpg","png","jpeg"])
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Gambar upload", use_column_width=True)

        kelas, conf = predict_image(image, model)
        result_text = f"Prediksi: {kelas} jari | Confidence: {conf*100:.2f}%"
        st.success(result_text)
        speak(f"{kelas} jari")  # suara tetap aktif di upload

# =========================
# WEBCAM REALTIME (Tanpa suara)
# =========================
else:
    st.info("Tekan tombol di bawah untuk aktifkan kamera")
    run = st.checkbox("▶️ Aktifkan Kamera")

    frame_box = st.image([])
    if run:
        cap = cv2.VideoCapture(0)

        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("Kamera tidak terbaca")
                break

            frame = cv2.flip(frame, 1)
            roi = frame[100:400, 100:400]
            roi_pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))

            try:
                kelas, conf = predict_image(roi_pil, model)

                cv2.rectangle(frame, (100,100), (400,400), (0,255,0), 2)
                cv2.putText(frame, f"{kelas} Jari ({conf*100:.1f}%)",
                            (100,90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
                frame_box.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            except:
                pass

        cap.release()