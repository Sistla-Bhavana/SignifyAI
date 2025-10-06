import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from scripts.labels_map import labels


st.set_page_config(
    page_title="ASL Recognition App",
    page_icon="🧏‍♀️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --- Custom CSS styling ---
st.markdown("""
    <style>
    .main {
        background-color: #f9f9f9;
        padding: 2rem;
        border-radius: 12px;
    }
    .stApp {
        background-image: linear-gradient(120deg, #a6c0fe 0%, #f68084 100%);
        background-attachment: fixed;
    }
    h1 {
        text-align: center;
        color: white !important;
        text-shadow: 1px 1px 3px rgba(0,0,0,0.3);
    }
    </style>
""", unsafe_allow_html=True)
st.markdown("<h1>🧏‍♀️ ASL Recognition System</h1>", unsafe_allow_html=True)
# Load model
model = tf.keras.models.load_model('models/asl_model.h5')

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

option = st.radio("Choose input mode:", ["📸 Upload Image", "🎥 Webcam (local only)"])

if option == "📸 Upload Image":
    file = st.camera_input("Take a picture")
    if file:
        # Convert to OpenCV format
        file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect hands
        hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Preprocess for model
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (28, 28)) / 255.0
            gray = gray.reshape(1, 28, 28, 1)
            pred = model.predict(gray)
            label = labels[np.argmax(pred)]

            st.success(f"Predicted Sign: {label}")
            st.image(frame, channels="BGR")
        else:
            st.warning("No hand detected. Try again!")

elif option == "🎥 Webcam (local only)":
    st.warning("Use this mode locally with: streamlit run app.py")

    run = st.checkbox('Run Webcam')
    FRAME_WINDOW = st.image([])
    camera = cv2.VideoCapture(0)
    hands = mp_hands.Hands(max_num_hands=1)

    while run:
        ret, frame = camera.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                h, w, _ = frame.shape
                x_coords = [lm.x for lm in hand_landmarks.landmark]
                y_coords = [lm.y for lm in hand_landmarks.landmark]
                x_min = int(min(x_coords) * w) - 20
                y_min = int(min(y_coords) * h) - 20
                x_max = int(max(x_coords) * w) + 20
                y_max = int(max(y_coords) * h) + 20
                hand_img = frame[y_min:y_max, x_min:x_max]
                if hand_img.size == 0:
                    continue
                gray = cv2.cvtColor(hand_img, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (28, 28)) / 255.0
                gray = gray.reshape(1, 28, 28, 1)
                pred = model.predict(gray)
                label = labels[np.argmax(pred)]
                cv2.putText(frame, label, (x_min, y_min - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2, cv2.LINE_AA)
        FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    else:
        st.write('Stopped')
st.markdown("""
<hr>
<div style='text-align:center; color:gray'>
Made with ❤️ by <b>Your's Bhavana</b> | Powered by Streamlit & TensorFlow
</div>
""", unsafe_allow_html=True)

