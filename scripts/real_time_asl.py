import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import os

# -------------------------------
# ✅ Load the Trained Model
# -------------------------------
base_dir = os.path.dirname(__file__)
model_path = os.path.join(base_dir, "..", "models", "asl_model.h5")

if not os.path.exists(model_path):
    raise FileNotFoundError(f"❌ Model file not found: {model_path}")

model = tf.keras.models.load_model(model_path)
print("✅ ASL model loaded successfully from:", model_path)

# -------------------------------
# ✅ ASL Labels (A–Y, excluding J & Z)
# -------------------------------
labels = {
    0:'A', 1:'B', 2:'C', 3:'D', 4:'E', 5:'F', 6:'G', 7:'H',
    8:'I', 9:'K', 10:'L', 11:'M', 12:'N', 13:'O', 14:'P',
    15:'Q', 16:'R', 17:'S', 18:'T', 19:'U', 20:'V', 21:'W',
    22:'X', 23:'Y'
}

# -------------------------------
# ✅ Mediapipe Setup
# -------------------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# -------------------------------
# ✅ OpenCV Webcam
# -------------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("❌ Unable to access camera. Check permissions or webcam.")

print("📸 Starting real-time ASL recognition... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Failed to grab frame.")
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract landmarks
            landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).flatten()

            # Predict ASL character
            prediction = model.predict(np.expand_dims(landmarks, axis=0))
            class_id = np.argmax(prediction)

            if class_id in labels:
                predicted_label = labels[class_id]
                confidence = np.max(prediction)
                cv2.putText(
                    frame, f"{predicted_label} ({confidence*100:.1f}%)",
                    (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3
                )
            else:
                cv2.putText(frame, "Unknown", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

    cv2.imshow("ASL Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Exiting ASL recognition.")