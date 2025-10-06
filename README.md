# 🧏‍♀️ ASL Recognition using AI

A real-time American Sign Language (ASL) recognition app built with **TensorFlow**, **OpenCV**, and **MediaPipe**.

## 🚀 Features
- Real-time ASL gesture detection from webcam  
- Deep learning model trained on hand-sign dataset  
- Streamlit interface for easy use  

## 🧠 Model
The model (`asl_model.h5`) is a CNN trained on grayscale 28x28 hand images representing A–Z gestures.

## 🛠️ Run Locally
```bash
git clone https://github.com/<your-username>/asl_recognition.git
cd asl_recognition
pip install -r requirements.txt
streamlit run app.py

