# 🤟 Sign Language Detection (6 PM – 10 PM)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Landmarker-0097A7)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![Accuracy](https://img.shields.io/badge/Validation%20Accuracy-95%25-brightgreen)

A lightweight desktop application that recognizes **5 custom sign language words** from both **uploaded images** and **real-time webcam video**, with a built-in **6:00 PM – 10:00 PM** operational time lock.

---

## 🔄 How It Works

~~~mermaid
flowchart LR
    A[📷 Image / Webcam] --> B[🖐️ MediaPipe<br/>21 Hand Landmarks]
    B --> C[📐 Wrist Normalization<br/>63 Features]
    C --> D{⏰ 6 PM – 10 PM?}
    D -- No --> E[🔴 Inactive Message]
    D -- Yes --> F[🌲 Random Forest<br/>Classifier]
    F --> G[✅ Predicted Sign + Confidence]
~~~

1. **Hand Tracking:** MediaPipe detects **21 3D hand landmarks** (fingertips, knuckles, wrist).
2. **Position-Invariant Features:** All coordinates are normalized relative to the wrist (`63` numeric features), so signs work anywhere in the frame.
3. **Time Lock:** Predictions only run between **6:00 PM and 10:00 PM** (`18:00–22:00`).
4. **Classification:** A `RandomForestClassifier` trained on custom samples predicts the sign in real time on CPU.

---

## ✨ Key Features

| Feature | Details |
| :--- | :--- |
| **Supported Signs (5)** | `Hello`, `Yes`, `No`, `ThankYou`, `ILoveYou` |
| **Input Modes** | **Upload Image** (`.jpg`, `.png`) & **Real-Time Webcam** |
| **Operational Window** | Strictly active **6:00 PM – 10:00 PM** (auto-locks outside hours) |
| **Model Performance** | **95.00%** validation accuracy (80/20 stratified split) |
| **GUI** | Clean Tkinter desktop interface with live status banner |

---

## 📂 Project Structure

~~~text
SignLanguageDetection/
├── app.py                     # 🚀 Launch Tkinter GUI
├── collect_data.py            # 🎥 Record custom hand signs -> data/landmarks.csv
├── train_model.py             # 🧠 Train Random Forest -> models/sign_model.pkl
├── detection/
│   ├── hand_detector.py       # MediaPipe HandLandmarker wrapper (63 features)
│   └── predictor.py           # 6 PM – 10 PM time lock + model inference
├── gui/
│   └── interface.py           # Tkinter GUI (Image upload + Live webcam)
├── data/landmarks.csv         # Recorded landmark dataset
├── models/sign_model.pkl      # Trained Random Forest model
└── requirements.txt
~~~

---

## 🚀 Quick Start

~~~bash
# 1. Clone & set up virtual environment
git clone https://github.com/adityasahu20272-a11y/Sign-Language-Detection.git
cd Sign-Language-Detection
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Run the GUI directly (uses pre-trained model)
python app.py
~~~

### Retrain on Your Own Signs (Optional)
~~~bash
python collect_data.py   # Press 's' to record 60 samples per sign
python train_model.py    # Trains & saves models/sign_model.pkl
python app.py
~~~

---

## 🛠️ Tech Stack
* **Computer Vision:** OpenCV, MediaPipe Tasks (`HandLandmarker`)
* **Machine Learning:** scikit-learn (`RandomForestClassifier`), NumPy, Joblib
* **Desktop GUI:** Tkinter, Pillow
