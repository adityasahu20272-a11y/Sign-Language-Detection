# Sign Language Detection (6 PM – 10 PM)

Real-time and image-based Sign Language Detection using MediaPipe Hands, scikit-learn (Random Forest), and Tkinter.

## Features
- Recognizes 5 custom signs (`Hello`, `Yes`, `No`, `ThankYou`, `ILoveYou`)
- Operational strictly between **6:00 PM and 10:00 PM**
- Supports both **Upload Image** and **Real-Time Webcam**

## Run
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python collect_data.py
python train_model.py
python app.py


