import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
from PIL import Image, ImageTk

from detection.hand_detector import HandDetector
from detection.predictor import SignPredictor, is_operational_time


class SignLanguageApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Sign Language Detection (6 PM - 10 PM)")
        self.root.geometry("820x640")

        self.detector_video = HandDetector(static_mode=False)
        self.detector_image = HandDetector(static_mode=True)
        self.predictor = SignPredictor()

        self.cap = None
        self.webcam_running = False

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_ui(self):
        status_text = (
            "Status: ACTIVE (6 PM - 10 PM)"
            if is_operational_time()
            else "Status: INACTIVE (Operational only from 6 PM to 10 PM)"
        )
        status_color = "green" if is_operational_time() else "red"
        self.status_label = tk.Label(
            self.root, text=status_text, fg=status_color, font=("Helvetica", 13, "bold")
        )
        self.status_label.pack(pady=8)

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=6)

        tk.Button(btn_frame, text="Upload Image", width=16, command=self.upload_image).pack(
            side=tk.LEFT, padx=8
        )
        self.cam_btn = tk.Button(
            btn_frame, text="Start Webcam", width=16, command=self.toggle_webcam
        )
        self.cam_btn.pack(side=tk.LEFT, padx=8)

        self.display_label = tk.Label(self.root, bg="#1e1e1e", width=640, height=440)
        self.display_label.pack(pady=10)

        self.result_label = tk.Label(
            self.root, text="Prediction: ---", font=("Helvetica", 18, "bold")
        )
        self.result_label.pack(pady=8)

    def _show_frame(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img.thumbnail((640, 440))
        photo = ImageTk.PhotoImage(image=img)
        self.display_label.configure(image=photo)
        self.display_label.image = photo

    def upload_image(self):
        if self.webcam_running:
            self.stop_webcam()

        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not file_path:
            return

        frame = cv2.imread(file_path)
        if frame is None:
            messagebox.showerror("Error", "Could not read the selected image.")
            return

        annotated, features = self.detector_image.extract_landmarks(frame)
        word, conf = self.predictor.predict(features)
        self._show_frame(annotated)

        if conf > 0:
            self.result_label.config(text=f"Prediction: {word} ({conf:.0%})")
        else:
            self.result_label.config(text=f"Prediction: {word}")

    def toggle_webcam(self):
        if self.webcam_running:
            self.stop_webcam()
        else:
            self.start_webcam()

    def start_webcam(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot access webcam.")
            return
        self.webcam_running = True
        self.cam_btn.config(text="Stop Webcam")
        self._update_webcam()

    def stop_webcam(self):
        self.webcam_running = False
        self.cam_btn.config(text="Start Webcam")
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _update_webcam(self):
        if not self.webcam_running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            annotated, features = self.detector_video.extract_landmarks(frame)
            word, conf = self.predictor.predict(features)
            self._show_frame(annotated)

            if conf > 0:
                self.result_label.config(text=f"Prediction: {word} ({conf:.0%})")
            else:
                self.result_label.config(text=f"Prediction: {word}")

        self.root.after(20, self._update_webcam)

    def on_close(self):
        self.stop_webcam()
        self.root.destroy()
