from datetime import datetime
from pathlib import Path
import joblib

START_HOUR = 18  # 6:00 PM
END_HOUR = 22    # 10:00 PM


def is_operational_time() -> bool:
    """Returns True only between 6:00 PM (18:00) and 10:00 PM (22:00)."""
    hour = datetime.now().hour
    return START_HOUR <= hour < END_HOUR


class SignPredictor:
    def __init__(self, model_path="models/sign_model.pkl"):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model not found at '{path}'. Run collect_data.py and train_model.py first."
            )
        self.model = joblib.load(path)

    def predict(self, features):
        if not is_operational_time():
            return "Inactive (Active 6 PM - 10 PM only)", 0.0

        if features is None:
            return "No hand detected", 0.0

        probs = self.model.predict_proba([features])[0]
        best_idx = probs.argmax()
        word = self.model.classes_[best_idx]
        confidence = float(probs[best_idx])
        return word, confidence
