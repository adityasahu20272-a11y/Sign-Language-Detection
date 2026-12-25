import csv
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/landmarks.csv")
MODEL_PATH = Path("models/sign_model.pkl")


def main():
    if not DATA_PATH.exists():
        print("ERROR: data/landmarks.csv not found. Run collect_data.py first.")
        return

    X, y = [], []
    with open(DATA_PATH, "r") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            y.append(row[0])
            X.append([float(v) for v in row[1:]])

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Validation Accuracy: {acc:.2%}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
