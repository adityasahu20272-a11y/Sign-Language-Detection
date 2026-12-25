import csv
from pathlib import Path
import cv2
from detection.hand_detector import HandDetector

WORDS = ["Hello", "Yes", "No", "ThankYou", "ILoveYou"]
SAMPLES_PER_WORD = 60
DATA_PATH = Path("data/landmarks.csv")


def main():
    DATA_PATH.parent.mkdir(exist_ok=True)
    detector = HandDetector(static_mode=False)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    with open(DATA_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["label"] + [f"f{i}" for i in range(63)]
        writer.writerow(header)

        for word in WORDS:
            print(f"\nPrepare sign for: '{word}'. Press 's' to start recording, 'q' to quit.")
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                annotated, _ = detector.extract_landmarks(frame)
                cv2.putText(
                    annotated, f"Sign: {word} | Press 's' to record",
                    (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2
                )
                cv2.imshow("Collect Sign Data", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("s"):
                    break
                if key == ord("q"):
                    cap.release()
                    cv2.destroyAllWindows()
                    return

            count = 0
            while count < SAMPLES_PER_WORD:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                annotated, features = detector.extract_landmarks(frame)
                if features is not None:
                    writer.writerow([word] + features.tolist())
                    count += 1
                cv2.putText(
                    annotated, f"Recording {word}: {count}/{SAMPLES_PER_WORD}",
                    (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2
                )
                cv2.imshow("Collect Sign Data", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nSaved dataset to {DATA_PATH}")


if __name__ == "__main__":
    main()
