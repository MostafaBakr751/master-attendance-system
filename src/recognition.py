import cv2
import joblib
import numpy as np

from src.config import (
    MODELS_DIR,
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT
)
from src.face_engine import FaceEngine

# The same name must appear in this many frames in a row
# before we accept it (avoids one-frame mistakes)
FRAMES_TO_CONFIRM = 5


def load_model():
    return joblib.load(MODELS_DIR / "classifier.joblib")


def identify(engine, saved, image, detections):
    """
    Return (name, score) for the face in the image.
    name is "Unknown" if the face does not match any student.
    """

    embedding = engine.extract_embedding(image, detections)

    if embedding is None:
        return None, 0.0

    # Make the vector length 1 (same as in training)
    embedding = embedding / np.linalg.norm(embedding)

    # How similar is this face to each student? (1 = same person)
    similarity = embedding @ saved["centroids"].T
    score = float(similarity.max())

    if score < saved["threshold"]:
        return "Unknown", score

    name = saved["model"].predict([embedding])[0]

    return name, score


def main():

    engine = FaceEngine()
    saved = load_model()

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError("Camera not available")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    print("Press Q to exit")

    last_name = None   # name seen in the previous frame
    count = 0          # how many frames in a row with the same name

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                break

            image = engine.prepare_image(frame)
            detections = engine.detect_faces(image)

            text = "No face"
            color = (0, 0, 255)

            if len(detections) > 1:
                text = "One person only"
                last_name, count = None, 0

            elif len(detections) == 1:

                name, score = identify(
                    engine, saved, image, detections
                )

                # Count the same name in a row
                if name == last_name:
                    count += 1
                else:
                    last_name = name
                    count = 1

                if name == "Unknown":
                    text = f"Unknown ({score:.2f})"
                elif count >= FRAMES_TO_CONFIRM:
                    text = f"CONFIRMED: {name} ({score:.2f})"
                    color = (0, 255, 0)
                else:
                    text = f"{name}? checking {count}/{FRAMES_TO_CONFIRM}"
                    color = (0, 255, 255)

                # Draw the box around the face
                x1, y1, x2, y2 = map(int, detections[0]["box"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            else:
                last_name, count = None, 0

            cv2.putText(
                frame, text, (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )

            cv2.imshow("MASTER - Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
