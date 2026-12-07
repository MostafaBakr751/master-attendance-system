
import cv2
import numpy as np

from src.face_engine import FaceEngine
from src.config import (
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT
)


def main():

    engine = FaceEngine()

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError("Camera not available")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    print("Press E to test feature extraction")
    print("Press Q to exit")

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            image = engine.prepare_image(frame)

            detections = engine.detect_faces(image)

            for face in detections:

                x1, y1, x2, y2 = map(
                    int, face["box"]
                )

                confidence = face["confidence"]

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Face: {confidence:.1%}",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            cv2.putText(
                frame,
                f"Faces: {len(detections)}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "MASTER - AI Face Engine",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("e"):

                embedding = engine.extract_embedding(
                    image, detections
                )

                if embedding is None:
                    print("Exactly one face is required")

                else:
                    print("Embedding extracted")
                    print("Shape:", embedding.shape)
                    print(
                        "Vector norm:",
                        np.linalg.norm(embedding)
                    )

            elif key == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
