
import argparse
import uuid
import cv2

from src.config import (
    DATASET_DIR,
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT
)

from src.face_engine import FaceEngine


def collect_data(student_id, split, count):

    # Create a unique capture session
    session_id = uuid.uuid4().hex[:12]

    save_dir = (
        DATASET_DIR / split /
        student_id / session_id
    )

    save_dir.mkdir(parents=True, exist_ok=True)

    engine = FaceEngine()

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError("Camera not available")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    saved = 0

    print("Press C to capture")
    print("Press Q to exit")

    try:

        while saved < count:

            ret, frame = cap.read()

            if not ret:
                break

            image = engine.prepare_image(frame)
            detections = engine.detect_faces(image)

            display = frame.copy()

            valid = False
            status = "Exactly one face required"

            if len(detections) == 1:

                x1, y1, x2, y2 = map(
                    int, detections[0]["box"]
                )

                height, width = frame.shape[:2]

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(width, x2)
                y2 = min(height, y2)

                face = frame[y1:y2, x1:x2]

                if (
                    face.size > 0
                    and x2 - x1 >= 80
                    and y2 - y1 >= 80
                ):

                    gray = cv2.cvtColor(
                        face, cv2.COLOR_BGR2GRAY
                    )

                    sharpness = cv2.Laplacian(
                        gray, cv2.CV_64F
                    ).var()

                    if sharpness >= 60:
                        valid = True
                        status = "Ready - Press C"
                    else:
                        status = "Image is blurry"

                else:
                    status = "Move closer"

                color = (
                    (0, 255, 0) if valid
                    else (0, 0, 255)
                )

                cv2.rectangle(
                    display,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

            cv2.putText(
                display,
                f"Student: {student_id} ({split})",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display,
                f"Captured: {saved}/{count}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display,
                status,
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            cv2.imshow(
                "MASTER - Dataset Collection",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("c") and valid:

                filename = save_dir / (
                    f"{saved + 1:03d}.jpg"
                )

                if cv2.imwrite(str(filename), frame):
                    saved += 1
                    print(f"Saved: {saved}/{count}")
                else:
                    print("Failed to save image")

            elif key == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"Total images saved: {saved}")
    print(f"Location: {save_dir}")

    return saved


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--id", required=True
    )

    parser.add_argument(
        "--split",
        choices=["train", "validation", "test", "all"],
        required=True
    )

    parser.add_argument(
        "--count",
        type=int,
        default=20
    )

    args = parser.parse_args()

    if not args.id.isascii() or not args.id.isalnum():
        parser.error("Use an ID such as S001")

    if args.count <= 0:
        parser.error("Count must be positive")

    if args.split == "all":

        # Take the 3 parts one after another: 20 + 8 + 8 images
        for split, count in [("train", 20), ("validation", 8), ("test", 8)]:

            if split != "train":
                input("Change your position or lighting, then press Enter...")

            print(f"\n--- Now collecting: {split} ---")

            saved = collect_data(args.id, split, count)

            # Stop if the user pressed Q before finishing
            if saved < count:
                break

    else:
        collect_data(
            args.id,
            args.split,
            args.count
        )
