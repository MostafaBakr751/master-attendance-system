import cv2
import numpy as np

from tqdm import tqdm

from src.config import DATASET_DIR, MODELS_DIR
from src.face_engine import FaceEngine

SPLITS = ["train", "validation", "test"]
OUTPUT_FILE = MODELS_DIR / "embeddings.npz"


def extract_features():

    engine = FaceEngine()

    embeddings = []
    labels = []
    splits = []
    paths = []
    skipped = []

    for split in SPLITS:

        split_dir = DATASET_DIR / split

        if not split_dir.exists():
            continue

        images = sorted(
            p for p in split_dir.rglob("*.jpg")
        )

        for path in tqdm(images, desc=split):

            # dataset/<split>/<student_id>/<session>/<n>.jpg
            student_id = path.relative_to(split_dir).parts[0]

            frame = cv2.imread(str(path))

            if frame is None:
                skipped.append((path, "unreadable"))
                continue

            image = engine.prepare_image(frame)
            detections = engine.detect_faces(image)

            if len(detections) != 1:
                skipped.append(
                    (path, f"{len(detections)} faces")
                )
                continue

            embedding = engine.extract_embedding(
                image, detections
            )

            if embedding is None:
                skipped.append((path, "no embedding"))
                continue

            # L2 normalization: needed for cosine / SVM comparison
            embedding = embedding / np.linalg.norm(embedding)

            embeddings.append(embedding)
            labels.append(student_id)
            splits.append(split)
            paths.append(str(path))

    if not embeddings:
        raise RuntimeError("No embeddings extracted")

    np.savez(
        OUTPUT_FILE,
        X=np.array(embeddings, dtype=np.float32),
        y=np.array(labels),
        split=np.array(splits),
        paths=np.array(paths)
    )

    print(f"\nSaved {len(embeddings)} embeddings -> {OUTPUT_FILE}")

    for split in SPLITS:
        count = splits.count(split)
        print(f"  {split}: {count}")

    if skipped:
        print(f"\nSkipped {len(skipped)} images:")
        for path, reason in skipped:
            print(f"  {path}: {reason}")


if __name__ == "__main__":
    extract_features()
