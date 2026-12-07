
from src.config import (
    FACE_IMAGE_SIZE,
    FACE_MARGIN,
    MIN_FACE_SIZE,
    DETECTION_CONFIDENCE,
    PRETRAINED_MODEL
)

import cv2
import numpy as np
import torch

from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1


class FaceEngine:

    def __init__(self):

        # Select GPU or CPU
        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        print(f"MASTER AI Engine: {self.device}")

        # Face detection model
        self.detector = MTCNN(
            image_size=FACE_IMAGE_SIZE,
            margin=FACE_MARGIN,
            min_face_size=MIN_FACE_SIZE,
            keep_all=True,
            post_process=True,
            device=self.device
        )

        # Feature extraction model
        self.model = InceptionResnetV1(
            pretrained=PRETRAINED_MODEL
        ).eval().to(self.device)

        print("AI Engine initialized successfully")

    def prepare_image(self, frame):

        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        return Image.fromarray(rgb)

    @torch.inference_mode()
    def detect_faces(self, image):

        boxes, probabilities = self.detector.detect(
            image
        )

        if boxes is None:
            return []

        detections = []

        for box, probability in zip(
            boxes, probabilities
        ):
            if probability is None:
                continue

            if probability >= DETECTION_CONFIDENCE:

                detections.append({
                    "box": box,
                    "confidence": float(probability)
                })

        return detections

    @torch.inference_mode()
    def extract_embedding(self, image, detections):

        # Only process a single consenting participant
        if len(detections) != 1:
            return None

        boxes = np.array([
            detections[0]["box"]
        ])

        face = self.detector.extract(
            image, boxes, None
        )

        if face is None:
            return None

        if face.ndim == 3:
            face = face.unsqueeze(0)

        face = face.to(self.device)

        embedding = self.model(face)

        return embedding[0].cpu().numpy()
