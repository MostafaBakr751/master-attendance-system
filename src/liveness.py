import random
import time

import cv2
import torch

from src.config import CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT
from src.face_engine import FaceEngine

# How far the nose must move (compared to the eye distance)
# to count as a head turn
TURN_LIMIT = 0.25

# How many random steps the person must do
NUMBER_OF_STEPS = 4

# Head must be this close to the center to count as "looking straight"
CENTER_LIMIT = 0.15

# Seconds the person has for each step
TIME_PER_STEP = 8


def get_yaw(engine, image):
    """
    Measure where the head is looking.
      0      = looking straight at the camera
      > 0    = turned to the right side of the screen
      < 0    = turned to the left side of the screen
    Returns None if there is not exactly one face.
    """

    with torch.inference_mode():
        boxes, probs, points = engine.detector.detect(
            image, landmarks=True
        )

    if boxes is None or len(boxes) != 1:
        return None

    # The 5 landmarks: left eye, right eye, nose, mouth corners
    left_eye = points[0][0]
    right_eye = points[0][1]
    nose = points[0][2]

    eye_center_x = (left_eye[0] + right_eye[0]) / 2
    eye_distance = right_eye[0] - left_eye[0]

    if eye_distance <= 0:
        return None

    return float((nose[0] - eye_center_x) / eye_distance)


class LivenessChecker:
    """
    The person must turn the head LEFT or RIGHT for 4 random steps.
    A photo or a recorded video cannot follow a random order.
    """

    def __init__(self):

        # 4 random steps, but always at least one LEFT and one RIGHT
        self.steps = [random.choice(["LEFT", "RIGHT"]) for _ in range(NUMBER_OF_STEPS)]

        while len(set(self.steps)) == 1:
            self.steps = [random.choice(["LEFT", "RIGHT"]) for _ in range(NUMBER_OF_STEPS)]

        self.current = 0                # which step we are on
        self.step_start = time.time()   # when this step started
        self.waiting_center = False     # must look straight between steps
        self.status = "running"         # running / passed / failed

    def instruction(self):

        if self.current >= len(self.steps):
            return ""

        number = f"({self.current + 1}/{len(self.steps)})"

        if self.waiting_center:
            return f"{number} Look straight"

        return f"{number} Turn your head {self.steps[self.current]}"

    def update(self, yaw):
        """Call this for every frame with the yaw of the face."""

        if self.status != "running":
            return self.status

        # Too slow -> fail
        if time.time() - self.step_start > TIME_PER_STEP:
            self.status = "failed"
            return self.status

        if yaw is None:
            return self.status

        # Between two steps the person must come back to the center
        if self.waiting_center:
            if abs(yaw) <= CENTER_LIMIT:
                self.waiting_center = False
            return self.status

        target = self.steps[self.current]

        done = (
            (target == "RIGHT" and yaw >= TURN_LIMIT)
            or (target == "LEFT" and yaw <= -TURN_LIMIT)
        )

        # Turned to the WRONG side -> fail (a video can not follow the order)
        wrong = (
            (target == "RIGHT" and yaw <= -TURN_LIMIT)
            or (target == "LEFT" and yaw >= TURN_LIMIT)
        )

        if wrong:
            self.status = "failed"
            return self.status

        if done:
            self.current += 1
            self.step_start = time.time()
            self.waiting_center = True

            if self.current == len(self.steps):
                self.status = "passed"

        return self.status


def main():

    engine = FaceEngine()

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError("Camera not available")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    checker = LivenessChecker()

    print("Follow the instruction on the screen")
    print("Press Q to exit")

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # Mirror view: moving right on screen = your right
            frame = cv2.flip(frame, 1)

            image = engine.prepare_image(frame)
            yaw = get_yaw(engine, image)

            status = checker.update(yaw)

            if status == "passed":
                text, color = "LIVE PERSON - PASSED", (0, 255, 0)
            elif status == "failed":
                text, color = "FAILED - not a live person", (0, 0, 255)
            else:
                text, color = checker.instruction(), (0, 255, 255)

            cv2.putText(
                frame, text, (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
            )

            if yaw is not None:
                cv2.putText(
                    frame, f"yaw: {yaw:+.2f}", (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
                )

            cv2.imshow("MASTER - Liveness", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            # After the result, wait 2 seconds then close
            if status != "running":
                cv2.waitKey(2000)
                break

        print("Result:", checker.status)

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
