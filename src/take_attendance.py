import time

import cv2

from src.attendance import mark_attendance
from src.config import CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT
from src.face_engine import FaceEngine
from src.liveness import LivenessChecker, get_yaw
from src.recognition import load_model, identify, FRAMES_TO_CONFIRM

GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)

RESULT_SECONDS = 3    # how long a result stays on the screen
CONFIRM_FRAMES = 3    # frames needed to confirm the same person at the end
CONFIRM_TIME = 6      # seconds allowed for the final confirmation


def make_result(text, color):
    """Switch to the 'result' state and show a message for a few seconds."""
    return "result", text, color, time.time() + RESULT_SECONDS


def main():

    engine = FaceEngine()
    saved = load_model()

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError("Camera not available")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # The system is always in one of these 4 states:
    #   recognize -> liveness -> confirm -> result -> (back to recognize)
    state = "recognize"

    last_name = None       # name seen in the previous frame
    count = 0              # same name in a row
    who = None             # the student we recognized
    checker = None         # the liveness (head turn) checker
    confirm_count = 0
    confirm_start = 0
    last_frame_time = time.time()

    message = ""
    color = YELLOW
    message_until = 0

    print("Press Q to exit")

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                break

            image = engine.prepare_image(frame)
            detections = engine.detect_faces(image)
            one_face = len(detections) == 1
            crowded = len(detections) > 1      # more than one person

            # While an extra person is in the frame, pause the timers
            # so the user is not punished for it.
            now = time.time()
            if crowded:
                pause = now - last_frame_time
                confirm_start += pause
                if checker is not None:
                    checker.step_start += pause
            last_frame_time = now

            # ---------- Extra person during liveness / confirm ----------
            if crowded and state in ("liveness", "confirm"):

                message = "One person only - please wait"
                color = RED

            # ---------- State 1: who is this? ----------
            elif state == "recognize":

                message = "Look at the camera"
                color = YELLOW

                if one_face:

                    name, score = identify(
                        engine, saved, image, detections
                    )

                    if name == last_name:
                        count += 1
                    else:
                        last_name = name
                        count = 1

                    if name == "Unknown":
                        message = "Unknown person"
                        color = RED

                    elif count >= FRAMES_TO_CONFIRM:
                        # Recognized -> now check he is a live person
                        who = name
                        checker = LivenessChecker()
                        state = "liveness"

                    else:
                        message = f"Checking... {count}/{FRAMES_TO_CONFIRM}"

                else:
                    last_name = None
                    count = 0

                    if len(detections) > 1:
                        message = "One person only"
                        color = RED

            # ---------- State 2: is he a live person? ----------
            elif state == "liveness":

                yaw = None

                if one_face:

                    yaw = get_yaw(engine, image)

                    # The screen is a mirror, so flip the direction
                    if yaw is not None:
                        yaw = -yaw

                    # It must stay the same person during the turns
                    name, score = identify(
                        engine, saved, image, detections
                    )

                    if name not in (None, "Unknown", who):
                        state, message, color, message_until = make_result(
                            "Different person - cancelled", RED
                        )

                if state == "liveness":

                    status = checker.update(yaw)

                    if status == "failed":
                        state, message, color, message_until = make_result(
                            "Liveness failed - not a live person", RED
                        )

                    elif status == "passed":
                        state = "confirm"
                        confirm_count = 0
                        confirm_start = time.time()

                    else:
                        message = f"{who}: {checker.instruction()}"
                        color = YELLOW

            # ---------- State 3: final check, same person? ----------
            elif state == "confirm":

                message = "Look straight at the camera"
                color = YELLOW

                if one_face:

                    name, score = identify(
                        engine, saved, image, detections
                    )

                    if name == who:
                        confirm_count += 1
                    else:
                        confirm_count = 0

                    if confirm_count >= CONFIRM_FRAMES:

                        answer = mark_attendance(who)

                        if answer == "marked":
                            text, result_color = f"{who} - Attendance saved", GREEN
                        elif answer == "already":
                            text, result_color = f"{who} - Already marked today", YELLOW
                        else:
                            text, result_color = "Close the Excel file!", RED

                        print(text)

                        state, message, color, message_until = make_result(
                            text, result_color
                        )

                if state == "confirm" and (
                    time.time() - confirm_start > CONFIRM_TIME
                ):
                    state, message, color, message_until = make_result(
                        "Identity not confirmed", RED
                    )

            # ---------- State 4: show the result, then start again ----------
            elif state == "result":

                if time.time() > message_until:
                    state = "recognize"
                    last_name = None
                    count = 0

            # ---------- Draw on the screen ----------
            if state != "result":
                for d in detections:
                    x1, y1, x2, y2 = map(int, d["box"])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Mirror view like a real mirror
            frame = cv2.flip(frame, 1)

            cv2.putText(
                frame, message, (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )

            cv2.imshow("MASTER - Attendance", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
