import cv2
import mediapipe as mp
import time
import numpy as np
import winsound
import threading
import csv
import os
from datetime import datetime

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. LOAD FACE LANDMARKER
# ==========================================

base_options = python.BaseOptions(
    model_asset_path="face_landmarker.task"
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)

detector = vision.FaceLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)


# ==========================================
# 2. LANDMARK INDICES
# ==========================================

LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]

LEFT_CORNERS = [33, 133]
RIGHT_CORNERS = [263, 362]

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


# ==========================================
# 3. SETTINGS
# ==========================================

SCREEN_MIN = 0.47
SCREEN_MAX = 0.55

ALERT_TIME = 20

BLINK_THRESHOLD = 0.20
MIN_BLINK_DURATION = 0.05
MAX_BLINK_DURATION = 1.0

BLINK_INTERVAL = 20
MIN_BLINKS_20S = 4

LONG_INTERVAL = 120
MIN_BLINKS_2MIN = 24

EYE_REST_SECONDS = 3.0
# Slightly more tolerant threshold for a deliberate, sustained eye closure.
PAUSE_EYE_CLOSED_THRESHOLD = 0.25


# ==========================================
# 4. CSV FILE SETUP
# ==========================================

folder_path = os.path.dirname(
    os.path.abspath(__file__)
)

csv_path = os.path.join(
    folder_path,
    "blink_records.csv"
)

file_exists = os.path.exists(csv_path)

csv_file = open(
    csv_path,
    "a",
    newline="",
    encoding="utf-8"
)

csv_writer = csv.writer(csv_file)

if not file_exists or os.path.getsize(csv_path) == 0:

    csv_writer.writerow([
        "Record Type",
        "Interval Start",
        "Interval End",
        "Blink Count",
        "Minimum Required",
        "Status"
    ])

    csv_file.flush()


# ==========================================
# 5. IRIS POSITION
# ==========================================

def get_iris_position(face, iris_indices, corners):

    iris_x = np.mean(
        [face[i].x for i in iris_indices]
    )

    x1 = face[corners[0]].x
    x2 = face[corners[1]].x

    left_corner = min(x1, x2)
    right_corner = max(x1, x2)

    eye_width = right_corner - left_corner

    if eye_width == 0:
        return None

    return (iris_x - left_corner) / eye_width


# ==========================================
# 6. EYE ASPECT RATIO
# ==========================================

def calculate_ear(face, eye):

    p1 = face[eye[0]]
    p2 = face[eye[1]]
    p3 = face[eye[2]]
    p4 = face[eye[3]]
    p5 = face[eye[4]]
    p6 = face[eye[5]]

    def distance(a, b):

        return np.sqrt(
            (a.x - b.x) ** 2 +
            (a.y - b.y) ** 2
        )

    vertical_1 = distance(p2, p6)
    vertical_2 = distance(p3, p5)
    horizontal = distance(p1, p4)

    if horizontal == 0:
        return None

    return (
        vertical_1 + vertical_2
    ) / (2 * horizontal)


# ==========================================
# 7. SOUND ALERT
# ==========================================

def trigger_sound():

    threading.Thread(
        target=lambda: winsound.Beep(1000, 700),
        daemon=True
    ).start()


# ==========================================
# 8. TIMER VARIABLES
# ==========================================

start_time = None
staring_duration = 0
alert_triggered = False

last_timestamp = 0


# ==========================================
# 9. BLINK VARIABLES
# ==========================================

eyes_closed = False
eye_close_start = None

blink_count_20s = 0
blink_count_2min = 0


# ==========================================
# 10. MONITORING TIMERS
# ==========================================

program_start = time.monotonic()

next_20s_check = program_start + BLINK_INTERVAL
next_2min_check = program_start + LONG_INTERVAL

interval_20s_start = datetime.now()
interval_2min_start = datetime.now()


# ==========================================
# 11. PAUSE VARIABLES
# ==========================================

system_paused = False
pause_eye_close_start = None

last_20s_result = "WAITING"
last_2min_result = "WAITING"


# ==========================================
# 12. RESET AFTER EYE REST
# ==========================================

def resume_monitoring():

    global system_paused
    global pause_eye_close_start

    global blink_count_20s
    global blink_count_2min

    global next_20s_check
    global next_2min_check

    global interval_20s_start
    global interval_2min_start

    global start_time
    global staring_duration
    global alert_triggered

    global eyes_closed
    global eye_close_start

    global last_20s_result
    global last_2min_result

    current_time = time.monotonic()

    blink_count_20s = 0
    blink_count_2min = 0

    next_20s_check = current_time + BLINK_INTERVAL
    next_2min_check = current_time + LONG_INTERVAL

    interval_20s_start = datetime.now()
    interval_2min_start = datetime.now()

    start_time = None
    staring_duration = 0
    alert_triggered = False

    eyes_closed = False
    eye_close_start = None

    last_20s_result = "WAITING"
    last_2min_result = "WAITING"

    pause_eye_close_start = None
    system_paused = False

    print("\n================================")
    print("EYE REST COMPLETED")
    print("MONITORING RESUMED")
    print("================================\n")


# ==========================================
# 13. START SYSTEM
# ==========================================

print("\n====================================")
print("BLINKING ALERT SYSTEM STARTED")
print("====================================")
print("Minimum: 4 blinks / 20 seconds")
print("Minimum: 24 blinks / 2 minutes")
print("Mandatory eye rest: 3 continuous seconds")
print("Press Q to exit.")
print("====================================")


# ==========================================
# 14. MAIN DETECTION LOOP
# ==========================================

try:

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = max(
            time.monotonic_ns() // 1_000_000,
            last_timestamp + 1
        )

        last_timestamp = timestamp

        results = detector.detect_for_video(
            mp_image,
            timestamp
        )

        current_time = time.monotonic()

        face_detected = bool(results.face_landmarks)

        eyes_are_closed = None
        pause_eyes_are_closed = False
        average_ear = None

        if face_detected:

            face = results.face_landmarks[0]

            left_ear = calculate_ear(face, LEFT_EYE)
            right_ear = calculate_ear(face, RIGHT_EYE)

            if left_ear is not None and right_ear is not None:

                average_ear = (left_ear + right_ear) / 2

                # Convert NumPy's boolean result to a regular Python bool.
                # This makes the pause-mode identity check reliable.
                eyes_are_closed = bool(average_ear < BLINK_THRESHOLD)
                pause_eyes_are_closed = bool(
                    average_ear < PAUSE_EYE_CLOSED_THRESHOLD
                )


        # ==================================
        # 15. PAUSED MODE
        # ==================================

        if system_paused:

            # Use a dedicated, slightly more tolerant threshold while paused.
            # The pause timer only runs while a face is detected and the eyes
            # remain continuously closed. Any interruption resets the timer.
            if face_detected and pause_eyes_are_closed:

                if pause_eye_close_start is None:
                    pause_eye_close_start = current_time
                    print("Eye closure detected. Starting 3-second rest timer.")

                closed_duration = current_time - pause_eye_close_start

                if closed_duration >= EYE_REST_SECONDS:
                    print("3-second eye rest completed. Restarting monitoring...")
                    resume_monitoring()
                    # Skip the remainder of this paused frame. Normal monitoring
                    # begins on the next camera frame with fresh counters/timers.
                    cv2.imshow("Blinking Alert System", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                    continue

            else:
                if pause_eye_close_start is not None:
                    print("Eye rest interrupted. Timer reset.")
                pause_eye_close_start = None
                closed_duration = 0.0

            if pause_eye_close_start is not None:
                closed_duration = current_time - pause_eye_close_start
            else:
                closed_duration = 0.0

            cv2.putText(
                frame, "SYSTEM PAUSED", (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3
            )
            cv2.putText(
                frame, "MANDATORY EYE REST", (30, 135),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
            )
            cv2.putText(
                frame, "CLOSE BOTH EYES FOR 3 CONTINUOUS SECONDS", (30, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
            )

            if not face_detected:
                pause_message = "FACE NOT DETECTED - TIMER RESET"
            elif not pause_eyes_are_closed:
                pause_message = "EYES OPEN - CLOSE BOTH EYES"
            else:
                pause_message = "KEEP EYES CLOSED"

            cv2.putText(
                frame, pause_message, (30, 250),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2
            )
            cv2.putText(
                frame, f"EYE REST: {closed_duration:.1f} / 3.0 SEC",
                (30, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 0) if closed_duration > 0 else (255, 255, 255), 2
            )


        # ==================================
        # 16. NORMAL MONITORING
        # ==================================

        else:

            # ------------------------------
            # 20-SECOND BLINK CHECK
            # ------------------------------

            while current_time >= next_20s_check:

                interval_end = datetime.now()

                if blink_count_20s >= MIN_BLINKS_20S:

                    last_20s_result = "NORMAL"

                else:

                    last_20s_result = "LOW BLINK RATE"

                    trigger_sound()

                csv_writer.writerow([
                    "20-second",
                    interval_20s_start.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    interval_end.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    blink_count_20s,
                    MIN_BLINKS_20S,
                    last_20s_result
                ])

                csv_file.flush()

                print(
                    f"20s: {blink_count_20s} blinks | "
                    f"{last_20s_result}"
                )

                blink_count_20s = 0

                interval_20s_start = interval_end

                next_20s_check += BLINK_INTERVAL


            # ------------------------------
            # TWO-MINUTE BLINK CHECK
            # ------------------------------

            while current_time >= next_2min_check:

                interval_end = datetime.now()

                if blink_count_2min >= MIN_BLINKS_2MIN:

                    last_2min_result = "NORMAL"

                else:

                    last_2min_result = "LOW BLINK RATE"

                csv_writer.writerow([
                    "2-minute",
                    interval_2min_start.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    interval_end.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    blink_count_2min,
                    MIN_BLINKS_2MIN,
                    last_2min_result
                ])

                csv_file.flush()

                print(
                    f"2min: {blink_count_2min} blinks | "
                    f"{last_2min_result}"
                )

                # Mandatory pause after every 2 minutes

                system_paused = True
                pause_eye_close_start = None
                eyes_closed = False
                eye_close_start = None

                trigger_sound()

                print("MANDATORY EYE REST STARTED.")

                break


            # ------------------------------
            # BLINK DETECTION
            # ------------------------------

            if not system_paused and eyes_are_closed is not None:

                blinking = eyes_are_closed

                if blinking:

                    if not eyes_closed:

                        eyes_closed = True
                        eye_close_start = current_time

                    if start_time is not None:

                        staring_duration = (
                            current_time - start_time
                        )

                    status = "BLINKING"
                    status_color = (255, 255, 0)

                else:

                    if eyes_closed:

                        blink_duration = (
                            current_time - eye_close_start
                        )

                        if (
                            MIN_BLINK_DURATION
                            <= blink_duration
                            <= MAX_BLINK_DURATION
                        ):

                            blink_count_20s += 1
                            blink_count_2min += 1

                        eyes_closed = False
                        eye_close_start = None


                    # ----------------------
                    # GAZE DETECTION
                    # ----------------------

                    left_ratio = get_iris_position(
                        face,
                        LEFT_IRIS,
                        LEFT_CORNERS
                    )

                    right_ratio = get_iris_position(
                        face,
                        RIGHT_IRIS,
                        RIGHT_CORNERS
                    )

                    if (
                        left_ratio is not None
                        and right_ratio is not None
                    ):

                        gaze_ratio = (
                            left_ratio + right_ratio
                        ) / 2

                        looking_at_screen = (
                            SCREEN_MIN
                            <= gaze_ratio
                            <= SCREEN_MAX
                        )

                        if looking_at_screen:

                            if start_time is None:

                                start_time = current_time

                            staring_duration = (
                                current_time - start_time
                            )

                            status = "LOOKING AT SCREEN"
                            status_color = (0, 255, 0)

                        else:

                            start_time = None
                            staring_duration = 0
                            alert_triggered = False

                            status = "LOOKING AWAY"
                            status_color = (0, 0, 255)

                    else:

                        status = "EYES NOT TRACKED"
                        status_color = (0, 165, 255)


                # ------------------------------
                # STARING ALERT
                # ------------------------------

                if (
                    staring_duration >= ALERT_TIME
                    and not alert_triggered
                ):

                    alert_triggered = True

                    trigger_sound()


            # ==================================
            # 17. DISPLAY INFORMATION
            # ==================================

            if system_paused:

                cv2.putText(
                    frame,
                    "SYSTEM PAUSED",
                    (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    3
                )

                cv2.putText(
                    frame,
                    "MANDATORY EYE REST",
                    (30, 135),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "CLOSE EYES FOR 3 CONTINUOUS SECONDS",
                    (30, 200),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

            else:

                if face_detected:

                    cv2.putText(
                        frame,
                        status if 'status' in locals()
                        else "MONITORING",
                        (30, 45),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        status_color if 'status_color' in locals()
                        else (255, 255, 255),
                        2
                    )

                else:

                    cv2.putText(
                        frame,
                        "FACE NOT DETECTED",
                        (30, 45),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

                    start_time = None
                    staring_duration = 0
                    alert_triggered = False

                    eyes_closed = False
                    eye_close_start = None


                # 20-second blink counter

                cv2.putText(
                    frame,
                    f"BLINKS (20 SEC): {blink_count_20s}/4",
                    (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0)
                    if blink_count_20s >= MIN_BLINKS_20S
                    else (255, 255, 255),
                    2
                )


                # 2-minute blink counter

                cv2.putText(
                    frame,
                    f"BLINKS (2 MIN): {blink_count_2min}/24",
                    (30, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0)
                    if blink_count_2min >= MIN_BLINKS_2MIN
                    else (255, 255, 255),
                    2
                )


                # Visible countdown to next 2-minute check

                remaining_time = max(
                    0,
                    next_2min_check - time.monotonic()
                )

                minutes = int(remaining_time // 60)
                seconds = int(remaining_time % 60)

                cv2.putText(
                    frame,
                    f"NEXT CHECK: {minutes:02d}:{seconds:02d}",
                    (30, 190),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )


                # 20-second warning

                if last_20s_result == "LOW BLINK RATE":

                    cv2.putText(
                        frame,
                        "WARNING: BLINK MORE!",
                        (30, 245),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )


                # Staring warning

                if alert_triggered:

                    cv2.putText(
                        frame,
                        "WARNING: TAKE A BREAK!",
                        (30, 290),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )


        # ==================================
        # 18. DISPLAY CAMERA
        # ==================================

        cv2.imshow(
            "Blinking Alert System",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


# ==========================================
# 19. CLEANUP
# ==========================================

finally:

    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    csv_file.close()

    print("\n====================================")
    print("BLINKING ALERT SYSTEM STOPPED")
    print("====================================")
    print("Records saved at:")
    print(csv_path)
    print("====================================")
