
import cv2
import mediapipe as mp
import time
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# --------------------------------
# 1. Load Face Landmarker Model
# --------------------------------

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


# --------------------------------
# 2. Define Landmarks
# --------------------------------

LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]

LEFT_CORNERS = [33, 133]
RIGHT_CORNERS = [263, 362]


# --------------------------------
# 3. Calculate Iris Position
# --------------------------------

def get_iris_position(face, iris_indices, corners):

    iris_x = np.mean([face[i].x for i in iris_indices])

    x1 = face[corners[0]].x
    x2 = face[corners[1]].x

    left_corner = min(x1, x2)
    right_corner = max(x1, x2)

    eye_width = right_corner - left_corner

    if eye_width == 0:
        return None

    ratio = (iris_x - left_corner) / eye_width

    return ratio


# --------------------------------
# 4. Start Gaze Detection
# --------------------------------

print("Screen gaze detection started. Press Q to exit.")

last_timestamp = 0

try:

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            print("Camera frame not received.")
            break

        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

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

        if results.face_landmarks:

            face = results.face_landmarks[0]

            left_ratio = get_iris_position(
                face, LEFT_IRIS, LEFT_CORNERS
            )

            right_ratio = get_iris_position(
                face, RIGHT_IRIS, RIGHT_CORNERS
            )

            if left_ratio is not None and right_ratio is not None:

                gaze_ratio = (left_ratio + right_ratio) / 2

                # ------------------------
                # 5. Classify Gaze Direction
                # ------------------------

                if 0.47 <= gaze_ratio <= 0.55:

                    status = "LOOKING AT SCREEN"
                    color = (0, 255, 0)

                else:

                    status = "LOOKING AWAY"
                    color = (0, 0, 255)

                # Display combined ratio
                cv2.putText(
                    frame,
                    f"Gaze Ratio: {gaze_ratio:.3f}",
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                # Display individual ratios
                cv2.putText(
                    frame,
                    f"Left: {left_ratio:.3f}",
                    (30, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Right: {right_ratio:.3f}",
                    (30, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

                # Display gaze status
                cv2.putText(
                    frame,
                    status,
                    (30, 155),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

                # Draw iris centres
                for iris in [LEFT_IRIS, RIGHT_IRIS]:

                    cx = int(
                        np.mean([face[i].x for i in iris]) * w
                    )

                    cy = int(
                        np.mean([face[i].y for i in iris]) * h
                    )

                    cv2.circle(
                        frame,
                        (cx, cy),
                        4,
                        (0, 0, 255),
                        -1
                    )

        else:

            cv2.putText(
                frame,
                "FACE NOT DETECTED",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        cv2.imshow("Screen Gaze Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:

    cap.release()
    detector.close()
    cv2.destroyAllWindows()
