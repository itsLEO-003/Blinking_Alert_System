
import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Load Face Landmarker model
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

# Eye landmark indices
LEFT_EYE = [
    33, 133, 160, 159, 158, 157, 173,
    144, 145, 153, 154, 155
]

RIGHT_EYE = [
    362, 263, 387, 386, 385, 384, 398,
    373, 374, 380, 381, 382
]

print("Eye detection started. Press Q to exit.")

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    h, w, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp = time.monotonic_ns() // 1_000_000

    results = detector.detect_for_video(
        mp_image,
        timestamp
    )

    if results.face_landmarks:

        for face in results.face_landmarks:
            
            for eye_name, eye_points in [
                ("Left Eye", LEFT_EYE),
                ("Right Eye", RIGHT_EYE)
            ]:

                for idx in eye_points:

                    landmark = face[idx]

                    x = int(landmark.x * w)
                    y = int(landmark.y * h)

                    cv2.circle(
                        frame,
                        (x, y),
                        3,
                        (0, 255, 0),
                        -1
                    )

                first = face[eye_points[0]]

                cv2.putText(
                    frame,
                    eye_name,
                    (int(first.x * w), int(first.y * h) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1
                )

    cv2.imshow("Eye Landmark Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
detector.close()
cv2.destroyAllWindows()
