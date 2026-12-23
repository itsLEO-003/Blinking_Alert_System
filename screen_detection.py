
# Add this after calculating gaze_ratio

if 0.47 <= gaze_ratio <= 0.55:
    status = "LOOKING AT SCREEN"
    color = (0, 255, 0)
else:
    status = "LOOKING AWAY"
    color = (0, 0, 255)

cv2.putText(
    frame,
    status,
    (30, 150),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    color,
    2
)
