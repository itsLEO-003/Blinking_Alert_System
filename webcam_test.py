
import cv2

# Access webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not access webcam.")
    exit()

print("Webcam connected successfully.")
print("Press Q to close the webcam.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to capture video.")
        break

    cv2.imshow("Blinking Alert - Webcam Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
