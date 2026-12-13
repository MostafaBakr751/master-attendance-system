
import cv2

# Open the default camera
cap = cv2.VideoCapture(0)

# Check if the camera is working
if not cap.isOpened():
    print("Error: Camera not found")
    exit()

print("Camera started successfully")
print("Press Q to exit")

while True:

    # Read a frame from the camera
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame")
        break

    # Display the camera feed
    cv2.imshow("MASTER - Camera Test", frame)

    # Exit when Q is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
