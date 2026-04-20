import cv2
from ultralytics import YOLO
import time

# Load the YOLO model
model = YOLO('D:\\my_project\\helmet_detection\\yolo26n.onnx')  # Adjust path if necessary

# Open the camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

fps_list = []
start_time = time.time()
frame_count = 0

print("Starting real-time detection. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Perform prediction
    results = model.predict(source=frame, imgsz=640, conf=0.25, iou=0.45, device='cpu', verbose=False)

    # Draw results on the frame
    annotated_frame = results[0].plot()

    # Display the frame
    cv2.imshow('YOLO Real-time Detection', annotated_frame)

    # Calculate FPS
    frame_count += 1
    elapsed_time = time.time() - start_time
    if elapsed_time >= 1.0:  # Update FPS every second
        fps = frame_count / elapsed_time
        fps_list.append(fps)
        print(f"Current FPS: {fps:.2f}")
        start_time = time.time()
        frame_count = 0

    # Break on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

# Calculate and print average FPS as stable frame rate
if fps_list:
    avg_fps = sum(fps_list) / len(fps_list)
    print(f"\nStable Frame Rate (Average FPS): {avg_fps:.2f}")
else:
    print("No FPS data collected.")