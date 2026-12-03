import cv2
from ultralytics import YOLO


MODEL_PATH = "models/best.pt"


print("Loading YOLO model...")

model = YOLO(MODEL_PATH)

print("YOLO model loaded.")
print("Opening webcam...")
print("Press Q to quit.")


camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Could not open webcam.")
    exit()


frame_count = 0


while True:

    success, frame = camera.read()

    if not success:
        print("ERROR: Could not read frame.")
        break

    frame_count += 1

    # Run YOLO every 3rd frame
    if frame_count % 3 == 0:

        results = model.predict(
            source=frame,
            imgsz=640,
            conf=0.25,
            device=0,
            verbose=False
        )

        frame = results[0].plot()

    cv2.imshow(
        "ConstructIQ - Live Construction Inspection",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


camera.release()
cv2.destroyAllWindows()