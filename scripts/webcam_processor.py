import cv2
from ultralytics import YOLO


MODEL_PATH = "models/best.pt"


class WebcamProcessor:

    def __init__(self):
        print("Loading YOLO model...")
        self.model = YOLO(MODEL_PATH)
        print("YOLO model loaded successfully.")

    def generate_frames(self):

        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            print("ERROR: Could not open webcam.")
            return

        frame_count = 0

        while True:

            success, frame = camera.read()

            if not success:
                print("ERROR: Could not read webcam frame.")
                break

            frame_count += 1

            # Process every 3rd frame to reduce GPU load
            if frame_count % 3 == 0:

                results = self.model.predict(
                    source=frame,
                    imgsz=640,
                    conf=0.25,
                    device=0,
                    verbose=False
                )

                annotated_frame = results[0].plot()

            else:
                annotated_frame = frame

            # Encode frame as JPEG
            success, buffer = cv2.imencode(
                ".jpg",
                annotated_frame
            )

            if not success:
                continue

            frame_bytes = buffer.tobytes()

            # Send frame to Flask
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + frame_bytes
                + b"\r\n"
            )

        camera.release()