from ultralytics import YOLO
from collections import Counter
from pathlib import Path
import cv2


class ConstructionDetector:

    def __init__(
        self,
        model_path="models/best.pt",
        confidence=0.25
    ):
        self.model_path = model_path
        self.confidence = confidence

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"YOLO model not found: {model_path}"
            )

        self.model = YOLO(model_path)

    def detect(self, image_path):

        results = self.model.predict(
            source=image_path,
            conf=self.confidence,
            imgsz=640,
            device=0,
            verbose=False
        )

        result = results[0]

        # -----------------------------------------
        # SAVE YOLO ANNOTATED IMAGE
        # -----------------------------------------

        annotated_image = result.plot()

        output_path = Path(
            "results/annotated_inspection_image.jpg"
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        cv2.imwrite(
            str(output_path),
            annotated_image
        )

        # -----------------------------------------
        # DETECTIONS
        # -----------------------------------------

        detections = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                xyxy = box.xyxy[0].tolist()

                class_name = self.model.names[class_id]

                detections.append({
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(
                        confidence,
                        3
                    ),
                    "bbox": [
                        round(float(x), 2)
                        for x in xyxy
                    ]
                })

        # -----------------------------------------
        # COUNTS
        # -----------------------------------------

        counts = Counter(
            detection["class_name"]
            for detection in detections
        )

        # -----------------------------------------
        # FINAL RESULT
        # -----------------------------------------

        return {
            "image": str(image_path),
            "annotated_image": str(
                output_path
            ),
            "total_objects": len(detections),
            "counts": dict(counts),
            "detections": detections
        }