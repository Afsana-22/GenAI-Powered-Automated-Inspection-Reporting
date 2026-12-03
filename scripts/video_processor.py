import cv2
import json
from pathlib import Path
from collections import Counter

from ultralytics import YOLO


MODEL_PATH = "models/best.pt"


class VideoProcessor:

    def __init__(
        self,
        model_path=MODEL_PATH,
        frame_skip=5,
        confidence=0.25
    ):

        print("Loading YOLO model...")

        self.model = YOLO(model_path)

        self.frame_skip = frame_skip
        self.confidence = confidence

        print("YOLO model loaded successfully.")

    def process_video(
        self,
        video_path,
        output_video_path,
        detection_json_path,
        key_frame_path
    ):

        video_path = str(video_path)

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open video: {video_path}"
            )

        # -----------------------------------------
        # Video information
        # -----------------------------------------

        fps = cap.get(cv2.CAP_PROP_FPS)

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        duration = (
            total_frames / fps
            if fps > 0
            else 0
        )

        print("\nVideo information:")
        print(f"FPS: {fps}")
        print(f"Resolution: {width} x {height}")
        print(f"Total frames: {total_frames}")
        print(f"Duration: {duration:.2f} seconds")

        # -----------------------------------------
        # Output video
        # -----------------------------------------

        fourcc = cv2.VideoWriter_fourcc(
            *"mp4v"
        )

        writer = cv2.VideoWriter(
            str(output_video_path),
            fourcc,
            fps if fps > 0 else 25,
            (width, height)
        )

        # -----------------------------------------
        # Detection storage
        # -----------------------------------------

        all_detections = []

        class_counter = Counter()

        frame_number = 0
        processed_frames = 0

        best_frame = None
        best_detection_count = 0

        # -----------------------------------------
        # Process video
        # -----------------------------------------

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame_number += 1

            annotated_frame = frame.copy()

            # Process only selected frames
            if frame_number % self.frame_skip == 0:

                processed_frames += 1

                results = self.model.predict(
                    source=frame,
                    imgsz=640,
                    conf=self.confidence,
                    device=0,
                    verbose=False
                )

                result = results[0]

                frame_detection_count = 0

                # ---------------------------------
                # Extract detections
                # ---------------------------------

                if result.boxes is not None:

                    for box in result.boxes:

                        class_id = int(
                            box.cls[0].item()
                        )

                        confidence = float(
                            box.conf[0].item()
                        )

                        class_name = (
                            self.model.names[class_id]
                        )

                        coordinates = (
                            box.xyxy[0]
                            .cpu()
                            .numpy()
                            .tolist()
                        )

                        detection = {
                            "frame": frame_number,
                            "class": class_name,
                            "confidence": round(
                                confidence,
                                4
                            ),
                            "bbox": [
                                round(x, 2)
                                for x in coordinates
                            ]
                        }

                        all_detections.append(
                            detection
                        )

                        class_counter[class_name] += 1

                        frame_detection_count += 1

                # ---------------------------------
                # Annotate frame
                # ---------------------------------

                annotated_frame = result.plot()

                # ---------------------------------
                # Select representative frame
                # ---------------------------------

                if (
                    frame_detection_count
                    > best_detection_count
                ):

                    best_detection_count = (
                        frame_detection_count
                    )

                    best_frame = (
                        annotated_frame.copy()
                    )

            # Write frame to output video
            writer.write(annotated_frame)

        cap.release()
        writer.release()

        # -----------------------------------------
        # Save representative frame
        # -----------------------------------------

        if best_frame is not None:

            cv2.imwrite(
                str(key_frame_path),
                best_frame
            )

        # -----------------------------------------
        # Convert detection counts
        # -----------------------------------------

        counts = dict(class_counter)

        # Important:
        # Counts here represent detections across
        # processed video frames, NOT unique objects.
        #
        # We therefore also provide maximum count
        # observed in a single frame.

        max_frame_counts = {}

        frame_class_counts = {}

        for detection in all_detections:

            frame = detection["frame"]
            class_name = detection["class"]

            if frame not in frame_class_counts:
                frame_class_counts[frame] = Counter()

            frame_class_counts[frame][
                class_name
            ] += 1

        for frame_counter in frame_class_counts.values():

            for class_name, count in frame_counter.items():

                max_frame_counts[class_name] = max(
                    max_frame_counts.get(
                        class_name,
                        0
                    ),
                    count
                )

        # -----------------------------------------
        # Final detection result
        # -----------------------------------------

        detection_result = {

            "source_type": "video",

            "source": str(video_path),

            "video_info": {
                "fps": fps,
                "width": width,
                "height": height,
                "total_frames": total_frames,
                "duration_seconds": round(
                    duration,
                    2
                ),
                "processed_frames":
                    processed_frames,
                "frame_skip":
                    self.frame_skip
            },

            "counts_across_processed_frames":
                counts,

            "maximum_objects_in_single_frame":
                max_frame_counts,

            "detections":
                all_detections
        }

        # -----------------------------------------
        # Save JSON
        # -----------------------------------------

        with open(
            detection_json_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                detection_result,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\nVideo processing completed.")

        print(
            f"Processed frames: {processed_frames}"
        )

        print(
            f"Total detections: "
            f"{len(all_detections)}"
        )

        print(
            f"Annotated video: "
            f"{output_video_path}"
        )

        print(
            f"Detection JSON: "
            f"{detection_json_path}"
        )

        return detection_result