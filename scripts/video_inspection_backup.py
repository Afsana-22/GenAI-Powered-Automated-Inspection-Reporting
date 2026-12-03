import cv2
import json
import subprocess
import gc
import time
from pathlib import Path
from collections import Counter
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "detect"
    / "outputs"
    / "construction_yolo"
    / "weights"
    / "best.pt"
)

DEFAULT_OUTPUT_VIDEO = (
    BASE_DIR
    / "results"
    / "videos"
    / "annotated_video.mp4"
)

DEFAULT_OUTPUT_JSON = (
    BASE_DIR
    / "results"
    / "video_detection_result.json"
)

FFMPEG_PATH = (
    r"C:\Users\afsan\AppData\Local\Microsoft\WinGet\Packages"
    r"\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe"
    r"\ffmpeg-9.0.2-full_build\bin\ffmpeg.exe"
)

def release_yolo_memory(model=None):
    """
    Explicitly release YOLO / PyTorch memory after video
    processing so that Ollama/Qwen can use system resources.
    """

    print("\n" + "=" * 60)
    print("RELEASING YOLO MEMORY")
    print("=" * 60)

    try:
        if model is not None:
            del model
            print("YOLO model reference released.")
    except Exception as error:
        print(f"YOLO model release warning: {error}")

    try:
        collected = gc.collect()
        print(
            f"Python garbage collection completed: "
            f"{collected} objects collected."
        )
    except Exception as error:
        print(f"Garbage collection warning: {error}")

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

            print("Unused CUDA memory released.")
        else:
            print("CUDA is not available.")

    except Exception as error:
        print(f"CUDA memory cleanup warning: {error}")

    time.sleep(2)

    try:
        gc.collect()
    except Exception:
        pass

    print("YOLO memory cleanup completed.")
    print("=" * 60)

def process_video(
    video_path,
    output_video_path=DEFAULT_OUTPUT_VIDEO,
    output_json_path=DEFAULT_OUTPUT_JSON,
    frame_interval=5,
    confidence=0.25
):
    """
    Process a construction inspection video using YOLO.

    YOLO detection is performed every 'frame_interval' frames.

    OpenCV first creates a temporary MP4 file.
    FFmpeg then converts it to browser-compatible H.264 MP4.

    Returns:
        dict: Video detection results and statistics.
    """

    video_path = Path(video_path)
    output_video_path = Path(output_video_path)
    output_json_path = Path(output_json_path)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found at: {MODEL_PATH}"
        )

    if not video_path.exists():
        raise FileNotFoundError(
            f"Input video not found at: {video_path}"
        )

    ffmpeg_path = Path(FFMPEG_PATH)

    if not ffmpeg_path.exists():
        raise RuntimeError(
            f"FFmpeg was not found at:\n{FFMPEG_PATH}"
        )

    print("=" * 60)
    print("CONSTRUCTION VIDEO INSPECTION")
    print("=" * 60)

    print(f"Input video   : {video_path}")
    print(f"YOLO model    : {MODEL_PATH}")
    print(f"Output video  : {output_video_path}")
    print(f"Output JSON   : {output_json_path}")
    print(f"Frame interval: {frame_interval}")
    print(f"Confidence    : {confidence}")
    print(f"FFmpeg        : {ffmpeg_path}")

    output_video_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_json_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nLoading YOLO model...")

    model = YOLO(str(MODEL_PATH))

    print("YOLO model loaded successfully.")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        release_yolo_memory(model)

        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25.0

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
    print(f"  FPS          : {fps}")
    print(f"  Resolution   : {width} x {height}")
    print(f"  Total frames : {total_frames}")
    print(f"  Duration     : {duration:.2f} seconds")

    temp_video_path = output_video_path.with_name(
        output_video_path.stem + "_temp.mp4"
    )

    if temp_video_path.exists():
        temp_video_path.unlink()

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        str(temp_video_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        release_yolo_memory(model)

        raise RuntimeError(
            "Could not create temporary output video."
        )

    detections = []

    class_counts = Counter()

    class_frames = Counter()

    peak_counts = Counter()

    analyzed_frames = 0
    frame_number = 0

    print("\nStarting video processing...")

    while True:

        success, frame = cap.read()

        if not success:
            break

        if frame_number % frame_interval == 0:

            analyzed_frames += 1

            try:

                results = model.predict(
                    source=frame,
                    conf=confidence,
                    verbose=False
                )

                result = results[0]

                annotated_frame = result.plot()

                current_frame_counts = Counter()

                if result.boxes is not None:

                    for box in result.boxes:

                        cls_id = int(
                            box.cls[0].item()
                        )

                        class_name = model.names[
                            cls_id
                        ]

                        score = float(
                            box.conf[0].item()
                        )

                        x1, y1, x2, y2 = map(
                            int,
                            box.xyxy[0].tolist()
                        )

                        detection = {
                            "frame": frame_number,
                            "time_seconds": round(
                                frame_number / fps,
                                2
                            ),
                            "class": class_name,
                            "confidence": round(
                                score,
                                4
                            ),
                            "bbox": [
                                x1,
                                y1,
                                x2,
                                y2
                            ]
                        }

                        detections.append(
                            detection
                        )

                        class_counts[
                            class_name
                        ] += 1

                        current_frame_counts[
                            class_name
                        ] += 1

                for class_name in current_frame_counts:

                    class_frames[
                        class_name
                    ] += 1

                for class_name, count in (
                    current_frame_counts.items()
                ):

                    if count > peak_counts[class_name]:

                        peak_counts[
                            class_name
                        ] = count

                writer.write(
                    annotated_frame
                )

                del results
                del result
                del annotated_frame

            except Exception as error:

                print(
                    f"\nWarning: YOLO failed on "
                    f"frame {frame_number}: {error}"
                )

                writer.write(frame)

        else:

            writer.write(frame)

        frame_number += 1

        if frame_number % 25 == 0:

            if total_frames > 0:

                progress = (
                    frame_number / total_frames
                ) * 100

                print(
                    f"\rProcessing: "
                    f"{progress:.1f}% "
                    f"({frame_number}/{total_frames})",
                    end=""
                )

    print()

    writer.release()
    cap.release()

    print("\nOpenCV processing completed.")

    release_yolo_memory(model)

    model = None

    if not temp_video_path.exists():

        raise RuntimeError(
            "Temporary video was not created."
        )

    print(
        "\nConverting video to browser-compatible H.264..."
    )

    ffmpeg_command = [
        str(ffmpeg_path),
        "-y",
        "-i",
        str(temp_video_path),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_video_path)
    ]

    print("\nRunning FFmpeg...")

    try:

        subprocess.run(
            ffmpeg_command,
            check=True
        )

    except subprocess.CalledProcessError as error:

        if temp_video_path.exists():
            temp_video_path.unlink()

        raise RuntimeError(
            f"FFmpeg conversion failed: {error}"
        )

    if temp_video_path.exists():
        temp_video_path.unlink()

    print(
        "\nH.264 conversion completed successfully."
    )

    detection_result = {

        "video": {
            "filename": video_path.name,

            "fps": round(
                fps,
                2
            ),

            "width": width,

            "height": height,

            "total_frames": total_frames,

            "duration_seconds": round(
                duration,
                2
            )
        },

        "processing": {

            "frame_interval": frame_interval,

            "analyzed_frames": analyzed_frames,

            "confidence_threshold": confidence
        },

        "detections": detections,

        "counts": dict(
            class_counts
        ),

        "class_frames": dict(
            class_frames
        ),

        "peak_counts": dict(
            peak_counts
        ),

        "total_detection_events": len(
            detections
        ),

        "output_video": str(
            output_video_path
        )
    }

    with open(
        output_json_path,
        "w",
        encoding="utf-8"
    ) as json_file:

        json.dump(
            detection_result,
            json_file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("VIDEO PROCESSING COMPLETED")
    print("=" * 60)

    print(
        f"Duration         : {duration:.2f} seconds"
    )

    print(
        f"Total frames     : {total_frames}"
    )

    print(
        f"Analyzed frames  : {analyzed_frames}"
    )

    print(
        f"Detection events : {len(detections)}"
    )

    print("\nDetected classes:")

    for class_name, count in class_counts.items():

        print(
            f"  {class_name}: "
            f"{count} detections, "
            f"{class_frames[class_name]} frames"
        )

    print(
        f"\nOutput video: "
        f"{output_video_path}"
    )

    print(
        f"Output JSON : "
        f"{output_json_path}"
    )

    print("=" * 60)

    return detection_result

if __name__ == "__main__":

    print(
        "video_inspection.py loaded successfully."
    )

    print(
        "Use process_video() from app.py "
        "to process an uploaded video."
    )