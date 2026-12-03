
import cv2
import json
import subprocess
import gc
import time
from pathlib import Path
from collections import Counter, defaultdict
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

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


# ============================================================
# MEMORY CLEANUP
# ============================================================

def release_yolo_memory(model=None):
    """Release YOLO/PyTorch resources after video processing."""

    print("\n" + "=" * 60)
    print("RELEASING YOLO MEMORY")
    print("=" * 60)

    # Delete this function's local reference.
    # The caller should also clear its own reference when possible.
    try:
        if model is not None:
            del model
            print("YOLO model reference released.")
    except Exception as error:
        print(f"YOLO model release warning: {error}")

    try:
        collected = gc.collect()
        print(f"Garbage collection: {collected} objects collected.")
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
    gc.collect()

    print("YOLO memory cleanup completed.")
    print("=" * 60)


# ============================================================
# VIDEO PROCESSING
# ============================================================

def _compute_confirmed_unique_counts(
    track_hit_counts,
    peak_counts,
    analyzed_frames
):
    """
    Estimate unique object counts from per-track frame hit counts,
    filtering transient single/brief-frame blips while never returning
    fewer than the peak simultaneous objects seen in a single frame.
    """
    if analyzed_frames >= 6:
        min_track_hits = 3
    elif analyzed_frames >= 3:
        min_track_hits = 2
    else:
        min_track_hits = 1

    all_classes = (
        set(track_hit_counts.keys())
        | set(peak_counts.keys())
    )

    confirmed_counts = {}
    for class_name in all_classes:
        confirmed = sum(
            1
            for hits in track_hit_counts[class_name].values()
            if hits >= min_track_hits
        )
        confirmed_counts[class_name] = max(
            confirmed,
            peak_counts.get(class_name, 0)
        )

    return confirmed_counts, min_track_hits


def process_video(
    video_path,
    output_video_path=DEFAULT_OUTPUT_VIDEO,
    output_json_path=DEFAULT_OUTPUT_JSON,
    frame_interval=5,
    confidence=0.25
):
    """
    Detect and track construction-site objects in a video.

    Detection runs every frame_interval frames.

    JSON output includes:
      counts        : Total detection instances across analyzed frames
      unique_counts : Distinct tracker IDs observed for each class
      class_frames  : Analyzed frames containing each class
      peak_counts   : Maximum number of same-class detections in one frame

    Important:
      Unique tracker IDs are estimates, not guaranteed real-world object
      identities. PPE classes are tracked separately from workers.
    """

    video_path = Path(video_path)
    output_video_path = Path(output_video_path)
    output_json_path = Path(output_json_path)

    # --------------------------------------------------------
    # Validate input files
    # --------------------------------------------------------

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

    if frame_interval < 1:
        raise ValueError("frame_interval must be at least 1.")

    print("=" * 60)
    print("CONSTRUCTION VIDEO INSPECTION")
    print("=" * 60)
    print(f"Input video   : {video_path}")
    print(f"YOLO model    : {MODEL_PATH}")
    print(f"Output video  : {output_video_path}")
    print(f"Output JSON   : {output_json_path}")
    print(f"Frame interval: {frame_interval}")
    print(f"Confidence    : {confidence}")
    print(f"Tracker       : BoT-SORT (confirmed tracks)")
    print(f"FFmpeg        : {ffmpeg_path}")

    output_video_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_json_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load YOLO
    # --------------------------------------------------------

    print("\nLoading YOLO model...")
    model = YOLO(str(MODEL_PATH))
    print("YOLO model loaded successfully.")

    # --------------------------------------------------------
    # Open video
    # --------------------------------------------------------

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        release_yolo_memory(model)
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    duration = total_frames / fps if fps > 0 else 0

    print("\nVideo information:")
    print(f"  FPS          : {fps}")
    print(f"  Resolution   : {width} x {height}")
    print(f"  Total frames : {total_frames}")
    print(f"  Duration     : {duration:.2f} seconds")

    # --------------------------------------------------------
    # Prepare temporary video
    # --------------------------------------------------------

    temp_video_path = output_video_path.with_name(
        output_video_path.stem + "_temp.mp4"
    )

    if temp_video_path.exists():
        temp_video_path.unlink()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(temp_video_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        writer.release()
        release_yolo_memory(model)

        raise RuntimeError(
            "Could not create temporary output video."
        )

    # --------------------------------------------------------
    # Detection and tracking statistics
    # --------------------------------------------------------

    detections = []

    # Total detections across all analyzed frames.
    class_counts = Counter()

    # Number of analyzed frames containing each class.
    class_frames = Counter()

    # Maximum simultaneous detections of a class in one frame.
    peak_counts = Counter()

    # Tracker IDs seen for each class.
    # Tracker IDs and per-track frame counts seen for each class.
    unique_track_ids = defaultdict(set)
    track_hit_counts = defaultdict(Counter)

    analyzed_frames = 0
    frame_number = 0

    # --------------------------------------------------------
    # Process video frames
    # --------------------------------------------------------

    print("\nStarting video processing...")

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            # Run inference on selected frames only.
            if frame_number % frame_interval == 0:
                analyzed_frames += 1

                try:
                    # ByteTrack attempts to maintain object IDs
                    # across successive analyzed frames.
                    results = model.track(
                        source=frame,
                        conf=confidence,
                        iou=0.5,
                        persist=True,
                        tracker="botsort.yaml",
                        verbose=False
                    )

                    result = results[0]
                    annotated_frame = result.plot()

                    current_frame_counts = Counter()

                    if result.boxes is not None:
                        for box in result.boxes:
                            cls_id = int(box.cls[0].item())
                            class_name = model.names[cls_id]

                            score = float(box.conf[0].item())

                            x1, y1, x2, y2 = map(
                                int,
                                box.xyxy[0].tolist()
                            )

                            # A detection may not receive a tracker ID.
                            track_id = None

                            if box.id is not None:
                                track_id = int(box.id[0].item())
                                track_hit_counts[class_name][track_id] += 1

                                unique_track_ids[class_name].add(
                                    track_id
                                )

                            detection = {
                                "frame": frame_number,
                                "time_seconds": round(
                                    frame_number / fps,
                                    2
                                ),
                                "class": class_name,
                                "confidence": round(score, 4),
                                "track_id": track_id,
                                "bbox": [
                                    x1,
                                    y1,
                                    x2,
                                    y2
                                ]
                            }

                            detections.append(detection)

                            # Raw frame-level detection total.
                            class_counts[class_name] += 1

                            # Number of objects in this frame.
                            current_frame_counts[class_name] += 1

                    # Count frames containing each class.
                    for class_name in current_frame_counts:
                        class_frames[class_name] += 1

                    # Update peak simultaneous counts.
                    for class_name, count in (
                        current_frame_counts.items()
                    ):
                        if count > peak_counts[class_name]:
                            peak_counts[class_name] = count

                    writer.write(annotated_frame)

                    del results
                    del result
                    del annotated_frame

                except Exception as error:
                    print(
                        f"\nWarning: YOLO/tracking failed on "
                        f"frame {frame_number}: {error}"
                    )

                    # Keep the original frame if inference fails.
                    writer.write(frame)

            else:
                # Preserve every frame in the output video.
                writer.write(frame)

            frame_number += 1

            if frame_number % 25 == 0 and total_frames > 0:
                progress = (frame_number / total_frames) * 100

                print(
                    f"\rProcessing: {progress:.1f}% "
                    f"({frame_number}/{total_frames})",
                    end=""
                )

    finally:
        writer.release()
        cap.release()

    print("\n\nOpenCV processing completed.")

    # --------------------------------------------------------
    # Release YOLO resources before FFmpeg and Qwen
    # --------------------------------------------------------

    release_yolo_memory(model)
    model = None
    gc.collect()

    if not temp_video_path.exists():
        raise RuntimeError("Temporary video was not created.")

    # --------------------------------------------------------
    # Convert video to browser-compatible H.264
    # --------------------------------------------------------

    print("\nConverting video to browser-compatible H.264...")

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

    finally:
        if temp_video_path.exists():
            temp_video_path.unlink()

    print("H.264 conversion completed successfully.")

    # --------------------------------------------------------
    # Prepare result JSON
    # --------------------------------------------------------

    confirmed_unique_counts, min_track_hits = (
        _compute_confirmed_unique_counts(
            track_hit_counts,
            peak_counts,
            analyzed_frames
        )
    )

    raw_unique_counts = {
        class_name: len(track_ids)
        for class_name, track_ids
        in unique_track_ids.items()
    }

    detection_result = {
        "video": {
            "filename": video_path.name,
            "fps": round(fps, 2),
            "width": width,
            "height": height,
            "total_frames": total_frames,
            "duration_seconds": round(duration, 2)
        },

        "processing": {
            "frame_interval": frame_interval,
            "analyzed_frames": analyzed_frames,
            "confidence_threshold": confidence,
            "tracking_enabled": True,
            "tracker": "BoT-SORT",
            "min_track_hits": min_track_hits
        },

        "detections": detections,

        # Total detections across sampled frames.
        "counts": dict(class_counts),

        # Number of distinct tracker IDs seen for each class.
        # These are estimates, not guaranteed real-world identities.
        "unique_counts": {
            class_name: len(track_ids)
            for class_name, track_ids
            in unique_track_ids.items()
        },

        # Analyzed frames containing each class.
        "class_frames": dict(class_frames),

        # Maximum number of same-class objects in one frame.
        "peak_counts": dict(peak_counts),

        "total_detection_events": len(detections),

        "output_video": str(output_video_path)
    }

    # --------------------------------------------------------
    # Save JSON
    # --------------------------------------------------------

    detection_result["unique_counts"] = confirmed_unique_counts
    detection_result["raw_unique_counts"] = raw_unique_counts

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

    # --------------------------------------------------------
    # Final statistics
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("VIDEO PROCESSING COMPLETED")
    print("=" * 60)
    print(f"Duration         : {duration:.2f} seconds")
    print(f"Total frames     : {total_frames}")
    print(f"Analyzed frames  : {analyzed_frames}")
    print(f"Detection events : {len(detections)}")

    print("\nClass statistics:")

    for class_name in sorted(class_counts):
        print(f"\n  {class_name}")
        print(f"    Frame detections : {class_counts[class_name]}")
        print(f"    Frames present   : {class_frames[class_name]}")
        print(f"    Peak per frame   : {peak_counts[class_name]}")
        print(
            f"    Unique track IDs : "
            f"{confirmed_unique_counts.get(class_name, 0)} (raw IDs: {len(unique_track_ids[class_name])})"
        )

    print(f"\nOutput video: {output_video_path}")
    print(f"Output JSON : {output_json_path}")
    print("=" * 60)

    return detection_result


# ============================================================
# DIRECT EXECUTION
# ============================================================

if __name__ == "__main__":
    print("video_inspection.py loaded successfully.")
    print(
        "Use process_video() from app.py "
        "to process an uploaded video."
    )