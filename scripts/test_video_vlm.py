import json
import cv2
from pathlib import Path

from scripts.vlm_analyzer import analyze_construction_image


# ---------------------------------------------------------
# FILE PATHS
# ---------------------------------------------------------

VIDEO_PATH = "uploads/videos/test_video.mp4"

EVENTS_PATH = "results/video_events.json"

DETECTION_PATH = "results/video_detection_result.json"

FRAME_PATH = "results/videos/video_representative_frame.jpg"

OUTPUT_PATH = "results/video_vlm_result.json"


# ---------------------------------------------------------
# CREATE OUTPUT DIRECTORY
# ---------------------------------------------------------

Path("results/videos").mkdir(
    parents=True,
    exist_ok=True
)


# ---------------------------------------------------------
# STEP 1 - LOAD VIDEO
# ---------------------------------------------------------

print("=" * 60)
print("STEP 3 - QWEN2.5-VL VIDEO ANALYSIS")
print("=" * 60)

print()
print("Opening video...")

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():

    raise RuntimeError(
        f"Could not open video: {VIDEO_PATH}"
    )


total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

fps = cap.get(
    cv2.CAP_PROP_FPS
)

duration = (
    total_frames / fps
    if fps > 0
    else 0
)


print(
    f"Total frames: {total_frames}"
)

print(
    f"FPS: {fps}"
)

print(
    f"Duration: {duration:.2f} seconds"
)


# ---------------------------------------------------------
# STEP 2 - GET REPRESENTATIVE FRAME
# ---------------------------------------------------------

print()
print("Extracting representative frame...")


middle_frame = total_frames // 2

cap.set(
    cv2.CAP_PROP_POS_FRAMES,
    middle_frame
)

success, frame = cap.read()

cap.release()


if not success:

    raise RuntimeError(
        "Could not extract representative frame."
    )


saved = cv2.imwrite(
    FRAME_PATH,
    frame
)


if not saved:

    raise RuntimeError(
        f"Could not save frame: {FRAME_PATH}"
    )


print(
    f"Representative frame saved: {FRAME_PATH}"
)


# ---------------------------------------------------------
# STEP 3 - LOAD YOLO RESULTS
# ---------------------------------------------------------

print()
print("Loading YOLO detection results...")


with open(
    DETECTION_PATH,
    "r",
    encoding="utf-8"
) as file:

    detection_result = json.load(file)


print(
    "YOLO detection results loaded."
)


# ---------------------------------------------------------
# STEP 4 - LOAD EVENTS
# ---------------------------------------------------------

print()
print("Loading inspection events...")


with open(
    EVENTS_PATH,
    "r",
    encoding="utf-8"
) as file:

    events = json.load(file)


print(
    "Inspection events loaded."
)


# ---------------------------------------------------------
# STEP 5 - SEND TO QWEN
# ---------------------------------------------------------

print()
print("Sending representative frame to Qwen2.5-VL...")
print("Please wait...")


vlm_analysis = analyze_construction_image(
    FRAME_PATH,
    detection_result,
    events
)


# ---------------------------------------------------------
# STEP 6 - SAVE RESULT
# ---------------------------------------------------------

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        vlm_analysis,
        file,
        indent=4,
        ensure_ascii=False
    )


# ---------------------------------------------------------
# STEP 7 - DISPLAY RESULT
# ---------------------------------------------------------

print()
print("=" * 60)
print("QWEN2.5-VL VIDEO ANALYSIS")
print("=" * 60)

print()

print(
    json.dumps(
        vlm_analysis,
        indent=4,
        ensure_ascii=False
    )
)

print()
print("=" * 60)
print("QWEN ANALYSIS SAVED SUCCESSFULLY")
print("=" * 60)

print()
print(
    f"Output: {OUTPUT_PATH}"
)