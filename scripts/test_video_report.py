import json
from pathlib import Path

from scripts.report_generator import generate_pdf_report


DETECTION_FILE = (
    "results/video_detection_result.json"
)

EVENTS_FILE = (
    "results/video_events.json"
)

VLM_FILE = (
    "results/video_vlm_result.json"
)

KEY_FRAME_FILE = (
    "results/video_key_frame.jpg"
)

ANNOTATED_VIDEO_FILE = (
    "results/videos/annotated_video.mp4"
)

OUTPUT_FILE = (
    "results/video_construction_inspection_report.pdf"
)


print("=" * 60)
print("VIDEO INSPECTION REPORT GENERATION")
print("=" * 60)


# ---------------------------------------------------------
# CHECK FILES
# ---------------------------------------------------------

required_files = [
    DETECTION_FILE,
    EVENTS_FILE,
    VLM_FILE,
    KEY_FRAME_FILE,
    ANNOTATED_VIDEO_FILE
]

for file_path in required_files:

    if not Path(file_path).exists():

        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )


print()
print("All required files found.")


# ---------------------------------------------------------
# LOAD YOLO
# ---------------------------------------------------------

print()
print("Loading YOLO video results...")

with open(
    DETECTION_FILE,
    "r",
    encoding="utf-8"
) as file:

    detection_result = json.load(file)

print("YOLO results loaded.")


# ---------------------------------------------------------
# LOAD EVENTS
# ---------------------------------------------------------

print()
print("Loading inspection events...")

with open(
    EVENTS_FILE,
    "r",
    encoding="utf-8"
) as file:

    events = json.load(file)

print("Inspection events loaded.")


# ---------------------------------------------------------
# LOAD QWEN
# ---------------------------------------------------------

print()
print("Loading Qwen2.5-VL analysis...")

with open(
    VLM_FILE,
    "r",
    encoding="utf-8"
) as file:

    vlm_analysis = json.load(file)

print("Qwen analysis loaded.")


# ---------------------------------------------------------
# GENERATE REPORT
# ---------------------------------------------------------

print()
print("Generating final video inspection report...")

generate_pdf_report(
    OUTPUT_FILE,
    detection_result,
    events,
    vlm_analysis,
    key_frame_path=KEY_FRAME_FILE,
    annotated_video_path=ANNOTATED_VIDEO_FILE
)


print()
print("=" * 60)
print("VIDEO REPORT GENERATED SUCCESSFULLY")
print("=" * 60)

print()
print(
    f"Report: {OUTPUT_FILE}"
)

print()
print(
    f"Annotated video: {ANNOTATED_VIDEO_FILE}"
)

print()
print(
    f"Annotated frame: {KEY_FRAME_FILE}"
)