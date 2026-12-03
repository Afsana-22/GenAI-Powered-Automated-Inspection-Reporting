import json
from pathlib import Path

from scripts.video_processor import VideoProcessor
from scripts.event_engine import InspectionEventEngine
from scripts.vlm_analyzer import analyze_construction_image
from scripts.report_generator import generate_pdf_report


# ==========================================================
# PATHS
# ==========================================================

VIDEO_FILE = "uploads/videos/test_video.mp4"

RESULTS_DIR = Path("results")

OUTPUT_VIDEO = (
    RESULTS_DIR /
    "videos" /
    "annotated_test_video.mp4"
)

DETECTION_FILE = (
    RESULTS_DIR /
    "video_detection_result.json"
)

KEY_FRAME = (
    RESULTS_DIR /
    "video_key_frame.jpg"
)

VLM_FILE = (
    RESULTS_DIR /
    "video_vlm_result.json"
)

REPORT_FILE = (
    RESULTS_DIR /
    "video_inspection_report.pdf"
)


# ==========================================================
# CHECK VIDEO
# ==========================================================

if not Path(VIDEO_FILE).exists():

    raise FileNotFoundError(
        f"\nVideo not found:\n{VIDEO_FILE}\n\n"
        "Place a test video at:\n"
        "uploads/videos/test_video.mp4"
    )


# ==========================================================
# PROCESS VIDEO
# ==========================================================

print("\n" + "=" * 60)
print("STEP 1 - VIDEO PROCESSING")
print("=" * 60)

processor = VideoProcessor(
    frame_skip=5,
    confidence=0.25
)

detection_result = processor.process_video(
    VIDEO_FILE,
    OUTPUT_VIDEO,
    DETECTION_FILE,
    KEY_FRAME
)


# ==========================================================
# GENERATE EVENTS
# ==========================================================

print("\n" + "=" * 60)
print("STEP 2 - INSPECTION EVENTS")
print("=" * 60)

# For the current event engine, use the
# maximum simultaneous count observed in a frame.

event_detection_result = detection_result.copy()

event_detection_result["counts"] = (
    detection_result[
        "maximum_objects_in_single_frame"
    ]
)

event_engine = InspectionEventEngine()

events = event_engine.generate_events(
    event_detection_result
)

print(
    json.dumps(
        events,
        indent=4
    )
)


# ==========================================================
# QWEN ANALYSIS
# ==========================================================

print("\n" + "=" * 60)
print("STEP 3 - QWEN2.5-VL ANALYSIS")
print("=" * 60)

if not Path(KEY_FRAME).exists():

    print(
        "WARNING: Key frame was not created."
    )

    vlm_analysis = {
        "summary":
            "Video processed successfully, "
            "but no representative frame was available "
            "for Qwen2.5-VL analysis.",

        "worker_observations": [],

        "ppe_observations": [],

        "equipment_observations": [],

        "site_observations": [],

        "potential_safety_observations": [],

        "recommendations": []
    }

else:

    vlm_analysis = analyze_construction_image(
        str(KEY_FRAME),
        event_detection_result,
        events
    )


# ==========================================================
# SAVE QWEN RESULT
# ==========================================================

with open(
    VLM_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        vlm_analysis,
        file,
        indent=4,
        ensure_ascii=False
    )


print(
    f"Qwen result saved to:\n{VLM_FILE}"
)


# ==========================================================
# GENERATE PDF
# ==========================================================

print("\n" + "=" * 60)
print("STEP 4 - PDF REPORT")
print("=" * 60)

generate_pdf_report(
    str(REPORT_FILE),
    event_detection_result,
    events,
    vlm_analysis
)


# ==========================================================
# FINAL RESULT
# ==========================================================

print("\n" + "=" * 60)
print("VIDEO INSPECTION PIPELINE COMPLETED")
print("=" * 60)

print(
    f"\nAnnotated video:\n{OUTPUT_VIDEO}"
)

print(
    f"\nDetection result:\n{DETECTION_FILE}"
)

print(
    f"\nKey frame:\n{KEY_FRAME}"
)

print(
    f"\nQwen analysis:\n{VLM_FILE}"
)

print(
    f"\nPDF report:\n{REPORT_FILE}"
)