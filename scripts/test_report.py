import json
from pathlib import Path

from scripts.event_engine import InspectionEventEngine
from scripts.report_generator import generate_pdf_report

DETECTION_FILE = "results/detection_result.json"
VLM_FILE = "results/vlm_result.json"

OUTPUT_FILE = (
    "results/"
    "construction_inspection_report.pdf"
)

print("\nLoading YOLO detection results...")

with open(
    DETECTION_FILE,
    "r",
    encoding="utf-8"
) as file:

    detection_result = json.load(file)

print(
    "YOLO detection results loaded."
)

print("\nGenerating inspection events...")

event_engine = InspectionEventEngine()

events = event_engine.generate_events(
    detection_result
)

print(
    "Inspection events generated."
)

print("\nLoading Qwen analysis...")

with open(
    VLM_FILE,
    "r",
    encoding="utf-8"
) as file:

    vlm_analysis = json.load(file)

print(
    "Qwen analysis loaded."
)

print("\nGenerating inspection report...")

generate_pdf_report(
    OUTPUT_FILE,
    detection_result,
    events,
    vlm_analysis
)

if Path(OUTPUT_FILE).exists():

    print("\n" + "=" * 60)
    print("PDF REPORT GENERATED SUCCESSFULLY")
    print("=" * 60)

    print(
        f"\nReport location:\n{OUTPUT_FILE}"
    )

else:

    print(
        "\nERROR: PDF was not created."
    )