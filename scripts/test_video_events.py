import json

from scripts.event_engine import InspectionEventEngine


INPUT_FILE = "results/video_detection_result.json"
OUTPUT_FILE = "results/video_events.json"


print("=" * 60)
print("VIDEO INSPECTION EVENT GENERATION")
print("=" * 60)

print()
print("Loading video detection results...")

with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as file:

    detection_result = json.load(file)

print("Detection results loaded.")

print()
print("Generating inspection events...")

engine = InspectionEventEngine()

events = engine.generate_events(
    detection_result
)

print("Inspection events generated.")

print()
print(json.dumps(
    events,
    indent=4
))

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        events,
        file,
        indent=4
    )

print()
print("=" * 60)
print("VIDEO EVENTS SAVED")
print("=" * 60)

print()
print(
    f"Output: {OUTPUT_FILE}"
)