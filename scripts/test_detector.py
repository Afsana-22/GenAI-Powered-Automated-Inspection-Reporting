from detector import ConstructionDetector
import json
from pathlib import Path


IMAGE_PATH = "uploads/test_image1.jpg"


def main():

    detector = ConstructionDetector(
        model_path="models/best.pt",
        confidence=0.25
    )

    result = detector.detect(IMAGE_PATH)

    print("\n" + "=" * 60)
    print("CONSTRUCTION SITE DETECTION RESULT")
    print("=" * 60)

    print("\nTotal objects:", result["total_objects"])

    print("\nObject counts:")

    for class_name, count in result["counts"].items():
        print(f"  {class_name}: {count}")

    print("\nDetailed detections:")

    for detection in result["detections"]:

        print(
            f"  {detection['class_name']} "
            f"| confidence={detection['confidence']} "
            f"| bbox={detection['bbox']}"
        )

    Path("results").mkdir(exist_ok=True)

    with open(
        "results/detection_result.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )

    print("\nSaved:")
    print("results/detection_result.json")


if __name__ == "__main__":
    main()