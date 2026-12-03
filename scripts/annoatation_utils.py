import json
from pathlib import Path

import cv2


def create_annotated_image(
    image_path,
    detection_result,
    output_path
):
    """
    Create an annotated image using the detections
    already stored in detection_result.json.
    """

    image = cv2.imread(image_path)

    if image is None:
        raise RuntimeError(
            f"Could not open image: {image_path}"
        )

    detections = detection_result.get(
        "detections",
        []
    )

    for detection in detections:

        class_name = detection.get(
            "class",
            "Unknown"
        )

        confidence = detection.get(
            "confidence",
            0
        )

        bbox = detection.get(
            "bbox",
            []
        )

        if len(bbox) != 4:
            continue

        x1, y1, x2, y2 = bbox

        x1 = int(x1)
        y1 = int(y1)
        x2 = int(x2)
        y2 = int(y2)

        # Draw bounding box
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Label
        label = (
            f"{class_name} "
            f"{confidence:.2f}"
        )

        # Label background
        (text_width, text_height), baseline = (
            cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                2
            )
        )

        label_y = max(
            y1,
            text_height + baseline
        )

        cv2.rectangle(
            image,
            (
                x1,
                label_y - text_height - baseline
            ),
            (
                x1 + text_width,
                label_y
            ),
            (0, 255, 0),
            -1
        )

        cv2.putText(
            image,
            label,
            (
                x1,
                label_y - baseline
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA
        )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success = cv2.imwrite(
        str(output_path),
        image
    )

    if not success:
        raise RuntimeError(
            f"Could not save annotated image: {output_path}"
        )

    return str(output_path)