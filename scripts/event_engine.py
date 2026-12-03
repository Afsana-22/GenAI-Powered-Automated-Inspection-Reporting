import json
from datetime import datetime

class InspectionEventEngine:

    def generate_events(self, detection_result):

        counts = detection_result.get("counts", {})
        detections = detection_result.get("detections", [])

        events = []

        # -------------------------------------------------
        # Count unique frames containing each class
        # -------------------------------------------------

        class_frames = {}

        for detection in detections:

            class_name = detection.get("class")
            frame_number = detection.get("frame")

            if class_name not in class_frames:
                class_frames[class_name] = set()

            class_frames[class_name].add(frame_number)

        # -------------------------------------------------
        # Helper
        # -------------------------------------------------

        def frame_count(class_name):

            return len(
                class_frames.get(
                    class_name,
                    set()
                )
            )

        # -------------------------------------------------
        # 1. Workers
        # -------------------------------------------------

        person_count = counts.get("Person", 0)

        if person_count > 0:

            events.append({
                "event": "Workers detected",
                "description": f"{person_count} worker(s) detected on site.",
                "severity": "INFO",
                "count": person_count
            })

        # -------------------------------------------------
        # 2. Hardhat
        # -------------------------------------------------

        no_hardhat = counts.get(
            "NO-Hardhat",
            0
        )

        if no_hardhat > 0:

            events.append({
                "event": "Potential hardhat non-compliance",
                "description": f"Hardhat missing or unverified for {no_hardhat} detection(s).",
                "severity": "HIGH",
                "count": no_hardhat
            })

        # -------------------------------------------------
        # 3. Safety vest
        # -------------------------------------------------

        no_vest = counts.get(
            "NO-Safety Vest",
            0
        )

        if no_vest > 0:

            events.append({
                "event": "Potential safety-vest non-compliance",
                "description": f"Safety vest missing or unverified for {no_vest} detection(s).",
                "severity": "HIGH",
                "count": no_vest
            })

        # -------------------------------------------------
        # 4. Mask
        # -------------------------------------------------

        no_mask = counts.get(
            "NO-Mask",
            0
        )

        if no_mask > 0:

            events.append({
                "event": "Potential mask non-compliance",
                "description": f"Face mask missing or unverified for {no_mask} detection(s).",
                "severity": "MEDIUM",
                "count": no_mask
            })

        # -------------------------------------------------
        # 5. Machinery
        # -------------------------------------------------

        machinery = counts.get(
            "machinery",
            0
        )

        if machinery > 0:

            events.append({
                "event": "Construction machinery detected",
                "description": f"{machinery} construction machinery unit(s) detected.",
                "severity": "INFO",
                "count": machinery
            })

        # -------------------------------------------------
        # 6. Vehicles
        # -------------------------------------------------

        vehicles = counts.get(
            "vehicle",
            0
        )

        if vehicles > 0:

            events.append({
                "event": "Construction vehicle detected",
                "description": f"{vehicles} construction vehicle(s) detected.",
                "severity": "INFO",
                "count": vehicles
            })

        # -------------------------------------------------
        # 7. Safety cones
        # -------------------------------------------------

        cones = counts.get(
            "Safety Cone",
            0
        )

        if cones > 0:

            events.append({
                "event": "Safety cones detected",
                "description": f"{cones} safety cone(s) detected.",
                "severity": "INFO",
                "count": cones
            })

        # -------------------------------------------------
        # Final result
        # -------------------------------------------------

        return {
            "generated_at":
                datetime.now().isoformat(),

            "events": events
        }
