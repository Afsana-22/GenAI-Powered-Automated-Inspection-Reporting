import base64
import json
import requests


OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL_NAME = "qwen2.5vl:3b"


def image_to_base64(image_path):

    with open(image_path, "rb") as file:

        return base64.b64encode(
            file.read()
        ).decode("utf-8")


def analyze_construction_image(
    image_path,
    detection_result,
    events
):

    image_base64 = image_to_base64(
        image_path
    )

    prompt = f"""
You are an AI assistant for construction-site inspection.

Analyze the supplied construction-site image using BOTH:

1. The actual image
2. The YOLO computer-vision detection results
3. The inspection events generated from YOLO

Your task is to provide a cautious and factual inspection explanation.

==================================================
YOLO DETECTION RESULTS
==================================================

{json.dumps(detection_result, indent=2)}

==================================================
INSPECTION EVENTS
==================================================

{json.dumps(events, indent=2)}

==================================================
IMPORTANT INTERPRETATION RULES
==================================================

1. Describe only objects and conditions that are
   actually visible in the image or supported by
   the supplied detection results.

2. DO NOT invent objects, workers, PPE, machinery,
   vehicles, or site conditions.

3. YOLO object counts represent detections.
   A detection count does NOT necessarily represent
   the number of unique workers.

4. DO NOT assume that each NO-Mask detection
   corresponds to a different worker.

5. DO NOT state that a specific number of workers
   are without masks unless that worker-level
   association is clearly visible in the image.

6. When worker-level PPE association cannot be
   established, use cautious wording such as:

   "Potential mask non-compliance was observed."

   instead of:

   "Three workers are not wearing masks."

7. Do not assume that a Hardhat detection means
   a particular worker is wearing that hardhat unless
   the visual relationship is clear.

8. Clearly distinguish between:
   - YOLO detections
   - Visual observations
   - Potential safety observations

9. If the image and YOLO results differ, do not
   force them to agree. Report the visual observation
   cautiously and preserve the YOLO detection data.

10. Safety observations must be described as
    potential observations when the evidence does not
    establish a definite violation.

==================================================
ANALYSIS AREAS
==================================================

Focus on:

1. Workers present
2. Worker activities that are visibly apparent
3. PPE observations
4. Hardhat observations
5. Safety vest observations
6. Mask observations
7. Machinery
8. Vehicles
9. Safety cones
10. General site observations
11. Potential safety observations
12. Practical recommendations

==================================================
OUTPUT FORMAT
==================================================

Return JSON in exactly this structure:

{{
    "summary": "...",

    "worker_observations": [
        {{
            "worker_id": 1,
            "action": "...",
            "description": "..."
        }}
    ],

    "ppe_observations": [
        {{
            "ppe_id": 1,
            "type": "...",
            "description": "..."
        }}
    ],

    "equipment_observations": [
        {{
            "equipment_id": 1,
            "type": "...",
            "description": "..."
        }}
    ],

    "site_observations": [
        {{
            "observation_id": 1,
            "description": "..."
        }}
    ],

    "potential_safety_observations": [
        {{
            "observation_id": 1,
            "description": "..."
        }}
    ],

    "recommendations": [
        {{
            "recommendation_id": 1,
            "description": "..."
        }}
    ]
}}
"""

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "images": [image_base64],
        "stream": False,
        "format": "json"
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    data = response.json()

    raw_response = data.get(
        "response",
        "{}"
    )

    try:

        return json.loads(
            raw_response
        )

    except json.JSONDecodeError:

        return {
            "summary": raw_response,
            "worker_observations": [],
            "ppe_observations": [],
            "equipment_observations": [],
            "site_observations": [],
            "potential_safety_observations": [],
            "recommendations": []
        }