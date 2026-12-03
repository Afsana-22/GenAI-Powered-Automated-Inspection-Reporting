import base64
import io
import json
import requests
from PIL import Image

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "qwen2.5vl:3b"

IMAGE_SIZE = (640, 384)
IMAGE_QUALITY = 75
REQUEST_TIMEOUT = 300

def image_to_base64(image_path):
    """Resize an image and convert it to Base64."""
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image.thumbnail(IMAGE_SIZE, Image.Resampling.LANCZOS)

        buffer = io.BytesIO()
        image.save(
            buffer,
            format="JPEG",
            quality=IMAGE_QUALITY,
            optimize=True
        )

        return base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

def empty_analysis(summary):
    """Return the standard analysis structure."""
    return {
        "summary": summary,
        "worker_observations": [],
        "ppe_observations": [],
        "equipment_observations": [],
        "site_observations": [],
        "potential_safety_observations": [],
        "recommendations": []
    }

def parse_json_response(raw_response):
    """Parse JSON even when surrounding text is present."""
    if not isinstance(raw_response, str) or not raw_response.strip():
        return None

    raw_response = raw_response.strip()

    try:
        result = json.loads(raw_response)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    start = raw_response.find("{")
    end = raw_response.rfind("}")

    if start != -1 and end > start:
        try:
            result = json.loads(raw_response[start:end + 1])
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

    return None

def normalize_analysis(result):
    """Ensure all expected fields have the correct types."""
    if not isinstance(result, dict):
        return empty_analysis(
            "The AI could not produce a valid inspection summary. "
            "Please retry the analysis."
        )

    defaults = {
        "summary": "Inspection analysis completed.",
        "worker_observations": [],
        "ppe_observations": [],
        "equipment_observations": [],
        "site_observations": [],
        "potential_safety_observations": [],
        "recommendations": []
    }

    for key, default_value in defaults.items():
        if key not in result:
            result[key] = default_value

    if not isinstance(result["summary"], str):
        result["summary"] = str(result["summary"])

    for key in (
        "worker_observations",
        "ppe_observations",
        "equipment_observations",
        "site_observations",
        "potential_safety_observations",
        "recommendations"
    ):
        if not isinstance(result[key], list):
            result[key] = []

        result[key] = [str(item) for item in result[key]]

    return result

def call_ollama(prompt, image_paths):
    """Send one or more images and a prompt to Ollama."""
    encoded_images = [image_to_base64(path) for path in image_paths]

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": encoded_images
            }
        ],
        "stream": False,
        "keep_alive": 0,
        "options": {
            "num_ctx": 2048,
            "num_predict": 700,
            "temperature": 0
        }
    }

    print("Sending visual evidence to Ollama...")
    print("Model:", MODEL_NAME)
    print("Number of images:", len(encoded_images))

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )
        print("Ollama HTTP status:", response.status_code)
        response.raise_for_status()
        data = response.json()

    except requests.exceptions.Timeout as exc:
        print("OLLAMA TIMEOUT:", repr(exc))
        raise RuntimeError(
            f"Qwen image analysis timed out: {exc}"
        ) from exc

    except requests.exceptions.ConnectionError as exc:
        print("OLLAMA CONNECTION ERROR:", repr(exc))
        raise RuntimeError(
            f"Ollama connection failed: {exc}"
        ) from exc

    except requests.exceptions.HTTPError as exc:
        print("OLLAMA HTTP ERROR:", repr(exc))
        print("OLLAMA RESPONSE:", response.text[:1500])
        raise RuntimeError(
            f"Ollama returned HTTP {response.status_code}: "
            f"{response.text[:1000]}"
        ) from exc

    except (requests.exceptions.RequestException, ValueError) as exc:
        print("OLLAMA REQUEST ERROR:", repr(exc))
        raise RuntimeError(
            f"Could not read Ollama response: {exc}"
        ) from exc

    if data.get("error"):
        raise RuntimeError(f"Ollama model error: {data['error']}")

    raw_response = data.get("message", {}).get("content", "")

    print("Ollama done:", data.get("done"))
    print("Completion reason:", data.get("done_reason", "unknown"))

    result = parse_json_response(raw_response)

    if result is None:
        print("Invalid JSON from Ollama:", str(raw_response)[:1500])
        return empty_analysis(
            "The AI could not produce a valid inspection summary. "
            "Please retry the analysis."
        )

    return normalize_analysis(result)

# ---------------------------------------------------------
# IMAGE ANALYSIS
# Keep this function for the existing image-inspection route.
# ---------------------------------------------------------
def analyze_construction_image(image_path, detection_result, events):
    """Analyze a single construction image."""

    print("\nPreparing image inspection...")

    analysis_context = {
        "source_type": "construction image",
        "detected_objects": detection_result.get("counts", {})
    }

    context_json = json.dumps(
        {
            "detection_results": analysis_context,
            "inspection_events": events or []
        },
        ensure_ascii=False
    )

    prompt = f"""
You are a careful construction-site safety inspector.

Analyze the attached construction image. Use the image as primary
visual evidence and the YOLO detections as additional context.

Rules:
1. Describe only what is supported by the image.
2. Carefully inspect whether a face mask covers the worker's
   nose and mouth.
3. If a mask is clearly being worn, state that the worker is
   wearing a face mask.
4. A mask detected somewhere in the image does not automatically
   prove that a worker is wearing it.
5. Do not claim PPE is missing without clear visual evidence.
6. If PPE status is unclear, request manual verification.
7. Do not invent workers, gloves, equipment, or hazards.
8. Treat YOLO detections as evidence, not unquestionable truth.

YOLO CONTEXT:
{context_json}

Return ONLY valid JSON with exactly these fields:
{{
  "summary": "One concise paragraph describing the image",
  "worker_observations": [],
  "ppe_observations": [],
  "equipment_observations": [],
  "site_observations": [],
  "potential_safety_observations": [],
  "recommendations": []
}}

The summary must be a string. All other fields must be arrays
of strings. Use empty arrays when no observations are supported.
Do not use Markdown or code fences.
"""

    return call_ollama(prompt, [image_path])

# ---------------------------------------------------------
# VIDEO ANALYSIS
# This is a separate function for the video-inspection route.
# It accepts representative frames extracted from the video.
# ---------------------------------------------------------
def analyze_construction_video(
    frame_paths,
    detection_result,
    events
):
    """
    Analyze representative video frames without changing
    the existing image-analysis function.

    frame_paths must be a list of image paths extracted from
    the video. Use a small number of representative frames
    to control memory usage.
    """

    if not frame_paths:
        return empty_analysis(
            "No video frames were available for AI analysis."
        )

    # Keep the model request small.
    selected_frames = frame_paths[:4]

    source_type = detection_result.get("source_type", "video")

    video_info = detection_result.get(
        "video_info",
        detection_result.get("video", {})
    )

    analysis_context = {
        "source_type": source_type,
        "video_information": {
            "duration_seconds": video_info.get(
                "duration_seconds", 0
            ),
            "fps": video_info.get("fps", 0),
            "width": video_info.get("width", 0),
            "height": video_info.get("height", 0),
            "total_frames": video_info.get("total_frames", 0),
            "processed_frames": video_info.get(
                "processed_frames",
                detection_result.get(
                    "processing", {}
                ).get("analyzed_frames", 0)
            )
        },
        "detected_objects": detection_result.get("counts", {}),
        "unique_object_counts": detection_result.get(
            "unique_counts", {}
        )
    }

    context_json = json.dumps(
        {
            "detection_results": analysis_context,
            "inspection_events": events or []
        },
        ensure_ascii=False
    )

    prompt = f"""
You are a careful construction-site video safety inspector.

You are given representative frames from a construction video,
along with YOLO detections accumulated across analyzed frames.

VIDEO CONTEXT:
{context_json}

INSPECTION RULES:
1. Detection counts are accumulated across frames. They are not
   unique worker counts or confirmed violation counts.
2. Repeated detections may refer to the same worker or object.
3. YOLO classes such as NO-Mask and NO-Safety Vest indicate
   possible PPE concerns, not automatically confirmed violations.
4. Inspect the supplied frames for visible worker PPE.
5. If a mask clearly covers the nose and mouth, do not claim
   that the worker is missing a mask.
6. A mask detected somewhere in a frame does not by itself prove
   that it is being worn by a worker.
7. If a worker's PPE status is unclear, state that verification
   is required.
8. Do not invent workers, objects, machinery, or site hazards.
9. Machinery detections do not necessarily represent distinct
   machines.
10. Distinguish model predictions from visually verified findings.
11. Do not claim to have inspected frames that were not supplied.
12. Recommend checking flagged frames before confirming violations.

Return ONLY valid JSON with exactly these fields:
{{
  "summary": "One concise overall video inspection summary",
  "worker_observations": [],
  "ppe_observations": [],
  "equipment_observations": [],
  "site_observations": [],
  "potential_safety_observations": [],
  "recommendations": []
}}

The summary must be a string. All other fields must be arrays
of strings. Use empty arrays when there are no supported findings.
Return valid JSON only, without Markdown or code fences.
"""

    return call_ollama(prompt, selected_frames)

