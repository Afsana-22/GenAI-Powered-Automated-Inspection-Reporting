
import base64
import requests
from pathlib import Path

image_path = Path("results/annotated_inspection_image.jpg")

if not image_path.exists():
    print("Image not found:", image_path.resolve())
    print("Change image_path to an existing JPG or PNG image.")
    raise SystemExit(1)

image_base64 = base64.b64encode(
    image_path.read_bytes()
).decode("utf-8")

payload = {
    "model": "qwen2.5vl:3b",
    "messages": [
        {
            "role": "user",
            "content": (
                "Describe the visible construction-site objects "
                "in this image in two sentences."
            ),
            "images": [image_base64]
        }
    ],
    "stream": False
}

try:
    response = requests.post(
        "http://127.0.0.1:11434/api/chat",
        json=payload,
        timeout=300
    )

    print("HTTP status:", response.status_code)
    response.raise_for_status()

    data = response.json()
    print("Model:", data.get("model"))
    print("Done:", data.get("done"))
    print("Done reason:", data.get("done_reason"))
    print("Response:", repr(data.get("message", {}).get("content", "")))

    if not data.get("message", {}).get("content", "").strip():
        print("ERROR: Ollama returned an empty image-analysis response.")

except Exception as exc:
    print("ERROR:", repr(exc))