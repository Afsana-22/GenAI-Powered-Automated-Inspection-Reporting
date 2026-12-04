# GenAI-Powered Automated Construction Inspection System

An automated construction-site safety and PPE inspection web application built with **Flask**, **Ultralytics YOLOv8n**, **BoT-SORT**, **Qwen2.5-VL** (via **Ollama**), and **ReportLab**.  
It analyzes construction images, uploaded videos, and live webcam streams to detect workers, PPE compliance, machinery, vehicles, and safety cones, generate structured safety events, produce VLM visual insights, and export downloadable PDF inspection reports.

---

## Key Features

- **Image Inspection (`/`, `/analyze`):** Upload construction images (`PNG`, `JPG`, `JPEG`, `WEBP`) for YOLOv8n detection, safety-event generation, Qwen2.5-VL contextual analysis, and PDF report export.
- **Video Inspection (`/video`):** Background-threaded video pipeline with OpenCV frame sampling, **BoT-SORT** tracking (`iou=0.5`) with multi-frame hit confirmation to reduce duplicate counting, FFmpeg H.264 conversion for browser playback, Qwen2.5-VL analysis, and PDF reporting.
- **Live Webcam Monitoring (`/webcam`, `/webcam/detect`):** Real-time webcam detection with live bounding-box previews and per-class object counters.
- **Safety Event Engine:** Automatically flags severity-ranked site observations (`HIGH` for missing hardhat/vest, `MEDIUM` for missing mask, `INFO` for workers, machinery, vehicles, and safety cones).
- **Automated PDF Reports & History (`/history`):** Generates formatted PDF inspection reports using ReportLab and stores them for later viewing and download.

---

## Detected Classes (10 Classes)

Trained on `datasets/data.yaml`:

- `Person`
- `Hardhat` / `NO-Hardhat`
- `Safety Vest` / `NO-Safety Vest`
- `Mask` / `NO-Mask`
- `Safety Cone`
- `machinery`
- `vehicle`

---

## Model Training & Validation Metrics

- **Base Model:** `yolov8n.pt`
- **Training Configuration:** 50 epochs, `imgsz=640`, `batch=2`, NVIDIA GeForce RTX 2050 (CUDA)
- **Epoch 50 Validation Metrics:**
  - **Precision:** `0.841`
  - **Recall:** `0.670`
  - **mAP@50:** `0.735`
  - **mAP@50-95:** `0.382`

---

## Tech Stack

| Component | Technology |
| :--- | :--- |
| **Object Detection** | Ultralytics YOLOv8n (PyTorch / CUDA) |
| **Object Tracking** | BoT-SORT (`botsort.yaml`) with hit-confirmation filtering |
| **Video & Image Processing** | OpenCV, Pillow, FFmpeg (`libx264`) |
| **Vision-Language Model** | Qwen2.5-VL (`qwen2.5vl:3b`) via local Ollama API |
| **Web Backend** | Python + Flask (threaded background video jobs) |
| **Frontend UI** | HTML5, CSS3, JavaScript, Jinja2 templates |
| **PDF Generation** | ReportLab |
| **Evaluation Plots** | Pandas & Matplotlib (`plot_performance.py`) |

---

## Project Structure

```text
construction_inspection/
├── app.py                        # Flask web application & routes
├── plot_performance.py           # Generates training metric & loss plots
├── test_ollama.py                # Local Ollama / Qwen2.5-VL connectivity check
├── requirements.txt              # Python package install list
├── scripts/
│   ├── detector.py               # YOLOv8 image detector (ConstructionDetector)
│   ├── video_inspection.py       # Video detection, BoT-SORT tracking & FFmpeg encoding
│   ├── event_engine.py           # Rule-based safety event generator
│   ├── vlm_analyzer.py           # Qwen2.5-VL prompt & Ollama REST integration
│   ├── report_generator.py       # ReportLab PDF inspection report builder
│   ├── train.py                  # YOLOv8n training script
│   └── ...                       # Helper & pipeline test scripts
├── templates/                    # Jinja2 HTML templates (index, result, video, webcam, history)
└── static/
    └── style.css                 # Dashboard & webcam styles
```

---

## Prerequisites

1. **Python 3.10+**
2. **Ollama** installed and running locally with the Qwen2.5-VL model:
   ```bash
   ollama pull qwen2.5vl:3b
   ```
3. **FFmpeg** installed (update `FFMPEG_PATH` in `scripts/video_inspection.py` if your executable is in a different location).
4. **Trained YOLO Weights:**
   - Image detector (`scripts/detector.py`): `models/best.pt`
   - Video & webcam detector (`app.py`, `scripts/video_inspection.py`): `runs/detect/outputs/construction_yolo/weights/best.pt`

---

## Setup & Run

```powershell
# 1. Clone the repository
git clone https://github.com/Afsana-22/GenAI-Powered-Automated-Inspection-Reporting.git
cd GenAI-Powered-Automated-Inspection-Reporting

# 2. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\activate

# 3. Install dependencies
pip install ultralytics flask requests pillow reportlab werkzeug opencv-python pandas matplotlib

# 4. Ensure Ollama is running (with qwen2.5vl:3b pulled), then start the app
python app.py
```

Open in your browser:

- **Image Inspection:** `http://127.0.0.1:5000/`
- **Video Inspection:** `http://127.0.0.1:5000/video`
- **Live Webcam:** `http://127.0.0.1:5000/webcam`
- **Report History:** `http://127.0.0.1:5000/history`
- **Health Check:** `http://127.0.0.1:5000/health`

---

## Author

**Afsana B**
