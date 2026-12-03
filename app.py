

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    jsonify,
    send_from_directory
)

from pathlib import Path
from datetime import datetime
import json
import uuid
import threading
import gc
import time
import cv2
import base64
import numpy as np

from ultralytics import YOLO

from scripts.detector import ConstructionDetector
from scripts.event_engine import InspectionEventEngine
from scripts.vlm_analyzer import analyze_construction_image
from scripts.report_generator import generate_pdf_report
from scripts.video_inspection import process_video

app = Flask(__name__)

# ============================================================
# FOLDERS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "uploads"
IMAGE_UPLOAD_FOLDER = UPLOAD_FOLDER / "images"
VIDEO_UPLOAD_FOLDER = UPLOAD_FOLDER / "videos"
WEBCAM_UPLOAD_FOLDER = UPLOAD_FOLDER / "webcam"

RESULT_FOLDER = BASE_DIR / "results"
VIDEO_RESULT_FOLDER = RESULT_FOLDER / "videos"
REPORT_FOLDER = RESULT_FOLDER / "reports"

IMAGE_UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
VIDEO_UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
WEBCAM_UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

RESULT_FOLDER.mkdir(parents=True, exist_ok=True)
VIDEO_RESULT_FOLDER.mkdir(parents=True, exist_ok=True)
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

# ============================================================
# CONFIGURATION
# ============================================================

app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

ALLOWED_IMAGE_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "webp"
}

ALLOWED_VIDEO_EXTENSIONS = {
    "mp4",
    "avi",
    "mov",
    "mkv"
}

# ============================================================
# YOLO MODEL
# ============================================================

MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "detect"
    / "outputs"
    / "construction_yolo"
    / "weights"
    / "best.pt"
)

webcam_model = None
webcam_model_lock = threading.Lock()

def get_webcam_model():

    global webcam_model

    if webcam_model is None:

        print()
        print("=" * 60)
        print("LOADING YOLO MODEL FOR LIVE WEBCAM")
        print("=" * 60)
        print()
        print(f"Model: {MODEL_PATH}")
        print()

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"YOLO model not found: {MODEL_PATH}"
            )

        webcam_model = YOLO(str(MODEL_PATH))

        print("YOLO webcam model loaded.")
        print("=" * 60)

    return webcam_model

# ============================================================
# VIDEO JOB STORAGE
# ============================================================

video_jobs = {}

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def allowed_file(filename, allowed_extensions):

    if not filename:
        return False

    if "." not in filename:
        return False

    extension = filename.rsplit(".", 1)[1].lower()

    return extension in allowed_extensions

def unique_filename(filename):

    original_name = Path(filename).name
    extension = Path(original_name).suffix.lower()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    random_id = uuid.uuid4().hex[:8]

    return f"{timestamp}_{random_id}{extension}"

def load_json(path):

    path = Path(path)

    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)

def save_json(data, path):

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

def update_video_job(job_id, **kwargs):

    if job_id in video_jobs:
        video_jobs[job_id].update(kwargs)

# ============================================================
# VIDEO MEMORY CLEANUP
# ============================================================

def release_video_memory():

    print()
    print("=" * 60)
    print("RELEASING VIDEO / YOLO MEMORY")
    print("=" * 60)

    try:

        collected = gc.collect()

        print(
            f"Python garbage collection completed: "
            f"{collected} objects collected."
        )

        try:

            import torch

            if torch.cuda.is_available():

                torch.cuda.empty_cache()

                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass

                print("Unused CUDA memory released.")

            else:
                print("CUDA is not available.")

        except Exception as cuda_error:

            print(
                f"CUDA memory cleanup warning: "
                f"{cuda_error}"
            )

        time.sleep(2)

        gc.collect()

        print("Video memory cleanup completed.")
        print("=" * 60)

    except Exception as error:

        print(f"Video memory cleanup warning: {error}")

# ============================================================
# HOME / DASHBOARD
# ============================================================

@app.route("/")
def index():

    return render_template("index.html")

# ============================================================
# IMAGE INSPECTION
# UNCHANGED
# ============================================================

@app.route("/analyze", methods=["POST"])
def analyze():

    file = request.files.get("image")

    if file is None:
        return "No image uploaded.", 400

    if file.filename == "":
        return "No image selected.", 400

    if not allowed_file(
        file.filename,
        ALLOWED_IMAGE_EXTENSIONS
    ):
        return (
            "Invalid image format. "
            "Use PNG, JPG, JPEG or WEBP.",
            400
        )

    filename = unique_filename(file.filename)

    image_path = IMAGE_UPLOAD_FOLDER / filename
    file.save(image_path)

    try:

        # STEP 1: YOLO DETECTION

        detector = ConstructionDetector()

        detection_result = detector.detect(str(image_path))

        # STEP 2: INSPECTION EVENTS

        event_engine = InspectionEventEngine()

        event_result = event_engine.generate_events(
            detection_result
        )

        # STEP 3: QWEN2.5-VL ANALYSIS

        vlm_result = analyze_construction_image(
            str(image_path),
            detection_result,
            event_result
        )

        # SAVE JSON RESULTS

        save_json(
            detection_result,
            RESULT_FOLDER / "detection_result.json"
        )

        save_json(
            event_result,
            RESULT_FOLDER / "events.json"
        )

        save_json(
            vlm_result,
            RESULT_FOLDER / "vlm_result.json"
        )

        # ANNOTATED IMAGE

        annotated_image_path = detection_result.get(
            "annotated_image"
        )

        if annotated_image_path:
            annotated_image_path = Path(annotated_image_path)

        # PDF REPORT

        report_filename = (
            "inspection_report_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
            + ".pdf"
        )

        report_path = REPORT_FOLDER / report_filename

        generate_pdf_report(
            output_path=str(report_path),
            detection_result=detection_result,
            events=event_result,
            vlm_analysis=vlm_result,
            annotated_image_path=(
                str(annotated_image_path)
                if (
                    annotated_image_path
                    and annotated_image_path.exists()
                )
                else None
            )
        )

        return render_template(
            "result.html",
            detection=detection_result,
            events=event_result,
            vlm=vlm_result,
            annotated_image_exists=(
                annotated_image_path is not None
                and annotated_image_path.exists()
            ),
            report_available=report_path.exists(),
            report_name=report_filename,
            original_image=filename
        )

    except Exception as error:

        print()
        print("=" * 60)
        print("IMAGE INSPECTION ERROR")
        print("=" * 60)
        print(error)
        print("=" * 60)

        return (
            f"<h2>Inspection failed</h2>"
            f"<p>{error}</p>",
            500
        )

# ============================================================
# VIDEO INSPECTION
# ============================================================

@app.route("/video", methods=["GET", "POST"])
def video_page():

    if request.method == "GET":
        return render_template("video.html")

    file = request.files.get("video")

    if file is None:
        return "No video uploaded.", 400

    if file.filename == "":
        return "No video selected.", 400

    if not allowed_file(
        file.filename,
        ALLOWED_VIDEO_EXTENSIONS
    ):
        return (
            "Invalid video format. "
            "Use MP4, AVI, MOV or MKV.",
            400
        )

    filename = unique_filename(file.filename)

    video_path = VIDEO_UPLOAD_FOLDER / filename
    file.save(video_path)

    job_id = uuid.uuid4().hex

    video_jobs[job_id] = {
        "job_id": job_id,
        "status": "processing",
        "stage": "Starting video inspection...",
        "message": "Starting video inspection...",
        "progress": 0,
        "video_filename": filename,
        "created_at": datetime.now().isoformat(),
        "detection_result": {},
        "events": {},
        "vlm_analysis": {},
        "annotated_video": None,
        "key_frame": None,
        "report": None,
        "error": None
    }

    thread = threading.Thread(
        target=run_video_job,
        args=(job_id, video_path),
        daemon=True
    )

    thread.start()

    return redirect(
        url_for("video_processing", job_id=job_id)
    )

# ============================================================
# VIDEO PROCESSING PAGE
# ============================================================

@app.route("/video/processing/<job_id>")
def video_processing(job_id):

    if job_id not in video_jobs:
        return "Video job not found.", 404

    return render_template(
        "video_processing.html",
        job_id=job_id
    )

# ============================================================
# VIDEO BACKGROUND PROCESSING
# UPDATED VIDEO WORKFLOW
# ============================================================

def run_video_job(job_id, video_path):

    try:

        # ----------------------------------------------------
        # STEP 1: YOLO VIDEO DETECTION
        # ----------------------------------------------------

        update_video_job(
            job_id,
            stage="Running YOLO video detection...",
            message="Running YOLO video detection...",
            progress=20
        )

        detection_result = process_video(str(video_path))
        detection_result["frame_detection_counts"] = detection_result.get("counts", {})
        detection_result["counts"] = detection_result.get("unique_counts", detection_result.get("counts", {}))

        save_json(
            detection_result,
            RESULT_FOLDER / "video_detection_result.json"
        )

        update_video_job(
            job_id,
            detection_result=detection_result,
            stage="YOLO detection completed.",
            message="YOLO detection completed.",
            progress=45
        )

        # ----------------------------------------------------
        # STEP 2: VIDEO-SPECIFIC INSPECTION EVENTS
        # Use unique tracked counts where available.
        # Keep the original detection result unchanged.
        # ----------------------------------------------------

        update_video_job(
            job_id,
            stage="Generating inspection events...",
            message="Generating inspection events...",
            progress=50
        )

        video_event_data = dict(detection_result)

        video_event_data["counts"] = detection_result.get(
            "unique_counts",
            detection_result.get("counts", {})
        )

        event_engine = InspectionEventEngine()

        events = event_engine.generate_events(
            video_event_data
        )

        save_json(
            events,
            RESULT_FOLDER / "video_events.json"
        )

        update_video_job(
            job_id,
            events=events,
            stage="Inspection events generated.",
            message="Inspection events generated.",
            progress=60
        )

        # ----------------------------------------------------
        # STEP 3: RELEASE VIDEO PROCESSING MEMORY
        # ----------------------------------------------------

        update_video_job(
            job_id,
            stage="Releasing video processing memory...",
            message="Releasing video processing memory...",
            progress=62
        )

        release_video_memory()

        # ----------------------------------------------------
        # STEP 4: EXTRACT REPRESENTATIVE FRAME
        # ----------------------------------------------------

        update_video_job(
            job_id,
            stage="Extracting representative frame...",
            message="Extracting representative frame...",
            progress=65
        )

        key_frame_path = RESULT_FOLDER / "video_key_frame.jpg"

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(
                "Could not open uploaded video."
            )

        try:

            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            if total_frames <= 0:
                raise RuntimeError(
                    "The uploaded video contains no readable frames."
                )

            middle_frame = total_frames // 2

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                middle_frame
            )

            success, frame = cap.read()

        finally:
            cap.release()

        if not success:
            raise RuntimeError(
                "Could not extract representative frame."
            )

        if not cv2.imwrite(str(key_frame_path), frame):
            raise RuntimeError(
                "Could not save representative frame."
            )

        # ----------------------------------------------------
        # STEP 5: QWEN2.5-VL ANALYSIS
        # If Qwen fails, continue with YOLO and events.
        # ----------------------------------------------------

        update_video_job(
            job_id,
            stage="Analyzing video with Qwen2.5-VL...",
            message="Analyzing video with Qwen2.5-VL...",
            progress=70
        )

        try:

            vlm_analysis = analyze_construction_image(
                str(key_frame_path),
                detection_result,
                events
            )

            if not isinstance(vlm_analysis, dict):
                raise ValueError(
                    "Qwen returned an unexpected analysis format."
                )

            vlm_analysis.setdefault(
                "summary",
                "Video inspection analysis completed."
            )

            vlm_analysis.setdefault("observations", [])
            vlm_analysis.setdefault("recommendations", [])

            vlm_analysis["ai_analysis_available"] = True

        except Exception as qwen_error:

            print()
            print("=" * 60)
            print("QWEN VIDEO ANALYSIS UNAVAILABLE")
            print("=" * 60)
            print(qwen_error)
            print(
                "Continuing with YOLO detection and inspection events."
            )
            print("=" * 60)

            vlm_analysis = {
                "summary": (
                    "YOLO video detection completed, but "
                    "Qwen2.5-VL analysis was unavailable. "
                    "Review the annotated video and detected "
                    "objects before making safety decisions."
                ),
                "observations": [
                    {
                        "description": (
                            "AI visual analysis could not be completed. "
                            "The detections and safety events below "
                            "are generated by the object detector."
                        )
                    }
                ],
                "recommendations": [
                    (
                        "Manually verify the detected objects "
                        "and PPE alerts."
                    ),
                    (
                        "Review the annotated video before "
                        "confirming any safety violation."
                    )
                ],
                "ai_analysis_available": False,
                "ai_analysis_error": str(qwen_error)
            }

        save_json(
            vlm_analysis,
            RESULT_FOLDER / "video_vlm_result.json"
        )

        update_video_job(
            job_id,
            vlm_analysis=vlm_analysis,
            stage="Video analysis completed.",
            message=(
                "Video analysis completed."
                if vlm_analysis.get("ai_analysis_available", True)
                else "Detection completed; AI analysis unavailable."
            ),
            progress=85
        )

        # ----------------------------------------------------
        # STEP 6: GENERATE PDF REPORT
        # ----------------------------------------------------

        update_video_job(
            job_id,
            stage="Generating inspection report...",
            message="Generating inspection report...",
            progress=90
        )

        report_filename = (
            "video_inspection_report_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
            + "_"
            + job_id[:8]
            + ".pdf"
        )

        report_path = REPORT_FOLDER / report_filename

        annotated_video_path = (
            VIDEO_RESULT_FOLDER / "annotated_video.mp4"
        )

        # Pass a separate result dictionary to the report generator.
        # This allows the video PDF to use tracked counts when
        # available without modifying the original video results.
        video_report_data = dict(detection_result)

        video_report_data["counts"] = detection_result.get(
            "unique_counts",
            detection_result.get("counts", {})
        )

        generate_pdf_report(
            output_path=str(report_path),
            detection_result=video_report_data,
            events=events,
            vlm_analysis=vlm_analysis,
            key_frame_path=str(key_frame_path),
            annotated_video_path=(
                str(annotated_video_path)
                if annotated_video_path.exists()
                else None
            )
        )

        if not report_path.exists():
            raise RuntimeError(
                "The PDF report was not created."
            )

        # ----------------------------------------------------
        # STEP 7: COMPLETE VIDEO INSPECTION
        # ----------------------------------------------------

        update_video_job(
            job_id,
            status="completed",
            stage="Video inspection completed.",
            message=(
                "Video inspection completed successfully."
                if vlm_analysis.get("ai_analysis_available", True)
                else (
                    "Video detection and report completed. "
                    "Qwen analysis was unavailable."
                )
            ),
            progress=100,
            report=report_filename,
            report_name=report_filename,
            annotated_video=(
                "annotated_video.mp4"
                if annotated_video_path.exists()
                else None
            ),
            key_frame="video_key_frame.jpg"
        )

        print()
        print("=" * 60)
        print("VIDEO INSPECTION COMPLETED")
        print("=" * 60)
        print(f"Job ID: {job_id}")
        print(f"Report: {report_path}")
        print(
            "Qwen analysis available:",
            vlm_analysis.get("ai_analysis_available", True)
        )
        print("=" * 60)

    except Exception as error:

        print()
        print("=" * 60)
        print("VIDEO INSPECTION ERROR")
        print("=" * 60)
        print(error)
        print("=" * 60)

        update_video_job(
            job_id,
            status="error",
            stage="Video inspection failed.",
            message=str(error),
            progress=0,
            error=str(error)
        )

# ============================================================
# VIDEO STATUS
# ============================================================

@app.route("/video/status/<job_id>")
def video_status(job_id):

    if job_id not in video_jobs:
        return jsonify({
            "status": "error",
            "message": "Job not found."
        }), 404

    return jsonify(video_jobs[job_id])

# ============================================================
# VIDEO RESULT
# ============================================================

@app.route("/video/result/<job_id>")
def video_result(job_id):

    if job_id not in video_jobs:
        return "Video job not found.", 404

    job = video_jobs[job_id]

    if job.get("status") != "completed":
        return redirect(
            url_for("video_processing", job_id=job_id)
        )

    return render_template(
        "video_result.html",
        job=job,
        job_id=job_id,
        detection=job.get("detection_result", {}),
        events=job.get("events", {}),
        vlm=job.get("vlm_analysis", {}),
        annotated_video_exists=(
            job.get("annotated_video") is not None
            and (
                VIDEO_RESULT_FOLDER / "annotated_video.mp4"
            ).exists()
        ),
        key_frame_exists=(
            job.get("key_frame") is not None
            and (
                RESULT_FOLDER / "video_key_frame.jpg"
            ).exists()
        ),
        report_exists=(
            job.get("report") is not None
            and (
                REPORT_FOLDER / job.get("report")
            ).exists()
        )
    )

# ============================================================
# VIDEO OUTPUT
# ============================================================

@app.route("/video/output/<filename>")
def video_output(filename):

    return send_from_directory(
        VIDEO_RESULT_FOLDER,
        filename
    )

# ============================================================
# VIDEO KEY FRAME
# ============================================================

@app.route("/video/key-frame")
def video_key_frame():

    return send_from_directory(
        RESULT_FOLDER,
        "video_key_frame.jpg"
    )

# ============================================================
# VIDEO REPORT
# ============================================================

@app.route("/video/report")
def video_report():

    job_id = request.args.get("job_id")

    if job_id and job_id in video_jobs:

        report_name = video_jobs[job_id].get("report")

        if report_name:

            report_path = REPORT_FOLDER / report_name

            if report_path.exists():
                return send_from_directory(
                    REPORT_FOLDER,
                    report_name,
                    as_attachment=True
                )

    old_report = RESULT_FOLDER / "video_inspection_report.pdf"

    if old_report.exists():
        return send_from_directory(
            RESULT_FOLDER,
            old_report.name,
            as_attachment=True
        )

    return "Video report not found.", 404

# ============================================================
# IMAGE REPORT
# ============================================================

@app.route("/report/<filename>")
def image_report(filename):

    report_path = REPORT_FOLDER / filename

    if not report_path.exists():
        return "Report not found.", 404

    return send_from_directory(
        REPORT_FOLDER,
        filename,
        as_attachment=True
    )

# ============================================================
# IMAGE ANNOTATED OUTPUT
# ============================================================

@app.route("/results/<path:filename>")
def results_file(filename):

    return send_from_directory(
        RESULT_FOLDER,
        filename
    )

# ============================================================
# HISTORY
# ============================================================

@app.route("/history")
def history():

    reports = []

    if REPORT_FOLDER.exists():

        for file in sorted(
            REPORT_FOLDER.glob("*.pdf"),
            key=lambda x: x.stat().st_mtime,
            reverse=True
        ):

            reports.append({
                "name": file.name,
                "timestamp": datetime.fromtimestamp(
                    file.stat().st_mtime
                ).strftime("%Y-%m-%d %H:%M:%S")
            })

    return render_template(
        "history.html",
        reports=reports
    )

# ============================================================
# LIVE WEBCAM PAGE
# ============================================================

@app.route("/webcam")
def webcam_page():

    return render_template("webcam.html")

# ============================================================
# LIVE WEBCAM DETECTION
# ============================================================

@app.route("/webcam/detect", methods=["POST"])
def webcam_detect():

    try:

        frame_file = request.files.get("frame")

        if frame_file is None:
            return jsonify({
                "success": False,
                "message": "No frame received."
            }), 400

        image_bytes = frame_file.read()

        if not image_bytes:
            return jsonify({
                "success": False,
                "message": "Empty frame received."
            }), 400

        numpy_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        frame = cv2.imdecode(
            numpy_array,
            cv2.IMREAD_COLOR
        )

        if frame is None:
            return jsonify({
                "success": False,
                "message": "Could not decode webcam frame."
            }), 400

        # YOLO DETECTION

        with webcam_model_lock:

            model = get_webcam_model()

            results = model.predict(
                source=frame,
                conf=0.25,
                verbose=False
            )

        result = results[0]

        annotated_frame = result.plot()

        # COUNTS

        counts = {}
        detections = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0].item())
                class_name = model.names[class_id]
                confidence = float(box.conf[0].item())

                bbox = box.xyxy[0].tolist()

                bbox = [
                    round(float(value), 2)
                    for value in bbox
                ]

                counts[class_name] = (
                    counts.get(class_name, 0) + 1
                )

                detections.append({
                    "class": class_name,
                    "confidence": round(confidence, 4),
                    "bbox": bbox
                })

        # ENCODE ANNOTATED FRAME

        success, buffer = cv2.imencode(
            ".jpg",
            annotated_frame,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                80
            ]
        )

        if not success:
            return jsonify({
                "success": False,
                "message": "Could not encode annotated frame."
            }), 500

        encoded_image = base64.b64encode(
            buffer.tobytes()
        ).decode("utf-8")

        return jsonify({
            "success": True,
            "image": "data:image/jpeg;base64," + encoded_image,
            "counts": counts,
            "detections": detections
        })

    except Exception as error:

        print()
        print("=" * 60)
        print("WEBCAM DETECTION ERROR")
        print("=" * 60)
        print(error)
        print("=" * 60)

        return jsonify({
            "success": False,
            "message": str(error)
        }), 500

# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/health")
def health():

    return jsonify({
        "status": "ok",
        "application": (
            "GenAI-Powered Automated "
            "Construction Inspection System"
        ),
        "time": datetime.now().isoformat(),
        "modules": {
            "image": True,
            "video": True,
            "webcam": True
        }
    })

# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 60)
    print("CONSTRUCTION INSPECTION SYSTEM")
    print("=" * 60)
    print()
    print("Starting Flask server...")
    print()
    print("Open in browser:")
    print("http://127.0.0.1:5000")
    print()
    print("Available modules:")
    print("  Image  : http://127.0.0.1:5000/")
    print("  Video  : http://127.0.0.1:5000/video")
    print("  Webcam : http://127.0.0.1:5000/webcam")
    print()
    print("=" * 60)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )
