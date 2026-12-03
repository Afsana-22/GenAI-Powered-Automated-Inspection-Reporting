from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    send_from_directory,
    jsonify
)

from pathlib import Path
from datetime import datetime
import json
import uuid
import threading


# ============================================================
# FLASK APPLICATION
# ============================================================

app = Flask(__name__)
app.secret_key = "construction-inspection-secret-key"


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "uploads"

IMAGE_UPLOAD_FOLDER = UPLOAD_FOLDER / "images"
VIDEO_UPLOAD_FOLDER = UPLOAD_FOLDER / "videos"

RESULT_FOLDER = BASE_DIR / "results"

VIDEO_RESULT_FOLDER = RESULT_FOLDER / "videos"
REPORT_FOLDER = RESULT_FOLDER / "reports"


# ============================================================
# CREATE FOLDERS
# ============================================================

IMAGE_UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
VIDEO_UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

RESULT_FOLDER.mkdir(parents=True, exist_ok=True)
VIDEO_RESULT_FOLDER.mkdir(parents=True, exist_ok=True)
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)


# ============================================================
# ALLOWED FILE TYPES
# ============================================================

ALLOWED_IMAGE_EXTENSIONS = {
    "jpg", "jpeg", "png", "webp"
}

ALLOWED_VIDEO_EXTENSIONS = {
    "mp4", "avi", "mov", "mkv"
}


# ============================================================
# VIDEO JOB STATUS
# ============================================================

VIDEO_JOBS = {}


# ============================================================
# HELPERS
# ============================================================

def allowed_file(filename, allowed_extensions):

    if not filename:
        return False

    extension = Path(filename).suffix.lower().replace(".", "")

    return extension in allowed_extensions


def unique_filename(filename):

    extension = Path(filename).suffix.lower()

    return f"{uuid.uuid4().hex}{extension}"


def load_json(filepath, default=None):

    if default is None:
        default = {}

    if not filepath.exists():
        return default

    try:

        with open(
            filepath,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    except Exception as error:

        print(
            f"JSON loading warning: {error}"
        )

        return default


def save_json(data, filepath):

    with open(
        filepath,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


# ============================================================
# HOME
# ============================================================

@app.route("/")
def index():

    return render_template(
        "index.html"
    )


# ============================================================
# IMAGE INSPECTION
# ============================================================

@app.route("/analyze", methods=["POST"])
def analyze():

    if "image" not in request.files:

        flash("Please select an image.")

        return redirect(
            url_for("index")
        )

    image = request.files["image"]

    if image.filename == "":

        flash("Please select an image.")

        return redirect(
            url_for("index")
        )

    if not allowed_file(
        image.filename,
        ALLOWED_IMAGE_EXTENSIONS
    ):

        flash(
            "Invalid image format. "
            "Use JPG, JPEG, PNG or WEBP."
        )

        return redirect(
            url_for("index")
        )

    try:

        filename = unique_filename(
            image.filename
        )

        image_path = (
            IMAGE_UPLOAD_FOLDER / filename
        )

        image.save(
            str(image_path)
        )

        print()
        print("=" * 70)
        print("IMAGE INSPECTION")
        print("=" * 70)

        # ----------------------------------------------------
        # YOLO
        # ----------------------------------------------------

        from scripts.detector import (
            ConstructionDetector
        )

        detector = ConstructionDetector()

        detection_result = detector.detect(
            str(image_path)
        )

        # ----------------------------------------------------
        # EVENTS
        # ----------------------------------------------------

        try:

            from scripts.event_engine import (
                InspectionEventEngine
            )

            engine = InspectionEventEngine()

            event_result = (
                engine.generate_events(
                    detection_result
                )
            )

        except Exception as error:

            print(
                "Event engine warning:",
                error
            )

            event_result = {
                "events": []
            }

        # ----------------------------------------------------
        # QWEN
        # ----------------------------------------------------

        try:

            from scripts.vlm_analyzer import (
                analyze_construction_image
            )

            vlm_result = (
                analyze_construction_image(
                    str(image_path),
                    detection_result,
                    event_result
                )
            )

        except Exception as error:

            print(
                "VLM warning:",
                error
            )

            vlm_result = {
                "summary":
                    "Qwen2.5-VL analysis unavailable.",
                "error":
                    str(error)
            }

        # ----------------------------------------------------
        # SAVE JSON FILES
        # ----------------------------------------------------

        save_json(
            detection_result,
            RESULT_FOLDER /
            f"detection_{uuid.uuid4().hex[:10]}.json"
        )

        save_json(
            event_result,
            RESULT_FOLDER /
            f"events_{uuid.uuid4().hex[:10]}.json"
        )

        save_json(
            vlm_result,
            RESULT_FOLDER /
            f"vlm_{uuid.uuid4().hex[:10]}.json"
        )

        # ----------------------------------------------------
        # REPORT
        # ----------------------------------------------------

        report_name = (
            "inspection_report_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        )

        report_path = (
            REPORT_FOLDER / report_name
        )

        report_available = False

        try:

            from scripts.report_generator import (
                generate_pdf_report
            )

            generate_pdf_report(
                str(report_path),
                detection_result,
                event_result,
                vlm_result
            )

            report_available = (
                report_path.exists()
            )

        except Exception as error:

            print(
                "Report warning:",
                error
            )

        # ----------------------------------------------------
        # ANNOTATED IMAGE
        # ----------------------------------------------------

        annotated_image = (
            RESULT_FOLDER /
            "annotated_inspection_image.jpg"
        )

        return render_template(
            "result.html",
            detection=detection_result,
            events=event_result,
            vlm=vlm_result,
            annotated_image_exists=
                annotated_image.exists(),
            report_available=
                report_available,
            report_name=
                report_name,
            original_image=
                filename
        )

    except Exception as error:

        print(
            "IMAGE INSPECTION ERROR:",
            error
        )

        flash(
            f"Image inspection failed: {error}"
        )

        return redirect(
            url_for("index")
        )


# ============================================================
# ORIGINAL IMAGE
# ============================================================

@app.route("/image/original/<filename>")
def image_original(filename):

    image_path = (
        IMAGE_UPLOAD_FOLDER / filename
    )

    if not image_path.exists():

        return (
            "Original image not found.",
            404
        )

    return send_from_directory(
        str(IMAGE_UPLOAD_FOLDER),
        filename
    )


# ============================================================
# ANNOTATED IMAGE
# ============================================================

@app.route("/image/output")
def image_output():

    image_path = (
        RESULT_FOLDER /
        "annotated_inspection_image.jpg"
    )

    if not image_path.exists():

        return (
            "Annotated image not found.",
            404
        )

    return send_from_directory(
        str(RESULT_FOLDER),
        "annotated_inspection_image.jpg"
    )


# ============================================================
# IMAGE REPORT
# ============================================================

@app.route("/reports/<filename>")
def reports(filename):

    report_path = (
        REPORT_FOLDER / filename
    )

    if not report_path.exists():

        return (
            "Report not found.",
            404
        )

    return send_from_directory(
        str(REPORT_FOLDER),
        filename
    )


# ============================================================
# VIDEO UPLOAD PAGE
# ============================================================

@app.route("/video", methods=["GET", "POST"])
def video_inspection():

    # --------------------------------------------------------
    # GET
    # --------------------------------------------------------

    if request.method == "GET":

        return render_template(
            "video.html"
        )

    # --------------------------------------------------------
    # CHECK VIDEO
    # --------------------------------------------------------

    if "video" not in request.files:

        flash(
            "Please select a video."
        )

        return redirect(
            url_for("video_inspection")
        )

    video = request.files["video"]

    if video.filename == "":

        flash(
            "Please select a video."
        )

        return redirect(
            url_for("video_inspection")
        )

    if not allowed_file(
        video.filename,
        ALLOWED_VIDEO_EXTENSIONS
    ):

        flash(
            "Invalid video format. "
            "Use MP4, AVI, MOV or MKV."
        )

        return redirect(
            url_for("video_inspection")
        )

    try:

        # ----------------------------------------------------
        # SAVE VIDEO
        # ----------------------------------------------------

        filename = unique_filename(
            video.filename
        )

        video_path = (
            VIDEO_UPLOAD_FOLDER / filename
        )

        video.save(
            str(video_path)
        )

        # ----------------------------------------------------
        # CREATE JOB
        # ----------------------------------------------------

        job_id = uuid.uuid4().hex

        VIDEO_JOBS[job_id] = {

            "status": "starting",

            "progress": 0,

            "message":
                "Video uploaded. Preparing inspection...",

            "error": None
        }

        # ----------------------------------------------------
        # START BACKGROUND THREAD
        # ----------------------------------------------------

        thread = threading.Thread(

            target=run_video_job,

            args=(
                job_id,
                str(video_path)
            ),

            daemon=True
        )

        thread.start()

        # ----------------------------------------------------
        # SEND USER TO PROCESSING PAGE
        # ----------------------------------------------------

        return redirect(
            url_for(
                "video_processing",
                job_id=job_id
            )
        )

    except Exception as error:

        print(
            "VIDEO UPLOAD ERROR:",
            error
        )

        flash(
            f"Video upload failed: {error}"
        )

        return redirect(
            url_for("index")
        )


# ============================================================
# BACKGROUND VIDEO PROCESSING
# ============================================================

def run_video_job(job_id, video_path):

    try:

        VIDEO_JOBS[job_id] = {

            "status": "processing",

            "progress": 10,

            "message":
                "Loading YOLO model...",

            "error": None
        }

        # ----------------------------------------------------
        # EXISTING WORKING VIDEO PIPELINE
        # ----------------------------------------------------

        from scripts.video_inspection import (
            process_video
        )

        VIDEO_JOBS[job_id] = {

            "status": "processing",

            "progress": 20,

            "message":
                "Processing video with YOLO...",

            "error": None
        }

        detection_result = process_video(
            video_path
        )

        VIDEO_JOBS[job_id] = {

            "status": "processing",

            "progress": 70,

            "message":
                "Preparing inspection results...",

            "error": None
        }

        # ----------------------------------------------------
        # EXISTING OUTPUTS
        # ----------------------------------------------------

        annotated_video = (
            VIDEO_RESULT_FOLDER /
            "annotated_video.mp4"
        )

        if not annotated_video.exists():

            raise RuntimeError(
                "Annotated video was not created."
            )

        # ----------------------------------------------------
        # VIDEO EVENTS
        # ----------------------------------------------------

        video_events = (
            RESULT_FOLDER /
            "video_events.json"
        )

        if not video_events.exists():

            VIDEO_JOBS[job_id] = {

                "status": "processing",

                "progress": 75,

                "message":
                    "Generating safety events...",

                "error": None
            }

        # ----------------------------------------------------
        # CHECK EXISTING QWEN RESULT
        # ----------------------------------------------------

        video_vlm = (
            RESULT_FOLDER /
            "video_vlm_result.json"
        )

        video_report = (
            RESULT_FOLDER /
            "video_inspection_report.pdf"
        )

        # ----------------------------------------------------
        # FINISHED
        # ----------------------------------------------------

        VIDEO_JOBS[job_id] = {

            "status": "completed",

            "progress": 100,

            "message":
                "Video inspection completed successfully.",

            "error": None
        }

        print(
            f"Video job {job_id} completed."
        )

    except Exception as error:

        print()
        print(
            f"VIDEO JOB {job_id} ERROR:"
        )

        print(error)

        VIDEO_JOBS[job_id] = {

            "status": "error",

            "progress": 0,

            "message":
                "Video inspection failed.",

            "error":
                str(error)
        }


# ============================================================
# VIDEO PROCESSING PAGE
# ============================================================

@app.route("/video/processing/<job_id>")
def video_processing(job_id):

    if job_id not in VIDEO_JOBS:

        flash(
            "Video processing job not found."
        )

        return redirect(
            url_for("index")
        )

    return render_template(
        "video_processing.html",
        job_id=job_id
    )


# ============================================================
# VIDEO JOB STATUS API
# ============================================================

@app.route("/video/status/<job_id>")
def video_status(job_id):

    job = VIDEO_JOBS.get(job_id)

    if job is None:

        return jsonify({

            "status": "error",

            "progress": 0,

            "message":
                "Job not found.",

            "error":
                "Invalid job ID."
        }), 404

    return jsonify(job)


# ============================================================
# VIDEO RESULT
# ============================================================

@app.route("/video/result/<job_id>")
def video_result(job_id):

    annotated_video = (
        VIDEO_RESULT_FOLDER /
        "annotated_video.mp4"
    )

    detection_json = (
        RESULT_FOLDER /
        "video_detection_result.json"
    )

    events_json = (
        RESULT_FOLDER /
        "video_events.json"
    )

    vlm_json = (
        RESULT_FOLDER /
        "video_vlm_result.json"
    )

    key_frame = (
        RESULT_FOLDER /
        "video_key_frame.jpg"
    )

    video_report = (
        RESULT_FOLDER /
        "video_inspection_report.pdf"
    )

    detection = load_json(
        detection_json,
        default={}
    )

    events = load_json(
        events_json,
        default={}
    )

    vlm = load_json(
        vlm_json,
        default={}
    )

    return render_template(

        "video_result.html",

        video_name=
            "Construction Inspection Video",

        detection=
            detection,

        events=
            events,

        vlm=
            vlm,

        annotated_video_exists=
            annotated_video.exists(),

        key_frame_exists=
            key_frame.exists(),

        report_exists=
            video_report.exists()
    )


# ============================================================
# VIDEO PAGE
# ============================================================

@app.route("/video/page")
def video_page():

    return render_template(
        "video.html"
    )


# ============================================================
# ANNOTATED VIDEO
# ============================================================

@app.route("/video/output")
def video_output():

    video_path = (
        VIDEO_RESULT_FOLDER /
        "annotated_video.mp4"
    )

    if not video_path.exists():

        return (
            "Annotated video not found.",
            404
        )

    return send_from_directory(

        str(VIDEO_RESULT_FOLDER),

        "annotated_video.mp4",

        mimetype="video/mp4"
    )


# ============================================================
# VIDEO KEY FRAME
# ============================================================

@app.route("/video/key-frame")
def video_key_frame():

    key_frame = (
        RESULT_FOLDER /
        "video_key_frame.jpg"
    )

    if not key_frame.exists():

        return (
            "Video key frame not found.",
            404
        )

    return send_from_directory(

        str(RESULT_FOLDER),

        "video_key_frame.jpg"
    )


# ============================================================
# VIDEO REPORT
# ============================================================

@app.route("/video/report")
def video_report():

    report_path = (
        RESULT_FOLDER /
        "video_inspection_report.pdf"
    )

    if not report_path.exists():

        return (
            "Video inspection report not found.",
            404
        )

    return send_from_directory(

        str(RESULT_FOLDER),

        "video_inspection_report.pdf",

        mimetype="application/pdf"
    )


# ============================================================
# VIDEO DETECTION JSON
# ============================================================

@app.route("/video/detection-json")
def video_detection_json():

    detection_json = (
        RESULT_FOLDER /
        "video_detection_result.json"
    )

    if not detection_json.exists():

        return (
            "Video detection JSON not found.",
            404
        )

    return send_from_directory(

        str(RESULT_FOLDER),

        "video_detection_result.json",

        mimetype="application/json"
    )


# ============================================================
# HISTORY
# ============================================================

@app.route("/history")
def history():

    reports = []

    for report in REPORT_FOLDER.glob("*.pdf"):

        reports.append({

            "name":
                report.name,

            "timestamp":
                datetime.fromtimestamp(
                    report.stat().st_mtime
                ).strftime(
                    "%d-%m-%Y %H:%M"
                )
        })

    reports.sort(

        key=lambda x:
            x["timestamp"],

        reverse=True
    )

    return render_template(

        "history.html",

        reports=reports
    )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/health")
def health():

    return jsonify({

        "status":
            "running",

        "application":
            "Construction Safety AI",

        "image_pipeline":
            "enabled",

        "video_pipeline":
            "enabled",

        "annotated_image":
            "enabled",

        "annotated_video":
            "enabled",

        "reports":
            "enabled",

        "timestamp":
            datetime.now().isoformat()
    })


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    print()

    print("=" * 70)

    print(
        "CONSTRUCTION SAFETY AI"
    )

    print(
        "GenAI-Powered Automated Inspection Reporting"
    )

    print("=" * 70)

    print()

    print(
        "Image inspection: ENABLED"
    )

    print(
        "Video inspection: ENABLED"
    )

    print(
        "Background processing: ENABLED"
    )

    print(
        "Annotated image: ENABLED"
    )

    print(
        "Annotated video: ENABLED"
    )

    print(
        "Inspection reports: ENABLED"
    )

    print()

    print(
        "Open browser:"
    )

    print(
        "http://127.0.0.1:5000"
    )

    print()

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=False,

        threaded=True
    )