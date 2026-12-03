from datetime import datetime
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch


def _safe_text(item):
    """
    Convert Qwen observation items into readable text.
    Qwen may return either strings or dictionaries.
    """

    if isinstance(item, str):
        return item

    if isinstance(item, dict):

        description = item.get("description")

        if description:
            count = item.get("count")

            if count is not None:
                return f"{description} (Count: {count})"

            return description

        return ", ".join(
            f"{key}: {value}"
            for key, value in item.items()
        )

    return str(item)


def _add_bullet_section(
    story,
    title,
    items,
    styles
):

    story.append(
        Paragraph(
            title,
            styles["Heading2"]
        )
    )

    if not items:

        story.append(
            Paragraph(
                "No observations recorded.",
                styles["BodyText"]
            )
        )

    else:

        for item in items:

            text = _safe_text(item)

            story.append(
                Paragraph(
                    f"• {text}",
                    styles["BodyText"]
                )
            )

            story.append(
                Spacer(1, 5)
            )

    story.append(
        Spacer(1, 10)
    )


def generate_pdf_report(
    output_path,
    detection_result,
    events,
    vlm_analysis,
    key_frame_path=None,
    annotated_video_path=None,
    annotated_image_path=None
):

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            fontSize=20,
            leading=24,
            spaceAfter=10
        )
    )

    styles.add(
        ParagraphStyle(
            name="ReportSubtitle",
            parent=styles["Normal"],
            alignment=TA_CENTER,
            fontSize=10,
            leading=14,
            textColor=colors.grey
        )
    )

    document = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    story = []

    # =====================================================
    # TITLE
    # =====================================================

    story.append(
        Paragraph(
            "Automated Construction Site",
            styles["ReportTitle"]
        )
    )

    story.append(
        Paragraph(
            "Inspection Report",
            styles["ReportTitle"]
        )
    )

    story.append(
        Paragraph(
            f"Generated: "
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            styles["ReportSubtitle"]
        )
    )

    story.append(
        Spacer(1, 20)
    )

    # =====================================================
    # SUMMARY
    # =====================================================

    story.append(
        Paragraph(
            "Inspection Summary",
            styles["Heading2"]
        )
    )

    summary = vlm_analysis.get(
        "summary",
        "No summary available."
    )

    story.append(
        Paragraph(
            _safe_text(summary),
            styles["BodyText"]
        )
    )

    story.append(
        Spacer(1, 15)
    )

    # =====================================================
    # DETECTED OBJECTS
    # =====================================================

    story.append(
        Paragraph(
            "Detected Objects",
            styles["Heading2"]
        )
    )

    table_data = [
        ["Object", "Count"]
    ]

    for name, count in detection_result.get(
        "counts",
        {}
    ).items():

        table_data.append(
            [
                str(name),
                str(count)
            ]
        )

    table = Table(
        table_data,
        colWidths=[
            4 * inch,
            1.5 * inch
        ]
    )

    table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#1261A0")
            ),
            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white
            ),
            (
                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold"
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.grey
            ),
            (
                "PADDING",
                (0, 0),
                (-1, -1),
                7
            )
        ])
    )

    story.append(table)

    story.append(
        Spacer(1, 20)
    )

    # =====================================================
    # INSPECTION EVENTS
    # =====================================================

    story.append(
        Paragraph(
            "Inspection Events",
            styles["Heading2"]
        )
    )

    event_list = events.get(
        "events",
        []
    )

    if not event_list:

        story.append(
            Paragraph(
                "No inspection events detected.",
                styles["BodyText"]
            )
        )

    else:

        event_table = [
            [
                "Severity",
                "Event",
                "Description"
            ]
        ]

        for event in event_list:

            event_table.append(
                [
                    str(
                        event.get(
                            "severity",
                            "INFO"
                        )
                    ),
                    str(
                        event.get(
                            "event",
                            ""
                        )
                    ),
                    str(
                        event.get(
                            "description",
                            ""
                        )
                    )
                ]
            )

        event_table_obj = Table(
            event_table,
            colWidths=[
                0.9 * inch,
                2.0 * inch,
                3.0 * inch
            ]
        )

        event_table_obj.setStyle(
            TableStyle([
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#1261A0")
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white
                ),
                (
                    "FONTNAME",
                    (0, 0),
                    (-1, 0),
                    "Helvetica-Bold"
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.grey
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "TOP"
                ),
                (
                    "PADDING",
                    (0, 0),
                    (-1, -1),
                    6
                )
            ])
        )

        story.append(event_table_obj)

    story.append(
        Spacer(1, 20)
    )

    # =====================================================
    # PPE
    # =====================================================

    _add_bullet_section(
        story,
        "PPE Observations",
        vlm_analysis.get(
            "ppe_observations",
            []
        ),
        styles
    )

    # =====================================================
    # WORKERS
    # =====================================================

    _add_bullet_section(
        story,
        "Worker Observations",
        vlm_analysis.get(
            "worker_observations",
            []
        ),
        styles
    )

    # =====================================================
    # EQUIPMENT
    # =====================================================

    _add_bullet_section(
        story,
        "Equipment Observations",
        vlm_analysis.get(
            "equipment_observations",
            []
        ),
        styles
    )

    # =====================================================
    # SITE
    # =====================================================

    _add_bullet_section(
        story,
        "Site Observations",
        vlm_analysis.get(
            "site_observations",
            []
        ),
        styles
    )

    # =====================================================
    # SAFETY
    # =====================================================

    _add_bullet_section(
        story,
        "Potential Safety Observations",
        vlm_analysis.get(
            "potential_safety_observations",
            []
        ),
        styles
    )

    # =====================================================
    # RECOMMENDATIONS
    # =====================================================

    _add_bullet_section(
        story,
        "Recommendations",
        vlm_analysis.get(
            "recommendations",
            []
        ),
        styles
    )

    # =====================================================
    # VISUAL EVIDENCE
    # =====================================================

    story.append(
        Paragraph(
            "Visual Inspection Evidence",
            styles["Heading2"]
        )
    )

    story.append(
        Spacer(1, 10)
    )

    # -----------------------------------------------------
    # IMAGE ANNOTATION
    # -----------------------------------------------------

    if (
        annotated_image_path
        and Path(annotated_image_path).exists()
    ):

        story.append(
            Paragraph(
                "YOLO Annotated Image",
                styles["Heading3"]
            )
        )

        try:

            annotated_image = Image(
                annotated_image_path,
                width=6.5 * inch,
                height=4.5 * inch
            )

            annotated_image.hAlign = "CENTER"

            story.append(
                annotated_image
            )

            story.append(
                Spacer(1, 15)
            )

        except Exception as error:

            story.append(
                Paragraph(
                    f"Could not embed annotated image: {error}",
                    styles["BodyText"]
                )
            )

    # -----------------------------------------------------
    # VIDEO KEY FRAME
    # -----------------------------------------------------

    if (
        key_frame_path
        and Path(key_frame_path).exists()
    ):

        story.append(
            Paragraph(
                "YOLO Annotated Video Frame",
                styles["Heading3"]
            )
        )

        try:

            key_frame = Image(
                key_frame_path,
                width=6.5 * inch,
                height=3.65 * inch
            )

            key_frame.hAlign = "CENTER"

            story.append(
                key_frame
            )

            story.append(
                Spacer(1, 12)
            )

        except Exception as error:

            story.append(
                Paragraph(
                    f"Could not embed video frame: {error}",
                    styles["BodyText"]
                )
            )

    # -----------------------------------------------------
    # ANNOTATED VIDEO
    # -----------------------------------------------------

    if (
        annotated_video_path
        and Path(annotated_video_path).exists()
    ):

        story.append(
            Paragraph(
                "Annotated Video Evidence",
                styles["Heading3"]
            )
        )

        story.append(
            Paragraph(
                "The complete frame-by-frame YOLO "
                "annotated video was generated during "
                "video inspection.",
                styles["BodyText"]
            )
        )

        story.append(
            Spacer(1, 5)
        )

        story.append(
            Paragraph(
                f"Annotated video file: "
                f"{annotated_video_path}",
                styles["BodyText"]
            )
        )

        story.append(
            Spacer(1, 15)
        )

    # =====================================================
    # FOOTER
    # =====================================================

    story.append(
        Spacer(1, 20)
    )

    story.append(
        Paragraph(
            "Generated by GenAI-Powered Automated "
            "Construction Inspection System",
            styles["ReportSubtitle"]
        )
    )

    document.build(story)

    return output_path