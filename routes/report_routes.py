from datetime import datetime, timezone

from flask import (
    Blueprint,
    current_app,
    jsonify,
    send_file,
    session
)

from services.report_service import ReportService


# =========================================================
# REPORT BLUEPRINT
# =========================================================

report_bp = Blueprint(

    "report",

    __name__,

    url_prefix="/api/report"

)


# =========================================================
# GENERATE PDF REPORT
# =========================================================

@report_bp.get("/<analysis_id>/pdf")
def download_pdf_report(analysis_id):

    owner_id = session.get("owner_id")

    if not owner_id:

        return jsonify({

            "success": False,

            "error": "Analysis not found or expired."

        }), 404

    session_service = current_app.extensions[
        "analysis_sessions"
    ]

    analysis = session_service.get(

        analysis_id,

        owner_id

    )

    if analysis is None:

        return jsonify({

            "success": False,

            "error": (
                "Analysis not found or expired. "
                "Please analyze the images again."
            )

        }), 404

    try:

        report_service = ReportService()

        pdf_buffer = report_service.generate_pdf(
            analysis
        )

        timestamp = datetime.now(

            timezone.utc

        ).strftime("%Y%m%d_%H%M%S")

        filename = (
            f"GeoReason_Report_{timestamp}.pdf"
        )

        response = send_file(

            pdf_buffer,

            mimetype="application/pdf",

            as_attachment=True,

            download_name=filename,

            max_age=0

        )

        response.headers["Cache-Control"] = (
            "private, no-store"
        )

        return response

    except Exception:

        current_app.logger.exception(
            "PDF report generation failed."
        )

        return jsonify({

            "success": False,

            "error": (
                "Unable to generate the PDF report."
            )

        }), 500