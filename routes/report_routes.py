from flask import (
    Blueprint,
    Response,
    current_app,
    jsonify,
    request,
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


@report_bp.get("/<analysis_id>")
def export_report(analysis_id):
    """Export the analysis session as JSON or downloadable Markdown."""

    owner_id = session.get("owner_id")

    if not owner_id:
        return jsonify({
            "success": False,
            "error": "No active analysis session."
        }), 404

    session_service = current_app.extensions["analysis_sessions"]
    analysis = session_service.get(analysis_id, owner_id)

    if analysis is None:
        return jsonify({
            "success": False,
            "error": "Analysis not found or expired."
        }), 404

    fmt = request.args.get("format", "json").strip().lower()

    if fmt == "markdown":
        md = ReportService.build_markdown_report(analysis_id, analysis)
        return Response(
            md,
            mimetype="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="georeason_{analysis_id[:8]}.md"'
                ),
                "Cache-Control": "no-store",
            }
        )

    payload = ReportService.build_json_report(analysis_id, analysis)
    response = jsonify({"success": True, "report": payload})
    response.headers["Cache-Control"] = "no-store"
    return response
