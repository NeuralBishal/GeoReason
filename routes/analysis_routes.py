import secrets
import time

from datetime import date

from flask import (
    Blueprint,
    request,
    jsonify,
    current_app,
    session
)

from core.evidence_fusion import EvidenceFusion

from utils.image_utils import (
    process_image_pair,
    generate_overlay,
    generate_visualizations
)

from utils.validators import ImageValidationError

from services.response_service import ResponseService


# =========================================================
# ANALYSIS BLUEPRINT
# =========================================================

analysis_bp = Blueprint(

    "analysis",

    __name__,

    url_prefix="/api"

)


# =========================================================
# BROWSER SESSION IDENTIFICATION
# =========================================================

def get_owner_id():

    if "owner_id" not in session:

        session["owner_id"] = secrets.token_hex(16)

    return session["owner_id"]


# =========================================================
# VALIDATE OPTIONAL METADATA
# =========================================================

def validate_metadata():

    before_date = request.form.get(
        "before_date",
        ""
    ).strip()

    after_date = request.form.get(
        "after_date",
        ""
    ).strip()

    location = request.form.get(
        "location",
        ""
    ).strip()

    report_text = request.form.get(
        "report_text",
        ""
    ).strip()

    if len(location) > 150:

        raise ImageValidationError(
            "Location must not exceed 150 characters."
        )

    if len(report_text) > 1500:

        raise ImageValidationError(
            "Report text must not exceed 1500 characters."
        )

    try:

        earlier = (

            date.fromisoformat(before_date)

            if before_date else None

        )

        later = (

            date.fromisoformat(after_date)

            if after_date else None

        )

    except ValueError as error:

        raise ImageValidationError(
            "Dates must use YYYY-MM-DD format."
        ) from error

    if earlier and later and earlier > later:

        raise ImageValidationError(
            "The before date cannot be later "
            "than the after date."
        )

    return {

        "before_date": (
            earlier.isoformat() if earlier else None
        ),

        "after_date": (
            later.isoformat() if later else None
        ),

        "location_name": location or None,

        "report_text": report_text or None

    }


# =========================================================
# CHANGE DETECTION API
# =========================================================

@analysis_bp.post("/analyze")
def analyze_images():

    start = time.perf_counter()

    try:

        # ---------------------------------------------
        # RECEIVE UPLOADED IMAGES
        # ---------------------------------------------

        before_file = request.files.get(
            "before"
        )

        after_file = request.files.get(
            "after"
        )

        # ---------------------------------------------
        # VALIDATE OPTIONAL METADATA
        # ---------------------------------------------

        metadata = validate_metadata()

        # ---------------------------------------------
        # PREPROCESS IMAGES
        # ---------------------------------------------

        preprocessing_start = time.perf_counter()

        before, after, image_info = process_image_pair(

            before_file,

            after_file

        )

        preprocessing_ms = (

            time.perf_counter() - preprocessing_start

        ) * 1000

        # ---------------------------------------------
        # RETRIEVE DETECTION ENGINE
        # ---------------------------------------------

        detector = (
            request.form.get("detector", "rf")
            .strip()
            .lower()
        )

        if detector == "rf":

            engine = current_app.extensions[
                "detection_engine"
            ]

        elif detector == "bit":

            from core.bit_detection import get_bit_engine

            try:
                engine = get_bit_engine()
            except FileNotFoundError as exc:
                return jsonify({
                    "success": False,
                    "error": str(exc)
                }), 503

        elif detector == "siamese":

            from core.siamese_detection import get_siamese_engine

            try:
                engine = get_siamese_engine()
            except FileNotFoundError as exc:
                return jsonify({
                    "success": False,
                    "error": str(exc)
                }), 503

        else:

            raise ImageValidationError(
                f"Unsupported detector '{detector}'. Choose 'rf', 'bit', or 'siamese'."
            )

        # ---------------------------------------------
        # RUN CHANGE DETECTION
        # ---------------------------------------------

        result = engine.analyze(

            before,

            after

        )

        # ---------------------------------------------
        # BUILD STRUCTURED EVIDENCE
        # ---------------------------------------------

        evidence = EvidenceFusion.build_evidence(

            result,

            before_date=metadata["before_date"],

            after_date=metadata["after_date"],

            location_name=metadata["location_name"],

            report_text=metadata["report_text"]

        )

        # ---------------------------------------------
        # GENERATE VISUALIZATIONS
        # ---------------------------------------------

        visualization_start = time.perf_counter()

        overlay = generate_overlay(
            after,
            result["mask"]
        )

        visualizations = generate_visualizations(

            before,

            after,

            result,

            overlay=overlay

        )

        visualization_ms = (

            time.perf_counter() - visualization_start

        ) * 1000

        # ---------------------------------------------
        # OPTIONAL AUTOMATIC VLM CAPTIONING
        # ---------------------------------------------

        allow_external = (
            request.form.get("allow_external", "false")
            .strip()
            .lower() == "true"
        )

        vlm_caption = None
        vlm_knowledge = None

        if (
            allow_external
            and current_app.config.get("ENABLE_VQA")
        ):

            try:

                vqa_service = current_app.extensions[
                    "vqa_service"
                ]

                vlm = vqa_service.get_vlm()

                vlm_result = vlm.generate_structured_analysis(

                    before,

                    after,

                    evidence,

                    overlay=overlay

                )

                if vlm_result.get("success"):

                    vlm_knowledge = vlm_result["knowledge"]

                    summary_text = vlm_knowledge.get("summary") or ""
                    conf = vlm_knowledge.get("visual_confidence") or "Medium"
                    reason = vlm_knowledge.get("confidence_reason") or ""

                    caption_text = (
                        f"{summary_text}\n\n"
                        f"Visual confidence: {conf}"
                        + (f" — {reason}" if reason else "")
                    ).strip()

                    grounded = ResponseService.assemble(
                        caption_text,
                        evidence
                    )

                    vlm_caption = {
                        "success": True,
                        "caption": grounded["visual_description"],
                        "model": vlm_result.get("model"),
                        "response_time_ms": vlm_result.get(
                            "response_time_ms"
                        )
                    }

                else:

                    vlm_caption = {
                        "success": False,
                        "error": vlm_result.get("error")
                    }

            except Exception as exc:

                vlm_caption = {
                    "success": False,
                    "error": str(exc)
                }

        # ---------------------------------------------
        # CREATE TEMPORARY ANALYSIS SESSION
        # ---------------------------------------------

        session_service = current_app.extensions[
            "analysis_sessions"
        ]

        analysis_id = session_service.create(

            owner_id=get_owner_id(),

            before=before,

            after=after,

            evidence=evidence,

            result=result,

            overlay=overlay,

            vlm_caption=vlm_caption,

            vlm_knowledge=vlm_knowledge

        )

        # ---------------------------------------------
        # PREPARE RESPONSE
        # ---------------------------------------------

        total_ms = (

            time.perf_counter() - start

        ) * 1000

        response = {

            "success": True,

            "analysis_id": analysis_id,

            "message": (
                "Satellite image analysis completed."
            ),

            "session_expiry_seconds":
                session_service.expiry_seconds,

            "input_information": image_info,

            "evidence": evidence,

            "vlm_caption": vlm_caption,

            "vlm_knowledge": vlm_knowledge,

            "visualizations": visualizations,

            "spatial_grid": result["grid_evidence"],

            "perturbation_areas":
                result["perturbation_areas"],

            "performance": {

                "preprocessing_ms": round(
                    preprocessing_ms,
                    3
                ),

                "detection_ms": round(
                    result["inference_ms"],
                    3
                ),

                "visualization_ms": round(
                    visualization_ms,
                    3
                ),

                "total_processing_ms": round(
                    total_ms,
                    3
                )

            }

        }

        api_response = jsonify(response)

        api_response.headers["Cache-Control"] = (
            "no-store"
        )

        return api_response, 200

    except ImageValidationError as error:

        return jsonify({

            "success": False,

            "error": str(error)

        }), 400


# =========================================================
# COMPARE ALL THREE MODELS (RF, SIAMESE, BIT)
# =========================================================

@analysis_bp.post("/compare-models")
def compare_models():
    """Run RF, Siamese ResNet34, and BIT on one image pair for comparison."""

    before_file = request.files.get("before")
    after_file = request.files.get("after")

    try:
        before, after, image_info = process_image_pair(before_file, after_file)
    except ImageValidationError as error:
        return jsonify({"success": False, "error": str(error)}), 400

    from core.bit_detection import get_bit_engine
    from core.siamese_detection import get_siamese_engine
    from utils.image_utils import array_to_base64

    engines = {
        "rf": lambda: current_app.extensions["detection_engine"],
        "siamese": get_siamese_engine,
        "bit": get_bit_engine,
    }

    comparison = {}

    for key, loader in engines.items():
        try:
            engine = loader()
            res = engine.analyze(before, after)
            overlay_img = generate_overlay(after, res["mask"])
            comparison[key] = {
                "success": True,
                "model": res["model"],
                "status": res["status"],
                "change_percentage": round(res["change_percentage"], 4),
                "changed_pixels": res["changed_pixels"],
                "total_pixels": res["total_pixels"],
                "location": res["location"],
                "active_locations": res.get("active_locations", []),
                "stability": res["stability"],
                "disagreement_percentage": round(res["disagreement_percentage"], 4),
                "votes": res["votes"],
                "alignment_warning": res.get("alignment_warning"),
                "inference_ms": round(res["inference_ms"], 2),
                "overlay": array_to_base64(overlay_img),
            }
        except Exception as exc:
            comparison[key] = {
                "success": False,
                "error": str(exc),
            }

    print("\n=== 3-MODEL COMPARISON ===")
    for key, item in comparison.items():
        if item.get("success"):
            print(
                f"[{key.upper()}] {item['model']} | "
                f"change={item['change_percentage']:.2f}% ({item['changed_pixels']} px) | "
                f"status={item['status']} | loc={item['location']} | "
                f"active={item['active_locations']} | {item['inference_ms']}ms"
            )
        else:
            print(f"[{key.upper()}] ERROR: {item.get('error')}")

    response = jsonify({
        "success": True,
        "input_information": image_info,
        "models": comparison,
    })
    response.headers["Cache-Control"] = "no-store"
    return response, 200


# =========================================================
# RETRIEVE ANALYSIS EVIDENCE
# =========================================================

@analysis_bp.get("/analysis/<analysis_id>")
def get_analysis(analysis_id):

    session_service = current_app.extensions[
        "analysis_sessions"
    ]

    data = session_service.get(

        analysis_id,

        get_owner_id()

    )

    if data is None:

        return jsonify({

            "success": False,

            "error": (
                "Analysis not found or expired."
            )

        }), 404

    response = jsonify({

        "success": True,

        "analysis_id": analysis_id,

        "evidence": data["evidence"],

        "history": data["history"]

    })

    response.headers["Cache-Control"] = "no-store"

    return response, 200


# =========================================================
# DELETE ANALYSIS SESSION
# =========================================================

@analysis_bp.delete("/analysis/<analysis_id>")
def delete_analysis(analysis_id):

    session_service = current_app.extensions[
        "analysis_sessions"
    ]

    deleted = session_service.delete(

        analysis_id,

        get_owner_id()

    )

    if not deleted:

        return jsonify({

            "success": False,

            "error": (
                "Analysis not found or expired."
            )

        }), 404

    return jsonify({

        "success": True,

        "message": "Analysis session deleted."

    }), 200