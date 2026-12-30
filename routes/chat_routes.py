from flask import (
    Blueprint,
    request,
    jsonify,
    current_app,
    session
)

from functools import lru_cache

from services.vlm_service import VLMService
from services.response_service import ResponseService
# =========================================================
# CHAT BLUEPRINT
# =========================================================

chat_bp = Blueprint(

    "chat",

    __name__,

    url_prefix="/api/chat"

)


# =========================================================
# SUGGESTED QUESTIONS
# =========================================================

SUGGESTED_QUESTIONS = [

    {
        "question": "What has changed between these images?",
        "category": "visual"
    },

    {
        "question": "How much has changed?",
        "category": "numerical"
    },

    {
        "question": "Where is the dominant change?",
        "category": "location"
    },

    {
        "question": "How reliable is this prediction?",
        "category": "reliability"
    },

    {
        "question": "How many pixels changed?",
        "category": "numerical"
    },

    {
        "question": "Is human review required?",
        "category": "reliability"
    },

    {
        "question": "Describe the visible infrastructure development.",
        "category": "visual"
    },

    {
        "question": "Give me a summary.",
        "category": "summary"
    }

]


# =========================================================
# RESPONSE HELPER
# =========================================================

def chat_response(payload, status=200):

    response = jsonify(payload)

    response.headers["Cache-Control"] = "no-store"

    return response, status


# =========================================================
# RETRIEVE CURRENT ANALYSIS
# =========================================================

def get_current_analysis(analysis_id):

    owner_id = session.get("owner_id")

    if not owner_id:

        return None

    session_service = current_app.extensions[
        "analysis_sessions"
    ]

    return session_service.get(

        analysis_id,

        owner_id

    )


# =========================================================
# ASK A QUESTION
# =========================================================

@chat_bp.post("")
def ask_question():

    # ---------------------------------------------
    # VALIDATE REQUEST
    # ---------------------------------------------

    if not request.is_json:

        return chat_response({

            "success": False,

            "error": "Expected a JSON request."

        }, 415)

    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        return chat_response({

            "success": False,

            "error": "Invalid JSON body."

        }, 400)

    analysis_id = data.get("analysis_id")

    question = data.get("question")

    allow_external = data.get(
        "allow_external",
        False
    )

    if not isinstance(analysis_id, str) or not analysis_id:

        return chat_response({

            "success": False,

            "error": "Analysis ID is required."

        }, 400)

    if not isinstance(question, str) or not question.strip():

        return chat_response({

            "success": False,

            "error": "Question cannot be empty."

        }, 400)

    question = question.strip()

    if len(question) > 1500:

        return chat_response({

            "success": False,

            "error": "Question exceeds 1500 characters."

        }, 400)

    if not isinstance(allow_external, bool):

        return chat_response({

            "success": False,

            "error": "allow_external must be a boolean."

        }, 400)

    # ---------------------------------------------
    # RETRIEVE ANALYSIS SESSION
    # ---------------------------------------------

    analysis = get_current_analysis(
        analysis_id
    )

    if analysis is None:

        return chat_response({

            "success": False,

            "error": (
                "Analysis not found or expired. "
                "Please analyze the images again."
            )

        }, 404)

    # ---------------------------------------------
    # RETRIEVE VQA SERVICE
    # ---------------------------------------------

    vqa = current_app.extensions[
        "vqa_service"
    ]

    category = vqa.classify_question(

        vqa.normalize_question(question)

    )

    # ---------------------------------------------
    # EXTERNAL PROCESSING PERMISSION
    # ---------------------------------------------

    if category == "visual":

        if not current_app.config["ENABLE_VQA"]:

            return chat_response({

                "success": False,

                "error": "Visual reasoning is unavailable."

            }, 503)

        if not allow_external:

            return chat_response({

                "success": False,

                "requires_external_processing": True,

                "error": (
                    "Visual reasoning requires sending "
                    "both images and the question to Groq. "
                    "Enable external AI processing to continue."
                )

            }, 403)

    # ---------------------------------------------
    # GENERATE ANSWER
    # ---------------------------------------------

    result = vqa.answer(

        question=question,

        before=analysis["before"],

        after=analysis["after"],

        evidence=analysis["evidence"]

    )

    if not result["success"]:

        return chat_response({

            "success": False,

            "error": result.get(
                "error",
                "Unable to generate an answer."
            )

        }, 502)

    # ---------------------------------------------
    # SAVE CONVERSATION HISTORY
    # ---------------------------------------------

    session_service = current_app.extensions[
        "analysis_sessions"
    ]

    saved = session_service.add_message(

        analysis_id=analysis_id,

        owner_id=session["owner_id"],

        question=question,

        answer=result["answer"]

    )

    if not saved:

        return chat_response({

            "success": False,

            "error": "Analysis session expired."

        }, 404)

    # ---------------------------------------------
    # RETURN STRUCTURED RESPONSE
    # ---------------------------------------------

    return chat_response({

        "success": True,

        "analysis_id": analysis_id,

        "question": question,

        "answer": result["answer"],

        "category": result["category"],

        "source": result["source"],

        "model": result["model"],

        "api_used": result["api_used"],

        "response_time_ms": result["response_time_ms"],

        "total_tokens": result.get(
            "total_tokens"
        ),

        "grounding": result.get(
            "grounding"
        )

    })


# =========================================================
# RETRIEVE CHAT HISTORY
# =========================================================

@chat_bp.get("/history/<analysis_id>")
def get_chat_history(analysis_id):

    analysis = get_current_analysis(
        analysis_id
    )

    if analysis is None:

        return chat_response({

            "success": False,

            "error": "Analysis not found or expired."

        }, 404)

    history = analysis["history"]

    return chat_response({

        "success": True,

        "analysis_id": analysis_id,

        "message_count": len(history),

        "history": history

    })


# =========================================================
# SUGGESTED QUESTIONS
# =========================================================

@chat_bp.get("/suggestions")
def suggested_questions():

    return jsonify({

        "success": True,

        "questions": SUGGESTED_QUESTIONS

    })


# =========================================================
# INITIALIZE CACHED CAPTION SERVICE
# =========================================================

@lru_cache(maxsize=1)
def get_caption_service():

    return VLMService()


# =========================================================
# AUTOMATIC SATELLITE CHANGE CAPTIONING
# =========================================================

@chat_bp.post("/caption")
def generate_change_caption():

    # -----------------------------------------------------
    # VALIDATE REQUEST
    # -----------------------------------------------------

    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        return chat_response({

            "success": False,

            "error": "A valid JSON request is required."

        }, 400)

    analysis_id = data.get("analysis_id")

    allow_external = data.get(
        "allow_external",
        False
    )

    if not isinstance(analysis_id, str):

        return chat_response({

            "success": False,

            "error": "A valid analysis ID is required."

        }, 400)

    analysis_id = analysis_id.strip()

    if not analysis_id:

        return chat_response({

            "success": False,

            "error": "Analysis ID cannot be empty."

        }, 400)

    if not isinstance(allow_external, bool):

        return chat_response({

            "success": False,

            "error": "allow_external must be a boolean."

        }, 400)


    # -----------------------------------------------------
    # RETRIEVE EXISTING ANALYSIS
    # -----------------------------------------------------

    analysis = get_current_analysis(
        analysis_id
    )

    if analysis is None:

        return chat_response({

            "success": False,

            "error": (
                "Analysis not found or expired. "
                "Please analyze the images again."
            )

        }, 404)


    # -----------------------------------------------------
    # VERIFY EXTERNAL AI CONFIGURATION
    # -----------------------------------------------------

    if not current_app.config.get("ENABLE_VQA"):

        return chat_response({

            "success": False,

            "error": (
                "AI caption generation is unavailable."
            )

        }, 503)


    # -----------------------------------------------------
    # VERIFY USER CONSENT
    # -----------------------------------------------------

    if not allow_external:

        return chat_response({

            "success": False,

            "requires_external_processing": True,

            "error": (
                "Caption generation requires sending "
                "both satellite images and supporting "
                "change evidence to Groq. Enable cloud "
                "visual reasoning to continue."
            )

        }, 403)


    # -----------------------------------------------------
    # RETRIEVE IMAGE PAIR AND EVIDENCE
    # -----------------------------------------------------

    before = analysis["before"]

    after = analysis["after"]

    evidence = analysis["evidence"]


    # -----------------------------------------------------
    # GENERATE MULTIMODAL CAPTION
    # -----------------------------------------------------

    try:

        service = get_caption_service()

        result = service.generate_caption(

            before=before,

            after=after,

            evidence=evidence

        )

    except Exception:

        current_app.logger.exception(
            "Caption generation failed."
        )

        return chat_response({

            "success": False,

            "error": (
                "Unable to generate the visual caption."
            )

        }, 502)


    # -----------------------------------------------------
    # HANDLE PROVIDER ERRORS
    # -----------------------------------------------------

    if not result.get("success"):

        return chat_response({

            "success": False,

            "error": result.get(

                "error",

                "Caption generation failed."

            )

        }, 502)


    # -----------------------------------------------------
    # CHECK FOR INCOMPLETE GENERATION
    # -----------------------------------------------------

    if result.get("finish_reason") == "length":

        return chat_response({

            "success": False,

            "error": (
                "The generated caption was incomplete. "
                "Please try again."
            )

        }, 502)


    # -----------------------------------------------------
    # VALIDATE GENERATED CAPTION
    # -----------------------------------------------------

    visual_answer = result.get("answer")

    if (

        not isinstance(visual_answer, str)

        or not visual_answer.strip()

    ):

        return chat_response({

            "success": False,

            "error": (
                "The vision model returned an empty caption."
            )

        }, 502)


    # -----------------------------------------------------
    # RECHECK SESSION AFTER EXTERNAL REQUEST
    # -----------------------------------------------------

    if get_current_analysis(analysis_id) is None:

        return chat_response({

            "success": False,

            "error": (
                "The analysis session expired during "
                "caption generation."
            )

        }, 404)


    # -----------------------------------------------------
    # GROUND CAPTION IN DETECTOR EVIDENCE
    # -----------------------------------------------------

    grounded = ResponseService.assemble(

        visual_answer=visual_answer,

        evidence=evidence

    )

        # =====================================================
    # SAVE CAPTION FOR PDF REPORT GENERATION
    # =====================================================

    session_service = current_app.extensions[
        "analysis_sessions"
    ]

    caption_saved = session_service.save_caption(

        analysis_id=analysis_id,

        owner_id=session["owner_id"],

        caption={

            "visual_description":
                grounded["visual_description"],

            "measurement":
                grounded["measurement"],

            "location":
                grounded["location"],

            "reliability":
                grounded["reliability"],

            "review_required":
                grounded["review_required"],

            "measurement_guard_triggered":
                grounded["measurement_guard_triggered"],

            "model": result.get("model"),

            "response_time_ms":
                result.get("response_time_ms"),

            "total_tokens":
                result.get("total_tokens")

        }

    )

    if not caption_saved:

        return chat_response({

            "success": False,

            "error": (
                "Analysis expired before the caption "
                "could be saved."
            )

        }, 404)
    # -----------------------------------------------------
    # RETURN STRUCTURED CAPTION
    # -----------------------------------------------------

    return chat_response({

        "success": True,

        "analysis_id": analysis_id,

        "caption": {

            "visual_description":
                grounded["visual_description"],

            "measurement":
                grounded["measurement"],

            "location":
                grounded["location"],

            "reliability":
                grounded["reliability"],

            "review_required":
                grounded["review_required"],

            "measurement_guard_triggered":
                grounded["measurement_guard_triggered"],

            "full_caption":
                grounded["answer"]

        },

        "generation": {

            "provider": "Groq",

            "model": result.get("model"),

            "response_time_ms":
                result.get("response_time_ms"),

            "prompt_tokens":
                result.get("prompt_tokens"),

            "completion_tokens":
                result.get("completion_tokens"),

            "total_tokens":
                result.get("total_tokens"),

            "finish_reason":
                result.get("finish_reason")

        },

        "source": "GeoReason Grounded Captioning Engine",

        "api_used": True

    })