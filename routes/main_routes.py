from flask import (
    Blueprint,
    jsonify,
    render_template,
    current_app
)


# =========================================================
# BLUEPRINT
# =========================================================

main_bp = Blueprint(
    "main",
    __name__
)


# =========================================================
# DASHBOARD
# =========================================================

@main_bp.get("/")
def dashboard():

    return render_template(

        "dashboard.html",

        app_name=current_app.config["APP_NAME"],

        version=current_app.config["APP_VERSION"]

    )


@main_bp.get("/compare")
def compare_page():

    return render_template(

        "compare.html",

        app_name=current_app.config["APP_NAME"],

        version=current_app.config["APP_VERSION"]

    )


# =========================================================
# APPLICATION HEALTH
# =========================================================

@main_bp.get("/health")
def health():

    engine = current_app.extensions.get(
        "detection_engine"
    )

    ready = engine is not None

    return jsonify({

        "application": current_app.config["APP_NAME"],

        "version": current_app.config["APP_VERSION"],

        "status": "healthy" if ready else "unavailable",

        "detection_engine": ready,

        "vqa_configured": current_app.config[
            "ENABLE_VQA"
        ],

        "advanced_reasoning": current_app.config[
            "ENABLE_ADVANCED_REASONING"
        ]

    }), 200 if ready else 503


# =========================================================
# MODEL INFORMATION
# =========================================================

@main_bp.get("/api/model-info")
def model_info():

    engine = current_app.extensions[
        "detection_engine"
    ]

    information = engine.get_model_info()

    information["features"] = int(
        information["features"]
    )

    return jsonify({

        "success": True,

        "model": information,

        "vision_model": current_app.config[
            "GROQ_MODEL"
        ],

        "reasoning_model": current_app.config[
            "GROQ_REASONING_MODEL"
        ],

        "advanced_reasoning": current_app.config[
            "ENABLE_ADVANCED_REASONING"
        ]

    })