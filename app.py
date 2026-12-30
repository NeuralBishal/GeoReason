import time

from flask import Flask, jsonify

from config import Config

from core.change_detection import get_detection_engine

from services.vqa_service import VQAService


# =========================================================
# GEOREASON APPLICATION FACTORY
# =========================================================

def create_app():

    app = Flask(__name__)

    app.config.from_object(Config)

    Config.initialize_directories()

    if not app.config.get("SECRET_KEY"):

        raise RuntimeError(
            "SECRET_KEY is missing."
        )

    print("=" * 65)
    print("INITIALIZING GEOREASON")
    print("=" * 65)

    # -----------------------------------------------------
    # INITIALIZE DETECTION ENGINE
    # -----------------------------------------------------

    start = time.perf_counter()

    detection_engine = get_detection_engine()

    app.extensions["detection_engine"] = detection_engine

    elapsed = time.perf_counter() - start

    print("Detection engine loaded successfully.")

    print(
        "Model loading time:",
        round(elapsed, 3),
        "seconds"
    )

    # -----------------------------------------------------
    # INITIALIZE VQA SERVICE
    # -----------------------------------------------------

    app.extensions["vqa_service"] = VQAService()

    print("VQA service initialized.")

    print(
        "Visual reasoning configured:",
        Config.ENABLE_VQA
    )

    print(
        "Vision model:",
        Config.GROQ_MODEL
    )

    # -----------------------------------------------------
    # REGISTER BLUEPRINTS
    # -----------------------------------------------------

    from routes.main_routes import main_bp

    app.register_blueprint(main_bp)

    print("Main routes registered.")

    # Additional blueprints will be registered later.

    # -----------------------------------------------------
    # ERROR HANDLING
    # -----------------------------------------------------

    @app.errorhandler(404)
    def not_found(error):

        return jsonify({

            "success": False,

            "error": "Requested resource not found."

        }), 404

    @app.errorhandler(405)
    def method_not_allowed(error):

        return jsonify({

            "success": False,

            "error": "HTTP method not allowed."

        }), 405

    @app.errorhandler(413)
    def file_too_large(error):

        return jsonify({

            "success": False,

            "error": (
                "Upload exceeds the permitted size."
            )

        }), 413

    @app.errorhandler(500)
    def internal_error(error):

        return jsonify({

            "success": False,

            "error": (
                "An internal server error occurred."
            )

        }), 500

    print("=" * 65)
    print("GEOREASON READY")
    print("=" * 65)

    return app


# =========================================================
# APPLICATION INSTANCE
# =========================================================

app = create_app()


# =========================================================
# LOCAL DEVELOPMENT SERVER
# =========================================================

if __name__ == "__main__":

    app.run(

        host=Config.HOST,

        port=Config.PORT,

        debug=Config.DEBUG,

        use_reloader=False

    )