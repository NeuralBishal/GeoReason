import time

from flask import Flask, jsonify

from config import Config

from core.change_detection import get_detection_engine

from services.vqa_service import VQAService

from services.session_service import AnalysisSessionService


# =========================================================
# GEOREASON APPLICATION FACTORY
# =========================================================

def create_app():

    app = Flask(__name__)

    app.config.from_object(Config)

    Config.initialize_directories()

    # -----------------------------------------------------
    # VALIDATE APPLICATION CONFIGURATION
    # -----------------------------------------------------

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

    print(
        "Advanced reasoning:",
        Config.ENABLE_ADVANCED_REASONING
    )

    # -----------------------------------------------------
    # INITIALIZE ANALYSIS SESSION MANAGEMENT
    # -----------------------------------------------------

    app.extensions["analysis_sessions"] = (
        AnalysisSessionService(

            max_sessions=20,

            expiry_seconds=1800

        )
    )

    print("Analysis session service initialized.")

    print("Maximum analysis sessions: 20")

    print("Session expiration: 30 minutes")

    # -----------------------------------------------------
    # REGISTER BLUEPRINTS
    # -----------------------------------------------------

    from routes.main_routes import main_bp

    from routes.analysis_routes import analysis_bp

    from routes.chat_routes import chat_bp

    from routes.report_routes import report_bp

    app.register_blueprint(main_bp)

    app.register_blueprint(analysis_bp)

    app.register_blueprint(chat_bp)

    app.register_blueprint(report_bp)

    print("Main routes registered.")

    print("Analysis API registered.")

    print("Chat API registered.")

    # -----------------------------------------------------
    # ERROR HANDLING
    # -----------------------------------------------------

    @app.errorhandler(400)
    def bad_request(error):

        return jsonify({

            "success": False,

            "error": "Invalid request."

        }), 400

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

    # -----------------------------------------------------
    # DISPLAY REGISTERED ROUTES
    # -----------------------------------------------------

    if app.debug:

        print("\nREGISTERED API ENDPOINTS")

        print("-" * 65)

        for rule in app.url_map.iter_rules():

            methods = sorted(

                rule.methods - {
                    "HEAD",
                    "OPTIONS"
                }

            )

            print(

                f"{', '.join(methods):10s} "

                f"{rule.rule}"

            )

    print("\n" + "=" * 65)
    print("GEOREASON READY")
    print("=" * 65)

    return app


# =========================================================
# LAZY APPLICATION INSTANCE (AVOIDS DOUBLE INIT ON IMPORT)
# =========================================================

def __getattr__(name):

    if name == "app":

        instance = create_app()

        globals()["app"] = instance

        return instance

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )


# =========================================================
# LOCAL DEVELOPMENT SERVER
# =========================================================

if __name__ == "__main__":

    create_app().run(

        host=Config.HOST,

        port=Config.PORT,

        debug=Config.DEBUG,

        use_reloader=False

    )