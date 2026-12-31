import os
from pathlib import Path

from dotenv import load_dotenv


# =========================================================
# PROJECT ROOT
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")


# =========================================================
# APPLICATION CONFIGURATION
# =========================================================

class Config:

    # Application information
    APP_NAME = os.getenv("APP_NAME", "GeoReason")
    APP_VERSION = os.getenv("APP_VERSION", "1.0.0")

    # Flask configuration
    SECRET_KEY = os.getenv("SECRET_KEY")
    DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"

    HOST = os.getenv("HOST", "127.0.0.1")
    PORT = int(os.getenv("PORT", "5000"))

    # =====================================================
    # DIRECTORY PATHS
    # =====================================================

    DATA_DIR = BASE_DIR / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    SAMPLE_DIR = DATA_DIR / "samples"

    MODEL_DIR = BASE_DIR / "models"

    MODEL_PATH = MODEL_DIR / "random_forest.joblib"
    MODEL_CONFIG_PATH = MODEL_DIR / "model_config.json"

    BIT_MODEL_DIR = MODEL_DIR / "bit"
    BIT_CHECKPOINT_PATH = BIT_MODEL_DIR / "best_ckpt.pt"
    BIT_CONFIG_PATH = BIT_MODEL_DIR / "bit_config.json"

    SIAMESE_MODEL_DIR = MODEL_DIR / "siamese_resnet34"
    SIAMESE_MODEL_PATH = SIAMESE_MODEL_DIR / "siamese_resnet34.pt"
    SIAMESE_CONFIG_PATH = SIAMESE_MODEL_DIR / "model_config.json"

    UPLOAD_DIR = BASE_DIR / "uploads"
    OUTPUT_DIR = BASE_DIR / "outputs"

    # =====================================================
    # IMAGE CONFIGURATION
    # =====================================================

    IMAGE_SIZE = (256, 256)

    ALLOWED_EXTENSIONS = {
        "png",
        "jpg",
        "jpeg",
        "webp"
    }

    MAX_CONTENT_LENGTH = (
        int(os.getenv("MAX_UPLOAD_MB", "16"))
        * 1024 * 1024
    )

    # =====================================================
    # RANDOM FOREST CONFIGURATION
    # =====================================================

    RANDOM_STATE = 22

    N_ESTIMATORS = 50
    MIN_SAMPLES_LEAF = 5

    TRAINING_PAIRS = 48
    PIXELS_PER_PAIR = 1500

    FEATURE_STRIDE = 2

    TEXTURE_WINDOWS = (5, 17, 35)

    GAUSSIAN_SIGMA = 1.5

    CHANGE_THRESHOLD = float(
        os.getenv("CHANGE_THRESHOLD", "0.35")
    )

    # =====================================================
    # SPATIAL STABILITY VOTING
    # =====================================================

    GRID_SIZE = 3

    PERTURBATION_SHIFT = int(
        os.getenv("PERTURBATION_SHIFT", "2")
    )

    VOTING_THRESHOLD = int(
        os.getenv("VOTING_THRESHOLD", "4")
    )

    MIN_CHANGE_AREA = 0.005
    MAX_CHANGE_AREA = 0.35

    # =====================================================
    # VISION LANGUAGE MODEL
    # =====================================================

    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

    GROQ_MODEL = os.getenv(
        "GROQ_MODEL",
        "qwen/qwen3.8-27b"
    )

    GROQ_REASONING_MODEL = os.getenv(
        "GROQ_REASONING_MODEL",
        "openai/gpt-oss-120b"
    )

    ENABLE_ADVANCED_REASONING = (
        os.getenv(
            "ENABLE_ADVANCED_REASONING",
            "false"
        ).lower() == "true"
    )

    VLM_TEMPERATURE = 0.2

    VLM_MAX_TOKENS = 1024

    ENABLE_VQA = bool(
        GROQ_API_KEY and GROQ_MODEL
    )

    # =====================================================
    # DIRECTORY INITIALIZATION
    # =====================================================

    @classmethod
    def initialize_directories(cls):

        directories = [
            cls.DATA_DIR,
            cls.RAW_DATA_DIR,
            cls.PROCESSED_DATA_DIR,
            cls.SAMPLE_DIR,
            cls.MODEL_DIR,
            cls.BIT_MODEL_DIR,
            cls.SIAMESE_MODEL_DIR,
            cls.UPLOAD_DIR,
            cls.OUTPUT_DIR
        ]

        for directory in directories:
            directory.mkdir(
                parents=True,
                exist_ok=True
            )