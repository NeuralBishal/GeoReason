import json
import time
import joblib
import sklearn

import numpy as np

from functools import lru_cache
from scipy.ndimage import gaussian_filter

from config import Config

from core.feature_extraction import (
    extract_features,
    get_feature_names
)

from core.perturbation import (
    generate_perturbations
)

from core.spatial_voting import (
    vote_from_masks
)


# =========================================================
# GEOREASON CHANGE DETECTION ENGINE
# =========================================================

class ChangeDetectionEngine:

    def __init__(self):

        self.model = None

        self.metadata = None

        self.threshold = None

        self.stride = None

        self.sigma = None

        self.load_model()

    # =====================================================
    # LOAD TRAINED MODEL
    # =====================================================

    def load_model(self):

        if not Config.MODEL_PATH.exists():

            raise FileNotFoundError(
                "Trained Random Forest model not found."
            )

        if not Config.MODEL_CONFIG_PATH.exists():

            raise FileNotFoundError(
                "Model configuration not found."
            )

        with Config.MODEL_CONFIG_PATH.open() as file:

            self.metadata = json.load(file)

        if self.metadata["sklearn_version"] != sklearn.__version__:

            raise RuntimeError(
                "Scikit-learn version mismatch. "
                f"Expected {self.metadata['sklearn_version']}, "
                f"found {sklearn.__version__}."
            )

        # Only load trusted, locally trained model artifacts.

        self.model = joblib.load(
            Config.MODEL_PATH
        )

        self.threshold = float(
            self.metadata["change_threshold"]
        )

        self.stride = int(
            self.metadata["feature_stride"]
        )

        self.sigma = float(
            self.metadata["gaussian_sigma"]
        )

        self.validate_model()

    # =====================================================
    # VERIFY MODEL COMPATIBILITY
    # =====================================================

    def validate_model(self):

        expected_features = get_feature_names()

        if self.metadata["feature_names"] != expected_features:

            raise ValueError(
                "Feature names or ordering mismatch."
            )

        if self.model.n_features_in_ != len(expected_features):

            raise ValueError(
                "Model feature count mismatch."
            )

        if self.stride != Config.FEATURE_STRIDE:

            raise ValueError(
                "Feature stride mismatch."
            )

        if tuple(self.metadata["image_size"]) != Config.IMAGE_SIZE:

            raise ValueError(
                "Image size configuration mismatch."
            )

        if not np.array_equal(
            self.model.classes_,
            [0, 1]
        ):

            raise ValueError(
                "Unexpected model output classes."
            )

    # =====================================================
    # VALIDATE INPUT IMAGES
    # =====================================================

    def validate_images(self, before, after):

        if not isinstance(before, np.ndarray):

            raise TypeError(
                "Before image must be a NumPy array."
            )

        if not isinstance(after, np.ndarray):

            raise TypeError(
                "After image must be a NumPy array."
            )

        if before.shape != after.shape:

            raise ValueError(
                "Input image dimensions must match."
            )

        width, height = Config.IMAGE_SIZE

        expected_shape = (
            height,
            width,
            3
        )

        if before.shape != expected_shape:

            raise ValueError(
                f"Expected shape {expected_shape}."
            )

        for image in [before, after]:

            if not np.isfinite(image).all():

                raise ValueError(
                    "Image contains invalid values."
                )

            if image.min() < 0 or image.max() > 255:

                raise ValueError(
                    "Pixel values must lie between 0 and 255."
                )

    # =====================================================
    # SINGLE IMAGE PAIR PREDICTION
    # =====================================================

    def predict(self, before, after):

        start = time.perf_counter()

        self.validate_images(
            before,
            after
        )

        features = extract_features(
            before,
            after
        )

        probabilities = self.model.predict_proba(
            features
        )[:, 1]

        height, width = before.shape[:2]

        sample_height, sample_width = before[
            ::self.stride,
            ::self.stride
        ].shape[:2]

        probability_map = probabilities.reshape(
            sample_height,
            sample_width
        )

        probability_map = gaussian_filter(
            probability_map,
            sigma=self.sigma
        )

        binary_mask = (
            probability_map >= self.threshold
        ).astype(np.uint8)

        binary_mask = binary_mask.repeat(
            self.stride,
            axis=0
        ).repeat(
            self.stride,
            axis=1
        )

        binary_mask = binary_mask[
            :height,
            :width
        ]

        full_probability_map = probability_map.repeat(
            self.stride,
            axis=0
        ).repeat(
            self.stride,
            axis=1
        )

        full_probability_map = full_probability_map[
            :height,
            :width
        ]

        changed_pixels = int(
            binary_mask.sum()
        )

        total_pixels = int(
            binary_mask.size
        )

        change_percentage = float(
            100 * changed_pixels / total_pixels
        )

        elapsed = time.perf_counter() - start

        return {

            "mask": binary_mask,

            "probability_map": full_probability_map,

            "changed_pixels": changed_pixels,

            "total_pixels": total_pixels,

            "change_percentage": change_percentage,

            "threshold": self.threshold,

            "inference_ms": elapsed * 1000

        }

    # =====================================================
    # STABILITY-AWARE PREDICTION
    # =====================================================

    def analyze(self, before, after):

        start = time.perf_counter()

        self.validate_images(
            before,
            after
        )

        variants = generate_perturbations(

            after,

            shift=Config.PERTURBATION_SHIFT

        )

        predictions = {}

        masks = []

        for name, image in variants.items():

            prediction = self.predict(
                before,
                image
            )

            predictions[name] = prediction

            masks.append(
                prediction["mask"]
            )

        original = predictions["original"]

        voting = vote_from_masks(
            masks
        )

        # Pixel-level prediction agreement

        mask_stack = np.stack(
            masks,
            axis=0
        )

        agreement_map = mask_stack.mean(
            axis=0
        ).astype(np.float32)

        # Fraction of positions with inconsistent votes

        disagreement_map = (

            (agreement_map > 0)

            & (agreement_map < 1)

        )

        disagreement_percentage = float(

            disagreement_map.mean() * 100

        )

        # Application-level interpretation

        alignment_warning = self.check_alignment(
            before,
            after
        )

        areas = voting["change_areas"]

        minimum_area = Config.MIN_CHANGE_AREA * 100

        maximum_area = Config.MAX_CHANGE_AREA * 100

        if all(area < minimum_area for area in areas):

            status = "no_significant_change"

            reason = (
                "All five predictions fall below "
                "the minimum change reporting threshold."
            )

        elif voting["decision"] == "review":

            status = "review"

            if all(area > maximum_area for area in areas):

                reason = (
                    "Widespread change detected. "
                    "A single dominant location may "
                    "be insufficient to describe this scene."
                )

            else:

                reason = voting["reason"]

        else:

            status = voting["decision"]

            reason = voting["reason"]

        elapsed = time.perf_counter() - start

        return {

            "model": self.metadata["model_name"],

            "status": status,

            "reason": reason,

            "change_percentage":
                original["change_percentage"],

            "changed_pixels":
                original["changed_pixels"],

            "total_pixels":
                original["total_pixels"],

            "threshold": self.threshold,

            "mask": original["mask"],

            "probability_map":
                original["probability_map"],

            "agreement_map": agreement_map,

            "disagreement_percentage":
                disagreement_percentage,

            "location": voting["location"],

            "stability": (

                voting["stability"]

                if status in ("exact", "regional")

                else None

            ),

            "review_required": status == "review",

            "votes": voting["votes"],

            "valid_votes": voting["valid_votes"],

            "supporting_votes":
                voting["supporting_votes"],

            "mean_change_percentage":
                voting["mean_change_percentage"],

            "change_area_std":
                voting["change_area_std"],

            "grid_evidence":
                voting["grid_evidence"][0],

            "active_cells":
                voting.get("active_cells", []),

            "active_locations":
                voting.get("active_locations", []),

            "alignment_warning":
                alignment_warning,

            "perturbation_areas": {

                name: item["change_percentage"]

                for name, item in predictions.items()

            },

            "inference_ms": elapsed * 1000

        }

    # =====================================================
    # LIGHTWEIGHT ALIGNMENT / MIRRORING PRE-CHECK
    # =====================================================

    @staticmethod
    def check_alignment(before, after):

        g_before = before.mean(axis=2)
        g_after = after.mean(axis=2)
        g_flipped = np.fliplr(g_after)

        def _corr(a, b):
            a_c = a - a.mean()
            b_c = b - b.mean()
            denom = np.sqrt((a_c ** 2).sum() * (b_c ** 2).sum())
            if denom < 1e-6:
                return 0.0
            return float((a_c * b_c).sum() / denom)

        corr_normal = _corr(g_before, g_after)
        corr_flipped = _corr(g_before, g_flipped)

        if corr_flipped > corr_normal + 0.15 and corr_flipped > 0.35:
            return (
                "After image appears horizontally mirrored relative to "
                "Before image; pixel-level change results may be unreliable."
            )

        return None

    # =====================================================
    # MODEL INFORMATION
    # =====================================================

    def get_model_info(self):

        return {

            "model_name": self.metadata["model_name"],

            "dataset": self.metadata["dataset"],

            "features": self.model.n_features_in_,

            "trees": len(self.model.estimators_),

            "training_samples":
                self.metadata["training_samples"],

            "threshold": self.threshold,

            "image_size": self.metadata["image_size"],

            "perturbation_shift":
                Config.PERTURBATION_SHIFT,

            "voting_threshold":
                Config.VOTING_THRESHOLD,

            "status": "ready"

        }


# =========================================================
# REUSABLE MODEL INSTANCE
# =========================================================

@lru_cache(maxsize=1)
def get_detection_engine():

    return ChangeDetectionEngine()