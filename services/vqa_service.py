import re
import time

from services.vlm_service import VLMService
from services.response_service import ResponseService

# =========================================================
# GEOREASON VISUAL QUESTION ANSWERING SERVICE
# =========================================================

class VQAService:

    def __init__(self):

        self.vlm = None

    # =====================================================
    # LAZY INITIALIZATION
    # =====================================================

    def get_vlm(self):

        if self.vlm is None:

            self.vlm = VLMService()

        return self.vlm

    # =====================================================
    # NORMALIZE USER QUESTION
    # =====================================================

    @staticmethod
    def normalize_question(question):

        if not isinstance(question, str):

            raise TypeError(
                "Question must be a string."
            )

        question = question.strip()

        if not question:

            raise ValueError(
                "Question cannot be empty."
            )

        if len(question) > 1500:

            raise ValueError(
                "Question exceeds 1500 characters."
            )

        return re.sub(
            r"\s+",
            " ",
            question.lower()
        ).rstrip("?.!")

    # =====================================================
    # QUESTION CLASSIFICATION
    # =====================================================

    @staticmethod
    def classify_question(question):

        patterns = {

            "change_percentage": [

                r"how much (?:has |of the image has )?changed",

                r"what percentage (?:of the image )?"
                r"(?:has )?changed",

                r"what is the change percentage",

                r"how much change was detected",

                r"what is the percentage of change"

            ],

            "pixel_count": [

                r"how many pixels (?:have )?changed",

                r"how many pixels",

                r"what is the changed pixel count",

                r"how many changed pixels are there"

            ],

            "location": [

                r"where (?:has |did )?the change "
                r"(?:occur|occurred|happen|happened)",

                r"where is the change",

                r"where are the changes",

                r"where is the dominant change",

                r"which region changed the most",

                r"what is the dominant location"

            ],

            "reliability": [

                r"how reliable is (?:this|the) prediction",

                r"how reliable is (?:this|the) location",

                r"how stable is the prediction",

                r"what is the stability score",

                r"how confident are you",

                r"what is the pixel disagreement"

            ],

            "review": [

                r"why (?:is|was) (?:human )?review required",

                r"why was the location withheld",

                r"is human review required",

                r"why is the location uncertain"

            ],

            "algorithm": [

                r"which (?:algorithm|model) "
                r"(?:was|is) used",

                r"what (?:algorithm|model) "
                r"(?:was|is) used",

                r"what is the detection algorithm"

            ],

            "date": [

                r"when (?:was|were) "
                r"(?:this image|these images|the images) taken",

                r"what are the acquisition dates",

                r"what are the image dates",

                r"when was (?:this|the) building constructed"

            ],

            "physical_area": [

                r"how many (?:acres|hectares|square meters|"
                r"square metres) (?:have )?changed",

                r"what is the physical area"

            ],

            "summary": [

                r"give me a summary",

                r"summarize the detection",

                r"show detection results"

            ]

        }

        for category, expressions in patterns.items():

            for expression in expressions:

                if re.fullmatch(
                    expression,
                    question
                ):

                    return category

        return "visual"

    # =====================================================
    # DETERMINISTIC LOCAL ANSWERS
    # =====================================================

    @staticmethod
    def answer_locally(category, evidence, question):

        detection = evidence["detection"]

        spatial = evidence["spatial_reasoning"]

        reliability = evidence["reliability"]

        metadata = evidence["metadata"]

        if category == "change_percentage":

            percentage = detection[
                "change_percentage"
            ]

            return (

                f"The detector classified {percentage:.2f}% "

                "of the image as changed."

            )

        if category == "pixel_count":

            changed = detection["changed_pixels"]

            total = detection["total_pixels"]

            return (

                f"{changed:,} out of {total:,} pixels "

                "were classified as changed."

            )

        if category == "location":

            decision = spatial["decision"]

            location = spatial["dominant_location"]

            active_locations = spatial.get("active_locations") or []

            if decision == "exact":

                secondary = [
                    loc for loc in active_locations
                    if loc != location
                ]

                secondary_note = (
                    f" Secondary changes also appear in {', '.join(secondary)}."
                    if secondary else ""
                )

                return (

                    f"The dominant change is located "

                    f"in the {location} region.{secondary_note}"

                )

            if decision == "regional":

                active_note = (
                    f" Active regions: {', '.join(active_locations)}."
                    if active_locations else ""
                )

                return (

                    f"Change is concentrated in the "

                    f"{location}. The exact grid cell "

                    f"remains uncertain.{active_note}"

                )

            if decision == "no_significant_change":

                return (

                    "No significant change was detected "

                    "above the reporting threshold."

                )

            return (

                "A precise location has been withheld. "

                f"{reliability['reason']}"

            )

        if category == "reliability":

            return (

                evidence["reliability_summary"]

                + " Spatial agreement measures consistency "

                "and does not guarantee correctness."

            )

        if category == "review":

            if reliability["review_required"]:

                return (

                    "Human review is recommended. "

                    f"{reliability['reason']}"

                )

            return (

                "The current analysis did not trigger "

                "the human review criteria."

            )

        if category == "algorithm":

            algorithm = detection["algorithm"]

            threshold = detection[
                "classification_threshold"
            ]

            from core.feature_extraction import get_feature_names

            feature_count = len(get_feature_names())

            return (

                f"GeoReason uses a {algorithm} classifier "

                f"with {feature_count} handcrafted temporal, colour "

                "and texture features. The classification "

                f"threshold is {threshold}."

            )

        if category == "date":

            before_date = metadata["before_date"]

            after_date = metadata["after_date"]

            if "constructed" in question:

                if before_date and after_date:

                    return (

                        "The exact construction date cannot "

                        "be established. The observations "

                        f"were acquired on {before_date} "

                        f"and {after_date}."

                    )

                return (

                    "The exact construction date cannot "

                    "be determined from the available "

                    "images and metadata."

                )

            if before_date and after_date:

                return (

                    f"The earlier image was acquired on "

                    f"{before_date}, and the later image "

                    f"was acquired on {after_date}."

                )

            return (

                "Complete acquisition dates are unavailable "

                "for these images."

            )

        if category == "physical_area":

            return (

                "Physical area cannot be calculated "

                "reliably without spatial resolution "

                "and geographical scale information."

            )

        if category == "summary":

            return (

                evidence["summary"]

                + " "

                + evidence["reliability_summary"]

            )

        return None

    # =====================================================
    # COMPLETE QUESTION ANSWERING PIPELINE
    # =====================================================

    @staticmethod
    def is_predefined_visual_question(normalized_question):

        predefined = {
            "what has changed between these images",
            "what changed between these images",
            "what has changed",
            "describe the visible infrastructure development",
            "describe the visible changes",
            "what appeared visually",
        }

        return normalized_question in predefined

    @staticmethod
    def answer_from_cached_vlm(question, vlm_knowledge):

        q = question.lower()
        parts = []

        if any(k in q for k in ("how many", "count", "number")):
            if vlm_knowledge.get("object_counts"):
                parts.append(str(vlm_knowledge["object_counts"]))
            if vlm_knowledge.get("new_structures"):
                parts.append(vlm_knowledge["new_structures"])
        elif any(k in q for k in ("infrastructure", "road", "pier", "dock", "bridge", "port")):
            if vlm_knowledge.get("infrastructure_development"):
                parts.append(vlm_knowledge["infrastructure_development"])
            if vlm_knowledge.get("new_structures"):
                parts.append(vlm_knowledge["new_structures"])
        elif any(k in q for k in ("building", "structure", "roof", "house", "construct")):
            if vlm_knowledge.get("new_structures"):
                parts.append(vlm_knowledge["new_structures"])
            if vlm_knowledge.get("object_counts"):
                parts.append(str(vlm_knowledge["object_counts"]))
            if vlm_knowledge.get("infrastructure_development"):
                parts.append(vlm_knowledge["infrastructure_development"])
        elif any(k in q for k in ("vegetation", "tree", "water", "shore", "land", "island")):
            if vlm_knowledge.get("vegetation_and_land"):
                parts.append(vlm_knowledge["vegetation_and_land"])
        elif any(k in q for k in ("before", "original", "earlier", "initial")):
            if vlm_knowledge.get("before_appearance"):
                parts.append(vlm_knowledge["before_appearance"])
        elif any(k in q for k in ("where", "region", "area", "side")):
            if vlm_knowledge.get("dominant_visual_region"):
                parts.append(vlm_knowledge["dominant_visual_region"])

        if not parts:
            for key in (
                "summary",
                "new_structures",
                "object_counts",
                "infrastructure_development",
                "vegetation_and_land",
            ):
                val = vlm_knowledge.get(key)
                if val and str(val) not in parts:
                    parts.append(str(val))

        conf = vlm_knowledge.get("visual_confidence")
        reason = vlm_knowledge.get("confidence_reason")
        if conf:
            parts.append(
                f"Visual confidence: {conf}"
                + (f" — {reason}" if reason else "")
            )

        return "\n\n".join(parts).strip()

    def answer(

        self,

        question,

        before,

        after,

        evidence,

        overlay=None,

        vlm_knowledge=None

    ):

        start = time.perf_counter()

        normalized = self.normalize_question(
            question
        )

        category = self.classify_question(
            normalized
        )

        # Local answering

        if category != "visual":

            answer = self.answer_locally(

                category,

                evidence,

                normalized

            )

            elapsed = time.perf_counter() - start

            return {

                "success": True,

                "question": question,

                "answer": answer,

                "category": category,

                "source": "GeoReason Evidence Engine",

                "model": "Local Python",

                "api_used": False,

                "total_tokens": 0,

                "response_time_ms": round(
                    elapsed * 1000,
                    3
                )

            }

        # Predefined visual questions use cached Qwen VLM JSON (0 API calls)

        if (
            vlm_knowledge
            and self.is_predefined_visual_question(normalized)
        ):

            visual_text = self.answer_from_cached_vlm(
                normalized,
                vlm_knowledge
            )

            grounded = ResponseService.assemble(
                visual_text,
                evidence
            )

            elapsed = time.perf_counter() - start

            return {
                "success": True,
                "question": question,
                "answer": grounded["answer"],
                "grounding": grounded,
                "category": "visual",
                "source": "Cached Qwen VLM + GeoReason",
                "model": f"{vlm_knowledge.get('model', 'Qwen VLM')} (cached)",
                "api_used": False,
                "total_tokens": 0,
                "response_time_ms": round(elapsed * 1000, 3)
            }

        # Custom typed questions: send question + cached VLM data + evidence to Groq (text-only)

        try:

            vlm = self.get_vlm()

        except ValueError:

            return {
                "success": False,
                "error": "Visual reasoning is unavailable.",
                "category": "visual",
                "api_used": False
            }

        if vlm_knowledge:

            response = vlm.ask_followup(
                question,
                vlm_knowledge,
                evidence
            )

        else:

            visual_question = (
                "Describe the visible geographical features relevant to: "
                f"{question}"
            )

            response = vlm.ask(
                before,
                after,
                evidence,
                visual_question,
                overlay=overlay
            )

        response["category"] = "visual"
        response["source"] = (
            "Groq + Cached Context"
            if vlm_knowledge else "Groq + GeoReason"
        )
        response["api_used"] = True
        response["question"] = question

        if response.get("success"):

            if vlm_knowledge:

                # Custom follow-up: return the direct Groq answer without repeating
                # the full Measured change + Reliability boilerplate on every turn.
                response["grounding"] = {
                    "answer": response["answer"],
                    "visual_description": response["answer"],
                    "measurement_guard_triggered": False,
                }

            else:

                grounded = ResponseService.assemble(
                    response["answer"],
                    evidence
                )

                response["answer"] = grounded["answer"]
                response["grounding"] = grounded

        return response