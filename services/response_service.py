import re


# =========================================================
# GROUNDED RESPONSE ASSEMBLY
# =========================================================

class ResponseService:

    # =====================================================
    # CHECK FOR UNAUTHORIZED MEASUREMENTS
    # =====================================================

    @staticmethod
    def contains_measurement(text):

        patterns = [

            r"\d+(?:\.\d+)?\s*%",

            r"\d[\d,]*(?:\.\d+)?\s*"
            r"(?:percent|pixels?|hectares?|acres?)\b",

            r"\d+(?:\.\d+)?\s*"
            r"(?:square metres?|square meters?|m²)\b"

        ]

        return any(

            re.search(
                pattern,
                text,
                flags=re.IGNORECASE
            )

            for pattern in patterns

        )

    # =====================================================
    # RELIABILITY EXPLANATION
    # =====================================================

    @staticmethod
    def explain_reliability(evidence):

        spatial = evidence["spatial_reasoning"]

        reliability = evidence["reliability"]

        decision = spatial["decision"]

        disagreement = reliability[
            "pixel_disagreement_percentage"
        ]

        if decision == "no_significant_change":

            return (

                "All five predictions remained below "

                "the minimum change reporting threshold."

            )

        if decision == "review":

            if spatial["valid_predictions"] == 0:

                return (

                    reliability["reason"]

                    + " No predictions satisfied the "

                    "configured area eligibility rules. "

                    "Spatial voting agreement is unavailable."

                )

            return reliability["reason"]

        return (

            f"{spatial['supporting_votes']} of "

            f"{spatial['total_predictions']} predictions "

            "support the reported location. "

            f"{disagreement:.2f}% of image pixels "

            "received inconsistent classifications. "

            "Agreement measures prediction consistency."

        )

    # =====================================================
    # ASSEMBLE RESPONSE
    # =====================================================

    @classmethod
    def assemble(cls, visual_answer, evidence):

        detection = evidence["detection"]

        spatial = evidence["spatial_reasoning"]

        reliability = evidence["reliability"]

        visual_answer = visual_answer.strip()

        measurement_flag = cls.contains_measurement(
            visual_answer
        )

        # Keep the visual description, but note if it included
        # informal numbers so authoritative metrics remain clear.

        if measurement_flag:

            visual_answer = (
                f"{visual_answer}\n\n"
                "_Note: Exact change percentages and pixel counts "
                "are provided by the local detector below._"
            )

        measurement = (

            f"GeoReason classified "

            f"{detection['change_percentage']:.2f}% "

            f"of the image as changed "

            f"({detection['changed_pixels']:,} of "

            f"{detection['total_pixels']:,} pixels)."

        )

        location = spatial["dominant_location"]

        sections = [

            f"**Visual interpretation**\n\n{visual_answer}",

            f"**Measured change**\n\n{measurement}"

        ]

        if location:

            sections.append(

                f"**Dominant location**\n\n{location.capitalize()}"

            )

        reliability_text = cls.explain_reliability(
            evidence
        )

        sections.append(

            f"**Reliability**\n\n{reliability_text}"

        )

        return {

            "answer": "\n\n".join(sections),

            "visual_description": visual_answer,

            "measurement": measurement,

            "location": location,

            "reliability": reliability_text,

            "review_required":
                reliability["review_required"],

            "measurement_guard_triggered":
                measurement_flag

        }