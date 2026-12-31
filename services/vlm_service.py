import base64
import io
import json
import re
import time

import groq
import numpy as np

from PIL import Image
from groq import Groq

from config import Config
from core.evidence_fusion import EvidenceFusion


# =========================================================
# GEOREASON VISION LANGUAGE MODEL SERVICE
# =========================================================

class VLMService:

    def __init__(self):

        if not Config.ENABLE_VQA:

            raise ValueError(
                "Groq API configuration is incomplete."
            )

        self.client = Groq(

            api_key=Config.GROQ_API_KEY,

            timeout=60.0,

            max_retries=2

        )

        self.model = Config.GROQ_MODEL

        self.temperature = Config.VLM_TEMPERATURE

        self.max_tokens = Config.VLM_MAX_TOKENS

    # =====================================================
    # CONVERT NUMPY IMAGE INTO BASE64
    # =====================================================

    @staticmethod
    def encode_image(image, max_dim=256):

        if not isinstance(image, np.ndarray):

            raise TypeError(
                "Expected a NumPy image."
            )

        if image.ndim != 3 or image.shape[2] != 3:

            raise ValueError(
                "Expected an RGB image."
            )

        if not np.isfinite(image).all():

            raise ValueError(
                "Invalid image pixel values."
            )

        if image.min() < 0 or image.max() > 255:

            raise ValueError(
                "Pixel values must be between 0 and 255."
            )

        image = image.astype(np.uint8)

        pil_image = Image.fromarray(image)

        if max_dim and max(pil_image.size) > max_dim:

            pil_image.thumbnail(
                (max_dim, max_dim),
                Image.Resampling.LANCZOS
            )

        buffer = io.BytesIO()

        pil_image.save(
            buffer,
            format="JPEG",
            quality=92
        )

        encoded = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        return f"data:image/jpeg;base64,{encoded}"

    # =====================================================
    # BUILD MULTIMODAL REQUEST
    # =====================================================

    def build_messages(

        self,

        before,

        after,

        evidence,

        question,

        overlay=None

    ):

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

        before_encoded = self.encode_image(
            before
        )

        after_encoded = self.encode_image(
            after
        )

        evidence_context = (
            EvidenceFusion.build_vlm_context(
                evidence
            )
        )

        system_prompt = (
            EvidenceFusion.get_system_prompt()
        )

        user_prompt = (
            f"Evidence:\n{evidence_context}\n\n"
            f"Task:\n{question}"
        )

        user_content = [

            {

                "type": "text",

                "text": "Image 1 — Before"

            },

            {

                "type": "image_url",

                "image_url": {

                    "url": before_encoded

                }

            },

            {

                "type": "text",

                "text": "Image 2 — After"

            },

            {

                "type": "image_url",

                "image_url": {

                    "url": after_encoded

                }

            }

        ]

        if overlay is not None:

            overlay_encoded = self.encode_image(overlay)

            user_content.extend([

                {

                    "type": "text",

                    "text": "Image 3 — Change Mask Overlay"

                },

                {

                    "type": "image_url",

                    "image_url": {

                        "url": overlay_encoded

                    }

                }

            ])

        user_content.append({

            "type": "text",

            "text": user_prompt

        })

        messages = [

            {

                "role": "system",

                "content": system_prompt

            },

            {

                "role": "user",

                "content": user_content

            }

        ]

        return messages

    # =====================================================
    # GENERATE VISUAL ANSWER
    # =====================================================

    def ask(

        self,

        before,

        after,

        evidence,

        question,

        overlay=None

    ):

        start = time.perf_counter()

        messages = self.build_messages(

            before,

            after,

            evidence,

            question,

            overlay=overlay

        )

        try:

            response = self.client.chat.completions.create(

                model=self.model,

                messages=messages,

                temperature=self.temperature,

                max_completion_tokens=self.max_tokens

            )

            choice = response.choices[0]

            answer = choice.message.content

            if not answer or not answer.strip():

                return {

                    "success": False,

                    "error": "Model returned an empty answer.",

                    "finish_reason": choice.finish_reason

                }

            elapsed = time.perf_counter() - start

            usage = response.usage

            return {

                "success": True,

                "model": self.model,

                "question": question,

                "answer": answer.strip(),

                "finish_reason": choice.finish_reason,

                "response_time_ms": round(
                    elapsed * 1000,
                    3
                ),

                "prompt_tokens": (
                    usage.prompt_tokens
                    if usage else None
                ),

                "completion_tokens": (
                    usage.completion_tokens
                    if usage else None
                ),

                "total_tokens": (
                    usage.total_tokens
                    if usage else None
                )

            }

        except groq.AuthenticationError:

            return {

                "success": False,

                "error": "Groq authentication failed."

            }

        except groq.RateLimitError:

            return {

                "success": False,

                "error": "Groq API rate limit exceeded."

            }

        except groq.APITimeoutError:

            return {

                "success": False,

                "error": "Groq request timed out."

            }

        except groq.APIConnectionError:

            return {

                "success": False,

                "error": "Unable to connect to Groq."

            }

        except groq.APIStatusError as error:

            detail = getattr(error, "message", None) or str(error)

            return {

                "success": False,

                "error": f"Groq API request failed ({error.status_code}): {detail}",

                "status_code": error.status_code,

                "request_id": getattr(
                    error,
                    "request_id",
                    None
                )

            }

    # =====================================================
    # SINGLE-SHOT STRUCTURED VISUAL ANALYSIS (JSON)
    # =====================================================

    @staticmethod
    def _parse_json_response(text):

        cleaned = text.strip()

        fence_match = re.search(
            r"```(?:json)?\s*(\{.*\})\s*```",
            cleaned,
            flags=re.DOTALL
        )

        if fence_match:
            cleaned = fence_match.group(1).strip()

        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        brace_match = re.search(
            r"\{.*\}",
            cleaned,
            flags=re.DOTALL
        )

        if brace_match:
            try:
                parsed = json.loads(brace_match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass

        return None

    def generate_structured_analysis(

        self,

        before,

        after,

        evidence,

        overlay=None

    ):

        question = (
            "Carefully inspect Image 1 (Before), Image 2 (After), and Image 3 (Overlay). "
            "Be concrete and specific about what changed, where it is in the image "
            "(upper/middle/lower, left/centre/right), and what stayed the same. "
            "Return ONLY valid JSON with keys: "
            "summary, before_appearance, new_structures, "
            "object_counts (exact or best-effort count of new/removed/changed structures), "
            "vegetation_and_land, infrastructure_development, "
            "dominant_visual_region, visual_confidence (High/Medium/Low), "
            "confidence_reason. No markdown, no numerical percentages."
        )

        result = self.ask(
            before,
            after,
            evidence,
            question,
            overlay=overlay
        )

        if not result.get("success"):
            return result

        parsed = self._parse_json_response(result["answer"])

        if parsed is None:
            parsed = {
                "summary": result["answer"],
                "before_appearance": "",
                "new_structures": "",
                "object_counts": "",
                "vegetation_and_land": "",
                "infrastructure_development": "",
                "dominant_visual_region": "",
                "visual_confidence": "Medium",
                "confidence_reason": "Returned unstructured visual summary."
            }

        parsed["model"] = result.get("model")
        parsed["response_time_ms"] = result.get("response_time_ms")
        parsed["total_tokens"] = result.get("total_tokens")

        return {
            "success": True,
            "knowledge": parsed,
            "model": result.get("model"),
            "response_time_ms": result.get("response_time_ms"),
            "total_tokens": result.get("total_tokens")
        }

    # =====================================================
    # TEXT-ONLY FOLLOW-UP USING CACHED VLM KNOWLEDGE
    # =====================================================

    def ask_followup(

        self,

        question,

        vlm_knowledge,

        evidence

    ):

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        question = question.strip()

        if len(question) > 1500:
            raise ValueError("Question exceeds 1500 characters.")

        start = time.perf_counter()

        evidence_context = EvidenceFusion.build_vlm_context(evidence)
        cached_json = json.dumps(
            vlm_knowledge or {},
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are GeoReason, a satellite image assistant. "
                    "Directly answer the user's specific question in 1-3 sentences "
                    "using the cached visual analysis JSON and detector evidence JSON below. "
                    "Do not repeat the entire summary unless asked. "
                    "If the exact detail (such as an exact count) is not in the cached JSON, "
                    "state what is known from the cached JSON and clearly note what cannot be confirmed."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Cached visual analysis:\n{cached_json}\n\n"
                    f"Detector evidence:\n{evidence_context}\n\n"
                    f"User question:\n{question}"
                )
            }
        ]

        try:

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_completion_tokens=self.max_tokens
            )

            choice = response.choices[0]
            answer = choice.message.content

            if not answer or not answer.strip():
                return {
                    "success": False,
                    "error": "Model returned an empty answer.",
                    "finish_reason": choice.finish_reason
                }

            elapsed = time.perf_counter() - start
            usage = response.usage

            return {
                "success": True,
                "model": self.model,
                "question": question,
                "answer": answer.strip(),
                "finish_reason": choice.finish_reason,
                "response_time_ms": round(elapsed * 1000, 3),
                "prompt_tokens": usage.prompt_tokens if usage else None,
                "completion_tokens": usage.completion_tokens if usage else None,
                "total_tokens": usage.total_tokens if usage else None
            }

        except groq.AuthenticationError:
            return {"success": False, "error": "Groq authentication failed."}
        except groq.RateLimitError:
            return {"success": False, "error": "Groq API rate limit exceeded."}
        except groq.APITimeoutError:
            return {"success": False, "error": "Groq request timed out."}
        except groq.APIConnectionError:
            return {"success": False, "error": "Unable to connect to Groq."}
        except groq.APIStatusError as error:
            detail = getattr(error, "message", None) or str(error)
            return {
                "success": False,
                "error": f"Groq API request failed ({error.status_code}): {detail}",
                "status_code": error.status_code,
                "request_id": getattr(error, "request_id", None)
            }

    # =====================================================
    # AUTOMATIC CHANGE CAPTIONING
    # =====================================================

    def generate_caption(

        self,

        before,

        after,

        evidence,

        overlay=None

    ):

            question = """

    Describe the visible geographical transformation
    between the two satellite images.

    Discuss:

    - Original land appearance.
    - Newly visible structures.
    - Visible changes in vegetation or infrastructure.

    Only mention objects that can be identified reliably.

    Do not generate numerical measurements.
    Do not interpret model confidence.
    Do not speculate about construction purpose.

    Use a maximum of 100 words.

    """

            return self.ask(

                before,

                after,

                evidence,

                question,

                overlay=overlay

            )

    # =====================================================
    # SERVICE INFORMATION
    # =====================================================

    def get_service_info(self):

        return {

            "provider": "Groq",

            "vision_model": self.model,

            "temperature": self.temperature,

            "max_tokens": self.max_tokens,

            "vqa_enabled": Config.ENABLE_VQA,

            "advanced_reasoning":
                Config.ENABLE_ADVANCED_REASONING

        }