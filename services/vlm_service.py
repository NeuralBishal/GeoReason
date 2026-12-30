import base64
import io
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
    def encode_image(image):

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

        buffer = io.BytesIO()

        pil_image.save(
            buffer,
            format="PNG"
        )

        encoded = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        return f"data:image/png;base64,{encoded}"

    # =====================================================
    # BUILD MULTIMODAL REQUEST
    # =====================================================

    def build_messages(

        self,

        before,

        after,

        evidence,

        question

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

        user_prompt = f"""
Analyze the two satellite images and the supplied
change detection evidence.

Image 1 represents the earlier observation.
Image 2 represents the later observation.

Structured evidence:

{evidence_context}

User question:

{question}

Answer the question using visual observations
and the supplied measurements.

Clearly distinguish observed visual changes
from calculated measurements.

Avoid unsupported assumptions.
"""

        messages = [

            {

                "role": "system",

                "content": system_prompt

            },

            {

                "role": "user",

                "content": [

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

                    },

                    {

                        "type": "text",

                        "text": user_prompt

                    }

                ]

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

        question

    ):

        start = time.perf_counter()

        messages = self.build_messages(

            before,

            after,

            evidence,

            question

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

            return {

                "success": False,

                "error": "Groq API request failed.",

                "status_code": error.status_code,

                "request_id": getattr(
                    error,
                    "request_id",
                    None
                )

            }

    # =====================================================
    # AUTOMATIC CHANGE CAPTIONING
    # =====================================================

    def generate_caption(

        self,

        before,

        after,

        evidence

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

                question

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