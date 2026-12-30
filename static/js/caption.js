"use strict";

// =========================================================
// GEOREASON AI CAPTION MANAGEMENT
// =========================================================

(() => {

    let currentCaption = null;

    let generating = false;

    let generationVersion = 0;

    let activeController = null;

    const byId = id => document.getElementById(id);


    // =====================================================
    // INITIALIZE CAPTION PANEL
    // =====================================================

    window.initializeCaption = function () {

        generationVersion++;

        if (activeController) {

            activeController.abort();

            activeController = null;

        }

        generating = false;

        currentCaption = null;

        window.GeoReason.caption = null;

        byId("captionResult").hidden = true;

        byId("captionLoading").hidden = true;

        byId("captionError").hidden = true;

        byId("copyCaptionBtn").hidden = true;

        byId("captionReview").hidden = true;

        byId("generateCaptionBtn").disabled =
            !window.GeoReason.analysisId;

        byId("generateCaptionBtn").textContent =
            "✦ Generate AI Caption";

        byId("copyCaptionBtn").textContent =
            "Copy caption";

    };


    // =====================================================
    // DISPLAY ERROR MESSAGE
    // =====================================================

    function showCaptionError(message) {

        const errorBox = byId("captionError");

        errorBox.textContent = message;

        errorBox.hidden = false;

    }


    // =====================================================
    // GENERATE CAPTION
    // =====================================================

    async function generateCaption() {

        if (generating || window.GeoReason.processing) {

            return;

        }

        const analysisId = window.GeoReason.analysisId;

        if (!analysisId) {

            showCaptionError(
                "Please analyze an image pair first."
            );

            return;

        }

        const permission = byId("externalAI");

        if (!permission.checked) {

            showCaptionError(
                "Enable cloud visual reasoning in the " +
                "GeoReason AI panel to generate a caption."
            );

            return;

        }

        const version = ++generationVersion;

        generating = true;

        activeController = new AbortController();

        const controller = activeController;

        const button = byId("generateCaptionBtn");

        button.disabled = true;

        button.textContent = "Generating...";

        byId("captionLoading").hidden = false;

        byId("captionError").hidden = true;


        // -------------------------------------------------
        // REQUEST TIMEOUT
        // -------------------------------------------------

        const timeout = setTimeout(() => {

            controller.abort();

        }, 210000);


        try {

            const response = await fetch(

                "/api/chat/caption",

                {

                    method: "POST",

                    headers: {

                        "Content-Type": "application/json"

                    },

                    body: JSON.stringify({

                        analysis_id: analysisId,

                        allow_external: true

                    }),

                    signal: controller.signal

                }

            );

            const data = await response.json();


            // ---------------------------------------------
            // PREVENT STALE RESULTS
            // ---------------------------------------------

            if (

                version !== generationVersion ||

                analysisId !== window.GeoReason.analysisId

            ) {

                return;

            }

            if (!response.ok || !data.success) {

                throw new Error(

                    data.error ||

                    "Unable to generate caption."

                );

            }

            if (data.analysis_id !== analysisId) {

                throw new Error(
                    "Caption belongs to a different analysis."
                );

            }

            currentCaption = data.caption;

            window.GeoReason.caption = data;

            renderCaption(data);

        } catch (error) {

            if (version !== generationVersion) {

                return;

            }

            if (error.name === "AbortError") {

                showCaptionError(
                    "Caption generation timed out. Please retry."
                );

            } else {

                showCaptionError(error.message);

            }

        } finally {

            clearTimeout(timeout);

            if (version === generationVersion) {

                generating = false;

                activeController = null;

                button.disabled = false;

                button.textContent = currentCaption
                    ? "↻ Regenerate caption"
                    : "✦ Generate AI Caption";

                byId("captionLoading").hidden = true;

            }

        }

    }


    // =====================================================
    // RENDER GENERATED CAPTION
    // =====================================================

    function renderCaption(data) {

        const caption = data.caption;

        const generation = data.generation;


        // -------------------------------------------------
        // VISUAL INTERPRETATION
        // -------------------------------------------------

        byId("captionDescription").textContent =
            caption.visual_description;

        byId("captionMeasurement").textContent =
            caption.measurement;

        byId("captionLocation").textContent =
            caption.location ||
            "No reliable dominant location reported.";

        byId("captionReliability").textContent =
            caption.reliability;

        byId("captionReview").hidden =
            !caption.review_required;


        // -------------------------------------------------
        // MODEL PERFORMANCE
        // -------------------------------------------------

        byId("captionModel").textContent =
            generation.model || "Unavailable";

        byId("captionTime").textContent =

            Number.isFinite(generation.response_time_ms)

                ? (
                    generation.response_time_ms / 1000
                ).toFixed(2) + " s"

                : "N/A";

        byId("captionTokens").textContent =

            Number.isFinite(generation.total_tokens)

                ? generation.total_tokens.toLocaleString()

                : "N/A";

        const wordCount = caption.visual_description
            .trim()
            .split(/\s+/)
            .filter(Boolean)
            .length;

        byId("captionWords").textContent =
            wordCount;


        // -------------------------------------------------
        // DISPLAY RESULT
        // -------------------------------------------------

        byId("captionResult").hidden = false;

        byId("copyCaptionBtn").hidden = false;

        byId("captionError").hidden = true;

        byId("captionResult").scrollIntoView({

            behavior: "smooth",

            block: "nearest"

        });

    }


    // =====================================================
    // COPY CAPTION
    // =====================================================

    async function copyCaption() {

        if (!currentCaption) {

            return;

        }

        const button = byId("copyCaptionBtn");

        const content = [

            "GeoReason — Change Interpretation",

            "",

            "Visual interpretation",

            currentCaption.visual_description,

            "",

            "Measured change",

            currentCaption.measurement,

            "",

            "Dominant location",

            currentCaption.location || "Unavailable",

            "",

            "Reliability",

            currentCaption.reliability,

            "",

            "Human review required: " +

                (currentCaption.review_required
                    ? "Yes"
                    : "No")

        ].join("\n");

        try {

            await navigator.clipboard.writeText(content);

            button.textContent = "✓ Copied";

            setTimeout(() => {

                button.textContent = "Copy caption";

            }, 2000);

        } catch (error) {

            showCaptionError(
                "Unable to access clipboard. " +
                "Please copy the description manually."
            );

        }

    }


    // =====================================================
    // REGISTER EVENT LISTENERS
    // =====================================================

    document.addEventListener("DOMContentLoaded", () => {

        byId("generateCaptionBtn").addEventListener(

            "click",

            generateCaption

        );

        byId("copyCaptionBtn").addEventListener(

            "click",

            copyCaption

        );

        byId("externalAI").addEventListener(

            "change",

            event => {

                if (event.target.checked) {

                    byId("captionError").hidden = true;

                }

            }

        );

    });

})();