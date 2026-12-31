"use strict";

// =====================================================
// GEOREASON APPLICATION STATE
// =====================================================

window.GeoReason = {

    analysisId: null,

    analysis: null,

    visualizations: null,

    activeView: "compare",

    processing: false,

    cache: {}

};


// =====================================================
// DOM HELPER
// =====================================================

function getElement(id) {

    return document.getElementById(id);

}


// =====================================================
// SYSTEM HEALTH
// =====================================================

async function checkSystemHealth() {

    const indicator = getElement("systemIndicator");

    const status = getElement("systemStatus");

    if (!indicator || !status) return;

    try {

        const response = await fetch("/health");

        if (!response.ok) {

            throw new Error("Server unavailable");

        }

        const data = await response.json();

        if (data.status !== "healthy") {

            throw new Error("Detection engine unavailable");

        }

        indicator.classList.remove("offline");

        status.textContent = "System online";

    } catch (error) {

        indicator.classList.add("offline");

        status.textContent = "System offline";

    }

}


// =====================================================
// DYNAMIC RESOLUTION INDICATOR
// =====================================================

window.GeoReason.dimensions = { before: null, after: null };

function updateResolutionLabels() {

    const dims = window.GeoReason.dimensions;
    const hintDims = getElement("uploadResolutionDims");
    const viewerRes = getElement("viewerResolution");

    const parts = [];
    if (dims.before) parts.push(`Before: ${dims.before}`);
    if (dims.after) parts.push(`After: ${dims.after}`);

    if (parts.length > 0) {
        const text = parts.join(" · ");
        if (hintDims) hintDims.textContent = text;
        if (viewerRes) viewerRes.textContent = text;
    }

}

// =====================================================
// IMAGE UPLOAD PREVIEWS
// =====================================================

function initializeUpload(type) {

    const input = getElement(`${type}Input`);

    const preview = getElement(`${type}Preview`);

    const placeholder = getElement(
        `${type}Placeholder`
    );

    const zone = input.closest(".upload-zone");

    let previewURL = null;

    preview.addEventListener("load", () => {
        if (preview.naturalWidth && preview.naturalHeight) {
            window.GeoReason.dimensions[type] =
                `${preview.naturalWidth} × ${preview.naturalHeight}`;
            updateResolutionLabels();
        }
    });

    input.addEventListener("change", () => {

        const file = input.files[0];

        if (!file) return;

        if (previewURL) {

            URL.revokeObjectURL(previewURL);

        }

        previewURL = URL.createObjectURL(file);

        preview.src = previewURL;

        preview.hidden = false;

        placeholder.hidden = true;

        getElement("analysisError").textContent = "";

    });

    zone.addEventListener("dragover", event => {

        event.preventDefault();

        zone.classList.add("dragging");

    });

    zone.addEventListener("dragleave", () => {

        zone.classList.remove("dragging");

    });

    zone.addEventListener("drop", event => {

        event.preventDefault();

        zone.classList.remove("dragging");

        const files = event.dataTransfer.files;

        if (files.length !== 1) {

            showError("Please drop one image at a time.");

            return;

        }

        input.files = files;

        input.dispatchEvent(new Event("change"));

    });

}


// =====================================================
// LOADING OVERLAY
// =====================================================

function showLoading(message) {

    getElement("loadingMessage").textContent = message;

    getElement("loadingOverlay").hidden = false;

}


function hideLoading() {

    getElement("loadingOverlay").hidden = true;

}


// =====================================================
// DISPLAY ERRORS
// =====================================================

function showError(message) {

    getElement("analysisError").textContent = message;

}


// =====================================================
// UPDATE ANALYTICS
// =====================================================

function updateMetrics(data) {

    const metricsGrid = getElement("metricsGrid");
    const evidencePanel = getElement("spatialEvidencePanel");

    if (metricsGrid) {
        metricsGrid.hidden = false;
        metricsGrid.classList.add("panel-reveal");
    }

    if (evidencePanel) {
        evidencePanel.hidden = false;
        evidencePanel.classList.add("panel-reveal");
    }

    const evidence = data.evidence;

    const detection = evidence.detection;

    const spatial = evidence.spatial_reasoning;

    const reliability = evidence.reliability;

    getElement("changeMetric").textContent =
        `${detection.change_percentage.toFixed(2)}%`;

    getElement("pixelMetric").textContent =
        detection.changed_pixels.toLocaleString();

    const stabilityEl = getElement("stabilityMetric");
    const stabilityTip = getElement("stabilityTooltip");

    if (spatial.agreement_percentage !== null) {
        stabilityEl.textContent = `${spatial.agreement_percentage.toFixed(0)}%`;
        if (stabilityTip) {
            stabilityTip.title =
                `${spatial.supporting_votes} of ${spatial.total_predictions} shifted predictions agree on the dominant region.`;
        }
    } else {
        stabilityEl.textContent = "N/A";
        if (stabilityTip) {
            stabilityTip.title =
                `Withheld: ${reliability.reason}`;
        }
    }

    const reviewBanner = getElement("reviewAlertBanner");
    if (reviewBanner) {
        if (spatial.decision === "review" || reliability.alignment_warning) {
            const msgParts = [];
            if (spatial.decision === "review") {
                msgParts.push(
                    `Review required (${reliability.pixel_disagreement_percentage.toFixed(2)}% pixel disagreement): ${reliability.reason}`
                );
            }
            if (reliability.alignment_warning) {
                msgParts.push(`Alignment warning: ${reliability.alignment_warning}`);
            }
            reviewBanner.textContent = msgParts.join(" · ");
            reviewBanner.hidden = false;
        } else {
            reviewBanner.textContent = "";
            reviewBanner.hidden = true;
        }
    }

    getElement("timeMetric").textContent =
        `${(data.performance.total_processing_ms / 1000).toFixed(2)}s`;

    const activeLocations =
        Array.isArray(spatial.active_locations)
        && spatial.active_locations.length > 0
            ? spatial.active_locations.join(", ")
            : null;

    getElement("locationMetric").textContent =
        activeLocations
        || spatial.dominant_location
        || "Not reported";

    getElement("disagreementMetric").textContent =
        `${reliability.pixel_disagreement_percentage.toFixed(2)}%`;

    getElement("votesMetric").textContent =
        spatial.agreement_percentage !== null

            ? `${spatial.supporting_votes} / ${spatial.total_predictions}`

            : "N/A";

    getElement("deviationMetric").textContent =
        `${reliability.change_area_std_pp.toFixed(3)} pp`;

    getElement("analysisSummary").textContent =
        evidence.summary;

    getElement("reliabilitySummary").textContent =
        reliability.alignment_warning
            ? `${evidence.reliability_summary} Warning: ${reliability.alignment_warning}`
            : evidence.reliability_summary;

    const captionEl = getElement("vlmCaption");

    if (captionEl) {

        if (data.vlm_caption && data.vlm_caption.success) {

            captionEl.textContent =
                `VLM visual summary (${data.vlm_caption.model}): `
                + data.vlm_caption.caption;

        } else if (data.vlm_caption && data.vlm_caption.error) {

            captionEl.textContent =
                `VLM caption unavailable: ${data.vlm_caption.error}`;

        } else {

            captionEl.textContent = "";

        }

    }

    const reportBtn = getElement("downloadReportBtn");

    if (reportBtn) {

        reportBtn.disabled = false;

        reportBtn.onclick = () => {

            window.location.href =
                `/api/report/${GeoReason.analysisId}?format=markdown`;

        };

    }

    const badge = getElement("decisionBadge");

    const decisions = {

        exact: "Exact location",

        regional: "Regional location",

        review: "Review required",

        no_significant_change: "No significant change"

    };

    badge.textContent =
        decisions[spatial.decision] || "Unknown";

    badge.classList.toggle(
        "review",
        spatial.decision === "review"
    );

}


// =====================================================
// RUN ANALYSIS
// =====================================================

async function runAnalysis(event) {

    event.preventDefault();

    if (GeoReason.processing) return;

    const before = getElement("beforeInput").files[0];

    const after = getElement("afterInput").files[0];

    if (!before || !after) {

        showError("Please select both satellite images.");

        return;

    }

    const maximumSize = 16 * 1024 * 1024;

    if (before.size + after.size >= maximumSize) {

        showError("Combined image size must be below 16 MiB.");

        return;

    }

    const form = getElement("analysisForm");

    const formData = new FormData(form);

    const externalToggle = document.getElementById("externalAI");

    const allowExternal =
        externalToggle && externalToggle.checked
            ? "true"
            : "false";

    formData.set("allow_external", allowExternal);

    const detector =
        (formData.get("detector") || "rf").toString();

    const pairKey =
        `${before.name}:${before.size}:${before.lastModified}`
        + `|${after.name}:${after.size}:${after.lastModified}`;

    const cacheKey = `${pairKey}|${detector}|${allowExternal}`;

    if (GeoReason.cache[cacheKey]) {

        const cached = GeoReason.cache[cacheKey];

        GeoReason.analysisId = cached.analysis_id;

        GeoReason.analysis = cached;

        GeoReason.visualizations = cached.visualizations;

        updateMetrics(cached);

        window.initializeViewer(cached.visualizations);

        window.initializeChat();

        getElement("exportBtn").disabled = false;

        return;

    }

    GeoReason.processing = true;

    getElement("analyzeBtn").disabled = true;

    getElement("analysisError").textContent = "";

    showLoading(
        "Running change detection and spatial stability voting..."
    );

    try {

        const response = await fetch("/api/analyze", {

            method: "POST",

            body: formData

        });

        const data = await response.json();

        if (!response.ok || !data.success) {

            throw new Error(
                data.error || "Analysis failed."
            );

        }

        GeoReason.cache[cacheKey] = data;

        GeoReason.analysisId = data.analysis_id;

        GeoReason.analysis = data;

        GeoReason.visualizations = data.visualizations;

        updateMetrics(data);

        window.initializeViewer(data.visualizations);

        window.initializeChat();

        getElement("exportBtn").disabled = false;

        console.log(
            "GeoReason analysis completed.",
            data.performance
        );

    } catch (error) {

        showError(error.message);

        console.error(error);

    } finally {

        GeoReason.processing = false;

        getElement("analyzeBtn").disabled = false;

        hideLoading();

    }

}


// =====================================================
// EXPORT ANALYSIS JSON
// =====================================================

function exportAnalysis() {

    if (!GeoReason.analysis) return;

    const data = GeoReason.analysis;

    const exported = {

        project: "GeoReason",

        exported_at: new Date().toISOString(),

        evidence: data.evidence,

        spatial_grid: data.spatial_grid,

        perturbation_areas: data.perturbation_areas,

        performance: data.performance

    };

    const blob = new Blob(

        [JSON.stringify(exported, null, 4)],

        {type: "application/json"}

    );

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;

    link.download = `GeoReason_${Date.now()}.json`;

    document.body.appendChild(link);

    link.click();

    link.remove();

    setTimeout(() => URL.revokeObjectURL(url), 1000);

}


// =====================================================
// RESET ANALYSIS
// =====================================================

async function resetAnalysis() {

    if (GeoReason.analysisId) {

        try {

            await fetch(

                `/api/analysis/${GeoReason.analysisId}`,

                {method: "DELETE"}

            );

        } catch (error) {

            console.error(error);

        }

    }

    window.location.reload();

}


// =====================================================
// INITIALIZE DASHBOARD
// =====================================================

document.addEventListener("DOMContentLoaded", () => {

    checkSystemHealth();

    setInterval(checkSystemHealth, 60000);

    initializeUpload("before");

    initializeUpload("after");

    getElement("analysisForm").addEventListener(
        "submit",
        runAnalysis
    );

    getElement("newAnalysisBtn").addEventListener(
        "click",
        resetAnalysis
    );

    getElement("exportBtn").addEventListener(
        "click",
        exportAnalysis
    );

    const inspector = getElement("rightInspector");
    const inspectorToggleBtn = getElement("inspectorToggleBtn");
    const closeInspectorBtn = getElement("closeInspectorBtn");
    const evidenceTabBtn = getElement("inspectorTabEvidenceBtn");
    const chatTabBtn = getElement("inspectorTabChatBtn");
    const evidencePane = getElement("spatialEvidencePanel");
    const chatPane = getElement("chatDrawer");

    function switchInspectorTab(tab) {
        const isEvidence = tab === "evidence";
        if (evidenceTabBtn && chatTabBtn) {
            evidenceTabBtn.classList.toggle("active", isEvidence);
            evidenceTabBtn.setAttribute("aria-selected", String(isEvidence));
            chatTabBtn.classList.toggle("active", !isEvidence);
            chatTabBtn.setAttribute("aria-selected", String(!isEvidence));
        }
        if (evidencePane) evidencePane.hidden = !isEvidence;
        if (chatPane) chatPane.hidden = isEvidence;
    }

    function setInspectorOpen(open) {
        if (!inspector) return;
        inspector.classList.toggle("is-open", open);
        if (inspectorToggleBtn) {
            inspectorToggleBtn.setAttribute("aria-expanded", String(open));
        }
    }

    if (evidenceTabBtn) {
        evidenceTabBtn.addEventListener("click", () => switchInspectorTab("evidence"));
    }

    if (chatTabBtn) {
        chatTabBtn.addEventListener("click", () => switchInspectorTab("chat"));
    }

    if (inspectorToggleBtn) {
        inspectorToggleBtn.addEventListener("click", () => {
            const isOpen = inspector && inspector.classList.contains("is-open");
            if (!isOpen) switchInspectorTab("chat");
            setInspectorOpen(!isOpen);
        });
    }

    if (closeInspectorBtn) {
        closeInspectorBtn.addEventListener("click", () => setInspectorOpen(false));
    }

    // Direct drag-and-drop onto center canvas (1 or 2 images)
    const viewerDropZone = getElement("viewerDropZone");
    if (viewerDropZone) {
        viewerDropZone.addEventListener("dragover", event => {
            event.preventDefault();
            viewerDropZone.classList.add("dragging");
        });

        viewerDropZone.addEventListener("dragleave", () => {
            viewerDropZone.classList.remove("dragging");
        });

        viewerDropZone.addEventListener("drop", event => {
            event.preventDefault();
            viewerDropZone.classList.remove("dragging");

            const files = Array.from(event.dataTransfer.files || []).filter(
                f => /\.(png|jpe?g|webp)$/i.test(f.name) || (f.type && f.type.startsWith("image/"))
            );

            if (files.length === 0) {
                showError("Please drop PNG, JPG, or WebP images.");
                return;
            }

            const beforeInput = getElement("beforeInput");
            const afterInput = getElement("afterInput");

            function assignFile(input, file) {
                const dt = new DataTransfer();
                dt.items.add(file);
                input.files = dt.files;
                input.dispatchEvent(new Event("change", { bubbles: true }));
            }

            if (files.length >= 2) {
                assignFile(beforeInput, files[0]);
                assignFile(afterInput, files[1]);
            } else if (!beforeInput.files.length) {
                assignFile(beforeInput, files[0]);
            } else {
                assignFile(afterInput, files[0]);
            }
        });
    }

});

// =========================================================
// DEMONSTRATION SAMPLE LOADER (AUTO-LOAD ON SELECT)
// =========================================================

async function loadSampleImages() {

    const selector = document.getElementById("sampleSelector");
    const errorBox = document.getElementById("analysisError");

    const sample = selector.value;

    if (!sample || GeoReason.processing) {
        return;
    }

    selector.disabled = true;
    errorBox.textContent = "";

    try {

        const [beforeResponse, afterResponse] = await Promise.all([
            fetch(`/static/samples/${sample}_before.png`),
            fetch(`/static/samples/${sample}_after.png`)
        ]);

        if (!beforeResponse.ok || !afterResponse.ok) {
            throw new Error("Unable to load sample images.");
        }

        const [beforeBlob, afterBlob] = await Promise.all([
            beforeResponse.blob(),
            afterResponse.blob()
        ]);

        const beforeFile = new File(
            [beforeBlob],
            `${sample}_before.png`,
            { type: "image/png" }
        );

        const afterFile = new File(
            [afterBlob],
            `${sample}_after.png`,
            { type: "image/png" }
        );

        const beforeInput = document.getElementById("beforeInput");
        const afterInput = document.getElementById("afterInput");

        const beforeTransfer = new DataTransfer();
        const afterTransfer = new DataTransfer();

        beforeTransfer.items.add(beforeFile);
        afterTransfer.items.add(afterFile);

        beforeInput.files = beforeTransfer.files;
        afterInput.files = afterTransfer.files;

        beforeInput.dispatchEvent(new Event("change", {
            bubbles: true
        }));

        afterInput.dispatchEvent(new Event("change", {
            bubbles: true
        }));

        // Clear previous geographical metadata

        document.getElementById("location").value = "";
        document.getElementById("beforeDate").value = "";
        document.getElementById("afterDate").value = "";
        const reportEl = document.getElementById("reportText");
        if (reportEl) reportEl.value = "";

        // Reset external AI consent

        document.getElementById("externalAI").checked = false;

        // Automatically run change detection

        document.getElementById("analysisForm").requestSubmit();

    } catch (error) {

        console.error("Sample loading failed:", error);

        errorBox.textContent = error.message;

    } finally {

        selector.disabled = false;

    }

}


// =========================================================
// REGISTER SAMPLE LOADER
// =========================================================

document.addEventListener("DOMContentLoaded", () => {

    const selector = document.getElementById("sampleSelector");

    if (selector) {
        selector.addEventListener("change", loadSampleImages);
    }

});