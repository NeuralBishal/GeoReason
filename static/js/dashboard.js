"use strict";

// =====================================================
// GEOREASON APPLICATION STATE
// =====================================================

window.GeoReason = {

    analysisId: null,

    analysis: null,

    visualizations: null,

    activeView: "compare",

    processing: false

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

    const evidence = data.evidence;

    const detection = evidence.detection;

    const spatial = evidence.spatial_reasoning;

    const reliability = evidence.reliability;

    getElement("changeMetric").textContent =
        `${detection.change_percentage.toFixed(2)}%`;

    getElement("pixelMetric").textContent =
        detection.changed_pixels.toLocaleString();

    getElement("stabilityMetric").textContent =
        spatial.agreement_percentage !== null

            ? `${spatial.agreement_percentage.toFixed(0)}%`

            : "N/A";

    getElement("timeMetric").textContent =
        `${(data.performance.total_processing_ms / 1000).toFixed(2)}s`;

    getElement("locationMetric").textContent =
        spatial.dominant_location || "Not reported";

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
        evidence.reliability_summary;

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

    const previousId = GeoReason.analysisId;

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

        GeoReason.analysisId = data.analysis_id;

        GeoReason.analysis = data;

        GeoReason.visualizations = data.visualizations;

        updateMetrics(data);

        window.initializeViewer(data.visualizations);

        window.initializeChat();
        window.initializeCaption();
        getElement("exportBtn").disabled = false;

        if (previousId && previousId !== data.analysis_id) {

            fetch(`/api/analysis/${previousId}`, {

                method: "DELETE"

            }).catch(console.error);

        }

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

function exportJSON() {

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

});

// =========================================================
// DEMONSTRATION SAMPLE LOADER
// =========================================================

async function loadSampleImages() {

    const selector = document.getElementById("sampleSelector");
    const button = document.getElementById("loadSampleBtn");
    const errorBox = document.getElementById("analysisError");

    const sample = selector.value;

    if (!sample) {
        errorBox.textContent = "Please select a sample first.";
        return;
    }

    if (GeoReason.processing || button.disabled) {
        return;
    }

    button.disabled = true;
    button.textContent = "Loading...";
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

        // Reset external AI consent

        document.getElementById("externalAI").checked = false;

        // Automatically run change detection

        document.getElementById("analysisForm").requestSubmit();

    } catch (error) {

        console.error("Sample loading failed:", error);

        errorBox.textContent = error.message;

    } finally {

        button.disabled = false;
        button.textContent = "Load sample";

    }

}


// =========================================================
// REGISTER SAMPLE LOADER
// =========================================================

document.addEventListener("DOMContentLoaded", () => {

    const button = document.getElementById("loadSampleBtn");

    if (button) {
        button.addEventListener("click", loadSampleImages);
    }

});

// =========================================================
// GEOREASON EXPORT MANAGEMENT
// =========================================================

let pdfExportRunning = false;


// =========================================================
// CREATE EXPORT MENU
// =========================================================

function initializeExportMenu() {

    const exportButton = document.getElementById(
        "exportBtn"
    );

    if (!exportButton || document.getElementById("exportMenu")) {
        return;
    }

    const wrapper = document.createElement("div");

    wrapper.className = "export-wrapper";

    exportButton.parentNode.insertBefore(
        wrapper,
        exportButton
    );

    wrapper.appendChild(exportButton);

    exportButton.setAttribute("aria-expanded", "false");

    exportButton.setAttribute("aria-controls", "exportMenu");

    const menu = document.createElement("div");

    menu.id = "exportMenu";

    menu.className = "export-menu";

    menu.hidden = true;

    menu.innerHTML = `

        <div class="export-menu-header">

            Export analysis

        </div>

        <button
            type="button"
            class="export-option"
            id="exportPdfBtn"
        >

            <div class="export-icon pdf-icon">
                PDF
            </div>

            <div class="export-description">

                <strong>PDF Report</strong>

                <span>
                    Complete analysis with visualizations
                </span>

            </div>

        </button>

        <button
            type="button"
            class="export-option"
            id="exportJsonBtn"
        >

            <div class="export-icon json-icon">
                { }
            </div>

            <div class="export-description">

                <strong>JSON Data</strong>

                <span>
                    Structured analysis and measurements
                </span>

            </div>

        </button>

        <div
            id="exportStatus"
            class="export-status"
            role="status"
            hidden
        ></div>

    `;

    wrapper.appendChild(menu);


    // -------------------------------------------------
    // PDF EXPORT
    // -------------------------------------------------

    document.getElementById(
        "exportPdfBtn"
    ).addEventListener(

        "click",

        exportPDF

    );


    // -------------------------------------------------
    // JSON EXPORT
    // -------------------------------------------------

    document.getElementById(
        "exportJsonBtn"
    ).addEventListener("click", () => {

        exportJSON();

        closeExportMenu();

    });


    // -------------------------------------------------
    // CLOSE MENU WHEN CLICKING OUTSIDE
    // -------------------------------------------------

    document.addEventListener("click", event => {

        if (!wrapper.contains(event.target)) {

            closeExportMenu();

        }

    });


    // -------------------------------------------------
    // ESCAPE KEY SUPPORT
    // -------------------------------------------------

    document.addEventListener("keydown", event => {

        if (event.key === "Escape" && !menu.hidden) {

            closeExportMenu();

            exportButton.focus();

        }

    });

}


// =========================================================
// TOGGLE EXPORT MENU
// =========================================================

function exportAnalysis() {

    if (!GeoReason.analysisId || GeoReason.processing) {

        return;

    }

    const menu = document.getElementById("exportMenu");

    if (!menu) {

        return;

    }

    menu.hidden = !menu.hidden;

    document.getElementById(
        "exportBtn"
    ).setAttribute(

        "aria-expanded",

        String(!menu.hidden)

    );

    if (!pdfExportRunning) {

        document.getElementById(
            "exportStatus"
        ).hidden = true;

    }

}


// =========================================================
// CLOSE EXPORT MENU
// =========================================================

function closeExportMenu() {

    const menu = document.getElementById("exportMenu");

    if (menu) {

        menu.hidden = true;

    }

    document.getElementById(
        "exportBtn"
    )?.setAttribute("aria-expanded", "false");

}


// =========================================================
// EXPORT PDF REPORT
// =========================================================

async function exportPDF() {

    if (

        !GeoReason.analysisId ||

        GeoReason.processing ||

        pdfExportRunning

    ) {

        return;

    }

    const analysisId = GeoReason.analysisId;

    const button = document.getElementById(
        "exportPdfBtn"
    );

    const status = document.getElementById(
        "exportStatus"
    );

    pdfExportRunning = true;

    button.disabled = true;

    status.hidden = false;

    status.className = "export-status";

    status.textContent = "Generating PDF report...";

    const controller = new AbortController();

    const timeout = setTimeout(() => {

        controller.abort();

    }, 60000);


    try {

        const response = await fetch(

            `/api/report/${encodeURIComponent(analysisId)}/pdf`,

            {

                method: "GET",

                signal: controller.signal,

                cache: "no-store"

            }

        );

        if (!response.ok) {

            const error = await response.json().catch(
                () => ({})
            );

            throw new Error(

                error.error ||

                "Unable to generate PDF report."

            );

        }

        const contentType = response.headers.get(
            "Content-Type"
        );

        if (!contentType?.includes("application/pdf")) {

            throw new Error(
                "Server returned an invalid PDF response."
            );

        }

        const blob = await response.blob();

        if (analysisId !== GeoReason.analysisId) {

            status.hidden = true;

            return;

        }

        const url = URL.createObjectURL(blob);

        const link = document.createElement("a");

        const timestamp = new Date()
            .toISOString()
            .replace(/[:.]/g, "-");

        link.href = url;

        link.download =
            `GeoReason_Report_${timestamp}.pdf`;

        document.body.appendChild(link);

        link.click();

        link.remove();

        setTimeout(() => {

            URL.revokeObjectURL(url);

        }, 5000);

        status.className = "export-status export-success";

        status.textContent = "✓ PDF download started";

        setTimeout(() => {

            if (!pdfExportRunning) {

                closeExportMenu();

            }

        }, 1500);

    } catch (error) {

        console.error("PDF export failed:", error);

        status.className = "export-status export-error";

        status.textContent =

            error.name === "AbortError"

                ? "Report generation timed out."

                : error.message;

    } finally {

        clearTimeout(timeout);

        pdfExportRunning = false;

        button.disabled = false;

    }

}


// =========================================================
// INITIALIZE EXPORT COMPONENTS
// =========================================================

document.addEventListener(

    "DOMContentLoaded",

    initializeExportMenu

);