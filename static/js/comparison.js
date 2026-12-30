"use strict";


// =====================================================
// INITIALIZE SATELLITE VIEWER
// =====================================================

window.initializeViewer = function (visualizations) {

    GeoReason.visualizations = visualizations;

    document.getElementById(
        "emptyViewer"
    ).hidden = true;

    document.getElementById(
        "imageViewer"
    ).hidden = false;

    document.getElementById(
        "viewerControls"
    ).hidden = false;

    document.getElementById(
        "comparisonSlider"
    ).value = 50;

    switchView("compare");

};


// =====================================================
// UPDATE COMPARISON POSITION
// =====================================================

function updateComparison(value) {

    const comparisonImage = document.getElementById(
        "comparisonImage"
    );

    const line = document.getElementById(
        "comparisonLine"
    );

    comparisonImage.style.clipPath =
        `inset(0 ${100 - value}% 0 0)`;

    line.style.left = `${value}%`;

}


// =====================================================
// SWITCH SATELLITE VISUALIZATION
// =====================================================

function switchView(view) {

    if (!GeoReason.visualizations) return;

    const images = GeoReason.visualizations;

    const mainImage = document.getElementById(
        "mainImage"
    );

    const comparisonImage = document.getElementById(
        "comparisonImage"
    );

    const line = document.getElementById(
        "comparisonLine"
    );

    const slider = document.getElementById(
        "comparisonSlider"
    );

    const leftLabel = document.getElementById(
        "leftLabel"
    );

    const rightLabel = document.getElementById(
        "rightLabel"
    );

    GeoReason.activeView = view;

    document.querySelectorAll(".view-tab").forEach(tab => {

        const isActive = tab.dataset.view === view;

        tab.classList.toggle("active", isActive);
        tab.setAttribute("aria-pressed", String(isActive));

    });

    const viewer = document.getElementById(
        "imageViewer"
    );

    if (view === "compare") {

        mainImage.src = images.after;

        comparisonImage.src = images.before;

        comparisonImage.hidden = false;

        line.hidden = false;

        slider.hidden = false;

        leftLabel.hidden = false;

        rightLabel.hidden = false;

        viewer.style.cursor = "ew-resize";

        viewer.style.touchAction = "pan-y";

        updateComparison(Number(slider.value));

    } else {

        mainImage.src = images[view];

        comparisonImage.hidden = true;

        line.hidden = true;

        slider.hidden = true;

        leftLabel.hidden = true;

        rightLabel.hidden = true;

        viewer.style.cursor = "default";

        viewer.style.touchAction = "auto";

    }

}


// =====================================================
// DRAGGABLE COMPARISON
// =====================================================

function initializeComparisonControls() {

    const viewer = document.getElementById(
        "imageViewer"
    );

    const slider = document.getElementById(
        "comparisonSlider"
    );

    const grid = document.getElementById(
        "spatialGrid"
    );

    const gridToggle = document.getElementById(
        "gridToggle"
    );

    let dragging = false;

    slider.addEventListener("input", () => {

        updateComparison(Number(slider.value));

    });

    document.querySelectorAll(".view-tab").forEach(tab => {

        tab.addEventListener("click", () => {

            switchView(tab.dataset.view);

        });

    });

    gridToggle.addEventListener("change", () => {

        grid.hidden = !gridToggle.checked;

    });

    function updatePointer(event) {

        const rect = viewer.getBoundingClientRect();

        const x = event.clientX - rect.left;

        const percentage = Math.max(

            0,

            Math.min(
                100,
                (x / rect.width) * 100
            )

        );

        slider.value = percentage;

        updateComparison(percentage);

    }

    viewer.addEventListener("pointerdown", event => {

        if (GeoReason.activeView !== "compare") return;

        dragging = true;

        viewer.setPointerCapture(event.pointerId);

        updatePointer(event);

    });

    viewer.addEventListener("pointermove", event => {

        if (!dragging) return;

        updatePointer(event);

    });

    viewer.addEventListener("pointerup", () => {

        dragging = false;

    });

    viewer.addEventListener("pointercancel", () => {

        dragging = false;

    });

    viewer.addEventListener("lostpointercapture", () => {

        dragging = false;

    });

    viewer.querySelectorAll("img").forEach(image => {

        image.draggable = false;

    });

}


document.addEventListener(
    "DOMContentLoaded",
    initializeComparisonControls
);