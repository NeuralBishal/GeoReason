"use strict";

// =========================================================
// GEOREASON ADVANCED SATELLITE IMAGE VIEWER
// =========================================================

(() => {

    const byId = id => document.getElementById(id);

    const clamp = (value, minimum, maximum) =>
        Math.min(maximum, Math.max(minimum, value));


    // =====================================================
    // VIEWER STATE
    // =====================================================

    let initialized = false;

    let images = null;

    let currentView = "compare";

    let zoomLevel = 1;

    let offsetX = 0;

    let offsetY = 0;

    let dragState = null;

    const MIN_ZOOM = 1;

    const MAX_ZOOM = 8;


    // =====================================================
    // DOM ELEMENTS
    // =====================================================

    let viewer;

    let panel;

    let mainImage;

    let comparisonImage;

    let comparisonWrapper;

    let comparisonLine;

    let comparisonSlider;

    let spatialGrid;

    let toolbar;

    let legend;


    // =====================================================
    // VISUALIZATION DESCRIPTIONS
    // =====================================================

    const descriptions = {

        compare:
            "Drag the divider to compare images. " +
            "When zoomed, drag the image to pan.",

        overlay:
            "Highlighted regions represent predicted geographical changes.",

        mask:
            "White = Predicted change | Black = Predicted unchanged",

        probability_heatmap:
            "Change probability | 0 = Low | 1 = High | Threshold = 0.35",

        agreement_heatmap:
            "Pixel agreement across five spatial predictions. " +
            "Agreement does not guarantee correctness.",

        difference:
            "Visual differences may include lighting, shadows, " +
            "vegetation and structural changes."

    };


    // =====================================================
    // INITIALIZE VIEWER COMPONENTS
    // =====================================================

    function setupViewer() {

        if (initialized) {
            return;
        }

        viewer = byId("imageViewer");

        panel = viewer.closest(".viewer-panel");

        mainImage = byId("mainImage");

        comparisonImage = byId("comparisonImage");

        comparisonLine = byId("comparisonLine");

        comparisonSlider = byId("comparisonSlider");

        spatialGrid = byId("spatialGrid");


        // -------------------------------------------------
        // CREATE COMPARISON WRAPPER
        // -------------------------------------------------

        comparisonWrapper = document.createElement("div");

        comparisonWrapper.className = "gr-comparison-wrapper";

        comparisonImage.before(comparisonWrapper);

        comparisonWrapper.appendChild(comparisonImage);


        // -------------------------------------------------
        // ACCESSIBILITY
        // -------------------------------------------------

        viewer.tabIndex = 0;

        viewer.setAttribute(
            "aria-label",
            "Satellite image viewer. Use plus and minus to zoom, " +
            "arrow keys to pan and zero to reset."
        );

        mainImage.draggable = false;

        comparisonImage.draggable = false;


        // -------------------------------------------------
        // INITIALIZE COMPONENTS
        // -------------------------------------------------

        injectViewerStyles();

        createToolbar();

        createLegend();

        registerViewerEvents();

        initialized = true;

    }


    // =====================================================
    // ADD ADVANCED VIEWER STYLING
    // =====================================================

    function injectViewerStyles() {

        const style = document.createElement("style");

        style.id = "advancedViewerStyles";

        style.textContent = `

            /* =============================================
               ADVANCED VIEWER TOOLBAR
               ============================================= */

            .gr-toolbar {

                display: flex;
                align-items: center;
                flex-wrap: wrap;
                gap: 8px;

                padding: 12px 16px;

                background: var(--surface, #0d1522);

                border-bottom: 1px solid
                    var(--border, #213047);

            }

            .gr-toolbar button {

                display: inline-flex;
                align-items: center;
                justify-content: center;

                min-height: 36px;

                padding: 8px 13px;

                background: var(
                    --surface-elevated,
                    #111d2e
                );

                color: var(--text, #effaff);

                border: 1px solid
                    var(--border-light, #30435e);

                border-radius: 7px;

                font-family: inherit;
                font-size: 13px;
                font-weight: 500;

                cursor: pointer;

                transition:
                    background 0.2s ease,
                    border-color 0.2s ease,
                    color 0.2s ease;

            }

            .gr-toolbar button:hover:not(:disabled) {

                background: rgba(45, 212, 191, 0.1);

                border-color: var(--primary, #2dd4bf);

                color: var(--primary, #2dd4bf);

            }

            .gr-toolbar button:disabled {

                opacity: 0.35;

                cursor: not-allowed;

            }

            .gr-toolbar button:focus-visible {

                outline: 2px solid
                    var(--primary, #2dd4bf);

                outline-offset: 3px;

            }

            #zoomInBtn,
            #zoomOutBtn {

                width: 38px;

                font-size: 20px;

                padding: 5px;

            }

            #zoomValue {

                min-width: 65px;

                text-align: center;

                font-size: 14px;

                font-weight: 600;

                color: var(--primary, #2dd4bf);

                font-variant-numeric: tabular-nums;

            }

            #downloadViewBtn {

                margin-left: auto;

            }


            /* =============================================
               VIEWER IMAGE LAYERS
               ============================================= */

            #imageViewer {

                position: relative;

                overflow: hidden;

                touch-action: none;

                user-select: none;

                -webkit-user-select: none;

            }

            #imageViewer:focus-visible {

                outline: 2px solid
                    var(--primary, #2dd4bf);

                outline-offset: 3px;

            }

            #imageViewer img {

                position: absolute;

                inset: 0;

                width: 100%;

                height: 100%;

                object-fit: contain;

                transform-origin: center center;

                pointer-events: none;

                transition: none;

                will-change: transform;

            }

            #mainImage {

                z-index: 0;

            }

            .gr-comparison-wrapper {

                position: absolute;

                inset: 0;

                overflow: hidden;

                pointer-events: none;

                z-index: 1;

            }

            #comparisonImage {

                clip-path: none !important;

            }

            #comparisonLine {

                z-index: 3;

                pointer-events: none;

            }

            #spatialGrid {

                z-index: 2;

                transform-origin: center center;

                pointer-events: none;

                transition: none;

            }

            #imageViewer .image-label {

                z-index: 4;

                pointer-events: none;

            }

            .viewer-panel [hidden] {

                display: none !important;

            }


            /* =============================================
               VISUALIZATION LEGEND
               ============================================= */

            .gr-legend {

                display: flex;

                align-items: center;

                flex-wrap: wrap;

                gap: 12px;

                padding: 13px 18px;

                border-top: 1px solid
                    var(--border, #213047);

                background: var(
                    --surface,
                    #0d1522
                );

                color: var(
                    --text-secondary,
                    #aec0d4
                );

                font-size: 12px;

                line-height: 1.6;

            }

            .gr-gradient {

                width: 140px;

                height: 11px;

                border-radius: 5px;

                flex-shrink: 0;

            }

            .gr-probability-gradient {

                background: linear-gradient(
                    90deg,
                    #000004,
                    #420a68,
                    #932667,
                    #dd513a,
                    #fca50a,
                    #fcffa4
                );

            }

            .gr-mask-legend {

                display: flex;

                align-items: center;

                gap: 8px;

                flex-wrap: wrap;

            }

            .gr-mask-white {

                width: 14px;

                height: 14px;

                background: white;

                border-radius: 3px;

                border: 1px solid #64748b;

            }

            .gr-mask-black {

                width: 14px;

                height: 14px;

                background: black;

                border-radius: 3px;

                border: 1px solid #64748b;

            }


            /* =============================================
               FULLSCREEN VIEWER
               ============================================= */

            .viewer-panel:fullscreen,
            .viewer-panel.gr-fullscreen {

                position: fixed;

                inset: 0;

                z-index: 9999;

                width: 100%;

                height: 100vh;

                height: 100dvh;

                max-width: none;

                max-height: none;

                overflow: auto;

                box-sizing: border-box;

                background: var(
                    --surface,
                    #0d1522
                );

                border-radius: 0;

                border: none;

            }

            .viewer-panel:fullscreen .viewer-container,
            .viewer-panel.gr-fullscreen .viewer-container {

                min-height: 0;

                padding: 12px;

            }

            .viewer-panel:fullscreen #imageViewer,
            .viewer-panel.gr-fullscreen #imageViewer {

                width: min(
                    100%,
                    max(230px, calc(100dvh - 340px))
                );

            }


            /* =============================================
               MOBILE RESPONSIVENESS
               ============================================= */

            @media (max-width: 700px) {

                .gr-toolbar {

                    gap: 6px;

                    padding: 10px;

                }

                .gr-toolbar button {

                    font-size: 12px;

                    padding: 7px 10px;

                }

                #zoomValue {

                    min-width: 48px;

                }

                #downloadViewBtn {

                    margin-left: 0;

                }

                .gr-legend {

                    padding: 10px 12px;

                    font-size: 11px;

                }

                .gr-gradient {

                    width: 100px;

                }

            }

        `;

        document.head.appendChild(style);

    }


    // =====================================================
    // CREATE VIEWER TOOLBAR
    // =====================================================

    function createToolbar() {

        toolbar = document.createElement("div");

        toolbar.className = "gr-toolbar";

        toolbar.hidden = true;

        toolbar.innerHTML = `

            <button
                type="button"
                id="zoomOutBtn"
                title="Zoom out"
                aria-label="Zoom out"
            >
                −
            </button>

            <output id="zoomValue">
                1×
            </output>

            <button
                type="button"
                id="zoomInBtn"
                title="Zoom in"
                aria-label="Zoom in"
            >
                +
            </button>

            <button
                type="button"
                id="resetViewBtn"
                title="Reset zoom and position"
            >
                Reset
            </button>

            <button
                type="button"
                id="fullscreenBtn"
                title="Toggle fullscreen"
            >
                ⛶ Fullscreen
            </button>

            <button
                type="button"
                id="downloadViewBtn"
                title="Download visualization as PNG"
            >
                ↓ Download PNG
            </button>

        `;

        const viewerContainer = viewer.closest(
            ".viewer-container"
        );

        viewerContainer.before(toolbar);

    }


    // =====================================================
    // CREATE VISUALIZATION LEGEND
    // =====================================================

    function createLegend() {

        legend = document.createElement("div");

        legend.className = "gr-legend";

        legend.hidden = true;

        const viewerContainer = viewer.closest(
            ".viewer-container"
        );

        viewerContainer.after(legend);

    }


    // =====================================================
    // UPDATE VISUALIZATION LEGEND
    // =====================================================

    function updateLegend(view) {

        legend.replaceChildren();

        if (view === "probability_heatmap") {

            const gradient = document.createElement("div");

            gradient.className =
                "gr-gradient gr-probability-gradient";

            legend.appendChild(gradient);

        }

        if (view === "mask") {

            const container = document.createElement("div");

            container.className = "gr-mask-legend";

            container.innerHTML = `

                <span class="gr-mask-white"></span>

                <span>Predicted change</span>

                <span class="gr-mask-black"></span>

                <span>Predicted unchanged</span>

            `;

            legend.appendChild(container);

            return;

        }

        const description = document.createElement("span");

        description.textContent = descriptions[view] || "";

        legend.appendChild(description);

    }


    // =====================================================
    // APPLY SYNCHRONIZED ZOOM AND PAN
    // =====================================================

    function applyTransform() {

        const maximumOffset = (zoomLevel - 1) / 2;

        offsetX = clamp(
            offsetX,
            -maximumOffset,
            maximumOffset
        );

        offsetY = clamp(
            offsetY,
            -maximumOffset,
            maximumOffset
        );

        const transform = `
            translate(
                ${offsetX * 100}%,
                ${offsetY * 100}%
            )
            scale(${zoomLevel})
        `;

        mainImage.style.transform = transform;

        comparisonImage.style.transform = transform;

        spatialGrid.style.transform = transform;


        // -------------------------------------------------
        // UPDATE CURSOR
        // -------------------------------------------------

        if (dragState && dragState.type === "compare") {

            viewer.style.cursor = "ew-resize";

        } else if (zoomLevel > 1) {

            viewer.style.cursor = dragState
                ? "grabbing"
                : "grab";

        } else if (currentView === "compare") {

            viewer.style.cursor = "ew-resize";

        } else {

            viewer.style.cursor = "default";

        }


        // -------------------------------------------------
        // UPDATE TOOLBAR
        // -------------------------------------------------

        byId("zoomValue").textContent =
            `${Number(zoomLevel.toFixed(2))}×`;

        byId("zoomOutBtn").disabled =
            zoomLevel <= MIN_ZOOM;

        byId("zoomInBtn").disabled =
            zoomLevel >= MAX_ZOOM;

    }


    // =====================================================
    // ZOOM AROUND A SPECIFIC POSITION
    // =====================================================

    function setZoom(
        requestedZoom,
        cursorX = 0,
        cursorY = 0
    ) {

        const newZoom = clamp(
            requestedZoom,
            MIN_ZOOM,
            MAX_ZOOM
        );

        const ratio = newZoom / zoomLevel;

        offsetX =
            cursorX - (cursorX - offsetX) * ratio;

        offsetY =
            cursorY - (cursorY - offsetY) * ratio;

        zoomLevel = newZoom;

        applyTransform();

    }


    // =====================================================
    // RESET VIEWER
    // =====================================================

    function resetViewer() {

        dragState = null;

        zoomLevel = 1;

        offsetX = 0;

        offsetY = 0;

        updateComparison(50);

        applyTransform();

    }


    // =====================================================
    // UPDATE BEFORE AND AFTER COMPARISON
    // =====================================================

    function updateComparison(value) {

        if (!comparisonSlider) {
            return;
        }

        const position = clamp(
            Number(value),
            0,
            100
        );

        comparisonSlider.value = position;

        const actualPosition = Number(
            comparisonSlider.value
        );

        comparisonWrapper.style.clipPath =
            `inset(0 ${100 - actualPosition}% 0 0)`;

        comparisonLine.style.left =
            `${actualPosition}%`;

    }


    // =====================================================
    // SWITCH VISUALIZATION
    // =====================================================

    function switchView(view) {

        if (!images) {
            return;
        }

        if (!Object.hasOwn(descriptions, view)) {
            return;
        }

        const isComparison = view === "compare";

        if (!isComparison && !images[view]) {

            console.error(
                "Visualization unavailable:",
                view
            );

            return;

        }

        currentView = view;

        window.GeoReason.activeView = view;


        // -------------------------------------------------
        // UPDATE ACTIVE TAB
        // -------------------------------------------------

        panel.querySelectorAll(".view-tab").forEach(tab => {

            const active = tab.dataset.view === view;

            tab.classList.toggle(
                "active",
                active
            );

            tab.setAttribute(
                "aria-pressed",
                String(active)
            );

        });


        // -------------------------------------------------
        // UPDATE DISPLAYED IMAGES
        // -------------------------------------------------

        if (isComparison) {

            mainImage.src = images.after;

            mainImage.alt = "After satellite image";

            comparisonImage.src = images.before;

        } else {

            mainImage.src = images[view];

            mainImage.alt = view.replaceAll("_", " ");

        }


        // -------------------------------------------------
        // SHOW OR HIDE COMPARISON ELEMENTS
        // -------------------------------------------------

        comparisonWrapper.hidden = !isComparison;

        comparisonImage.hidden = !isComparison;

        comparisonLine.hidden = !isComparison;

        comparisonSlider.hidden = !isComparison;

        byId("leftLabel").hidden = !isComparison;

        byId("rightLabel").hidden = !isComparison;


        // -------------------------------------------------
        // UPDATE LEGEND AND TRANSFORM
        // -------------------------------------------------

        updateLegend(view);

        applyTransform();

        updateComparison(
            Number(comparisonSlider.value)
        );

        byId("downloadViewBtn").title = isComparison
            ? "Download full comparison image"
            : "Download full visualization";

    }


    // =====================================================
    // MOUSE AND TRACKPAD ZOOM
    // =====================================================

    function handleWheel(event) {

        if (!images || event.metaKey) {
            return;
        }

        const sensitivity = 0.003;

        const delta = event.deltaY * (
            event.deltaMode ? 16 : 1
        );

        const zoomFactor = Math.exp(

            -clamp(delta, -120, 120) * sensitivity

        );

        if (

            (zoomLevel === MIN_ZOOM && zoomFactor < 1) ||

            (zoomLevel === MAX_ZOOM && zoomFactor > 1)

        ) {

            return;

        }

        event.preventDefault();

        const rectangle = viewer.getBoundingClientRect();

        const cursorX =
            (event.clientX - rectangle.left) /
            rectangle.width - 0.5;

        const cursorY =
            (event.clientY - rectangle.top) /
            rectangle.height - 0.5;

        setZoom(

            zoomLevel * zoomFactor,

            cursorX,

            cursorY

        );

    }


    // =====================================================
    // START POINTER INTERACTION
    // =====================================================

    function handlePointerDown(event) {

        if (!images || dragState) {
            return;
        }

        if (event.button !== 0) {
            return;
        }

        const rectangle = viewer.getBoundingClientRect();

        const cursorX = event.clientX - rectangle.left;

        const dividerPosition =
            rectangle.width *
            Number(comparisonSlider.value) / 100;

        const nearDivider =
            Math.abs(cursorX - dividerPosition) < 24;


        // -------------------------------------------------
        // DETERMINE COMPARISON OR PAN MODE
        // -------------------------------------------------

        const compareMode =

            currentView === "compare" &&

            (zoomLevel === 1 || nearDivider);

        if (!compareMode && zoomLevel === 1) {
            return;
        }

        dragState = {

            pointerId: event.pointerId,

            type: compareMode ? "compare" : "pan",

            startX: event.clientX,

            startY: event.clientY,

            originalOffsetX: offsetX,

            originalOffsetY: offsetY

        };

        viewer.setPointerCapture(
            event.pointerId
        );

        handlePointerMove(event);

    }


    // =====================================================
    // DRAG IMAGE OR COMPARISON DIVIDER
    // =====================================================

    function handlePointerMove(event) {

        if (!dragState) {
            return;
        }

        if (dragState.pointerId !== event.pointerId) {
            return;
        }

        const rectangle = viewer.getBoundingClientRect();


        // -------------------------------------------------
        // MOVE COMPARISON DIVIDER
        // -------------------------------------------------

        if (dragState.type === "compare") {

            const percentage =

                ((event.clientX - rectangle.left) /

                rectangle.width) * 100;

            updateComparison(percentage);

        } else {


            // ---------------------------------------------
            // PAN THE ZOOMED IMAGE
            // ---------------------------------------------

            offsetX =

                dragState.originalOffsetX +

                (event.clientX - dragState.startX) /

                rectangle.width;

            offsetY =

                dragState.originalOffsetY +

                (event.clientY - dragState.startY) /

                rectangle.height;

        }

        applyTransform();

    }


    // =====================================================
    // STOP POINTER INTERACTION
    // =====================================================

    function handlePointerEnd(event) {

        if (!dragState) {
            return;
        }

        if (dragState.pointerId !== event.pointerId) {
            return;
        }

        dragState = null;

        applyTransform();

    }


    // =====================================================
    // FULLSCREEN SUPPORT
    // =====================================================

    async function toggleFullscreen() {

        try {

            if (document.fullscreenElement === panel) {

                await document.exitFullscreen();

            } else if (

                panel.classList.contains("gr-fullscreen")

            ) {

                panel.classList.remove(
                    "gr-fullscreen"
                );

            } else if (panel.requestFullscreen) {

                await panel.requestFullscreen();

            } else {

                panel.classList.add(
                    "gr-fullscreen"
                );

            }

        } catch (error) {

            console.warn(
                "Native fullscreen unavailable.",
                error
            );

            if (!document.fullscreenElement) {

                panel.classList.toggle(
                    "gr-fullscreen"
                );

            }

        }

        updateFullscreenButton();

    }


    // =====================================================
    // UPDATE FULLSCREEN BUTTON TEXT
    // =====================================================

    function updateFullscreenButton() {

        const active =

            document.fullscreenElement === panel ||

            panel.classList.contains("gr-fullscreen");

        byId("fullscreenBtn").textContent = active
            ? "Exit fullscreen"
            : "⛶ Fullscreen";

    }


    // =====================================================
    // DOWNLOAD CURRENT VISUALIZATION
    // =====================================================

    async function downloadVisualization() {

        if (!images) {
            return;
        }

        const view = currentView;

        const currentImages = images;

        const comparisonPosition =
            Number(comparisonSlider.value) / 100;

        const downloadLink = document.createElement("a");

        const timestamp = Date.now();

        downloadLink.download =
            `GeoReason_${view}_${timestamp}.png`;

        try {

            if (view === "compare") {

                const before = new Image();

                const after = new Image();

                before.src = currentImages.before;

                after.src = currentImages.after;

                await Promise.all([

                    before.decode(),

                    after.decode()

                ]);

                const canvas = document.createElement(
                    "canvas"
                );

                canvas.width = after.naturalWidth;

                canvas.height = after.naturalHeight;

                const context = canvas.getContext("2d");

                if (!context) {

                    throw new Error(
                        "Canvas initialization failed."
                    );

                }


                // -----------------------------------------
                // DRAW AFTER IMAGE
                // -----------------------------------------

                context.drawImage(

                    after,

                    0,

                    0,

                    canvas.width,

                    canvas.height

                );


                // -----------------------------------------
                // DRAW BEFORE IMAGE
                // -----------------------------------------

                context.save();

                context.beginPath();

                context.rect(

                    0,

                    0,

                    Math.round(
                        canvas.width * comparisonPosition
                    ),

                    canvas.height

                );

                context.clip();

                context.drawImage(

                    before,

                    0,

                    0,

                    canvas.width,

                    canvas.height

                );

                context.restore();

                downloadLink.href = canvas.toDataURL(
                    "image/png"
                );

            } else {

                downloadLink.href = currentImages[view];

            }

            document.body.appendChild(downloadLink);

            downloadLink.click();

            downloadLink.remove();

        } catch (error) {

            console.error(
                "Visualization download failed:",
                error
            );

            legend.textContent =
                "Unable to download visualization. " +
                "Please try again.";

        }

    }


    // =====================================================
    // KEYBOARD SHORTCUTS
    // =====================================================

    function handleKeyboard(event) {

        if (!images) {
            return;
        }

        if (event.ctrlKey || event.metaKey || event.altKey) {
            return;
        }

        const movement = 0.07;

        switch (event.key) {

            case "+":

            case "=":

                setZoom(zoomLevel * 2);

                break;

            case "-":

                setZoom(zoomLevel / 2);

                break;

            case "0":

                resetViewer();

                break;

            case "ArrowLeft":

                offsetX += movement;

                break;

            case "ArrowRight":

                offsetX -= movement;

                break;

            case "ArrowUp":

                offsetY += movement;

                break;

            case "ArrowDown":

                offsetY -= movement;

                break;

            default:

                return;

        }

        event.preventDefault();

        applyTransform();

    }


    // =====================================================
    // REGISTER ALL VIEWER EVENTS
    // =====================================================

    function registerViewerEvents() {


        // -------------------------------------------------
        // ZOOM BUTTONS
        // -------------------------------------------------

        byId("zoomInBtn").addEventListener(

            "click",

            () => setZoom(zoomLevel * 2)

        );

        byId("zoomOutBtn").addEventListener(

            "click",

            () => setZoom(zoomLevel / 2)

        );


        // -------------------------------------------------
        // RESET BUTTON
        // -------------------------------------------------

        byId("resetViewBtn").addEventListener(

            "click",

            resetViewer

        );


        // -------------------------------------------------
        // FULLSCREEN BUTTON
        // -------------------------------------------------

        byId("fullscreenBtn").addEventListener(

            "click",

            toggleFullscreen

        );

        document.addEventListener(

            "fullscreenchange",

            updateFullscreenButton

        );

        document.addEventListener("keydown", event => {

            if (event.key === "Escape") {

                panel.classList.remove(
                    "gr-fullscreen"
                );

                updateFullscreenButton();

            }

        });


        // -------------------------------------------------
        // DOWNLOAD BUTTON
        // -------------------------------------------------

        byId("downloadViewBtn").addEventListener(

            "click",

            downloadVisualization

        );


        // -------------------------------------------------
        // COMPARISON SLIDER
        // -------------------------------------------------

        comparisonSlider.addEventListener(

            "input",

            () => {

                updateComparison(
                    Number(comparisonSlider.value)
                );

            }

        );


        // -------------------------------------------------
        // VISUALIZATION TABS
        // -------------------------------------------------

        panel.querySelectorAll(".view-tab").forEach(tab => {

            tab.addEventListener("click", () => {

                switchView(tab.dataset.view);

            });

        });


        // -------------------------------------------------
        // SPATIAL GRID
        // -------------------------------------------------

        byId("gridToggle").addEventListener(

            "change",

            event => {

                spatialGrid.hidden =
                    !event.target.checked;

            }

        );


        // -------------------------------------------------
        // MOUSE AND TRACKPAD EVENTS
        // -------------------------------------------------

        viewer.addEventListener(

            "wheel",

            handleWheel,

            { passive: false }

        );

        viewer.addEventListener(

            "pointerdown",

            handlePointerDown

        );

        viewer.addEventListener(

            "pointermove",

            handlePointerMove

        );

        viewer.addEventListener(

            "pointerup",

            handlePointerEnd

        );

        viewer.addEventListener(

            "pointercancel",

            handlePointerEnd

        );

        viewer.addEventListener(

            "lostpointercapture",

            handlePointerEnd

        );


        // -------------------------------------------------
        // DOUBLE CLICK TO ZOOM
        // -------------------------------------------------

        viewer.addEventListener("dblclick", event => {

            if (!images) {
                return;
            }

            if (zoomLevel > 1) {

                resetViewer();

                return;

            }

            const rectangle = viewer.getBoundingClientRect();

            const cursorX =

                (event.clientX - rectangle.left) /

                rectangle.width - 0.5;

            const cursorY =

                (event.clientY - rectangle.top) /

                rectangle.height - 0.5;

            setZoom(2, cursorX, cursorY);

        });


        // -------------------------------------------------
        // KEYBOARD EVENTS
        // -------------------------------------------------

        viewer.addEventListener(

            "keydown",

            handleKeyboard

        );

    }


    // =====================================================
    // INITIALIZE NEW ANALYSIS
    // =====================================================

window.highlightSpatialRegion = function (regionText) {

    if (!GeoReason.visualizations) return;

    switchView("overlay");

    const grid = document.getElementById("spatialGrid");
    const gridToggle = document.getElementById("gridToggle");
    if (grid && gridToggle) {
        gridToggle.checked = true;
        grid.hidden = false;
    }

    const cellMap = {
        "upper left": 0, "upper centre": 1, "upper center": 1, "upper right": 2,
        "middle left": 3, "centre": 4, "center": 4, "middle right": 5,
        "lower left": 6, "lower centre": 7, "lower center": 7, "lower right": 8
    };

    const key = Object.keys(cellMap).find(k => regionText.toLowerCase().includes(k));
    if (key !== undefined && grid) {
        const idx = cellMap[key];
        const row = Math.floor(idx / 3);
        const col = idx % 3;
        let highlight = grid.querySelector(".grid-cell-highlight");
        if (!highlight) {
            highlight = document.createElement("div");
            highlight.className = "grid-cell-highlight";
            grid.appendChild(highlight);
        }
        highlight.style.top = `${row * 33.3333}%`;
        highlight.style.left = `${col * 33.3333}%`;
        highlight.classList.remove("pulse");
        void highlight.offsetWidth;
        highlight.classList.add("pulse");
    }

};


// =====================================================
// UPDATE COMPARISON POSITION
// =====================================================

    window.initializeViewer = function (visualizations) {

        if (

            !visualizations ||

            !visualizations.before ||

            !visualizations.after

        ) {

            console.error(
                "Invalid visualization data."
            );

            return;

        }

        setupViewer();

        images = visualizations;
        panel.querySelectorAll(".view-tab").forEach(tab => { tab.disabled = false; });

        window.GeoReason.visualizations = visualizations;


        // -------------------------------------------------
        // SHOW VIEWER
        // -------------------------------------------------

        byId("emptyViewer").hidden = true;

        viewer.hidden = false;

        byId("viewerControls").hidden = false;

        toolbar.hidden = false;

        legend.hidden = false;


        // -------------------------------------------------
        // RESET PREVIOUS ANALYSIS STATE
        // -------------------------------------------------

        spatialGrid.hidden = true;

        byId("gridToggle").checked = false;

        comparisonImage.src = images.before;

        mainImage.src = images.after;

        resetViewer();


        // -------------------------------------------------
        // DEFAULT VISUALIZATION
        // -------------------------------------------------

        switchView("compare");

    };


    // =====================================================
    // EXPOSE PUBLIC VIEWER FUNCTIONS
    // =====================================================

    window.switchView = switchView;

    window.updateComparison = updateComparison;

    window.resetViewer = resetViewer;

    window.downloadVisualization = downloadVisualization;

    window.toggleViewerFullscreen = toggleFullscreen;

})();
