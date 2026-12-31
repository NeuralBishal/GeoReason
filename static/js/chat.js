"use strict";

let chatBusy = false;

let chatGeneration = 0;

let askedQuestions = new Set();

const CHIP_LABELS = {
    "What has changed between these images?": "What changed?",
    "How much has changed?": "Quantify area",
    "Where is the dominant change?": "Locate dominant change",
    "How reliable is this prediction?": "Check reliability",
    "How many pixels changed?": "Pixel count",
    "Is human review required?": "Review status",
    "Describe the visible infrastructure development.": "Infrastructure",
    "Give me a summary.": "Summary"
};

const INTERACTIVE_TOKEN_REGEX =
    /(\b(?:upper|middle|lower)\s+(?:left|centre|center|right)(?:\s+(?:region|quadrant|cell))?\b|\b(?:centre|center)\s+(?:region|quadrant|cell)\b|\b\d+(?:\.\d+)?%)/gi;


// =====================================================
// RENDER INTERACTIVE SPATIAL & METRIC BADGES SAFELY
// =====================================================

function renderMessageContent(container, text) {

    const clean = text.replace(/\*\*/g, "");
    let lastIndex = 0;

    INTERACTIVE_TOKEN_REGEX.lastIndex = 0;
    let match;

    while ((match = INTERACTIVE_TOKEN_REGEX.exec(clean)) !== null) {
        if (match.index > lastIndex) {
            container.appendChild(
                document.createTextNode(clean.slice(lastIndex, match.index))
            );
        }

        const token = match[0];
        const btn = document.createElement("button");
        btn.type = "button";

        if (token.endsWith("%")) {
            btn.className = "inline-metric-badge";
            btn.title = "Inspect confidence & change overlay";
            btn.textContent = token;
            btn.addEventListener("click", () => {
                if (typeof window.switchView === "function" && GeoReason.visualizations) {
                    window.switchView("overlay");
                }
            });
        } else {
            btn.className = "inline-spatial-badge";
            btn.title = "Highlight region on Change overlay";
            btn.textContent = token;
            btn.addEventListener("click", () => {
                if (typeof window.highlightSpatialRegion === "function") {
                    window.highlightSpatialRegion(token);
                }
            });
        }

        container.appendChild(btn);
        lastIndex = INTERACTIVE_TOKEN_REGEX.lastIndex;
    }

    if (lastIndex < clean.length) {
        container.appendChild(
            document.createTextNode(clean.slice(lastIndex))
        );
    }

}


// =====================================================
// QUICK ICON ACTION BUTTONS FOR ASSISTANT MESSAGES
// =====================================================

function makeIconButton(svgPaths, tooltip, onClick) {

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "msg-action-btn";
    btn.setAttribute("aria-label", tooltip);
    btn.setAttribute("data-tooltip", tooltip);

    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    svg.innerHTML = svgPaths;

    btn.appendChild(svg);
    btn.addEventListener("click", () => onClick(btn));
    return btn;

}

function createMessageActions(messageText, userQuestion) {

    const bar = document.createElement("div");
    bar.className = "message-actions";

    const copyBtn = makeIconButton(
        '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
        "Copy",
        async btn => {
            try {
                await navigator.clipboard.writeText(messageText.replace(/\*\*/g, ""));
                btn.setAttribute("data-tooltip", "Copied!");
                setTimeout(() => btn.setAttribute("data-tooltip", "Copy"), 1400);
            } catch (err) {
                console.error(err);
            }
        }
    );
    bar.appendChild(copyBtn);

    if (userQuestion) {
        const regenBtn = makeIconButton(
            '<path d="M21 12a9 9 0 1 1-2.64-6.36"/><polyline points="21 3 21 9 15 9"/>',
            "Regenerate",
            () => {
                if (chatBusy) return;
                sendQuestion(null, userQuestion, true);
            }
        );
        bar.appendChild(regenBtn);
    }

    const pinBtn = makeIconButton(
        '<path d="M12 17v5"/><path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"/>',
        "Pin to Evidence",
        btn => {
            const target = document.getElementById("vlmCaption");
            if (target) {
                target.textContent = `Pinned AI note: ${messageText.replace(/\*\*/g, "")}`;
                btn.setAttribute("data-tooltip", "Pinned!");
                setTimeout(() => btn.setAttribute("data-tooltip", "Pin to Evidence"), 1400);
            }
        }
    );
    bar.appendChild(pinBtn);

    return bar;

}


// =====================================================
// DISPLAY CHAT MESSAGE (NO NAMETAGS, NO TOKEN FOOTER)
// =====================================================

function appendMessage(role, message, showActions = false, userQuestion = "") {

    const container = document.getElementById("chatMessages");

    const bubble = document.createElement("div");
    bubble.className = `chat-message ${role}`;

    const content = document.createElement("p");
    if (role === "assistant") {
        renderMessageContent(content, message);
    } else {
        content.textContent = message;
    }

    bubble.appendChild(content);

    if (role === "assistant" && showActions) {
        bubble.appendChild(createMessageActions(message, userQuestion));
    }

    container.appendChild(bubble);
    container.scrollTop = container.scrollHeight;

    return bubble;

}


// =====================================================
// INITIALIZE CHAT AFTER ANALYSIS
// =====================================================

window.initializeChat = function () {

    chatGeneration++;
    chatBusy = false;
    askedQuestions = new Set();

    const container = document.getElementById("chatMessages");
    container.replaceChildren();

    const input = document.getElementById("chatInput");
    input.disabled = false;
    input.value = "";
    document.getElementById("sendBtn").disabled = false;

    const evidence = GeoReason.analysis.evidence;
    const det = evidence.detection;
    const spatial = evidence.spatial_reasoning;
    const active = Array.isArray(spatial.active_locations) ? spatial.active_locations : [];
    const dominant = spatial.dominant_location || "Withheld (review required)";
    const secondary = active.filter(loc => loc !== spatial.dominant_location);

    const bullets = [
        `• Change: ${det.change_percentage.toFixed(2)}% (${det.changed_pixels.toLocaleString()} pixels)`,
        `• Dominant Zone: ${dominant}`,
    ];
    if (secondary.length > 0) {
        bullets.push(`• Secondary Zone: ${secondary.join(", ")}`);
    }
    bullets.push(`• Status: ${spatial.decision.replace(/_/g, " ")}`);

    appendMessage("assistant", bullets.join("\n"), true);

    loadSuggestions();

};


// =====================================================
// LOAD SUGGESTED QUESTIONS INLINE AFTER LATEST REPLY
// =====================================================

async function loadSuggestions() {

    const chatMessages = document.getElementById("chatMessages");
    chatMessages.querySelectorAll(".suggestions").forEach(el => el.remove());

    try {

        const response = await fetch("/api/chat/suggestions");
        if (!response.ok) return;

        const data = await response.json();
        const remaining = (data.questions || []).filter(
            item => !askedQuestions.has(item.question)
        );
        if (remaining.length === 0) return;

        const container = document.createElement("div");
        container.className = "suggestions";
        container.setAttribute("aria-label", "Suggested follow-up questions");

        remaining.slice(0, 3).forEach(item => {

            const button = document.createElement("button");
            button.type = "button";
            button.className = "suggestion-btn";
            button.title = item.question;

            const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
            icon.setAttribute("viewBox", "0 0 24 24");
            icon.setAttribute("class", "suggestion-icon");
            icon.setAttribute("aria-hidden", "true");
            icon.innerHTML = '<polyline points="15 10 20 15 15 20"/><path d="M4 4v7a4 4 0 0 0 4 4h12"/>';

            button.appendChild(icon);
            button.appendChild(
                document.createTextNode(CHIP_LABELS[item.question] || item.question)
            );

            button.addEventListener("click", () => {
                if (chatBusy) return;
                sendQuestion(null, item.question, true);
            });

            container.appendChild(button);

        });

        chatMessages.appendChild(container);
        chatMessages.scrollTop = chatMessages.scrollHeight;

    } catch (error) {

        console.error(error);

    }

}


// =====================================================
// SEND USER QUESTION
// =====================================================

async function sendQuestion(event, overrideQuestion = null, fromChip = false) {

    if (event) event.preventDefault();

    if (!GeoReason.analysisId || chatBusy) return;

    const input = document.getElementById("chatInput");
    const sendBtn = document.getElementById("sendBtn");
    const question = (overrideQuestion !== null ? overrideQuestion : input.value).trim();

    if (!question) return;

    const generation = chatGeneration;
    chatBusy = true;
    askedQuestions.add(question);

    const chatMessages = document.getElementById("chatMessages");
    chatMessages.querySelectorAll(".suggestions").forEach(el => el.remove());

    appendMessage("user", question);

    if (!fromChip) {
        input.value = "";
    }
    input.disabled = true;
    sendBtn.disabled = true;

    const loading = appendMessage("assistant", "Analyzing your question...", false);

    try {

        const response = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                analysis_id: GeoReason.analysisId,
                question: question,
                allow_external: document.getElementById("externalAI").checked
            })
        });

        const data = await response.json();
        if (generation !== chatGeneration) return;

        loading.remove();

        if (!response.ok || !data.success) {
            if (data.requires_external_processing && !fromChip) {
                input.value = question;
            }
            appendMessage("assistant", data.error || "Unable to generate an answer.", false);
            loadSuggestions();
            return;
        }

        appendMessage("assistant", data.answer, true, question);
        loadSuggestions();

    } catch (error) {

        if (generation !== chatGeneration) return;
        loading.remove();
        appendMessage("assistant", "Unable to connect to the analysis service.", false);
        console.error(error);

    } finally {

        if (generation === chatGeneration) {
            chatBusy = false;
            input.disabled = false;
            sendBtn.disabled = false;
            input.focus();
        }

    }

}


// =====================================================
// CHAT EVENT LISTENERS
// =====================================================

document.addEventListener("DOMContentLoaded", () => {

    const form = document.getElementById("chatForm");
    const input = document.getElementById("chatInput");

    form.addEventListener("submit", sendQuestion);

    input.addEventListener("keydown", event => {
        if (
            event.key === "Enter"
            && !event.shiftKey
            && !event.isComposing
        ) {
            event.preventDefault();
            sendQuestion();
        }
    });

});
