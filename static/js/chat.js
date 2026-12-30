"use strict";

let chatBusy = false;

let chatGeneration = 0;


// =====================================================
// DISPLAY CHAT MESSAGE
// =====================================================

function appendMessage(role, message, source = "") {

    const container = document.getElementById(
        "chatMessages"
    );

    const bubble = document.createElement("div");

    bubble.className = `chat-message ${role}`;

    const title = document.createElement("strong");

    title.textContent =
        role === "user" ? "You" : "GeoReason AI";

    const content = document.createElement("p");

    content.textContent = message.replace(/\*\*/g, "");

    bubble.appendChild(title);

    bubble.appendChild(content);

    if (source) {

        const metadata = document.createElement("small");

        metadata.className = "chat-source";

        metadata.textContent = source;

        bubble.appendChild(metadata);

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

    const container = document.getElementById(
        "chatMessages"
    );

    container.replaceChildren();

    const input = document.getElementById("chatInput");

    input.disabled = false;

    input.value = "";

    document.getElementById("sendBtn").disabled = false;

    document.getElementById("externalAI").checked = false;

    const evidence = GeoReason.analysis.evidence;

    appendMessage(

        "assistant",

        evidence.summary +
        "\n\nWhat would you like to know about these images?",

        "Local detection engine"

    );

    loadSuggestions();

};


// =====================================================
// LOAD SUGGESTED QUESTIONS
// =====================================================

async function loadSuggestions() {

    const container = document.getElementById(
        "suggestions"
    );

    container.replaceChildren();

    try {

        const response = await fetch(
            "/api/chat/suggestions"
        );

        if (!response.ok) return;

        const data = await response.json();

        container.replaceChildren();

        data.questions.slice(0, 3).forEach(item => {

            const button = document.createElement("button");

            button.type = "button";

            button.className = "suggestion-btn";

            button.textContent = item.question;

            button.addEventListener("click", () => {

                if (chatBusy) return;

                document.getElementById(
                    "chatInput"
                ).value = item.question;

                sendQuestion();

            });

            container.appendChild(button);

        });

    } catch (error) {

        console.error(error);

    }

}


// =====================================================
// SEND USER QUESTION
// =====================================================

async function sendQuestion(event) {

    if (event) event.preventDefault();

    if (!GeoReason.analysisId || chatBusy) return;

    const input = document.getElementById(
        "chatInput"
    );

    const sendBtn = document.getElementById(
        "sendBtn"
    );

    const question = input.value.trim();

    if (!question) return;

    const generation = chatGeneration;

    chatBusy = true;

    appendMessage("user", question);

    input.value = "";

    input.disabled = true;

    sendBtn.disabled = true;

    const loading = appendMessage(
        "assistant",
        "Analyzing your question..."
    );

    try {

        const response = await fetch("/api/chat", {

            method: "POST",

            headers: {

                "Content-Type": "application/json"

            },

            body: JSON.stringify({

                analysis_id: GeoReason.analysisId,

                question: question,

                allow_external: document.getElementById(
                    "externalAI"
                ).checked

            })

        });

        const data = await response.json();

        if (generation !== chatGeneration) return;

        loading.remove();

        if (!response.ok || !data.success) {

            if (data.requires_external_processing) {

                input.value = question;

            }

            appendMessage(

                "assistant",

                data.error || "Unable to generate an answer."

            );

            return;

        }

        const source = data.api_used

            ? `${data.model} · ${(
                data.response_time_ms / 1000
            ).toFixed(2)}s`

            : "Local evidence · 0 tokens";

        appendMessage(

            "assistant",

            data.answer,

            source

        );

    } catch (error) {

        if (generation !== chatGeneration) return;

        loading.remove();

        appendMessage(

            "assistant",

            "Unable to connect to the analysis service."

        );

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

    form.addEventListener(
        "submit",
        sendQuestion
    );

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