
const chatForm = document.getElementById("chatForm");
const questionInput = document.getElementById("questionInput");
const sendButton = document.getElementById("sendButton");

const messages = document.getElementById("messages");
const chatArea = document.getElementById("chatArea");
const welcomeScreen = document.getElementById("welcomeScreen");


// ---------------------------------
// 1. Add message to chat
// ---------------------------------

function addMessage(text, sender) {

    const messageDiv = document.createElement("div");
    messageDiv.classList.add("message", sender);

    if (sender === "assistant") {

        const avatar = document.createElement("div");
        avatar.classList.add("message-avatar");
        avatar.textContent = "BF";

        messageDiv.appendChild(avatar);
    }

    const content = document.createElement("div");
    content.classList.add("message-content");

    // textContent prevents HTML/script injection
    content.textContent = text;

    messageDiv.appendChild(content);
    messages.appendChild(messageDiv);

    scrollToBottom();
}


// ---------------------------------
// 2. Auto scroll
// ---------------------------------

function scrollToBottom() {

    chatArea.scrollTop = chatArea.scrollHeight;
}


// ---------------------------------
// 3. Loading indicator
// ---------------------------------

function showLoading() {

    const loadingDiv = document.createElement("div");

    loadingDiv.id = "loadingIndicator";
    loadingDiv.classList.add("message", "assistant");

    const avatar = document.createElement("div");
    avatar.classList.add("message-avatar");
    avatar.textContent = "BF";

    const content = document.createElement("div");
    content.classList.add("message-content", "typing");
    content.textContent = "AI is thinking...";

    loadingDiv.appendChild(avatar);
    loadingDiv.appendChild(content);

    messages.appendChild(loadingDiv);

    scrollToBottom();
}


function removeLoading() {

    const loading = document.getElementById("loadingIndicator");

    if (loading) {
        loading.remove();
    }
}


// ---------------------------------
// 4. Send question to FastAPI
// ---------------------------------

async function sendMessage(question) {

    question = question.trim();

    if (!question) {
        return;
    }

    // Hide welcome screen
    welcomeScreen.style.display = "none";

    // Display user message
    addMessage(question, "user");

    // Clear input
    questionInput.value = "";
    questionInput.style.height = "auto";

    // Disable button
    sendButton.disabled = true;

    // Show loading
    showLoading();

    try {

        const response = await fetch("/chat", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                question: question
            })

        });


        const data = await response.json();

        removeLoading();

        if (!response.ok) {

            throw new Error(
                data.detail || "Something went wrong."
            );
        }

        // Display AI answer
        addMessage(data.answer, "assistant");

    }

    catch (error) {

        removeLoading();

        addMessage(
            "Sorry, something went wrong. Please try again.",
            "assistant"
        );

        console.error("Chat API error:", error);

    }

    finally {

        sendButton.disabled = false;
        questionInput.focus();

    }
}


// ---------------------------------
// 5. Form submission
// ---------------------------------

chatForm.addEventListener("submit", function(event) {

    event.preventDefault();

    sendMessage(questionInput.value);

});


// ---------------------------------
// 6. Enter key support
// ---------------------------------

questionInput.addEventListener("keydown", function(event) {

    if (event.key === "Enter" && !event.shiftKey) {

        event.preventDefault();

        chatForm.requestSubmit();

    }

});


// ---------------------------------
// 7. Auto resize textarea
// ---------------------------------

questionInput.addEventListener("input", function() {

    questionInput.style.height = "auto";

    questionInput.style.height =
        Math.min(questionInput.scrollHeight, 120) + "px";

});


// ---------------------------------
// 8. Suggestion buttons
// ---------------------------------

document.querySelectorAll(".suggestion").forEach(button => {

    button.addEventListener("click", function() {

        const question = this.dataset.question;

        sendMessage(question);

    });

});
