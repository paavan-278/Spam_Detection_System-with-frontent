const messageInput = document.querySelector("#message");
const analyzeBtn = document.querySelector("#analyze-btn");
const clearBtn = document.querySelector("#clear-btn");
const resultCard = document.querySelector("#result-card");
const emptyState = document.querySelector("#empty-state");
const resultBadge = document.querySelector("#result-badge");
const resultTitle = document.querySelector("#result-title");
const resultDetail = document.querySelector("#result-detail");
const resultConfidence = document.querySelector("#result-confidence");
const meterFill = document.querySelector("#meter-fill");
const feedbackStatus = document.querySelector("#feedback-status");
const apiStatus = document.querySelector("#api-status");
const dbStatus = document.querySelector("#db-status");
const metricLabel = document.querySelector("#metric-label");
const metricConfidence = document.querySelector("#metric-confidence");
const metricPipeline = document.querySelector("#metric-pipeline");
const charCount = document.querySelector("#char-count");
const scoreValue = document.querySelector("#score-value");
const scoreProgress = document.querySelector("#score-progress");
const spamProbability = document.querySelector("#spam-probability");
const decisionCopy = document.querySelector("#decision-copy");
const feedbackButtons = document.querySelectorAll(".feedback-btn");

const SCORE_CIRCUMFERENCE = 301.59;
const API_BASE =
  window.location.protocol === "file:" || window.location.port !== "8001"
    ? "http://127.0.0.1:8001"
    : "";
let currentPrediction = null;

function setChipState(element, label, state) {
  element.textContent = label;
  element.classList.remove("ok", "offline", "neutral");
  element.classList.add(state);
}

function updateCharacterCount() {
  const count = messageInput.value.length;
  charCount.textContent = `${count} chars`;
}

function setGauge(percent, isSpam) {
  const safePercent = Math.max(0, Math.min(100, percent));
  const offset = SCORE_CIRCUMFERENCE - (SCORE_CIRCUMFERENCE * safePercent) / 100;
  scoreProgress.style.strokeDashoffset = offset;
  scoreProgress.style.stroke = isSpam ? "#ff6b86" : "#49d18e";
  scoreValue.textContent = `${safePercent}%`;
}

function showEmptyState(message = "") {
  currentPrediction = null;
  emptyState.classList.remove("hidden");
  resultCard.classList.add("hidden");
  resultBadge.textContent = "Idle";
  resultBadge.classList.remove("spam", "ham");
  metricLabel.textContent = "Awaiting input";
  metricConfidence.textContent = "0%";
  if (message) {
    feedbackStatus.textContent = message;
  } else {
    feedbackStatus.textContent = "";
  }
  setGauge(0, false);
}

function renderResult(data) {
  currentPrediction = data;
  emptyState.classList.add("hidden");
  resultCard.classList.remove("hidden");

  const isSpam = data.prediction === 1;
  const confidencePercent = Math.round(data.confidence * 100);
  const spamPercent = Math.round(data.spam_probability * 100);

  resultBadge.textContent = isSpam ? "Spam Risk" : "Likely Safe";
  resultBadge.classList.remove("spam", "ham");
  resultBadge.classList.add(isSpam ? "spam" : "ham");

  resultTitle.textContent = isSpam
    ? "Suspicious patterns detected"
    : "Message looks legitimate";
  resultDetail.textContent = isSpam
    ? "The classifier found traits often associated with unsolicited offers, phishing prompts, or deceptive urgency."
    : "The classifier found stronger signals of normal, non-promotional communication.";

  resultConfidence.textContent = `${confidencePercent}%`;
  spamProbability.textContent = `${spamPercent}%`;
  decisionCopy.textContent = isSpam ? "Spam" : "Ham";
  metricLabel.textContent = isSpam ? "Spam" : "Ham";
  metricConfidence.textContent = `${confidencePercent}%`;
  metricPipeline.textContent = "Analyzed";

  meterFill.style.width = `${confidencePercent}%`;
  meterFill.classList.toggle("ham", !isSpam);
  setGauge(confidencePercent, isSpam);

  feedbackStatus.textContent = "Choose how you want to store this result.";
}

async function fetchHealth() {
  try {
    const response = await fetch(`${API_BASE}/api/health`);
    if (!response.ok) {
      throw new Error("API unavailable");
    }

    const data = await response.json();
    setChipState(apiStatus, "API online", "ok");
    setChipState(
      dbStatus,
      data.database === "connected" ? "DB connected" : "DB unavailable",
      data.database === "connected" ? "ok" : "offline"
    );
    metricPipeline.textContent =
      data.database === "connected" ? "Ready + DB" : "Ready";
  } catch {
    setChipState(apiStatus, "API offline", "offline");
    setChipState(dbStatus, "DB unknown", "neutral");
    metricPipeline.textContent = "Offline";
  }
}

async function analyzeMessage() {
  const message = messageInput.value.trim();
  if (!message) {
    showEmptyState("Enter an email message first.");
    return;
  }

  analyzeBtn.disabled = true;
  metricPipeline.textContent = "Analyzing";
  feedbackStatus.textContent = "";

  try {
    const response = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Prediction failed");
    }

    renderResult(data);
  } catch (error) {
    emptyState.classList.add("hidden");
    resultCard.classList.remove("hidden");
    resultBadge.textContent = "Error";
    resultBadge.classList.remove("spam", "ham");
    resultTitle.textContent = "Prediction failed";
    resultDetail.textContent = error.message;
    resultConfidence.textContent = "0%";
    spamProbability.textContent = "0%";
    decisionCopy.textContent = "Error";
    metricLabel.textContent = "Error";
    metricConfidence.textContent = "0%";
    metricPipeline.textContent = "Failed";
    meterFill.style.width = "0";
    meterFill.classList.remove("ham");
    setGauge(0, false);
    feedbackStatus.textContent = "Try again after the backend is available.";
    currentPrediction = null;
  } finally {
    analyzeBtn.disabled = false;
  }
}

async function sendFeedback(userLabel) {
  if (!currentPrediction) {
    feedbackStatus.textContent = "Run an analysis first.";
    return;
  }

  feedbackButtons.forEach((button) => {
    button.disabled = true;
  });

  feedbackStatus.textContent = "Saving feedback...";

  try {
    const response = await fetch(`${API_BASE}/api/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: currentPrediction.message,
        prediction: currentPrediction.prediction,
        confidence: currentPrediction.confidence,
        user_label: userLabel === "" ? null : Number(userLabel),
      }),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Feedback failed");
    }

    feedbackStatus.textContent = data.retrained
      ? "Feedback saved. The model retrained after this submission."
      : "Feedback saved successfully.";

    setChipState(
      dbStatus,
      data.database === "connected" ? "DB connected" : "DB unavailable",
      data.database === "connected" ? "ok" : "offline"
    );
    metricPipeline.textContent = data.retrained ? "Retrained" : "Stored";
  } catch (error) {
    feedbackStatus.textContent = error.message;
    metricPipeline.textContent = "Feedback error";
  } finally {
    feedbackButtons.forEach((button) => {
      button.disabled = false;
    });
  }
}

analyzeBtn.addEventListener("click", analyzeMessage);
clearBtn.addEventListener("click", () => {
  messageInput.value = "";
  updateCharacterCount();
  showEmptyState();
});

messageInput.addEventListener("input", updateCharacterCount);

feedbackButtons.forEach((button) => {
  button.addEventListener("click", () => sendFeedback(button.dataset.label));
});

updateCharacterCount();
setGauge(0, false);
showEmptyState();
fetchHealth();
