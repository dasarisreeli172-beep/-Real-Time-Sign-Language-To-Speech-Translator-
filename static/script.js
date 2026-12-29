(() => {
  "use strict";

  // DOM Elements
  const videoEl = document.getElementById("webcamVideo");
  const canvasEl = document.getElementById("landmarkCanvas");
  const ctx = canvasEl.getContext("2d");
  const videoStage = document.querySelector(".video-stage");
  const cameraPlaceholder = document.getElementById("cameraPlaceholder");

  const startCameraBtn = document.getElementById("startCameraBtn");
  const cameraBtnLabel = document.getElementById("cameraBtnLabel");
  const liveBadge = document.getElementById("liveBadge");
  const liveBadgeText = document.getElementById("liveBadgeText");
  const handBadge = document.getElementById("handBadge");
  const latencyReadout = document.getElementById("latencyReadout");

  const autoAddToggle = document.getElementById("autoAddToggle");
  const gestureSpeakToggle = document.getElementById("gestureSpeakToggle");
  const mirrorToggle = document.getElementById("mirrorToggle");
  const holdProgressContainer = document.getElementById("holdProgressContainer");
  const holdProgressActionLabel = document.getElementById("holdProgressActionLabel");
  const holdProgressBar = document.getElementById("holdProgressBar");
  const holdProgressPct = document.getElementById("holdProgressPct");

  const predictionStateTag = document.getElementById("predictionStateTag");
  const recognizedSignValue = document.getElementById("recognizedSignValue");
  const signHintText = document.getElementById("signHintText");
  const confidenceValue = document.getElementById("confidenceValue");
  const confidenceFill = document.getElementById("confidenceFill");
  const topCandidatesEl = document.getElementById("topCandidates");

  const translatedTextEl = document.getElementById("translatedText");
  const charCountBadge = document.getElementById("charCountBadge");
  const addWordBtn = document.getElementById("addWordBtn");
  const spaceBtn = document.getElementById("spaceBtn");
  const deleteBtn = document.getElementById("deleteBtn");
  const clearBtn = document.getElementById("clearBtn");

  const speakBtn = document.getElementById("speakBtn");
  const stopSpeechBtn = document.getElementById("stopSpeechBtn");
  const speechRateRange = document.getElementById("speechRateRange");
  const speechRateVal = document.getElementById("speechRateVal");
  const speechStatusLine = document.getElementById("speechStatusLine");

  const alertBanner = document.getElementById("alertBanner");
  const alertMessage = document.getElementById("alertMessage");
  const closeAlertBtn = document.getElementById("closeAlertBtn");

  const modelStatusPill = document.getElementById("modelStatusPill");
  const modelStatusText = document.getElementById("modelStatusText");
  const metricAccuracy = document.getElementById("metricAccuracy");
  const metricPrecision = document.getElementById("metricPrecision");
  const metricRecall = document.getElementById("metricRecall");
  const metricClasses = document.getElementById("metricClasses");
  const metricsModelNote = document.getElementById("metricsModelNote");

  const openGuideBtn = document.getElementById("openGuideBtn");
  const closeGuideBtn = document.getElementById("closeGuideBtn");
  const signsModal = document.getElementById("signsModal");
  const signsCatalogGrid = document.getElementById("signsCatalogGrid");

  // Offscreen capture canvas for backend frame inference
  const captureCanvas = document.createElement("canvas");
  const captureCtx = captureCanvas.getContext("2d");

  // Application State
  let mediaStream = null;
  let isCameraRunning = false;
  let isPredicting = false;
  let loopTimer = null;
  let modelReady = false;

  let currentRecognizedSign = null;
  let holdSign = null;
  let holdStartTime = 0;
  let lastAutoAddedTime = 0;
  let lastGestureSpokenTime = 0;
  let isSpeakingActive = false;
  const HOLD_DURATION_MS = 1200;
  const AUTO_ADD_COOLDOWN_MS = 1500;
  const SPEAK_GESTURE_COOLDOWN_MS = 3500;

  let speechPollTimer = null;

  // Alerts
  function showAlert(message, type = "error") {
    alertBanner.classList.remove("hidden", "alert-warning", "alert-info");
    if (type === "warning") alertBanner.classList.add("alert-warning");
    if (type === "info") alertBanner.classList.add("alert-info");
    alertMessage.textContent = message;
  }

  function hideAlert() {
    alertBanner.classList.add("hidden");
  }

  closeAlertBtn.addEventListener("click", hideAlert);

  // Format internal sign label for display
  function formatSignDisplay(sign) {
    if (!sign) return "--";
    return sign.replace(/_/g, " ");
  }

  // Update character count
  function updateCharCount() {
    const len = translatedTextEl.value.length;
    charCountBadge.textContent = `${len} char${len === 1 ? "" : "s"}`;
  }

  translatedTextEl.addEventListener("input", updateCharCount);

  // Smart sentence appending for single letters vs whole words
  function appendSignToText(rawSign) {
    if (!rawSign) return;
    const formatted = formatSignDisplay(rawSign);
    const isSingleLetter = /^[A-Z]$/.test(formatted);
    let current = translatedTextEl.value;

    if (isSingleLetter) {
      // If previous token was a multi-letter word without trailing space, separate cleanly
      const match = current.match(/([A-Za-z]+)$/);
      if (match && match[1].length > 1 && ["HELLO", "YES", "NO", "LOVE", "YOU"].includes(match[1])) {
        current += " ";
      }
      translatedTextEl.value = current + formatted;
    } else {
      if (current.length > 0 && !current.endsWith(" ")) {
        current += " ";
      }
      translatedTextEl.value = current + formatted + " ";
    }

    updateCharCount();
    translatedTextEl.scrollTop = translatedTextEl.scrollHeight;
  }

  // Load model status and metrics
  async function fetchModelStatus() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();

      if (data.model_loaded) {
        modelReady = true;
        modelStatusPill.className = "status-pill status-ready";
        modelStatusText.textContent = `AI Ready (${data.num_classes} Signs)`;

        const m = data.metrics || {};
        metricAccuracy.textContent = m.accuracy != null ? `${(m.accuracy * 100).toFixed(1)}%` : "N/A";
        metricPrecision.textContent = m.precision != null ? `${(m.precision * 100).toFixed(1)}%` : "N/A";
        metricRecall.textContent = m.recall != null ? `${(m.recall * 100).toFixed(1)}%` : "N/A";
        metricClasses.textContent = data.num_classes ?? "--";

        if (m.model_name) {
          const dualM = data.dual_metrics || {};
          const dualInfo = dualM.accuracy != null
            ? ` | Double-Hand (${dualM.num_classes || 8} signs): ${(dualM.accuracy * 100).toFixed(1)}%`
            : "";
          metricsModelNote.textContent = `Single-Hand Model: ${m.model_name}${dualInfo} | Unknown gestures rejected via confidence & distance gating.`;
        }
      } else {
        modelReady = false;
        modelStatusPill.className = "status-pill status-error";
        modelStatusText.textContent = "Model Not Trained";
        showAlert("Trained model not found. Run `python train_model.py` before starting recognition.", "warning");
      }
    } catch (err) {
      modelStatusPill.className = "status-pill status-error";
      modelStatusText.textContent = "Backend Offline";
      showAlert("Cannot reach Flask backend server. Verify app.py is running.", "error");
    }
  }

  // Load Supported Signs Catalog
  async function fetchSignCatalog() {
    try {
      const res = await fetch("/api/classes");
      const data = await res.json();
      signsCatalogGrid.innerHTML = "";
      (data.classes || []).forEach((item) => {
        const card = document.createElement("div");
        card.className = item.is_command ? "sign-item-card sign-item-command" : "sign-item-card";
        card.innerHTML = `
          <div class="sign-item-top">
            <span class="sign-item-name">${formatSignDisplay(item.label)}</span>
            <span class="sign-item-cat">${item.category}</span>
          </div>
          <p class="sign-item-desc">${item.description}</p>
        `;
        signsCatalogGrid.appendChild(card);
      });
    } catch {
      signsCatalogGrid.innerHTML = "<p>Unable to load sign catalog.</p>";
    }
  }

  // Mirror View Toggle
  function applyMirrorSetting() {
    if (mirrorToggle.checked) {
      videoStage.classList.add("mirrored");
    } else {
      videoStage.classList.remove("mirrored");
    }
  }

  mirrorToggle.addEventListener("change", applyMirrorSetting);
  applyMirrorSetting();

  // Camera Start / Stop
  async function startCamera() {
    hideAlert();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showAlert(
        "Webcam API is unavailable in this browser context. Please open the app via http://127.0.0.1:5000 or HTTPS.",
        "error"
      );
      return;
    }

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });

      videoEl.srcObject = mediaStream;
      await videoEl.play();

      canvasEl.width = videoEl.videoWidth || 640;
      canvasEl.height = videoEl.videoHeight || 480;

      isCameraRunning = true;
      cameraPlaceholder.classList.add("hidden");
      handBadge.classList.remove("hidden");
      startCameraBtn.classList.add("is-active");
      cameraBtnLabel.textContent = "Stop Camera";
      liveBadge.className = "badge badge-live";
      liveBadgeText.textContent = "Live Tracking";

      scheduleNextPrediction();
    } catch (err) {
      let friendlyMsg = "Unable to access webcam.";
      if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
        friendlyMsg =
          "Camera permission was denied. Please allow camera access in your browser's address bar and click Start Camera again.";
      } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
        friendlyMsg = "No webcam device was detected on your computer. Please connect a camera and try again.";
      } else if (err.name === "NotReadableError" || err.name === "TrackStartError") {
        friendlyMsg = "Your webcam is currently in use by another application (e.g., Zoom/Teams). Close it and retry.";
      } else {
        friendlyMsg = `Camera error (${err.name}): ${err.message}`;
      }
      showAlert(friendlyMsg, "error");
      stopCamera();
    }
  }

  function stopCamera() {
    isCameraRunning = false;
    if (loopTimer) {
      clearTimeout(loopTimer);
      loopTimer = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach((track) => track.stop());
      mediaStream = null;
    }
    videoEl.srcObject = null;
    ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);

    cameraPlaceholder.classList.remove("hidden");
    handBadge.classList.add("hidden");
    holdProgressContainer.classList.add("hidden");
    startCameraBtn.classList.remove("is-active");
    cameraBtnLabel.textContent = "Start Camera";
    liveBadge.className = "badge badge-idle";
    liveBadgeText.textContent = "Camera Off";
    latencyReadout.textContent = "Inference: -- ms";

    resetPredictionDisplay();
  }

  startCameraBtn.addEventListener("click", () => {
    if (isCameraRunning) {
      stopCamera();
    } else {
      startCamera();
    }
  });

  function resetPredictionDisplay() {
    currentRecognizedSign = null;
    holdSign = null;
    holdStartTime = 0;
    addWordBtn.disabled = true;
    predictionStateTag.className = "state-tag state-waiting";
    predictionStateTag.textContent = "Waiting";
    recognizedSignValue.textContent = "--";
    signHintText.textContent = isCameraRunning
      ? "Show your hand clearly inside the webcam frame."
      : "Start camera and show a hand sign inside the frame.";
    confidenceValue.textContent = "0%";
    confidenceFill.style.width = "0%";
    topCandidatesEl.innerHTML = "";
  }

  // Draw 1 or 2 MediaPipe hand skeletons (21 points each) onto transparent overlay canvas
  function drawLandmarks(handsList, connections, isRecognized) {
    ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
    if (!handsList || handsList.length === 0) return;

    const w = canvasEl.width;
    const h = canvasEl.height;

    handsList.forEach((landmarks, handIdx) => {
      if (!landmarks || landmarks.length === 0) return;

      const isSecond = handIdx > 0;
      ctx.lineWidth = 2.6;
      ctx.strokeStyle = isRecognized
        ? (isSecond ? "rgba(192, 132, 252, 0.94)" : "rgba(96, 165, 250, 0.92)")
        : "rgba(196, 181, 253, 0.85)";

      (connections || []).forEach(([i, j]) => {
        const p1 = landmarks[i];
        const p2 = landmarks[j];
        if (!p1 || !p2) return;
        ctx.beginPath();
        ctx.moveTo(p1[0] * w, p1[1] * h);
        ctx.lineTo(p2[0] * w, p2[1] * h);
        ctx.stroke();
      });

      landmarks.forEach((pt, idx) => {
        const x = pt[0] * w;
        const y = pt[1] * h;
        const isTip = idx === 4 || idx === 8 || idx === 12 || idx === 16 || idx === 20;

        ctx.beginPath();
        ctx.arc(x, y, isTip ? 5.5 : 4, 0, Math.PI * 2);
        ctx.fillStyle = isTip ? (isSecond ? "#2563eb" : "#7c3aed") : (isSecond ? "#9333ea" : "#2563eb");
        ctx.fill();
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = "#ffffff";
        ctx.stroke();
      });
    });
  }

  function hideHoldProgress() {
    holdSign = null;
    holdStartTime = 0;
    holdProgressContainer.classList.add("hidden");
    holdProgressContainer.classList.remove("is-command");
    holdProgressBar.style.width = "0%";
  }

  function updateAutoAddHold(sign, status, isSpeakCommand = false) {
    if (status !== "recognized" || !sign) {
      hideHoldProgress();
      return;
    }

    if (isSpeakCommand && !gestureSpeakToggle.checked) {
      hideHoldProgress();
      return;
    }
    if (!isSpeakCommand && !autoAddToggle.checked) {
      hideHoldProgress();
      return;
    }

    const now = performance.now();
    const cooldownMs = isSpeakCommand ? SPEAK_GESTURE_COOLDOWN_MS : AUTO_ADD_COOLDOWN_MS;
    const lastTime = isSpeakCommand ? lastGestureSpokenTime : lastAutoAddedTime;

    if ((now - lastTime < cooldownMs) || (isSpeakCommand && isSpeakingActive)) {
      holdProgressContainer.classList.add("hidden");
      return;
    }

    if (holdSign !== sign) {
      holdSign = sign;
      holdStartTime = now;
    }

    const elapsed = now - holdStartTime;
    const pct = Math.min(100, Math.round((elapsed / HOLD_DURATION_MS) * 100));
    holdProgressContainer.classList.remove("hidden");
    holdProgressContainer.classList.toggle("is-command", isSpeakCommand);
    holdProgressActionLabel.textContent = isSpeakCommand
      ? "Hold SPEAK gesture to read sentence aloud..."
      : "Hold sign steady to auto-add...";
    holdProgressBar.style.width = `${pct}%`;
    holdProgressPct.textContent = `${pct}%`;

    if (elapsed >= HOLD_DURATION_MS) {
      if (isSpeakCommand) {
        lastGestureSpokenTime = now;
        const text = translatedTextEl.value.trim();
        if (text) {
          triggerSpeech(text, "gesture");
        } else {
          showAlert("Sentence is empty — sign a few words before using the SPEAK gesture.", "info");
        }
      } else {
        appendSignToText(sign);
        lastAutoAddedTime = now;
      }
      holdSign = null;
      holdStartTime = 0;
      holdProgressContainer.classList.add("hidden");
      holdProgressContainer.classList.remove("is-command");
    }
  }

  // Frame Inference Loop
  function scheduleNextPrediction() {
    if (!isCameraRunning) return;
    loopTimer = setTimeout(runPredictionFrame, 120);
  }

  async function runPredictionFrame() {
    if (!isCameraRunning) return;
    if (isPredicting || videoEl.readyState < 2) {
      scheduleNextPrediction();
      return;
    }

    isPredicting = true;
    const t0 = performance.now();

    try {
      const targetW = 480;
      const targetH = Math.round((videoEl.videoHeight / (videoEl.videoWidth || 640)) * targetW) || 360;
      captureCanvas.width = targetW;
      captureCanvas.height = targetH;
      captureCtx.drawImage(videoEl, 0, 0, targetW, targetH);

      const imageDataUrl = captureCanvas.toDataURL("image/jpeg", 0.78);

      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: imageDataUrl }),
      });

      const data = await res.json();
      const elapsedMs = Math.round(performance.now() - t0);
      latencyReadout.textContent = `Inference: ${elapsedMs} ms`;

      if (!res.ok) {
        if (!modelReady) {
          resetPredictionDisplay();
        } else {
          showAlert(data.error || "Prediction error occurred.", "warning");
        }
        return;
      }

      if (!data.hand_detected) {
        ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
        handBadge.className = "badge badge-hand-none";
        handBadge.textContent = "No Hand Detected";
        resetPredictionDisplay();
        updateAutoAddHold(null, "no_hand");
        return;
      }

      const numHands = data.num_hands || (data.hands ? data.hands.length : 1);
      handBadge.className = "badge badge-hand-ok";
      handBadge.textContent = numHands >= 2 ? "2 Hands (Double-Hand)" : "1 Hand Tracked";

      const isRecognized = data.status === "recognized";
      const handsToDraw = data.hands && data.hands.length ? data.hands : (data.landmarks ? [data.landmarks] : []);
      drawLandmarks(handsToDraw, data.connections, isRecognized);

      const confPct = Math.round((data.confidence || 0) * 100);
      confidenceValue.textContent = `${confPct}%`;
      confidenceFill.style.width = `${confPct}%`;

      topCandidatesEl.innerHTML = "";
      (data.top_candidates || []).forEach((cand) => {
        const chip = document.createElement("span");
        chip.className = "candidate-chip";
        chip.textContent = `${formatSignDisplay(cand.sign)} ${Math.round(cand.confidence * 100)}%`;
        topCandidatesEl.appendChild(chip);
      });

      if (isRecognized) {
        const isSpeakCommand = data.command === "speak_sentence" || data.sign === "SPEAK";
        if (isSpeakCommand) {
          currentRecognizedSign = null;
          addWordBtn.disabled = true;
          predictionStateTag.className = "state-tag state-command";
          predictionStateTag.textContent = "Speech Gesture";
          recognizedSignValue.textContent = "SPEAK (Audio)";
          signHintText.textContent = gestureSpeakToggle.checked
            ? "Hold 3-finger SPEAK gesture (1.2s) to speak your sentence aloud."
            : "Gesture Speak is paused. Enable 'Gesture Speak' or click Speak.";
          updateAutoAddHold(data.sign, "recognized", true);
        } else {
          currentRecognizedSign = data.sign;
          addWordBtn.disabled = false;
          predictionStateTag.className = "state-tag state-recognized";
          predictionStateTag.textContent = "Recognized";
          recognizedSignValue.textContent = formatSignDisplay(data.sign);
          signHintText.textContent = "Click '+ Add Word' or hold steady to add to sentence.";
          updateAutoAddHold(data.sign, "recognized", false);
        }
      } else {
        currentRecognizedSign = null;
        addWordBtn.disabled = true;
        predictionStateTag.className = "state-tag state-unknown";
        predictionStateTag.textContent = "Unknown Gesture";
        recognizedSignValue.textContent = "Unknown";
        signHintText.textContent = data.reason || "Hand pose does not match any trained sign with sufficient confidence.";
        updateAutoAddHold(null, "unknown", false);
      }
    } catch (err) {
      latencyReadout.textContent = "Inference: Error";
    } finally {
      isPredicting = false;
      scheduleNextPrediction();
    }
  }

  // Sentence Builder Controls
  addWordBtn.addEventListener("click", () => {
    if (currentRecognizedSign) {
      appendSignToText(currentRecognizedSign);
    }
  });

  spaceBtn.addEventListener("click", () => {
    translatedTextEl.value += " ";
    updateCharCount();
    translatedTextEl.focus();
  });

  deleteBtn.addEventListener("click", () => {
    const val = translatedTextEl.value;
    if (val.length > 0) {
      translatedTextEl.value = val.slice(0, -1);
      updateCharCount();
    }
    translatedTextEl.focus();
  });

  clearBtn.addEventListener("click", () => {
    translatedTextEl.value = "";
    updateCharCount();
    translatedTextEl.focus();
  });

  // Speech Rate Slider
  speechRateRange.addEventListener("input", () => {
    speechRateVal.textContent = speechRateRange.value;
  });

  // Text-to-Speech Controls (Python pyttsx3 backend)
  function startSpeechStatusPolling() {
    if (speechPollTimer) clearInterval(speechPollTimer);
    speechPollTimer = setInterval(async () => {
      try {
        const res = await fetch("/api/speech_status");
        const data = await res.json();
        if (!data.speaking) {
          clearInterval(speechPollTimer);
          speechPollTimer = null;
          isSpeakingActive = false;
          speakBtn.disabled = false;
          stopSpeechBtn.disabled = true;
          speechStatusLine.textContent = "Speech Engine: Ready (Python pyttsx3)";
        }
      } catch {
        clearInterval(speechPollTimer);
        speechPollTimer = null;
        isSpeakingActive = false;
      }
    }, 450);
  }

  function speakWithBrowserFallback(text, rateWpm, source) {
    if (!("speechSynthesis" in window)) {
      isSpeakingActive = false;
      speakBtn.disabled = false;
      stopSpeechBtn.disabled = true;
      speechStatusLine.textContent = "Speech Engine: Unavailable in browser";
      showAlert("Browser speech synthesis is unavailable.", "warning");
      return;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = Math.max(0.6, Math.min(1.6, rateWpm / 165));
    utterance.onend = () => {
      isSpeakingActive = false;
      speakBtn.disabled = false;
      stopSpeechBtn.disabled = true;
      speechStatusLine.textContent = "Speech Engine: Ready (Browser Audio)";
    };
    utterance.onerror = () => {
      isSpeakingActive = false;
      speakBtn.disabled = false;
      stopSpeechBtn.disabled = true;
      speechStatusLine.textContent = "Speech Engine: Browser audio error";
    };
    speechStatusLine.textContent =
      source === "gesture"
        ? "Speech Engine: Speaking aloud via Browser Audio (SPEAK gesture)..."
        : "Speech Engine: Speaking aloud via Browser Audio...";
    window.speechSynthesis.speak(utterance);
  }

  async function triggerSpeech(rawText, source = "button") {
    const text = (rawText || "").trim();
    if (!text) {
      showAlert("Please add or type some text before speaking.", "info");
      return;
    }

    hideAlert();
    isSpeakingActive = true;
    speakBtn.disabled = true;
    stopSpeechBtn.disabled = false;
    speechStatusLine.textContent =
      source === "gesture"
        ? "Speech Engine: Speaking aloud (triggered by SPEAK gesture)..."
        : "Speech Engine: Speaking aloud...";

    const rateWpm = Number(speechRateRange.value);

    try {
      const res = await fetch("/api/speak", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          rate: rateWpm,
        }),
      });
      const data = await res.json();

      if (!res.ok) {
        isSpeakingActive = false;
        speakBtn.disabled = false;
        stopSpeechBtn.disabled = true;
        speechStatusLine.textContent = "Speech Engine: Error";
        showAlert(data.error || "Unable to synthesize speech.", "error");
        return;
      }

      if (data.use_browser_tts) {
        speakWithBrowserFallback(text, rateWpm, source);
        return;
      }

      startSpeechStatusPolling();
    } catch (err) {
      isSpeakingActive = false;
      speakBtn.disabled = false;
      stopSpeechBtn.disabled = true;
      speechStatusLine.textContent = "Speech Engine: Connection error";
      showAlert("Failed to reach speech endpoint.", "error");
    }
  }

  speakBtn.addEventListener("click", () => {
    triggerSpeech(translatedTextEl.value, "button");
  });

  stopSpeechBtn.addEventListener("click", async () => {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    try {
      await fetch("/api/stop_speech", { method: "POST" });
    } finally {
      if (speechPollTimer) {
        clearInterval(speechPollTimer);
        speechPollTimer = null;
      }
      isSpeakingActive = false;
      speakBtn.disabled = false;
      stopSpeechBtn.disabled = true;
      speechStatusLine.textContent = "Speech Engine: Stopped";
    }
  });

  // Supported Signs Modal
  openGuideBtn.addEventListener("click", () => {
    signsModal.classList.remove("hidden");
  });

  closeGuideBtn.addEventListener("click", () => {
    signsModal.classList.add("hidden");
  });

  signsModal.addEventListener("click", (e) => {
    if (e.target === signsModal) {
      signsModal.classList.add("hidden");
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !signsModal.classList.contains("hidden")) {
      signsModal.classList.add("hidden");
    }
  });

  // Init
  updateCharCount();
  fetchModelStatus();
  fetchSignCatalog();
})();
