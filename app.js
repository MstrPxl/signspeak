// ===== Global state (you'll flesh this out in "Implement the state" step) =====
let mode = "capturing_line"; // "capturing_line" | "review_paragraph" | "editing_line";

let currentLetters = [];      // char[] for active word
let currentLineWords = [];    // string[] for active line
let paragraphLines = [];      // string[][], list of lines (each line = array of words)

let currentLineIndex = null;  // selected line in review_paragraph mode
let currentWordIndex = null;  // selected word in editing_line mode

let cameraActive = false;
let ttsEnabled = true;

let pendingConfirmedLineIndex = null; // line that is waiting on Next-Step choice

let isWordResigning = false;


// Will hold the TF.js model and last landmarks later
let model = null;
let lastLandmarks = null;

let modelReady = false;
let lastPredictionTime = 0;
// You can reduce this a bit for smoother progress, if you like:
const PREDICTION_INTERVAL_MS = 400;

// ===== HOLD TIMER (adjustable) =====

// Default hold duration (ms). User can change via slider later.
let holdDurationMs = 3000; // 3 seconds default

// Noise filtering: require stable repeated predictions before starting the timer
let stablePredictionCount = 0;
const MIN_STABLE_PREDICTIONS = 3;

let candidateLetter = null;
let candidateStartTime = null;
let currentPredLetter = null;



// ===== Video / Canvas + MediaPipe Hands =====
let videoEl = null;
let overlayCanvas = null;
let overlayCtx = null;

let mpCamera = null;
let mpHands = null;



let labelMap = [
  "ع", "ا", "ب", "ض", "د", "ف", "غ", "ه", "ح", "ج", "ك",
  "خ", "ل", "م", "ن", "ق", "ر", "ص", "س", "ش", "ت", "ط",
  "ث", "ظ", "ذ", "و", "ي", "ز"
];


// ===== Bootstrapping =====
window.addEventListener("DOMContentLoaded", () => {
  console.log("SignSpeak app.js loaded ✅");

  // Sanity checks
  if (typeof tf === "undefined") {
    console.error("TensorFlow.js NOT loaded. Check the <script> tag in index.html.");
  } else {
    console.log("TensorFlow.js is available. tf.version:", tf.version);
  }

  if (typeof Hands === "undefined") {
    console.warn("MediaPipe Hands not available yet (OK for now).");
  } else {
    console.log("MediaPipe Hands is available.");
  }

  async function loadArslModel() {
    try {
      console.log("Loading ArSL TF.js model...");
      model = await tf.loadLayersModel("model/model.json");
      modelReady = true;
      console.log("ArSL model loaded ✅");
      console.log("Model input shape:", model.inputs[0].shape);
    } catch (err) {
      console.error("Failed to load ArSL model:", err);
    }
  }

  // Kick off model loading (no await needed for the rest of the UI)
  loadArslModel();

    // ========== ML PREPROCESSING (Python-accurate) ==========
  function preprocessLandmarks(mpLandmarks) {
    // mpLandmarks: array of 21 {x, y, z}

    if (!mpLandmarks || mpLandmarks.length !== 21) return null;

    // Convert into [ [x,y,z], ... ]
    const pts = mpLandmarks.map(lm => [lm.x, lm.y, lm.z ?? 0]);

    // 1) Subtract wrist (landmark 0)
    const ref = pts[0];  // [x0, y0, z0]
    const centered = pts.map(p => [
      p[0] - ref[0],
      p[1] - ref[1],
      p[2] - ref[2],
    ]);

    // 2) Compute norms (Euclidean distance)
    let maxNorm = 0;
    for (let i = 0; i < centered.length; i++) {
      const [x, y, z] = centered[i];
      const norm = Math.sqrt(x*x + y*y + z*z);
      if (norm > maxNorm) maxNorm = norm;
    }
    if (maxNorm < 1e-6) return null;

    // 3) Normalize by maxNorm
    const normalized = centered.map(p => [
      p[0] / maxNorm,
      p[1] / maxNorm,
      p[2] / maxNorm,
    ]);

    // 4) Flatten → 63 numbers
    const flat = [];
    for (let i = 0; i < normalized.length; i++) {
      flat.push(normalized[i][0], normalized[i][1], normalized[i][2]);
    }

    return flat;
  }

    function predictLetterIndex(sample63) {
    if (!modelReady || !model) return null;

    const input = tf.tensor2d([sample63]);  // shape [1,63]
    const logits = model.predict(input);

    const values = logits.dataSync();  // model already outputs softmax

    input.dispose();
    logits.dispose();

    // Pick top-1
    let maxI = 0;
    let maxV = values[0];
    for (let i = 1; i < values.length; i++) {
      if (values[i] > maxV) {
        maxV = values[i];
        maxI = i;
      }
    }

    // Optional confidence filter
    if (maxV < 0.60) return null;

    return maxI;
  }

  



  // ===== DOM references =====
  const capturingSection = document.getElementById("capturing-section");
  const paragraphReviewSection = document.getElementById("paragraph-review-section");
  const editLineSection = document.getElementById("edit-line-section");
  const btnReviewParagraphAnytime = document.getElementById("btn-review-paragraph-anytime");
  
  const capturingRightPanel = document.getElementById("capturing-right-panel");

  const capturingRightControls = document.getElementById("capturing-right-controls");

  let originalLineBackup = null; // backup of the line being edited



  const currentLineDiv = document.getElementById("current-line");
  const paragraphPreviewDiv = document.getElementById("paragraph-preview");
  const afterLineOverlay = document.getElementById("after-line-overlay");
  const afterLineChoice = document.getElementById("after-line-choice");


    // NEW: sign confirmation preview elements
  const signLetterEl = document.getElementById("sign-letter");
  const signCircleEl = document.getElementById("sign-circle");


  const paragraphReviewDiv = document.getElementById("paragraph-review");
  const finalParagraphTextarea = document.getElementById("final-paragraph");

  const editLineDiv = document.getElementById("edit-line");

  const btnStart = document.getElementById("btn-start");
  const btnStop = document.getElementById("btn-stop");
  const btnBackspace = document.getElementById("btn-backspace");
  const btnSpace = document.getElementById("btn-space");
  const btnConfirmLine = document.getElementById("btn-confirm-line");
  const btnRetakeLine = document.getElementById("btn-retake-line");
  const btnTtsToggle = document.getElementById("btn-tts-toggle");

  const btnReviewParagraph = document.getElementById("btn-review-paragraph");
  const btnNewLine = document.getElementById("btn-new-line");

  const btnPrevLine = document.getElementById("btn-prev-line");
  const btnNextLine = document.getElementById("btn-next-line");
  const btnEditLine = document.getElementById("btn-edit-line");
  const btnMakeNewLineFromReview = document.getElementById("btn-make-new-line-from-review");
  const btnConfirmParagraph = document.getElementById("btn-confirm-paragraph");
  const btnDeleteLine = document.getElementById("btn-delete-line");


  const btnPrevWord = document.getElementById("btn-prev-word");
  const btnNextWord = document.getElementById("btn-next-word");
  const btnEditWord = document.getElementById("btn-edit-word");
  const btnConfirmWord = document.getElementById("btn-confirm-word");
  const btnInsertWordAfter = document.getElementById("btn-insert-word-after");
  const btnInsertWordBegin = document.getElementById("btn-insert-word-begin");
  const btnEditBackspace = document.getElementById("btn-edit-backspace");
  const btnEditSpace = document.getElementById("btn-edit-space");
  const btnEditConfirmLine = document.getElementById("btn-edit-confirm-line");
  const btnEditCancel = document.getElementById("btn-edit-cancel");
  
  // Video + canvas elements
  const video = document.getElementById("camera");
  const overlay = document.getElementById("overlay");
  const overlayContext = overlay.getContext("2d");

  videoEl = video;
  overlayCanvas = overlay;
  overlayCtx = overlayContext;


  const holdTimeSlider = document.getElementById("hold-time-slider");
  const holdTimeLabel = document.getElementById("hold-time-label");



  // In this step, we don't implement real camera logic yet
  const cameraStatusText = document.getElementById("camera-status-text");

  // Close "Next Step" modal when clicking on the dimmed background
  if (afterLineOverlay) {
    afterLineOverlay.addEventListener("click", (e) => {
      if (e.target === afterLineOverlay) {
        // User clicked on dimmed area → cancel confirmation

        if (
          pendingConfirmedLineIndex !== null &&
          pendingConfirmedLineIndex >= 0 &&
          pendingConfirmedLineIndex < paragraphLines.length
        ) {
          const restoredLine = paragraphLines[pendingConfirmedLineIndex];

          // Restore words back into current line so user can keep editing
          currentLineWords = restoredLine ? [...restoredLine] : [];
          currentLetters = [];

          // Remove that line from the paragraph, as if it was never confirmed
          paragraphLines.splice(pendingConfirmedLineIndex, 1);
        }

        // Clear pending flag + hide modal
        pendingConfirmedLineIndex = null;
        showAfterLineChoice = false;
        renderAll();
      }
    });
  }


  let showAfterLineChoice = false;
  
  function appendRecognizedLetter(letter) {
    // Same logic as clicking a temp letter button
    currentLetters.push(letter);
    showAfterLineChoice = false; // we’re editing the line again
    renderAll();
  }

  // ===== Rendering helpers =====

  // ===== TTS (Text-to-Speech) helpers =====
  const ttsSupported =
    "speechSynthesis" in window && "SpeechSynthesisUtterance" in window;
  let ttsArabicVoice = null;

  function initTts() {
    if (!ttsSupported) {
      console.warn("TTS not supported in this browser.");
      return;
    }

    function pickArabicVoice() {
      const voices = window.speechSynthesis.getVoices() || [];
      if (!voices.length) return;

      // Prefer any Arabic voice
      const ar = voices.find(
        (v) =>
          v.lang &&
          v.lang.toLowerCase().startsWith("ar")
      );
      if (ar) {
        ttsArabicVoice = ar;
        console.log("Using Arabic TTS voice:", ar.name, ar.lang);
      } else {
        console.warn(
          "No explicit Arabic voice found. Will still try with default TTS."
        );
      }
    }

    // First attempt
    pickArabicVoice();

    // Some browsers load voices asynchronously
    window.speechSynthesis.onvoiceschanged = () => {
      if (!ttsArabicVoice) {
        pickArabicVoice();
      }
    };
  }

  function stopSpeaking() {
    if (!ttsSupported) return;
    window.speechSynthesis.cancel();
  }

  function speakArabic(text) {
    if (!ttsEnabled) return;
    if (!ttsSupported) {
      console.warn("TTS not supported on this device.");
      return;
    }
    if (!text || !text.trim()) return;

    const utter = new SpeechSynthesisUtterance(text);
    // Use Arabic voice if available, otherwise fall back
    if (ttsArabicVoice) {
      utter.voice = ttsArabicVoice;
      utter.lang = ttsArabicVoice.lang;
    } else {
      utter.lang = "ar-SA";
    }

    // Cancel any previous speech and speak new text
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(utter);
  }

  function getCurrentLineText() {
    const wordFromLetters = currentLetters.join("");
    const words = [...currentLineWords];
    if (wordFromLetters.length > 0) {
      words.push(wordFromLetters);
    }
    return words.join(" ");
  }

  function renderCurrentLine() {
    currentLineDiv.textContent = getCurrentLineText();
  }

  function renderParagraphPreview() {
    if (paragraphLines.length === 0) {
      paragraphPreviewDiv.textContent = "No lines yet.";
      return;
    }
    const linesText = paragraphLines
      .map((words, i) => `${i + 1}: ${words.join(" ")}`)
      .join("\n");
    paragraphPreviewDiv.textContent = linesText;
  }

  function renderParagraphReview() {
    paragraphReviewDiv.innerHTML = "";
    if (paragraphLines.length === 0) {
      paragraphReviewDiv.textContent = "No lines to review yet.";
      return;
    }

    paragraphLines.forEach((words, idx) => {
      const lineSpan = document.createElement("div");
      lineSpan.className = "line-item";
      if (idx === currentLineIndex) {
        lineSpan.classList.add("active");
      }
      lineSpan.textContent = `${idx + 1}: ${words.join(" ")}`;
      paragraphReviewDiv.appendChild(lineSpan);
    });

    // Also update final paragraph preview
    const finalParagraph = paragraphLines
      .map((words) => words.join(" "))
      .join("\n");
    finalParagraphTextarea.value = finalParagraph;
  }

  function renderEditLineView() {

    editLineDiv.innerHTML = "";

    // Safety: no line selected
    if (
        currentLineIndex === null ||
        currentLineIndex < 0 ||
        currentLineIndex >= paragraphLines.length
    ) {
        editLineDiv.textContent = "No line selected.";
        return;
    }

    const words = paragraphLines[currentLineIndex];

    if (!words || words.length === 0) {
        editLineDiv.textContent = "(Empty line)";
        return;
    }

    // Safety: keep currentWordIndex in range
    if (currentWordIndex === null) currentWordIndex = 0;
    if (currentWordIndex < 0) currentWordIndex = 0;
    if (currentWordIndex >= words.length) currentWordIndex = words.length - 1;

    words.forEach((word, idx) => {
        const span = document.createElement("span");
        span.className = "word-item";
        if (idx === currentWordIndex) {
        span.classList.add("active");
        }

        // If we're editing this word and have a live buffer, show it
        let displayWord = word;
        if (idx === currentWordIndex && currentLetters.length > 0) {
        displayWord = currentLetters.join("");
        }

        span.textContent = displayWord;
        editLineDiv.appendChild(span);
        editLineDiv.appendChild(document.createTextNode(" "));
    });
  }



  function renderSections() {
    // Hide all main sections first
    capturingSection.classList.remove("active");
    paragraphReviewSection.classList.remove("active");
    editLineSection.classList.remove("active");

    // By default, show all capturing right controls
    if (capturingRightControls) {
      capturingRightControls.classList.remove("hidden");
    }

    if (mode === "capturing_line") {
      // Normal capturing: camera + current sign + full controls
      capturingSection.classList.add("active");

    } else if (mode === "review_paragraph") {
      paragraphReviewSection.classList.add("active");

    } else if (mode === "editing_line") {
      // Always show edit-line section
      editLineSection.classList.add("active");

      if (isWordResigning) {
        // Re-signing a word:
        // show camera + sign panel but hide normal line controls
        capturingSection.classList.add("active");
        if (capturingRightControls) {
          capturingRightControls.classList.add("hidden");
        }
      }
    }

    // After-line choice visibility (modal overlay)
    if (mode === "capturing_line" && showAfterLineChoice) {
      if (afterLineOverlay) afterLineOverlay.classList.remove("hidden");
    } else {
      if (afterLineOverlay) afterLineOverlay.classList.add("hidden");
    }
  }




  function renderCameraStatus() {
    cameraStatusText.textContent = cameraActive ? "On" : "Off";
  }

  function renderTtsButton() {
      btnTtsToggle.textContent = `TTS: ${ttsEnabled ? "On" : "Off"}`;
    }

  function renderHoldTime() {
    if (!holdTimeLabel || !holdTimeSlider) return;
    holdTimeLabel.textContent = (holdDurationMs / 1000).toFixed(1) + " s";
    holdTimeSlider.value = holdDurationMs / 1000;
  }

  if (holdTimeSlider) {
    holdTimeSlider.addEventListener("input", (e) => {
      const seconds = parseFloat(e.target.value) || 3;
      holdDurationMs = seconds * 1000;
      renderHoldTime();
    });
  }


  function renderAll() {
    renderCurrentLine();
    renderParagraphPreview();
    if (mode === "review_paragraph") {
      renderParagraphReview();
    } else if (mode === "editing_line") {
      renderEditLineView();
    }
    renderSections();
    renderCameraStatus();
    renderTtsButton();
  }
  
  // ===== MediaPipe Hands + Camera setup =====

  function setupHandsAndCamera() {
    if (mpHands && mpCamera) return; // already set up

    // Create Hands instance
    mpHands = new Hands({
      locateFile: (file) =>
        `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
    });

    mpHands.setOptions({
      maxNumHands: 1,
      modelComplexity: 1,
      minDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });

    mpHands.onResults((results) => {
      if (!overlayCtx || !overlayCanvas) return;

      overlayCtx.save();
      overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

      // Draw the camera frame
      overlayCtx.drawImage(
        results.image,
        0,
        0,
        overlayCanvas.width,
        overlayCanvas.height
      );

      // ---------- HAND LANDMARKS ----------
      if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
        // Use the first detected hand (same as Python pipeline: one hand only)
        const landmarks = results.multiHandLandmarks[0];
        lastLandmarks = landmarks;

        // Draw connectors + points
        drawConnectors(overlayCtx, landmarks, HAND_CONNECTIONS);
        drawLandmarks(overlayCtx, landmarks);

        // ---------- PREDICTION BLOCK ----------
        // ---------- PREDICTION BLOCK ----------
        const now = Date.now();
        if (
          modelReady &&
          (
            mode === "capturing_line" ||
            (mode === "editing_line" && isWordResigning)
          ) &&
          now - lastPredictionTime >= PREDICTION_INTERVAL_MS
        ) {

        const features = preprocessLandmarks(lastLandmarks);

        if (features) {
          const idx = predictLetterIndex(features);

          if (idx !== null && labelMap[idx]) {
            const letter = labelMap[idx];

            // ===== STABILITY FILTER =====
            if (letter === currentPredLetter) {
              stablePredictionCount++;
            } else {
              currentPredLetter = letter;
              stablePredictionCount = 1;
            }

            // Not yet stable → show letter but do NOT start timer
            if (stablePredictionCount < MIN_STABLE_PREDICTIONS) {
              updateSignConfirmationUI(letter, 0);
            } else {
              // ===== HOLD TIMER =====
              if (candidateLetter === letter) {
                if (!candidateStartTime) {
                  candidateStartTime = now;
                }

                const elapsed = now - candidateStartTime;
                const progress = Math.min(1, elapsed / holdDurationMs);
                updateSignConfirmationUI(letter, progress);

                if (elapsed >= holdDurationMs) {
                  console.log("Confirmed:", idx, letter);
                  appendRecognizedLetter(letter);

                  // Reset everything
                  candidateLetter = null;
                  candidateStartTime = null;
                  currentPredLetter = null;
                  stablePredictionCount = 0;
                  updateSignConfirmationUI(null, 0);
                }
              } else {
                candidateLetter = letter;
                candidateStartTime = now;
                updateSignConfirmationUI(letter, 0);
              }
            }
          } else {
            // Model unsure
            currentPredLetter = null;
            stablePredictionCount = 0;
            candidateLetter = null;
            candidateStartTime = null;
            updateSignConfirmationUI(null, 0);
          }
        }

        lastPredictionTime = now;
      }


        // -------------------------------------

      } else {
        // No hand visible → reset candidate + preview
        lastLandmarks = null;
        candidateLetter = null;
        candidateStartTime = null;
        updateSignConfirmationUI(null, 0);
      }


      overlayCtx.restore();
    });


    // Create Camera helper
    mpCamera = new Camera(videoEl, {
      onFrame: async () => {
        // Feed current video frame into MediaPipe
        await mpHands.send({ image: videoEl });
      },
      width: 640,
      height: 480,
    });
  }

  function startCamera() {
    if (!videoEl) return;

    setupHandsAndCamera();

    // Ensure canvas matches the video resolution
    videoEl.addEventListener(
      "loadedmetadata",
      () => {
        overlayCanvas.width = videoEl.videoWidth || 640;
        overlayCanvas.height = videoEl.videoHeight || 480;
      },
      { once: true }
    );

    if (mpCamera) {
      mpCamera.start();
    }

    cameraActive = true;
    renderAll();
  }

  function stopCamera() {
    if (mpCamera) {
      mpCamera.stop();
    }

    // Also stop any video tracks if present
    if (videoEl && videoEl.srcObject) {
      const tracks = videoEl.srcObject.getTracks();
      tracks.forEach((t) => t.stop());
      videoEl.srcObject = null;
    }

    if (overlayCtx && overlayCanvas) {
      overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    }

    lastLandmarks = null;
    cameraActive = false;
    renderAll();
  }


  // ===== Event handlers =====


  // Space: end current word, push to currentLineWords
  function handleSpace() {
    // While re-signing a word, do NOT allow spaces
    if (mode === "editing_line" && isWordResigning) {
      return;
    }

    if (currentLetters.length > 0) {
      currentLineWords.push(currentLetters.join(""));
      currentLetters = [];
      showAfterLineChoice = false;
      renderAll();
    }
  }


  function updateSignConfirmationUI(letter, progress) {
    if (!signLetterEl || !signCircleEl) return;

    // Letter display
    if (letter) {
      signLetterEl.textContent = letter;
    } else {
      signLetterEl.textContent = "—";
    }

    // Circle progress: clamp 0..1
    const p = Math.max(0, Math.min(1, progress || 0));
    const radius = 40;
    const circumference = 2 * Math.PI * radius;
    const offset = circumference * (1 - p);

    signCircleEl.style.strokeDasharray = `${circumference}`;
    signCircleEl.style.strokeDashoffset = `${offset}`;
  }


  // Backspace: remove last letter (or previous word if no letters)
  function handleBackspace() {
    if (currentLetters.length > 0) {
      currentLetters.pop();
    } else if (currentLineWords.length > 0) {
      const lastWord = currentLineWords.pop();
      currentLetters = lastWord.split("");
    }
    showAfterLineChoice = false;
    renderAll();
  }

  // Buttons use the same handlers
  btnSpace.addEventListener("click", handleSpace);
  btnBackspace.addEventListener("click", handleBackspace);

  // Confirm line: finalize the line and show next-step choice
    btnConfirmLine.addEventListener("click", () => {
    // finalize last word if any
    if (currentLetters.length > 0) {
      currentLineWords.push(currentLetters.join(""));
      currentLetters = [];
    }

    if (currentLineWords.length > 0) {
      // Push the new line into paragraphLines
      paragraphLines.push([...currentLineWords]);
      pendingConfirmedLineIndex = paragraphLines.length - 1; // last line is pending

      // Build the text for this line and speak it (if TTS enabled)
      const newLineWords = paragraphLines[pendingConfirmedLineIndex] || [];
      const lineText = newLineWords.join(" ");
      speakArabic(lineText);

      // Clear current line buffer and show next-step choice
      currentLineWords = [];
      showAfterLineChoice = true;
    } else {
      showAfterLineChoice = false;
    }

    renderAll();
  });


  // Re-take line: clear buffers, stay in capturing mode
  btnRetakeLine.addEventListener("click", () => {
    currentLetters = [];
    currentLineWords = [];
    showAfterLineChoice = false;
    renderAll();
  });

  // Start / Stop camera – now with real webcam + MediaPipe
  btnStart.addEventListener("click", () => {
    startCamera();
  });

  btnStop.addEventListener("click", () => {
    stopCamera();
  });


  btnReviewParagraphAnytime.addEventListener("click", () => {
    // If current line has unconfirmed content, we show it in review as "still editing"
    // but we do NOT push it into paragraphLines.
    mode = "review_paragraph";

    // If there are already paragraphLines, select last line
    if (paragraphLines.length > 0) {
      currentLineIndex = paragraphLines.length - 1;
    } else {
      currentLineIndex = null;
    }

    showAfterLineChoice = false; // hide the mini choice panel
    renderAll();
  });


  // TTS toggle (no actual speech yet – just the flag and label)
  btnTtsToggle.addEventListener("click", () => {
    ttsEnabled = !ttsEnabled;

    // If user turned TTS off, stop any ongoing speech
    if (!ttsEnabled) {
      stopSpeaking();
    }

    renderAll();
  });


  // After-line choice
  btnReviewParagraph.addEventListener("click", () => {
    if (paragraphLines.length === 0) return;

    stopSpeaking(); // stop current line speech (if any)

    mode = "review_paragraph";
    currentLineIndex = paragraphLines.length - 1;

    pendingConfirmedLineIndex = null; // line is now truly accepted
    showAfterLineChoice = false;
    renderAll();
  });


  btnNewLine.addEventListener("click", () => {
    stopSpeaking(); // stop current line speech (if any)

    mode = "capturing_line";
    currentLetters = [];
    currentLineWords = [];

    pendingConfirmedLineIndex = null; // line is accepted & we move on
    showAfterLineChoice = false;
    renderAll();
  });


  // Paragraph review navigation
  btnPrevLine.addEventListener("click", () => {
    if (paragraphLines.length === 0) return;
    if (currentLineIndex === null) currentLineIndex = 0;
    currentLineIndex = Math.max(0, currentLineIndex - 1);
    renderAll();
  });

  btnNextLine.addEventListener("click", () => {
    if (paragraphLines.length === 0) return;
    if (currentLineIndex === null) currentLineIndex = 0;
    currentLineIndex = Math.min(paragraphLines.length - 1, currentLineIndex + 1);
    renderAll();
  });

  btnEditLine.addEventListener("click", () => {
    if (paragraphLines.length === 0) return;
    if (currentLineIndex === null) currentLineIndex = 0;

    // Backup the entire line BEFORE any edits
    const line = paragraphLines[currentLineIndex];
    originalLineBackup = line ? [...line] : null;

    mode = "editing_line";
    currentWordIndex = 0;
    currentLetters = []; // start with no pending letters
    renderAll();
  });


  btnMakeNewLineFromReview.addEventListener("click", () => {
    mode = "capturing_line";
    currentLineWords = [];
    currentLetters = [];
    showAfterLineChoice = false;
    renderAll();
  });

  btnDeleteLine.addEventListener("click", () => {
    if (paragraphLines.length === 0) return;

    if (currentLineIndex === null) currentLineIndex = 0;

    // Remove the line
    paragraphLines.splice(currentLineIndex, 1);

    // Fix index
    if (paragraphLines.length === 0) {
      currentLineIndex = null;
    } else if (currentLineIndex >= paragraphLines.length) {
      currentLineIndex = paragraphLines.length - 1;
    }

    renderAll();
  });


  btnConfirmParagraph.addEventListener("click", () => {
    const finalParagraph = paragraphLines
      .map((words) => words.join(" "))
      .join("\n");

    finalParagraphTextarea.value = finalParagraph;

    // TTS for full paragraph (if enabled)
    speakArabic(finalParagraph);

    renderAll();
  });


  // Edit line: navigate words
  btnPrevWord.addEventListener("click", () => {
    if (currentLineIndex === null) return;
    const line = paragraphLines[currentLineIndex];
    if (!line || line.length === 0) return;
    if (currentWordIndex === null) currentWordIndex = 0;
    currentWordIndex = Math.max(0, currentWordIndex - 1);
    renderAll();
  });

  btnNextWord.addEventListener("click", () => {
    if (currentLineIndex === null) return;
    const line = paragraphLines[currentLineIndex];
    if (!line || line.length === 0) return;
    if (currentWordIndex === null) currentWordIndex = 0;
    currentWordIndex = Math.min(line.length - 1, currentWordIndex + 1);
    renderAll();
  });

  btnEditWord.addEventListener("click", () => {
    if (currentLineIndex === null || currentWordIndex === null) return;
    const line = paragraphLines[currentLineIndex];
    if (!line || line.length === 0) return;

    const word = line[currentWordIndex] || "";

    // Load the current word's letters into the buffer
    currentLetters = word.split("");

    // Enter word re-sign mode
    isWordResigning = true;

    // Ensure camera is on while editing the word
    if (!cameraActive) {
      startCamera();
    }

    renderAll();
  });



  btnEditCancel.addEventListener("click", () => {
    // Leave word re-sign mode if active
    isWordResigning = false;

    // Existing cancel logic (restore line from backup etc.)
    if (
      originalLineBackup &&
      currentLineIndex !== null &&
      currentLineIndex >= 0 &&
      currentLineIndex < paragraphLines.length
    ) {
      paragraphLines[currentLineIndex] = [...originalLineBackup];
    }

    currentLetters = [];
    originalLineBackup = null;
    mode = "review_paragraph";
    renderAll();
  });



  btnConfirmWord.addEventListener("click", () => {
    if (!isWordResigning) return;
    if (currentLineIndex === null || currentWordIndex === null) return;

    const line = paragraphLines[currentLineIndex];
    if (!line) return;

    const newWord = currentLetters.join("");
    line[currentWordIndex] = newWord;
    paragraphLines[currentLineIndex] = line;

    // Exit word re-sign mode
    currentLetters = [];
    isWordResigning = false;
    renderAll();
  });

  btnInsertWordAfter.addEventListener("click", () => {
    if (currentLineIndex === null) return;
    const line = paragraphLines[currentLineIndex] || [];

    if (currentWordIndex === null) {
      currentWordIndex = line.length - 1;
    }

    const insertIndex = Math.min(line.length, currentWordIndex + 1);
    line.splice(insertIndex, 0, ""); // new empty word
    paragraphLines[currentLineIndex] = line;

    currentWordIndex = insertIndex;
    currentLetters = [];
    isWordResigning = true;

    if (!cameraActive) {
      startCamera();
    }

    renderAll();
  });

  btnInsertWordBegin.addEventListener("click", () => {
    if (currentLineIndex === null) return;
    const line = paragraphLines[currentLineIndex] || [];

    line.splice(0, 0, ""); // insert at beginning
    paragraphLines[currentLineIndex] = line;

    currentWordIndex = 0;
    currentLetters = [];
    isWordResigning = true;

    if (!cameraActive) {
      startCamera();
    }

    renderAll();
  });


  // Edit mode: backspace / space on letters while editing a word
  btnEditBackspace.addEventListener("click", () => {
    if (currentLineIndex === null || currentWordIndex === null) return;

    const line = paragraphLines[currentLineIndex];
    if (!line || line.length === 0) return;

    // If there's nothing in the buffer yet, load the current word first
    if (currentLetters.length === 0) {
        const word = line[currentWordIndex] || "";
        currentLetters = word.split("");
    }

    // Then remove the last letter
    if (currentLetters.length > 0) {
        currentLetters.pop();
    }

    renderAll();
  });


  btnEditSpace.addEventListener("click", () => {
    // In this simple version, we treat space as "finish editing word"
    // and move to the next word.
    if (currentLineIndex === null || currentWordIndex === null) return;
    const line = paragraphLines[currentLineIndex];
    if (!line) return;

    const newWord = currentLetters.join("");
    line[currentWordIndex] = newWord;
    paragraphLines[currentLineIndex] = line;
    currentLetters = [];

    if (currentWordIndex < line.length - 1) {
      currentWordIndex += 1;
    }

    renderAll();
  });

  // Confirm edited line: save and return to paragraph review
  btnEditConfirmLine.addEventListener("click", () => {
  // If there's any letters still in buffer, commit to the current word
    if (
      currentLineIndex !== null &&
      currentWordIndex !== null &&
      currentLetters.length > 0
    ) {
      const line = paragraphLines[currentLineIndex];
      if (line && line.length > 0) {
        line[currentWordIndex] = currentLetters.join("");
        paragraphLines[currentLineIndex] = line;
      }
      currentLetters = [];
    }

    // User accepted changes → no need for backup anymore
    originalLineBackup = null;

    isWordResigning = false;
    mode = "review_paragraph";
    renderAll();
  });


  // Keyboard shortcuts for Space / Backspace
  window.addEventListener("keydown", (e) => {
    // Only use keys while capturing a line
    if (mode !== "capturing_line") return;

    // If the "Next Step" modal is open, ignore typing for now
    if (showAfterLineChoice) return;

    if (e.key === " " || e.code === "Space") {
      e.preventDefault(); // prevent page scrolling
      handleSpace();
    } else if (e.key === "Backspace") {
      e.preventDefault();
      handleBackspace();
    }
  });

  // Init TTS after helpers are defined
  initTts();

  // Initial render
  renderAll();
  updateSignConfirmationUI(null, 0);
  renderHoldTime();

});

