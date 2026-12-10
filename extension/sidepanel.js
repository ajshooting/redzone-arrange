/**
 * Side Panel controller for RED ZONE Arrange Identifier.
 *
 * Audio capture highlights:
 *  - Tab capture: acquires streamId via background.js, opens MediaStream with
 *    chromeMediaSource="tab", AND passes source directly to audioCtx.destination
 *    so the tab stays audible at native hardware sample rate.
 *  - Mic capture: opens getUserMedia({ audio: { echoCancellation: false, ... } })
 *    without routing to destination (preventing feedback).
 *  - Uses AudioWorkletNode connected through a zero-gain sink so process() runs
 *    reliably off the main thread without doubling volume.
 *  - Sends raw Float32 PCM + native sampleRate to worker.js for anti-aliased
 *    22050 Hz resampling and semi-realtime / final matching.
 */

const dbStatusEl = document.getElementById("dbStatus");
const stateLabelEl = document.getElementById("stateLabel");
const timerLabelEl = document.getElementById("timerLabel");
const progressFillEl = document.getElementById("progressFill");
const recordBtn = document.getElementById("recordBtn");
const recordBtnText = document.getElementById("recordBtnText");
const feedbackMsgEl = document.getElementById("feedbackMsg");
const resultPhaseEl = document.getElementById("resultPhase");
const resultsListEl = document.getElementById("resultsList");
const telemetryTextEl = document.getElementById("telemetryText");
const meterCanvas = document.getElementById("meterCanvas");
const meterCtx = meterCanvas.getContext("2d");

const sourceButtons = Array.from(document.querySelectorAll("[data-source]"));
const durationButtons = Array.from(document.querySelectorAll("[data-duration]"));

let sourceMode = "tab"; // "tab" | "picker" | "mic"
let targetDurationSec = 0; // 0 (continuous, default) | 6 | 10 | 15
let dbReady = false;
let trackCount = 0;

let isRecording = false;
let mediaStream = null;
let audioCtx = null;
let sourceNode = null;
let workletNode = null;
let silentGain = null;

let recordStartMs = 0;
let partialTimerId = null;
let autoStopTimerId = null;
let rafId = null;

// Rolling bar levels for crisp studio meter canvas
const METER_BARS = 44;
const meterHistory = new Float32Array(METER_BARS);
let latestRms = 0;
let meterCssW = meterCanvas.clientWidth || 320;
let meterCssH = meterCanvas.clientHeight || 76;
let meterDirty = true;
let lastTimerText = "";
let lastProgressWidth = "";

function setProgressWidth(nextWidth) {
  if (nextWidth !== lastProgressWidth) {
    progressFillEl.style.width = nextWidth;
    lastProgressWidth = nextWidth;
  }
}

function syncMeterCanvasSize() {
  const dpr = window.devicePixelRatio || 1;
  const targetW = Math.round(meterCssW * dpr);
  const targetH = Math.round(meterCssH * dpr);
  if (meterCanvas.width !== targetW || meterCanvas.height !== targetH) {
    meterCanvas.width = targetW;
    meterCanvas.height = targetH;
  }
}

if (typeof ResizeObserver !== "undefined") {
  const meterResizeObserver = new ResizeObserver((entries) => {
    for (const entry of entries) {
      const rect = entry.contentRect;
      if (rect.width > 0 && rect.height > 0) {
        meterCssW = rect.width;
        meterCssH = rect.height;
        syncMeterCanvasSize();
        meterDirty = true;
        if (!isRecording) drawMeter(false);
      }
    }
  });
  meterResizeObserver.observe(meterCanvas);
}

// --- Web Worker setup ---
const worker = new Worker(chrome.runtime.getURL("worker.js"), { type: "module" });

worker.onmessage = (event) => {
  const msg = event.data;
  if (!msg || !msg.type) return;

  if (msg.type === "READY") {
    dbReady = true;
    trackCount = msg.trackCount;
    dbStatusEl.textContent = `${trackCount}曲ロード済`;
    recordBtn.disabled = false;
    updateRecordButtonText();
    return;
  }

  if (msg.type === "PARTIAL_RESULT") {
    if (!isRecording) return;
    if (msg.silent) {
      resultPhaseEl.textContent = `無音 (${msg.durationSec.toFixed(1)}s)`;
      resultPhaseEl.classList.remove("is-final");
      return;
    }
    const modeLabel =
      targetDurationSec === 0
        ? msg.totalDurationSec > 10.2
          ? "直近10s推定"
          : "連続推定中"
        : "推定中";
    resultPhaseEl.textContent = `${modeLabel} (${msg.durationSec.toFixed(1)}s)`;
    resultPhaseEl.classList.remove("is-final");
    renderResults(msg.top5, false);
    updateTelemetry(msg);
    return;
  }

  if (msg.type === "FINAL_PROGRESS") {
    stateLabelEl.textContent = msg.stage || "処理中…";
    resultPhaseEl.textContent = "処理中…";
    if (typeof msg.pct === "number") {
      setProgressWidth(`${Math.max(5, Math.min(95, msg.pct))}%`);
    }
    return;
  }

  if (msg.type === "FINAL_RESULT") {
    setIdleVisuals();
    if (msg.silent) {
      showFeedback(msg.reason || "音声が検出されませんでした。");
      resultPhaseEl.textContent = "音声未検出";
      resultPhaseEl.classList.remove("is-final");
      return;
    }
    hideFeedback();
    const topConf = msg.top5 && msg.top5[0] ? msg.top5[0].confidence : 0;
    const prefix = targetDurationSec === 0 ? "全体確定" : "確定";
    resultPhaseEl.textContent =
      topConf < 22
        ? `${prefix}・低確度 (${msg.durationSec.toFixed(1)}s)`
        : `${prefix} (${msg.durationSec.toFixed(1)}s)`;
    resultPhaseEl.classList.add("is-final");
    renderResults(msg.top5, true);
    updateTelemetry(msg);
    return;
  }

  if (msg.type === "ERROR") {
    showFeedback(msg.message || "処理中にエラーが発生しました。");
    if (isRecording) {
      cleanupAudio();
      setIdleVisuals();
    }
  }
};

worker.postMessage({
  type: "INIT",
  fingerprintUrl: chrome.runtime.getURL("data/fingerprints.bin"),
});

// --- UI helpers ---
function showFeedback(text) {
  feedbackMsgEl.textContent = text;
  feedbackMsgEl.hidden = false;
}

function hideFeedback() {
  feedbackMsgEl.hidden = true;
  feedbackMsgEl.textContent = "";
}

function formatShift(shift, shiftPath) {
  if (Array.isArray(shiftPath) && shiftPath.length > 1) {
    const shown = shiftPath.slice(0, 4).map((s) => (s === 0 ? "0" : `${s > 0 ? "+" : ""}${s}`));
    const suffix = shiftPath.length > 4 ? "…" : "";
    return `${shown.join("→")}${suffix}`;
  }
  if (shift === 0) return "±0半音";
  return `${shift > 0 ? "+" : ""}${shift}半音`;
}

function updateRecordButtonText() {
  if (isRecording) {
    recordBtnText.textContent = targetDurationSec === 0 ? "停止して全体で確定" : "停止して確定";
    return;
  }
  recordBtnText.textContent =
    targetDurationSec === 0 ? "連続モニターを開始" : `${targetDurationSec}秒録音して判定`;
}

function updateTimerDisplay(elapsedSec) {
  let nextText;
  let nextWidth;
  if (targetDurationSec === 0) {
    nextText = elapsedSec > 0 ? `${elapsedSec.toFixed(1)}s (直近10s)` : "連続 · 直近10s";
    nextWidth = isRecording ? "100%" : "0%";
  } else {
    const clamped = Math.min(elapsedSec, targetDurationSec);
    nextText = `${clamped.toFixed(1)} / ${targetDurationSec.toFixed(1)}s`;
    nextWidth = `${Math.min(100, (clamped / targetDurationSec) * 100).toFixed(2)}%`;
  }
  if (nextText !== lastTimerText) {
    timerLabelEl.textContent = nextText;
    lastTimerText = nextText;
  }
  setProgressWidth(nextWidth);
}

function setControlsDisabled(disabled) {
  for (const b of sourceButtons) b.disabled = disabled;
  for (const b of durationButtons) b.disabled = disabled;
}

function setIdleVisuals() {
  isRecording = false;
  setControlsDisabled(false);
  recordBtn.disabled = !dbReady;
  recordBtn.classList.remove("is-recording", "is-processing");
  stateLabelEl.textContent = "待機中";
  stateLabelEl.classList.remove("is-recording", "is-processing");
  resultPhaseEl.classList.remove("is-processing");
  resultsListEl.classList.remove("is-processing");
  updateRecordButtonText();
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  drawMeter(false);
}

function updateTelemetry(msg) {
  const inKhz = (msg.inputSr / 1000).toFixed(1);
  const outKhz = (msg.targetSr / 1000).toFixed(2);
  const totalMs = (msg.dspMs || 0) + (msg.matchMs || 0);
  telemetryTextEl.textContent = `${inKhz} kHz → ${outKhz} kHz · ${trackCount}曲 · ${totalMs}ms`;
}

function renderResults(top5, isFinal) {
  resultsListEl.textContent = "";
  if (!top5 || top5.length === 0) {
    const li = document.createElement("li");
    li.className = "empty-state";
    li.textContent = "候補が見つかりませんでした。";
    resultsListEl.appendChild(li);
    return;
  }

  top5.forEach((item, idx) => {
    const li = document.createElement("li");
    li.className = idx === 0 ? "result-row is-top1" : "result-row";
    li.title = "クリックして曲名をコピー";

    const topLine = document.createElement("div");
    topLine.className = "result-top-line";

    const main = document.createElement("div");
    main.className = "result-main";

    const rankEl = document.createElement("span");
    rankEl.className = "result-rank";
    rankEl.textContent = String(idx + 1);

    const nameEl = document.createElement("span");
    nameEl.className = "result-name";
    nameEl.textContent = item.name;

    main.append(rankEl, nameEl);

    const meta = document.createElement("div");
    meta.className = "result-meta";

    const shiftEl = document.createElement("span");
    shiftEl.className = "result-shift";
    const showModPath =
      Array.isArray(item.shiftPath) && item.shiftPath.length > 1 && (item.confidence || 0) >= 15;
    shiftEl.textContent = formatShift(item.shift, showModPath ? item.shiftPath : null);
    if (showModPath) {
      const fullPath = item.shiftPath
        .map((s) => (s === 0 ? "±0" : `${s > 0 ? "+" : ""}${s}`))
        .join(" → ");
      shiftEl.title = `転調検出: ${fullPath}半音`;
    }

    const confEl = document.createElement("span");
    confEl.className = "result-conf";
    confEl.textContent = `${item.confidence}%`;

    meta.append(shiftEl, confEl);
    topLine.append(main, meta);

    const barTrack = document.createElement("div");
    barTrack.className = "conf-bar-track";
    const barFill = document.createElement("div");
    barFill.className = "conf-bar-fill";
    barFill.style.width = `${Math.max(3, item.confidence)}%`;
    barTrack.appendChild(barFill);

    li.append(topLine, barTrack);

    li.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(item.name);
        const orig = shiftEl.textContent;
        shiftEl.textContent = "コピー済";
        setTimeout(() => {
          shiftEl.textContent = orig;
        }, 900);
      } catch {
        // Ignore clipboard errors when unfocused
      }
    });

    resultsListEl.appendChild(li);
  });

  if (isFinal) {
    setProgressWidth("100%");
  }
}

// --- Live studio audio meter canvas ---
function drawMeter(active) {
  const dpr = window.devicePixelRatio || 1;
  const cssW = meterCssW;
  const cssH = meterCssH;
  syncMeterCanvasSize();
  meterCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  meterCtx.clearRect(0, 0, cssW, cssH);

  // Subtle baseline
  const baselineY = cssH - 12;
  meterCtx.strokeStyle = "rgba(255, 255, 255, 0.06)";
  meterCtx.lineWidth = 1;
  meterCtx.beginPath();
  meterCtx.moveTo(12, baselineY);
  meterCtx.lineTo(cssW - 12, baselineY);
  meterCtx.stroke();

  const usableW = cssW - 24;
  const step = usableW / METER_BARS;
  const barW = Math.max(2, step - 2.5);
  const maxBarH = cssH - 36;

  for (let i = 0; i < METER_BARS; i++) {
    const level = meterHistory[i];
    const h = Math.max(2, Math.min(maxBarH, level * maxBarH));
    const x = 12 + i * step;
    const y = baselineY - h;

    if (active && i >= METER_BARS - 8) {
      meterCtx.fillStyle = "#e53945";
    } else if (active) {
      meterCtx.fillStyle = "rgba(229, 57, 69, 0.55)";
    } else {
      meterCtx.fillStyle = "rgba(155, 163, 180, 0.25)";
    }
    meterCtx.fillRect(x, y, barW, h);
  }
  meterDirty = false;
}

function animateMeter() {
  if (!isRecording) return;
  const elapsedSec = (performance.now() - recordStartMs) / 1000;
  updateTimerDisplay(elapsedSec);
  if (meterDirty) {
    drawMeter(true);
  }
  rafId = requestAnimationFrame(animateMeter);
}

// Listen for activeTab grant notifications when the user clicks the toolbar icon on a tab
chrome.runtime.onMessage.addListener((msg) => {
  if (msg && msg.type === "TAB_AUTHORIZED") {
    hideFeedback();
  }
});

// --- Audio acquisition & lifecycle ---
async function acquireStream() {
  if (sourceMode === "mic") {
    return navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
      video: false,
    });
  }

  if (sourceMode === "picker") {
    // Standard tab/screen audio picker (works on any tab without activeTab invocation).
    const stream = await navigator.mediaDevices.getDisplayMedia({
      video: true,
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });
    // Disable video track without stopping it (stopping video early can terminate
    // the audio track in some Chromium builds); cleanupAudio() stops all tracks on end.
    for (const vt of stream.getVideoTracks()) {
      vt.enabled = false;
    }
    if (stream.getAudioTracks().length === 0) {
      throw new Error("音声トラックが含まれていません。タブ選択ダイアログで「タブの音声も共有する」をオンにしてください。");
    }
    return stream;
  }

  // Tab audio capture via MV3 background service worker (requires activeTab via toolbar icon click)
  const res = await chrome.runtime.sendMessage({ type: "GET_TAB_STREAM_ID" });
  if (!res || !res.ok) {
    throw new Error((res && res.error) || "タブ音声の取得に失敗しました。");
  }

  return navigator.mediaDevices.getUserMedia({
    audio: {
      mandatory: {
        chromeMediaSource: "tab",
        chromeMediaSourceId: res.streamId,
      },
    },
    video: false,
  });
}

function cleanupAudio() {
  if (partialTimerId !== null) {
    clearInterval(partialTimerId);
    partialTimerId = null;
  }
  if (autoStopTimerId !== null) {
    clearTimeout(autoStopTimerId);
    autoStopTimerId = null;
  }
  if (workletNode) {
    try {
      workletNode.port.onmessage = null;
      workletNode.disconnect();
    } catch {}
    workletNode = null;
  }
  if (sourceNode) {
    try {
      sourceNode.disconnect();
    } catch {}
    sourceNode = null;
  }
  if (silentGain) {
    try {
      silentGain.disconnect();
    } catch {}
    silentGain = null;
  }
  if (mediaStream) {
    for (const tr of mediaStream.getTracks()) tr.stop();
    mediaStream = null;
  }
  if (audioCtx) {
    audioCtx.close().catch(() => {});
    audioCtx = null;
  }
}

async function startRecording() {
  if (!dbReady || isRecording) return;
  hideFeedback();

  try {
    mediaStream = await acquireStream();

    // Always use native hardware sample rate to prevent createMediaStreamSource mismatch errors
    // and preserve crystal-clear tab audio pass-through; worker resamples cleanly to 22050 Hz.
    audioCtx = new AudioContext();
    if (audioCtx.state === "suspended") {
      await audioCtx.resume();
    }

    await audioCtx.audioWorklet.addModule(chrome.runtime.getURL("pcm-worklet.js"));

    sourceNode = audioCtx.createMediaStreamSource(mediaStream);
    workletNode = new AudioWorkletNode(audioCtx, "pcm-capture-processor");
    silentGain = audioCtx.createGain();
    silentGain.gain.value = 0.0;

    // Pass-through for tab capture so the user keeps hearing YouTube/Niconico unmuted!
    if (sourceMode === "tab") {
      sourceNode.connect(audioCtx.destination);
    }

    // Route through zero-gain sink so AudioWorklet stays scheduled without doubling volume.
    sourceNode.connect(workletNode);
    workletNode.connect(silentGain);
    silentGain.connect(audioCtx.destination);

    const rollingCapSec = targetDurationSec === 0 ? 120 : Math.max(targetDurationSec + 1, 8);
    const partialWinSec = targetDurationSec === 0 ? 10 : 0;
    worker.postMessage({
      type: "START",
      sampleRate: audioCtx.sampleRate,
      rollingMaxSec: rollingCapSec,
      partialWindowSec: partialWinSec,
    });

    meterHistory.fill(0);
    latestRms = 0;
    meterDirty = true;
    lastTimerText = "";
    lastProgressWidth = "";

    workletNode.port.onmessage = (event) => {
      const { pcm, rms } = event.data;
      latestRms = rms;
      // Shift history left and push compressed visual level
      meterHistory.copyWithin(0, 1);
      meterHistory[METER_BARS - 1] = Math.min(1.0, Math.sqrt(rms * 5.0));
      meterDirty = true;
      worker.postMessage({ type: "AUDIO_CHUNK", pcm }, [pcm.buffer]);
    };

    // Handle external stream stop (e.g. tab closed)
    const audioTrack = mediaStream.getAudioTracks()[0];
    if (audioTrack) {
      audioTrack.addEventListener("ended", () => {
        if (isRecording) stopRecording(true);
      });
    }

    isRecording = true;
    recordStartMs = performance.now();
    setControlsDisabled(true);
    recordBtn.classList.add("is-recording");
    stateLabelEl.textContent = targetDurationSec === 0 ? "連続モニター中" : "録音中";
    stateLabelEl.classList.add("is-recording");
    resultPhaseEl.textContent = "収音中...";
    resultPhaseEl.classList.remove("is-final");
    updateRecordButtonText();

    telemetryTextEl.textContent = `${(audioCtx.sampleRate / 1000).toFixed(1)} kHz → 22.05 kHz · ${trackCount}曲`;

    // Trigger semi-realtime partial analysis every 1.2s while recording
    partialTimerId = setInterval(() => {
      if (isRecording) {
        worker.postMessage({ type: "ANALYZE_PARTIAL" });
      }
    }, 1200);

    // Auto-stop after target duration (in timed mode)
    if (targetDurationSec > 0) {
      autoStopTimerId = setTimeout(() => {
        if (isRecording) stopRecording(true);
      }, targetDurationSec * 1000);
    }

    rafId = requestAnimationFrame(animateMeter);
  } catch (err) {
    cleanupAudio();
    setIdleVisuals();
    showFeedback(err instanceof Error ? err.message : String(err));
  }
}

function stopRecording(runFinalAnalysis) {
  if (!isRecording) return;
  cleanupAudio();

  if (runFinalAnalysis) {
    isRecording = false;
    stateLabelEl.textContent = targetDurationSec === 0 ? "全体で最終処理中…" : "処理中…";
    stateLabelEl.classList.remove("is-recording");
    stateLabelEl.classList.add("is-processing");
    recordBtn.disabled = true;
    recordBtn.classList.remove("is-recording");
    recordBtn.classList.add("is-processing");
    recordBtnText.textContent = "処理中…";
    resultPhaseEl.textContent = "処理中…";
    resultPhaseEl.classList.remove("is-final");
    resultPhaseEl.classList.add("is-processing");
    resultsListEl.classList.add("is-processing");
    setProgressWidth("10%");
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    worker.postMessage({ type: "ANALYZE_FINAL" });
  } else {
    setIdleVisuals();
  }
}

// --- Event wiring ---
for (const btn of sourceButtons) {
  btn.addEventListener("click", () => {
    if (isRecording) return;
    sourceMode = btn.dataset.source;
    for (const b of sourceButtons) {
      const active = b === btn;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-checked", String(active));
    }
    hideFeedback();
  });
}

for (const btn of durationButtons) {
  btn.addEventListener("click", () => {
    if (isRecording) return;
    targetDurationSec = Number(btn.dataset.duration);
    for (const b of durationButtons) {
      const active = b === btn;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-checked", String(active));
    }
    updateTimerDisplay(0);
    updateRecordButtonText();
  });
}

recordBtn.addEventListener("click", () => {
  if (isRecording) {
    stopRecording(true);
  } else {
    startRecording();
  }
});

// Initial paint
updateTimerDisplay(0);
drawMeter(false);
