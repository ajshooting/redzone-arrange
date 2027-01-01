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
 *  - Chrome focuses the side panel when it opens (and on every click inside it), so
 *    YouTube-style playback keys pressed here are forwarded to the page's <video>.
 */

const dbStatusEl = document.getElementById("dbStatus");
const stateLabelEl = document.getElementById("stateLabel");
const timerLabelEl = document.getElementById("timerLabel");
const progressFillEl = document.getElementById("progressFill");
const recordBtn = document.getElementById("recordBtn");
const recordBtnText = document.getElementById("recordBtnText");
const feedbackMsgEl = document.getElementById("feedbackMsg");
const bpmBadgeEl = document.getElementById("bpmBadge");
const resultPhaseEl = document.getElementById("resultPhase");
const resultsListEl = document.getElementById("resultsList");
const telemetryTextEl = document.getElementById("telemetryText");
const meterCanvas = document.getElementById("meterCanvas");
const meterCtx = meterCanvas.getContext("2d");
const zoneDetailsEl = document.getElementById("zoneDetails");
const zoneCountEl = document.getElementById("zoneCount");
const zoneListEl = document.getElementById("zoneList");
const autoStartToggle = document.getElementById("autoStartToggle");
const stopOnEndToggle = document.getElementById("stopOnEndToggle");

const sourceButtons = Array.from(document.querySelectorAll("[data-source]"));
const windowButtons = Array.from(document.querySelectorAll("[data-window]"));
const intervalButtons = Array.from(document.querySelectorAll("[data-interval]"));

// Continuous monitoring is the only mode: live ranking over the latest N seconds,
// final ranking over the whole session (up to ROLLING_MAX_SEC) when stopped.
const ROLLING_MAX_SEC = 120;
const SETTINGS_KEY = "rz.monitorSettings.v1";

let sourceMode = "tab"; // "tab" | "picker" | "mic"
let partialWindowSec = 10; // 0 = whole session
let partialIntervalMs = 500;
let autoStartOnOpen = false; // start monitoring (tab audio) as soon as the panel has loaded
let stopOnMediaEnd = true; // tab audio: stop and finalize when the tab's video ends
let autoStartPending = false; // set at load, consumed once the fingerprint DB is ready
let dbReady = false;
let trackCount = 0;

let isRecording = false;
let isStarting = false;
let captureTabId = null; // tab whose audio is captured ("tab" source only)
let endWatchToken = 0; // identifies the current session's playback-end watcher
let stoppedByMediaEnd = false;
let mediaStream = null;
let audioCtx = null;
let sourceNode = null;
let workletNode = null;
let silentGain = null;

let recordStartMs = 0;
let partialTimerId = null;
let partialInFlight = false; // one ANALYZE_PARTIAL at a time, so short intervals never pile up
let lastPartialSentMs = 0;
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
    renderZoneList(msg.trackNames);
    // Tab audio only: the picker and the mic need a click in the panel anyway.
    if (autoStartPending && sourceMode === "tab") startRecording({ auto: true });
    autoStartPending = false;
    return;
  }

  if (msg.type === "PARTIAL_SKIPPED") {
    onPartialSettled();
    return;
  }

  if (msg.type === "PARTIAL_RESULT") {
    onPartialSettled();
    if (!isRecording) return;
    if (msg.silent) {
      resultPhaseEl.textContent = `無音 (${msg.durationSec.toFixed(1)}s)`;
      resultPhaseEl.classList.remove("is-final");
      updateBpmBadge(null, true);
      return;
    }
    const winSec = msg.windowSec || 0;
    const modeLabel =
      winSec === 0 ? "全体推定" : msg.totalDurationSec > winSec + 0.2 ? `直近${winSec}s推定` : "連続推定中";
    const lowConf = isLowConfidence(msg.top5);
    resultPhaseEl.textContent = `${modeLabel}${lowConf ? "・低確度" : ""} (${msg.durationSec.toFixed(1)}s)`;
    resultPhaseEl.classList.remove("is-final");
    const estBpm = typeof msg.bpm === "number" ? msg.bpm : msg.top5 && msg.top5[0] ? msg.top5[0].bpm : null;
    updateBpmBadge(estBpm, lowConf);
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
    if (stoppedByMediaEnd) {
      stateLabelEl.textContent = "再生終了で自動停止";
      stoppedByMediaEnd = false;
    }
    if (msg.silent) {
      showFeedback(msg.reason || "音声が検出されませんでした。");
      resultPhaseEl.textContent = "音声未検出";
      resultPhaseEl.classList.remove("is-final");
      updateBpmBadge(null, true);
      return;
    }
    hideFeedback();
    const prefix = "全体確定";
    const lowConf = isLowConfidence(msg.top5);
    resultPhaseEl.textContent = lowConf
      ? `${prefix}・低確度 (${msg.durationSec.toFixed(1)}s)`
      : `${prefix} (${msg.durationSec.toFixed(1)}s)`;
    resultPhaseEl.classList.add("is-final");
    const estBpm = typeof msg.bpm === "number" ? msg.bpm : msg.top5 && msg.top5[0] ? msg.top5[0].bpm : null;
    updateBpmBadge(estBpm, lowConf);
    renderResults(msg.top5, true);
    updateTelemetry(msg);
    return;
  }

  if (msg.type === "ERROR") {
    partialInFlight = false;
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
  recordBtnText.textContent = isRecording ? "停止して全体で確定" : "連続モニターを開始";
}

function windowText() {
  return partialWindowSec > 0 ? `直近${partialWindowSec}s` : "全体";
}

function updateTimerDisplay(elapsedSec) {
  const nextText = elapsedSec > 0 ? `${elapsedSec.toFixed(1)}s (${windowText()})` : `連続 · ${windowText()}`;
  const nextWidth = isRecording ? "100%" : "0%";
  if (nextText !== lastTimerText) {
    timerLabelEl.textContent = nextText;
    lastTimerText = nextText;
  }
  setProgressWidth(nextWidth);
}

// Only the input source is locked while monitoring; window & interval apply live.
function setControlsDisabled(disabled) {
  for (const b of sourceButtons) b.disabled = disabled;
}

function setSwitch(btn, on) {
  btn.setAttribute("aria-checked", String(on));
}

function markActive(buttons, activeBtn) {
  for (const b of buttons) {
    const active = b === activeBtn;
    b.classList.toggle("is-active", active);
    b.setAttribute("aria-checked", String(active));
  }
}

function loadSettings() {
  let saved = null;
  try {
    saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "null");
  } catch {
    saved = null;
  }
  // Accept only values that still exist as buttons, so stale storage can't produce odd windows.
  const winBtn = saved && windowButtons.find((b) => Number(b.dataset.window) === saved.windowSec);
  if (winBtn) {
    partialWindowSec = saved.windowSec;
    markActive(windowButtons, winBtn);
  }
  const intBtn = saved && intervalButtons.find((b) => Number(b.dataset.interval) === saved.intervalMs);
  if (intBtn) {
    partialIntervalMs = saved.intervalMs;
    markActive(intervalButtons, intBtn);
  }
  if (saved && typeof saved.autoStart === "boolean") autoStartOnOpen = saved.autoStart;
  if (saved && typeof saved.stopOnEnd === "boolean") stopOnMediaEnd = saved.stopOnEnd;
  setSwitch(autoStartToggle, autoStartOnOpen);
  setSwitch(stopOnEndToggle, stopOnMediaEnd);
}

function saveSettings() {
  try {
    localStorage.setItem(
      SETTINGS_KEY,
      JSON.stringify({
        windowSec: partialWindowSec,
        intervalMs: partialIntervalMs,
        autoStart: autoStartOnOpen,
        stopOnEnd: stopOnMediaEnd,
      })
    );
  } catch {
    // Storage unavailable: settings simply won't persist
  }
}

function renderZoneList(names) {
  if (!Array.isArray(names) || names.length === 0) return;
  const sorted = names.slice().sort((a, b) => a.localeCompare(b, "en"));
  zoneListEl.textContent = "";
  for (const name of sorted) {
    const li = document.createElement("li");
    li.textContent = name;
    li.title = name;
    zoneListEl.appendChild(li);
  }
  zoneCountEl.textContent = `${sorted.length}曲`;
  zoneDetailsEl.hidden = false;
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
  const totalMs = (msg.dspMs || 0) + (msg.matchMs || 0);
  telemetryTextEl.textContent = `処理 ${totalMs}ms`;
}

function updateBpmBadge(bpm, lowConf) {
  if (!bpmBadgeEl) return;
  if (typeof bpm !== "number" || !Number.isFinite(bpm) || bpm <= 0) {
    bpmBadgeEl.hidden = true;
    bpmBadgeEl.textContent = "";
    return;
  }
  const rounded = Math.round(bpm);
  const ratio = bpm / 165.0;
  bpmBadgeEl.textContent = lowConf ? `~${rounded} BPM` : `${rounded} BPM`;
  bpmBadgeEl.title = `推定テンポ: ${bpm.toFixed(1)} BPM（標準165比 ×${ratio.toFixed(2)}）`;
  const shifted = !lowConf && (bpm < 149 || bpm > 182);
  bpmBadgeEl.classList.toggle("is-shifted", shifted);
  bpmBadgeEl.classList.toggle("is-uncertain", Boolean(lowConf));
  bpmBadgeEl.hidden = false;
}

// Below this top-1 confidence the answer is right only ~1 time in 5 (measured on live windows),
// so the ranking is shown without the top-1 emphasis.
const LOW_CONFIDENCE = 22;

function isLowConfidence(top5) {
  return !top5 || !top5[0] || (top5[0].confidence || 0) < LOW_CONFIDENCE;
}

function renderEmptyResults(text) {
  resultsListEl.classList.remove("is-uncertain");
  resultsListEl.textContent = "";
  const li = document.createElement("li");
  li.className = "empty-state";
  li.textContent = text;
  resultsListEl.appendChild(li);
}

function renderResults(top5, isFinal) {
  if (!top5 || top5.length === 0) {
    renderEmptyResults("候補が見つかりませんでした。");
    return;
  }
  resultsListEl.textContent = "";
  resultsListEl.classList.toggle("is-uncertain", isLowConfidence(top5));

  const top1Bpm = top5[0] && typeof top5[0].bpm === "number" ? top5[0].bpm : null;

  top5.forEach((item, idx) => {
    const li = document.createElement("li");
    li.className = idx === 0 ? "result-row is-top1" : "result-row";
    const hasBpm = typeof item.bpm === "number" && Number.isFinite(item.bpm);
    li.title = hasBpm
      ? `クリックして曲名をコピー（推定 ${item.bpm.toFixed(1)} BPM）`
      : "クリックして曲名をコピー";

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

    if (isFinal && idx > 0 && hasBpm && top1Bpm !== null && Math.abs(item.bpm - top1Bpm) >= 3.0) {
      const bpmEl = document.createElement("span");
      bpmEl.className = "result-bpm";
      bpmEl.textContent = `${Math.round(item.bpm)}bpm`;
      bpmEl.title = `推定テンポ: ${item.bpm.toFixed(1)} BPM`;
      meta.append(bpmEl);
    }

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

// Listen for activeTab grant notifications when the user clicks the toolbar icon on a tab,
// and for the playback-end signal from the watcher injected into the captured tab.
chrome.runtime.onMessage.addListener((msg) => {
  if (msg && msg.type === "TAB_AUTHORIZED") {
    hideFeedback();
  }
  if (msg && msg.type === "RZ_MEDIA_ENDED" && isRecording && msg.token === endWatchToken) {
    stoppedByMediaEnd = true;
    stopRecording(true);
  }
});

// --- Auto-stop when the captured tab's video finishes ---
// background.js injects page-actions.js#installPlaybackEndWatcher into the captured tab,
// which reports back with RZ_MEDIA_ENDED + this session's token.
function runInPage(op, args, tabId) {
  return chrome.runtime.sendMessage({ type: "RUN_IN_PAGE", op, args, tabId });
}

async function startPlaybackEndWatch(tabId) {
  const token = ++endWatchToken;
  try {
    const res = await runInPage("watchEnd", [token], tabId);
    // The session may have ended while injecting: don't leave the listener behind.
    if (res && res.ok && token !== endWatchToken) await runInPage("unwatchEnd", [], tabId);
  } catch {
    // Not scriptable: monitoring still works, it just won't auto-stop.
  }
}

function stopPlaybackEndWatch() {
  endWatchToken++; // invalidates any late signal from the old watcher
  if (captureTabId === null) return;
  runInPage("unwatchEnd", [], captureTabId).catch(() => {});
}

// --- Audio acquisition & lifecycle ---
async function acquireStream() {
  captureTabId = null;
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
  captureTabId = typeof res.tabId === "number" ? res.tabId : null;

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

// --- Live partial-analysis scheduling ---
// Each request waits for the worker's reply, then the next one fires `partialIntervalMs`
// after the previous send (immediately if matching took longer than the interval).
function schedulePartial(delayMs) {
  if (partialTimerId !== null) clearTimeout(partialTimerId);
  partialTimerId = setTimeout(requestPartial, Math.max(0, delayMs));
}

function requestPartial() {
  partialTimerId = null;
  if (!isRecording || partialInFlight) return;
  partialInFlight = true;
  lastPartialSentMs = performance.now();
  worker.postMessage({ type: "ANALYZE_PARTIAL" });
}

function onPartialSettled() {
  partialInFlight = false;
  if (!isRecording) return;
  schedulePartial(partialIntervalMs - (performance.now() - lastPartialSentMs));
}

function cleanupAudio() {
  if (partialTimerId !== null) {
    clearTimeout(partialTimerId);
    partialTimerId = null;
  }
  partialInFlight = false;
  stopPlaybackEndWatch();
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

// How long an auto-start waits for the AudioContext to run. Nothing in the panel has been
// clicked yet, so an autoplay restriction could keep it suspended; capturing a tab mutes it
// until the context plays it back, so give up rather than leave the tab silent.
const AUTO_START_RESUME_MS = 3000;

async function startRecording({ auto = false } = {}) {
  // isStarting: a click on the button while an auto-start is still acquiring the stream
  if (!dbReady || isRecording || isStarting) return;
  isStarting = true;
  hideFeedback();

  try {
    mediaStream = await acquireStream();

    // Always use native hardware sample rate to prevent createMediaStreamSource mismatch errors
    // and preserve crystal-clear tab audio pass-through; worker resamples cleanly to 22050 Hz.
    audioCtx = new AudioContext();
    if (audioCtx.state === "suspended") {
      if (auto) {
        await Promise.race([
          audioCtx.resume().catch(() => {}),
          new Promise((resolve) => setTimeout(resolve, AUTO_START_RESUME_MS)),
        ]);
        if (audioCtx.state !== "running") {
          throw new Error("ブラウザの自動再生の制限で音声処理を始められませんでした。「連続モニターを開始」を押してください。");
        }
      } else {
        await audioCtx.resume();
      }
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

    worker.postMessage({
      type: "START",
      sampleRate: audioCtx.sampleRate,
      rollingMaxSec: ROLLING_MAX_SEC,
      partialWindowSec,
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
    stateLabelEl.textContent = "連続モニター中";
    stateLabelEl.classList.add("is-recording");
    // A new session starts from a clean slate: drop the previous session's ranking.
    renderEmptyResults("収音中… 2 秒ほどで候補が表示されます。");
    resultPhaseEl.textContent = "収音中...";
    resultPhaseEl.classList.remove("is-final");
    updateBpmBadge(null, true);
    updateRecordButtonText();

    telemetryTextEl.textContent = "";

    // Semi-realtime partial analysis at the user-selected interval while recording
    partialInFlight = false;
    lastPartialSentMs = performance.now();
    schedulePartial(partialIntervalMs);

    // Tab source: stop automatically when the video in that tab finishes playing (if enabled).
    stoppedByMediaEnd = false;
    if (stopOnMediaEnd && sourceMode === "tab" && captureTabId !== null) {
      startPlaybackEndWatch(captureTabId);
    }

    rafId = requestAnimationFrame(animateMeter);
  } catch (err) {
    cleanupAudio();
    setIdleVisuals();
    const message = err instanceof Error ? err.message : String(err);
    showFeedback(auto ? `自動開始できませんでした：${message}` : message);
  } finally {
    isStarting = false;
  }
}

function stopRecording(runFinalAnalysis) {
  if (!isRecording) return;
  cleanupAudio();

  if (runFinalAnalysis) {
    isRecording = false;
    stateLabelEl.textContent = "全体で最終処理中…";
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

// --- Forward playback shortcuts to the page ---
// Chrome moves keyboard focus into the side panel when it opens and on every click inside it,
// and offers no API to hand focus back to the page. So the usual YouTube keys are mirrored
// onto the page's main <video> (also works on Niconico and other HTML5 players) by
// page-actions.js#controlPageVideo, injected by background.js with the toolbar-click
// activeTab grant (the same grant tab capture relies on).

// YouTube key map; toggles ignore key-repeat so holding a key can't flap play/pause.
function pageKeyAction(key) {
  const k = key.length === 1 ? key.toLowerCase() : key;
  if (k.length === 1 && k >= "0" && k <= "9") return { cmd: "seekFrac", arg: Number(k) / 10, repeatable: false };
  switch (k) {
    case " ":
    case "k":
      return { cmd: "toggle", arg: 0, repeatable: false };
    case "m":
      return { cmd: "mute", arg: 0, repeatable: false };
    case "j":
      return { cmd: "seekBy", arg: -10, repeatable: true };
    case "l":
      return { cmd: "seekBy", arg: 10, repeatable: true };
    case "ArrowLeft":
      return { cmd: "seekBy", arg: -5, repeatable: true };
    case "ArrowRight":
      return { cmd: "seekBy", arg: 5, repeatable: true };
    case "Home":
      return { cmd: "seekFrac", arg: 0, repeatable: false };
    case "End":
      return { cmd: "seekFrac", arg: 1, repeatable: false };
    case ",":
      return { cmd: "frame", arg: -1, repeatable: true };
    case ".":
      return { cmd: "frame", arg: 1, repeatable: true };
    default:
      return null;
  }
}

const FORWARD_HINT =
  "キー操作を動画に送れませんでした。動画のタブでツールバーの RED ZONE アイコンを一度クリックしてから、もう一度押してください。";

async function forwardToPage(cmd, arg) {
  let res;
  try {
    res = await runInPage("media", [cmd, arg]);
  } catch (err) {
    res = { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
  if (res && res.ok) {
    if (!feedbackMsgEl.hidden && feedbackMsgEl.textContent.startsWith(FORWARD_HINT)) hideFeedback();
    return;
  }
  // No activeTab grant for this tab (panel opened without the icon, chrome:// page, ...).
  // Show the browser's reason too, so a remaining failure can be told apart.
  const detail = res && res.error ? `（詳細: ${res.error}）` : "";
  showFeedback(FORWARD_HINT + detail);
}

document.addEventListener("keydown", (e) => {
  if (e.defaultPrevented || e.isComposing || e.ctrlKey || e.metaKey || e.altKey) return;
  // A control with keyboard focus keeps its native keys (Space/Enter activation, arrow scrolling).
  if (document.activeElement && document.activeElement !== document.body) return;
  const action = pageKeyAction(e.key);
  if (!action) return;
  e.preventDefault();
  if (e.repeat && !action.repeatable) return;
  forwardToPage(action.cmd, action.arg);
});

// Chromium focuses buttons on mouse click; drop that focus so the next key goes to the video.
// Keyboard activation (detail === 0) keeps focus where keyboard users expect it.
document.addEventListener("click", (e) => {
  if (e.detail === 0) return;
  const control = e.target instanceof Element ? e.target.closest("button, summary, a") : null;
  if (control) control.blur();
});

// --- Event wiring ---
for (const btn of sourceButtons) {
  btn.addEventListener("click", () => {
    if (isRecording) return;
    sourceMode = btn.dataset.source;
    markActive(sourceButtons, btn);
    hideFeedback();
  });
}

for (const btn of windowButtons) {
  btn.addEventListener("click", () => {
    partialWindowSec = Number(btn.dataset.window);
    markActive(windowButtons, btn);
    saveSettings();
    if (isRecording) {
      worker.postMessage({ type: "SET_PARTIAL_WINDOW", partialWindowSec });
    } else {
      updateTimerDisplay(0);
    }
  });
}

for (const btn of intervalButtons) {
  btn.addEventListener("click", () => {
    partialIntervalMs = Number(btn.dataset.interval);
    markActive(intervalButtons, btn);
    saveSettings();
    // Apply right away instead of waiting out the previous (possibly longer) interval.
    if (isRecording && !partialInFlight) {
      schedulePartial(partialIntervalMs - (performance.now() - lastPartialSentMs));
    }
  });
}

recordBtn.addEventListener("click", () => {
  if (isRecording) {
    stopRecording(true);
  } else {
    startRecording();
  }
});

// Takes effect the next time the panel is opened.
autoStartToggle.addEventListener("click", () => {
  autoStartOnOpen = !autoStartOnOpen;
  setSwitch(autoStartToggle, autoStartOnOpen);
  saveSettings();
});

// Applies to the running session too.
stopOnEndToggle.addEventListener("click", () => {
  stopOnMediaEnd = !stopOnMediaEnd;
  setSwitch(stopOnEndToggle, stopOnMediaEnd);
  saveSettings();
  if (!isRecording || sourceMode !== "tab" || captureTabId === null) return;
  if (stopOnMediaEnd) startPlaybackEndWatch(captureTabId);
  else stopPlaybackEndWatch();
});

// Initial paint
document.getElementById("changelogLink").textContent = `v${chrome.runtime.getManifest().version} · 更新履歴`;
loadSettings();
// The panel page loads each time it is opened; the DB-ready handler starts the session.
autoStartPending = autoStartOnOpen;
updateTimerDisplay(0);
drawMeter(false);
