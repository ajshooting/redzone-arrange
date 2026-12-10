/**
 * Web Worker running Pure JS incremental DSP + Improved v4.4 (modulation-resilient) matching
 * off the UI thread.
 *
 * Incremental DSP design:
 *   Incoming PCM chunks at the native hardware sample rate (e.g. 48000 Hz or 44100 Hz)
 *   are resampled, STFT-transformed, HPSS-separated, and projected to raw chroma frames
 *   incrementally via StreamingAudioExtractor (~0.5 ms per 85 ms chunk, < 1 MB rolling RAM).
 *   Partial updates and final stop analysis only flush the trailing ~0.2 s tail, reducing
 *   DSP wait time from ~150-870 ms down to ~2-4 ms while remaining numerically identical
 *   to single-pass full-buffer extraction.
 */

import { StreamingAudioExtractor, TARGET_SR } from "./dsp.js";
import { clearSessionCaches, matchFinal, matchPartial, parseFingerprints } from "./matcher.js";

let db = null;
let inputSr = 48000;
let rollingMaxSec = 120;
let partialWindowSec = 0; // 0 = use entire retained session; >0 = use latest N seconds for partial updates
let extractor = null;
let isBusy = false;

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg || !msg.type) return;

  if (msg.type === "INIT") {
    try {
      const resp = await fetch(msg.fingerprintUrl);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading fingerprints`);
      const buf = await resp.arrayBuffer();
      db = parseFingerprints(buf);
      self.postMessage({
        type: "READY",
        trackCount: db.tracks.length,
        targetSr: TARGET_SR,
      });
    } catch (err) {
      self.postMessage({
        type: "ERROR",
        message: `特徴量データの読み込みに失敗しました: ${err instanceof Error ? err.message : String(err)}`,
      });
    }
    return;
  }

  if (msg.type === "START") {
    inputSr = msg.sampleRate || 48000;
    rollingMaxSec = Math.max(6, msg.rollingMaxSec || 120);
    partialWindowSec = msg.partialWindowSec > 0 ? msg.partialWindowSec : 0;
    extractor = new StreamingAudioExtractor(inputSr, rollingMaxSec);
    isBusy = false;
    return;
  }

  if (msg.type === "AUDIO_CHUNK") {
    const pcm = msg.pcm;
    if (extractor && pcm && pcm.length > 0) {
      extractor.pushChunk(pcm);
    }
    return;
  }

  if (msg.type === "ANALYZE_PARTIAL" || msg.type === "ANALYZE_FINAL") {
    if (!db) return;
    const isFinal = msg.type === "ANALYZE_FINAL";
    if (!isFinal && isBusy) return; // drop stale partial ticks if still computing

    const totalDurationSec = extractor ? extractor.totalDurationSec : 0.0;
    if (!extractor || totalDurationSec < (isFinal ? 1.2 : 2.0)) {
      if (isFinal) {
        extractor = null;
        clearSessionCaches(db);
        self.postMessage({
          type: "FINAL_RESULT",
          silent: true,
          reason: "録音時間が短すぎます（2 秒以上録音してください）。",
          durationSec: totalDurationSec,
          totalDurationSec,
          inputSr,
          targetSr: TARGET_SR,
          top5: [],
        });
      }
      return;
    }

    isBusy = true;
    try {
      // Partial ticks in continuous mode analyze only the latest 10s for fast live response;
      // stopping (ANALYZE_FINAL) analyzes the entire recorded session (up to rollingMaxSec=120s).
      const winSec = isFinal ? 0 : partialWindowSec;
      const analyzedSec =
        winSec > 0 ? Math.min(totalDurationSec, winSec) : Math.min(totalDurationSec, rollingMaxSec);
      const rms = extractor.getTailRms(winSec);
      if (rms < 0.0012) {
        self.postMessage({
          type: isFinal ? "FINAL_RESULT" : "PARTIAL_RESULT",
          silent: true,
          reason: "音声が検出されませんでした（タブが再生中か・ミュートされていないか確認してください）。",
          durationSec: analyzedSec,
          totalDurationSec,
          inputSr,
          targetSr: TARGET_SR,
          top5: [],
          dspMs: 0,
          matchMs: 0,
        });
        return;
      }

      if (isFinal) {
        self.postMessage({
          type: "FINAL_PROGRESS",
          stage: "音声特徴を抽出中…",
          pct: 10,
        });
      }

      const t0 = performance.now();
      const feat = extractor.extractFeatures(winSec);
      const dspMs = Math.round(performance.now() - t0);

      const t1 = performance.now();
      const onProgress = isFinal
        ? (stage, pct) => self.postMessage({ type: "FINAL_PROGRESS", stage, pct })
        : null;
      const ranked = isFinal ? matchFinal(feat, db, undefined, onProgress) : matchPartial(feat, db);
      const matchMs = Math.round(performance.now() - t1);

      self.postMessage({
        type: isFinal ? "FINAL_RESULT" : "PARTIAL_RESULT",
        silent: false,
        durationSec: feat.durationSec,
        totalDurationSec,
        inputSr,
        targetSr: TARGET_SR,
        dspMs,
        matchMs,
        top5: ranked.slice(0, 5),
      });
    } catch (err) {
      self.postMessage({
        type: "ERROR",
        message: `解析エラー: ${err instanceof Error ? err.message : String(err)}`,
      });
    } finally {
      if (isFinal) {
        // Release streaming buffers & transient session FFT caches immediately to keep idle RAM minimal.
        extractor = null;
        clearSessionCaches(db);
      }
      isBusy = false;
    }
  }
};
