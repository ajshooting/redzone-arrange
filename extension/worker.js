/**
 * Web Worker running Pure JS DSP + Improved v4 (modulation-resilient) matching off the UI thread.
 *
 * Sample-rate accuracy design:
 *   Incoming PCM chunks are stored contiguously at the native hardware sample rate
 *   (e.g. 48000 Hz or 44100 Hz) in a bounded rolling buffer, and resampled in a
 *   single anti-aliased windowed-sinc pass to exact 22050 Hz at each analysis tick.
 *   This eliminates fractional sample-rate drift and chunk-boundary clicks.
 */

import { TARGET_SR, extractAudioFeaturesJS } from "./dsp.js";
import { matchFinal, matchPartial, parseFingerprints } from "./matcher.js";

let db = null;
let inputSr = 48000;
let maxSamples = 48000 * 120;
let partialMaxSamples = 0; // 0 = use entire buffer; >0 = use latest N samples for partial updates
let chunks = [];
let totalSamples = 0;
let isBusy = false;

function concatTailRawBuffer(limitSamples) {
  const take = limitSamples > 0 ? Math.min(totalSamples, limitSamples) : totalSamples;
  const out = new Float32Array(take);
  let remaining = take;
  for (let i = chunks.length - 1; i >= 0 && remaining > 0; i--) {
    const c = chunks[i];
    if (c.length <= remaining) {
      remaining -= c.length;
      out.set(c, remaining);
    } else {
      out.set(c.subarray(c.length - remaining), 0);
      remaining = 0;
    }
  }
  return out;
}

function computeRms(pcm) {
  if (!pcm || pcm.length === 0) return 0.0;
  let sq = 0.0;
  // Subsample by 4 for instant RMS estimation
  let n = 0;
  for (let i = 0; i < pcm.length; i += 4) {
    const v = pcm[i];
    sq += v * v;
    n++;
  }
  return n > 0 ? Math.sqrt(sq / n) : 0.0;
}

function trimRollingBuffer() {
  while (totalSamples > maxSamples && chunks.length > 1) {
    const excess = totalSamples - maxSamples;
    if (chunks[0].length <= excess) {
      totalSamples -= chunks[0].length;
      chunks.shift();
    } else {
      chunks[0] = chunks[0].subarray(excess);
      totalSamples -= excess;
    }
  }
}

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
    const capSec = msg.rollingMaxSec || 120;
    maxSamples = Math.max(inputSr * 6, Math.round(inputSr * capSec));
    const partialSec = msg.partialWindowSec || 0;
    partialMaxSamples = partialSec > 0 ? Math.round(inputSr * partialSec) : 0;
    chunks = [];
    totalSamples = 0;
    isBusy = false;
    return;
  }

  if (msg.type === "AUDIO_CHUNK") {
    const pcm = msg.pcm;
    if (pcm && pcm.length > 0) {
      chunks.push(pcm);
      totalSamples += pcm.length;
      trimRollingBuffer();
    }
    return;
  }

  if (msg.type === "ANALYZE_PARTIAL" || msg.type === "ANALYZE_FINAL") {
    if (!db) return;
    const isFinal = msg.type === "ANALYZE_FINAL";
    if (!isFinal && isBusy) return; // drop stale partial ticks if still computing

    const totalDurationSec = totalSamples / Math.max(inputSr, 1);
    if (totalDurationSec < (isFinal ? 1.2 : 2.0)) {
      if (isFinal) {
        chunks = [];
        totalSamples = 0;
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
      const rawPcm = concatTailRawBuffer(isFinal ? 0 : partialMaxSamples);
      const analyzedSec = rawPcm.length / Math.max(inputSr, 1);
      const rms = computeRms(rawPcm);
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
      const feat = extractAudioFeaturesJS(rawPcm, inputSr);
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
        // Release recorded PCM chunks immediately after final analysis to keep RAM low.
        chunks = [];
        totalSamples = 0;
      }
      isBusy = false;
    }
  }
};
