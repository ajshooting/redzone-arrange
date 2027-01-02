/**
 * Lightweight child Web Worker for shard + dynamic work-stealing RED ZONE track matching.
 *
 * - Live monitoring (`PARTIAL_LIVE_SHARD`, `PARTIAL_LIVE_DTW_SHARD`, `TEMPO_PROBE_SHARD`):
 *   Each worker keeps its round-robin track subset hot so per-track 15-frame unit, paired,
 *   window, and DTW caches stay warm on the same worker with zero cache duplication.
 * - Final analysis (`FINAL_BEGIN` + dynamic `*_BATCH` messages & `KEY_TRACK_SHARD`):
 *   Retains the compact ~1.5 MB RZFP binary buffer and lazily decodes any requested track
 *   `globalIdx` on demand so the coordinator can dynamically work-steal small batches across
 *   workers — eliminating Apple Silicon E-core stragglers and Stage 2 / KeyTrack shard collisions
 *   while guaranteeing bit-exact parity with single-thread `matchFinal`.
 */

import {
  DEFAULT_CONFIG,
  clearSessionCaches,
  createFinalWorkerCtx,
  createWideTempoCtx,
  evalKeyTrackShard,
  evalLiveDtwShardWindows,
  evalLiveShardWindows,
  evalPartialShard,
  evalStage1aBatch,
  evalStage1aFullBatch,
  evalStage1aFullShard,
  evalStage1aShard,
  evalStage1bBatch,
  evalStage1bRefineShard,
  evalStage2DtwShard,
  evalWideTempoBatch,
  evalWindowShard,
  finalWarmUpSteps,
  parseFingerprintsHeader,
  parseTrackAt,
  probeTempoShard,
  refineTrackBpm,
} from "./matcher.js";

let rawBytes = null;
let fpHeader = null;
let fpPayloadStart = 0;
let shardTracks = null; // Default round-robin subset (used for stateful live caching)
const trackByGlobal = new Map(); // All decoded tracks on this worker (round-robin + lazily stolen)

let penJoint = null;
let penMc = null;

// Transient per-ANALYZE_FINAL / per-PARTIAL_LIVE state (released on CLEAR_SESSION)
let activeFeat = null;
let activeLiveFeat = null;
let wideCtx = null;
let stage1aCtx = null;
let detailsByIdx = null;
let winCtx = null;
let dtwCtx = null;

function getTrack(globalIdx) {
  let tr = trackByGlobal.get(globalIdx);
  if (tr) return tr;
  if (!rawBytes || !fpHeader) throw new Error("Worker fingerprint buffer not initialized");
  tr = parseTrackAt(rawBytes, fpHeader, fpPayloadStart, globalIdx);
  trackByGlobal.set(globalIdx, tr);
  return tr;
}

// JIT warm-up of the final stages, one step per task shortly after INIT_SHARD (see
// finalWarmUpSteps in matcher.js); requests that arrive in between are served first,
// and real final analysis cancels any remaining warmup immediately.
let warmSteps = [];
function runWarmStep() {
  const step = warmSteps.shift();
  if (!step) return;
  try {
    step();
  } catch {
    warmSteps = [];
    return;
  }
  setTimeout(runWarmStep, 0);
}

self.onmessage = (event) => {
  const msg = event.data;
  if (!msg || !msg.type) return;
  const { reqId } = msg;

  try {
    if (msg.type === "INIT_SHARD") {
      rawBytes = new Uint8Array(msg.buffer);
      const parsed = parseFingerprintsHeader(msg.buffer);
      fpHeader = parsed.header;
      fpPayloadStart = parsed.payloadStart;
      trackByGlobal.clear();
      const indices = msg.shardIndices || Array.from({ length: fpHeader.tracks.length }, (_, i) => i);
      shardTracks = indices.map((gIdx) => getTrack(gIdx));
      penJoint = msg.penJoint;
      penMc = msg.penMc;
      activeFeat = null;
      activeLiveFeat = null;
      wideCtx = null;
      stage1aCtx = null;
      detailsByIdx = null;
      winCtx = null;
      dtwCtx = null;
      self.postMessage({ reqId, ok: true, count: shardTracks.length });
      warmSteps = finalWarmUpSteps(shardTracks, penJoint, penMc, DEFAULT_CONFIG);
      setTimeout(runWarmStep, 50);
      return;
    }

    if (msg.type === "PARTIAL_SHARD") {
      if (!shardTracks) throw new Error("Shard worker not initialized");
      const rate = typeof msg.rate === "number" ? msg.rate : null;
      const items = evalPartialShard(msg.feat, shardTracks, penJoint, penMc, DEFAULT_CONFIG, rate);
      self.postMessage({ reqId, ok: true, items });
      return;
    }

    if (msg.type === "PARTIAL_LIVE_SHARD") {
      if (!shardTracks) throw new Error("Shard worker not initialized");
      activeLiveFeat = msg.feat;
      const rate = typeof msg.rate === "number" ? msg.rate : null;
      const itemsPerWindow = evalLiveShardWindows(
        activeLiveFeat,
        shardTracks,
        penJoint,
        penMc,
        DEFAULT_CONFIG,
        rate,
        msg.ranges || null
      );
      self.postMessage({ reqId, ok: true, itemsPerWindow });
      return;
    }

    if (msg.type === "PARTIAL_LIVE_DTW_SHARD") {
      if (!shardTracks || !activeLiveFeat) throw new Error("Live shard state missing");
      const dtwPerWindow = evalLiveDtwShardWindows(
        activeLiveFeat,
        shardTracks,
        msg.shortlistsPerWin,
        DEFAULT_CONFIG,
        msg.ranges || null
      );
      self.postMessage({ reqId, ok: true, dtwPerWindow });
      return;
    }

    if (msg.type === "KEY_TRACK_SHARD") {
      const feat = msg.final ? activeFeat : activeLiveFeat;
      if (!shardTracks || !feat) throw new Error("Key track state missing");
      const reqTracks = msg.requests.map((r) => getTrack(r.globalIdx));
      const keyTracks = evalKeyTrackShard(feat, reqTracks, msg.requests, DEFAULT_CONFIG, !msg.final);
      self.postMessage({ reqId, ok: true, keyTracks });
      return;
    }

    if (msg.type === "TEMPO_PROBE_SHARD") {
      if (!shardTracks) throw new Error("Shard worker not initialized");
      const tops = probeTempoShard(msg.feat, shardTracks, penJoint, DEFAULT_CONFIG, msg.idxs, msg.rates);
      self.postMessage({ reqId, ok: true, tops });
      return;
    }

    if (msg.type === "LIVE_WIDE_TEMPO_SHARD") {
      if (!shardTracks) throw new Error("Shard worker not initialized");
      const liveWideCfg =
        DEFAULT_CONFIG.liveWideMinStretchedFrames &&
        DEFAULT_CONFIG.liveWideMinStretchedFrames !== DEFAULT_CONFIG.wideMinStretchedFrames
          ? { ...DEFAULT_CONFIG, wideMinStretchedFrames: DEFAULT_CONFIG.liveWideMinStretchedFrames }
          : DEFAULT_CONFIG;
      const wCtx = createWideTempoCtx(msg.feat, liveWideCfg, { maxTemplateSec: 10.5, slowTemplateSec: 7.5 });
      const results = evalWideTempoBatch(shardTracks, wCtx, penJoint, penMc, liveWideCfg);
      self.postMessage({ reqId, ok: true, results, wideRates: wCtx.wideRates });
      return;
    }

    if (msg.type === "LIVE_BPM_REFINE") {
      if (!shardTracks) throw new Error("Shard worker not initialized");
      const tr = getTrack(msg.globalIdx);
      const ref = refineTrackBpm(msg.feat, tr, msg.rate || 1.0, DEFAULT_CONFIG);
      self.postMessage({ reqId, ok: true, rate: ref.rate, bpm: ref.bpm });
      return;
    }

    // --- Dynamic work-stealing Final pipeline ---
    if (msg.type === "FINAL_WIDE_BEGIN") {
      if (!shardTracks) throw new Error("Shard worker not initialized");
      warmSteps = [];
      if (msg.feat) activeFeat = msg.feat;
      if (!activeFeat) throw new Error("Final feature missing");
      wideCtx = createWideTempoCtx(
        activeFeat,
        DEFAULT_CONFIG,
        msg.skipRates ? { skipRates: msg.skipRates } : null
      );
      self.postMessage({ reqId, ok: true, wideRates: wideCtx.wideRates });
      return;
    }

    if (msg.type === "FINAL_WIDE_BATCH") {
      if (!wideCtx || !activeFeat) throw new Error("Wide tempo context missing");
      const batchTracks = msg.idxs.map(getTrack);
      const results = evalWideTempoBatch(batchTracks, wideCtx, penJoint, penMc, DEFAULT_CONFIG);
      self.postMessage({ reqId, ok: true, results });
      return;
    }

    if (msg.type === "FINAL_BEGIN") {
      if (!shardTracks) throw new Error("Shard worker not initialized");
      warmSteps = [];
      if (msg.feat) activeFeat = msg.feat;
      if (!activeFeat) throw new Error("Final feature missing");
      wideCtx = null;
      stage1aCtx = createFinalWorkerCtx(
        activeFeat,
        DEFAULT_CONFIG,
        msg.activeRates || null,
        Boolean(msg.skipPrescreenPrep)
      );
      detailsByIdx = null;
      winCtx = {};
      dtwCtx = {};
      self.postMessage({
        reqId,
        ok: true,
        prescreen: stage1aCtx.prescreen === true,
        circular: stage1aCtx.circular === true,
      });
      return;
    }

    if (msg.type === "FINAL_STAGE1A_BATCH") {
      if (!stage1aCtx || !activeFeat) throw new Error("Final context missing");
      const batchTracks = msg.idxs.map(getTrack);
      const res = evalStage1aBatch(activeFeat, batchTracks, stage1aCtx, penJoint, penMc, DEFAULT_CONFIG);
      self.postMessage({ reqId, ok: true, coarseItems: res.coarseItems, states: res.states });
      return;
    }

    if (msg.type === "FINAL_STAGE1A_FULL_BATCH") {
      if (!stage1aCtx || !activeFeat) throw new Error("Final context missing");
      wideCtx = null;
      const batchTracks = msg.entries.map((e) => getTrack(e.globalIdx));
      const res = evalStage1aFullBatch(activeFeat, batchTracks, stage1aCtx, msg.entries, penJoint, penMc, DEFAULT_CONFIG);
      self.postMessage({ reqId, ok: true, fullItems: res.fullItems, states: res.states });
      return;
    }

    if (msg.type === "FINAL_STAGE1B_BATCH") {
      if (!stage1aCtx || !activeFeat) throw new Error("Final context missing");
      wideCtx = null;
      const batchTracks = msg.entries.map((e) => getTrack(e.globalIdx));
      const res = evalStage1bBatch(
        activeFeat,
        batchTracks,
        stage1aCtx,
        msg.entries,
        msg.refineIdxs,
        penJoint,
        penMc,
        DEFAULT_CONFIG,
        msg.offsets || null
      );
      self.postMessage({ reqId, ok: true, items: res.items });
      return;
    }

    if (msg.type === "FINAL_WINDOWS_BATCH") {
      if (!activeFeat) throw new Error("Final context missing");
      wideCtx = null;
      stage1aCtx = null; // Release Stage 1a audio caches once windows start
      const batchTracks = new Array(msg.entries.length);
      const batchDetails = new Map();
      for (let i = 0; i < msg.entries.length; i++) {
        const e = msg.entries[i];
        batchTracks[i] = getTrack(e.globalIdx);
        batchDetails.set(e.globalIdx, e.details);
      }
      const winRes = evalWindowShard(activeFeat, batchTracks, batchDetails, penJoint, penMc, DEFAULT_CONFIG, winCtx);
      self.postMessage({ reqId, ok: true, winRes });
      return;
    }

    if (msg.type === "FINAL_DTW_BATCH") {
      if (!activeFeat) throw new Error("Final context missing");
      stage1aCtx = null;
      winCtx = null;
      const batchTracks = new Array(msg.entries.length);
      const batchDetails = new Map();
      const ids = new Array(msg.entries.length);
      for (let i = 0; i < msg.entries.length; i++) {
        const e = msg.entries[i];
        batchTracks[i] = getTrack(e.globalIdx);
        batchDetails.set(e.globalIdx, e.details);
        ids[i] = e.globalIdx;
      }
      const items = evalStage2DtwShard(activeFeat, batchTracks, batchDetails, ids, DEFAULT_CONFIG, dtwCtx);
      self.postMessage({ reqId, ok: true, items });
      return;
    }

    // --- Legacy static-shard Final messages (retained for backward compatibility) ---
    if (msg.type === "FINAL_STAGE1A") {
      if (!shardTracks) throw new Error("Shard worker not initialized");
      warmSteps = [];
      activeFeat = msg.feat;
      detailsByIdx = null;
      stage1aCtx = evalStage1aShard(activeFeat, shardTracks, penJoint, penMc, DEFAULT_CONFIG);
      self.postMessage({ reqId, ok: true, coarseItems: stage1aCtx.coarseItems, prescreen: stage1aCtx.prescreen === true });
      return;
    }

    if (msg.type === "FINAL_STAGE1A_FULL") {
      if (!shardTracks || !stage1aCtx || !activeFeat) throw new Error("Stage 1a state missing");
      const fullItems = evalStage1aFullShard(
        activeFeat,
        shardTracks,
        stage1aCtx,
        msg.targetGlobalIdxs,
        penJoint,
        penMc,
        DEFAULT_CONFIG
      );
      self.postMessage({ reqId, ok: true, fullItems });
      return;
    }

    if (msg.type === "FINAL_STAGE1B") {
      if (!shardTracks || !stage1aCtx || !activeFeat) throw new Error("Stage 1a state missing");
      const res = evalStage1bRefineShard(
        activeFeat,
        shardTracks,
        stage1aCtx,
        msg.targetGlobalIdxs,
        penJoint,
        penMc,
        DEFAULT_CONFIG,
        msg.offsets || null
      );
      detailsByIdx = res.detailsByIdx;
      stage1aCtx = null;
      self.postMessage({ reqId, ok: true, items: res.items });
      return;
    }

    if (msg.type === "FINAL_WINDOWS") {
      if (!shardTracks || !detailsByIdx || !activeFeat) throw new Error("Stage 1b state missing");
      const winRes = evalWindowShard(
        activeFeat,
        shardTracks,
        detailsByIdx,
        penJoint,
        penMc,
        DEFAULT_CONFIG
      );
      self.postMessage({ reqId, ok: true, winRes });
      return;
    }

    if (msg.type === "FINAL_STAGE2_DTW") {
      if (!shardTracks || !detailsByIdx || !activeFeat) throw new Error("Stage 1b state missing");
      const items = evalStage2DtwShard(
        activeFeat,
        shardTracks,
        detailsByIdx,
        msg.shortlistGlobalIdxs,
        DEFAULT_CONFIG
      );
      self.postMessage({ reqId, ok: true, items });
      return;
    }

    if (msg.type === "CLEAR_SESSION") {
      activeFeat = null;
      activeLiveFeat = null;
      wideCtx = null;
      stage1aCtx = null;
      detailsByIdx = null;
      winCtx = null;
      dtwCtx = null;
      if (trackByGlobal.size > 0) {
        clearSessionCaches({ tracks: Array.from(trackByGlobal.values()) });
      }
      self.postMessage({ reqId, ok: true });
      return;
    }
  } catch (err) {
    self.postMessage({
      reqId,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
