/**
 * Lightweight child Web Worker for shard-parallel RED ZONE track matching.
 *
 * Each worker decodes and caches ONLY its assigned round-robin subset of tracks
 * (e.g., 13 of 52 tracks when running 4 workers), keeping total RAM nearly identical
 * to single-worker execution while parallelizing Stage 1a, Stage 1b, Window Vote,
 * and Stage 2 DTW across CPU cores with zero build step and zero SharedArrayBuffer.
 */

import {
  DEFAULT_CONFIG,
  clearSessionCaches,
  evalKeyTrackShard,
  evalLiveDtwShardWindows,
  evalLiveShardWindows,
  evalPartialShard,
  evalStage1aFullShard,
  evalStage1aShard,
  evalStage1bRefineShard,
  evalStage2DtwShard,
  evalWindowShard,
  finalWarmUpSteps,
  parseFingerprints,
  probeTempoShard,
} from "./matcher.js";

let shardDb = null;
let penJoint = null;
let penMc = null;

// Transient per-ANALYZE_FINAL / per-PARTIAL_LIVE state (released on CLEAR_SESSION)
let activeFeat = null;
let activeLiveFeat = null;
let stage1aCtx = null;
let detailsByIdx = null;

// JIT warm-up of the final stages, one step per task shortly after INIT_SHARD (see
// finalWarmUpSteps in matcher.js); requests that arrive in between are served first.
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
      shardDb = parseFingerprints(msg.buffer, msg.shardIndices);
      penJoint = msg.penJoint;
      penMc = msg.penMc;
      activeFeat = null;
      activeLiveFeat = null;
      stage1aCtx = null;
      detailsByIdx = null;
      self.postMessage({ reqId, ok: true, count: shardDb.tracks.length });
      warmSteps = finalWarmUpSteps(shardDb.tracks, penJoint, penMc, DEFAULT_CONFIG);
      setTimeout(runWarmStep, 200);
      return;
    }

    if (msg.type === "PARTIAL_SHARD") {
      if (!shardDb) throw new Error("Shard worker not initialized");
      const rate = typeof msg.rate === "number" ? msg.rate : null;
      const items = evalPartialShard(msg.feat, shardDb.tracks, penJoint, penMc, DEFAULT_CONFIG, rate);
      self.postMessage({ reqId, ok: true, items });
      return;
    }

    if (msg.type === "PARTIAL_LIVE_SHARD") {
      if (!shardDb) throw new Error("Shard worker not initialized");
      activeLiveFeat = msg.feat;
      const rate = typeof msg.rate === "number" ? msg.rate : null;
      const itemsPerWindow = evalLiveShardWindows(
        activeLiveFeat,
        shardDb.tracks,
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
      if (!shardDb || !activeLiveFeat) throw new Error("Live shard state missing");
      const dtwPerWindow = evalLiveDtwShardWindows(
        activeLiveFeat,
        shardDb.tracks,
        msg.shortlistsPerWin,
        DEFAULT_CONFIG,
        msg.ranges || null
      );
      self.postMessage({ reqId, ok: true, dtwPerWindow });
      return;
    }

    if (msg.type === "KEY_TRACK_SHARD") {
      const feat = msg.final ? activeFeat : activeLiveFeat;
      if (!shardDb || !feat) throw new Error("Key track state missing");
      const keyTracks = evalKeyTrackShard(feat, shardDb.tracks, msg.requests, DEFAULT_CONFIG, !msg.final);
      self.postMessage({ reqId, ok: true, keyTracks });
      return;
    }

    if (msg.type === "TEMPO_PROBE_SHARD") {
      if (!shardDb) throw new Error("Shard worker not initialized");
      const tops = probeTempoShard(msg.feat, shardDb.tracks, penJoint, DEFAULT_CONFIG, msg.idxs, msg.rates);
      self.postMessage({ reqId, ok: true, tops });
      return;
    }

    if (msg.type === "FINAL_STAGE1A") {
      if (!shardDb) throw new Error("Shard worker not initialized");
      activeFeat = msg.feat;
      detailsByIdx = null;
      stage1aCtx = evalStage1aShard(activeFeat, shardDb.tracks, penJoint, penMc, DEFAULT_CONFIG);
      self.postMessage({ reqId, ok: true, coarseItems: stage1aCtx.coarseItems, prescreen: stage1aCtx.prescreen === true });
      return;
    }

    if (msg.type === "FINAL_STAGE1A_FULL") {
      if (!shardDb || !stage1aCtx || !activeFeat) throw new Error("Stage 1a state missing");
      const fullItems = evalStage1aFullShard(
        activeFeat,
        shardDb.tracks,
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
      if (!shardDb || !stage1aCtx || !activeFeat) throw new Error("Stage 1a state missing");
      const res = evalStage1bRefineShard(
        activeFeat,
        shardDb.tracks,
        stage1aCtx,
        msg.targetGlobalIdxs,
        penJoint,
        penMc,
        DEFAULT_CONFIG,
        msg.offsets || null
      );
      detailsByIdx = res.detailsByIdx;
      stage1aCtx = null; // Release per-query audio FFT cache & mutable states immediately
      self.postMessage({ reqId, ok: true, items: res.items });
      return;
    }

    if (msg.type === "FINAL_WINDOWS") {
      if (!shardDb || !detailsByIdx || !activeFeat) throw new Error("Stage 1b state missing");
      const winRes = evalWindowShard(
        activeFeat,
        shardDb.tracks,
        detailsByIdx,
        penJoint,
        penMc,
        DEFAULT_CONFIG
      );
      self.postMessage({ reqId, ok: true, winRes });
      return;
    }

    if (msg.type === "FINAL_STAGE2_DTW") {
      if (!shardDb || !detailsByIdx || !activeFeat) throw new Error("Stage 1b state missing");
      const items = evalStage2DtwShard(
        activeFeat,
        shardDb.tracks,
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
      stage1aCtx = null;
      detailsByIdx = null;
      if (shardDb) clearSessionCaches(shardDb);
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
