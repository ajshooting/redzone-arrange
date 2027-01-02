/**
 * Coordinator Web Worker running Pure JS incremental DSP + shard-parallel Improved v4.4 matching
 * off the UI thread (zero build step, zero SharedArrayBuffer, automatic single-thread fallback).
 *
 * Architecture:
 *   - Incremental DSP: Incoming native-rate PCM chunks are processed chunk-by-chunk via
 *     StreamingAudioExtractor (~0.5 ms per 85 ms chunk, < 1 MB rolling RAM), reducing both
 *     partial and final DSP wait times to ~2-4 ms.
 *   - Shard-Parallel Matching: Spawns up to 4 lightweight child module workers (`match-worker.js`),
 *     each decoding and caching only its round-robin track subset (e.g., 13 of 52 tracks -> ~same
 *     total RAM as 1 worker) to parallelize Stage 1a, Stage 1b, Window Vote, and Stage 2 DTW.
 *     Falls back seamlessly to single-thread matching if nested Workers are unavailable.
 */

import { POOLED_FPS, StreamingAudioExtractor, TARGET_SR } from "./dsp.js";
import {
  DEFAULT_CONFIG,
  attachKeyTracks,
  buildCanonicalTracksMeta,
  buildPrescreenFromWide,
  canReuseWideAsPrescreen,
  clearSessionCaches,
  combineLiveSubWindows,
  computeHubnessPenalties,
  createLiveSmoother,
  createLiveTempo,
  finalizeUnrefinedStateItem,
  keyTrackRequests,
  liveFusionConfig,
  liveSubWindowCacheKey,
  liveTempoEnabled,
  liveTempoProbePlan,
  liveWantsKeyTracks,
  liveSubWindowRanges,
  matchFinal,
  matchPartialLive,
  mergeCoreAndWideResults,
  mergeFinalShards,
  mergeLiveWindowWithDtw,
  mergeStage1AndSelectShortlist,
  mergeStage1aFull,
  parseFingerprints,
  parseFingerprintsHeader,
  pickLiveWideJumpRate,
  selectFinalAnchorRatesFromWide,
  selectLiveDtwShortlist,
  selectStage1FullTargets,
  selectStage1RefineTargets,
  shouldTriggerWideFromCore,
  shouldUseMultiWindow,
  sliceLiveWindow,
} from "./matcher.js";

let singleDb = null; // Used only when nested Worker pool is unavailable
let tracksMeta = null; // Lightweight metadata for all tracks (coordinator copy, ~15 KB)
let penJointGlobal = null;
let penMcGlobal = null;
let pool = null; // Array<{ worker, shardSet, pending: Map<number, {resolve, reject}> }>
let nextReqId = 1;
const liveCompletedWins = new Map(); // Completed anchored sub-window rankings (0 ms repeat in 20s/30s/whole)
const LIVE_COMPLETED_CACHE_MAX = 96;

let inputSr = 48000;
let rollingMaxSec = 120;
let partialWindowSec = 0; // 0 = use entire retained session; >0 = use latest N seconds for partial updates (live-adjustable)
let extractor = null;
let isBusy = false;
let finalRequested = false;
let pendingPartialPromise = null;
let sessionGen = 0;
// Live rankings are smoothed across updates within a session, and all songs are scored at one
// session tempo tracked across updates (both reset on START).
const liveSmoother = createLiveSmoother(DEFAULT_CONFIG);
const liveTempo = createLiveTempo(DEFAULT_CONFIG);

function terminatePool() {
  if (!pool) return;
  for (const entry of pool) {
    for (const { reject } of entry.pending.values()) {
      reject(new Error("Worker pool terminated"));
    }
    entry.pending.clear();
    try {
      entry.worker.terminate();
    } catch {}
  }
  pool = null;
}

function sendWorkerReq(entry, msg, transfer = []) {
  return new Promise((resolve, reject) => {
    const reqId = nextReqId++;
    entry.pending.set(reqId, { resolve, reject });
    try {
      entry.worker.postMessage({ ...msg, reqId }, transfer);
    } catch (err) {
      entry.pending.delete(reqId);
      reject(err);
    }
  });
}

async function initShardPool(buffer, metaList, penJoint, penMc) {
  if (typeof Worker !== "function") return null;
  const hw = (typeof navigator !== "undefined" && navigator.hardwareConcurrency) || 2;
  const poolSize = Math.min(6, Math.max(1, hw), metaList.length);
  if (poolSize <= 1) return null;

  const entries = [];

  try {
    const workerUrl = new URL("./match-worker.js", import.meta.url);
    // Round-robin assignment balances track lengths and top-K shortlist hits evenly across workers.
    const shards = Array.from({ length: poolSize }, () => []);
    for (let i = 0; i < metaList.length; i++) {
      shards[i % poolSize].push(i);
    }

    for (let w = 0; w < poolSize; w++) {
      const worker = new Worker(workerUrl, { type: "module" });
      const entry = {
        worker,
        shardIndices: shards[w],
        shardSet: new Set(shards[w]),
        pending: new Map(),
      };
      worker.onmessage = (ev) => {
        const data = ev.data;
        if (!data || typeof data.reqId !== "number") return;
        const handlers = entry.pending.get(data.reqId);
        if (!handlers) return;
        entry.pending.delete(data.reqId);
        if (data.ok) {
          handlers.resolve(data);
        } else {
          handlers.reject(new Error(data.error || "Child worker error"));
        }
      };
      worker.onerror = (ev) => {
        const err = new Error((ev && ev.message) || "Child worker runtime error");
        for (const { reject } of entry.pending.values()) reject(err);
        entry.pending.clear();
      };
      entries.push(entry);
    }

    // Initialize all shards in parallel with a 4s guard timeout for safe fallback
    const initPromises = entries.map((entry) => {
      const copyBuf = buffer.slice(0);
      return sendWorkerReq(
        entry,
        {
          type: "INIT_SHARD",
          buffer: copyBuf,
          shardIndices: entry.shardIndices,
          penJoint,
          penMc,
        },
        [copyBuf]
      );
    });

    let timerId = null;
    try {
      await Promise.race([
        Promise.all(initPromises),
        new Promise((_, reject) => {
          timerId = setTimeout(() => reject(new Error("Child worker init timeout")), 4000);
        }),
      ]);
    } finally {
      if (timerId !== null && typeof clearTimeout === "function") clearTimeout(timerId);
    }

    return entries;
  } catch {
    for (const entry of entries) {
      try {
        entry.worker.terminate();
      } catch {}
    }
    return null;
  }
}

async function clearAllSessionCaches() {
  liveCompletedWins.clear();
  if (singleDb) clearSessionCaches(singleDb);
  if (pool) {
    await Promise.all(pool.map((entry) => sendWorkerReq(entry, { type: "CLEAR_SESSION" }).catch(() => {})));
  }
}

/**
 * Dynamic work-stealing batch dispatcher across `pool`.
 * Fast P-core workers automatically pull more batches than E-core workers, eliminating tail
 * stragglers and static-shard collisions while preserving deterministic order-independent results.
 */
async function dispatchBatches(items, batchSize, makeMsg) {
  if (!items || items.length === 0) return [];
  const batches = [];
  for (let i = 0; i < items.length; i += batchSize) {
    batches.push(items.slice(i, i + batchSize));
  }
  const results = new Array(batches.length);
  let nextIdx = 0;
  const runWorker = async (entry) => {
    while (true) {
      const idx = nextIdx++;
      if (idx >= batches.length) break;
      results[idx] = await sendWorkerReq(entry, makeMsg(batches[idx]));
    }
  };
  const nActive = Math.min(pool.length, batches.length);
  await Promise.all(pool.slice(0, nActive).map(runWorker));
  return results;
}

async function runMatchPartial(feat, tSec, curExt = null) {
  if (!pool) {
    const wideGetter =
      curExt && feat.durationSec < 14.5 && curExt.totalDurationSec > feat.durationSec + 1.0
        ? () => curExt.extractFeatures(Math.min(15.0, curExt.totalDurationSec))
        : null;
    return matchPartialLive(feat, singleDb, DEFAULT_CONFIG, liveTempo, tSec, wideGetter);
  }
  const tracking = liveTempoEnabled(DEFAULT_CONFIG);
  const scoreFeatAt = async (featObj, rate) => {
    const lf = lightLiveFeat(featObj);
    // Long live windows (including 120 s "whole") are judged as anchored circular sub-windows
    // (10 s at normal speed, scaled up to 20 s for slow songs so enough bars stay in each window).
    const ranges = liveSubWindowRanges(featObj.frames, DEFAULT_CONFIG, featObj.startFrame || 0, rate || 1.0);
    const fuseCfg = liveFusionConfig(DEFAULT_CONFIG, Boolean(ranges));
    if (!ranges) {
      const replies = await Promise.all(
        pool.map((entry) => sendWorkerReq(entry, { type: "PARTIAL_LIVE_SHARD", feat: lf, rate, ranges: null }))
      );
      const s1 = selectLiveDtwShortlist(tracksMeta, replies.map((r) => r.itemsPerWindow[0]), fuseCfg);
      let dtwReplies = null;
      if (s1.shortlist.length > 0 && lf.dtwChroma) {
        dtwReplies = await Promise.all(
          pool.map((entry) =>
            sendWorkerReq(entry, { type: "PARTIAL_LIVE_DTW_SHARD", shortlistsPerWin: [s1.shortlist], ranges: null })
          )
        );
      }
      const list = mergeLiveWindowWithDtw(
        tracksMeta,
        s1,
        dtwReplies ? dtwReplies.map((r) => r.dtwPerWindow[0]) : null,
        fuseCfg
      );
      return { newest: list, ranked: list, ranges: null };
    }

    const nWin = ranges.length;
    const lists = new Array(nWin);
    const missIdxs = [];
    const missRanges = [];
    const cacheMetas = new Array(nWin);
    for (let w = 0; w < nWin; w++) {
      const meta = liveSubWindowCacheKey(featObj, ranges[w][0], ranges[w][1], rate);
      cacheMetas[w] = meta;
      if (meta) {
        let hit = liveCompletedWins.get(meta.key);
        if (!hit && meta.ageFrames > 220) hit = liveCompletedWins.get(meta.anyKey);
        if (hit && hit.hash === meta.hash) {
          lists[w] = hit.list;
          continue;
        }
      }
      missIdxs.push(w);
      missRanges.push(ranges[w]);
    }

    if (missRanges.length > 0) {
      const replies = await Promise.all(
        pool.map((entry) => sendWorkerReq(entry, { type: "PARTIAL_LIVE_SHARD", feat: lf, rate, ranges: missRanges }))
      );
      const nMiss = missRanges.length;
      const s1States = new Array(nMiss);
      const shortlistsPerWin = new Array(nMiss);
      let anyShortlist = false;
      for (let j = 0; j < nMiss; j++) {
        const s1 = selectLiveDtwShortlist(tracksMeta, replies.map((r) => r.itemsPerWindow[j]), fuseCfg);
        s1States[j] = s1;
        shortlistsPerWin[j] = s1.shortlist;
        if (s1.shortlist.length > 0) anyShortlist = true;
      }
      let dtwReplies = null;
      if (anyShortlist && lf.dtwChroma) {
        dtwReplies = await Promise.all(
          pool.map((entry) =>
            sendWorkerReq(entry, { type: "PARTIAL_LIVE_DTW_SHARD", shortlistsPerWin, ranges: missRanges })
          )
        );
      }
      for (let j = 0; j < nMiss; j++) {
        const w = missIdxs[j];
        const list = mergeLiveWindowWithDtw(
          tracksMeta,
          s1States[j],
          dtwReplies ? dtwReplies.map((r) => r.dtwPerWindow[j]) : null,
          fuseCfg
        );
        lists[w] = list;
        const meta = cacheMetas[w];
        if (meta) {
          const entry = { hash: meta.hash, list };
          liveCompletedWins.set(meta.key, entry);
          liveCompletedWins.set(meta.anyKey, entry);
          while (liveCompletedWins.size > LIVE_COMPLETED_CACHE_MAX) {
            liveCompletedWins.delete(liveCompletedWins.keys().next().value);
          }
        }
      }
    }
    return { newest: lists[0], ranked: combineLiveSubWindows(lists), ranges };
  };
  const scoreAt = (rate) => scoreFeatAt(feat, rate);

  let rate = tracking ? liveTempo.rate : null;
  let activeFeat = feat;
  let res = await scoreAt(rate);
  let topConf = res.newest[0]?.confidence ?? 0;

  // Wide-BPM 2x discovery when not confidently locked (minimal cost on locked 165 BPM sessions)
  let jumpedWide = false;
  const liveWideMinF = DEFAULT_CONFIG.liveWideMinFrames ?? 120;
  if (tracking && feat.frames >= liveWideMinF && liveTempo.shouldWideProbe(tSec, topConf)) {
    liveTempo.markWideProbed(tSec);
    const wideMaxF = Math.round(15.0 * POOLED_FPS);
    let wideSrc = feat;
    if (curExt && feat.durationSec < 14.5 && curExt.totalDurationSec > feat.durationSec + 1.0) {
      wideSrc = curExt.extractFeatures(Math.min(15.0, curExt.totalDurationSec));
    }
    const wideFeat =
      wideSrc.frames > wideMaxF ? sliceLiveWindow(wideSrc, wideSrc.frames - wideMaxF, wideSrc.frames) : wideSrc;
    const wideLight = lightLiveFeat(wideFeat);
    const wideReplies = await Promise.all(
      pool.map((entry) => sendWorkerReq(entry, { type: "LIVE_WIDE_TEMPO_SHARD", feat: wideLight }))
    );
    const wideRates = wideReplies[0].wideRates;
    const jumpRate = pickLiveWideJumpRate(
      wideReplies.map((r) => r.results),
      tracksMeta.length,
      wideRates,
      rate,
      DEFAULT_CONFIG
    );
    if (jumpRate !== null) {
      let verifyFeat = feat;
      if (jumpRate > 1.2 && wideFeat.frames > feat.frames) {
        const vCapF = Math.max(feat.frames, Math.round(7.5 * jumpRate * POOLED_FPS));
        verifyFeat =
          wideFeat.frames > vCapF
            ? sliceLiveWindow(wideFeat, wideFeat.frames - vCapF, wideFeat.frames)
            : wideFeat;
      }
      const candRes = await scoreFeatAt(verifyFeat, jumpRate);
      const candConf = candRes.newest[0]?.confidence ?? 0;
      if (candConf >= Math.max(topConf + 18, 45)) {
        rate = liveTempo.jumpTo(jumpRate, tSec);
        activeFeat = verifyFeat;
        res = candRes;
        topConf = candConf;
        jumpedWide = true;
      }
    }
  }

  const refineLiveTopBpm = async (newestFeat, topItem, sameSec) => {
    if (!topItem || DEFAULT_CONFIG.liveBpmRefineEnabled === false) return;
    const targetSec = Math.min(24.0, Math.max(newestFeat.durationSec, sameSec));
    let bpmFeat = newestFeat;
    const maxF = Math.round(targetSec * POOLED_FPS);
    if (activeFeat.frames > newestFeat.frames && maxF > newestFeat.frames) {
      bpmFeat =
        activeFeat.frames > maxF
          ? sliceLiveWindow(activeFeat, activeFeat.frames - maxF, activeFeat.frames)
          : activeFeat;
    } else if (curExt && targetSec >= 12.0 && curExt.totalDurationSec >= 12.0 && newestFeat.durationSec < targetSec - 1.5) {
      // Even in 10s fast-switching mode, pull up to 24s of the same locked song from the
      // already-committed rolling ring buffer (~0.5ms) for sharp, jitter-free BPM estimation.
      bpmFeat = curExt.extractFeatures(Math.min(targetSec, curExt.totalDurationSec));
    }
    const owner = pool.find((e) => e.shardSet.has(topItem.globalIdx)) || pool[0];
    const ref = await sendWorkerReq(owner, {
      type: "LIVE_BPM_REFINE",
      feat: lightLiveFeat(bpmFeat),
      globalIdx: topItem.globalIdx,
      rate: liveTempo.rate,
    });
    if (ref && Number.isFinite(ref.rate)) liveTempo.setFineRate(ref.rate, tSec);
  };

  if (tracking && !jumpedWide && liveTempo.shouldProbe(tSec, topConf)) {
    const newestFeat = res.ranges ? sliceLiveWindow(activeFeat, res.ranges[0][0], res.ranges[0][1]) : activeFeat;
    const nextRate = await updateLiveTempo(newestFeat, res.newest, tSec);
    if (Math.abs(nextRate - rate) > 1e-4) {
      rate = nextRate;
      res = await scoreFeatAt(activeFeat, rate);
      topConf = res.newest[0]?.confidence ?? 0;
    }
  }

  if (tracking && res.newest[0]) {
    const sameSec = liveTempo.noteTopTrack(res.newest[0].globalIdx, tSec);
    if ((jumpedWide && topConf >= 30) || liveTempo.shouldRefineBpm(tSec, topConf)) {
      const newestFeat = res.ranges ? sliceLiveWindow(activeFeat, res.ranges[0][0], res.ranges[0][1]) : activeFeat;
      await refineLiveTopBpm(newestFeat, res.newest[0], sameSec);
    }
  }

  if (tracking) {
    const sessBpm = liveTempo.bpm;
    const sessFine = liveTempo.fineRate;
    return res.ranked.map((r) => ({ ...r, rate: sessFine, bpm: sessBpm }));
  }
  return res.ranked;
}

// Whole-recording key tracks of the requested songs:
//   - final=true: dynamic 1-by-1 work-stealing across workers (eliminates shard collisions)
//   - final=false (live): routed to each song's owning shard worker to keep liveKeyCache warm!
async function runKeyTracks(requests, final) {
  if (requests.length === 0) return [];
  if (final) {
    const replies = await dispatchBatches(requests, 1, (batch) => ({
      type: "KEY_TRACK_SHARD",
      requests: batch,
      final: true,
    }));
    return replies.flatMap((r) => r.keyTracks);
  }
  const replies = await Promise.all(
    pool
      .map((entry) => ({ entry, mine: requests.filter((r) => entry.shardSet.has(r.globalIdx)) }))
      .filter((x) => x.mine.length > 0)
      .map((x) => sendWorkerReq(x.entry, { type: "KEY_TRACK_SHARD", requests: x.mine, final: false }))
  );
  return replies.flatMap((r) => r.keyTracks);
}

function lightLiveFeat(feat) {
  return {
    allCorr: feat.allCorr,
    melodyCorr: feat.melodyCorr,
    melodyContrast: feat.melodyContrast,
    dtwChroma: feat.dtwChroma,
    frames: feat.frames,
    durationSec: feat.durationSec,
    startFrame: feat.startFrame,
    stableEndFrame: feat.stableEndFrame,
  };
}

// Try the other tempo candidates on the newest window's top songs (in their shard workers)
// and let the session tempo follow. Returns the (possibly new) session rate.
async function updateLiveTempo(feat, newestRanked, tSec) {
  const plan = liveTempoProbePlan(newestRanked, tracksMeta, liveTempo.rate, DEFAULT_CONFIG, liveTempo.anchorRate);
  const tops = new Map([[liveTempo.rate, plan.currentTop]]);
  const lightFeat = lightLiveFeat(feat);
  const replies = await Promise.all(
    pool
      .map((entry) => ({ entry, idxs: plan.idxs.filter((i) => entry.shardSet.has(i)) }))
      .filter((x) => x.idxs.length > 0)
      .map((x) =>
        sendWorkerReq(x.entry, { type: "TEMPO_PROBE_SHARD", feat: lightFeat, idxs: x.idxs, rates: plan.rates })
      )
  );
  for (const r of replies) {
    for (const p of r.tops) tops.set(p.rate, Math.max(tops.has(p.rate) ? tops.get(p.rate) : -Infinity, p.top));
  }
  return liveTempo.update(tSec, tops);
}

async function runMatchFinal(feat, onProgress) {
  if (!pool) {
    return matchFinal(feat, singleDb, DEFAULT_CONFIG, onProgress);
  }

  const n = tracksMeta.length;
  if (n === 0) return [];
  const notify = typeof onProgress === "function" ? onProgress : null;
  const allIdxs = Array.from({ length: n }, (_, i) => i);
  const preBatchSize = Math.max(8, Math.ceil(n / (pool.length * 2.5)));

  // Core-first Stage 1a: broadcast feature once and evaluate core [0.92, 1.0, 1.08] first.
  // If an unambiguous normal-tempo lock is found, wide-BPM scan is completely skipped (~0 ms cost!).
  if (notify) notify("全体照合中…", 20);
  let activeAnchorRates = null;
  let beginReplies = await Promise.all(
    pool.map((entry) => sendWorkerReq(entry, { type: "FINAL_BEGIN", feat, activeRates: null }))
  );
  let prescreened = beginReplies[0].prescreen === true;
  let circular = beginReplies[0].circular === true;

  let s1aReplies = await dispatchBatches(allIdxs, preBatchSize, (idxs) => ({
    type: "FINAL_STAGE1A_BATCH",
    idxs,
  }));
  let stateByIdx = new Array(n);
  for (const r of s1aReplies) {
    for (const s of r.states) stateByIdx[s.globalIdx] = s.state;
  }
  let coarseLists = s1aReplies.map((r) => r.coarseItems);

  if (shouldTriggerWideFromCore(coarseLists, n, DEFAULT_CONFIG)) {
    if (notify) notify("広域テンポ帯を探索中…", 28);
    const core = DEFAULT_CONFIG.anchorRates && DEFAULT_CONFIG.anchorRates.length >= 3
      ? DEFAULT_CONFIG.anchorRates
      : [0.92, 1.0, 1.08];
    const reuseCore = prescreened && !circular && feat.frames >= 600;
    const wideBeginReplies = await Promise.all(
      pool.map((entry) =>
        sendWorkerReq(entry, { type: "FINAL_WIDE_BEGIN", feat: null, skipRates: reuseCore ? core : null })
      )
    );
    const wideRates = wideBeginReplies[0].wideRates;
    const wideReplies = await dispatchBatches(allIdxs, preBatchSize, (idxs) => ({
      type: "FINAL_WIDE_BATCH",
      idxs,
    }));
    const unified = reuseCore
      ? mergeCoreAndWideResults(
          core,
          stateByIdx,
          wideRates,
          wideReplies.map((r) => r.results),
          n,
          penJointGlobal,
          penMcGlobal
        )
      : { wideRates, batchList: wideReplies.flatMap((r) => r.results) };
    const allowHybrid = !circular;
    const picked = selectFinalAnchorRatesFromWide(
      [unified.batchList],
      n,
      unified.wideRates,
      DEFAULT_CONFIG,
      allowHybrid,
      feat.frames
    );
    const sameAsCore =
      picked.length === core.length && picked.every((r, i) => Math.abs(r - core[i]) < 1e-4);
    if (!sameAsCore) {
      activeAnchorRates = picked;
      const synth = canReuseWideAsPrescreen(DEFAULT_CONFIG, feat.frames, activeAnchorRates)
        ? buildPrescreenFromWide(unified.wideRates, unified.batchList, activeAnchorRates, penJointGlobal, penMcGlobal)
        : null;
      if (synth) {
        beginReplies = await Promise.all(
          pool.map((entry) =>
            sendWorkerReq(entry, {
              type: "FINAL_BEGIN",
              feat: null,
              activeRates: activeAnchorRates,
              skipPrescreenPrep: true,
            })
          )
        );
        prescreened = beginReplies[0].prescreen === true;
        circular = beginReplies[0].circular === true;
        stateByIdx = synth.stateByIdx;
        coarseLists = [synth.coarseItems];
      } else {
        beginReplies = await Promise.all(
          pool.map((entry) =>
            sendWorkerReq(entry, { type: "FINAL_BEGIN", feat: null, activeRates: activeAnchorRates })
          )
        );
        prescreened = beginReplies[0].prescreen === true;
        circular = beginReplies[0].circular === true;
        s1aReplies = await dispatchBatches(allIdxs, preBatchSize, (idxs) => ({
          type: "FINAL_STAGE1A_BATCH",
          idxs,
        }));
        stateByIdx = new Array(n);
        for (const r of s1aReplies) {
          for (const s of r.states) stateByIdx[s.globalIdx] = s.state;
        }
        coarseLists = s1aReplies.map((r) => r.coarseItems);
      }
    }
  }

  let offsets = null;

  // Stage 1a Full pass for the prescreen's top candidates (dynamic batches of 3)
  const fullTargets = selectStage1FullTargets(coarseLists, n, prescreened, DEFAULT_CONFIG);
  if (fullTargets.length > 0) {
    const fullEntries = fullTargets.map((gIdx) => ({ globalIdx: gIdx, state: stateByIdx[gIdx] }));
    const fullReplies = await dispatchBatches(fullEntries, 3, (entries) => ({
      type: "FINAL_STAGE1A_FULL_BATCH",
      entries,
    }));
    for (const r of fullReplies) {
      for (const s of r.states) stateByIdx[s.globalIdx] = s.state;
    }
    const merged = mergeStage1aFull(coarseLists, fullReplies.map((r) => r.fullItems));
    coarseLists = merged.coarseItemLists;
    offsets = { offJ: merged.offJ, offM: merged.offM };
  }
  const refineTargets = selectStage1RefineTargets(coarseLists, n, DEFAULT_CONFIG, activeAnchorRates);

  // Stage 1 Pass 1b (top-K neighbor-rate refinement in dynamic batches of 2; unrefined tracks
  // are finalized directly on the coordinator when modulation is enabled, zero worker RPC!)
  if (notify) notify("上位候補のテンポ微調整中…", 42);
  const refineSet = new Set(refineTargets);
  const stage1ItemLists = [];
  if (refineTargets.length > 0) {
    const refEntries = refineTargets.map((gIdx) => ({ globalIdx: gIdx, state: stateByIdx[gIdx] }));
    const refReplies = await dispatchBatches(refEntries, 2, (entries) => ({
      type: "FINAL_STAGE1B_BATCH",
      entries,
      refineIdxs: entries.map((e) => e.globalIdx),
      offsets,
    }));
    for (const r of refReplies) stage1ItemLists.push(r.items);
  }
  const unrefItems = [];
  for (let i = 0; i < n; i++) {
    if (refineSet.has(i)) continue;
    unrefItems.push(
      finalizeUnrefinedStateItem(i, stateByIdx[i], circular, prescreened, offsets, penJointGlobal, penMcGlobal)
    );
  }
  if (unrefItems.length > 0) stage1ItemLists.push(unrefItems);

  const detailsByIdx = new Array(n);
  for (const list of stage1ItemLists) {
    for (const it of list) detailsByIdx[it.globalIdx] = it.details;
  }

  // Stage 1b multi-window cross-check (LPT-ordered: heavier full-res Top-K batches first, then pooled)
  const useMultiWin = shouldUseMultiWindow(feat, DEFAULT_CONFIG);
  let winResults = null;
  if (useMultiWin) {
    if (notify) notify("区間別クロスチェック中…", 58);
    const fullWinEntries = [];
    const bgWinEntries = [];
    for (let i = 0; i < n; i++) {
      const ent = { globalIdx: i, details: detailsByIdx[i] };
      if (detailsByIdx[i].full !== false) fullWinEntries.push(ent);
      else bgWinEntries.push(ent);
    }
    const winBatches = [];
    for (let i = 0; i < fullWinEntries.length; i += 4) winBatches.push(fullWinEntries.slice(i, i + 4));
    for (let i = 0; i < bgWinEntries.length; i += 16) winBatches.push(bgWinEntries.slice(i, i + 16));
    const winReplies = await dispatchBatches(winBatches, 1, (b) => ({
      type: "FINAL_WINDOWS_BATCH",
      entries: b[0],
    }));
    winResults = winReplies.map((r) => r.winRes);
  }

  const stage1Merged = mergeStage1AndSelectShortlist(
    tracksMeta,
    stage1ItemLists,
    winResults,
    useMultiWin,
    DEFAULT_CONFIG
  );

  // Stage 2 sparse multi-shift + de-modulated DTW (1-by-1 dynamic work-stealing: zero collisions!)
  let dtwItemLists = [];
  if (
    stage1Merged.shortlist.length > 0 &&
    (DEFAULT_CONFIG.fuseWDtw > 0 || DEFAULT_CONFIG.fuseWDtwContrast > 0)
  ) {
    if (notify) notify("上位候補を詳細DTW検証中…", 82);
    const dtwEntries = stage1Merged.shortlist.map((gIdx) => ({
      globalIdx: gIdx,
      details: detailsByIdx[gIdx],
    }));
    const dtwReplies = await dispatchBatches(dtwEntries, 1, (entries) => ({
      type: "FINAL_DTW_BATCH",
      entries,
    }));
    dtwItemLists = dtwReplies.map((r) => r.items);
  }

  const ranked = mergeFinalShards(tracksMeta, stage1Merged, dtwItemLists, useMultiWin, DEFAULT_CONFIG);
  if (notify) notify("転調を確認中…", 94);
  return attachKeyTracks(ranked, await runKeyTracks(keyTrackRequests(ranked, DEFAULT_CONFIG), true), DEFAULT_CONFIG);
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg || !msg.type) return;

  if (msg.type === "INIT") {
    try {
      terminatePool();
      singleDb = null;
      tracksMeta = null;

      const resp = await fetch(msg.fingerprintUrl);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading fingerprints`);
      const buf = await resp.arrayBuffer();

      const { header } = parseFingerprintsHeader(buf);
      tracksMeta = buildCanonicalTracksMeta(header);
      const { penJoint, penMc } = computeHubnessPenalties(tracksMeta, DEFAULT_CONFIG);
      penJointGlobal = penJoint;
      penMcGlobal = penMc;

      pool = await initShardPool(buf, tracksMeta, penJoint, penMc);
      if (!pool) {
        singleDb = parseFingerprints(buf);
      }

      self.postMessage({
        type: "READY",
        trackCount: tracksMeta.length,
        trackNames: tracksMeta.map((m) => m.name),
        targetSr: TARGET_SR,
        workers: pool ? pool.length : 1,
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
    sessionGen++;
    finalRequested = false;
    inputSr = msg.sampleRate || 48000;
    rollingMaxSec = Math.max(6, msg.rollingMaxSec || 120);
    partialWindowSec = msg.partialWindowSec > 0 ? msg.partialWindowSec : 0;
    extractor = new StreamingAudioExtractor(inputSr, rollingMaxSec);
    liveSmoother.reset();
    liveTempo.reset();
    liveCompletedWins.clear();
    isBusy = false;
    clearAllSessionCaches().catch(() => {});
    return;
  }

  // Live change of the partial window while monitoring (final always uses the whole session)
  if (msg.type === "SET_PARTIAL_WINDOW") {
    partialWindowSec = msg.partialWindowSec > 0 ? msg.partialWindowSec : 0;
    return;
  }

  if (msg.type === "AUDIO_CHUNK") {
    const pcm = msg.pcm;
    if (extractor && pcm && pcm.length > 0) {
      extractor.pushChunk(pcm);
    }
    return;
  }

  if (msg.type === "ANALYZE_PARTIAL") {
    // The side panel sends the next request only after a reply, so every early exit must answer.
    if (!tracksMeta || isBusy || finalRequested) {
      self.postMessage({ type: "PARTIAL_SKIPPED" });
      return;
    }
    const myGen = sessionGen;
    const curExt = extractor;
    const totalDurationSec = curExt ? curExt.totalDurationSec : 0.0;
    if (!curExt || totalDurationSec < 2.0) {
      self.postMessage({ type: "PARTIAL_SKIPPED" });
      return;
    }

    isBusy = true;
    const task = (async () => {
      try {
        const winSec = partialWindowSec;
        const analyzedSec =
          winSec > 0 ? Math.min(totalDurationSec, winSec) : Math.min(totalDurationSec, rollingMaxSec);
        const rms = curExt.getTailRms(winSec);
        if (rms < 0.0012) {
          if (myGen === sessionGen && !finalRequested) {
            self.postMessage({
              type: "PARTIAL_RESULT",
              silent: true,
              reason: "音声が検出されませんでした（タブが再生中か・ミュートされていないか確認してください）。",
              durationSec: analyzedSec,
              totalDurationSec,
              windowSec: winSec,
              inputSr,
              targetSr: TARGET_SR,
              top5: [],
              dspMs: 0,
              matchMs: 0,
            });
          }
          return;
        }

        const t0 = performance.now();
        const effWinSec =
          winSec > 0 && liveTempo.rate > 1.2 ? Math.min(20.0, winSec * liveTempo.rate) : winSec;
        const feat = curExt.extractFeatures(effWinSec);
        const dspMs = Math.round(performance.now() - t0);

        const t1 = performance.now();
        const ranked = await runMatchPartial(feat, totalDurationSec, curExt);
        let smoothed = liveSmoother.update(ranked, totalDurationSec);
        if (pool && liveWantsKeyTracks(feat.frames, DEFAULT_CONFIG)) {
          const reqs = keyTrackRequests(smoothed, DEFAULT_CONFIG, true);
          if (reqs.length > 0) {
            smoothed = attachKeyTracks(smoothed, await runKeyTracks(reqs, false), DEFAULT_CONFIG);
          }
        }
        const matchMs = Math.round(performance.now() - t1);

        if (myGen === sessionGen && !finalRequested) {
          const top5 = smoothed.slice(0, 5);
          self.postMessage({
            type: "PARTIAL_RESULT",
            silent: false,
            durationSec: feat.durationSec,
            totalDurationSec,
            windowSec: winSec,
            inputSr,
            targetSr: TARGET_SR,
            dspMs,
            matchMs,
            bpm: top5[0] && typeof top5[0].bpm === "number" ? top5[0].bpm : null,
            top5,
          });
        }
      } catch (err) {
        if (myGen === sessionGen && !finalRequested) {
          self.postMessage({
            type: "ERROR",
            message: `解析エラー: ${err instanceof Error ? err.message : String(err)}`,
          });
        }
      } finally {
        if (myGen === sessionGen) {
          isBusy = false;
        }
      }
    })();

    pendingPartialPromise = task;
    await task;
    if (pendingPartialPromise === task) pendingPartialPromise = null;
    return;
  }

  if (msg.type === "ANALYZE_FINAL") {
    if (!tracksMeta) return;
    finalRequested = true;
    const myGen = sessionGen;

    // Wait for any in-flight partial worker round-trip (~15ms) so child workers are never interleaved.
    if (pendingPartialPromise) {
      await pendingPartialPromise;
    }
    if (myGen !== sessionGen) return;

    const curExt = extractor;
    const totalDurationSec = curExt ? curExt.totalDurationSec : 0.0;
    if (!curExt || totalDurationSec < 1.2) {
      extractor = null;
      await clearAllSessionCaches();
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
      return;
    }

    isBusy = true;
    try {
      const analyzedSec = Math.min(totalDurationSec, rollingMaxSec);
      const rms = curExt.getTailRms(0);
      if (rms < 0.0012) {
        self.postMessage({
          type: "FINAL_RESULT",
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

      self.postMessage({
        type: "FINAL_PROGRESS",
        stage: "音声特徴を抽出中…",
        pct: 10,
      });

      const t0 = performance.now();
      const feat = curExt.extractFeatures(0);
      const dspMs = Math.round(performance.now() - t0);

      const t1 = performance.now();
      const onProgress = (stage, pct) => self.postMessage({ type: "FINAL_PROGRESS", stage, pct });
      const ranked = await runMatchFinal(feat, onProgress);
      const matchMs = Math.round(performance.now() - t1);

      const top5 = ranked.slice(0, 5);
      self.postMessage({
        type: "FINAL_RESULT",
        silent: false,
        durationSec: feat.durationSec,
        totalDurationSec,
        inputSr,
        targetSr: TARGET_SR,
        dspMs,
        matchMs,
        bpm: top5[0] && typeof top5[0].bpm === "number" ? top5[0].bpm : null,
        top5,
      });
    } catch (err) {
      self.postMessage({
        type: "ERROR",
        message: `解析エラー: ${err instanceof Error ? err.message : String(err)}`,
      });
    } finally {
      // Release streaming buffers & transient session FFT caches across all workers immediately.
      extractor = null;
      await clearAllSessionCaches();
      isBusy = false;
      finalRequested = false;
    }
  }
};
