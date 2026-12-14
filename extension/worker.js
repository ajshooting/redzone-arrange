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

import { StreamingAudioExtractor, TARGET_SR } from "./dsp.js";
import {
  DEFAULT_CONFIG,
  attachKeyTracks,
  clearSessionCaches,
  combineLiveSubWindows,
  computeHubnessPenalties,
  createLiveSmoother,
  createLiveTempo,
  keyTrackRequests,
  liveFusionConfig,
  liveTempoEnabled,
  liveTempoProbePlan,
  liveWantsKeyTracks,
  liveSubWindowRanges,
  matchFinal,
  matchPartialLive,
  mergeFinalShards,
  mergeLiveWindowWithDtw,
  mergeStage1AndSelectShortlist,
  mergeStage1aFull,
  parseFingerprints,
  parseFingerprintsHeader,
  selectLiveDtwShortlist,
  selectStage1FullTargets,
  selectStage1RefineTargets,
  shouldUseMultiWindow,
  sliceLiveWindow,
} from "./matcher.js";

let singleDb = null; // Used only when nested Worker pool is unavailable
let tracksMeta = null; // Lightweight metadata for all 52 tracks (coordinator copy, ~5 KB)
let pool = null; // Array<{ worker, shardSet, pending: Map<number, {resolve, reject}> }>
let nextReqId = 1;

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
  if (singleDb) clearSessionCaches(singleDb);
  if (pool) {
    await Promise.all(pool.map((entry) => sendWorkerReq(entry, { type: "CLEAR_SESSION" }).catch(() => {})));
  }
}

async function runMatchPartial(feat, tSec) {
  if (!pool) {
    return matchPartialLive(feat, singleDb, DEFAULT_CONFIG, liveTempo, tSec);
  }
  const tracking = liveTempoEnabled(DEFAULT_CONFIG);
  // Long live windows are judged as ~10 s sub-windows (see liveSubWindowRanges in matcher.js).
  const ranges = liveSubWindowRanges(feat.frames, DEFAULT_CONFIG, feat.startFrame || 0);
  const fuseCfg = liveFusionConfig(DEFAULT_CONFIG, Boolean(ranges));
  const lightFeat = lightLiveFeat(feat);
  const scoreAt = async (rate) => {
    const replies = await Promise.all(
      pool.map((entry) => sendWorkerReq(entry, { type: "PARTIAL_LIVE_SHARD", feat: lightFeat, rate, ranges }))
    );
    const nWin = ranges ? ranges.length : 1;
    const s1States = new Array(nWin);
    const shortlistsPerWin = new Array(nWin);
    let anyShortlist = false;
    for (let w = 0; w < nWin; w++) {
      const s1 = selectLiveDtwShortlist(
        tracksMeta,
        replies.map((r) => r.itemsPerWindow[w]),
        fuseCfg
      );
      s1States[w] = s1;
      shortlistsPerWin[w] = s1.shortlist;
      if (s1.shortlist.length > 0) anyShortlist = true;
    }
    let dtwReplies = null;
    if (anyShortlist && lightFeat.dtwChroma) {
      dtwReplies = await Promise.all(
        pool.map((entry) =>
          sendWorkerReq(entry, { type: "PARTIAL_LIVE_DTW_SHARD", shortlistsPerWin, ranges })
        )
      );
    }
    const lists = new Array(nWin);
    for (let w = 0; w < nWin; w++) {
      lists[w] = mergeLiveWindowWithDtw(
        tracksMeta,
        s1States[w],
        dtwReplies ? dtwReplies.map((r) => r.dtwPerWindow[w]) : null,
        fuseCfg
      );
    }
    return { newest: lists[0], ranked: ranges ? combineLiveSubWindows(lists) : lists[0] };
  };
  const rate = tracking ? liveTempo.rate : null;
  let res = await scoreAt(rate);
  const topConf = res.newest[0]?.confidence ?? 0;
  if (tracking && liveTempo.shouldProbe(tSec, topConf)) {
    const newestFeat = ranges ? sliceLiveWindow(feat, ranges[0][0], ranges[0][1]) : feat;
    // A tempo switch re-scores this update right away at the new rate.
    if ((await updateLiveTempo(newestFeat, res.newest, tSec)) !== rate) res = await scoreAt(liveTempo.rate);
  }
  if (liveWantsKeyTracks(feat.frames, DEFAULT_CONFIG)) {
    // Key changes across the whole window (between loops) for the top songs.
    return attachKeyTracks(res.ranked, await runKeyTracks(keyTrackRequests(res.ranked, DEFAULT_CONFIG, true), false), DEFAULT_CONFIG);
  }
  return res.ranked;
}

// Whole-recording key tracks of the requested songs, computed in the workers that hold them
// (on the feature of the last FINAL_STAGE1A when `final`, else of the last live update).
async function runKeyTracks(requests, final) {
  if (requests.length === 0) return [];
  const replies = await Promise.all(
    pool
      .map((entry) => ({ entry, mine: requests.filter((r) => entry.shardSet.has(r.globalIdx)) }))
      .filter((x) => x.mine.length > 0)
      .map((x) => sendWorkerReq(x.entry, { type: "KEY_TRACK_SHARD", requests: x.mine, final }))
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
  const plan = liveTempoProbePlan(newestRanked, tracksMeta, liveTempo.rate, DEFAULT_CONFIG);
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

  // Stage 1 Pass 1a (all tracks across shard workers; child workers retain `feat` for later rounds)
  if (notify) notify("全体照合中…", 20);
  const s1aReplies = await Promise.all(
    pool.map((entry) => sendWorkerReq(entry, { type: "FINAL_STAGE1A", feat }))
  );
  let coarseLists = s1aReplies.map((r) => r.coarseItems);
  let offsets = null;
  // Full-block pass for the prescreen's top songs (see stage1PrescreenTopK in matcher.js)
  const fullTargets = selectStage1FullTargets(coarseLists, n, s1aReplies.some((r) => r.prescreen), DEFAULT_CONFIG);
  if (fullTargets.length > 0) {
    const fullReplies = await Promise.all(
      pool.map((entry) =>
        sendWorkerReq(entry, {
          type: "FINAL_STAGE1A_FULL",
          targetGlobalIdxs: fullTargets.filter((idx) => entry.shardSet.has(idx)),
        })
      )
    );
    const merged = mergeStage1aFull(coarseLists, fullReplies.map((r) => r.fullItems));
    coarseLists = merged.coarseItemLists;
    offsets = { offJ: merged.offJ, offM: merged.offM };
  }
  const refineTargets = selectStage1RefineTargets(coarseLists, n, DEFAULT_CONFIG);

  // Stage 1 Pass 1b (top-24 neighbor-rate refinement & state finalization across shard workers)
  if (notify) notify("上位候補のテンポ微調整中…", 42);
  const s1bReplies = await Promise.all(
    pool.map((entry) => {
      const localTargets = refineTargets.filter((idx) => entry.shardSet.has(idx));
      return sendWorkerReq(entry, { type: "FINAL_STAGE1B", targetGlobalIdxs: localTargets, offsets });
    })
  );

  // Stage 1b multi-window cross-check (only when clip is long enough)
  const useMultiWin = shouldUseMultiWindow(feat, DEFAULT_CONFIG);
  let winResults = null;
  if (useMultiWin) {
    if (notify) notify("区間別クロスチェック中…", 58);
    const winReplies = await Promise.all(
      pool.map((entry) => sendWorkerReq(entry, { type: "FINAL_WINDOWS" }))
    );
    winResults = winReplies.map((r) => r.winRes);
  }

  const stage1Merged = mergeStage1AndSelectShortlist(
    tracksMeta,
    s1bReplies.map((r) => r.items),
    winResults,
    useMultiWin,
    DEFAULT_CONFIG
  );

  // Stage 2 sparse multi-shift + de-modulated DTW on top-K shortlist
  let dtwItemLists = [];
  if (
    stage1Merged.shortlist.length > 0 &&
    (DEFAULT_CONFIG.fuseWDtw > 0 || DEFAULT_CONFIG.fuseWDtwContrast > 0)
  ) {
    if (notify) notify("上位候補を詳細DTW検証中…", 82);
    const dtwPromises = [];
    for (const entry of pool) {
      const localShortlist = stage1Merged.shortlist.filter((idx) => entry.shardSet.has(idx));
      if (localShortlist.length > 0) {
        dtwPromises.push(
          sendWorkerReq(entry, { type: "FINAL_STAGE2_DTW", shortlistGlobalIdxs: localShortlist })
        );
      }
    }
    const dtwReplies = await Promise.all(dtwPromises);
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
      tracksMeta = header.tracks.map((m) => ({
        name: m.name,
        filename: m.filename,
        frames: m.frames,
        arpOverlap: typeof m.arpOverlap === "number" ? m.arpOverlap : 0.0,
      }));
      const { penJoint, penMc } = computeHubnessPenalties(tracksMeta, DEFAULT_CONFIG);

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
    isBusy = false;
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
        const feat = curExt.extractFeatures(winSec);
        const dspMs = Math.round(performance.now() - t0);

        const t1 = performance.now();
        const ranked = await runMatchPartial(feat, totalDurationSec);
        const matchMs = Math.round(performance.now() - t1);

        if (myGen === sessionGen && !finalRequested) {
          const smoothed = liveSmoother.update(ranked, totalDurationSec);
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
            top5: smoothed.slice(0, 5),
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

      self.postMessage({
        type: "FINAL_RESULT",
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
      // Release streaming buffers & transient session FFT caches across all workers immediately.
      extractor = null;
      await clearAllSessionCaches();
      isBusy = false;
      finalRequested = false;
    }
  }
};
