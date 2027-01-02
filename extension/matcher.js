/**
 * Pure JavaScript port of the Improved v4.4 RED ZONE matcher (fast & modulation-resilient).
 *
 * Mirrors redzone_arrange/improved.py with mathematically equivalent high-throughput Pure JS optimizations:
 *   - Compact RZFP v1 uint8 binary fingerprint loader (489 KB, 52 tracks, arpOverlap metadata)
 *   - 2D-FFT cross-correlation: 2-for-1 real temporal FFT + unrolled 12-point PFA pitch DFT/IDFT
 *     (cuts per-bin shift-correlation work ~10x with frequency-major cache locality)
 *   - Overlap-Save fixed-size (N=512) block correlation for long audio (30s..120s), eliminating
 *     giant 2048/4096-point per-track block FFTs while remaining mathematically bit-equivalent
 *   - Session-scoped track 2D-FFT cache (zero idle RAM overhead, instant repeat partial/window ticks)
 *   - Coarse-to-fine tempo search (3 anchor + 2 neighbor rates) & per-query audio FFT cache
 *   - Exact All-Lag Block-Viterbi DP with sequential-memory bestPrev scan & scratch buffer reuse
 *   - Sparse-dot, branch-free, zero-copy-shift 3-row rolling Stage 2 DTW (exploiting 75-88% sparsity)
 *   - One-sided pure-MIDI hubness & length calibration + similarity-gated UI confidence
 */

import {
  POOLED_FPS,
  fftPfaFromPreGathered,
  fftRadix2,
  fftRadix2NoBitRev,
  fftSmooth,
  filterTopKChroma,
  getPfaPlan,
  getTwiddles,
  localContrastChroma,
  nextPow2,
  nextSmoothFft,
  normalizeFramewise,
} from "./dsp.js";

export const ALL_SHIFTS = [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5];
export const REF_BPM = 165.0;

export const DEFAULT_CONFIG = Object.freeze({
  wAll: 0.35,
  wMel: 0.30,
  wContrast: 0.35,
  segmentRobustWeight: 0.35,
  nSegments: 4,
  enableModulation: true,
  modulationPenalty: 0.09,
  modulationDisplayMinGain: 0.035,
  modulationDisplayMinEmit: 0.32,
  viterbiBlockFrames: 32,
  viterbiMinBlocks: 3,
  viterbiMaxBlocks: 7,
  hubnessArpWeight: 0.80,
  hubnessArpCap: 0.08,
  hubnessArpScale: 0.06,
  hubnessLengthWeight: 0.02,
  shifts: ALL_SHIFTS,
  rates: [0.88, 0.92, 0.96, 1.0, 1.04, 1.08, 1.12],
  anchorRates: [0.92, 1.0, 1.08],
  rateStep: 0.04,
  // Wide BPM tolerance (REF_BPM = 165.0; audioBpm = REF_BPM / rate):
  //   minRate=0.67 (~246 BPM fast limit) .. maxRate=3.00 (55 BPM ~1/3x ultra-slow)
  minRate: 0.67,
  maxRate: 3.00,
  wideTempoEnabled: true,
  // Geometric ~1.08x grid (~+-4% max error) spanning 56..243 BPM, containing core [0.92, 1.0, 1.08]
  wideAnchorRates: [
    0.68, 0.73, 0.79, 0.86, 0.92,
    1.00,
    1.08, 1.17, 1.26, 1.36, 1.47, 1.59, 1.71, 1.85, 2.00, 2.16, 2.33, 2.52, 2.72, 2.94,
  ],
  wideMinStretchedFrames: 96,
  wideCorePriorZ: 0.75,
  wideMinTriggerZ: 3.8,
  wideGreyMinZ: 3.35,
  wideGreyMinExcess: 0.062,
  wideCoreSkipZ: 4.8,
  wideCoreSkipExcess: 0.11,
  wideDualCoreMarginZ: 2.0,
  wideMinExcess: 0.085,
  // Live wide tempo discovery (fires only when not confidently locked -> minimal cost on normal songs)
  liveWideTempoEnabled: true,
  liveWideTriggerConf: 26,
  liveWideEverySec: 4.0,
  liveWideMinFrames: 120,
  liveWideMinStretchedFrames: 84,
  liveWideMinZ: 5.2,
  liveWideMarginZ: 1.5,
  // Fine BPM estimation via parabolic interpolation around the winning rate
  bpmRefineTopK: 5,
  bpmPrior165: 0.0035,
  liveBpmRefineEnabled: true,
  liveBpmRefineEverySec: 1.5,
  stage1RefineTopK: 18,
  // Final Stage 1a runs in two passes: every song with a 2x time-pooled 2-block single-cue
  // prescreen (keeps the true song within top ~14 even at +-8% tempo and enables Overlap-Save
  // on long recordings), then the full modulation-aware block count for the top
  // stage1PrescreenTopK songs at anchor rates within stage1FullRateMargin of their prescreen peak.
  stage1PrescreenBlocks: 2,
  stage1PrescreenTopK: 36,
  stage1FullRateMargin: 0.018,
  // Live matching scores every song at ONE tempo shared by the whole session (tracked across
  // updates by createLiveTempo) instead of letting each song pick its own best tempo: per-song
  // tempo freedom mostly let wrong songs match by chance. partialRates is the untracked default.
  partialRates: [1.0],
  liveTempoRates: [0.94, 0.97, 1.0, 1.03, 1.06],
  liveTempoProbeK: 10,
  liveTempoLockedK: 3,
  liveTempoLockedConf: 70,
  liveTempoProbeEverySec: 2.0,
  liveTempoLockedProbeEverySec: 3.0,
  liveTempoTauSec: 4.0,
  liveTempoPrior: 0.015,
  // Live (partial) matching aligns each window against two back-to-back copies of the template
  // so windows straddling the loop seam (template end -> start) still match in one piece.
  partialLoopTemplates: true,
  // Final matching also uses looped templates when the whole recording is shorter than one
  // ~11.6 s 8-bar template loop so early-stopped recordings straddling a loop seam still match.
  finalCircularMaxSec: 12.2,
  // Up to 7 Viterbi blocks (~1.5 s each) per live window so key changes inside it are tracked.
  partialMaxBlocks: 7,
  // Live windows longer than one template loop (~11.6 s) — including the full 120 s "whole"
  // session — are judged as overlapping anchored ~10 s circular sub-windows (each song keeps
  // its best one), so older finalized sub-windows stay cached at O(1) cost and retain Banded DTW.
  liveSubWindowSec: 10.0,
  liveSubWindowHopSec: 5.0,
  liveSubWindowMaxSec: 125.0,
  // Live ranking smoothing across successive updates (see createLiveSmoother).
  liveSmoothing: true,
  liveEvidenceJointWeight: 0.9,
  liveBeliefBeta: 4.0,
  liveBetaStepExponent: 0.3,
  liveSwitchTauSec: 2.5,
  liveSnrGateLow: 2.4,
  liveSnrGateHigh: 4.0,
  // Below the low gate a window carries almost no evidence, so the ranking holds the last
  // confidently matched song through breaks, intros and speech instead of drifting.
  liveSnrMinGain: 0.005,
  liveSnrMaxGain: 1.6,
  // Live Stage 1.5 fast banded circular DTW reranking on Stage 1 Top-K shortlist (~2ms 1-thread / ~0.4ms 6-worker)
  liveDtwTopK: 15,
  liveDtwBand: 14,
  liveFuseWDtw: 0.15,
  liveFuseWDtwContrast: 0.20,
  // Long windows judged as ~10 s sub-windows (each song keeps its best one) do better with a
  // lighter contrast-DTW share: the per-song minimum over sub-windows amplifies its noise.
  liveSubWindowDtwTopK: 10,
  liveSubWindowFuseWDtwContrast: 0.10,
  liveOutsideDtwPenalty: 1.5,
  windowRates: [0.9, 0.95, 1.0, 1.05, 1.1],
  windowSec: 6.0,
  windowHopSec: 3.0,
  maxWindows: 8,
  windowRrfK: 12,
  stage2TopK: 14,
  stage2ShiftRadius: 0,
  fuseWJoint: 0.28,
  fuseWMelCon: 0.14,
  fuseWWindow: 0.18,
  fuseWPeakWindow: 0.14,
  fuseWDtw: 0.16,
  fuseWDtwContrast: 0.10,
  outsideStage2Penalty: 1.5,
  // Whole-recording key track (fullKeyTrack) for the top songs of "whole" results, so key
  // changes between loops show up in shiftPath instead of only those inside one loop.
  keyTrackTopK: 5,
  keyTrackBlockFrames: 30,
  keyTrackKeyPenalty: 0.6,
  keyTrackSyncPenalty: 0.4,
  keyTrackDriftPenalty: 0.04,
  keyTrackNullEmit: 0.4,
  keyTrackNullPenalty: 0.3,
  keyTrackMinRunBlocks: 2,
  keyTrackMinSec: 4.0,
  keyTrackLiveMinConfidence: 15,
});

const SQRT3_2 = 0.86602540378443864676; // sqrt(3) / 2 for 3-point DFT inside 12-point PFA
const OS_NFFT = 512;
const OS_MAX_BL_SHORT = 40; // covers 49/52 normal-length tracks up to rate=1.12 (step=472 -> 2 chunks up to 44s)
const OS_STEP_SHORT = OS_NFFT - OS_MAX_BL_SHORT;
const OS_MAX_BL = 80; // covers all 52 tracks up to rate=1.12 (max block len = 80)
const OS_STEP = OS_NFFT - OS_MAX_BL; // 432 exact output lags per Overlap-Save chunk

// --- Reusable scratch buffers (eliminates GC churn inside hot correlation, Viterbi & DTW loops) ---
const fftScratchCache = new Map();

function getFftScratch(nFft) {
  let s = fftScratchCache.get(nFft);
  if (s) return s;
  const nFreq = (nFft >> 1) + 1;
  const plan = getPfaPlan(nFft);
  const tw = plan ? null : getTwiddles(nFft);
  s = {
    plan,
    tw,
    rowRe: new Float64Array(nFft),
    rowIm: new Float64Array(nFft),
    // Temporary pitch-major [12 * nFreq] used during 2-for-1 FFT before 12-pt pitch DFT
    tmpPitchRe: new Float32Array(12 * nFreq),
    tmpPitchIm: new Float32Array(12 * nFreq),
    // Shift-major half-spectra [12 * nFreq] populated by 12-pt pitch IDFT
    allShiftRe: new Float32Array(12 * nFreq),
    allShiftIm: new Float32Array(12 * nFreq),
    mcShiftRe: new Float32Array(12 * nFreq),
    mcShiftIm: new Float32Array(12 * nFreq),
    // Fallback single-shift half-spectra for non-12 custom shift sets
    aRe: new Float64Array(nFreq),
    aIm: new Float64Array(nFreq),
    mRe: new Float64Array(nFreq),
    mIm: new Float64Array(nFreq),
    // Packed 2-for-1 IFFT buffer
    zRe: new Float64Array(nFft),
    zIm: new Float64Array(nFft),
    // Single reusable track-block 2D half-spectrum (~74 KB for N=512; avoids 100+ MB per-block cache)
    shortBlk: {
      s0: 0,
      bl: 0,
      all: { re: new Float32Array(nFreq * 12), im: new Float32Array(nFreq * 12) },
      mel: { re: new Float32Array(nFreq * 12), im: new Float32Array(nFreq * 12) },
      con: { re: new Float32Array(nFreq * 12), im: new Float32Array(nFreq * 12) },
    },
  };
  fftScratchCache.set(nFft, s);
  return s;
}

const corrOutScratch = {
  cap: 0,
  eJoint: new Float32Array(0),
  eMc: new Float32Array(0),
  allAccCap: 0,
  allAcc: new Float64Array(0),
};

function ensureCorrScratch(totalSize, allAccSize) {
  if (totalSize > corrOutScratch.cap) {
    corrOutScratch.cap = totalSize;
    corrOutScratch.eJoint = new Float32Array(totalSize);
    corrOutScratch.eMc = new Float32Array(totalSize);
  }
  if (allAccSize > corrOutScratch.allAccCap) {
    corrOutScratch.allAccCap = allAccSize;
    corrOutScratch.allAcc = new Float64Array(allAccSize);
  }
  return corrOutScratch;
}

const viterbiScratch = {
  strideCap: 0,
  dp: new Float64Array(0),
  nextDp: new Float64Array(0),
  lagCap: 0,
  bestPrevVal: new Float64Array(0),
  // Small single-lag backtrack buffers (size nBlocks * nShifts, e.g. 7 * 12 = 84)
  miniDp: new Float64Array(16),
  miniNext: new Float64Array(16),
  miniBackCap: 0,
  miniBack: new Int8Array(0),
};

function ensureViterbiScratch(strideQ, nBlocks, nShifts, nValid, needBack) {
  if (strideQ > viterbiScratch.strideCap) {
    viterbiScratch.strideCap = strideQ;
    viterbiScratch.dp = new Float64Array(strideQ);
    viterbiScratch.nextDp = new Float64Array(strideQ);
  }
  if (nValid > viterbiScratch.lagCap) {
    viterbiScratch.lagCap = nValid;
    viterbiScratch.bestPrevVal = new Float64Array(nValid);
  }
  if (needBack) {
    if (nShifts > viterbiScratch.miniDp.length) {
      viterbiScratch.miniDp = new Float64Array(nShifts);
      viterbiScratch.miniNext = new Float64Array(nShifts);
    }
    const need = nBlocks * nShifts;
    if (need > viterbiScratch.miniBackCap) {
      viterbiScratch.miniBackCap = need;
      viterbiScratch.miniBack = new Int8Array(need);
    }
  }
  return viterbiScratch;
}

const dtwScratch = {
  cap: 0,
  dPrev2: new Float64Array(0),
  dPrev1: new Float64Array(0),
  dCurr: new Float64Array(0),
  sPrev2: new Int32Array(0),
  sPrev1: new Int32Array(0),
  sCurr: new Int32Array(0),
};

function ensureDtwScratch(M) {
  if (M > dtwScratch.cap) {
    dtwScratch.cap = M;
    dtwScratch.dPrev2 = new Float64Array(M);
    dtwScratch.dPrev1 = new Float64Array(M);
    dtwScratch.dCurr = new Float64Array(M);
    dtwScratch.sPrev2 = new Int32Array(M);
    dtwScratch.sPrev1 = new Int32Array(M);
    dtwScratch.sCurr = new Int32Array(M);
  }
  return dtwScratch;
}

/**
 * Decode UTF-8 bytes without requiring browser TextDecoder (works in jsc too).
 */
function decodeUtf8(bytes) {
  if (typeof TextDecoder !== "undefined") {
    return new TextDecoder("utf-8").decode(bytes);
  }
  let out = "";
  let i = 0;
  while (i < bytes.length) {
    const c = bytes[i++];
    if (c < 0x80) {
      out += String.fromCharCode(c);
    } else if (c < 0xe0) {
      out += String.fromCharCode(((c & 0x1f) << 6) | (bytes[i++] & 0x3f));
    } else if (c < 0xf0) {
      out += String.fromCharCode(
        ((c & 0x0f) << 12) | ((bytes[i++] & 0x3f) << 6) | (bytes[i++] & 0x3f)
      );
    } else {
      const cp =
        ((c & 0x07) << 18) |
        ((bytes[i++] & 0x3f) << 12) |
        ((bytes[i++] & 0x3f) << 6) |
        (bytes[i++] & 0x3f);
      const adj = cp - 0x10000;
      out += String.fromCharCode(0xd800 + (adj >> 10), 0xdc00 + (adj & 0x3ff));
    }
  }
  return out;
}

/**
 * Release transient session-scoped track FFT caches (called after ANALYZE_FINAL
 * so idle memory stays minimal while live partial/final passes reuse FFTs).
 */
export function clearSessionCaches(db) {
  if (!db || !db.tracks) return;
  if (db._liveCompletedWins) db._liveCompletedWins.clear();
  for (let i = 0; i < db.tracks.length; i++) {
    const tr = db.tracks[i];
    for (const st of tr.stretchCache.values()) {
      if (st.fullFft2dCache) st.fullFft2dCache.clear();
      if (st.circFft2dCache) st.circFft2dCache.clear();
      if (st.liveUnitCache) st.liveUnitCache.clear();
      if (st.livePairCache) st.livePairCache.clear();
      if (st.liveWinCache) st.liveWinCache.clear();
      if (st.liveDtwCache) st.liveDtwCache.clear();
      if (st.liveKeyCache) st.liveKeyCache.clear();
    }
    if (tr._pooled2) {
      for (const st of tr._pooled2.stretchCache.values()) {
        if (st.fullFft2dCache) st.fullFft2dCache.clear();
        if (st.circFft2dCache) st.circFft2dCache.clear();
      }
    }
    if (tr.loopedTrack) {
      for (const st of tr.loopedTrack.stretchCache.values()) {
        if (st.fullFft2dCache) st.fullFft2dCache.clear();
      }
    }
  }
}

/**
 * Parse only the RZFP v1 header metadata (track names, lengths, arpOverlap) without decoding payload Float32s.
 */
export function parseFingerprintsHeader(buffer) {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  if (
    bytes.length < 12 ||
    bytes[0] !== 0x52 || // R
    bytes[1] !== 0x5a || // Z
    bytes[2] !== 0x46 || // F
    bytes[3] !== 0x50 // P
  ) {
    throw new Error("Invalid RZFP fingerprint binary header");
  }
  const version = view.getUint32(4, true);
  const headerLen = view.getUint32(8, true);
  if (version !== 1) {
    throw new Error(`Unsupported RZFP version: ${version}`);
  }
  const headerJson = decodeUtf8(bytes.subarray(12, 12 + headerLen));
  const header = JSON.parse(headerJson);
  return { header, payloadStart: 12 + headerLen };
}

/**
 * Infer a template's original reference BPM from RZFP header metadata (`meta.bpm` when present,
 * otherwise estimated from its 8-bar / 16-bar frame length for full backward compatibility).
 */
export function inferTrackBaseBpm(meta, pooledFps = POOLED_FPS) {
  if (meta && typeof meta.bpm === "number" && Number.isFinite(meta.bpm) && meta.bpm > 10.0) {
    return meta.bpm;
  }
  const f = meta ? meta.frames : 0;
  // +0.5 accounts for floor() truncation during MIDI extraction & 2x pooling (exact on all 168 templates)
  if (f >= 190 && f <= 360) {
    const est = (32.0 * 60.0 * pooledFps) / (f + 0.5);
    return Math.abs(est - REF_BPM) <= 1.0 ? REF_BPM : Math.round(est);
  }
  if (f >= 400 && f <= 600) {
    const est = (64.0 * 60.0 * pooledFps) / (f + 0.5);
    return Math.abs(est - REF_BPM) <= 1.0 ? REF_BPM : Math.round(est);
  }
  return REF_BPM;
}

/**
 * Canonical frame count after normalizing a template's reference tempo to `REF_BPM` (165.0 BPM).
 * Leaves standard 165 BPM templates bit-identical while aligning non-165 templates (e.g.
 * MELANCHOLIC 140 BPM, GRAY 180 BPM) onto the exact same audio BPM axis.
 */
export function canonicalTrackFrames(meta, pooledFps = POOLED_FPS) {
  const baseBpm = inferTrackBaseBpm(meta, pooledFps);
  if (Math.abs(baseBpm - REF_BPM) <= 0.5) return meta.frames;
  return Math.max(8, Math.round(meta.frames * (baseBpm / REF_BPM)));
}

/** Build coordinator track metadata matching the canonicalized tracks decoded by `parseTrackAt`. */
export function buildCanonicalTracksMeta(header) {
  const fps = header.pooledFps || POOLED_FPS;
  return header.tracks.map((m) => ({
    name: m.name,
    filename: m.filename,
    frames: canonicalTrackFrames(m, fps),
    origFrames: m.frames,
    baseBpm: REF_BPM,
    origBpm: inferTrackBaseBpm(m, fps),
    arpOverlap: typeof m.arpOverlap === "number" ? m.arpOverlap : 0.0,
  }));
}

/** Convert canonical template stretch rate (`REF_BPM / audioBpm`) to rounded BPM (0.1 BPM precision). */
export function rateToBpm(rate) {
  if (!Number.isFinite(rate) || rate <= 0.0) return null;
  return Math.round((REF_BPM / rate) * 10) / 10;
}

/**
 * Decode a single track at `globalIdx` from an RZFP v1 Uint8Array buffer using a parsed header.
 * Used both by `parseFingerprints` and by child workers lazily decoding dynamic work-stealing batches.
 */
export function parseTrackAt(bytes, header, payloadStart, globalIdx) {
  const inv255 = 1.0 / 255.0;
  const meta = header.tracks[globalIdx];
  const rawFrames = meta.frames;
  const cueSize = 12 * rawFrames;
  const base = payloadStart + meta.offset;

  const weightedRaw = new Float32Array(cueSize);
  const melodyRaw = new Float32Array(cueSize);
  const contrastRaw = new Float32Array(cueSize);

  for (let i = 0; i < cueSize; i++) {
    weightedRaw[i] = bytes[base + i] * inv255;
    melodyRaw[i] = bytes[base + cueSize + i] * inv255;
    contrastRaw[i] = bytes[base + 2 * cueSize + i] * inv255;
  }

  let weighted = normalizeFramewise(weightedRaw, rawFrames);
  let melody = normalizeFramewise(melodyRaw, rawFrames);
  let contrast = normalizeFramewise(contrastRaw, rawFrames);
  let frames = rawFrames;

  const origBpm = inferTrackBaseBpm(meta, header.pooledFps || POOLED_FPS);
  if (Math.abs(origBpm - REF_BPM) > 0.5) {
    const normRate = origBpm / REF_BPM;
    const sw = stretch2d(weighted, rawFrames, normRate);
    const sm = stretch2d(melody, rawFrames, normRate);
    const sc = stretch2d(contrast, rawFrames, normRate);
    weighted = sw.data;
    melody = sm.data;
    contrast = sc.data;
    frames = sw.frames;
  }

  return {
    globalIdx,
    name: meta.name,
    filename: meta.filename,
    frames,
    baseBpm: REF_BPM,
    origBpm,
    arpOverlap: typeof meta.arpOverlap === "number" ? meta.arpOverlap : 0.0,
    weighted,
    melody,
    contrast,
    stretchCache: new Map(),
    dtwWeightedFM: null,
    dtwWeightedSparse: null,
    dtwContrastFM: null,
    dtwContrastSparse: null,
  };
}

/**
 * Parse RZFP v1 binary fingerprint ArrayBuffer into in-memory Float32 tracks.
 * When `shardIndices` (array of global track indices) is supplied, decodes ONLY those tracks
 * (cutting per-worker memory proportionally to shard size) and attaches `globalIdx` to each track.
 *
 * @param {ArrayBuffer} buffer
 * @param {number[]|null} [shardIndices]
 */
export function parseFingerprints(buffer, shardIndices = null) {
  const bytes = new Uint8Array(buffer);
  const { header, payloadStart } = parseFingerprintsHeader(buffer);
  const indices = shardIndices || Array.from({ length: header.tracks.length }, (_, i) => i);
  const tracks = indices.map((globalIdx) => parseTrackAt(bytes, header, payloadStart, globalIdx));
  return { header, tracks };
}

/**
 * Linearly time-stretch a pitch-major chroma [12 * nOld] by factor `rate`.
 */
function stretch2d(chroma, nOld, rate) {
  const nNew = Math.max(8, Math.round(nOld * rate));
  if (nNew === nOld) {
    return { data: chroma, frames: nOld };
  }
  const out = new Float32Array(12 * nNew);
  const scale = (nOld - 1) / Math.max(nNew - 1, 1);

  for (let p = 0; p < 12; p++) {
    const srcBase = p * nOld;
    const dstBase = p * nNew;
    for (let t = 0; t < nNew; t++) {
      const pos = t * scale;
      const i0 = Math.floor(pos);
      const i1 = i0 + 1 < nOld ? i0 + 1 : nOld - 1;
      const frac = pos - i0;
      out[dstBase + t] = chroma[srcBase + i0] * (1.0 - frac) + chroma[srcBase + i1] * frac;
    }
  }
  return { data: normalizeFramewise(out, nNew), frames: nNew };
}

function getStretchedTrack(track, rate) {
  const key = Math.round(rate * 1000);
  let cached = track.stretchCache.get(key);
  if (cached) return cached;

  const w = stretch2d(track.weighted, track.frames, rate);
  const m = stretch2d(track.melody, track.frames, rate);
  const c = stretch2d(track.contrast, track.frames, rate);
  cached = {
    weighted: w.data,
    melody: m.data,
    contrast: c.data,
    frames: w.frames,
    fullFft2dCache: new Map(),
    circFft2dCache: new Map(),
    liveUnitCache: new Map(),
    livePairCache: new Map(),
    liveWinCache: new Map(),
    liveDtwCache: new Map(),
  };
  track.stretchCache.set(key, cached);
  return cached;
}

function pool2Chroma(src, F) {
  const nF = F >> 1;
  const out = new Float32Array(12 * nF);
  for (let p = 0; p < 12; p++) {
    const sb = p * F;
    const db0 = p * nF;
    for (let t = 0; t < nF; t++) {
      out[db0 + t] = 0.5 * (src[sb + (t << 1)] + src[sb + (t << 1) + 1]);
    }
  }
  return normalizeFramewise(out, nF);
}

function getPooledTrack(track) {
  if (track._pooled2) return track._pooled2;
  const nF = track.frames >> 1;
  track._pooled2 = {
    globalIdx: track.globalIdx,
    name: track.name,
    filename: track.filename,
    frames: nF,
    weighted: pool2Chroma(track.weighted, track.frames),
    melody: pool2Chroma(track.melody, track.frames),
    contrast: pool2Chroma(track.contrast, track.frames),
    stretchCache: new Map(),
  };
  return track._pooled2;
}

/**
 * Anti-aliased box-average resampling of pitch-major chroma [12 * nOld] -> [12 * nNew].
 * Prevents aliasing when downsampling arbitrary-BPM audio directly onto the 2x pooled (~10.77 fps)
 * canonical template grid for wide-BPM tempo discovery & Stage 1a prescreening.
 */
function resampleBoxChroma(src, nOld, nNew) {
  nNew = Math.max(8, nNew | 0);
  if (nNew === nOld) return src;
  if (nNew > nOld) return stretch2d(src, nOld, nNew / Math.max(nOld, 1)).data;
  const out = new Float32Array(12 * nNew);
  const ratio = nOld / nNew;
  for (let p = 0; p < 12; p++) {
    const sb = p * nOld;
    const db0 = p * nNew;
    for (let t = 0; t < nNew; t++) {
      const f0 = t * ratio;
      const f1 = (t + 1) * ratio;
      const i0 = Math.floor(f0);
      const i1 = Math.min(nOld - 1, Math.floor(f1));
      if (i0 === i1) {
        out[db0 + t] = src[sb + i0];
      } else {
        let sum = src[sb + i0] * (i0 + 1 - f0);
        for (let k = i0 + 1; k < i1; k++) sum += src[sb + k];
        const tail = f1 - i1;
        if (tail > 0) sum += src[sb + i1] * tail;
        out[db0 + t] = sum / ratio;
      }
    }
  }
  return normalizeFramewise(out, nNew);
}

function pool2AudioFeat(audioFeat) {
  const nF = audioFeat.frames >> 1;
  return {
    allCorr: pool2Chroma(audioFeat.allCorr, audioFeat.frames),
    melodyCorr: pool2Chroma(audioFeat.melodyCorr, audioFeat.frames),
    melodyContrast: pool2Chroma(audioFeat.melodyContrast, audioFeat.frames),
    dtwChroma: audioFeat.dtwChroma,
    frames: nF,
    durationSec: audioFeat.durationSec,
  };
}

/**
 * Two back-to-back copies of a template (lazily built, cached on the track).
 *
 * Each fingerprint is one loop of its song, while arrangements repeat that loop, so a
 * short live window often spans the seam from the template's end back to its start.
 * A non-circular correlation can only align such a window halfway; aligning against the
 * doubled template lets it match in one piece. Per-frame normalization is preserved.
 */
function getLoopedTrack(track) {
  if (track.loopedTrack) return track.loopedTrack;
  const F = track.frames;
  const nF = 2 * F;
  const tile = (src) => {
    const out = new Float32Array(12 * nF);
    for (let p = 0; p < 12; p++) {
      const row = src.subarray(p * F, (p + 1) * F);
      out.set(row, p * nF);
      out.set(row, p * nF + F);
    }
    return out;
  };
  track.loopedTrack = {
    globalIdx: track.globalIdx,
    name: track.name,
    filename: track.filename,
    frames: nF,
    weighted: tile(track.weighted),
    melody: tile(track.melody),
    contrast: tile(track.contrast),
    stretchCache: new Map(),
  };
  return track.loopedTrack;
}

function partialTrack(track, cfg, audioFrames) {
  const loop =
    cfg.partialLoopTemplates &&
    audioFrames <= Math.round((cfg.liveSubWindowMaxSec ?? Infinity) * POOLED_FPS);
  return loop ? getLoopedTrack(track) : track;
}

/**
 * Compute 2D half-spectrum:
 *   1. 2-for-1 real temporal FFT (bins 0..nFft/2) across all 12 pitch classes
 *   2. Prime-Factor (3x4) 12-point forward pitch DFT per frequency bin k
 *
 * Stored frequency-major `[k * 12 + u]` as compact Float32 arrays so each bin's
 * 12 pitch-frequency components fit inside 48 contiguous bytes (single L1 cache line).
 */
function fftPitchRows2DHalfInto(chroma, totalFrames, nFft, startFrame, len, re, im) {
  const half = nFft >> 1;
  const nFreq = half + 1;
  const { rowRe, rowIm, tmpPitchRe, tmpPitchIm } = getFftScratch(nFft);

  for (let pair = 0; pair < 6; pair++) {
    const p0 = pair * 2;
    const p1 = p0 + 1;
    rowRe.fill(0);
    rowIm.fill(0);
    const off0 = p0 * totalFrames + startFrame;
    const off1 = p1 * totalFrames + startFrame;
    for (let t = 0; t < len; t++) {
      rowRe[t] = chroma[off0 + t];
      rowIm[t] = chroma[off1 + t];
    }
    fftSmooth(rowRe, rowIm, false);

    const dst0 = p0 * nFreq;
    const dst1 = p1 * nFreq;
    // k = 0 (DC)
    tmpPitchRe[dst0] = rowRe[0];
    tmpPitchIm[dst0] = 0.0;
    tmpPitchRe[dst1] = rowIm[0];
    tmpPitchIm[dst1] = 0.0;
    for (let k = 1; k <= half; k++) {
      const kNeg = nFft - k;
      const rk = rowRe[k];
      const ik = rowIm[k];
      const rn = rowRe[kNeg];
      const ineg = rowIm[kNeg];
      tmpPitchRe[dst0 + k] = 0.5 * (rk + rn);
      tmpPitchIm[dst0 + k] = 0.5 * (ik - ineg);
      tmpPitchRe[dst1 + k] = 0.5 * (ik + ineg);
      tmpPitchIm[dst1 + k] = 0.5 * (rn - rk);
    }
  }

  // Apply 12-point PFA (3x4) forward DFT along pitch axis at each frequency bin k,
  // outputting frequency-major [k * 12 + u].
  const nf1 = nFreq;
  const nf2 = nFreq * 2;
  const nf3 = nFreq * 3;
  const nf4 = nFreq * 4;
  const nf5 = nFreq * 5;
  const nf6 = nFreq * 6;
  const nf7 = nFreq * 7;
  const nf8 = nFreq * 8;
  const nf9 = nFreq * 9;
  const nf10 = nFreq * 10;
  const nf11 = nFreq * 11;

  for (let k = 0; k <= half; k++) {
    // 4 x 3-point forward DFTs along n1 = 0,1,2 for n2 = 0,1,2,3
    // n2=0: p=[0,4,8]
    const x0r = tmpPitchRe[k], x0i = tmpPitchIm[k];
    const x4r = tmpPitchRe[nf4 + k], x4i = tmpPitchIm[nf4 + k];
    const x8r = tmpPitchRe[nf8 + k], x8i = tmpPitchIm[nf8 + k];
    let t1r = x4r + x8r, t1i = x4i + x8i, t2r = x4r - x8r, t2i = x4i - x8i;
    const a00r = x0r + t1r, a00i = x0i + t1i;
    let mr = x0r - 0.5 * t1r, mi = x0i - 0.5 * t1i;
    const a10r = mr + SQRT3_2 * t2i, a10i = mi - SQRT3_2 * t2r;
    const a20r = mr - SQRT3_2 * t2i, a20i = mi + SQRT3_2 * t2r;

    // n2=1: p=[3,7,11]
    const x3r = tmpPitchRe[nf3 + k], x3i = tmpPitchIm[nf3 + k];
    const x7r = tmpPitchRe[nf7 + k], x7i = tmpPitchIm[nf7 + k];
    const x11r = tmpPitchRe[nf11 + k], x11i = tmpPitchIm[nf11 + k];
    t1r = x7r + x11r; t1i = x7i + x11i; t2r = x7r - x11r; t2i = x7i - x11i;
    const a01r = x3r + t1r, a01i = x3i + t1i;
    mr = x3r - 0.5 * t1r; mi = x3i - 0.5 * t1i;
    const a11r = mr + SQRT3_2 * t2i, a11i = mi - SQRT3_2 * t2r;
    const a21r = mr - SQRT3_2 * t2i, a21i = mi + SQRT3_2 * t2r;

    // n2=2: p=[6,10,2]
    const x6r = tmpPitchRe[nf6 + k], x6i = tmpPitchIm[nf6 + k];
    const x10r = tmpPitchRe[nf10 + k], x10i = tmpPitchIm[nf10 + k];
    const x2r = tmpPitchRe[nf2 + k], x2i = tmpPitchIm[nf2 + k];
    t1r = x10r + x2r; t1i = x10i + x2i; t2r = x10r - x2r; t2i = x10i - x2i;
    const a02r = x6r + t1r, a02i = x6i + t1i;
    mr = x6r - 0.5 * t1r; mi = x6i - 0.5 * t1i;
    const a12r = mr + SQRT3_2 * t2i, a12i = mi - SQRT3_2 * t2r;
    const a22r = mr - SQRT3_2 * t2i, a22i = mi + SQRT3_2 * t2r;

    // n2=3: p=[9,1,5]
    const x9r = tmpPitchRe[nf9 + k], x9i = tmpPitchIm[nf9 + k];
    const x1r = tmpPitchRe[nf1 + k], x1i = tmpPitchIm[nf1 + k];
    const x5r = tmpPitchRe[nf5 + k], x5i = tmpPitchIm[nf5 + k];
    t1r = x1r + x5r; t1i = x1i + x5i; t2r = x1r - x5r; t2i = x1i - x5i;
    const a03r = x9r + t1r, a03i = x9i + t1i;
    mr = x9r - 0.5 * t1r; mi = x9i - 0.5 * t1i;
    const a13r = mr + SQRT3_2 * t2i, a13i = mi - SQRT3_2 * t2r;
    const a23r = mr - SQRT3_2 * t2i, a23i = mi + SQRT3_2 * t2r;

    // 3 x 4-point forward DFTs along n2 -> u = (4*k1 + 9*k2) mod 12
    const o = k * 12;
    // k1=0 -> u=[0, 9, 6, 3]
    let p0r = a00r + a02r, p0i = a00i + a02i, p1r = a00r - a02r, p1i = a00i - a02i;
    let q0r = a01r + a03r, q0i = a01i + a03i, q1r = a01r - a03r, q1i = a01i - a03i;
    re[o] = p0r + q0r; im[o] = p0i + q0i;
    re[o + 6] = p0r - q0r; im[o + 6] = p0i - q0i;
    re[o + 9] = p1r + q1i; im[o + 9] = p1i - q1r;
    re[o + 3] = p1r - q1i; im[o + 3] = p1i + q1r;

    // k1=1 -> u=[4, 1, 10, 7]
    p0r = a10r + a12r; p0i = a10i + a12i; p1r = a10r - a12r; p1i = a10i - a12i;
    q0r = a11r + a13r; q0i = a11i + a13i; q1r = a11r - a13r; q1i = a11i - a13i;
    re[o + 4] = p0r + q0r; im[o + 4] = p0i + q0i;
    re[o + 10] = p0r - q0r; im[o + 10] = p0i - q0i;
    re[o + 1] = p1r + q1i; im[o + 1] = p1i - q1r;
    re[o + 7] = p1r - q1i; im[o + 7] = p1i + q1r;

    // k1=2 -> u=[8, 5, 2, 11]
    p0r = a20r + a22r; p0i = a20i + a22i; p1r = a20r - a22r; p1i = a20i - a22i;
    q0r = a21r + a23r; q0i = a21i + a23i; q1r = a21r - a23r; q1i = a21i - a23i;
    re[o + 8] = p0r + q0r; im[o + 8] = p0i + q0i;
    re[o + 2] = p0r - q0r; im[o + 2] = p0i - q0i;
    re[o + 5] = p1r + q1i; im[o + 5] = p1i - q1r;
    re[o + 11] = p1r - q1i; im[o + 11] = p1i + q1r;
  }

  return { re, im };
}

function fftPitchRows2DHalf(chroma, totalFrames, nFft, startFrame = 0, len = totalFrames) {
  const nFreq = (nFft >> 1) + 1;
  const re = new Float32Array(nFreq * 12);
  const im = new Float32Array(nFreq * 12);
  return fftPitchRows2DHalfInto(chroma, totalFrames, nFft, startFrame, len, re, im);
}

/**
 * Fallback 1D half-spectrum FFT (pitch-major [p * nFreq + k]) used only if caller supplies custom <12 shifts.
 */
function fftPitchRowsHalf1D(chroma, totalFrames, nFft, startFrame = 0, len = totalFrames) {
  const half = nFft >> 1;
  const nFreq = half + 1;
  const re = new Float32Array(12 * nFreq);
  const im = new Float32Array(12 * nFreq);
  const { rowRe, rowIm } = getFftScratch(nFft);
  const mask = nFft - 1;

  for (let pair = 0; pair < 6; pair++) {
    const p0 = pair * 2;
    const p1 = p0 + 1;
    rowRe.fill(0);
    rowIm.fill(0);
    const off0 = p0 * totalFrames + startFrame;
    const off1 = p1 * totalFrames + startFrame;
    for (let t = 0; t < len; t++) {
      rowRe[t] = chroma[off0 + t];
      rowIm[t] = chroma[off1 + t];
    }
    fftRadix2(rowRe, rowIm, false);

    const dst0 = p0 * nFreq;
    const dst1 = p1 * nFreq;
    for (let k = 0; k <= half; k++) {
      const kNeg = (nFft - k) & mask;
      const rk = rowRe[k];
      const ik = rowIm[k];
      const rn = rowRe[kNeg];
      const ineg = rowIm[kNeg];
      re[dst0 + k] = 0.5 * (rk + rn);
      im[dst0 + k] = 0.5 * (ik - ineg);
      re[dst1 + k] = 0.5 * (ik + ineg);
      im[dst1 + k] = 0.5 * (rn - rk);
    }
  }
  return { re, im };
}

function makeBlockEdges(shortLen, nBlocks) {
  const edges = new Int32Array(nBlocks + 1);
  for (let i = 0; i <= nBlocks; i++) {
    edges[i] = Math.floor((i * shortLen) / nBlocks);
  }
  edges[nBlocks] = shortLen;
  return edges;
}

function chooseBlockCount(shortLen, cfg, maxBlocksOverride = null) {
  if (!cfg.enableModulation || shortLen < 18) return 1;
  const maxB = maxBlocksOverride !== null ? maxBlocksOverride : cfg.viterbiMaxBlocks;
  const maxFeasible = Math.max(1, Math.floor(shortLen / 6));
  const target = Math.round(shortLen / Math.max(cfg.viterbiBlockFrames, 1));
  return Math.max(
    Math.min(cfg.viterbiMinBlocks, maxFeasible),
    Math.min(maxB, maxFeasible, target)
  );
}

/**
 * Retrieve or compute cached 2D half-spectrum full-audio or per-block audio FFTs.
 */
function getCachedAudioFft2D(audioFeat, nFft, nBlocks, isLong, cache) {
  const key = isLong ? nFft * 64 : nFft * 64 + nBlocks;
  let hit = cache.get(key);
  if (hit) return hit;

  const ta = audioFeat.frames;
  if (isLong) {
    hit = {
      all: fftPitchRows2DHalf(audioFeat.allCorr, ta, nFft, 0, ta),
      mel: fftPitchRows2DHalf(audioFeat.melodyCorr, ta, nFft, 0, ta),
      con: fftPitchRows2DHalf(audioFeat.melodyContrast, ta, nFft, 0, ta),
    };
  } else {
    const edges = makeBlockEdges(ta, nBlocks);
    const blocks = new Array(nBlocks);
    for (let q = 0; q < nBlocks; q++) {
      const s0 = edges[q];
      const bl = edges[q + 1] - s0;
      blocks[q] = {
        s0,
        bl,
        all: fftPitchRows2DHalf(audioFeat.allCorr, ta, nFft, s0, bl),
        mel: fftPitchRows2DHalf(audioFeat.melodyCorr, ta, nFft, s0, bl),
        con: fftPitchRows2DHalf(audioFeat.melodyContrast, ta, nFft, s0, bl),
      };
    }
    hit = { edges, blocks };
  }
  cache.set(key, hit);
  return hit;
}

/**
 * Retrieve or compute Overlap-Save fixed-size (N=512) audio chunk 2D-FFTs,
 * shared across all 52 tracks & tempo rates for long audio (ta > 512).
 * Uses `step=472` for 49/52 normal tracks (maxBl <= 40) and `step=432` for the 3 long tracks.
 */
function getCachedAudioOverlapSaveChunks(audioFeat, cache, step = OS_STEP, nFft = OS_NFFT) {
  const key = -(nFft * 1024 + step); // dedicated Overlap-Save cache slot per (nFft, step)
  let chunks = cache.get(key);
  if (chunks) return chunks;

  const ta = audioFeat.frames;
  const nChunks = Math.ceil(ta / step);
  chunks = new Array(nChunks);
  for (let c = 0; c < nChunks; c++) {
    const start = c * step;
    const len = Math.min(nFft, ta - start);
    chunks[c] = {
      start,
      len,
      all: fftPitchRows2DHalf(audioFeat.allCorr, ta, nFft, start, len),
      mel: fftPitchRows2DHalf(audioFeat.melodyCorr, ta, nFft, start, len),
      con: fftPitchRows2DHalf(audioFeat.melodyContrast, ta, nFft, start, len),
    };
  }
  cache.set(key, chunks);
  return chunks;
}

/**
 * Compute 2D half-spectrum of a single-loop template wrapped circularly by `wrapPad` frames
 * (`len = F + wrapPad`), cached on `st` by `(nFft, wrapPad)`.
 * Allows exact circular block cross-correlation of any block of length `bl <= wrapPad + 1`
 * at smooth FFT sizes (e.g. N=288/320 instead of N=512/1024 for doubled 2-loop templates).
 */
function getTrackCircularFft2D(st, wrapPad, nFft, wmN = 0, wcN = 0) {
  const prescaled = wmN !== 0 || wcN !== 0;
  const key = prescaled
    ? `${nFft}:${wrapPad}:${Math.round(wmN * 1e4)}:${Math.round(wcN * 1e4)}`
    : nFft * 4096 + wrapPad;
  let hit = st.circFft2dCache.get(key);
  if (hit) return hit;

  const tm = st.frames;
  const wrapLen = tm + wrapPad;
  const wrapCue = (src) => {
    const out = new Float32Array(12 * wrapLen);
    for (let p = 0; p < 12; p++) {
      const sOff = p * tm;
      const dOff = p * wrapLen;
      out.set(src.subarray(sOff, sOff + tm), dOff);
      // Wrap head frames (supports wrapPad > tm cleanly if ever needed)
      let rem = wrapPad;
      let dst = dOff + tm;
      while (rem > 0) {
        const take = rem < tm ? rem : tm;
        out.set(src.subarray(sOff, sOff + take), dst);
        dst += take;
        rem -= take;
      }
    }
    return out;
  };
  const wWrap = wrapCue(st.weighted);
  const mWrap = wrapCue(st.melody);
  const cWrap = wrapCue(st.contrast);
  const all = fftPitchRows2DHalf(wWrap, wrapLen, nFft, 0, wrapLen);
  const mel = fftPitchRows2DHalf(mWrap, wrapLen, nFft, 0, wrapLen);
  const con = fftPitchRows2DHalf(cWrap, wrapLen, nFft, 0, wrapLen);
  if (prescaled) {
    const len = mel.re.length;
    for (let i = 0; i < len; i++) {
      mel.re[i] *= wmN;
      mel.im[i] *= wmN;
      con.re[i] *= wcN;
      con.im[i] *= wcN;
    }
  }
  hit = { all, mel, con, prescaled };
  st.circFft2dCache.set(key, hit);
  return hit;
}

/**
 * Retrieve or compute session-cached full-track 2D half-spectrum FFT.
 */
function getTrackFullFft2D(st, nFft, wmN = 0, wcN = 0) {
  const prescaled = wmN !== 0 || wcN !== 0;
  const key = prescaled
    ? `${nFft}:${Math.round(wmN * 1e4)}:${Math.round(wcN * 1e4)}`
    : nFft;
  let hit = st.fullFft2dCache.get(key);
  if (hit) return hit;
  const tm = st.frames;
  const all = fftPitchRows2DHalf(st.weighted, tm, nFft, 0, tm);
  const mel = fftPitchRows2DHalf(st.melody, tm, nFft, 0, tm);
  const con = fftPitchRows2DHalf(st.contrast, tm, nFft, 0, tm);
  if (prescaled) {
    const len = mel.re.length;
    for (let i = 0; i < len; i++) {
      mel.re[i] *= wmN;
      mel.im[i] *= wmN;
      con.re[i] *= wcN;
      con.im[i] *= wcN;
    }
  }
  hit = { all, mel, con, prescaled };
  st.fullFft2dCache.set(key, hit);
  return hit;
}

/**
 * Compute one track block's 2D half-spectrum in-place into the reusable 74 KB scratch block
 * (eliminates 100+ MB per-block persistent cache & per-call allocations).
 */
function fillTrackBlock2D(st, nFft, s0, bl, dstBlk) {
  const tm = st.frames;
  dstBlk.s0 = s0;
  dstBlk.bl = bl;
  fftPitchRows2DHalfInto(st.weighted, tm, nFft, s0, bl, dstBlk.all.re, dstBlk.all.im);
  fftPitchRows2DHalfInto(st.melody, tm, nFft, s0, bl, dstBlk.mel.re, dstBlk.mel.im);
  fftPitchRows2DHalfInto(st.contrast, tm, nFft, s0, bl, dstBlk.con.re, dstBlk.con.im);
  return dstBlk;
}

/**
 * Unrolled 12-point PFA (3x4) inverse pitch DFT for a single cue (`all`),
 * keeping live registers small enough to avoid CPU register spilling.
 */
function correlateSingleCue2d(laRe, laIm, saRe, saIm, half, nFreq, outRe, outIm) {
  const nf1 = nFreq;
  const nf2 = nFreq * 2;
  const nf3 = nFreq * 3;
  const nf4 = nFreq * 4;
  const nf5 = nFreq * 5;
  const nf6 = nFreq * 6;
  const nf7 = nFreq * 7;
  const nf8 = nFreq * 8;
  const nf9 = nFreq * 9;
  const nf10 = nFreq * 10;
  const nf11 = nFreq * 11;

  for (let k = 0; k <= half; k++) {
    const o = k * 12;

    // [0, 4, 8]
    let lr = laRe[o], li = laIm[o], sr = saRe[o], si = saIm[o];
    const x0r = lr * sr + li * si, x0i = li * sr - lr * si;
    lr = laRe[o + 4]; li = laIm[o + 4]; sr = saRe[o + 4]; si = saIm[o + 4];
    const x4r = lr * sr + li * si, x4i = li * sr - lr * si;
    lr = laRe[o + 8]; li = laIm[o + 8]; sr = saRe[o + 8]; si = saIm[o + 8];
    const x8r = lr * sr + li * si, x8i = li * sr - lr * si;
    let t1r = x4r + x8r, t1i = x4i + x8i, t2r = x4r - x8r, t2i = x4i - x8i;
    const a00r = x0r + t1r, a00i = x0i + t1i;
    let mr = x0r - 0.5 * t1r, mi = x0i - 0.5 * t1i;
    const a10r = mr - SQRT3_2 * t2i, a10i = mi + SQRT3_2 * t2r;
    const a20r = mr + SQRT3_2 * t2i, a20i = mi - SQRT3_2 * t2r;

    // [3, 7, 11]
    lr = laRe[o + 3]; li = laIm[o + 3]; sr = saRe[o + 3]; si = saIm[o + 3];
    const x3r = lr * sr + li * si, x3i = li * sr - lr * si;
    lr = laRe[o + 7]; li = laIm[o + 7]; sr = saRe[o + 7]; si = saIm[o + 7];
    const x7r = lr * sr + li * si, x7i = li * sr - lr * si;
    lr = laRe[o + 11]; li = laIm[o + 11]; sr = saRe[o + 11]; si = saIm[o + 11];
    const x11r = lr * sr + li * si, x11i = li * sr - lr * si;
    t1r = x7r + x11r; t1i = x7i + x11i; t2r = x7r - x11r; t2i = x7i - x11i;
    const a01r = x3r + t1r, a01i = x3i + t1i;
    mr = x3r - 0.5 * t1r; mi = x3i - 0.5 * t1i;
    const a11r = mr - SQRT3_2 * t2i, a11i = mi + SQRT3_2 * t2r;
    const a21r = mr + SQRT3_2 * t2i, a21i = mi - SQRT3_2 * t2r;

    // [6, 10, 2]
    lr = laRe[o + 6]; li = laIm[o + 6]; sr = saRe[o + 6]; si = saIm[o + 6];
    const x6r = lr * sr + li * si, x6i = li * sr - lr * si;
    lr = laRe[o + 10]; li = laIm[o + 10]; sr = saRe[o + 10]; si = saIm[o + 10];
    const x10r = lr * sr + li * si, x10i = li * sr - lr * si;
    lr = laRe[o + 2]; li = laIm[o + 2]; sr = saRe[o + 2]; si = saIm[o + 2];
    const x2r = lr * sr + li * si, x2i = li * sr - lr * si;
    t1r = x10r + x2r; t1i = x10i + x2i; t2r = x10r - x2r; t2i = x10i - x2i;
    const a02r = x6r + t1r, a02i = x6i + t1i;
    mr = x6r - 0.5 * t1r; mi = x6i - 0.5 * t1i;
    const a12r = mr - SQRT3_2 * t2i, a12i = mi + SQRT3_2 * t2r;
    const a22r = mr + SQRT3_2 * t2i, a22i = mi - SQRT3_2 * t2r;

    // [9, 1, 5]
    lr = laRe[o + 9]; li = laIm[o + 9]; sr = saRe[o + 9]; si = saIm[o + 9];
    const x9r = lr * sr + li * si, x9i = li * sr - lr * si;
    lr = laRe[o + 1]; li = laIm[o + 1]; sr = saRe[o + 1]; si = saIm[o + 1];
    const x1r = lr * sr + li * si, x1i = li * sr - lr * si;
    lr = laRe[o + 5]; li = laIm[o + 5]; sr = saRe[o + 5]; si = saIm[o + 5];
    const x5r = lr * sr + li * si, x5i = li * sr - lr * si;
    t1r = x1r + x5r; t1i = x1i + x5i; t2r = x1r - x5r; t2i = x1i - x5i;
    const a03r = x9r + t1r, a03i = x9i + t1i;
    mr = x9r - 0.5 * t1r; mi = x9i - 0.5 * t1i;
    const a13r = mr - SQRT3_2 * t2i, a13i = mi + SQRT3_2 * t2r;
    const a23r = mr + SQRT3_2 * t2i, a23i = mi - SQRT3_2 * t2r;

    // 3 x 4-point inverse DFTs (+i * q1) -> r = (4*k1 + 9*k2) mod 12
    let p0r = a00r + a02r, p0i = a00i + a02i, p1r = a00r - a02r, p1i = a00i - a02i;
    let q0r = a01r + a03r, q0i = a01i + a03i, q1r = a01r - a03r, q1i = a01i - a03i;
    outRe[k] = p0r + q0r; outIm[k] = p0i + q0i;
    outRe[nf6 + k] = p0r - q0r; outIm[nf6 + k] = p0i - q0i;
    outRe[nf9 + k] = p1r - q1i; outIm[nf9 + k] = p1i + q1r;
    outRe[nf3 + k] = p1r + q1i; outIm[nf3 + k] = p1i - q1r;

    p0r = a10r + a12r; p0i = a10i + a12i; p1r = a10r - a12r; p1i = a10i - a12i;
    q0r = a11r + a13r; q0i = a11i + a13i; q1r = a11r - a13r; q1i = a11i - a13i;
    outRe[nf4 + k] = p0r + q0r; outIm[nf4 + k] = p0i + q0i;
    outRe[nf10 + k] = p0r - q0r; outIm[nf10 + k] = p0i - q0i;
    outRe[nf1 + k] = p1r - q1i; outIm[nf1 + k] = p1i + q1r;
    outRe[nf7 + k] = p1r + q1i; outIm[nf7 + k] = p1i - q1r;

    p0r = a20r + a22r; p0i = a20i + a22i; p1r = a20r - a22r; p1i = a20i - a22i;
    q0r = a21r + a23r; q0i = a21i + a23i; q1r = a21r - a23r; q1i = a21i - a23i;
    outRe[nf8 + k] = p0r + q0r; outIm[nf8 + k] = p0i + q0i;
    outRe[nf2 + k] = p0r - q0r; outIm[nf2 + k] = p0i - q0i;
    outRe[nf5 + k] = p1r - q1i; outIm[nf5 + k] = p1i + q1r;
    outRe[nf11 + k] = p1r + q1i; outIm[nf11 + k] = p1i - q1r;
  }
}

/**
 * Unrolled 12-point PFA (3x4) inverse pitch DFT for blended `wmN * mel + wcN * con`.
 * Separated from `all` so register pressure and active write streams stay cut in half.
 */
function correlateBlendedCue2d(lmRe, lmIm, lcRe, lcIm, smRe, smIm, scRe, scIm, half, nFreq, wmN, wcN, outRe, outIm) {
  const nf1 = nFreq;
  const nf2 = nFreq * 2;
  const nf3 = nFreq * 3;
  const nf4 = nFreq * 4;
  const nf5 = nFreq * 5;
  const nf6 = nFreq * 6;
  const nf7 = nFreq * 7;
  const nf8 = nFreq * 8;
  const nf9 = nFreq * 9;
  const nf10 = nFreq * 10;
  const nf11 = nFreq * 11;

  for (let k = 0; k <= half; k++) {
    const o = k * 12;

    // [0, 4, 8]
    const x0r = wmN * (lmRe[o] * smRe[o] + lmIm[o] * smIm[o]) + wcN * (lcRe[o] * scRe[o] + lcIm[o] * scIm[o]);
    const x0i = wmN * (lmIm[o] * smRe[o] - lmRe[o] * smIm[o]) + wcN * (lcIm[o] * scRe[o] - lcRe[o] * scIm[o]);
    const x4r = wmN * (lmRe[o + 4] * smRe[o + 4] + lmIm[o + 4] * smIm[o + 4]) + wcN * (lcRe[o + 4] * scRe[o + 4] + lcIm[o + 4] * scIm[o + 4]);
    const x4i = wmN * (lmIm[o + 4] * smRe[o + 4] - lmRe[o + 4] * smIm[o + 4]) + wcN * (lcIm[o + 4] * scRe[o + 4] - lcRe[o + 4] * scIm[o + 4]);
    const x8r = wmN * (lmRe[o + 8] * smRe[o + 8] + lmIm[o + 8] * smIm[o + 8]) + wcN * (lcRe[o + 8] * scRe[o + 8] + lcIm[o + 8] * scIm[o + 8]);
    const x8i = wmN * (lmIm[o + 8] * smRe[o + 8] - lmRe[o + 8] * smIm[o + 8]) + wcN * (lcIm[o + 8] * scRe[o + 8] - lcRe[o + 8] * scIm[o + 8]);
    let t1r = x4r + x8r, t1i = x4i + x8i, t2r = x4r - x8r, t2i = x4i - x8i;
    const a00r = x0r + t1r, a00i = x0i + t1i;
    let mr = x0r - 0.5 * t1r, mi = x0i - 0.5 * t1i;
    const a10r = mr - SQRT3_2 * t2i, a10i = mi + SQRT3_2 * t2r;
    const a20r = mr + SQRT3_2 * t2i, a20i = mi - SQRT3_2 * t2r;

    // [3, 7, 11]
    const x3r = wmN * (lmRe[o + 3] * smRe[o + 3] + lmIm[o + 3] * smIm[o + 3]) + wcN * (lcRe[o + 3] * scRe[o + 3] + lcIm[o + 3] * scIm[o + 3]);
    const x3i = wmN * (lmIm[o + 3] * smRe[o + 3] - lmRe[o + 3] * smIm[o + 3]) + wcN * (lcIm[o + 3] * scRe[o + 3] - lcRe[o + 3] * scIm[o + 3]);
    const x7r = wmN * (lmRe[o + 7] * smRe[o + 7] + lmIm[o + 7] * smIm[o + 7]) + wcN * (lcRe[o + 7] * scRe[o + 7] + lcIm[o + 7] * scIm[o + 7]);
    const x7i = wmN * (lmIm[o + 7] * smRe[o + 7] - lmRe[o + 7] * smIm[o + 7]) + wcN * (lcIm[o + 7] * scRe[o + 7] - lcRe[o + 7] * scIm[o + 7]);
    const x11r = wmN * (lmRe[o + 11] * smRe[o + 11] + lmIm[o + 11] * smIm[o + 11]) + wcN * (lcRe[o + 11] * scRe[o + 11] + lcIm[o + 11] * scIm[o + 11]);
    const x11i = wmN * (lmIm[o + 11] * smRe[o + 11] - lmRe[o + 11] * smIm[o + 11]) + wcN * (lcIm[o + 11] * scRe[o + 11] - lcRe[o + 11] * scIm[o + 11]);
    t1r = x7r + x11r; t1i = x7i + x11i; t2r = x7r - x11r; t2i = x7i - x11i;
    const a01r = x3r + t1r, a01i = x3i + t1i;
    mr = x3r - 0.5 * t1r; mi = x3i - 0.5 * t1i;
    const a11r = mr - SQRT3_2 * t2i, a11i = mi + SQRT3_2 * t2r;
    const a21r = mr + SQRT3_2 * t2i, a21i = mi - SQRT3_2 * t2r;

    // [6, 10, 2]
    const x6r = wmN * (lmRe[o + 6] * smRe[o + 6] + lmIm[o + 6] * smIm[o + 6]) + wcN * (lcRe[o + 6] * scRe[o + 6] + lcIm[o + 6] * scIm[o + 6]);
    const x6i = wmN * (lmIm[o + 6] * smRe[o + 6] - lmRe[o + 6] * smIm[o + 6]) + wcN * (lcIm[o + 6] * scRe[o + 6] - lcRe[o + 6] * scIm[o + 6]);
    const x10r = wmN * (lmRe[o + 10] * smRe[o + 10] + lmIm[o + 10] * smIm[o + 10]) + wcN * (lcRe[o + 10] * scRe[o + 10] + lcIm[o + 10] * scIm[o + 10]);
    const x10i = wmN * (lmIm[o + 10] * smRe[o + 10] - lmRe[o + 10] * smIm[o + 10]) + wcN * (lcIm[o + 10] * scRe[o + 10] - lcRe[o + 10] * scIm[o + 10]);
    const x2r = wmN * (lmRe[o + 2] * smRe[o + 2] + lmIm[o + 2] * smIm[o + 2]) + wcN * (lcRe[o + 2] * scRe[o + 2] + lcIm[o + 2] * scIm[o + 2]);
    const x2i = wmN * (lmIm[o + 2] * smRe[o + 2] - lmRe[o + 2] * smIm[o + 2]) + wcN * (lcIm[o + 2] * scRe[o + 2] - lcRe[o + 2] * scIm[o + 2]);
    t1r = x10r + x2r; t1i = x10i + x2i; t2r = x10r - x2r; t2i = x10i - x2i;
    const a02r = x6r + t1r, a02i = x6i + t1i;
    mr = x6r - 0.5 * t1r; mi = x6i - 0.5 * t1i;
    const a12r = mr - SQRT3_2 * t2i, a12i = mi + SQRT3_2 * t2r;
    const a22r = mr + SQRT3_2 * t2i, a22i = mi - SQRT3_2 * t2r;

    // [9, 1, 5]
    const x9r = wmN * (lmRe[o + 9] * smRe[o + 9] + lmIm[o + 9] * smIm[o + 9]) + wcN * (lcRe[o + 9] * scRe[o + 9] + lcIm[o + 9] * scIm[o + 9]);
    const x9i = wmN * (lmIm[o + 9] * smRe[o + 9] - lmRe[o + 9] * smIm[o + 9]) + wcN * (lcIm[o + 9] * scRe[o + 9] - lcRe[o + 9] * scIm[o + 9]);
    const x1r = wmN * (lmRe[o + 1] * smRe[o + 1] + lmIm[o + 1] * smIm[o + 1]) + wcN * (lcRe[o + 1] * scRe[o + 1] + lcIm[o + 1] * scIm[o + 1]);
    const x1i = wmN * (lmIm[o + 1] * smRe[o + 1] - lmRe[o + 1] * smIm[o + 1]) + wcN * (lcIm[o + 1] * scRe[o + 1] - lcRe[o + 1] * scIm[o + 1]);
    const x5r = wmN * (lmRe[o + 5] * smRe[o + 5] + lmIm[o + 5] * smIm[o + 5]) + wcN * (lcRe[o + 5] * scRe[o + 5] + lcIm[o + 5] * scIm[o + 5]);
    const x5i = wmN * (lmIm[o + 5] * smRe[o + 5] - lmRe[o + 5] * smIm[o + 5]) + wcN * (lcIm[o + 5] * scRe[o + 5] - lcRe[o + 5] * scIm[o + 5]);
    t1r = x1r + x5r; t1i = x1i + x5i; t2r = x1r - x5r; t2i = x1i - x5i;
    const a03r = x9r + t1r, a03i = x9i + t1i;
    mr = x9r - 0.5 * t1r; mi = x9i - 0.5 * t1i;
    const a13r = mr - SQRT3_2 * t2i, a13i = mi + SQRT3_2 * t2r;
    const a23r = mr + SQRT3_2 * t2i, a23i = mi - SQRT3_2 * t2r;

    // 3 x 4-point inverse DFTs (+i * q1) -> r = (4*k1 + 9*k2) mod 12
    let p0r = a00r + a02r, p0i = a00i + a02i, p1r = a00r - a02r, p1i = a00i - a02i;
    let q0r = a01r + a03r, q0i = a01i + a03i, q1r = a01r - a03r, q1i = a01i - a03i;
    outRe[k] = p0r + q0r; outIm[k] = p0i + q0i;
    outRe[nf6 + k] = p0r - q0r; outIm[nf6 + k] = p0i - q0i;
    outRe[nf9 + k] = p1r - q1i; outIm[nf9 + k] = p1i + q1r;
    outRe[nf3 + k] = p1r + q1i; outIm[nf3 + k] = p1i - q1r;

    p0r = a10r + a12r; p0i = a10i + a12i; p1r = a10r - a12r; p1i = a10i - a12i;
    q0r = a11r + a13r; q0i = a11i + a13i; q1r = a11r - a13r; q1i = a11i - a13i;
    outRe[nf4 + k] = p0r + q0r; outIm[nf4 + k] = p0i + q0i;
    outRe[nf10 + k] = p0r - q0r; outIm[nf10 + k] = p0i - q0i;
    outRe[nf1 + k] = p1r - q1i; outIm[nf1 + k] = p1i + q1r;
    outRe[nf7 + k] = p1r + q1i; outIm[nf7 + k] = p1i - q1r;

    p0r = a20r + a22r; p0i = a20i + a22i; p1r = a20r - a22r; p1i = a20i - a22i;
    q0r = a21r + a23r; q0i = a21i + a23i; q1r = a21r - a23r; q1i = a21i - a23i;
    outRe[nf8 + k] = p0r + q0r; outIm[nf8 + k] = p0i + q0i;
    outRe[nf2 + k] = p0r - q0r; outIm[nf2 + k] = p0i - q0i;
    outRe[nf5 + k] = p1r - q1i; outIm[nf5 + k] = p1i + q1r;
    outRe[nf11 + k] = p1r + q1i; outIm[nf11 + k] = p1i - q1r;
  }
}

/**
 * Unrolled 12-point PFA (3x4) inverse pitch DFT for blended `mel + con` when short-block spectra
 * are already pre-scaled by `(wmN, wcN)` (eliminates 48 multiplies/bin across Overlap-Save chunks).
 */
function correlateBlendedCue2dPrescaled(lmRe, lmIm, lcRe, lcIm, smRe, smIm, scRe, scIm, half, nFreq, outRe, outIm) {
  const nf1 = nFreq;
  const nf2 = nFreq * 2;
  const nf3 = nFreq * 3;
  const nf4 = nFreq * 4;
  const nf5 = nFreq * 5;
  const nf6 = nFreq * 6;
  const nf7 = nFreq * 7;
  const nf8 = nFreq * 8;
  const nf9 = nFreq * 9;
  const nf10 = nFreq * 10;
  const nf11 = nFreq * 11;

  for (let k = 0; k <= half; k++) {
    const o = k * 12;

    // [0, 4, 8]
    const x0r = lmRe[o] * smRe[o] + lmIm[o] * smIm[o] + lcRe[o] * scRe[o] + lcIm[o] * scIm[o];
    const x0i = lmIm[o] * smRe[o] - lmRe[o] * smIm[o] + lcIm[o] * scRe[o] - lcRe[o] * scIm[o];
    const x4r = lmRe[o + 4] * smRe[o + 4] + lmIm[o + 4] * smIm[o + 4] + lcRe[o + 4] * scRe[o + 4] + lcIm[o + 4] * scIm[o + 4];
    const x4i = lmIm[o + 4] * smRe[o + 4] - lmRe[o + 4] * smIm[o + 4] + lcIm[o + 4] * scRe[o + 4] - lcRe[o + 4] * scIm[o + 4];
    const x8r = lmRe[o + 8] * smRe[o + 8] + lmIm[o + 8] * smIm[o + 8] + lcRe[o + 8] * scRe[o + 8] + lcIm[o + 8] * scIm[o + 8];
    const x8i = lmIm[o + 8] * smRe[o + 8] - lmRe[o + 8] * smIm[o + 8] + lcIm[o + 8] * scRe[o + 8] - lcRe[o + 8] * scIm[o + 8];
    let t1r = x4r + x8r, t1i = x4i + x8i, t2r = x4r - x8r, t2i = x4i - x8i;
    const a00r = x0r + t1r, a00i = x0i + t1i;
    let mr = x0r - 0.5 * t1r, mi = x0i - 0.5 * t1i;
    const a10r = mr - SQRT3_2 * t2i, a10i = mi + SQRT3_2 * t2r;
    const a20r = mr + SQRT3_2 * t2i, a20i = mi - SQRT3_2 * t2r;

    // [3, 7, 11]
    const x3r = lmRe[o + 3] * smRe[o + 3] + lmIm[o + 3] * smIm[o + 3] + lcRe[o + 3] * scRe[o + 3] + lcIm[o + 3] * scIm[o + 3];
    const x3i = lmIm[o + 3] * smRe[o + 3] - lmRe[o + 3] * smIm[o + 3] + lcIm[o + 3] * scRe[o + 3] - lcRe[o + 3] * scIm[o + 3];
    const x7r = lmRe[o + 7] * smRe[o + 7] + lmIm[o + 7] * smIm[o + 7] + lcRe[o + 7] * scRe[o + 7] + lcIm[o + 7] * scIm[o + 7];
    const x7i = lmIm[o + 7] * smRe[o + 7] - lmRe[o + 7] * smIm[o + 7] + lcIm[o + 7] * scRe[o + 7] - lcRe[o + 7] * scIm[o + 7];
    const x11r = lmRe[o + 11] * smRe[o + 11] + lmIm[o + 11] * smIm[o + 11] + lcRe[o + 11] * scRe[o + 11] + lcIm[o + 11] * scIm[o + 11];
    const x11i = lmIm[o + 11] * smRe[o + 11] - lmRe[o + 11] * smIm[o + 11] + lcIm[o + 11] * scRe[o + 11] - lcRe[o + 11] * scIm[o + 11];
    t1r = x7r + x11r; t1i = x7i + x11i; t2r = x7r - x11r; t2i = x7i - x11i;
    const a01r = x3r + t1r, a01i = x3i + t1i;
    mr = x3r - 0.5 * t1r; mi = x3i - 0.5 * t1i;
    const a11r = mr - SQRT3_2 * t2i, a11i = mi + SQRT3_2 * t2r;
    const a21r = mr + SQRT3_2 * t2i, a21i = mi - SQRT3_2 * t2r;

    // [6, 10, 2]
    const x6r = lmRe[o + 6] * smRe[o + 6] + lmIm[o + 6] * smIm[o + 6] + lcRe[o + 6] * scRe[o + 6] + lcIm[o + 6] * scIm[o + 6];
    const x6i = lmIm[o + 6] * smRe[o + 6] - lmRe[o + 6] * smIm[o + 6] + lcIm[o + 6] * scRe[o + 6] - lcRe[o + 6] * scIm[o + 6];
    const x10r = lmRe[o + 10] * smRe[o + 10] + lmIm[o + 10] * smIm[o + 10] + lcRe[o + 10] * scRe[o + 10] + lcIm[o + 10] * scIm[o + 10];
    const x10i = lmIm[o + 10] * smRe[o + 10] - lmRe[o + 10] * smIm[o + 10] + lcIm[o + 10] * scRe[o + 10] - lcRe[o + 10] * scIm[o + 10];
    const x2r = lmRe[o + 2] * smRe[o + 2] + lmIm[o + 2] * smIm[o + 2] + lcRe[o + 2] * scRe[o + 2] + lcIm[o + 2] * scIm[o + 2];
    const x2i = lmIm[o + 2] * smRe[o + 2] - lmRe[o + 2] * smIm[o + 2] + lcIm[o + 2] * scRe[o + 2] - lcRe[o + 2] * scIm[o + 2];
    t1r = x10r + x2r; t1i = x10i + x2i; t2r = x10r - x2r; t2i = x10i - x2i;
    const a02r = x6r + t1r, a02i = x6i + t1i;
    mr = x6r - 0.5 * t1r; mi = x6i - 0.5 * t1i;
    const a12r = mr - SQRT3_2 * t2i, a12i = mi + SQRT3_2 * t2r;
    const a22r = mr + SQRT3_2 * t2i, a22i = mi - SQRT3_2 * t2r;

    // [9, 1, 5]
    const x9r = lmRe[o + 9] * smRe[o + 9] + lmIm[o + 9] * smIm[o + 9] + lcRe[o + 9] * scRe[o + 9] + lcIm[o + 9] * scIm[o + 9];
    const x9i = lmIm[o + 9] * smRe[o + 9] - lmRe[o + 9] * smIm[o + 9] + lcIm[o + 9] * scRe[o + 9] - lcRe[o + 9] * scIm[o + 9];
    const x1r = lmRe[o + 1] * smRe[o + 1] + lmIm[o + 1] * smIm[o + 1] + lcRe[o + 1] * scRe[o + 1] + lcIm[o + 1] * scIm[o + 1];
    const x1i = lmIm[o + 1] * smRe[o + 1] - lmRe[o + 1] * smIm[o + 1] + lcIm[o + 1] * scRe[o + 1] - lcRe[o + 1] * scIm[o + 1];
    const x5r = lmRe[o + 5] * smRe[o + 5] + lmIm[o + 5] * smIm[o + 5] + lcRe[o + 5] * scRe[o + 5] + lcIm[o + 5] * scIm[o + 5];
    const x5i = lmIm[o + 5] * smRe[o + 5] - lmRe[o + 5] * smIm[o + 5] + lcIm[o + 5] * scRe[o + 5] - lcRe[o + 5] * scIm[o + 5];
    t1r = x1r + x5r; t1i = x1i + x5i; t2r = x1r - x5r; t2i = x1i - x5i;
    const a03r = x9r + t1r, a03i = x9i + t1i;
    mr = x9r - 0.5 * t1r; mi = x9i - 0.5 * t1i;
    const a13r = mr - SQRT3_2 * t2i, a13i = mi + SQRT3_2 * t2r;
    const a23r = mr + SQRT3_2 * t2i, a23i = mi - SQRT3_2 * t2r;

    // 3 x 4-point inverse DFTs (+i * q1) -> r = (4*k1 + 9*k2) mod 12
    let p0r = a00r + a02r, p0i = a00i + a02i, p1r = a00r - a02r, p1i = a00i - a02i;
    let q0r = a01r + a03r, q0i = a01i + a03i, q1r = a01r - a03r, q1i = a01i - a03i;
    outRe[k] = p0r + q0r; outIm[k] = p0i + q0i;
    outRe[nf6 + k] = p0r - q0r; outIm[nf6 + k] = p0i - q0i;
    outRe[nf9 + k] = p1r - q1i; outIm[nf9 + k] = p1i + q1r;
    outRe[nf3 + k] = p1r + q1i; outIm[nf3 + k] = p1i - q1r;

    p0r = a10r + a12r; p0i = a10i + a12i; p1r = a10r - a12r; p1i = a10i - a12i;
    q0r = a11r + a13r; q0i = a11i + a13i; q1r = a11r - a13r; q1i = a11i - a13i;
    outRe[nf4 + k] = p0r + q0r; outIm[nf4 + k] = p0i + q0i;
    outRe[nf10 + k] = p0r - q0r; outIm[nf10 + k] = p0i - q0i;
    outRe[nf1 + k] = p1r - q1i; outIm[nf1 + k] = p1i + q1r;
    outRe[nf7 + k] = p1r + q1i; outIm[nf7 + k] = p1i - q1r;

    p0r = a20r + a22r; p0i = a20i + a22i; p1r = a20r - a22r; p1i = a20i - a22i;
    q0r = a21r + a23r; q0i = a21i + a23i; q1r = a21r - a23r; q1i = a21i - a23i;
    outRe[nf8 + k] = p0r + q0r; outIm[nf8 + k] = p0i + q0i;
    outRe[nf2 + k] = p0r - q0r; outIm[nf2 + k] = p0i - q0i;
    outRe[nf5 + k] = p1r - q1i; outIm[nf5 + k] = p1i + q1r;
    outRe[nf11 + k] = p1r + q1i; outIm[nf11 + k] = p1i - q1r;
  }
}

/**
 * Unrolled 12-point PFA (3x4) inverse pitch DFT fusing ALL THREE cues (`all + mel + con`,
 * with pre-scaled weights baked into either long or short spectra) into ONE shift spectrum.
 * Halves pitch-IDFT work and unlocks 2-shift-per-IFFT packing (6 IFFTs instead of 12).
 */
function correlate3Cue2dPrescaled(
  laRe, laIm, lmRe, lmIm, lcRe, lcIm,
  saRe, saIm, smRe, smIm, scRe, scIm,
  half, nFreq, outRe, outIm
) {
  const nf1 = nFreq;
  const nf2 = nFreq * 2;
  const nf3 = nFreq * 3;
  const nf4 = nFreq * 4;
  const nf5 = nFreq * 5;
  const nf6 = nFreq * 6;
  const nf7 = nFreq * 7;
  const nf8 = nFreq * 8;
  const nf9 = nFreq * 9;
  const nf10 = nFreq * 10;
  const nf11 = nFreq * 11;

  for (let k = 0; k <= half; k++) {
    const o = k * 12;

    // [0, 4, 8]
    const x0r = laRe[o] * saRe[o] + laIm[o] * saIm[o] + lmRe[o] * smRe[o] + lmIm[o] * smIm[o] + lcRe[o] * scRe[o] + lcIm[o] * scIm[o];
    const x0i = laIm[o] * saRe[o] - laRe[o] * saIm[o] + lmIm[o] * smRe[o] - lmRe[o] * smIm[o] + lcIm[o] * scRe[o] - lcRe[o] * scIm[o];
    const x4r = laRe[o + 4] * saRe[o + 4] + laIm[o + 4] * saIm[o + 4] + lmRe[o + 4] * smRe[o + 4] + lmIm[o + 4] * smIm[o + 4] + lcRe[o + 4] * scRe[o + 4] + lcIm[o + 4] * scIm[o + 4];
    const x4i = laIm[o + 4] * saRe[o + 4] - laRe[o + 4] * saIm[o + 4] + lmIm[o + 4] * smRe[o + 4] - lmRe[o + 4] * smIm[o + 4] + lcIm[o + 4] * scRe[o + 4] - lcRe[o + 4] * scIm[o + 4];
    const x8r = laRe[o + 8] * saRe[o + 8] + laIm[o + 8] * saIm[o + 8] + lmRe[o + 8] * smRe[o + 8] + lmIm[o + 8] * smIm[o + 8] + lcRe[o + 8] * scRe[o + 8] + lcIm[o + 8] * scIm[o + 8];
    const x8i = laIm[o + 8] * saRe[o + 8] - laRe[o + 8] * saIm[o + 8] + lmIm[o + 8] * smRe[o + 8] - lmRe[o + 8] * smIm[o + 8] + lcIm[o + 8] * scRe[o + 8] - lcRe[o + 8] * scIm[o + 8];
    let t1r = x4r + x8r, t1i = x4i + x8i, t2r = x4r - x8r, t2i = x4i - x8i;
    const a00r = x0r + t1r, a00i = x0i + t1i;
    let mr = x0r - 0.5 * t1r, mi = x0i - 0.5 * t1i;
    const a10r = mr - SQRT3_2 * t2i, a10i = mi + SQRT3_2 * t2r;
    const a20r = mr + SQRT3_2 * t2i, a20i = mi - SQRT3_2 * t2r;

    // [3, 7, 11]
    const x3r = laRe[o + 3] * saRe[o + 3] + laIm[o + 3] * saIm[o + 3] + lmRe[o + 3] * smRe[o + 3] + lmIm[o + 3] * smIm[o + 3] + lcRe[o + 3] * scRe[o + 3] + lcIm[o + 3] * scIm[o + 3];
    const x3i = laIm[o + 3] * saRe[o + 3] - laRe[o + 3] * saIm[o + 3] + lmIm[o + 3] * smRe[o + 3] - lmRe[o + 3] * smIm[o + 3] + lcIm[o + 3] * scRe[o + 3] - lcRe[o + 3] * scIm[o + 3];
    const x7r = laRe[o + 7] * saRe[o + 7] + laIm[o + 7] * saIm[o + 7] + lmRe[o + 7] * smRe[o + 7] + lmIm[o + 7] * smIm[o + 7] + lcRe[o + 7] * scRe[o + 7] + lcIm[o + 7] * scIm[o + 7];
    const x7i = laIm[o + 7] * saRe[o + 7] - laRe[o + 7] * saIm[o + 7] + lmIm[o + 7] * smRe[o + 7] - lmRe[o + 7] * smIm[o + 7] + lcIm[o + 7] * scRe[o + 7] - lcRe[o + 7] * scIm[o + 7];
    const x11r = laRe[o + 11] * saRe[o + 11] + laIm[o + 11] * saIm[o + 11] + lmRe[o + 11] * smRe[o + 11] + lmIm[o + 11] * smIm[o + 11] + lcRe[o + 11] * scRe[o + 11] + lcIm[o + 11] * scIm[o + 11];
    const x11i = laIm[o + 11] * saRe[o + 11] - laRe[o + 11] * saIm[o + 11] + lmIm[o + 11] * smRe[o + 11] - lmRe[o + 11] * smIm[o + 11] + lcIm[o + 11] * scRe[o + 11] - lcRe[o + 11] * scIm[o + 11];
    t1r = x7r + x11r; t1i = x7i + x11i; t2r = x7r - x11r; t2i = x7i - x11i;
    const a01r = x3r + t1r, a01i = x3i + t1i;
    mr = x3r - 0.5 * t1r; mi = x3i - 0.5 * t1i;
    const a11r = mr - SQRT3_2 * t2i, a11i = mi + SQRT3_2 * t2r;
    const a21r = mr + SQRT3_2 * t2i, a21i = mi - SQRT3_2 * t2r;

    // [6, 10, 2]
    const x6r = laRe[o + 6] * saRe[o + 6] + laIm[o + 6] * saIm[o + 6] + lmRe[o + 6] * smRe[o + 6] + lmIm[o + 6] * smIm[o + 6] + lcRe[o + 6] * scRe[o + 6] + lcIm[o + 6] * scIm[o + 6];
    const x6i = laIm[o + 6] * saRe[o + 6] - laRe[o + 6] * saIm[o + 6] + lmIm[o + 6] * smRe[o + 6] - lmRe[o + 6] * smIm[o + 6] + lcIm[o + 6] * scRe[o + 6] - lcRe[o + 6] * scIm[o + 6];
    const x10r = laRe[o + 10] * saRe[o + 10] + laIm[o + 10] * saIm[o + 10] + lmRe[o + 10] * smRe[o + 10] + lmIm[o + 10] * smIm[o + 10] + lcRe[o + 10] * scRe[o + 10] + lcIm[o + 10] * scIm[o + 10];
    const x10i = laIm[o + 10] * saRe[o + 10] - laRe[o + 10] * saIm[o + 10] + lmIm[o + 10] * smRe[o + 10] - lmRe[o + 10] * smIm[o + 10] + lcIm[o + 10] * scRe[o + 10] - lcRe[o + 10] * scIm[o + 10];
    const x2r = laRe[o + 2] * saRe[o + 2] + laIm[o + 2] * saIm[o + 2] + lmRe[o + 2] * smRe[o + 2] + lmIm[o + 2] * smIm[o + 2] + lcRe[o + 2] * scRe[o + 2] + lcIm[o + 2] * scIm[o + 2];
    const x2i = laIm[o + 2] * saRe[o + 2] - laRe[o + 2] * saIm[o + 2] + lmIm[o + 2] * smRe[o + 2] - lmRe[o + 2] * smIm[o + 2] + lcIm[o + 2] * scRe[o + 2] - lcRe[o + 2] * scIm[o + 2];
    t1r = x10r + x2r; t1i = x10i + x2i; t2r = x10r - x2r; t2i = x10i - x2i;
    const a02r = x6r + t1r, a02i = x6i + t1i;
    mr = x6r - 0.5 * t1r; mi = x6i - 0.5 * t1i;
    const a12r = mr - SQRT3_2 * t2i, a12i = mi + SQRT3_2 * t2r;
    const a22r = mr + SQRT3_2 * t2i, a22i = mi - SQRT3_2 * t2r;

    // [9, 1, 5]
    const x9r = laRe[o + 9] * saRe[o + 9] + laIm[o + 9] * saIm[o + 9] + lmRe[o + 9] * smRe[o + 9] + lmIm[o + 9] * smIm[o + 9] + lcRe[o + 9] * scRe[o + 9] + lcIm[o + 9] * scIm[o + 9];
    const x9i = laIm[o + 9] * saRe[o + 9] - laRe[o + 9] * saIm[o + 9] + lmIm[o + 9] * smRe[o + 9] - lmRe[o + 9] * smIm[o + 9] + lcIm[o + 9] * scRe[o + 9] - lcRe[o + 9] * scIm[o + 9];
    const x1r = laRe[o + 1] * saRe[o + 1] + laIm[o + 1] * saIm[o + 1] + lmRe[o + 1] * smRe[o + 1] + lmIm[o + 1] * smIm[o + 1] + lcRe[o + 1] * scRe[o + 1] + lcIm[o + 1] * scIm[o + 1];
    const x1i = laIm[o + 1] * saRe[o + 1] - laRe[o + 1] * saIm[o + 1] + lmIm[o + 1] * smRe[o + 1] - lmRe[o + 1] * smIm[o + 1] + lcIm[o + 1] * scRe[o + 1] - lcRe[o + 1] * scIm[o + 1];
    const x5r = laRe[o + 5] * saRe[o + 5] + laIm[o + 5] * saIm[o + 5] + lmRe[o + 5] * smRe[o + 5] + lmIm[o + 5] * smIm[o + 5] + lcRe[o + 5] * scRe[o + 5] + lcIm[o + 5] * scIm[o + 5];
    const x5i = laIm[o + 5] * saRe[o + 5] - laRe[o + 5] * saIm[o + 5] + lmIm[o + 5] * smRe[o + 5] - lmRe[o + 5] * smIm[o + 5] + lcIm[o + 5] * scRe[o + 5] - lcRe[o + 5] * scIm[o + 5];
    t1r = x1r + x5r; t1i = x1i + x5i; t2r = x1r - x5r; t2i = x1i - x5i;
    const a03r = x9r + t1r, a03i = x9i + t1i;
    mr = x9r - 0.5 * t1r; mi = x9i - 0.5 * t1i;
    const a13r = mr - SQRT3_2 * t2i, a13i = mi + SQRT3_2 * t2r;
    const a23r = mr + SQRT3_2 * t2i, a23i = mi - SQRT3_2 * t2r;

    // 3 x 4-point inverse DFTs (+i * q1) -> r = (4*k1 + 9*k2) mod 12
    let p0r = a00r + a02r, p0i = a00i + a02i, p1r = a00r - a02r, p1i = a00i - a02i;
    let q0r = a01r + a03r, q0i = a01i + a03i, q1r = a01r - a03r, q1i = a01i - a03i;
    outRe[k] = p0r + q0r; outIm[k] = p0i + q0i;
    outRe[nf6 + k] = p0r - q0r; outIm[nf6 + k] = p0i - q0i;
    outRe[nf9 + k] = p1r - q1i; outIm[nf9 + k] = p1i + q1r;
    outRe[nf3 + k] = p1r + q1i; outIm[nf3 + k] = p1i - q1r;

    p0r = a10r + a12r; p0i = a10i + a12i; p1r = a10r - a12r; p1i = a10i - a12i;
    q0r = a11r + a13r; q0i = a11i + a13i; q1r = a11r - a13r; q1i = a11i - a13i;
    outRe[nf4 + k] = p0r + q0r; outIm[nf4 + k] = p0i + q0i;
    outRe[nf10 + k] = p0r - q0r; outIm[nf10 + k] = p0i - q0i;
    outRe[nf1 + k] = p1r - q1i; outIm[nf1 + k] = p1i + q1r;
    outRe[nf7 + k] = p1r + q1i; outIm[nf7 + k] = p1i - q1r;

    p0r = a20r + a22r; p0i = a20i + a22i; p1r = a20r - a22r; p1i = a20i - a22i;
    q0r = a21r + a23r; q0i = a21i + a23i; q1r = a21r - a23r; q1i = a21i - a23i;
    outRe[nf8 + k] = p0r + q0r; outIm[nf8 + k] = p0i + q0i;
    outRe[nf2 + k] = p0r - q0r; outIm[nf2 + k] = p0i - q0i;
    outRe[nf5 + k] = p1r - q1i; outIm[nf5 + k] = p1i + q1r;
    outRe[nf11 + k] = p1r + q1i; outIm[nf11 + k] = p1i - q1r;
  }
}

/**
 * Pack TWO Hermitian shift spectra `spec[rIdxA]` and `spec[rIdxB]` into `Z = specA + i * specB`
 * directly in bit-reversed / PFA-gathered order and run ONE unscaled inverse FFT.
 * Cuts IFFT count in half (6 instead of 12) for single-cue correlation callers.
 */
function packAndIfftTwoShifts(shiftRe, shiftIm, rIdxA, rIdxB, nFft, zRe, zIm, plan = null, tw = null) {
  const nFreq = (nFft >> 1) + 1;
  const offA = rIdxA * nFreq;
  const hasB = rIdxB >= 0;
  const offB = hasB ? rIdxB * nFreq : 0;

  const p = plan !== null ? plan : getPfaPlan(nFft);
  if (p) {
    const { M, P, stride, hermIdx, hermSign, bufRe, bufIm } = p;
    if (hasB) {
      if (stride === P) {
        for (let i = 0; i < nFft; i++) {
          const h = hermIdx[i];
          const s = hermSign[i];
          const kA = offA + h;
          const kB = offB + h;
          bufRe[i] = shiftRe[kA] - s * shiftIm[kB];
          bufIm[i] = s * shiftIm[kA] + shiftRe[kB];
        }
      } else {
        for (let m = 0; m < M; m++) {
          const srcBase = m * P;
          const dstBase = m * stride;
          for (let j = 0; j < P; j++) {
            const i = srcBase + j;
            const h = hermIdx[i];
            const s = hermSign[i];
            const kA = offA + h;
            const kB = offB + h;
            bufRe[dstBase + j] = shiftRe[kA] - s * shiftIm[kB];
            bufIm[dstBase + j] = s * shiftIm[kA] + shiftRe[kB];
          }
        }
      }
    } else if (stride === P) {
      for (let i = 0; i < nFft; i++) {
        const kA = offA + hermIdx[i];
        bufRe[i] = shiftRe[kA];
        bufIm[i] = hermSign[i] * shiftIm[kA];
      }
    } else {
      for (let m = 0; m < M; m++) {
        const srcBase = m * P;
        const dstBase = m * stride;
        for (let j = 0; j < P; j++) {
          const i = srcBase + j;
          const kA = offA + hermIdx[i];
          bufRe[dstBase + j] = shiftRe[kA];
          bufIm[dstBase + j] = hermSign[i] * shiftIm[kA];
        }
      }
    }
    fftPfaFromPreGathered(zRe, zIm, p, true, true);
  } else {
    const t = tw !== null ? tw : getTwiddles(nFft);
    const { hermIdx, hermSign } = t;
    if (hasB) {
      for (let i = 0; i < nFft; i++) {
        const h = hermIdx[i];
        const s = hermSign[i];
        const kA = offA + h;
        const kB = offB + h;
        zRe[i] = shiftRe[kA] - s * shiftIm[kB];
        zIm[i] = s * shiftIm[kA] + shiftRe[kB];
      }
    } else {
      for (let i = 0; i < nFft; i++) {
        const kA = offA + hermIdx[i];
        zRe[i] = shiftRe[kA];
        zIm[i] = hermSign[i] * shiftIm[kA];
      }
    }
    fftRadix2NoBitRev(zRe, zIm, true, true, t);
  }
}

function correlate2dToShiftSpectra(
  longFft,
  shortBlk,
  nFft,
  wmN,
  wcN,
  allShiftRe,
  allShiftIm,
  mcShiftRe,
  mcShiftIm,
  prescaled = false
) {
  const half = nFft >> 1;
  const nFreq = half + 1;
  correlateSingleCue2d(
    longFft.all.re,
    longFft.all.im,
    shortBlk.all.re,
    shortBlk.all.im,
    half,
    nFreq,
    allShiftRe,
    allShiftIm
  );
  if (prescaled) {
    correlateBlendedCue2dPrescaled(
      longFft.mel.re,
      longFft.mel.im,
      longFft.con.re,
      longFft.con.im,
      shortBlk.mel.re,
      shortBlk.mel.im,
      shortBlk.con.re,
      shortBlk.con.im,
      half,
      nFreq,
      mcShiftRe,
      mcShiftIm
    );
  } else {
    correlateBlendedCue2d(
      longFft.mel.re,
      longFft.mel.im,
      longFft.con.re,
      longFft.con.im,
      shortBlk.mel.re,
      shortBlk.mel.im,
      shortBlk.con.re,
      shortBlk.con.im,
      half,
      nFreq,
      wmN,
      wcN,
      mcShiftRe,
      mcShiftIm
    );
  }
}

/**
 * Pack Hermitian half-spectra `all[r]` and `mc[r]` into `Z = specAll + i * specMc`
 * directly in bit-reversed / PFA-gathered order (zero intermediate zRe/zIm copy,
 * zero branches, zero Map lookups) and run a single unscaled inverse FFT.
 */
function packAndIfftShift(allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, rIdx, nFft, zRe, zIm, plan = null, tw = null) {
  const nFreq = (nFft >> 1) + 1;
  const off = rIdx * nFreq;

  const p = plan !== null ? plan : getPfaPlan(nFft);
  if (p) {
    const { M, P, stride, hermIdx, hermSign, bufRe, bufIm } = p;
    if (stride === P) {
      for (let i = 0; i < nFft; i++) {
        const k = off + hermIdx[i];
        const s = hermSign[i];
        bufRe[i] = allShiftRe[k] - s * mcShiftIm[k];
        bufIm[i] = s * allShiftIm[k] + mcShiftRe[k];
      }
    } else {
      for (let m = 0; m < M; m++) {
        const srcBase = m * P;
        const dstBase = m * stride;
        for (let j = 0; j < P; j++) {
          const i = srcBase + j;
          const k = off + hermIdx[i];
          const s = hermSign[i];
          bufRe[dstBase + j] = allShiftRe[k] - s * mcShiftIm[k];
          bufIm[dstBase + j] = s * allShiftIm[k] + mcShiftRe[k];
        }
      }
    }
    fftPfaFromPreGathered(zRe, zIm, p, true, true);
  } else {
    const t = tw !== null ? tw : getTwiddles(nFft);
    const { hermIdx, hermSign } = t;
    for (let i = 0; i < nFft; i++) {
      const k = off + hermIdx[i];
      const s = hermSign[i];
      zRe[i] = allShiftRe[k] - s * mcShiftIm[k];
      zIm[i] = s * allShiftIm[k] + mcShiftRe[k];
    }
    fftRadix2NoBitRev(zRe, zIm, true, true, t);
  }
}

/**
 * Core exact 2D-FFT block cross-correlation engine (single FFT size covering full longLen).
 * Exploits 12-point PFA pitch DFT (~10x fewer per-bin ops) + Hermitian 2-for-1 IFFT packing.
 */
function blockCorrFrom2DFfts(
  longFft,
  shortBlocks,
  shortTrackSt,
  edges,
  blens,
  nBlocks,
  nValid,
  nFft,
  midiShorter,
  cfg,
  needAllAcc
) {
  const shifts = cfg.shifts;
  const nShifts = shifts.length;
  const wMcRaw = cfg.wMel + cfg.wContrast;
  const wMcDenom = Math.max(wMcRaw, 1e-8);
  const wmN = cfg.wMel / wMcDenom;
  const wcN = cfg.wContrast / wMcDenom;
  const wSum = Math.max(cfg.wAll + wMcRaw, 1e-8);
  const invWSum = 1.0 / wSum;
  const wAll = cfg.wAll;

  const totalSize = nBlocks * nShifts * nValid;
  const allAccSize = needAllAcc ? nShifts * nValid : 0;
  const outScr = ensureCorrScratch(totalSize, allAccSize);
  const eJoint = outScr.eJoint;
  const eMc = outScr.eMc;
  const allAcc = outScr.allAcc;
  if (needAllAcc) allAcc.fill(0, 0, allAccSize);

  const { plan, tw, allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, zRe, zIm, shortBlk } = getFftScratch(nFft);
  const prescaled = Boolean(longFft.prescaled);

  for (let q = 0; q < nBlocks; q++) {
    const s0 = edges[q];
    const bl = blens[q];
    const blk = shortBlocks ? shortBlocks[q] : fillTrackBlock2D(shortTrackSt, nFft, s0, bl, shortBlk);
    const invB12 = 1.0 / (12.0 * nFft * Math.max(bl, 1));
    const qOff = q * nShifts * nValid;

    correlate2dToShiftSpectra(
      longFft,
      blk,
      nFft,
      wmN,
      wcN,
      allShiftRe,
      allShiftIm,
      mcShiftRe,
      mcShiftIm,
      prescaled
    );

    for (let si = 0; si < nShifts; si++) {
      const r = ((shifts[si] % 12) + 12) % 12;
      // midiShorter=true: sum_p L[p] S*[p-r] -> C[r]
      // midiShorter=false: sum_p L[p-r] S*[p] = sum_q L[q] S*[q+r] -> C[(12-r)%12]
      const rIdx = midiShorter ? r : (12 - r) % 12;

      packAndIfftShift(allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, rIdx, nFft, zRe, zIm, plan, tw);

      const dstOff = qOff + si * nValid;
      if (needAllAcc) {
        const aOff = si * nValid;
        for (let t = 0; t < nValid; t++) {
          let va = zRe[s0 + t] * invB12;
          if (va > 1.0) va = 1.0;
          else if (va < -1.0) va = -1.0;

          let vm = zIm[s0 + t] * invB12;
          if (vm > 1.0) vm = 1.0;
          else if (vm < -1.0) vm = -1.0;

          allAcc[aOff + t] += bl * va;
          eMc[dstOff + t] = vm;
          eJoint[dstOff + t] = (wAll * va + wMcRaw * vm) * invWSum;
        }
      } else {
        for (let t = 0; t < nValid; t++) {
          let va = zRe[s0 + t] * invB12;
          if (va > 1.0) va = 1.0;
          else if (va < -1.0) va = -1.0;

          let vm = zIm[s0 + t] * invB12;
          if (vm > 1.0) vm = 1.0;
          else if (vm < -1.0) vm = -1.0;

          eMc[dstOff + t] = vm;
          eJoint[dstOff + t] = (wAll * va + wMcRaw * vm) * invWSum;
        }
      }
    }
  }

  return { eJoint, eMc, allAcc: needAllAcc ? allAcc : null, blens, nBlocks, nValid, midiShorter };
}

/**
 * Overlap-Save fixed-size (N=512, step=432) 2D-FFT block cross-correlation for long audio (ta > 512, midiShorter=true).
 * Mathematically bit-equivalent to full-length N=1024/2048/4096 FFT, keeping all track block FFTs
 * inside a single reusable 74 KB scratch block at L1-friendly N=512 with O(L) linear scaling.
 */
function blockCorrOverlapSave2D(audioChunks, shortTrackSt, edges, blens, nBlocks, nValid, cfg, needAllAcc, step = OS_STEP) {
  const shifts = cfg.shifts;
  const nShifts = shifts.length;
  const wMcRaw = cfg.wMel + cfg.wContrast;
  const wMcDenom = Math.max(wMcRaw, 1e-8);
  const wmN = cfg.wMel / wMcDenom;
  const wcN = cfg.wContrast / wMcDenom;
  const wSum = Math.max(cfg.wAll + wMcRaw, 1e-8);
  const invWSum = 1.0 / wSum;
  const wAll = cfg.wAll;

  const totalSize = nBlocks * nShifts * nValid;
  const allAccSize = needAllAcc ? nShifts * nValid : 0;
  const outScr = ensureCorrScratch(totalSize, allAccSize);
  const eJoint = outScr.eJoint;
  const eMc = outScr.eMc;
  const allAcc = outScr.allAcc;
  if (needAllAcc) allAcc.fill(0, 0, allAccSize);

  const { plan, tw, allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, zRe, zIm, shortBlk } = getFftScratch(OS_NFFT);
  const nChunks = audioChunks.length;

  for (let q = 0; q < nBlocks; q++) {
    const s0 = edges[q];
    const bl = blens[q];
    const blk = fillTrackBlock2D(shortTrackSt, OS_NFFT, s0, bl, shortBlk);
    const invB12 = 1.0 / (12.0 * OS_NFFT * Math.max(bl, 1));
    const qOff = q * nShifts * nValid;

    // Global audio lags needed for this block: u in [s0, s0 + nValid - 1]
    const uStart = s0;
    const uEnd = s0 + nValid - 1;
    const cFirst = Math.floor(uStart / step);
    const cLast = Math.min(nChunks - 1, Math.floor(uEnd / step));
    const usePrescaled = cLast > cFirst;
    if (usePrescaled) {
      const nBins12 = ((OS_NFFT >> 1) + 1) * 12;
      const smRe = blk.mel.re;
      const smIm = blk.mel.im;
      const scRe = blk.con.re;
      const scIm = blk.con.im;
      for (let i = 0; i < nBins12; i++) {
        smRe[i] *= wmN;
        smIm[i] *= wmN;
        scRe[i] *= wcN;
        scIm[i] *= wcN;
      }
    }

    for (let c = cFirst; c <= cLast; c++) {
      const chunk = audioChunks[c];
      const cStart = chunk.start;
      const cEndExcl = cStart + step;

      const gFrom = uStart > cStart ? uStart : cStart;
      const gToExcl = uEnd + 1 < cEndExcl ? uEnd + 1 : cEndExcl;
      const span = gToExcl - gFrom;
      if (span <= 0) continue;

      const tDst0 = gFrom - s0;
      const localSrc0 = gFrom - cStart;

      correlate2dToShiftSpectra(
        chunk,
        blk,
        OS_NFFT,
        wmN,
        wcN,
        allShiftRe,
        allShiftIm,
        mcShiftRe,
        mcShiftIm,
        usePrescaled
      );

      for (let si = 0; si < nShifts; si++) {
        const r = ((shifts[si] % 12) + 12) % 12;
        packAndIfftShift(allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, r, OS_NFFT, zRe, zIm, plan, tw);

        const dstOff = qOff + si * nValid + tDst0;
        if (needAllAcc) {
          const aOff = si * nValid + tDst0;
          for (let j = 0; j < span; j++) {
            let va = zRe[localSrc0 + j] * invB12;
            if (va > 1.0) va = 1.0;
            else if (va < -1.0) va = -1.0;

            let vm = zIm[localSrc0 + j] * invB12;
            if (vm > 1.0) vm = 1.0;
            else if (vm < -1.0) vm = -1.0;

            allAcc[aOff + j] += bl * va;
            eMc[dstOff + j] = vm;
            eJoint[dstOff + j] = (wAll * va + wMcRaw * vm) * invWSum;
          }
        } else {
          for (let j = 0; j < span; j++) {
            let va = zRe[localSrc0 + j] * invB12;
            if (va > 1.0) va = 1.0;
            else if (va < -1.0) va = -1.0;

            let vm = zIm[localSrc0 + j] * invB12;
            if (vm > 1.0) vm = 1.0;
            else if (vm < -1.0) vm = -1.0;

            eMc[dstOff + j] = vm;
            eJoint[dstOff + j] = (wAll * va + wMcRaw * vm) * invWSum;
          }
        }
      }
    }
  }

  return { eJoint, eMc, allAcc: needAllAcc ? allAcc : null, blens, nBlocks, nValid, midiShorter: true };
}

/**
 * Fallback 1D-FFT block correlation for callers passing custom small shift subsets (nShifts <= 3).
 */
function blockCorrFallback1D(audioFeat, st, nBlocks, edges, blens, nValid, nFft, midiShorter, cfg, needAllAcc) {
  const ta = audioFeat.frames;
  const tm = st.frames;
  const shifts = cfg.shifts;
  const nShifts = shifts.length;
  const half = nFft >> 1;
  const nFreq = half + 1;

  const wMcRaw = cfg.wMel + cfg.wContrast;
  const wMcDenom = Math.max(wMcRaw, 1e-8);
  const wmN = cfg.wMel / wMcDenom;
  const wcN = cfg.wContrast / wMcDenom;
  const wSum = Math.max(cfg.wAll + wMcRaw, 1e-8);
  const invWSum = 1.0 / wSum;
  const wAll = cfg.wAll;

  let longFft;
  let shortBlocks;
  if (midiShorter) {
    longFft = {
      all: fftPitchRowsHalf1D(audioFeat.allCorr, ta, nFft, 0, ta),
      mel: fftPitchRowsHalf1D(audioFeat.melodyCorr, ta, nFft, 0, ta),
      con: fftPitchRowsHalf1D(audioFeat.melodyContrast, ta, nFft, 0, ta),
    };
    shortBlocks = new Array(nBlocks);
    for (let q = 0; q < nBlocks; q++) {
      shortBlocks[q] = {
        s0: edges[q],
        bl: blens[q],
        all: fftPitchRowsHalf1D(st.weighted, tm, nFft, edges[q], blens[q]),
        mel: fftPitchRowsHalf1D(st.melody, tm, nFft, edges[q], blens[q]),
        con: fftPitchRowsHalf1D(st.contrast, tm, nFft, edges[q], blens[q]),
      };
    }
  } else {
    longFft = {
      all: fftPitchRowsHalf1D(st.weighted, tm, nFft, 0, tm),
      mel: fftPitchRowsHalf1D(st.melody, tm, nFft, 0, tm),
      con: fftPitchRowsHalf1D(st.contrast, tm, nFft, 0, tm),
    };
    shortBlocks = new Array(nBlocks);
    for (let q = 0; q < nBlocks; q++) {
      shortBlocks[q] = {
        s0: edges[q],
        bl: blens[q],
        all: fftPitchRowsHalf1D(audioFeat.allCorr, ta, nFft, edges[q], blens[q]),
        mel: fftPitchRowsHalf1D(audioFeat.melodyCorr, ta, nFft, edges[q], blens[q]),
        con: fftPitchRowsHalf1D(audioFeat.melodyContrast, ta, nFft, edges[q], blens[q]),
      };
    }
  }

  const totalSize = nBlocks * nShifts * nValid;
  const allAccSize = needAllAcc ? nShifts * nValid : 0;
  const outScr = ensureCorrScratch(totalSize, allAccSize);
  const eJoint = outScr.eJoint;
  const eMc = outScr.eMc;
  const allAcc = outScr.allAcc;
  if (needAllAcc) allAcc.fill(0, 0, allAccSize);

  const { aRe, aIm, mRe, mIm, zRe, zIm } = getFftScratch(nFft);
  const laRe = longFft.all.re, laIm = longFft.all.im;
  const lmRe = longFft.mel.re, lmIm = longFft.mel.im;
  const lcRe = longFft.con.re, lcIm = longFft.con.im;

  for (let q = 0; q < nBlocks; q++) {
    const blk = shortBlocks[q];
    const s0 = blk.s0;
    const bl = blens[q];
    const invB = 1.0 / Math.max(bl, 1);
    const saRe = blk.all.re, saIm = blk.all.im;
    const smRe = blk.mel.re, smIm = blk.mel.im;
    const scRe = blk.con.re, scIm = blk.con.im;
    const qOff = q * nShifts * nValid;

    for (let si = 0; si < nShifts; si++) {
      const r = ((shifts[si] % 12) + 12) % 12;
      aRe.fill(0); aIm.fill(0); mRe.fill(0); mIm.fill(0);

      for (let p = 0; p < 12; p++) {
        const pLong = midiShorter ? p : (p - r + 12) % 12;
        const pShort = midiShorter ? (p - r + 12) % 12 : p;
        const lOff = pLong * nFreq;
        const sOff = pShort * nFreq;
        for (let k = 0; k <= half; k++) {
          const lk = lOff + k;
          const sk = sOff + k;
          aRe[k] += laRe[lk] * saRe[sk] + laIm[lk] * saIm[sk];
          aIm[k] += laIm[lk] * saRe[sk] - laRe[lk] * saIm[sk];
          mRe[k] += wmN * (lmRe[lk] * smRe[sk] + lmIm[lk] * smIm[sk]) + wcN * (lcRe[lk] * scRe[sk] + lcIm[lk] * scIm[sk]);
          mIm[k] += wmN * (lmIm[lk] * smRe[sk] - lmRe[lk] * smIm[sk]) + wcN * (lcIm[lk] * scRe[sk] - lcRe[lk] * scIm[sk]);
        }
      }

      zRe[0] = aRe[0]; zIm[0] = mRe[0];
      zRe[half] = aRe[half]; zIm[half] = mRe[half];
      for (let k = 1; k < half; k++) {
        const ar = aRe[k], ai = aIm[k], mr = mRe[k], mi = mIm[k];
        zRe[k] = ar - mi;
        zIm[k] = ai + mr;
        const kn = nFft - k;
        zRe[kn] = ar + mi;
        zIm[kn] = mr - ai;
      }

      fftRadix2(zRe, zIm, true);
      const dstOff = qOff + si * nValid;
      const aOff = si * nValid;
      for (let t = 0; t < nValid; t++) {
        let va = zRe[s0 + t] * invB;
        if (va > 1.0) va = 1.0;
        else if (va < -1.0) va = -1.0;
        let vm = zIm[s0 + t] * invB;
        if (vm > 1.0) vm = 1.0;
        else if (vm < -1.0) vm = -1.0;
        if (needAllAcc) allAcc[aOff + t] += bl * va;
        eMc[dstOff + t] = vm;
        eJoint[dstOff + t] = (wAll * va + wMcRaw * vm) * invWSum;
      }
    }
  }

  return { eJoint, eMc, allAcc: needAllAcc ? allAcc : null, blens, nBlocks, nValid, midiShorter };
}

/**
 * Exact circular 2D-FFT block cross-correlation against a single-loop template wrapped by `wrapPad`.
 * Mathematically equivalent to non-circular alignment against a 2-loop doubled template over
 * all unique loop phases L0 in [0..F-1], while cutting FFT size ~1.8x-3.4x via smooth PFA FFTs
 * and eliminating redundant duplicate lags (nValid = F instead of 2*F - ta + 1).
 */
function blockCorrCircular2D(
  audioFeat,
  st,
  nBlocks,
  edges,
  blens,
  maxBl,
  cfg,
  audioFftCache,
  needAllAcc
) {
  const F = st.frames;
  const minPad = Math.max(38, maxBl - 1);
  const nFft = nextSmoothFft(F + minPad);
  const wrapPad = nFft - F;

  const shifts = cfg.shifts;
  const nShifts = shifts.length;
  const wMcRaw = cfg.wMel + cfg.wContrast;
  const wMcDenom = Math.max(wMcRaw, 1e-8);
  const wmN = cfg.wMel / wMcDenom;
  const wcN = cfg.wContrast / wMcDenom;
  const wSum = Math.max(cfg.wAll + wMcRaw, 1e-8);
  const invWSum = 1.0 / wSum;
  const wAll = cfg.wAll;

  const longFft = getTrackCircularFft2D(st, wrapPad, nFft, wmN, wcN);
  const shortBlocks = getCachedAudioFft2D(audioFeat, nFft, nBlocks, false, audioFftCache).blocks;

  const nValid = F;
  const totalSize = nBlocks * nShifts * nValid;
  const allAccSize = needAllAcc ? nShifts * nValid : 0;
  const outScr = ensureCorrScratch(totalSize, allAccSize);
  const eJoint = outScr.eJoint;
  const eMc = outScr.eMc;
  const allAcc = outScr.allAcc;
  if (needAllAcc) allAcc.fill(0, 0, allAccSize);

  const { plan, tw, allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, zRe, zIm } = getFftScratch(nFft);

  for (let q = 0; q < nBlocks; q++) {
    const s0 = edges[q];
    const bl = blens[q];
    const blk = shortBlocks[q];
    const invB12 = 1.0 / (12.0 * nFft * Math.max(bl, 1));
    const qOff = q * nShifts * nValid;
    const s0Mod = s0 % F;
    const split = F - s0Mod;

    correlate2dToShiftSpectra(
      longFft,
      blk,
      nFft,
      wmN,
      wcN,
      allShiftRe,
      allShiftIm,
      mcShiftRe,
      mcShiftIm,
      true
    );

    for (let si = 0; si < nShifts; si++) {
      const r = ((shifts[si] % 12) + 12) % 12;
      const rIdx = (12 - r) % 12;

      packAndIfftShift(allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, rIdx, nFft, zRe, zIm, plan, tw);

      const dstOff = qOff + si * nValid;
      if (needAllAcc) {
        const aOff = si * nValid;
        for (let t = 0; t < split; t++) {
          const u = t + s0Mod;
          let va = zRe[u] * invB12;
          if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
          let vm = zIm[u] * invB12;
          if (vm > 1.0) vm = 1.0; else if (vm < -1.0) vm = -1.0;
          allAcc[aOff + t] += bl * va;
          eMc[dstOff + t] = vm;
          eJoint[dstOff + t] = (wAll * va + wMcRaw * vm) * invWSum;
        }
        for (let t = split; t < F; t++) {
          const u = t - split;
          let va = zRe[u] * invB12;
          if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
          let vm = zIm[u] * invB12;
          if (vm > 1.0) vm = 1.0; else if (vm < -1.0) vm = -1.0;
          allAcc[aOff + t] += bl * va;
          eMc[dstOff + t] = vm;
          eJoint[dstOff + t] = (wAll * va + wMcRaw * vm) * invWSum;
        }
      } else {
        for (let t = 0; t < split; t++) {
          const u = t + s0Mod;
          let va = zRe[u] * invB12;
          if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
          let vm = zIm[u] * invB12;
          if (vm > 1.0) vm = 1.0; else if (vm < -1.0) vm = -1.0;
          eMc[dstOff + t] = vm;
          eJoint[dstOff + t] = (wAll * va + wMcRaw * vm) * invWSum;
        }
        for (let t = split; t < F; t++) {
          const u = t - split;
          let va = zRe[u] * invB12;
          if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
          let vm = zIm[u] * invB12;
          if (vm > 1.0) vm = 1.0; else if (vm < -1.0) vm = -1.0;
          eMc[dstOff + t] = vm;
          eJoint[dstOff + t] = (wAll * va + wMcRaw * vm) * invWSum;
        }
      }
    }
  }

  return { eJoint, eMc, allAcc: needAllAcc ? allAcc : null, blens, nBlocks, nValid, midiShorter: false };
}

/**
 * Retrieve/cache audio short-block 2D FFTs pre-scaled by `(alpha, beta, beta)` so
 * `correlate3Cue2dPrescaled(longFft, scaledBlk)` computes `alpha * all + beta * mc` in ONE
 * 12-point pitch IDFT while reusing the exact same `getTrackCircularFft2D(st, wrapPad, nFft, wmN, wcN)` cache.
 */
function getCachedAudioBlocksScaled2D(audioFeat, nFft, nBlocks, alpha, beta, cache) {
  const key = `sc:${nFft}:${nBlocks}:${Math.round(alpha * 1e4)}:${Math.round(beta * 1e4)}`;
  let hit = cache.get(key);
  if (hit) return hit;
  const base = getCachedAudioFft2D(audioFeat, nFft, nBlocks, false, cache);
  const scaleArr = (src, s) => {
    const out = new Float32Array(src.length);
    for (let i = 0; i < src.length; i++) out[i] = src[i] * s;
    return out;
  };
  const blocks = base.blocks.map((b) => ({
    s0: b.s0,
    bl: b.bl,
    all: { re: scaleArr(b.all.re, alpha), im: scaleArr(b.all.im, alpha) },
    mel: { re: scaleArr(b.mel.re, beta), im: scaleArr(b.mel.im, beta) },
    con: { re: scaleArr(b.con.re, beta), im: scaleArr(b.con.im, beta) },
  }));
  hit = { edges: base.edges, blocks };
  cache.set(key, hit);
  return hit;
}

/**
 * Single-cue circular 2D-FFT block cross-correlation computing `alpha * eAll + beta * eMc`
 * in 1 pitch IDFT + 6 IFFTs (2 shifts packed per IFFT) while sharing `circFft2dCache` with live mode.
 */
function blockCorrCircularSingleCue2D(
  audioFeat,
  st,
  nBlocks,
  edges,
  blens,
  maxBl,
  cfg,
  audioFftCache,
  alpha,
  beta
) {
  const F = st.frames;
  const minPad = F < 180 ? Math.max(22, maxBl - 1) : Math.max(38, maxBl - 1);
  const nFft = nextSmoothFft(F + minPad);
  const wrapPad = nFft - F;
  const half = nFft >> 1;
  const nFreq = half + 1;

  const shifts = cfg.shifts;
  const nShifts = shifts.length;
  const wMcRaw = cfg.wMel + cfg.wContrast;
  const wMcDenom = Math.max(wMcRaw, 1e-8);
  const wmN = cfg.wMel / wMcDenom;
  const wcN = cfg.wContrast / wMcDenom;

  const longFft = getTrackCircularFft2D(st, wrapPad, nFft, wmN, wcN);
  const shortBlocks = getCachedAudioBlocksScaled2D(audioFeat, nFft, nBlocks, alpha, beta, audioFftCache).blocks;

  const nValid = F;
  const totalSize = nBlocks * nShifts * nValid;
  const outScr = ensureCorrScratch(totalSize, 0);
  const eOut = outScr.eJoint;

  const { plan, tw, allShiftRe, allShiftIm, zRe, zIm } = getFftScratch(nFft);

  for (let q = 0; q < nBlocks; q++) {
    const s0 = edges[q];
    const bl = blens[q];
    const blk = shortBlocks[q];
    const invB12 = 1.0 / (12.0 * nFft * Math.max(bl, 1));
    const qOff = q * nShifts * nValid;
    const s0Mod = s0 % F;
    const split = F - s0Mod;

    correlate3Cue2dPrescaled(
      longFft.all.re, longFft.all.im,
      longFft.mel.re, longFft.mel.im,
      longFft.con.re, longFft.con.im,
      blk.all.re, blk.all.im,
      blk.mel.re, blk.mel.im,
      blk.con.re, blk.con.im,
      half, nFreq, allShiftRe, allShiftIm
    );

    for (let si = 0; si < nShifts; si += 2) {
      const rA = ((shifts[si] % 12) + 12) % 12;
      const rIdxA = (12 - rA) % 12;
      const hasB = si + 1 < nShifts;
      const rIdxB = hasB ? (12 - (((shifts[si + 1] % 12) + 12) % 12)) % 12 : -1;

      packAndIfftTwoShifts(allShiftRe, allShiftIm, rIdxA, rIdxB, nFft, zRe, zIm, plan, tw);

      const dstA = qOff + si * nValid;
      if (hasB) {
        const dstB = dstA + nValid;
        for (let t = 0; t < split; t++) {
          const u = t + s0Mod;
          let va = zRe[u] * invB12;
          if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
          let vb = zIm[u] * invB12;
          if (vb > 1.0) vb = 1.0; else if (vb < -1.0) vb = -1.0;
          eOut[dstA + t] = va;
          eOut[dstB + t] = vb;
        }
        for (let t = split; t < F; t++) {
          const u = t - split;
          let va = zRe[u] * invB12;
          if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
          let vb = zIm[u] * invB12;
          if (vb > 1.0) vb = 1.0; else if (vb < -1.0) vb = -1.0;
          eOut[dstA + t] = va;
          eOut[dstB + t] = vb;
        }
      } else {
        for (let t = 0; t < split; t++) {
          let va = zRe[t + s0Mod] * invB12;
          if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
          eOut[dstA + t] = va;
        }
        for (let t = split; t < F; t++) {
          let va = zRe[t - split] * invB12;
          if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
          eOut[dstA + t] = va;
        }
      }
    }
  }

  return { eOut, blens, nBlocks, nValid };
}

function blockCorrJointAndMc(
  audioFeat,
  st,
  nBlocks,
  cfg,
  audioFftCache,
  needAllAcc = false,
  circular = false
) {
  const ta = audioFeat.frames;
  const tm = st.frames;
  const nShifts = cfg.shifts.length;

  if (circular && nShifts > 2 && ta >= 4 && tm >= 4) {
    const edges = makeBlockEdges(ta, nBlocks);
    const blens = new Int32Array(nBlocks);
    let maxBl = 0;
    for (let q = 0; q < nBlocks; q++) {
      const bl = edges[q + 1] - edges[q];
      blens[q] = bl;
      if (bl > maxBl) maxBl = bl;
    }
    return blockCorrCircular2D(audioFeat, st, nBlocks, edges, blens, maxBl, cfg, audioFftCache, needAllAcc);
  }

  const shortLen = Math.min(ta, tm);
  const longLen = Math.max(ta, tm);
  const midiShorter = tm <= ta;

  if (shortLen < 4 || nShifts === 0) {
    const z = new Float32Array(Math.max(nShifts, 1));
    return {
      eJoint: z,
      eMc: z,
      allAcc: needAllAcc ? new Float64Array(Math.max(nShifts, 1)) : null,
      blens: Int32Array.from([Math.max(shortLen, 1)]),
      nBlocks: 1,
      nValid: 1,
      midiShorter,
    };
  }

  const nValid = longLen - shortLen + 1;
  const edges = makeBlockEdges(shortLen, nBlocks);
  const blens = new Int32Array(nBlocks);
  let maxBl = 0;
  for (let q = 0; q < nBlocks; q++) {
    const bl = edges[q + 1] - edges[q];
    blens[q] = bl;
    if (bl > maxBl) maxBl = bl;
  }

  if (nShifts <= 2) {
    const nFft = nextPow2(longLen);
    return blockCorrFallback1D(audioFeat, st, nBlocks, edges, blens, nValid, nFft, midiShorter, cfg, needAllAcc);
  }

  // Long audio path: Overlap-Save fixed N=512 keeps track block FFTs inside 74 KB scratch (O(L) scaling)
  if (midiShorter && longLen > OS_NFFT && maxBl <= OS_MAX_BL) {
    const step = maxBl <= OS_MAX_BL_SHORT ? OS_STEP_SHORT : OS_STEP;
    const audioChunks = getCachedAudioOverlapSaveChunks(audioFeat, audioFftCache, step);
    return blockCorrOverlapSave2D(audioChunks, st, edges, blens, nBlocks, nValid, cfg, needAllAcc, step);
  }

  const nFft = nextSmoothFft(longLen);
  if (midiShorter) {
    const longFft = getCachedAudioFft2D(audioFeat, nFft, nBlocks, true, audioFftCache);
    return blockCorrFrom2DFfts(longFft, null, st, edges, blens, nBlocks, nValid, nFft, true, cfg, needAllAcc);
  }

  const wMcDenom = Math.max(cfg.wMel + cfg.wContrast, 1e-8);
  const longFft = getTrackFullFft2D(st, nFft, cfg.wMel / wMcDenom, cfg.wContrast / wMcDenom);
  const shortBlocks = getCachedAudioFft2D(audioFeat, nFft, nBlocks, false, audioFftCache).blocks;
  return blockCorrFrom2DFfts(longFft, shortBlocks, null, edges, blens, nBlocks, nValid, nFft, false, cfg, needAllAcc);
}

function filterConfirmedShiftPath(pathShifts, pathEmits, domShift, modGain, minGain, minEmit) {
  if (modGain < minGain) return [domShift];
  const kept = [];
  for (let q = 0; q < pathShifts.length; q++) {
    if (pathEmits[q] >= minEmit) kept.push(pathShifts[q]);
  }
  if (kept.length === 0) return [domShift];
  return compressShiftPath(kept);
}

/**
 * Exact Viterbi DP across all global time lags L0 simultaneously.
 * Uses sequential-memory outer-shift/inner-lag loops and reusable scratch buffers.
 */
function viterbiAllLags(
  E,
  nBlocks,
  shifts,
  nValid,
  penalty,
  useSegmentRobust = false,
  segmentRobustWeight = 0.35,
  backtrack = true,
  minDisplayGain = 0.035,
  minDisplayEmit = 0.32
) {
  const nShifts = shifts.length;
  const strideQ = nShifts * nValid;

  if (nBlocks === 1) {
    let bestVal = -1e9;
    let bestSi = 0;
    let bestLag = 0;
    for (let si = 0; si < nShifts; si++) {
      const off = si * nValid;
      for (let lag = 0; lag < nValid; lag++) {
        const v = E[off + lag];
        if (v > bestVal) {
          bestVal = v;
          bestSi = si;
          bestLag = lag;
        }
      }
    }
    const sh = shifts[bestSi];
    return { score: bestVal, dominantShift: sh, bestLag, pathShifts: [sh], confirmedPath: [sh], modGain: 0.0 };
  }

  let bestTotal = -1e9;
  let lastSi = 0;
  let bestLag = 0;

  if (nShifts === 12) {
    // Zero-dp, 1-pass register-resident 12-shift Viterbi with branchless Math.max (ARM64 fmax)
    // and 256-lag L1d tiling for long recordings (~2.1x-2.6x faster, bit-exact).
    const o1 = nValid, o2 = nValid * 2, o3 = nValid * 3, o4 = nValid * 4, o5 = nValid * 5;
    const o6 = nValid * 6, o7 = nValid * 7, o8 = nValid * 8, o9 = nValid * 9, o10 = nValid * 10, o11 = nValid * 11;
    if (nBlocks === 2) {
      const qOff = strideQ;
      const e1 = qOff + o1, e2 = qOff + o2, e3 = qOff + o3, e4 = qOff + o4, e5 = qOff + o5;
      const e6 = qOff + o6, e7 = qOff + o7, e8 = qOff + o8, e9 = qOff + o9, e10 = qOff + o10, e11 = qOff + o11;
      for (let lag = 0; lag < nValid; lag++) {
        let d0 = E[lag], d1 = E[o1 + lag], d2 = E[o2 + lag], d3 = E[o3 + lag];
        let d4 = E[o4 + lag], d5 = E[o5 + lag], d6 = E[o6 + lag], d7 = E[o7 + lag];
        let d8 = E[o8 + lag], d9 = E[o9 + lag], d10 = E[o10 + lag], d11 = E[o11 + lag];
        const jp = Math.max(Math.max(d0, d1, d2, d3), Math.max(d4, d5, d6, d7), Math.max(d8, d9, d10, d11)) - penalty;
        d0 = E[qOff + lag] + Math.max(d0, jp); d1 = E[e1 + lag] + Math.max(d1, jp);
        d2 = E[e2 + lag] + Math.max(d2, jp); d3 = E[e3 + lag] + Math.max(d3, jp);
        d4 = E[e4 + lag] + Math.max(d4, jp); d5 = E[e5 + lag] + Math.max(d5, jp);
        d6 = E[e6 + lag] + Math.max(d6, jp); d7 = E[e7 + lag] + Math.max(d7, jp);
        d8 = E[e8 + lag] + Math.max(d8, jp); d9 = E[e9 + lag] + Math.max(d9, jp);
        d10 = E[e10 + lag] + Math.max(d10, jp); d11 = E[e11 + lag] + Math.max(d11, jp);
        const lMax = Math.max(Math.max(d0, d1, d2, d3), Math.max(d4, d5, d6, d7), Math.max(d8, d9, d10, d11));
        if (lMax > bestTotal) {
          bestTotal = lMax;
          bestLag = lag;
          if (d0 === lMax) lastSi = 0; else if (d1 === lMax) lastSi = 1; else if (d2 === lMax) lastSi = 2;
          else if (d3 === lMax) lastSi = 3; else if (d4 === lMax) lastSi = 4; else if (d5 === lMax) lastSi = 5;
          else if (d6 === lMax) lastSi = 6; else if (d7 === lMax) lastSi = 7; else if (d8 === lMax) lastSi = 8;
          else if (d9 === lMax) lastSi = 9; else if (d10 === lMax) lastSi = 10; else lastSi = 11;
        }
      }
    } else {
      const tile = nValid > 512 && nBlocks >= 4 ? 256 : nValid;
      for (let l0 = 0; l0 < nValid; l0 += tile) {
        const lEnd = l0 + tile < nValid ? l0 + tile : nValid;
        for (let lag = l0; lag < lEnd; lag++) {
          let d0 = E[lag], d1 = E[o1 + lag], d2 = E[o2 + lag], d3 = E[o3 + lag];
          let d4 = E[o4 + lag], d5 = E[o5 + lag], d6 = E[o6 + lag], d7 = E[o7 + lag];
          let d8 = E[o8 + lag], d9 = E[o9 + lag], d10 = E[o10 + lag], d11 = E[o11 + lag];
          for (let q = 1, qOff = strideQ; q < nBlocks; q++, qOff += strideQ) {
            const jp = Math.max(Math.max(d0, d1, d2, d3), Math.max(d4, d5, d6, d7), Math.max(d8, d9, d10, d11)) - penalty;
            d0 = E[qOff + lag] + Math.max(d0, jp); d1 = E[qOff + o1 + lag] + Math.max(d1, jp);
            d2 = E[qOff + o2 + lag] + Math.max(d2, jp); d3 = E[qOff + o3 + lag] + Math.max(d3, jp);
            d4 = E[qOff + o4 + lag] + Math.max(d4, jp); d5 = E[qOff + o5 + lag] + Math.max(d5, jp);
            d6 = E[qOff + o6 + lag] + Math.max(d6, jp); d7 = E[qOff + o7 + lag] + Math.max(d7, jp);
            d8 = E[qOff + o8 + lag] + Math.max(d8, jp); d9 = E[qOff + o9 + lag] + Math.max(d9, jp);
            d10 = E[qOff + o10 + lag] + Math.max(d10, jp); d11 = E[qOff + o11 + lag] + Math.max(d11, jp);
          }
          const lMax = Math.max(Math.max(d0, d1, d2, d3), Math.max(d4, d5, d6, d7), Math.max(d8, d9, d10, d11));
          if (lMax > bestTotal) {
            bestTotal = lMax;
            bestLag = lag;
            if (d0 === lMax) lastSi = 0; else if (d1 === lMax) lastSi = 1; else if (d2 === lMax) lastSi = 2;
            else if (d3 === lMax) lastSi = 3; else if (d4 === lMax) lastSi = 4; else if (d5 === lMax) lastSi = 5;
            else if (d6 === lMax) lastSi = 6; else if (d7 === lMax) lastSi = 7; else if (d8 === lMax) lastSi = 8;
            else if (d9 === lMax) lastSi = 9; else if (d10 === lMax) lastSi = 10; else lastSi = 11;
          }
        }
      }
    }
  } else {
    const scr = ensureViterbiScratch(strideQ, nBlocks, nShifts, nValid, backtrack);
    let dp = scr.dp;
    for (let i = 0; i < strideQ; i++) dp[i] = E[i];
    let nextDp = scr.nextDp;
    const bestPrevVal = scr.bestPrevVal;
    for (let q = 1; q < nBlocks; q++) {
      for (let lag = 0; lag < nValid; lag++) bestPrevVal[lag] = dp[lag];
      for (let si = 1; si < nShifts; si++) {
        const sOff = si * nValid;
        for (let lag = 0; lag < nValid; lag++) {
          const v = dp[sOff + lag];
          if (v > bestPrevVal[lag]) bestPrevVal[lag] = v;
        }
      }
      for (let lag = 0; lag < nValid; lag++) bestPrevVal[lag] -= penalty;

      const qOff = q * strideQ;
      for (let si = 0; si < nShifts; si++) {
        const sOff = si * nValid;
        const eOff = qOff + sOff;
        for (let lag = 0; lag < nValid; lag++) {
          const stayVal = dp[sOff + lag];
          const jumpVal = bestPrevVal[lag];
          nextDp[sOff + lag] = E[eOff + lag] + (stayVal >= jumpVal ? stayVal : jumpVal);
        }
      }
      const tmp = dp;
      dp = nextDp;
      nextDp = tmp;
    }
    for (let si = 0; si < nShifts; si++) {
      const sOff = si * nValid;
      for (let lag = 0; lag < nValid; lag++) {
        const v = dp[sOff + lag];
        if (v > bestTotal) {
          bestTotal = v;
          lastSi = si;
          bestLag = lag;
        }
      }
    }
  }

  if (!backtrack) {
    const sh = shifts[lastSi];
    return { score: bestTotal / nBlocks, dominantShift: sh, bestLag, pathShifts: [sh], confirmedPath: [sh], modGain: 0.0 };
  }

  const scr = ensureViterbiScratch(0, nBlocks, nShifts, 0, true);

  // Exact single-lag Float64 Viterbi backtrack only on the winning `bestLag` column (nBlocks * nShifts ops).
  let mDp = scr.miniDp;
  let mNext = scr.miniNext;
  const mBack = scr.miniBack;
  for (let si = 0; si < nShifts; si++) {
    mDp[si] = E[si * nValid + bestLag];
    mBack[si] = si;
  }
  for (let q = 1; q < nBlocks; q++) {
    let bestP = mDp[0];
    let bestPi = 0;
    for (let si = 1; si < nShifts; si++) {
      if (mDp[si] > bestP) {
        bestP = mDp[si];
        bestPi = si;
      }
    }
    const jumpVal = bestP - penalty;
    const qOff = q * strideQ + bestLag;
    const bOff = q * nShifts;
    for (let si = 0; si < nShifts; si++) {
      const stayVal = mDp[si];
      const em = E[qOff + si * nValid];
      if (stayVal >= jumpVal) {
        mNext[si] = em + stayVal;
        mBack[bOff + si] = si;
      } else {
        mNext[si] = em + jumpVal;
        mBack[bOff + si] = bestPi;
      }
    }
    const tmp = mDp;
    mDp = mNext;
    mNext = tmp;
  }
  let exactBestTotal = -1e9;
  let exactLastSi = 0;
  for (let si = 0; si < nShifts; si++) {
    if (mDp[si] > exactBestTotal) {
      exactBestTotal = mDp[si];
      exactLastSi = si;
    }
  }
  const rawScore = exactBestTotal / nBlocks;

  const pathIdx = new Int8Array(nBlocks);
  let curr = exactLastSi;
  for (let q = nBlocks - 1; q >= 0; q--) {
    pathIdx[q] = curr;
    curr = mBack[q * nShifts + curr];
  }

  const pathShifts = new Array(nBlocks);
  const pathEmits = new Array(nBlocks);
  let nSwitches = 0;
  const shiftWeight = new Map();

  for (let q = 0; q < nBlocks; q++) {
    const si = pathIdx[q];
    const sh = shifts[si];
    const em = E[q * strideQ + si * nValid + bestLag];
    pathShifts[q] = sh;
    pathEmits[q] = em;
    if (q > 0 && si !== pathIdx[q - 1]) nSwitches++;
    shiftWeight.set(sh, (shiftWeight.get(sh) || 0.0) + Math.max(em, 0.0) + 1e-6);
  }

  let bestConst = -1e9;
  for (let si = 0; si < nShifts; si++) {
    let acc = 0.0;
    const sOff = si * nValid + bestLag;
    for (let q = 0; q < nBlocks; q++) acc += E[q * strideQ + sOff];
    const mean = acc / nBlocks;
    if (mean > bestConst) bestConst = mean;
  }
  const modGain = Math.max(0.0, rawScore - bestConst);

  let domShift = pathShifts[0];
  let bestW = -1;
  for (const [sh, w] of shiftWeight.entries()) {
    if (w > bestW) {
      bestW = w;
      domShift = sh;
    }
  }

  const confirmedPath = filterConfirmedShiftPath(
    pathShifts,
    pathEmits,
    domShift,
    modGain,
    minDisplayGain,
    minDisplayEmit
  );

  let finalScore = rawScore;
  if (useSegmentRobust && segmentRobustWeight > 0.0 && nBlocks >= 3) {
    const sortedEmits = pathEmits.slice().sort((a, b) => a - b);
    let sum = 0.0;
    for (let i = 1; i < sortedEmits.length; i++) sum += sortedEmits[i];
    const robEmit = sum / (sortedEmits.length - 1);
    const robScore = robEmit - (penalty * nSwitches) / nBlocks;
    finalScore = (1.0 - segmentRobustWeight) * rawScore + segmentRobustWeight * robScore;
  }

  return { score: finalScore, dominantShift: domShift, bestLag, pathShifts, confirmedPath, modGain };
}

/**
 * Compress consecutive identical shifts: e.g. [0, 0, 2, 2, 4] -> [0, 2, 4].
 */
export function compressShiftPath(pathShifts) {
  if (!pathShifts || pathShifts.length === 0) return [];
  const out = [pathShifts[0]];
  for (let i = 1; i < pathShifts.length; i++) {
    if (pathShifts[i] !== out[out.length - 1]) out.push(pathShifts[i]);
  }
  return out;
}

/**
 * Apply per-block circular pitch shifts to pitch-major chroma [12 * totalFrames].
 * Used by Stage 2 DTW to de-modulate multi-key clips along the recovered Viterbi path.
 */
export function applyPiecewiseShift(chroma, totalFrames, blockShifts, negate = false) {
  const nBlocks = blockShifts.length;
  if (nBlocks <= 1 || totalFrames === 0) return chroma;

  const out = new Float32Array(12 * totalFrames);
  const edges = makeBlockEdges(totalFrames, nBlocks);

  for (let q = 0; q < nBlocks; q++) {
    const s0 = edges[q];
    const s1 = edges[q + 1];
    if (s1 <= s0) continue;
    const sh = negate ? -blockShifts[q] : blockShifts[q];
    const r = ((sh % 12) + 12) % 12;
    for (let p = 0; p < 12; p++) {
      const srcP = (p - r + 12) % 12;
      const srcOff = srcP * totalFrames;
      const dstOff = p * totalFrames;
      for (let t = s0; t < s1; t++) {
        out[dstOff + t] = chroma[srcOff + t];
      }
    }
  }
  return out;
}

function segmentRobustScore(audioFeat, mStretched, shift, lag, midiShorter, cfg) {
  const ta = audioFeat.frames;
  const tm = mStretched.frames;
  const L = Math.min(ta, tm);
  const r = ((shift % 12) + 12) % 12;
  const wSum = Math.max(cfg.wAll + cfg.wMel + cfg.wContrast, 1e-8);

  const frameSim = new Float32Array(L);
  const aStart = midiShorter ? lag : 0;
  const mStart = midiShorter ? 0 : lag;

  for (let t = 0; t < L; t++) {
    const at = aStart + t;
    const mt = mStart + t;
    let sAll = 0.0;
    let sMel = 0.0;
    let sCon = 0.0;
    for (let p = 0; p < 12; p++) {
      const mp = (p - r + 12) % 12;
      sAll += audioFeat.allCorr[p * ta + at] * mStretched.weighted[mp * tm + mt];
      sMel += audioFeat.melodyCorr[p * ta + at] * mStretched.melody[mp * tm + mt];
      sCon += audioFeat.melodyContrast[p * ta + at] * mStretched.contrast[mp * tm + mt];
    }
    frameSim[t] = (cfg.wAll * sAll + cfg.wMel * sMel + cfg.wContrast * sCon) / wSum;
  }

  const nSeg = cfg.nSegments;
  if (L < nSeg * 4 || nSeg < 2) {
    let mean = 0.0;
    for (let t = 0; t < L; t++) mean += frameSim[t];
    return mean / Math.max(L, 1);
  }

  const segMeans = [];
  for (let i = 0; i < nSeg; i++) {
    const s0 = Math.floor((i * L) / nSeg);
    const s1 = Math.floor(((i + 1) * L) / nSeg);
    if (s1 <= s0) continue;
    let acc = 0.0;
    for (let t = s0; t < s1; t++) acc += frameSim[t];
    segMeans.push(acc / (s1 - s0));
  }
  if (segMeans.length < 2) return segMeans[0] ?? 0.0;

  segMeans.sort((a, b) => a - b);
  let sum = 0.0;
  for (let i = 1; i < segMeans.length; i++) sum += segMeans[i];
  return sum / (segMeans.length - 1);
}

/**
 * Evaluate a single (track, rate) pair and update best-tracking accumulator object.
 */
const multiRateCorrScratch = {
  nRates: 0,
  caps: [],
  eJoints: [],
  eMcs: [],
};

function ensureMultiRateCorrScratch(nRates, sizes) {
  while (multiRateCorrScratch.eJoints.length < nRates) {
    multiRateCorrScratch.caps.push(0);
    multiRateCorrScratch.eJoints.push(new Float32Array(0));
    multiRateCorrScratch.eMcs.push(new Float32Array(0));
  }
  for (let ri = 0; ri < nRates; ri++) {
    if (sizes[ri] > multiRateCorrScratch.caps[ri]) {
      multiRateCorrScratch.caps[ri] = sizes[ri];
      multiRateCorrScratch.eJoints[ri] = new Float32Array(sizes[ri]);
      multiRateCorrScratch.eMcs[ri] = new Float32Array(sizes[ri]);
    }
  }
  return multiRateCorrScratch;
}

/**
 * Stretch a single audio feature object by `1 / rate` (mathematically equivalent to
 * stretching all templates by `rate`, while keeping every track at canonical `rate = 1.0`
 * so track block 2D-FFTs and circular caches are computed ONCE across all candidate tempo rates).
 *
 * When `|rate - 1.0| > 0.14` (large BPM shift, e.g. slow 60..140 BPM or fast 195..245 BPM),
 * recomputes `melodyContrast` on the tempo-normalized timeline so its 0.75 s (~2-beat) window
 * stays matched to the 165 BPM template's beat scale.
 */
function getStretchedAudioFeat(audioFeat, rate, audioStretchCache, includeDtw = false) {
  const key = Math.round(rate * 1000);
  if (key === 1000) return audioFeat;
  let hit = audioStretchCache ? audioStretchCache.get(key) : null;
  if (hit) {
    if (includeDtw && !hit.dtwStretched && audioFeat.dtwChroma && audioFeat.dtwChroma.length === 12 * audioFeat.frames) {
      const invRate = 1.0 / rate;
      const d = stretch2d(audioFeat.dtwChroma, audioFeat.frames, invRate);
      hit.dtwChroma = normalizeFramewise(filterTopKChroma(d.data, d.frames, 3), d.frames);
      hit.dtwStretched = true;
    }
    return hit;
  }
  const invRate = 1.0 / rate;
  const a = stretch2d(audioFeat.allCorr, audioFeat.frames, invRate);
  const m = stretch2d(audioFeat.melodyCorr, audioFeat.frames, invRate);
  let cData;
  if (Math.abs(rate - 1.0) > 0.14 && m.frames >= 8) {
    const contrastWin = Math.max(5, Math.round(0.75 * POOLED_FPS) | 1);
    cData = localContrastChroma(m.data, m.frames, contrastWin);
  } else {
    cData = stretch2d(audioFeat.melodyContrast, audioFeat.frames, invRate).data;
  }
  let dtwChroma = audioFeat.dtwChroma;
  let dtwStretched = false;
  if (includeDtw && audioFeat.dtwChroma && audioFeat.dtwChroma.length === 12 * audioFeat.frames) {
    const d = stretch2d(audioFeat.dtwChroma, audioFeat.frames, invRate);
    dtwChroma = normalizeFramewise(filterTopKChroma(d.data, d.frames, 3), d.frames);
    dtwStretched = true;
  }
  hit = {
    allCorr: a.data,
    melodyCorr: m.data,
    melodyContrast: cData,
    dtwChroma,
    dtwStretched,
    frames: a.frames,
    durationSec: a.frames / POOLED_FPS,
  };
  if (audioStretchCache) audioStretchCache.set(key, hit);
  return hit;
}

/**
 * Compute single-block full-clip `all_corr` best shift lazily (only for Stage 2 shortlist tracks).
 * Uses audio-side tempo alignment (`st = rate 1.0`), 2-shift-packed IFFTs (6 instead of 12),
 * 2x time-pooling for long audio (`ta > 512`) to avoid giant per-worker N=2560 FFTs, and caches
 * the audio `all` FFT per `nFft`.
 */
function computeBestAllShift(audioFeat, track, rate, cfg, circular = false, audioAllFftCache = null, audioStretchCache = null) {
  const effRate = rate || 1.0;
  const baseAudio = Math.abs(effRate - 1.0) > 0.03 ? getStretchedAudioFeat(audioFeat, effRate, audioStretchCache) : audioFeat;
  const usePool2 = !circular && baseAudio.frames > 512 && track.frames >= 32;
  const st = getStretchedTrack(usePool2 ? getPooledTrack(track) : track, 1.0);
  const ta = usePool2 ? (baseAudio.frames >> 1) : baseAudio.frames;
  const aAll = usePool2 ? pool2Chroma(baseAudio.allCorr, baseAudio.frames) : baseAudio.allCorr;
  let mWeighted = st.weighted;
  let tm = st.frames;
  if (circular && ta <= tm) {
    const dbl = new Float32Array(12 * tm * 2);
    for (let p = 0; p < 12; p++) {
      const sOff = p * tm;
      const dOff = p * tm * 2;
      dbl.set(st.weighted.subarray(sOff, sOff + tm), dOff);
      dbl.set(st.weighted.subarray(sOff, sOff + tm), dOff + tm);
    }
    mWeighted = dbl;
    tm = tm * 2;
  }
  const shortLen = Math.min(ta, tm);
  const longLen = Math.max(ta, tm);
  if (shortLen < 4 || cfg.shifts.length === 0) return 0;
  const midiShorter = tm <= ta;
  const nValid = circular && !midiShorter ? st.frames : longLen - shortLen + 1;
  const nFft = nextSmoothFft(longLen);
  const half = nFft >> 1;
  const nFreq = half + 1;
  const cacheKey = `${nFft}:${Math.round(effRate * 1000)}:${usePool2 ? 1 : 0}`;
  let audioAllFft = audioAllFftCache ? audioAllFftCache.get(cacheKey) : null;
  if (!audioAllFft) {
    audioAllFft = fftPitchRows2DHalf(aAll, ta, nFft, 0, ta);
    if (audioAllFftCache) audioAllFftCache.set(cacheKey, audioAllFft);
  }
  const midiAllFft = fftPitchRows2DHalf(mWeighted, tm, nFft, 0, tm);
  const longAll = midiShorter ? audioAllFft : midiAllFft;
  const shortAll = midiShorter ? midiAllFft : audioAllFft;

  const { plan, tw, allShiftRe, allShiftIm, zRe, zIm } = getFftScratch(nFft);
  correlateSingleCue2d(longAll.re, longAll.im, shortAll.re, shortAll.im, half, nFreq, allShiftRe, allShiftIm);

  let bestVal = -1e9;
  let bestShift = cfg.shifts[0];
  const nShifts = cfg.shifts.length;
  for (let si = 0; si < nShifts; si += 2) {
    const rA = ((cfg.shifts[si] % 12) + 12) % 12;
    const rIdxA = midiShorter ? rA : (12 - rA) % 12;
    const hasB = si + 1 < nShifts;
    const rIdxB = hasB ? (midiShorter ? (((cfg.shifts[si + 1] % 12) + 12) % 12) : (12 - (((cfg.shifts[si + 1] % 12) + 12) % 12)) % 12) : -1;
    packAndIfftTwoShifts(allShiftRe, allShiftIm, rIdxA, rIdxB, nFft, zRe, zIm, plan, tw);
    for (let t = 0; t < nValid; t++) {
      if (zRe[t] > bestVal) {
        bestVal = zRe[t];
        bestShift = cfg.shifts[si];
      }
    }
    if (hasB) {
      for (let t = 0; t < nValid; t++) {
        if (zIm[t] > bestVal) {
          bestVal = zIm[t];
          bestShift = cfg.shifts[si + 1];
        }
      }
    }
  }
  return bestShift;
}

/**
 * Evaluate a single track (at rate=1.0) against multiple audio-stretched anchor rates in one pass:
 * computes each track block's 2D-FFT and pre-scales (wmN, wcN) ONLY ONCE across all rates!
 */
function evalTrackMultiRateAudioStretched(
  audioFeatsByR,
  rates,
  track,
  cfg,
  state,
  audioFftCachesByR
) {
  const nRates = rates.length;
  const st = getStretchedTrack(track, 1.0);
  const tm = st.frames;
  const shifts = cfg.shifts;
  const nShifts = shifts.length;

  let minTaR = Infinity;
  let maxTaR = 0;
  for (let ri = 0; ri < nRates; ri++) {
    const taR = audioFeatsByR[ri].frames;
    if (taR < minTaR) minTaR = taR;
    if (taR > maxTaR) maxTaR = taR;
  }

  // Fallback to per-rate evaluation when any rate makes stretched audio shorter than template
  // (e.g. slow BPM < 1 loop recorded) -> automatically switches those rates to circular alignment!
  if (nShifts <= 2 || tm > minTaR || tm < 4) {
    for (let ri = 0; ri < nRates; ri++) {
      const isCirc = Boolean(cfg.partialLoopTemplates && audioFeatsByR[ri].frames < tm && nShifts > 2);
      evalRateIntoBest(
        audioFeatsByR[ri],
        track,
        1.0,
        cfg,
        true,
        audioFftCachesByR[ri],
        null,
        state,
        false,
        isCirc,
        true,
        rates[ri]
      );
    }
    return;
  }

  const nBlocks = chooseBlockCount(tm, cfg, null);
  const edges = makeBlockEdges(tm, nBlocks);
  const blens = new Int32Array(nBlocks);
  let maxBl = 0;
  for (let q = 0; q < nBlocks; q++) {
    const bl = edges[q + 1] - edges[q];
    blens[q] = bl;
    if (bl > maxBl) maxBl = bl;
  }

  const wMcRaw = cfg.wMel + cfg.wContrast;
  const wMcDenom = Math.max(wMcRaw, 1e-8);
  const wmN = cfg.wMel / wMcDenom;
  const wcN = cfg.wContrast / wMcDenom;
  const wSum = Math.max(cfg.wAll + wMcRaw, 1e-8);
  const invWSum = 1.0 / wSum;
  const wAll = cfg.wAll;

  const nValids = new Int32Array(nRates);
  const sizes = new Int32Array(nRates);
  for (let ri = 0; ri < nRates; ri++) {
    nValids[ri] = audioFeatsByR[ri].frames - tm + 1;
    sizes[ri] = nBlocks * nShifts * nValids[ri];
  }
  const scr = ensureMultiRateCorrScratch(nRates, sizes);
  const eJoints = scr.eJoints;
  const eMcs = scr.eMcs;

  const useOverlapSave = maxTaR > OS_NFFT && maxBl <= OS_MAX_BL;
  if (!useOverlapSave) {
    const nFft = nextSmoothFft(maxTaR);
    const nBins12 = ((nFft >> 1) + 1) * 12;
    const audioFfts = new Array(nRates);
    for (let ri = 0; ri < nRates; ri++) {
      audioFfts[ri] = getCachedAudioFft2D(audioFeatsByR[ri], nFft, nBlocks, true, audioFftCachesByR[ri]);
    }
    const { plan, tw, allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, zRe, zIm, shortBlk } = getFftScratch(nFft);

    for (let q = 0; q < nBlocks; q++) {
      const s0 = edges[q];
      const bl = blens[q];
      const blk = fillTrackBlock2D(st, nFft, s0, bl, shortBlk);
      const smRe = blk.mel.re, smIm = blk.mel.im, scRe = blk.con.re, scIm = blk.con.im;
      for (let i = 0; i < nBins12; i++) {
        smRe[i] *= wmN; smIm[i] *= wmN;
        scRe[i] *= wcN; scIm[i] *= wcN;
      }
      const invB12 = 1.0 / (12.0 * nFft * Math.max(bl, 1));

      for (let ri = 0; ri < nRates; ri++) {
        const nValid = nValids[ri];
        const eJoint = eJoints[ri];
        const eMc = eMcs[ri];
        const qOff = q * nShifts * nValid;
        correlate2dToShiftSpectra(audioFfts[ri], blk, nFft, wmN, wcN, allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, true);

        for (let si = 0; si < nShifts; si++) {
          const r = ((shifts[si] % 12) + 12) % 12;
          packAndIfftShift(allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, r, nFft, zRe, zIm, plan, tw);
          const dstOff = qOff + si * nValid;
          for (let t = 0; t < nValid; t++) {
            let va = zRe[s0 + t] * invB12;
            if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
            let vm = zIm[s0 + t] * invB12;
            if (vm > 1.0) vm = 1.0; else if (vm < -1.0) vm = -1.0;
            eMc[dstOff + t] = vm;
            eJoint[dstOff + t] = (wAll * va + wMcRaw * vm) * invWSum;
          }
        }
      }
    }
  } else {
    const step = maxBl <= OS_MAX_BL_SHORT ? OS_STEP_SHORT : OS_STEP;
    const chunksByR = new Array(nRates);
    for (let ri = 0; ri < nRates; ri++) {
      chunksByR[ri] = getCachedAudioOverlapSaveChunks(audioFeatsByR[ri], audioFftCachesByR[ri], step, OS_NFFT);
    }
    const { plan, tw, allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, zRe, zIm, shortBlk } = getFftScratch(OS_NFFT);
    const nBins12 = ((OS_NFFT >> 1) + 1) * 12;

    for (let q = 0; q < nBlocks; q++) {
      const s0 = edges[q];
      const bl = blens[q];
      const blk = fillTrackBlock2D(st, OS_NFFT, s0, bl, shortBlk);
      const smRe = blk.mel.re, smIm = blk.mel.im, scRe = blk.con.re, scIm = blk.con.im;
      for (let i = 0; i < nBins12; i++) {
        smRe[i] *= wmN; smIm[i] *= wmN;
        scRe[i] *= wcN; scIm[i] *= wcN;
      }
      const invB12 = 1.0 / (12.0 * OS_NFFT * Math.max(bl, 1));

      for (let ri = 0; ri < nRates; ri++) {
        const nValid = nValids[ri];
        const eJoint = eJoints[ri];
        const eMc = eMcs[ri];
        const qOff = q * nShifts * nValid;
        const audioChunks = chunksByR[ri];
        const nChunks = audioChunks.length;
        const uStart = s0;
        const uEnd = s0 + nValid - 1;
        const cFirst = Math.floor(uStart / step);
        const cLast = Math.min(nChunks - 1, Math.floor(uEnd / step));

        for (let c = cFirst; c <= cLast; c++) {
          const chunk = audioChunks[c];
          const cStart = chunk.start;
          const cEndExcl = cStart + step;
          const gFrom = uStart > cStart ? uStart : cStart;
          const gToExcl = uEnd + 1 < cEndExcl ? uEnd + 1 : cEndExcl;
          const span = gToExcl - gFrom;
          if (span <= 0) continue;

          const tDst0 = gFrom - s0;
          const localSrc0 = gFrom - cStart;
          correlate2dToShiftSpectra(chunk, blk, OS_NFFT, wmN, wcN, allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, true);

          for (let si = 0; si < nShifts; si++) {
            const r = ((shifts[si] % 12) + 12) % 12;
            packAndIfftShift(allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, r, OS_NFFT, zRe, zIm, plan, tw);
            const dstOff = qOff + si * nValid + tDst0;
            for (let j = 0; j < span; j++) {
              let va = zRe[localSrc0 + j] * invB12;
              if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
              let vm = zIm[localSrc0 + j] * invB12;
              if (vm > 1.0) vm = 1.0; else if (vm < -1.0) vm = -1.0;
              eMc[dstOff + j] = vm;
              eJoint[dstOff + j] = (wAll * va + wMcRaw * vm) * invWSum;
            }
          }
        }
      }
    }
  }

  // Run exact All-Lag Block-Viterbi for each rate
  const minGain = cfg.modulationDisplayMinGain ?? 0.035;
  const minEmit = cfg.modulationDisplayMinEmit ?? 0.32;
  for (let ri = 0; ri < nRates; ri++) {
    const nValid = nValids[ri];
    const vj = viterbiAllLags(
      eJoints[ri],
      nBlocks,
      shifts,
      nValid,
      cfg.modulationPenalty,
      nBlocks >= 3,
      cfg.segmentRobustWeight,
      true,
      minGain,
      minEmit
    );
    if (vj.score > state.bestJoint) {
      state.bestJoint = vj.score;
      state.bestJointShift = vj.dominantShift;
      state.bestJointPath = vj.pathShifts;
      state.bestConfirmedPath = vj.confirmedPath;
      state.bestModGain = vj.modGain;
      state.bestMidiShorter = true;
      state.bestRate = rates[ri];
      state.bestFixedLag = vj.bestLag;
      if (nBlocks === 1) state.bestFixedRateObj = st;
    }
    const vmc = viterbiAllLags(eMcs[ri], nBlocks, shifts, nValid, cfg.modulationPenalty, false, 0.0, false);
    if (vmc.score > state.bestMc) {
      state.bestMc = vmc.score;
      state.bestMcShift = vmc.dominantShift;
      state.bestMcLag = vmc.bestLag;
    }
  }
}

/**
 * Ultra-fast 2x time-pooled single-cue Stage 1a prescreen across multiple anchor rates:
 *   - Pools templates to ~125 frames so 2-block length bl ~= 62 <= OS_MAX_BL (80),
 *     unlocking Overlap-Save N=512 on long recordings for ALL tracks.
 *   - Fuses `0.65 * joint + 0.35 * mc` directly in the frequency domain into 1 pitch IDFT,
 *     6 IFFTs (2 shifts packed per IFFT), and 1 Viterbi pass per anchor rate (~4.5x faster).
 *   - Records per-anchor-rate scores in `state.preRateScores` for rate-margin pruning in Stage 1a Full.
 */
function evalTrackMultiRatePrescreenSingleCue(
  pAudioFeatsByR,
  rates,
  pTrack,
  passCfg,
  state,
  pAudioFftCachesByR
) {
  const nRates = rates.length;
  const st = getStretchedTrack(pTrack, 1.0);
  const tm = st.frames;
  const shifts = passCfg.shifts;
  const nShifts = shifts.length;

  let minTaR = Infinity;
  let maxTaR = 0;
  for (let ri = 0; ri < nRates; ri++) {
    const taR = pAudioFeatsByR[ri].frames;
    if (taR < minTaR) minTaR = taR;
    if (taR > maxTaR) maxTaR = taR;
  }

  if (nShifts <= 2 || tm > minTaR || tm < 4) {
    const preScores = new Float64Array(nRates);
    const preShifts = new Int8Array(nRates);
    const preLags = new Int32Array(nRates);
    for (let ri = 0; ri < nRates; ri++) {
      const tmp = createAlignmentState();
      const isCirc = Boolean(passCfg.partialLoopTemplates && pAudioFeatsByR[ri].frames < tm && nShifts > 2);
      evalRateIntoBest(
        pAudioFeatsByR[ri],
        pTrack,
        1.0,
        passCfg,
        true,
        pAudioFftCachesByR[ri],
        null,
        tmp,
        false,
        isCirc,
        true,
        rates[ri]
      );
      const comb = 0.65 * tmp.bestJoint + 0.35 * tmp.bestMc;
      preScores[ri] = comb;
      preShifts[ri] = tmp.bestJointShift;
      preLags[ri] = tmp.bestFixedLag;
      if (comb > state.bestJoint) {
        state.bestJoint = comb;
        state.bestMc = comb;
        state.bestJointShift = tmp.bestJointShift;
        state.bestMcShift = tmp.bestMcShift;
        state.bestJointPath = tmp.bestJointPath;
        state.bestConfirmedPath = tmp.bestConfirmedPath;
        state.bestModGain = tmp.bestModGain;
        state.bestMidiShorter = tmp.bestMidiShorter;
        state.bestRate = rates[ri];
        state.bestFixedLag = tmp.bestFixedLag;
      }
    }
    state.preRateScores = preScores;
    state.preRateShifts = preShifts;
    state.preRateLags = preLags;
    return;
  }

  const nBlocks = chooseBlockCount(tm, passCfg, null);
  const edges = makeBlockEdges(tm, nBlocks);
  const blens = new Int32Array(nBlocks);
  let maxBl = 0;
  for (let q = 0; q < nBlocks; q++) {
    const bl = edges[q + 1] - edges[q];
    blens[q] = bl;
    if (bl > maxBl) maxBl = bl;
  }

  // Exact linear fusion of 0.65 * joint + 0.35 * mc
  const wMcRaw = passCfg.wMel + passCfg.wContrast;
  const wMcDenom = Math.max(wMcRaw, 1e-8);
  const wmN = passCfg.wMel / wMcDenom;
  const wcN = passCfg.wContrast / wMcDenom;
  const wSum = Math.max(passCfg.wAll + wMcRaw, 1e-8);
  const waP = (0.65 * passCfg.wAll) / wSum;
  const wmP = (0.65 * passCfg.wMel) / wSum + 0.35 * wmN;
  const wcP = (0.65 * passCfg.wContrast) / wSum + 0.35 * wcN;

  const nValids = new Int32Array(nRates);
  const sizes = new Int32Array(nRates);
  for (let ri = 0; ri < nRates; ri++) {
    nValids[ri] = pAudioFeatsByR[ri].frames - tm + 1;
    sizes[ri] = nBlocks * nShifts * nValids[ri];
  }
  const scr = ensureMultiRateCorrScratch(nRates, sizes);
  const eCombs = scr.eJoints;

  const useOverlapSave = maxTaR > OS_NFFT && maxBl <= OS_MAX_BL;
  if (!useOverlapSave) {
    const nFft = nextSmoothFft(maxTaR);
    const half = nFft >> 1;
    const nFreq = half + 1;
    const nBins12 = nFreq * 12;
    const audioFfts = new Array(nRates);
    for (let ri = 0; ri < nRates; ri++) {
      audioFfts[ri] = getCachedAudioFft2D(pAudioFeatsByR[ri], nFft, nBlocks, true, pAudioFftCachesByR[ri]);
    }
    const { plan, tw, allShiftRe, allShiftIm, zRe, zIm, shortBlk } = getFftScratch(nFft);

    for (let q = 0; q < nBlocks; q++) {
      const s0 = edges[q];
      const bl = blens[q];
      const blk = fillTrackBlock2D(st, nFft, s0, bl, shortBlk);
      const saRe = blk.all.re, saIm = blk.all.im;
      const smRe = blk.mel.re, smIm = blk.mel.im;
      const scRe = blk.con.re, scIm = blk.con.im;
      for (let i = 0; i < nBins12; i++) {
        saRe[i] *= waP; saIm[i] *= waP;
        smRe[i] *= wmP; smIm[i] *= wmP;
        scRe[i] *= wcP; scIm[i] *= wcP;
      }
      const invB12 = 1.0 / (12.0 * nFft * Math.max(bl, 1));

      for (let ri = 0; ri < nRates; ri++) {
        const nValid = nValids[ri];
        const eComb = eCombs[ri];
        const qOff = q * nShifts * nValid;
        const af = audioFfts[ri];
        correlate3Cue2dPrescaled(
          af.all.re, af.all.im, af.mel.re, af.mel.im, af.con.re, af.con.im,
          saRe, saIm, smRe, smIm, scRe, scIm,
          half, nFreq, allShiftRe, allShiftIm
        );

        for (let si = 0; si < nShifts; si += 2) {
          const rA = ((shifts[si] % 12) + 12) % 12;
          const hasB = si + 1 < nShifts;
          const rB = hasB ? ((shifts[si + 1] % 12) + 12) % 12 : -1;
          packAndIfftTwoShifts(allShiftRe, allShiftIm, rA, rB, nFft, zRe, zIm, plan, tw);
          const dstA = qOff + si * nValid;
          if (hasB) {
            const dstB = dstA + nValid;
            for (let t = 0; t < nValid; t++) {
              let va = zRe[s0 + t] * invB12;
              if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
              let vb = zIm[s0 + t] * invB12;
              if (vb > 1.0) vb = 1.0; else if (vb < -1.0) vb = -1.0;
              eComb[dstA + t] = va;
              eComb[dstB + t] = vb;
            }
          } else {
            for (let t = 0; t < nValid; t++) {
              let va = zRe[s0 + t] * invB12;
              if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
              eComb[dstA + t] = va;
            }
          }
        }
      }
    }
  } else {
    const step = maxBl <= OS_MAX_BL_SHORT ? OS_STEP_SHORT : OS_STEP;
    const chunksByR = new Array(nRates);
    for (let ri = 0; ri < nRates; ri++) {
      chunksByR[ri] = getCachedAudioOverlapSaveChunks(pAudioFeatsByR[ri], pAudioFftCachesByR[ri], step, OS_NFFT);
    }
    const { plan, tw, allShiftRe, allShiftIm, zRe, zIm, shortBlk } = getFftScratch(OS_NFFT);
    const half = OS_NFFT >> 1;
    const nFreq = half + 1;
    const nBins12 = nFreq * 12;

    for (let q = 0; q < nBlocks; q++) {
      const s0 = edges[q];
      const bl = blens[q];
      const blk = fillTrackBlock2D(st, OS_NFFT, s0, bl, shortBlk);
      const saRe = blk.all.re, saIm = blk.all.im;
      const smRe = blk.mel.re, smIm = blk.mel.im;
      const scRe = blk.con.re, scIm = blk.con.im;
      for (let i = 0; i < nBins12; i++) {
        saRe[i] *= waP; saIm[i] *= waP;
        smRe[i] *= wmP; smIm[i] *= wmP;
        scRe[i] *= wcP; scIm[i] *= wcP;
      }
      const invB12 = 1.0 / (12.0 * OS_NFFT * Math.max(bl, 1));

      for (let ri = 0; ri < nRates; ri++) {
        const nValid = nValids[ri];
        const eComb = eCombs[ri];
        const qOff = q * nShifts * nValid;
        const audioChunks = chunksByR[ri];
        const nChunks = audioChunks.length;
        const uStart = s0;
        const uEnd = s0 + nValid - 1;
        const cFirst = Math.floor(uStart / step);
        const cLast = Math.min(nChunks - 1, Math.floor(uEnd / step));

        for (let c = cFirst; c <= cLast; c++) {
          const chunk = audioChunks[c];
          const cStart = chunk.start;
          const cEndExcl = cStart + step;
          const gFrom = uStart > cStart ? uStart : cStart;
          const gToExcl = uEnd + 1 < cEndExcl ? uEnd + 1 : cEndExcl;
          const span = gToExcl - gFrom;
          if (span <= 0) continue;

          const tDst0 = gFrom - s0;
          const localSrc0 = gFrom - cStart;
          correlate3Cue2dPrescaled(
            chunk.all.re, chunk.all.im, chunk.mel.re, chunk.mel.im, chunk.con.re, chunk.con.im,
            saRe, saIm, smRe, smIm, scRe, scIm,
            half, nFreq, allShiftRe, allShiftIm
          );

          for (let si = 0; si < nShifts; si += 2) {
            const rA = ((shifts[si] % 12) + 12) % 12;
            const hasB = si + 1 < nShifts;
            const rB = hasB ? ((shifts[si + 1] % 12) + 12) % 12 : -1;
            packAndIfftTwoShifts(allShiftRe, allShiftIm, rA, rB, OS_NFFT, zRe, zIm, plan, tw);
            const dstA = qOff + si * nValid + tDst0;
            if (hasB) {
              const dstB = dstA + nValid;
              for (let j = 0; j < span; j++) {
                let va = zRe[localSrc0 + j] * invB12;
                if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
                let vb = zIm[localSrc0 + j] * invB12;
                if (vb > 1.0) vb = 1.0; else if (vb < -1.0) vb = -1.0;
                eComb[dstA + j] = va;
                eComb[dstB + j] = vb;
              }
            } else {
              for (let j = 0; j < span; j++) {
                let va = zRe[localSrc0 + j] * invB12;
                if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
                eComb[dstA + j] = va;
              }
            }
          }
        }
      }
    }
  }

  const preScores = new Float64Array(nRates);
  const preShifts = new Int8Array(nRates);
  const preLags = new Int32Array(nRates);
  for (let ri = 0; ri < nRates; ri++) {
    const v = viterbiAllLags(eCombs[ri], nBlocks, shifts, nValids[ri], passCfg.modulationPenalty, false, 0.0, false);
    preScores[ri] = v.score;
    preShifts[ri] = v.dominantShift;
    preLags[ri] = v.bestLag;
    if (v.score > state.bestJoint) {
      state.bestJoint = v.score;
      state.bestMc = v.score;
      state.bestJointShift = v.dominantShift;
      state.bestMcShift = v.dominantShift;
      state.bestJointPath = v.pathShifts;
      state.bestConfirmedPath = v.confirmedPath;
      state.bestModGain = 0.0;
      state.bestMidiShorter = true;
      state.bestRate = rates[ri];
      state.bestFixedLag = v.bestLag;
    }
  }
  state.preRateScores = preScores;
  state.preRateShifts = preShifts;
  state.preRateLags = preLags;
}

function evalRateIntoBest(
  audioFeat,
  track,
  rate,
  cfg,
  useSegmentRobust,
  audioFftCache,
  maxBlocksOverride,
  state,
  needAllShift = true,
  circular = false,
  needMc = true,
  recordRate = null
) {
  const st = getStretchedTrack(track, rate);
  const ta = audioFeat.frames;
  const tm = st.frames;
  const nBlocks = chooseBlockCount(circular ? ta : Math.min(ta, tm), cfg, maxBlocksOverride);

  const { eJoint, eMc, allAcc, blens, nValid, midiShorter } = blockCorrJointAndMc(
    audioFeat,
    st,
    nBlocks,
    cfg,
    audioFftCache,
    needAllShift,
    circular
  );

  const shifts = cfg.shifts;
  const nShifts = shifts.length;

  const vj = viterbiAllLags(
    eJoint,
    nBlocks,
    shifts,
    nValid,
    cfg.modulationPenalty,
    useSegmentRobust && nBlocks >= 3,
    cfg.segmentRobustWeight,
    true,
    cfg.modulationDisplayMinGain ?? 0.035,
    cfg.modulationDisplayMinEmit ?? 0.32
  );
  if (vj.score > state.bestJoint) {
    state.bestJoint = vj.score;
    state.bestJointShift = vj.dominantShift;
    state.bestJointPath = vj.pathShifts;
    state.bestConfirmedPath = vj.confirmedPath;
    state.bestModGain = vj.modGain;
    state.bestMidiShorter = midiShorter;
    state.bestRate = recordRate !== null ? recordRate : rate;
    state.bestFixedLag = vj.bestLag;
    if (nBlocks === 1) state.bestFixedRateObj = st;
  }

  if (needMc) {
    const vmc = viterbiAllLags(
      eMc,
      nBlocks,
      shifts,
      nValid,
      cfg.modulationPenalty,
      false,
      0.0,
      false
    );
    if (vmc.score > state.bestMc) {
      state.bestMc = vmc.score;
      state.bestMcShift = vmc.dominantShift;
      state.bestMcLag = vmc.bestLag;
    }
  }

  if (needAllShift && allAcc) {
    let totalB = 0;
    for (let q = 0; q < nBlocks; q++) totalB += blens[q];
    const invTotalB = 1.0 / Math.max(totalB, 1);

    for (let si = 0; si < nShifts; si++) {
      const sOff = si * nValid;
      let maxA = -1e9;
      for (let lag = 0; lag < nValid; lag++) {
        const v = allAcc[sOff + lag] * invTotalB;
        if (v > maxA) maxA = v;
      }
      if (maxA > state.bestAll) {
        state.bestAll = maxA;
        state.bestAllShift = shifts[si];
      }
    }
  }
}

function createAlignmentState() {
  return {
    bestJoint: -1e9,
    bestJointShift: 0,
    bestJointPath: [0],
    bestConfirmedPath: [0],
    bestModGain: 0.0,
    bestMidiShorter: true,
    bestRate: 1.0,
    bestFixedLag: 0,
    bestFixedRateObj: null,
    bestMc: -1e9,
    bestMcShift: 0,
    bestMcLag: 0,
    bestAll: -1e9,
    bestAllShift: null,
  };
}

// ============================================================================
// Fast 2x time-pooled 2-block Wide-BPM Tempo Discovery (55..246 BPM, ~1/3x..1.49x)
// & Fine Parabolic BPM Estimation (~+-0.2..0.5 BPM accuracy).
//
// Evaluates all 168 tracks across the geometric wide anchor grid on the ~125-frame
// (10.77 fps) 2x pooled representation (matching Stage 1a prescreen fidelity so
// 16th-note melodies & mid-loop modulations stay sharp) using 2-block single-cue
// 2-shift-packed IFFTs, shared FFT-size buckets (N=256..512 + Overlap-Save), and
// per-rate robust Z-scores across the catalog to cancel lag-count bias.
// ============================================================================

let wideEOutScratch = new Float32Array(0);
function ensureWideEOutScratch(need) {
  if (need > wideEOutScratch.length) {
    wideEOutScratch = new Float32Array(Math.max(need, wideEOutScratch.length * 2));
  }
  return wideEOutScratch;
}

export function getValidWideRates(audioFrames, cfg = DEFAULT_CONFIG) {
  const base = Array.isArray(cfg.wideAnchorRates) && cfg.wideAnchorRates.length > 0
    ? cfg.wideAnchorRates
    : cfg.anchorRates || [0.92, 1.0, 1.08];
  const minStretched = cfg.wideMinStretchedFrames ?? 48;
  const out = [];
  for (let i = 0; i < base.length; i++) {
    const r = base[i];
    if ((r >= 0.91 && r <= 1.09) || Math.round(audioFrames / r) >= minStretched) {
      out.push(r);
    }
  }
  return out.length > 0 ? out : [1.0];
}

function buildWideAudio2xForRate(audioFeat, rate) {
  const ta = audioFeat.frames;
  const n2 = Math.max(24, Math.round(ta / (2.0 * rate)));
  const a2 = resampleBoxChroma(audioFeat.allCorr, ta, n2);
  const m2 = resampleBoxChroma(audioFeat.melodyCorr, ta, n2);
  let c2;
  if (Math.abs(rate - 1.0) > 0.14 && n2 >= 8) {
    const contrastWin2 = Math.max(3, Math.round(0.75 * (POOLED_FPS / 2.0)) | 1); // ~9 frames = 2 beats @ 165 BPM
    c2 = localContrastChroma(m2, n2, contrastWin2);
  } else {
    c2 = resampleBoxChroma(audioFeat.melodyContrast, ta, n2);
  }
  return { allCorr: a2, melodyCorr: m2, melodyContrast: c2, frames: n2 };
}

/**
 * Create a reusable per-worker wide-BPM 2x scan context for `audioFeat`.
 * Pre-downsamples the audio once per valid wide anchor rate and caches FFT spectra.
 * - `opts.skipRates`: rates already evaluated by core Stage 1a prescreen (e.g. [0.92, 1.0, 1.08])
 *   to avoid duplicate heavy Overlap-Save work.
 * - `opts.maxTemplateSec`: cap each rate's audio tail to ~N seconds of musical template time
 *   (used by Live wide probe so fast rates stay 1-loop clean and hit circular cache).
 * - `opts.slowTemplateSec`: tighter musical-time cap for slow rates (`r > 1.05`, floored at 10 s)
 *   so 0.5x gets the full 15 s rolling buffer while 0.67x stays ~11 s (avoiding 2-block drift)
 *   and normal 1.0x retains a full 10 s window.
 */
export function createWideTempoCtx(audioFeat, cfg = DEFAULT_CONFIG, opts = null) {
  let wideRates = getValidWideRates(audioFeat.frames, cfg);
  if (opts && Array.isArray(opts.skipRates) && opts.skipRates.length > 0) {
    wideRates = wideRates.filter((r) => !opts.skipRates.some((s) => Math.abs(s - r) < 1e-4));
  }
  const maxTmplSec = opts && opts.maxTemplateSec > 0 ? opts.maxTemplateSec : 0;
  const slowTmplSec = opts && opts.slowTemplateSec > 0 ? opts.slowTemplateSec : 0;
  const a2ByR = wideRates.map((r) => {
    if (maxTmplSec > 0) {
      const capSec =
        slowTmplSec > 0 && r > 1.05
          ? Math.max(10.0, slowTmplSec * r)
          : Math.min(maxTmplSec * r, slowTmplSec > 0 ? 10.0 : Infinity);
      const capF = Math.max(48, Math.round(capSec * POOLED_FPS));
      if (audioFeat.frames > capF) {
        const tail = sliceAudioFeat(audioFeat, audioFeat.frames - capF, audioFeat.frames);
        return buildWideAudio2xForRate(tail, r);
      }
    }
    return buildWideAudio2xForRate(audioFeat, r);
  });
  const fftCacheByR = wideRates.map(() => new Map());
  const circPlanByR = a2ByR.map((af) => {
    const nBlocks = af.frames >= 48 ? 2 : 1;
    const edges = makeBlockEdges(af.frames, nBlocks);
    const blens = new Int32Array(nBlocks);
    let maxBl = 0;
    for (let q = 0; q < nBlocks; q++) {
      const bl = edges[q + 1] - edges[q];
      blens[q] = bl;
      if (bl > maxBl) maxBl = bl;
    }
    return { nBlocks, edges, blens, maxBl };
  });
  return { wideRates, a2ByR, fftCacheByR, circPlanByR };
}

/**
 * Evaluate a batch of tracks across all valid wide-BPM anchor rates on the 2x pooled 2-block grid.
 * - Non-circular rates (`ta2 >= 2 * tm`): 2-block single-cue Viterbi (`bl ~= 62 <= OS_MAX_BL`),
 *   computing only 2 template block FFTs per FFT-size bucket (`b320`, `b512`, Overlap-Save `bOs`).
 * - Circular rates (`ta2 < 2 * tm`): 2-block circular N=256..384 correlation reusing `circFft2dCache`.
 */
export function evalWideTempoBatch(batchTracks, wideCtx, penJoint, penMc, cfg = DEFAULT_CONFIG) {
  const { wideRates, a2ByR, fftCacheByR, circPlanByR } = wideCtx;
  const nRates = wideRates.length;
  const shifts = cfg.shifts;
  const nShifts = shifts.length;
  const modPen = cfg.modulationPenalty;

  const wMcRaw = cfg.wMel + cfg.wContrast;
  const wMcDenom = Math.max(wMcRaw, 1e-8);
  const wmN = cfg.wMel / wMcDenom;
  const wcN = cfg.wContrast / wMcDenom;
  const wSum = Math.max(cfg.wAll + wMcRaw, 1e-8);
  const waP = (0.65 * cfg.wAll) / wSum;
  const wmP = (0.65 * cfg.wMel) / wSum + 0.35 * wmN;
  const wcP = (0.65 * cfg.wContrast) / wSum + 0.35 * wcN;
  const alphaCirc = (0.65 * cfg.wAll) / wSum;
  const betaCirc = (0.65 * wMcRaw) / wSum + 0.35;

  const results = new Array(batchTracks.length);

  for (let k = 0; k < batchTracks.length; k++) {
    const tr = batchTracks[k];
    const gIdx = tr.globalIdx;
    const p2 = getPooledTrack(tr);
    const st = getStretchedTrack(p2, 1.0);
    const tm = st.frames;
    const scores = new Float32Array(nRates);
    const bestShifts = new Int8Array(nRates);
    const bestLags = new Int32Array(nRates);
    const penComb = 0.65 * penJoint[gIdx] + 0.35 * penMc[gIdx];

    if (nShifts <= 2 || tm < 8) {
      scores.fill(-1e9);
      results[k] = { globalIdx: gIdx, scores, shifts: bestShifts, lags: bestLags };
      continue;
    }

    const circIdxs = [];
    const b320 = [];
    const b512 = [];
    const bOs = [];
    const circCutoff = tm * 2;
    for (let ri = 0; ri < nRates; ri++) {
      const ta2 = a2ByR[ri].frames;
      if (ta2 < circCutoff) circIdxs.push(ri);
      else if (ta2 <= 320) b320.push(ri);
      else if (ta2 <= 512) b512.push(ri);
      else bOs.push(ri);
    }

    const nBlocks = 2;
    const edges = makeBlockEdges(tm, nBlocks);
    const blens = [edges[1] - edges[0], edges[2] - edges[1]];
    const maxBl = Math.max(blens[0], blens[1]);

    // Shared 2-block fixed-nFft non-circular bucket: 2 template FFTs shared across all rates in bucket
    const runFixedBucket = (idxs, nFft) => {
      const nb = idxs.length;
      if (nb === 0) return;
      const half = nFft >> 1;
      const nFreq = half + 1;
      const nBins12 = nFreq * 12;
      const { plan, tw, allShiftRe, allShiftIm, zRe, zIm, shortBlk } = getFftScratch(nFft);

      const nValids = new Int32Array(nb);
      const baseOffs = new Int32Array(nb);
      let totalFloats = 0;
      for (let j = 0; j < nb; j++) {
        const nv = a2ByR[idxs[j]].frames - tm + 1;
        nValids[j] = nv;
        baseOffs[j] = totalFloats;
        totalFloats += nBlocks * nShifts * nv;
      }
      const eBuf = ensureWideEOutScratch(totalFloats);

      for (let q = 0; q < nBlocks; q++) {
        const s0 = edges[q];
        const bl = blens[q];
        const blk = fillTrackBlock2D(st, nFft, s0, bl, shortBlk);
        const saRe = blk.all.re, saIm = blk.all.im;
        const smRe = blk.mel.re, smIm = blk.mel.im;
        const scRe = blk.con.re, scIm = blk.con.im;
        for (let i = 0; i < nBins12; i++) {
          saRe[i] *= waP; saIm[i] *= waP;
          smRe[i] *= wmP; smIm[i] *= wmP;
          scRe[i] *= wcP; scIm[i] *= wcP;
        }
        const invB12 = 1.0 / (12.0 * nFft * Math.max(bl, 1));

        for (let j = 0; j < nb; j++) {
          const ri = idxs[j];
          const af2 = a2ByR[ri];
          const nv = nValids[j];
          const af = getCachedAudioFft2D(af2, nFft, 1, true, fftCacheByR[ri]);
          correlate3Cue2dPrescaled(
            af.all.re, af.all.im, af.mel.re, af.mel.im, af.con.re, af.con.im,
            saRe, saIm, smRe, smIm, scRe, scIm,
            half, nFreq, allShiftRe, allShiftIm
          );
          const qOff = baseOffs[j] + q * nShifts * nv;
          for (let si = 0; si < nShifts; si += 2) {
            const rA = ((shifts[si] % 12) + 12) % 12;
            const hasB = si + 1 < nShifts;
            const rB = hasB ? ((shifts[si + 1] % 12) + 12) % 12 : -1;
            packAndIfftTwoShifts(allShiftRe, allShiftIm, rA, rB, nFft, zRe, zIm, plan, tw);
            const dstA = qOff + si * nv;
            if (hasB) {
              const dstB = dstA + nv;
              for (let t = 0; t < nv; t++) {
                let va = zRe[s0 + t] * invB12;
                if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
                let vb = zIm[s0 + t] * invB12;
                if (vb > 1.0) vb = 1.0; else if (vb < -1.0) vb = -1.0;
                eBuf[dstA + t] = va;
                eBuf[dstB + t] = vb;
              }
            } else {
              for (let t = 0; t < nv; t++) {
                let va = zRe[s0 + t] * invB12;
                if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
                eBuf[dstA + t] = va;
              }
            }
          }
        }
      }

      for (let j = 0; j < nb; j++) {
        const nv = nValids[j];
        const slice = eBuf.subarray(baseOffs[j], baseOffs[j] + nBlocks * nShifts * nv);
        const vj = viterbiAllLags(slice, nBlocks, shifts, nv, modPen, false, 0.0, false);
        const ri = idxs[j];
        scores[ri] = vj.score - penComb;
        bestShifts[ri] = vj.dominantShift;
        bestLags[ri] = vj.bestLag;
      }
    };

    if (b320.length > 0) {
      let mx = 0;
      for (const ri of b320) if (a2ByR[ri].frames > mx) mx = a2ByR[ri].frames;
      runFixedBucket(b320, nextSmoothFft(mx));
    }
    if (b512.length > 0) {
      let mx = 0;
      for (const ri of b512) if (a2ByR[ri].frames > mx) mx = a2ByR[ri].frames;
      runFixedBucket(b512, nextSmoothFft(mx));
    }

    // Overlap-Save 2-block bucket for long audio (ta2 > 512, maxBl ~= 63 <= OS_MAX_BL = 80)
    if (bOs.length > 0) {
      if (maxBl <= OS_MAX_BL) {
        const nb = bOs.length;
        const step = maxBl <= OS_MAX_BL_SHORT ? OS_STEP_SHORT : OS_STEP;
        const half = OS_NFFT >> 1;
        const nFreq = half + 1;
        const nBins12 = nFreq * 12;
        const { plan, tw, allShiftRe, allShiftIm, zRe, zIm, shortBlk } = getFftScratch(OS_NFFT);

        const nValids = new Int32Array(nb);
        const baseOffs = new Int32Array(nb);
        let totalFloats = 0;
        for (let j = 0; j < nb; j++) {
          const nv = a2ByR[bOs[j]].frames - tm + 1;
          nValids[j] = nv;
          baseOffs[j] = totalFloats;
          totalFloats += nBlocks * nShifts * nv;
        }
        const eBuf = ensureWideEOutScratch(totalFloats);

        for (let q = 0; q < nBlocks; q++) {
          const s0 = edges[q];
          const bl = blens[q];
          const blk = fillTrackBlock2D(st, OS_NFFT, s0, bl, shortBlk);
          const saRe = blk.all.re, saIm = blk.all.im;
          const smRe = blk.mel.re, smIm = blk.mel.im;
          const scRe = blk.con.re, scIm = blk.con.im;
          for (let i = 0; i < nBins12; i++) {
            saRe[i] *= waP; saIm[i] *= waP;
            smRe[i] *= wmP; smIm[i] *= wmP;
            scRe[i] *= wcP; scIm[i] *= wcP;
          }
          const invB12 = 1.0 / (12.0 * OS_NFFT * Math.max(bl, 1));

          for (let j = 0; j < nb; j++) {
            const ri = bOs[j];
            const af2 = a2ByR[ri];
            const nv = nValids[j];
            const audioChunks = getCachedAudioOverlapSaveChunks(af2, fftCacheByR[ri], step, OS_NFFT);
            const nChunks = audioChunks.length;
            const qOff = baseOffs[j] + q * nShifts * nv;
            const cFirst = Math.floor(s0 / step);
            const cLast = Math.min(nChunks - 1, Math.floor((s0 + nv - 1) / step));
            for (let c = cFirst; c <= cLast; c++) {
              const chunk = audioChunks[c];
              const chunkStart = chunk.start;
              const tLo = Math.max(0, chunkStart - s0);
              const tHi = Math.min(nv, chunkStart + step - s0);
              if (tHi <= tLo) continue;
              correlate3Cue2dPrescaled(
                chunk.all.re, chunk.all.im, chunk.mel.re, chunk.mel.im, chunk.con.re, chunk.con.im,
                saRe, saIm, smRe, smIm, scRe, scIm,
                half, nFreq, allShiftRe, allShiftIm
              );
              const lagBase = s0 - chunkStart;
              for (let si = 0; si < nShifts; si += 2) {
                const rA = ((shifts[si] % 12) + 12) % 12;
                const hasB = si + 1 < nShifts;
                const rB = hasB ? ((shifts[si + 1] % 12) + 12) % 12 : -1;
                packAndIfftTwoShifts(allShiftRe, allShiftIm, rA, rB, OS_NFFT, zRe, zIm, plan, tw);
                const dstA = qOff + si * nv;
                if (hasB) {
                  const dstB = dstA + nv;
                  for (let t = tLo; t < tHi; t++) {
                    const idx = lagBase + t;
                    let va = zRe[idx] * invB12;
                    if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
                    let vb = zIm[idx] * invB12;
                    if (vb > 1.0) vb = 1.0; else if (vb < -1.0) vb = -1.0;
                    eBuf[dstA + t] = va;
                    eBuf[dstB + t] = vb;
                  }
                } else {
                  for (let t = tLo; t < tHi; t++) {
                    let va = zRe[lagBase + t] * invB12;
                    if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
                    eBuf[dstA + t] = va;
                  }
                }
              }
            }
          }
        }

        for (let j = 0; j < nb; j++) {
          const nv = nValids[j];
          const slice = eBuf.subarray(baseOffs[j], baseOffs[j] + nBlocks * nShifts * nv);
          const vj = viterbiAllLags(slice, nBlocks, shifts, nv, modPen, false, 0.0, false);
          const ri = bOs[j];
          scores[ri] = vj.score - penComb;
          bestShifts[ri] = vj.dominantShift;
          bestLags[ri] = vj.bestLag;
        }
      } else {
        let mx = 0;
        for (const ri of bOs) if (a2ByR[ri].frames > mx) mx = a2ByR[ri].frames;
        runFixedBucket(bOs, nextSmoothFft(mx));
      }
    }

    // Circular bucket for slow/short rates where stretched audio < 2 template loops (N=256..384 FFT)
    for (let j = 0; j < circIdxs.length; j++) {
      const ri = circIdxs[j];
      const cp = circPlanByR[ri];
      const { eOut, nValid } = blockCorrCircularSingleCue2D(
        a2ByR[ri], st, cp.nBlocks, cp.edges, cp.blens, cp.maxBl, cfg, fftCacheByR[ri], alphaCirc, betaCirc
      );
      if (cp.nBlocks === 1) {
        let mx = -1e9;
        let bestI = 0;
        const len = nShifts * nValid;
        for (let i = 0; i < len; i++) {
          const v = eOut[i];
          if (v > mx) { mx = v; bestI = i; }
        }
        scores[ri] = mx - penComb;
        bestShifts[ri] = shifts[Math.floor(bestI / nValid)];
        bestLags[ri] = bestI % nValid;
      } else {
        const vj = viterbiAllLags(eOut, cp.nBlocks, shifts, nValid, modPen, false, 0.0, false);
        scores[ri] = vj.score - penComb;
        bestShifts[ri] = vj.dominantShift;
        bestLags[ri] = vj.bestLag;
      }
    }

    results[k] = { globalIdx: gIdx, scores, shifts: bestShifts, lags: bestLags };
  }

  return results;
}

/**
 * Merge precomputed core Stage 1a prescreen results (`[0.92, 1.0, 1.08]`) with the non-core wide
 * batch results into one sorted unified wide-rate table, avoiding duplicate core Overlap-Save work.
 */
export function mergeCoreAndWideResults(
  coreRates,
  coreStatesByIdx,
  wideRates,
  wideBatchLists,
  nTracks,
  penJoint,
  penMc
) {
  const combined = [];
  for (let ci = 0; ci < coreRates.length; ci++) combined.push({ rate: coreRates[ci], src: 0, idx: ci });
  for (let wi = 0; wi < wideRates.length; wi++) combined.push({ rate: wideRates[wi], src: 1, idx: wi });
  combined.sort((a, b) => a.rate - b.rate);
  const nTotal = combined.length;
  const mergedRates = combined.map((c) => c.rate);

  const wideByIdx = new Array(nTracks);
  for (let b = 0; b < wideBatchLists.length; b++) {
    const list = wideBatchLists[b];
    for (let k = 0; k < list.length; k++) wideByIdx[list[k].globalIdx] = list[k];
  }

  const batchList = new Array(nTracks);
  for (let gIdx = 0; gIdx < nTracks; gIdx++) {
    const scores = new Float32Array(nTotal);
    const shifts = new Int8Array(nTotal);
    const lags = new Int32Array(nTotal);
    const cSt = coreStatesByIdx instanceof Map ? coreStatesByIdx.get(gIdx) : coreStatesByIdx[gIdx];
    const wEnt = wideByIdx[gIdx];
    const penComb = 0.65 * penJoint[gIdx] + 0.35 * penMc[gIdx];
    for (let mi = 0; mi < nTotal; mi++) {
      const c = combined[mi];
      if (c.src === 0) {
        scores[mi] = cSt && cSt.preRateScores ? cSt.preRateScores[c.idx] - penComb : -1e9;
        shifts[mi] = cSt && cSt.preRateShifts ? cSt.preRateShifts[c.idx] : 0;
        lags[mi] = cSt && cSt.preRateLags ? cSt.preRateLags[c.idx] : 0;
      } else if (wEnt) {
        scores[mi] = wEnt.scores[c.idx];
        shifts[mi] = wEnt.shifts ? wEnt.shifts[c.idx] : 0;
        lags[mi] = wEnt.lags ? wEnt.lags[c.idx] : 0;
      } else {
        scores[mi] = -1e9;
      }
    }
    batchList[gIdx] = { globalIdx: gIdx, scores, shifts, lags };
  }
  return { wideRates: mergedRates, batchList };
}

/**
 * True when Final Stage 1a for `pickedRates` is non-circular & prescreened, meaning the 2x 2-block
 * wide scan results can be reused directly as Stage 1a prescreen states (eliminating `1aRe`).
 */
export function canReuseWideAsPrescreen(cfg, audioFrames, pickedRates) {
  return !useCircularFinal(cfg, audioFrames, pickedRates) && usePrescreen(cfg);
}

/**
 * Synthesize exact Stage 1a prescreen `coarseItems` and `states` directly from the unified wide
 * scan table for `pickedRates`, eliminating the duplicate Stage 1a re-evaluation pass (`1aRe`).
 */
export function buildPrescreenFromWide(mergedRates, mergedBatch, pickedRates, penJoint, penMc) {
  const nTracks = mergedBatch.length;
  const nPicked = pickedRates.length;
  const rateIdxMap = new Int32Array(nPicked);
  for (let pi = 0; pi < nPicked; pi++) {
    let found = -1;
    for (let mi = 0; mi < mergedRates.length; mi++) {
      if (Math.abs(mergedRates[mi] - pickedRates[pi]) < 1e-4) {
        found = mi;
        break;
      }
    }
    if (found < 0) return null;
    rateIdxMap[pi] = found;
  }

  const coarseItems = new Array(nTracks);
  const stateByIdx = new Array(nTracks);
  const statesByIdx = new Map();
  for (let k = 0; k < nTracks; k++) {
    const ent = mergedBatch[k];
    const gIdx = ent.globalIdx;
    const penComb = 0.65 * penJoint[gIdx] + 0.35 * penMc[gIdx];
    const preScores = new Float64Array(nPicked);
    const preShifts = new Int8Array(nPicked);
    const preLags = new Int32Array(nPicked);
    let bestScore = -1e9;
    let bestShift = 0;
    let bestLag = 0;
    let bestRate = pickedRates[0];
    for (let pi = 0; pi < nPicked; pi++) {
      const mi = rateIdxMap[pi];
      const rawSc = ent.scores[mi] + penComb;
      const sh = ent.shifts ? ent.shifts[mi] : 0;
      const lg = ent.lags ? ent.lags[mi] : 0;
      preScores[pi] = rawSc;
      preShifts[pi] = sh;
      preLags[pi] = lg;
      if (rawSc > bestScore) {
        bestScore = rawSc;
        bestShift = sh;
        bestLag = lg;
        bestRate = pickedRates[pi];
      }
    }
    const st = {
      bestJoint: bestScore,
      bestJointShift: bestShift,
      bestJointPath: [bestShift],
      bestConfirmedPath: [bestShift],
      bestModGain: 0.0,
      bestMidiShorter: true,
      bestRate,
      bestFixedLag: bestLag,
      bestFixedRateObj: null,
      bestMc: bestScore,
      bestMcShift: bestShift,
      bestMcLag: bestLag,
      bestAll: -1e9,
      bestAllShift: null,
      preRateScores: preScores,
      preRateShifts: preShifts,
      preRateLags: preLags,
      full: false,
    };
    stateByIdx[gIdx] = serializeAlignmentState(st);
    statesByIdx.set(gIdx, st);
    coarseItems[k] = {
      globalIdx: gIdx,
      coarseScore: bestScore - penComb,
      bestRate,
    };
  }
  return { coarseItems, stateByIdx, statesByIdx };
}

/**
 * Decide whether Final core Stage 1a prescreen [0.92, 1.0, 1.08] already locked unambiguously
 * onto a normal-speed song (`topZ >= wideCoreSkipZ && topExcess >= wideCoreSkipExcess`).
 * When false, Final runs the 4x wide-BPM scan to catch slow (55..146 BPM) or fast (189..246 BPM)
 * arranges — giving ~0 ms overhead on normal-tempo songs and zero false skips on off-tempo songs.
 */
export function shouldTriggerWideFromCore(coarseItemLists, nTracks, cfg = DEFAULT_CONFIG) {
  if (cfg.wideTempoEnabled === false || !Array.isArray(cfg.wideAnchorRates) || cfg.wideAnchorRates.length <= 3) {
    return false;
  }
  const vals = [];
  let bestVal = -1e9;
  let bestRate = 1.0;
  for (let s = 0; s < coarseItemLists.length; s++) {
    const list = coarseItemLists[s];
    for (let k = 0; k < list.length; k++) {
      const it = list[k];
      const v = it.coarseScore;
      if (Number.isFinite(v) && v > -1e8) {
        vals.push(v);
        if (v > bestVal) {
          bestVal = v;
          bestRate = typeof it.bestRate === "number" ? it.bestRate : 1.0;
        }
      }
    }
  }
  if (vals.length < 4) return false;
  // If the top candidate won on a core boundary (0.92 or 1.08) instead of interior 1.00,
  // the true tempo may lie outside [0.92, 1.08] (e.g. 138-146 BPM or 186-195 BPM) -> check wide!
  if (Math.abs(bestRate - 1.0) >= 0.04) return true;
  vals.sort((a, b) => a - b);
  const mid = vals.length >> 1;
  const med = (vals.length & 1) === 1 ? vals[mid] : 0.5 * (vals[mid - 1] + vals[mid]);
  const absDevs = vals.map((v) => Math.abs(v - med)).sort((a, b) => a - b);
  const mad =
    ((absDevs.length & 1) === 1 ? absDevs[mid] : 0.5 * (absDevs[mid - 1] + absDevs[mid])) * 1.4826;
  let mean = 0.0;
  for (const v of vals) mean += v;
  mean /= vals.length;
  let varSum = 0.0;
  for (const v of vals) varSum += (v - mean) * (v - mean);
  const sd = Math.sqrt(varSum / vals.length);
  const scale = Math.max(mad > 1e-5 ? mad : sd, 0.012);
  const topExcess = Math.max(0.0, bestVal - med);
  const topZ = topExcess / scale;
  const skipZ = cfg.wideCoreSkipZ ?? 6.5;
  const skipEx = cfg.wideCoreSkipExcess ?? 0.15;
  return !(topZ >= skipZ && topExcess >= skipEx);
}

/**
 * Summarize per-rate robust Z-score peaks across the whole catalog from wide-BPM scan batches.
 * Computing median & MAD separately per rate cancels lag-count extreme-value bias completely.
 */
export function summarizeWideTempoScan(wideBatchLists, nTracks, wideRates) {
  const nRates = wideRates.length;
  const cols = Array.from({ length: nRates }, () => new Float64Array(nTracks));
  for (let ri = 0; ri < nRates; ri++) cols[ri].fill(-1e9);

  for (let b = 0; b < wideBatchLists.length; b++) {
    const list = wideBatchLists[b];
    for (let k = 0; k < list.length; k++) {
      const { globalIdx, scores } = list[k];
      for (let ri = 0; ri < nRates; ri++) cols[ri][globalIdx] = scores[ri];
    }
  }

  const rateStats = new Array(nRates);
  for (let ri = 0; ri < nRates; ri++) {
    const col = cols[ri];
    const finite = [];
    let bestVal = -1e9;
    let bestIdx = 0;
    for (let i = 0; i < nTracks; i++) {
      const v = col[i];
      if (v > -1e8 && Number.isFinite(v)) {
        finite.push(v);
        if (v > bestVal) {
          bestVal = v;
          bestIdx = i;
        }
      }
    }
    if (finite.length < 4) {
      rateStats[ri] = { rate: wideRates[ri], topZ: 0.0, topExcess: 0.0, topVal: bestVal, bestIdx };
      continue;
    }
    finite.sort((a, b) => a - b);
    const mid = finite.length >> 1;
    const med = (finite.length & 1) === 1 ? finite[mid] : 0.5 * (finite[mid - 1] + finite[mid]);
    const absDevs = finite.map((v) => Math.abs(v - med)).sort((a, b) => a - b);
    const mad =
      ((absDevs.length & 1) === 1 ? absDevs[mid] : 0.5 * (absDevs[mid - 1] + absDevs[mid])) * 1.4826;
    let mean = 0.0;
    for (const v of finite) mean += v;
    mean /= finite.length;
    let varSum = 0.0;
    for (const v of finite) varSum += (v - mean) * (v - mean);
    const sd = Math.sqrt(varSum / finite.length);
    // Floor scale at 0.012 so tiny catalogs or degenerate ties can never blow up Z on noise
    const scale = Math.max(mad > 1e-5 ? mad : sd, 0.012);
    const topExcess = Math.max(0.0, bestVal - med);
    const topZ = topExcess / scale;
    rateStats[ri] = { rate: wideRates[ri], topZ, topExcess, topVal: bestVal, bestIdx };
  }
  return rateStats;
}

/**
 * Select the focused Final Stage 1a anchor rates (typically 3 anchors) from a wide-BPM 4x scan.
 * Normal-tempo (~165 BPM) audio keeps the exact core [0.92, 1.0, 1.08] anchors (zero false-positive
 * inflation), while slow/fast audio automatically centers on the winning tempo band.
 */
export function selectFinalAnchorRatesFromWide(
  wideBatchLists,
  nTracks,
  wideRates,
  cfg = DEFAULT_CONFIG,
  allowGreyHybrid = true,
  audioFrames = Infinity
) {
  const core = cfg.anchorRates && cfg.anchorRates.length >= 3 ? cfg.anchorRates : [0.92, 1.0, 1.08];
  if (!wideRates || wideRates.length <= 3) return core;

  const stats = summarizeWideTempoScan(wideBatchLists, nTracks, wideRates);
  const corePrior = cfg.wideCorePriorZ ?? 0.75;
  const minTrigZ = cfg.wideMinTriggerZ ?? 3.8;
  const minExcess = cfg.wideMinExcess ?? 0.085;
  const greyMinZ = cfg.wideGreyMinZ ?? 3.35;
  const greyMinEx = cfg.wideGreyMinExcess ?? 0.062;
  const dualMargin = cfg.wideDualCoreMarginZ ?? 2.0;

  let bestRi = -1;
  let bestEffZ = -Infinity;
  let coreBestRi = -1;
  let coreBestZ = -Infinity;
  let nonCoreBestRi = -1;
  let nonCoreBestZ = -Infinity;

  for (let ri = 0; ri < stats.length; ri++) {
    const st = stats[ri];
    const isCore = st.rate >= 0.91 && st.rate <= 1.09;
    if (isCore) {
      if (st.topExcess < minExcess * 0.65) continue;
      if (st.topZ > coreBestZ) {
        coreBestZ = st.topZ;
        coreBestRi = ri;
      }
    } else {
      if (st.topExcess >= greyMinEx && st.topZ > nonCoreBestZ) {
        nonCoreBestZ = st.topZ;
        nonCoreBestRi = ri;
      }
      if (st.topExcess < minExcess) continue;
    }
    const effZ = st.topZ + (isCore ? corePrior : 0.0);
    if (effZ > bestEffZ) {
      bestEffZ = effZ;
      bestRi = ri;
    }
  }

  const addBand = (arr, ri) => {
    const band = [];
    if (ri > 0) band.push(wideRates[ri - 1]);
    band.push(wideRates[ri]);
    if (ri + 1 < wideRates.length) band.push(wideRates[ri + 1]);
    if (band.length < 3 && ri === 0 && wideRates.length >= 3) band.push(wideRates[2]);
    if (band.length < 3 && ri === wideRates.length - 1 && wideRates.length >= 3) {
      band.unshift(wideRates[wideRates.length - 3]);
    }
    for (const r of band) {
      if (!arr.some((x) => Math.abs(x - r) < 1e-4)) arr.push(r);
    }
  };

  // Grey-zone hybrid coexistence: when a non-core wide band beat core in Z-score (and core itself
  // is not already strong), pass BOTH core [0.92, 1.0, 1.08] and the winning wide band to full-res
  // Stage 1a Full + Window + DTW so borderline 0.67x/1.25x/1.35x clips are rescued with zero risk
  // of losing a true 165 BPM song.
  const maybeHybrid = () => {
    if (
      allowGreyHybrid &&
      nonCoreBestRi >= 0 &&
      nonCoreBestZ >= greyMinZ &&
      stats[nonCoreBestRi].topExcess >= greyMinEx &&
      nonCoreBestZ >= coreBestZ &&
      coreBestZ < minTrigZ + 0.2 &&
      audioFrames / Math.max(stats[nonCoreBestRi].rate, 1e-4) >= 250.0
    ) {
      const hybrid = [...core];
      addBand(hybrid, nonCoreBestRi);
      hybrid.sort((a, b) => a - b);
      return hybrid;
    }
    return core;
  };

  if (bestRi < 0 || stats[bestRi].topZ < minTrigZ) {
    return maybeHybrid();
  }

  const bestR = stats[bestRi].rate;
  // Inside core [0.92, 1.0, 1.08]: keep exact core unless strongly hugging the 0.92 / 1.08 edge
  if (bestR >= 0.91 && bestR <= 1.09) {
    if (
      Math.abs(bestR - 0.92) < 0.015 &&
      bestRi > 0 &&
      stats[bestRi - 1].topZ >= stats[bestRi].topZ - 1.5 &&
      stats[bestRi - 1].topZ >= minTrigZ
    ) {
      return [wideRates[bestRi - 1], wideRates[bestRi], wideRates[bestRi + 1]];
    }
    if (
      Math.abs(bestR - 1.08) < 0.015 &&
      bestRi + 1 < wideRates.length &&
      stats[bestRi + 1].topZ >= stats[bestRi].topZ - 1.5 &&
      stats[bestRi + 1].topZ >= minTrigZ
    ) {
      return [wideRates[bestRi - 1], wideRates[bestRi], wideRates[bestRi + 1]];
    }
    return maybeHybrid();
  }

  // Outside core: focus Stage 1a on [neighbor-, best, neighbor+]
  const picked = [];
  addBand(picked, bestRi);

  // Dual-tempo safety net (e.g. collab mixing a normal 165 BPM part and a slow/fast part,
  // or a noisy 165 BPM clip where a non-core harmonic peak only barely edged out core)
  if (
    coreBestRi >= 0 &&
    coreBestZ >= Math.min(3.2, minTrigZ) &&
    stats[coreBestRi].topExcess >= minExcess * 0.65 &&
    coreBestZ >= stats[bestRi].topZ - dualMargin
  ) {
    const cr = wideRates[coreBestRi];
    if (!picked.some((x) => Math.abs(x - cr) < 1e-4)) picked.push(cr);
  }
  picked.sort((a, b) => a - b);
  return picked;
}

/**
 * Decide whether Live continuous monitoring should jump its session rate to a wide-BPM peak.
 * Applies strict false-jump gates so noise/intros never pull a normal-speed session off 1.0.
 */
export function pickLiveWideJumpRate(wideBatchLists, nTracks, wideRates, currentRate, cfg = DEFAULT_CONFIG) {
  if (!wideRates || wideRates.length < 2) return null;
  const stats = summarizeWideTempoScan(wideBatchLists, nTracks, wideRates);
  const minZ = cfg.liveWideMinZ ?? 5.0;
  const marginZ = cfg.liveWideMarginZ ?? 1.2;
  const minExcess = cfg.wideMinExcess ?? 0.075;

  let bestRi = -1;
  let bestZ = -Infinity;
  let curRi = 0;
  let curDist = Infinity;
  for (let ri = 0; ri < stats.length; ri++) {
    if (stats[ri].topExcess >= minExcess && stats[ri].topZ > bestZ) {
      bestZ = stats[ri].topZ;
      bestRi = ri;
    }
    const d = Math.abs(Math.log(stats[ri].rate / Math.max(currentRate, 1e-4)));
    if (d < curDist) {
      curDist = d;
      curRi = ri;
    }
  }
  if (bestRi < 0) return null;
  const cand = stats[bestRi];
  if (cand.topZ < minZ) return null;
  if (cand.topZ < stats[curRi].topZ + marginZ) return null;
  if (Math.abs(cand.rate / Math.max(currentRate, 1e-4) - 1.0) < 0.05) return null;
  return cand.rate;
}

const EXACT_LOOP_FRAMES = ((32.0 * 60.0) / REF_BPM) * POOLED_FPS; // 250.56818... frames for 8 bars @ 165.000 BPM

/**
 * Lazily build a 2-loop fractional-seam template (`F2 = 501` frames, loop 2 placed at exact
 * `250.56818` frames) for fine BPM estimation on windows `< 2` loops. Eliminates the `-0.568`-frame
 * (`-0.4..-1.6 BPM`) downward bias caused by integer truncation of 8-bar 165 BPM templates to 250 f.
 */
function getExactLoop2Track(track) {
  if (Math.abs(track.frames - EXACT_LOOP_FRAMES) >= 2.5) return track;
  if (track._exactLoop2) return track._exactLoop2;
  const F = track.frames;
  const F2 = Math.round(EXACT_LOOP_FRAMES * 2.0);
  const build = (src) => {
    const out = new Float32Array(12 * F2);
    const seamSpan = Math.max(EXACT_LOOP_FRAMES - (F - 1), 1e-6);
    for (let t = 0; t < F2; t++) {
      const ph = t % EXACT_LOOP_FRAMES;
      let i0;
      let i1;
      let fr;
      if (ph < F - 1) {
        i0 = Math.floor(ph);
        i1 = i0 + 1;
        fr = ph - i0;
      } else {
        i0 = F - 1;
        i1 = 0;
        fr = (ph - (F - 1)) / seamSpan;
      }
      const w0 = 1.0 - fr;
      for (let p = 0; p < 12; p++) {
        out[p * F2 + t] = src[p * F + i0] * w0 + src[p * F + i1] * fr;
      }
    }
    return normalizeFramewise(out, F2);
  };
  track._exactLoop2 = {
    ...track,
    frames: F2,
    weighted: build(track.weighted),
    melody: build(track.melody),
    contrast: build(track.contrast),
    stretchCache: new Map(),
  };
  return track._exactLoop2;
}

/**
 * Half-frame shifted copy of `audioFeat` (`0.5 * (x[t] + x[t+1])`, L2-normalized per frame).
 * Used exclusively at `r = 1.000` inside `refineTrackBpm` so integer-grid phase quantization
 * (which otherwise drops `r = 1.000` by up to `-0.007` when a song starts at a `.5`-frame offset)
 * cannot artificially push true 165.0 BPM tracks onto `r = 0.99` or `1.01`.
 */
function halfShiftChroma(src, T) {
  const out = new Float32Array(12 * T);
  for (let p = 0; p < 12; p++) {
    const o = p * T;
    for (let t = 0; t < T - 1; t++) out[o + t] = 0.5 * (src[o + t] + src[o + t + 1]);
    out[o + T - 1] = src[o + T - 1];
  }
  return normalizeFramewise(out, T);
}

function halfShiftAudioFeat(af) {
  return {
    allCorr: halfShiftChroma(af.allCorr, af.frames),
    melodyCorr: halfShiftChroma(af.melodyCorr, af.frames),
    melodyContrast: halfShiftChroma(af.melodyContrast, af.frames),
    dtwChroma: af.dtwChroma,
    frames: af.frames,
    durationSec: af.durationSec,
  };
}

/**
 * Evaluate single-cue alignment score for one track at a specific candidate rate `r`
 * (used by parabolic fine BPM refinement; runs in ~0.2 ms/eval).
 */
function scoreTrackSingleCueAtRate(audioFeat, track, rate, cfg, audioStretchCache, bestLagHint = -1, initRate = 1.0) {
  const afFull = getStretchedAudioFeat(audioFeat, rate, audioStretchCache);
  const stBase = getStretchedTrack(track, 1.0);
  const tmBase = stBase.frames;
  let af = afFull;
  // On long recordings (> ~2.5 loops), focus on a ~2-loop ROI around Stage 1's winning lag
  // so fine BPM fitting runs at N<=576 (< 0.25 ms) without distant intro/outro noise.
  if (bestLagHint >= 0 && afFull.frames > Math.round(tmBase * 2.4)) {
    const center = Math.round(bestLagHint * (initRate / rate));
    const margin = Math.round(tmBase * 0.6) + 24;
    const s0 = Math.max(0, Math.min(afFull.frames - tmBase - 8, center - margin));
    const s1 = Math.min(afFull.frames, s0 + tmBase * 2 + 48);
    if (s1 - s0 >= tmBase + 4) af = sliceAudioFeat(afFull, s0, s1);
  }
  const ta = af.frames;
  const shifts = cfg.shifts;
  const nShifts = shifts.length;
  if (nShifts <= 2 || ta < 8 || tmBase < 8) return -1e9;

  const wMcRaw = cfg.wMel + cfg.wContrast;
  const wMcDenom = Math.max(wMcRaw, 1e-8);
  const wmN = cfg.wMel / wMcDenom;
  const wcN = cfg.wContrast / wMcDenom;
  const wSum = Math.max(cfg.wAll + wMcRaw, 1e-8);
  const alpha = (0.65 * cfg.wAll) / wSum;
  const beta = (0.65 * wMcRaw) / wSum + 0.35;

  if (ta < tmBase * 2) {
    // Use exact-period 2-loop template (F2=501, period=250.568) with 2 blocks so circular wrap
    // error drops from -0.568f (~-1.0 BPM) to -0.136f/501 (~0.04 BPM) while tolerating modulation.
    const st = getStretchedTrack(getExactLoop2Track(track), 1.0);
    const nBlocks = ta >= 24 ? 2 : 1;
    const edges = makeBlockEdges(ta, nBlocks);
    const blens = new Int32Array(nBlocks);
    let maxBl = 0;
    for (let q = 0; q < nBlocks; q++) {
      const bl = edges[q + 1] - edges[q];
      blens[q] = bl;
      if (bl > maxBl) maxBl = bl;
    }
    const { eOut, nValid } = blockCorrCircularSingleCue2D(
      af, st, nBlocks, edges, blens, maxBl, cfg, new Map(), alpha, beta
    );
    return viterbiAllLags(eOut, nBlocks, shifts, nValid, cfg.modulationPenalty, false, 0.0, false).score;
  }

  const st = stBase;
  const tm = tmBase;

  // Non-circular 2-block single-cue correlation (sharp ~125-frame blocks maximize BPM peak sharpness
  // while still tolerating a mid-loop key change).
  const nBlocks = 2;
  const edges = makeBlockEdges(tm, nBlocks);
  const blens = new Int32Array(nBlocks);
  for (let q = 0; q < nBlocks; q++) blens[q] = edges[q + 1] - edges[q];
  const nValid = ta - tm + 1;
  const nFft = nextSmoothFft(ta);
  const half = nFft >> 1;
  const nFreq = half + 1;
  const nBins12 = nFreq * 12;
  const waP = (0.65 * cfg.wAll) / wSum;
  const wmP = (0.65 * cfg.wMel) / wSum + 0.35 * wmN;
  const wcP = (0.65 * cfg.wContrast) / wSum + 0.35 * wcN;
  const audioFft = {
    all: fftPitchRows2DHalf(af.allCorr, ta, nFft, 0, ta),
    mel: fftPitchRows2DHalf(af.melodyCorr, ta, nFft, 0, ta),
    con: fftPitchRows2DHalf(af.melodyContrast, ta, nFft, 0, ta),
  };
  const totalSize = nBlocks * nShifts * nValid;
  const eOut = ensureCorrScratch(totalSize, 0).eJoint;
  const { plan, tw, allShiftRe, allShiftIm, zRe, zIm, shortBlk } = getFftScratch(nFft);

  for (let q = 0; q < nBlocks; q++) {
    const s0 = edges[q];
    const bl = blens[q];
    const blk = fillTrackBlock2D(st, nFft, s0, bl, shortBlk);
    const saRe = blk.all.re, saIm = blk.all.im;
    const smRe = blk.mel.re, smIm = blk.mel.im;
    const scRe = blk.con.re, scIm = blk.con.im;
    for (let i = 0; i < nBins12; i++) {
      saRe[i] *= waP; saIm[i] *= waP;
      smRe[i] *= wmP; smIm[i] *= wmP;
      scRe[i] *= wcP; scIm[i] *= wcP;
    }
    const invB12 = 1.0 / (12.0 * nFft * Math.max(bl, 1));
    correlate3Cue2dPrescaled(
      audioFft.all.re, audioFft.all.im,
      audioFft.mel.re, audioFft.mel.im,
      audioFft.con.re, audioFft.con.im,
      saRe, saIm, smRe, smIm, scRe, scIm,
      half, nFreq, allShiftRe, allShiftIm
    );
    const qOff = q * nShifts * nValid;
    for (let si = 0; si < nShifts; si += 2) {
      const rA = ((shifts[si] % 12) + 12) % 12;
      const hasB = si + 1 < nShifts;
      const rB = hasB ? ((shifts[si + 1] % 12) + 12) % 12 : -1;
      packAndIfftTwoShifts(allShiftRe, allShiftIm, rA, rB, nFft, zRe, zIm, plan, tw);
      const dstA = qOff + si * nValid;
      if (hasB) {
        const dstB = dstA + nValid;
        for (let t = 0; t < nValid; t++) {
          let va = zRe[s0 + t] * invB12;
          if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
          let vb = zIm[s0 + t] * invB12;
          if (vb > 1.0) vb = 1.0; else if (vb < -1.0) vb = -1.0;
          eOut[dstA + t] = va;
          eOut[dstB + t] = vb;
        }
      } else {
        for (let t = 0; t < nValid; t++) {
          let va = zRe[s0 + t] * invB12;
          if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
          eOut[dstA + t] = va;
        }
      }
    }
  }
  return viterbiAllLags(eOut, nBlocks, shifts, nValid, cfg.modulationPenalty, false, 0.0, false).score;
}

/**
 * Fine 2-step (+-2% -> +-1% + parabolic interpolation) tempo rate refinement for accurate BPM display.
 * Runs in ~1 ms per track and achieves ~+-0.2..0.5 BPM accuracy across 55..246 BPM.
 */
export function refineTrackBpm(audioFeat, track, initRate, cfg = DEFAULT_CONFIG, audioStretchCache = new Map(), bestLagHint = -1) {
  const minR = cfg.minRate ?? 0.67;
  const maxR = cfg.maxRate ?? 3.00;
  const clampR = (r) => Math.max(minR, Math.min(maxR, r));
  const r0 = clampR(initRate || 1.0);
  if (audioFeat.frames < 40 || cfg.shifts.length <= 2) {
    return { rate: r0, bpm: rateToBpm(r0) };
  }

  const durSec = Math.max(audioFeat.frames / POOLED_FPS, 6.0);
  const priorBase = cfg.bpmPrior165 ?? 0.0035;
  const prior165 = priorBase > 0 ? priorBase * Math.min(1.0, 15.0 / durSec) : 0.0;
  let halfFeat = null;

  const evalMemo = new Map();
  const evalR = (r) => {
    const rc = clampR(r);
    const key = Math.round(rc * 10000);
    if (evalMemo.has(key)) return evalMemo.get(key);
    let sc = scoreTrackSingleCueAtRate(audioFeat, track, rc, cfg, audioStretchCache, bestLagHint, r0);
    // At r = 1.000, also check 0.5-frame phase offset to eliminate integer-grid phase notch
    if (Math.abs(rc - 1.0) < 1e-4) {
      if (!halfFeat) halfFeat = halfShiftAudioFeat(audioFeat);
      const scHalf = scoreTrackSingleCueAtRate(halfFeat, track, 1.0, cfg, null, bestLagHint, r0);
      if (scHalf > sc) sc = scHalf;
    }
    // Gentle duration-scaled MAP prior toward 165.0 BPM (r=1.000) so short-window noise doesn't
    // pull native 165 BPM tracks to 164/166 while genuine off-tempo tracks remain unaffected.
    if (prior165 > 0 && Math.abs(rc - 1.0) < 0.03) {
      const u = (rc - 1.0) / 0.008;
      sc += prior165 * Math.exp(-(u * u));
    }
    evalMemo.set(key, sc);
    return sc;
  };

  // Step 1: +-2% around Stage 1b winner (already within ~+-2% of truth)
  const r1M = clampR(r0 * 0.98);
  const r1P = clampR(r0 * 1.02);
  const y1M = evalR(r1M);
  const y10 = evalR(r0);
  const y1P = evalR(r1P);
  let r1 = r0;
  let best1 = y10;
  if (y1M > best1) { best1 = y1M; r1 = r1M; }
  if (y1P > best1) { best1 = y1P; r1 = r1P; }

  // Step 2: +-1% around r1 + quadratic peak interpolation
  const r2M = clampR(r1 * 0.99);
  const r2P = clampR(r1 * 1.01);
  const y2M = evalR(r2M);
  const y20 = evalR(r1);
  const y2P = evalR(r2P);

  let rFine = r1;
  const denom = y2M - 2.0 * y20 + y2P;
  if (y20 >= y2M && y20 >= y2P && denom < -1e-9) {
    const delta = Math.max(-0.5, Math.min(0.5, (0.5 * (y2M - y2P)) / denom));
    rFine = clampR(r1 * (1.0 + 0.01 * delta));
  } else if (y2M > y20 && y2M >= y2P) {
    rFine = r2M;
  } else if (y2P > y20 && y2P > y2M) {
    rFine = r2P;
  }

  return { rate: rFine, bpm: rateToBpm(rFine) };
}

function finalizeAlignmentState(audioFeat, state, cfg, useSegmentRobust) {
  let finalJoint = state.bestJoint;
  if (
    !cfg.enableModulation &&
    useSegmentRobust &&
    state.bestFixedRateObj &&
    cfg.segmentRobustWeight > 0.0
  ) {
    const segScore = segmentRobustScore(
      audioFeat,
      state.bestFixedRateObj,
      state.bestJointShift,
      state.bestFixedLag,
      state.bestMidiShorter,
      cfg
    );
    const ws = cfg.segmentRobustWeight;
    finalJoint = (1.0 - ws) * state.bestJoint + ws * segScore;
  }

  return {
    jointScore: finalJoint,
    jointShift: state.bestJointShift,
    melConScore: state.bestMc,
    melConShift: state.bestMcShift,
    melConBestLag: state.bestMcLag,
    allShift: state.bestAllShift,
    modulationShifts: state.bestJointPath,
    confirmedShiftPath: state.bestConfirmedPath,
    modulationGain: state.bestModGain,
    midiShorter: state.bestMidiShorter,
    bestRate: state.bestRate,
    bestLag: state.bestFixedLag,
  };
}

/**
 * Shared-FFT All-Lag Block-Viterbi alignment returning joint, mel+con, all-chroma, shift path, and bestRate.
 */
function jointCorrDetails(
  audioFeat,
  track,
  cfg,
  rates,
  useSegmentRobust,
  audioFftCache,
  maxBlocksOverride = null,
  needAllShift = true,
  circular = false,
  needMc = true
) {
  const state = createAlignmentState();
  for (let ri = 0; ri < rates.length; ri++) {
    evalRateIntoBest(
      audioFeat,
      track,
      rates[ri],
      cfg,
      useSegmentRobust,
      audioFftCache,
      maxBlocksOverride,
      state,
      needAllShift,
      circular,
      needMc
    );
  }
  return finalizeAlignmentState(audioFeat, state, cfg, useSegmentRobust);
}

/**
 * Slice pooled audio feature object to [st, ed) frames.
 */
function sliceAudioFeat(audioFeat, st, ed) {
  const newF = ed - st;
  const oldF = audioFeat.frames;
  const allCorr = new Float32Array(12 * newF);
  const melodyCorr = new Float32Array(12 * newF);
  const melodyContrast = new Float32Array(12 * newF);
  const hasDtw = audioFeat.dtwChroma && audioFeat.dtwChroma.length === 12 * oldF;
  const dtwChroma = hasDtw ? new Float32Array(12 * newF) : audioFeat.dtwChroma;

  for (let p = 0; p < 12; p++) {
    const sOff = p * oldF + st;
    const dOff = p * newF;
    allCorr.set(audioFeat.allCorr.subarray(sOff, sOff + newF), dOff);
    melodyCorr.set(audioFeat.melodyCorr.subarray(sOff, sOff + newF), dOff);
    melodyContrast.set(audioFeat.melodyContrast.subarray(sOff, sOff + newF), dOff);
    if (hasDtw) dtwChroma.set(audioFeat.dtwChroma.subarray(sOff, sOff + newF), dOff);
  }
  return {
    allCorr,
    melodyCorr,
    melodyContrast,
    dtwChroma,
    frames: newF,
  };
}

function percentileLinear(sortedVals, q) {
  const n = sortedVals.length;
  if (n === 0) return 0.0;
  if (n === 1) return sortedVals[0];
  const pos = (q / 100.0) * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  const frac = pos - lo;
  return sortedVals[lo] * (1.0 - frac) + sortedVals[hi] * frac;
}

/**
 * One-sided pure-MIDI hubness & template-length calibration (mirrors Python `compute_hubness_penalties`).
 */
export function computeHubnessPenalties(tracks, cfg) {
  const n = tracks.length;
  const penJoint = new Float64Array(n);
  const penMc = new Float64Array(n);
  if (n < 4) return { penJoint, penMc };

  const wMcFrac = (cfg.wMel + cfg.wContrast) / Math.max(cfg.wAll + cfg.wMel + cfg.wContrast, 1e-8);
  const arpWeight = cfg.hubnessArpWeight ?? 0.80;
  const arpCap = cfg.hubnessArpCap ?? 0.08;
  const arpScale = cfg.hubnessArpScale ?? 0.06;
  const lenWeight = cfg.hubnessLengthWeight ?? 0.02;

  if (arpWeight > 0.0) {
    const ovs = [];
    for (let i = 0; i < n; i++) {
      if ((tracks[i].arpOverlap || 0.0) > 0.0) ovs.push(tracks[i].arpOverlap);
    }
    if (ovs.length >= 4) {
      ovs.sort((a, b) => a - b);
      const q75 = percentileLinear(ovs, 75);
      for (let i = 0; i < n; i++) {
        const ex = Math.max(0.0, (tracks[i].arpOverlap || 0.0) - q75);
        if (ex > 0.0) {
          // Saturating tanh calibration prevents extreme-arpOverlay templates (e.g. HISOUTEN/ICU
          // on large 168-track catalogs) from being over-penalized out of Stage 1 prescreening
          // while preserving full hub suppression on moderate high-arp hubs (e.g. HINA).
          const p = Number.isFinite(arpCap) && arpCap > 0.0 ? arpCap * Math.tanh(ex / Math.max(arpScale, 1e-4)) : arpWeight * ex;
          penMc[i] += p;
          penJoint[i] += wMcFrac * p;
        }
      }
    }
  }

  if (lenWeight > 0.0) {
    const lens = tracks.map((t) => t.frames).sort((a, b) => a - b);
    const medLen = Math.max(percentileLinear(lens, 50), 1.0);
    for (let i = 0; i < n; i++) {
      const exLen = Math.max(0.0, Math.log2(tracks[i].frames / medLen));
      if (exLen > 0.0) {
        const pLen = lenWeight * exLen;
        penMc[i] += pLen;
        penJoint[i] += pLen;
      }
    }
  }

  return { penJoint, penMc };
}

function buildAudioWindows(audioFeat, cfg) {
  const winFrames = Math.max(16, Math.round(cfg.windowSec * POOLED_FPS));
  const hopFrames = Math.max(8, Math.round(cfg.windowHopSec * POOLED_FPS));
  const totalFrames = audioFeat.frames;

  const windows = [];
  if (totalFrames < Math.floor(winFrames * 1.25)) {
    windows.push(audioFeat);
  } else {
    const starts = [];
    for (let st = 0; st <= Math.max(0, totalFrames - winFrames); st += hopFrames) {
      starts.push(st);
    }
    if (starts[starts.length - 1] + winFrames < totalFrames) {
      starts.push(totalFrames - winFrames);
    }
    let picked = starts;
    if (starts.length > cfg.maxWindows) {
      picked = [];
      for (let i = 0; i < cfg.maxWindows; i++) {
        const idx = Math.floor((i * (starts.length - 1)) / Math.max(cfg.maxWindows - 1, 1));
        picked.push(starts[idx]);
      }
    }
    for (const st of picked) {
      windows.push(sliceAudioFeat(audioFeat, st, st + winFrames));
    }
  }
  return windows;
}

function aggregateWindowSimMatrix(simMatrix, nWin, nTracks, cfg) {
  const votes = new Float64Array(nTracks);
  const fallbackVotes = new Float64Array(nTracks);
  const peakExcess = new Float64Array(nTracks);
  let totalConf = 0.0;

  for (let w = 0; w < nWin; w++) {
    const scored = new Array(nTracks);
    const wOff = w * nTracks;
    for (let i = 0; i < nTracks; i++) scored[i] = [i, simMatrix[wOff + i]];
    scored.sort((a, b) => b[1] - a[1]);

    const mid = nTracks >> 1;
    const medSim =
      (nTracks & 1) === 1 ? scored[mid][1] : 0.5 * (scored[mid - 1][1] + scored[mid][1]);

    const conf = Math.pow(Math.max(scored[0][1] - medSim, 0.0), 2);
    totalConf += conf;

    for (let rk = 0; rk < nTracks; rk++) {
      const idx = scored[rk][0];
      const sim = scored[rk][1];
      const rrf = 1.0 / (cfg.windowRrfK + rk + 1) + (rk < 3 ? 0.02 : 0.0);
      votes[idx] += conf * rrf;
      fallbackVotes[idx] += rrf;

      const excess = Math.max(sim - medSim, 0.0);
      if (excess > peakExcess[idx]) peakExcess[idx] = excess;
    }
  }

  if (totalConf > 1e-12) {
    for (let i = 0; i < nTracks; i++) votes[i] /= totalConf;
  } else {
    const invW = 1.0 / Math.max(nWin, 1);
    for (let i = 0; i < nTracks; i++) votes[i] = fallbackVotes[i] * invW;
  }
  return { votes, peakExcess };
}

/**
 * Fast inverted-loop Stage 1b window voting + peak-window excess pooling.
 * Reuses each track's Stage 1 tempo rate (and 1.00 anchor if different) and session-cached
 * track 2D-FFTs across all windows without computing unused eAll arrays.
 */
function windowVoteAndPeak(audioFeat, tracks, cfg, penJoint, penMc, stage1Details) {
  const windows = buildAudioWindows(audioFeat, cfg);
  const nWin = windows.length;
  const nTracks = tracks.length;
  const winCaches = Array.from({ length: nWin }, () => new Map());
  const simMatrix = new Float64Array(nWin * nTracks);
  simMatrix.fill(-1e9);

  for (let i = 0; i < nTracks; i++) {
    const tr = tracks[i];
    const baseRate = stage1Details && stage1Details[i] ? stage1Details[i].bestRate : 1.0;
    const rateList = [baseRate];

    for (let ri = 0; ri < rateList.length; ri++) {
      const st = getStretchedTrack(tr, rateList[ri]);
      const tm = st.frames;

      for (let w = 0; w < nWin; w++) {
        const wf = windows[w];
        const ta = wf.frames;
        const nBlocks = chooseBlockCount(Math.min(ta, tm), cfg, 3);

        const { eJoint, eMc, nValid } = blockCorrJointAndMc(
          wf,
          st,
          nBlocks,
          cfg,
          winCaches[w],
          false
        );
        const vj = viterbiAllLags(eJoint, nBlocks, cfg.shifts, nValid, cfg.modulationPenalty, false, 0.0, false);
        const vmc = viterbiAllLags(eMc, nBlocks, cfg.shifts, nValid, cfg.modulationPenalty, false, 0.0, false);
        const sim = 0.65 * (vj.score - penJoint[i]) + 0.35 * (vmc.score - penMc[i]);
        const cell = w * nTracks + i;
        if (sim > simMatrix[cell]) simMatrix[cell] = sim;
      }
    }
  }

  return aggregateWindowSimMatrix(simMatrix, nWin, nTracks, cfg);
}

/**
 * Transpose pitch-major chroma [12 * frames] into contiguous frame-major [frames * 12].
 */
function toFrameMajor(chroma, frames) {
  const out = new Float32Array(frames * 12);
  for (let p = 0; p < 12; p++) {
    const pOff = p * frames;
    for (let t = 0; t < frames; t++) out[t * 12 + p] = chroma[pOff + t];
  }
  return out;
}

/**
 * Build compact per-frame sparse representation of pitch-major chroma [12 * frames]
 * (only non-zero pitch classes stored). Exploits 75% sparsity of dtwChroma and 88% sparsity of MIDI contrast.
 */
function toSparseFrames(chroma, frames) {
  const counts = new Uint8Array(frames);
  const idxs = new Uint8Array(frames * 12);
  const vals = new Float32Array(frames * 12);

  for (let t = 0; t < frames; t++) {
    const base = t * 12;
    let c = 0;
    for (let p = 0; p < 12; p++) {
      const v = chroma[p * frames + t];
      if (v !== 0.0) {
        idxs[base + c] = p;
        vals[base + c] = v;
        c++;
      }
    }
    counts[t] = c;
  }
  return { counts, idxs, vals, frames };
}

function getTrackDtwWeightedFM(tr) {
  if (!tr.dtwWeightedFM) tr.dtwWeightedFM = toFrameMajor(tr.weighted, tr.frames);
  return tr.dtwWeightedFM;
}
function getTrackDtwWeightedSparse(tr) {
  if (!tr.dtwWeightedSparse) tr.dtwWeightedSparse = toSparseFrames(tr.weighted, tr.frames);
  return tr.dtwWeightedSparse;
}
function getTrackDtwContrastFM(tr) {
  if (!tr.dtwContrastFM) tr.dtwContrastFM = toFrameMajor(tr.contrast, tr.frames);
  return tr.dtwContrastFM;
}
function getTrackDtwContrastSparse(tr) {
  if (!tr.dtwContrastSparse) tr.dtwContrastSparse = toSparseFrames(tr.contrast, tr.frames);
  return tr.dtwContrastSparse;
}

/**
 * Core exact cosine subsequence DTW with step sizes {[1,1], [1,2], [2,1]} and weights [0, 0.1, 0.1].
 *
 * `xSparse`: shorter sequence (length N) in sparse representation
 * `yFM`:     longer sequence (length M) in contiguous frame-major [M * 12]
 * `yShiftAdd`: pitch offset added to each x pitch index when indexing yFM:
 *              - When audioShorter (x=audio, y=midi): yShiftAdd = (12 - r) % 12  [reads midi[(p - r) % 12]]
 *              - When !audioShorter (x=midi, y=audio): yShiftAdd = r              [reads audio[(q + r) % 12]]
 *
 * Eliminates shift-copy allocations, exploits 75-88% sparsity via specialized 0..4-term dot loops,
 * lifts boundary checks (`j=0, 1`, `i=1`) out of the hot inner loop, and hoists `+ c` outside min3.
 */
/**
 * Fast step-free pass for `subseqDtwPrepared` on long targets (`M > 2 * N + 64`).
 * Since path length `s` never affects DP transitions or `argmin_j dPrev1[j]`, omitting
 * `sPrev`/`sCurr` lets TurboFan lower `Math.min` directly to branchless `fmin` (~1.7x faster),
 * and any optimal path ending at `minIdx` must lie strictly inside `[minIdx - 2*N, minIdx]`.
 */
function subseqDtwNoStepsPass(xSparse, yFM, M, yShiftAdd, cutoff) {
  const N = xSparse.frames;
  const { counts, idxs, vals } = xSparse;
  const scr = ensureDtwScratch(M);
  let dPrev2 = scr.dPrev2;
  let dPrev1 = scr.dPrev1;
  let dCurr = scr.dCurr;
  const INF = 1e18;
  const hasCutoff = Number.isFinite(cutoff) && cutoff < 1e9;
  const maxCost = hasCutoff ? cutoff * N : INF;
  const checkFromRow = Math.max(8, N >> 2);

  // Row 0
  {
    const cnt = counts[0];
    if (cnt === 0) {
      for (let j = 0; j < M; j++) dPrev1[j] = 1.0;
    } else if (cnt === 1) {
      const p0 = (idxs[0] + yShiftAdd) % 12, v0 = vals[0];
      for (let j = 0; j < M; j++) dPrev1[j] = Math.max(0.0, 1.0 - v0 * yFM[j * 12 + p0]);
    } else if (cnt === 2) {
      const p0 = (idxs[0] + yShiftAdd) % 12, v0 = vals[0];
      const p1 = (idxs[1] + yShiftAdd) % 12, v1 = vals[1];
      for (let j = 0, yo = 0; j < M; j++, yo += 12) dPrev1[j] = Math.max(0.0, 1.0 - (v0 * yFM[yo + p0] + v1 * yFM[yo + p1]));
    } else if (cnt === 3) {
      const p0 = (idxs[0] + yShiftAdd) % 12, v0 = vals[0];
      const p1 = (idxs[1] + yShiftAdd) % 12, v1 = vals[1];
      const p2 = (idxs[2] + yShiftAdd) % 12, v2 = vals[2];
      for (let j = 0, yo = 0; j < M; j++, yo += 12) dPrev1[j] = Math.max(0.0, 1.0 - (v0 * yFM[yo + p0] + v1 * yFM[yo + p1] + v2 * yFM[yo + p2]));
    } else {
      const sp = new Int32Array(cnt);
      for (let k = 0; k < cnt; k++) sp[k] = (idxs[k] + yShiftAdd) % 12;
      for (let j = 0, yo = 0; j < M; j++, yo += 12) {
        let dot = 0.0;
        for (let k = 0; k < cnt; k++) dot += vals[k] * yFM[yo + sp[k]];
        dPrev1[j] = Math.max(0.0, 1.0 - dot);
      }
    }
  }

  // Row 1
  {
    const base = 12;
    const cnt = counts[1];
    dCurr[0] = INF;
    const sp = new Int32Array(cnt);
    for (let k = 0; k < cnt; k++) sp[k] = (idxs[base + k] + yShiftAdd) % 12;
    for (let j = 1; j < M; j++) {
      const yo = j * 12;
      let dot = 0.0;
      for (let k = 0; k < cnt; k++) dot += vals[base + k] * yFM[yo + sp[k]];
      const c = Math.max(0.0, 1.0 - dot);
      let best = dPrev1[j - 1];
      if (j >= 2) best = Math.min(best, dPrev1[j - 2] + 0.1);
      dCurr[j] = best + c;
    }
    const td = dPrev2; dPrev2 = dPrev1; dPrev1 = dCurr; dCurr = td;
  }

  const row12 = new Float32Array(12);
  for (let i = 2; i < N; i++) {
    const base = i * 12;
    const cnt = counts[i];
    dCurr[0] = INF;
    let p1m2 = dPrev1[0];
    let p1m1 = dPrev1[1];

    if (cnt === 0) {
      dCurr[1] = Math.min(p1m2, dPrev2[0] + 0.1) + 1.0;
      for (let j = 2; j < M; j++) {
        dCurr[j] = Math.min(p1m1, p1m2 + 0.1, dPrev2[j - 1] + 0.1) + 1.0;
        p1m2 = p1m1; p1m1 = dPrev1[j];
      }
    } else if (cnt === 1) {
      const p0 = (idxs[base] + yShiftAdd) % 12, v0 = vals[base];
      dCurr[1] = Math.min(p1m2, dPrev2[0] + 0.1) + Math.max(0.0, 1.0 - v0 * yFM[12 + p0]);
      for (let j = 2, yo = 24; j < M; j++, yo += 12) {
        const c = Math.max(0.0, 1.0 - v0 * yFM[yo + p0]);
        dCurr[j] = Math.min(p1m1, p1m2 + 0.1, dPrev2[j - 1] + 0.1) + c;
        p1m2 = p1m1; p1m1 = dPrev1[j];
      }
    } else if (cnt === 2) {
      const p0 = (idxs[base] + yShiftAdd) % 12, v0 = vals[base];
      const p1 = (idxs[base + 1] + yShiftAdd) % 12, v1 = vals[base + 1];
      dCurr[1] = Math.min(p1m2, dPrev2[0] + 0.1) + Math.max(0.0, 1.0 - (v0 * yFM[12 + p0] + v1 * yFM[12 + p1]));
      for (let j = 2, yo = 24; j < M; j++, yo += 12) {
        const c = Math.max(0.0, 1.0 - (v0 * yFM[yo + p0] + v1 * yFM[yo + p1]));
        dCurr[j] = Math.min(p1m1, p1m2 + 0.1, dPrev2[j - 1] + 0.1) + c;
        p1m2 = p1m1; p1m1 = dPrev1[j];
      }
    } else if (cnt === 3) {
      const p0 = (idxs[base] + yShiftAdd) % 12, v0 = vals[base];
      const p1 = (idxs[base + 1] + yShiftAdd) % 12, v1 = vals[base + 1];
      const p2 = (idxs[base + 2] + yShiftAdd) % 12, v2 = vals[base + 2];
      dCurr[1] = Math.min(p1m2, dPrev2[0] + 0.1) + Math.max(0.0, 1.0 - (v0 * yFM[12 + p0] + v1 * yFM[12 + p1] + v2 * yFM[12 + p2]));
      for (let j = 2, yo = 24; j < M; j++, yo += 12) {
        const c = Math.max(0.0, 1.0 - (v0 * yFM[yo + p0] + v1 * yFM[yo + p1] + v2 * yFM[yo + p2]));
        dCurr[j] = Math.min(p1m1, p1m2 + 0.1, dPrev2[j - 1] + 0.1) + c;
        p1m2 = p1m1; p1m1 = dPrev1[j];
      }
    } else if (cnt === 4) {
      const p0 = (idxs[base] + yShiftAdd) % 12, v0 = vals[base];
      const p1 = (idxs[base + 1] + yShiftAdd) % 12, v1 = vals[base + 1];
      const p2 = (idxs[base + 2] + yShiftAdd) % 12, v2 = vals[base + 2];
      const p3 = (idxs[base + 3] + yShiftAdd) % 12, v3 = vals[base + 3];
      dCurr[1] = Math.min(p1m2, dPrev2[0] + 0.1) + Math.max(0.0, 1.0 - (v0 * yFM[12 + p0] + v1 * yFM[12 + p1] + v2 * yFM[12 + p2] + v3 * yFM[12 + p3]));
      for (let j = 2, yo = 24; j < M; j++, yo += 12) {
        const c = Math.max(0.0, 1.0 - (v0 * yFM[yo + p0] + v1 * yFM[yo + p1] + v2 * yFM[yo + p2] + v3 * yFM[yo + p3]));
        dCurr[j] = Math.min(p1m1, p1m2 + 0.1, dPrev2[j - 1] + 0.1) + c;
        p1m2 = p1m1; p1m1 = dPrev1[j];
      }
    } else {
      row12.fill(0);
      for (let k = 0; k < cnt; k++) row12[(idxs[base + k] + yShiftAdd) % 12] = vals[base + k];
      const a0 = row12[0], a1 = row12[1], a2 = row12[2], a3 = row12[3];
      const a4 = row12[4], a5 = row12[5], a6 = row12[6], a7 = row12[7];
      const a8 = row12[8], a9 = row12[9], a10 = row12[10], a11 = row12[11];
      {
        const dot =
          a0 * yFM[12] + a1 * yFM[13] + a2 * yFM[14] + a3 * yFM[15] +
          a4 * yFM[16] + a5 * yFM[17] + a6 * yFM[18] + a7 * yFM[19] +
          a8 * yFM[20] + a9 * yFM[21] + a10 * yFM[22] + a11 * yFM[23];
        dCurr[1] = Math.min(p1m2, dPrev2[0] + 0.1) + Math.max(0.0, 1.0 - dot);
      }
      for (let j = 2, yo = 24; j < M; j++, yo += 12) {
        const dot =
          a0 * yFM[yo] + a1 * yFM[yo + 1] + a2 * yFM[yo + 2] + a3 * yFM[yo + 3] +
          a4 * yFM[yo + 4] + a5 * yFM[yo + 5] + a6 * yFM[yo + 6] + a7 * yFM[yo + 7] +
          a8 * yFM[yo + 8] + a9 * yFM[yo + 9] + a10 * yFM[yo + 10] + a11 * yFM[yo + 11];
        dCurr[j] = Math.min(p1m1, p1m2 + 0.1, dPrev2[j - 1] + 0.1) + Math.max(0.0, 1.0 - dot);
        p1m2 = p1m1; p1m1 = dPrev1[j];
      }
    }

    if (hasCutoff && i >= checkFromRow && (i & 15) === 15) {
      let rowMin = INF;
      for (let j = 1; j < M; j++) {
        const v = dCurr[j];
        if (v < rowMin) rowMin = v;
      }
      if (rowMin >= maxCost) {
        let prevMin = INF;
        for (let j = 1; j < M; j++) {
          const v = dPrev1[j];
          if (v < prevMin) prevMin = v;
        }
        if (prevMin >= maxCost) return null;
      }
    }

    const td = dPrev2; dPrev2 = dPrev1; dPrev1 = dCurr; dCurr = td;
  }

  let minVal = INF;
  let minIdx = -1;
  for (let j = 0; j < M; j++) {
    if (dPrev1[j] < minVal) {
      minVal = dPrev1[j];
      minIdx = j;
    }
  }
  if (minIdx < 0 || !Number.isFinite(minVal) || minVal >= INF * 0.5 || (hasCutoff && minVal >= maxCost)) {
    return null;
  }
  return { minVal, minIdx };
}

function subseqDtwPrepared(xSparse, yFM, M, yShiftAdd, cutoff = Infinity, targetEndOnly = false) {
  const N = xSparse.frames;
  if (N < 4 || M < 4) return Infinity;

  // Two-pass exact DTW for long targets: branchless step-free scan (~1.7x faster) locates the
  // exact optimal endpoint `minIdx` (and prunes losing shifts immediately), then recovers the
  // exact step count inside `[minIdx - 2*N, minIdx]` (~500 frames) with bit-exact parity.
  if (!targetEndOnly && M > 2 * N + 64) {
    const pass1 = subseqDtwNoStepsPass(xSparse, yFM, M, yShiftAdd, cutoff);
    if (!pass1) return Infinity;
    const jStart = Math.max(0, pass1.minIdx - 2 * N);
    const winM = pass1.minIdx - jStart + 1;
    if (winM >= 4) {
      const subY = yFM.subarray(jStart * 12, (pass1.minIdx + 1) * 12);
      return subseqDtwPrepared(xSparse, subY, winM, yShiftAdd, Infinity, true);
    }
  }

  const { counts, idxs, vals } = xSparse;
  const scr = ensureDtwScratch(M);
  let dPrev2 = scr.dPrev2;
  let dPrev1 = scr.dPrev1;
  let dCurr = scr.dCurr;
  let sPrev2 = scr.sPrev2;
  let sPrev1 = scr.sPrev1;
  let sCurr = scr.sCurr;

  const INF = 1e18;
  // Exact admissible lower-bound cutoff: every step increases row index by >= 1,
  // so total steps S <= N and all local costs >= 0. If min(row i) >= cutoff * N AND
  // min(row i-1) >= cutoff * N (accounting for (2,1) jumps), no path can beat `cutoff`.
  const hasCutoff = Number.isFinite(cutoff) && cutoff < 1e9;
  const maxCost = hasCutoff ? cutoff * N : INF;
  const checkFromRow = Math.max(8, N >> 2);

  // Helper for row 0 (free subsequence start along j = 0..M-1)
  {
    const cnt = counts[0];
    if (cnt === 0) {
      for (let j = 0; j < M; j++) {
        dPrev1[j] = 1.0;
        sPrev1[j] = 1;
      }
    } else if (cnt === 1) {
      const p0 = (idxs[0] + yShiftAdd) % 12, v0 = vals[0];
      for (let j = 0; j < M; j++) {
        let c = 1.0 - v0 * yFM[j * 12 + p0];
        if (c < 0.0) c = 0.0;
        dPrev1[j] = c;
        sPrev1[j] = 1;
      }
    } else if (cnt === 2) {
      const p0 = (idxs[0] + yShiftAdd) % 12, v0 = vals[0];
      const p1 = (idxs[1] + yShiftAdd) % 12, v1 = vals[1];
      for (let j = 0; j < M; j++) {
        const yo = j * 12;
        let c = 1.0 - (v0 * yFM[yo + p0] + v1 * yFM[yo + p1]);
        if (c < 0.0) c = 0.0;
        dPrev1[j] = c;
        sPrev1[j] = 1;
      }
    } else if (cnt === 3) {
      const p0 = (idxs[0] + yShiftAdd) % 12, v0 = vals[0];
      const p1 = (idxs[1] + yShiftAdd) % 12, v1 = vals[1];
      const p2 = (idxs[2] + yShiftAdd) % 12, v2 = vals[2];
      for (let j = 0; j < M; j++) {
        const yo = j * 12;
        let c = 1.0 - (v0 * yFM[yo + p0] + v1 * yFM[yo + p1] + v2 * yFM[yo + p2]);
        if (c < 0.0) c = 0.0;
        dPrev1[j] = c;
        sPrev1[j] = 1;
      }
    } else {
      const sp = new Int32Array(cnt);
      for (let k = 0; k < cnt; k++) sp[k] = (idxs[k] + yShiftAdd) % 12;
      for (let j = 0; j < M; j++) {
        const yo = j * 12;
        let dot = 0.0;
        for (let k = 0; k < cnt; k++) dot += vals[k] * yFM[yo + sp[k]];
        let c = 1.0 - dot;
        if (c < 0.0) c = 0.0;
        dPrev1[j] = c;
        sPrev1[j] = 1;
      }
    }
  }

  // Row 1 (no dPrev2 transition yet)
  {
    const base = 12;
    const cnt = counts[1];
    dCurr[0] = INF;
    sCurr[0] = 1;

    const sp = new Int32Array(cnt);
    for (let k = 0; k < cnt; k++) sp[k] = (idxs[base + k] + yShiftAdd) % 12;

    for (let j = 1; j < M; j++) {
      const yo = j * 12;
      let dot = 0.0;
      for (let k = 0; k < cnt; k++) dot += vals[base + k] * yFM[yo + sp[k]];
      let c = 1.0 - dot;
      if (c < 0.0) c = 0.0;

      let best = dPrev1[j - 1];
      let steps = sPrev1[j - 1];
      if (j >= 2) {
        const cand = dPrev1[j - 2] + 0.1;
        if (cand < best) {
          best = cand;
          steps = sPrev1[j - 2];
        }
      }
      dCurr[j] = best + c;
      sCurr[j] = steps + 1;
    }

    const td = dPrev2; dPrev2 = dPrev1; dPrev1 = dCurr; dCurr = td;
    const ts = sPrev2; sPrev2 = sPrev1; sPrev1 = sCurr; sCurr = ts;
  }

  const row12 = new Float32Array(12);

  // Rows 2..N-1: branch-free hot loops with sliding prev-row registers & exact periodic pruning
  for (let i = 2; i < N; i++) {
    const base = i * 12;
    const cnt = counts[i];

    dCurr[0] = INF;
    sCurr[0] = 1;
    let p1m2 = dPrev1[0];
    let p1m1 = dPrev1[1];
    let sp1m2 = sPrev1[0];
    let sp1m1 = sPrev1[1];

    if (cnt === 0) {
      {
        let best = p1m2;
        let steps = sp1m2;
        const c2 = dPrev2[0] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[0]; }
        dCurr[1] = best + 1.0;
        sCurr[1] = steps + 1;
      }
      for (let j = 2; j < M; j++) {
        let best = p1m1;
        let steps = sp1m1;
        const c1 = p1m2 + 0.1;
        if (c1 < best) { best = c1; steps = sp1m2; }
        const c2 = dPrev2[j - 1] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[j - 1]; }
        dCurr[j] = best + 1.0;
        sCurr[j] = steps + 1;
        p1m2 = p1m1; sp1m2 = sp1m1;
        p1m1 = dPrev1[j]; sp1m1 = sPrev1[j];
      }
    } else if (cnt === 1) {
      const p0 = (idxs[base] + yShiftAdd) % 12, v0 = vals[base];
      {
        let c = 1.0 - v0 * yFM[12 + p0];
        if (c < 0.0) c = 0.0;
        let best = p1m2;
        let steps = sp1m2;
        const c2 = dPrev2[0] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[0]; }
        dCurr[1] = best + c;
        sCurr[1] = steps + 1;
      }
      for (let j = 2, yo = 24; j < M; j++, yo += 12) {
        let c = 1.0 - v0 * yFM[yo + p0];
        if (c < 0.0) c = 0.0;
        let best = p1m1;
        let steps = sp1m1;
        const c1 = p1m2 + 0.1;
        if (c1 < best) { best = c1; steps = sp1m2; }
        const c2 = dPrev2[j - 1] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[j - 1]; }
        dCurr[j] = best + c;
        sCurr[j] = steps + 1;
        p1m2 = p1m1; sp1m2 = sp1m1;
        p1m1 = dPrev1[j]; sp1m1 = sPrev1[j];
      }
    } else if (cnt === 2) {
      const p0 = (idxs[base] + yShiftAdd) % 12, v0 = vals[base];
      const p1 = (idxs[base + 1] + yShiftAdd) % 12, v1 = vals[base + 1];
      {
        let c = 1.0 - (v0 * yFM[12 + p0] + v1 * yFM[12 + p1]);
        if (c < 0.0) c = 0.0;
        let best = p1m2;
        let steps = sp1m2;
        const c2 = dPrev2[0] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[0]; }
        dCurr[1] = best + c;
        sCurr[1] = steps + 1;
      }
      for (let j = 2, yo = 24; j < M; j++, yo += 12) {
        let c = 1.0 - (v0 * yFM[yo + p0] + v1 * yFM[yo + p1]);
        if (c < 0.0) c = 0.0;
        let best = p1m1;
        let steps = sp1m1;
        const c1 = p1m2 + 0.1;
        if (c1 < best) { best = c1; steps = sp1m2; }
        const c2 = dPrev2[j - 1] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[j - 1]; }
        dCurr[j] = best + c;
        sCurr[j] = steps + 1;
        p1m2 = p1m1; sp1m2 = sp1m1;
        p1m1 = dPrev1[j]; sp1m1 = sPrev1[j];
      }
    } else if (cnt === 3) {
      const p0 = (idxs[base] + yShiftAdd) % 12, v0 = vals[base];
      const p1 = (idxs[base + 1] + yShiftAdd) % 12, v1 = vals[base + 1];
      const p2 = (idxs[base + 2] + yShiftAdd) % 12, v2 = vals[base + 2];
      {
        let c = 1.0 - (v0 * yFM[12 + p0] + v1 * yFM[12 + p1] + v2 * yFM[12 + p2]);
        if (c < 0.0) c = 0.0;
        let best = p1m2;
        let steps = sp1m2;
        const c2 = dPrev2[0] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[0]; }
        dCurr[1] = best + c;
        sCurr[1] = steps + 1;
      }
      for (let j = 2, yo = 24; j < M; j++, yo += 12) {
        let c = 1.0 - (v0 * yFM[yo + p0] + v1 * yFM[yo + p1] + v2 * yFM[yo + p2]);
        if (c < 0.0) c = 0.0;
        let best = p1m1;
        let steps = sp1m1;
        const c1 = p1m2 + 0.1;
        if (c1 < best) { best = c1; steps = sp1m2; }
        const c2 = dPrev2[j - 1] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[j - 1]; }
        dCurr[j] = best + c;
        sCurr[j] = steps + 1;
        p1m2 = p1m1; sp1m2 = sp1m1;
        p1m1 = dPrev1[j]; sp1m1 = sPrev1[j];
      }
    } else if (cnt === 4) {
      const p0 = (idxs[base] + yShiftAdd) % 12, v0 = vals[base];
      const p1 = (idxs[base + 1] + yShiftAdd) % 12, v1 = vals[base + 1];
      const p2 = (idxs[base + 2] + yShiftAdd) % 12, v2 = vals[base + 2];
      const p3 = (idxs[base + 3] + yShiftAdd) % 12, v3 = vals[base + 3];
      {
        let c = 1.0 - (v0 * yFM[12 + p0] + v1 * yFM[12 + p1] + v2 * yFM[12 + p2] + v3 * yFM[12 + p3]);
        if (c < 0.0) c = 0.0;
        let best = p1m2;
        let steps = sp1m2;
        const c2 = dPrev2[0] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[0]; }
        dCurr[1] = best + c;
        sCurr[1] = steps + 1;
      }
      for (let j = 2, yo = 24; j < M; j++, yo += 12) {
        let c = 1.0 - (v0 * yFM[yo + p0] + v1 * yFM[yo + p1] + v2 * yFM[yo + p2] + v3 * yFM[yo + p3]);
        if (c < 0.0) c = 0.0;
        let best = p1m1;
        let steps = sp1m1;
        const c1 = p1m2 + 0.1;
        if (c1 < best) { best = c1; steps = sp1m2; }
        const c2 = dPrev2[j - 1] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[j - 1]; }
        dCurr[j] = best + c;
        sCurr[j] = steps + 1;
        p1m2 = p1m1; sp1m2 = sp1m1;
        p1m1 = dPrev1[j]; sp1m1 = sPrev1[j];
      }
    } else {
      row12.fill(0);
      for (let k = 0; k < cnt; k++) row12[(idxs[base + k] + yShiftAdd) % 12] = vals[base + k];
      const a0 = row12[0], a1 = row12[1], a2 = row12[2], a3 = row12[3];
      const a4 = row12[4], a5 = row12[5], a6 = row12[6], a7 = row12[7];
      const a8 = row12[8], a9 = row12[9], a10 = row12[10], a11 = row12[11];
      {
        const dot =
          a0 * yFM[12] + a1 * yFM[13] + a2 * yFM[14] + a3 * yFM[15] +
          a4 * yFM[16] + a5 * yFM[17] + a6 * yFM[18] + a7 * yFM[19] +
          a8 * yFM[20] + a9 * yFM[21] + a10 * yFM[22] + a11 * yFM[23];
        let c = 1.0 - dot;
        if (c < 0.0) c = 0.0;
        let best = p1m2;
        let steps = sp1m2;
        const c2 = dPrev2[0] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[0]; }
        dCurr[1] = best + c;
        sCurr[1] = steps + 1;
      }
      for (let j = 2, yo = 24; j < M; j++, yo += 12) {
        const dot =
          a0 * yFM[yo] + a1 * yFM[yo + 1] + a2 * yFM[yo + 2] + a3 * yFM[yo + 3] +
          a4 * yFM[yo + 4] + a5 * yFM[yo + 5] + a6 * yFM[yo + 6] + a7 * yFM[yo + 7] +
          a8 * yFM[yo + 8] + a9 * yFM[yo + 9] + a10 * yFM[yo + 10] + a11 * yFM[yo + 11];
        let c = 1.0 - dot;
        if (c < 0.0) c = 0.0;
        let best = p1m1;
        let steps = sp1m1;
        const c1 = p1m2 + 0.1;
        if (c1 < best) { best = c1; steps = sp1m2; }
        const c2 = dPrev2[j - 1] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[j - 1]; }
        dCurr[j] = best + c;
        sCurr[j] = steps + 1;
        p1m2 = p1m1; sp1m2 = sp1m1;
        p1m1 = dPrev1[j]; sp1m1 = sPrev1[j];
      }
    }

    // Periodic exact admissible lower-bound pruning (every 16 rows after 25% progress)
    if (hasCutoff && i >= checkFromRow && (i & 15) === 15) {
      let rowMin = INF;
      for (let j = 1; j < M; j++) {
        const v = dCurr[j];
        if (v < rowMin) rowMin = v;
      }
      if (rowMin >= maxCost) {
        let prevMin = INF;
        for (let j = 1; j < M; j++) {
          const v = dPrev1[j];
          if (v < prevMin) prevMin = v;
        }
        if (prevMin >= maxCost) return Infinity;
      }
    }

    // Rotate 3 rolling rows with zero allocation
    const td = dPrev2;
    dPrev2 = dPrev1;
    dPrev1 = dCurr;
    dCurr = td;

    const ts = sPrev2;
    sPrev2 = sPrev1;
    sPrev1 = sCurr;
    sCurr = ts;
  }

  if (targetEndOnly) {
    const val = dPrev1[M - 1];
    if (!Number.isFinite(val) || val >= INF * 0.5) return Infinity;
    return val / Math.max(sPrev1[M - 1], 1);
  }
  let minVal = INF;
  let minIdx = -1;
  for (let j = 0; j < M; j++) {
    if (dPrev1[j] < minVal) {
      minVal = dPrev1[j];
      minIdx = j;
    }
  }
  if (minIdx < 0 || !Number.isFinite(minVal) || minVal >= INF * 0.5) return Infinity;
  return minVal / Math.max(sPrev1[minIdx], 1);
}

/**
 * Exact cosine subsequence DTW with step sizes {[1,1], [1,2], [2,1]} and additive weights [0, 0.1, 0.1].
 */
export function subseqDtwScore(audioCh, ta, midiCh, tm, shift) {
  if (ta < 4 || tm < 4) return Infinity;
  const r = ((shift % 12) + 12) % 12;
  if (ta <= tm) {
    return subseqDtwPrepared(toSparseFrames(audioCh, ta), toFrameMajor(midiCh, tm), tm, (12 - r) % 12);
  }
  return subseqDtwPrepared(toSparseFrames(midiCh, tm), toFrameMajor(audioCh, ta), ta, r);
}

/**
 * Upper-tail-only (+clipBad) MAD robust Z-score (lower score = better match).
 */
export function robustZScoreArray(values, higherIsBetter = false, clipBad = 3.0) {
  const finite = [];
  for (let i = 0; i < values.length; i++) {
    if (Number.isFinite(values[i])) finite.push(values[i]);
  }
  const out = new Float64Array(values.length);
  if (finite.length === 0) {
    out.fill(clipBad);
    return out;
  }

  finite.sort((a, b) => a - b);
  const mid = finite.length >> 1;
  const med = (finite.length & 1) === 1 ? finite[mid] : 0.5 * (finite[mid - 1] + finite[mid]);

  const absDevs = finite.map((v) => Math.abs(v - med)).sort((a, b) => a - b);
  const mad =
    ((absDevs.length & 1) === 1
      ? absDevs[mid]
      : 0.5 * (absDevs[mid - 1] + absDevs[mid])) * 1.4826;

  let mean = 0.0;
  for (const v of finite) mean += v;
  mean /= finite.length;
  let varSum = 0.0;
  for (const v of finite) varSum += (v - mean) * (v - mean);
  const sd = Math.sqrt(varSum / finite.length);
  const scale = mad > 1e-6 ? mad : Math.max(sd, 1e-6);

  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) {
      out[i] = clipBad;
      continue;
    }
    const z = higherIsBetter ? (med - v) / scale : (v - med) / scale;
    out[i] = Math.min(z, clipBad);
  }
  return out;
}

function collectStage2Shifts(res, radius, allowedSet) {
  const shifts = [];
  const offsets = [0];
  for (let step = 1; step <= radius; step++) {
    offsets.push(-step, step);
  }
  for (const d of offsets) {
    const s = ((((res.jointShift + d + 6) % 12) + 12) % 12) - 6;
    if (allowedSet.has(s) && !shifts.includes(s)) shifts.push(s);
  }
  for (const extra of [res.melConShift, res.allShift]) {
    if (allowedSet.has(extra) && !shifts.includes(extra)) shifts.push(extra);
  }
  if (shifts.length === 0) shifts.push(res.jointShift);
  return shifts;
}

/**
 * Extreme-value noise-floor shift for catalog size N relative to the N=52 calibration baseline.
 * Under independent noise candidates, expected max(-Z) grows as sqrt(2 * ln(N)), adding
 * +0.391 at N=168 and 0.0 for N<=52.
 */
const REF_EXTREME_Z_52 = Math.sqrt(2.0 * Math.log(52));
function nAwareSnrShift(n) {
  return n > 52 ? Math.sqrt(2.0 * Math.log(n)) - REF_EXTREME_Z_52 : 0.0;
}

/**
 * Convert lower-is-better fused Z-scores into intuitive 0..100 UI confidence bars.
 */
function attachConfidence(ranked) {
  if (ranked.length === 0) return ranked;
  const topSlice = ranked.slice(0, Math.min(10, ranked.length));
  const best = topSlice[0].score;
  const temp = 0.85;
  let denom = 0.0;
  const exps = topSlice.map((r) => {
    const e = Math.exp(-(r.score - best) / temp);
    denom += e;
    return e;
  });

  // Scale by both Z-score separation (adjusted for catalog size N) and calibrated raw similarity
  // so silence, noise, or arpeggio-only backing stays low-confidence even with 168+ tracks.
  const deltaN = nAwareSnrShift(ranked.length);
  const absStrength = Math.max(0.0, Math.min(1.0, (-best - (0.8 + deltaN)) / 3.2));
  const bestSim = Number.isFinite(topSlice[0].similarity) ? topSlice[0].similarity : 0.0;
  const simGate = Math.max(0.25, Math.min(1.0, (bestSim - 0.30) / 0.16));
  const strength = absStrength * simGate;

  return ranked.map((r, i) => {
    const rel = i < exps.length && denom > 0 ? exps[i] / denom : 0.0;
    const confidence = Math.round(Math.max(0, Math.min(99, rel * (0.35 + 0.65 * strength) * 100)));
    return { ...r, confidence };
  });
}

/**
 * Fast semi-realtime Stage 1 modulation-aware matching for incremental updates while recording.
 */
function useCircularPartial(cfg, audioFrames) {
  return Boolean(
    cfg.partialLoopTemplates &&
      audioFrames <= Math.round((cfg.liveSubWindowMaxSec ?? Infinity) * POOLED_FPS)
  );
}

export function matchPartial(audioFeat, db, cfg = DEFAULT_CONFIG, rate = null) {
  const tracks = db.tracks;
  const rates = rate === null ? cfg.partialRates : [rate];
  const n = tracks.length;
  const { penJoint, penMc } = computeHubnessPenalties(tracks, cfg);
  const jointRaw = new Float64Array(n);
  const mcRaw = new Float64Array(n);
  const details = new Array(n);
  const audioFftCache = new Map();
  const circular = useCircularPartial(cfg, audioFeat.frames);

  for (let i = 0; i < n; i++) {
    const res = jointCorrDetails(
      audioFeat,
      tracks[i],
      cfg,
      rates,
      true,
      audioFftCache,
      cfg.partialMaxBlocks ?? 4,
      false, // allShift is unused in matchPartial
      circular
    );
    details[i] = res;
    jointRaw[i] = res.jointScore - penJoint[i];
    mcRaw[i] = res.melConScore - penMc[i];
  }

  const zJoint = robustZScoreArray(jointRaw, true);
  const zMc = robustZScoreArray(mcRaw, true);

  const ranked = [];
  for (let i = 0; i < n; i++) {
    const score = 0.62 * zJoint[i] + 0.38 * zMc[i];
    const shift = zMc[i] < zJoint[i] ? details[i].melConShift : details[i].jointShift;
    const shiftPath = details[i].confirmedShiftPath;
    ranked.push({
      name: tracks[i].name,
      filename: tracks[i].filename,
      globalIdx: i,
      rate: details[i].bestRate,
      bpm: rateToBpm(details[i].bestRate),
      score,
      evidence: liveEvidence(zJoint[i], zMc[i], cfg),
      shift,
      shiftPath,
      similarity: jointRaw[i],
    });
  }
  ranked.sort((a, b) => a.score - b.score);
  return attachConfidence(ranked);
}

/**
 * Sub-window ranges [start, end) for a live window, or null when it is matched as one window
 * (short enough for one looped match, or long enough for the unlooped whole-window match).
 * Sub-windows are laid out from the newest audio backwards so the latest ~10 s is always one.
 */
export function liveSubWindowRanges(frames, cfg = DEFAULT_CONFIG, startFrame = 0, rate = 1.0) {
  const effRate = Number.isFinite(rate) && rate > 1.2 ? rate : 1.0;
  const subSec = effRate > 1.2 ? Math.min(20.0, cfg.liveSubWindowSec * effRate) : cfg.liveSubWindowSec;
  const hopSec = effRate > 1.2 ? subSec * 0.5 : cfg.liveSubWindowHopSec;
  const sub = Math.round(subSec * POOLED_FPS);
  const hop = Math.max(1, Math.round(hopSec * POOLED_FPS));
  const maxFrames = Math.round(cfg.liveSubWindowMaxSec * POOLED_FPS);
  if (!(sub > 0) || frames <= sub + Math.round(0.5 * POOLED_FPS) || frames > maxFrames) return null;
  // Always anchor older sub-windows to global multiples of `hop` (even when startFrame === 0
  // during the first 20-30 s or in whole-session mode) so completed sub-windows stay immutable
  // and hit the completed-window / unit / DTW caches at O(1) cost.
  const gStart = startFrame || 0;
  const gNewest = gStart + frames - sub;
  const ranges = [[frames - sub, frames]];
  const gFirst = Math.ceil(gStart / hop) * hop;
  const gLast = Math.floor((gNewest - 1) / hop) * hop;
  for (let g = gLast; g >= gFirst; g -= hop) {
    const loc = g - gStart;
    ranges.push([loc, loc + sub]);
  }
  if (ranges.length === 1) ranges.push([0, sub]);
  return ranges;
}

/**
 * Cache key & content hash for a finalized live sub-window [localStart, localEnd) at `rate`,
 * or null if the window still includes uncommitted tail frames.
 * Allows both single-thread `matchPartialLive` and coordinator `worker.js` to skip all worker
 * RPCs, shortlist selection, and DTW merging for already-completed anchored sub-windows.
 */
export function liveSubWindowCacheKey(audioFeat, localStart, localEnd, rate) {
  if (
    !audioFeat ||
    typeof audioFeat.startFrame !== "number" ||
    typeof audioFeat.stableEndFrame !== "number"
  ) {
    return null;
  }
  const len = localEnd - localStart;
  if (len < 16) return null;
  const gs = audioFeat.startFrame + localStart;
  const ge = audioFeat.startFrame + localEnd;
  if (ge > audioFeat.stableEndFrame) return null;
  const rKey = rate === null || rate === undefined ? 0 : Math.round(rate * 1000);
  const h1 = hashAudioBlock(audioFeat, localStart, len);
  const mid = localStart + (len >> 2);
  const h2 = hashAudioBlock(audioFeat, mid, len >> 1);
  return {
    key: `${rKey}:${gs}:${ge}`,
    anyKey: `any:${gs}:${ge}`,
    ageFrames: audioFeat.frames - localEnd,
    hash: h1 + 1.73 * h2,
  };
}

/** Live windows longer than one ~10 s sub-window also get whole-window key tracks. */
export function liveWantsKeyTracks(frames, cfg = DEFAULT_CONFIG) {
  return (cfg.keyTrackTopK ?? 0) > 0 && frames > Math.round(((cfg.liveSubWindowSec ?? 10) + 0.5) * POOLED_FPS);
}

/** Config for fusing one live update: sub-window updates use their own DTW shortlist & weight. */
const subWindowCfgCache = new WeakMap();
export function liveFusionConfig(cfg, subWindows) {
  if (!subWindows) return cfg;
  let c = subWindowCfgCache.get(cfg);
  if (!c) {
    c = {
      ...cfg,
      liveDtwTopK: cfg.liveSubWindowDtwTopK ?? cfg.liveDtwTopK,
      liveFuseWDtwContrast: cfg.liveSubWindowFuseWDtwContrast ?? cfg.liveFuseWDtwContrast,
    };
    subWindowCfgCache.set(cfg, c);
  }
  return c;
}

export function sliceLiveWindow(audioFeat, start, end) {
  return sliceAudioFeat(audioFeat, start, end);
}

/**
 * Merge per-sub-window live rankings: every song keeps its best (lowest) score and evidence,
 * with the shift details of the sub-window where it matched best.
 */
export function combineLiveSubWindows(rankedLists) {
  if (!rankedLists || rankedLists.length === 0) return [];
  if (rankedLists.length === 1) return rankedLists[0];
  const first = rankedLists[0];
  const canIndex = first.length > 0 && typeof first[0].globalIdx === "number";
  if (canIndex) {
    const n = first.length;
    const best = new Array(n);
    for (let i = 0; i < n; i++) {
      const r = first[i];
      best[r.globalIdx] = { ...r };
    }
    for (let w = 1; w < rankedLists.length; w++) {
      const list = rankedLists[w];
      for (let i = 0; i < list.length; i++) {
        const r = list[i];
        const cur = best[r.globalIdx];
        if (!cur) {
          best[r.globalIdx] = { ...r };
          continue;
        }
        const evidence = r.evidence < cur.evidence ? r.evidence : cur.evidence;
        if (r.score < cur.score) best[r.globalIdx] = { ...r, evidence };
        else cur.evidence = evidence;
      }
    }
    const ranked = best.filter(Boolean);
    ranked.sort((a, b) => a.score - b.score);
    return attachConfidence(ranked);
  }
  const best = new Map();
  for (const list of rankedLists) {
    for (const r of list) {
      const cur = best.get(r.filename);
      if (!cur) {
        best.set(r.filename, { ...r });
        continue;
      }
      const evidence = Math.min(cur.evidence, r.evidence);
      if (r.score < cur.score) best.set(r.filename, { ...r, evidence });
      else cur.evidence = evidence;
    }
  }
  const ranked = Array.from(best.values());
  ranked.sort((a, b) => a.score - b.score);
  return attachConfidence(ranked);
}

/**
 * Session tempo for live matching.
 *
 * All songs are scored at one shared rate. Every liveTempoProbeEverySec (or slower once
 * confidently locked) the best score reached at every candidate rate feeds an exponential
 * moving average with time constant liveTempoTauSec, while 1.0 receives `liveTempoPrior`
 * so noise never pulls normal-speed sessions off 1.0.
 */
export function createLiveTempo(cfg = DEFAULT_CONFIG) {
  let rate = 1.0;
  let anchorRate = 1.0;
  let fineRate = 1.0;
  let fineHist = [];
  let fineTrackIdx = -1;
  let fineTrackSinceSec = 0;
  let ema = new Map();
  let lastT = null;
  let lastWideT = null;
  let lastRefineT = null;
  return {
    get rate() {
      return rate;
    },
    get anchorRate() {
      return anchorRate;
    },
    get fineRate() {
      return fineRate;
    },
    get bpm() {
      return rateToBpm(fineRate);
    },
    reset() {
      rate = 1.0;
      anchorRate = 1.0;
      fineRate = 1.0;
      fineHist = [];
      fineTrackIdx = -1;
      fineTrackSinceSec = 0;
      ema = new Map();
      lastT = null;
      lastWideT = null;
      lastRefineT = null;
    },
    /** Probe every liveTempoProbeEverySec while searching, or slower once confidently locked. */
    shouldProbe(tSec, topConf = 0) {
      if (lastT === null) return true;
      const lockedConf = cfg.liveTempoLockedConf ?? 70;
      const every =
        topConf >= lockedConf
          ? cfg.liveTempoLockedProbeEverySec ?? cfg.liveTempoProbeEverySec ?? 0
          : cfg.liveTempoProbeEverySec ?? 0;
      return tSec - lastT >= every - 1e-6;
    },
    /** Fire lightweight fine BPM refinement every ~1.5 s once a song is reasonably locked. */
    shouldRefineBpm(tSec, topConf = 0) {
      if (cfg.liveBpmRefineEnabled === false || topConf < 30) return false;
      if (lastRefineT === null) return true;
      const every = cfg.liveBpmRefineEverySec ?? 1.5;
      return tSec - lastRefineT >= every - 1e-6;
    },
    /** Track how long the current #1 song has stayed stable (used to safely widen BPM window). */
    noteTopTrack(globalIdx, tSec) {
      if (typeof globalIdx !== "number" || globalIdx < 0) return 0;
      if (globalIdx !== fineTrackIdx) {
        fineTrackIdx = globalIdx;
        fineTrackSinceSec = tSec;
        fineHist = [];
      }
      return Math.max(0, tSec - fineTrackSinceSec);
    },
    /** Fire wide-BPM 4x discovery only when not confidently locked (near-zero cost on normal songs). */
    shouldWideProbe(tSec, topConf = 0) {
      if (cfg.liveWideTempoEnabled === false) return false;
      const trigConf = cfg.liveWideTriggerConf ?? 35;
      if (topConf >= trigConf) return false;
      if (lastWideT === null) return true;
      const every = cfg.liveWideEverySec ?? 2.0;
      return tSec - lastWideT >= every - 1e-6;
    },
    markWideProbed(tSec) {
      lastWideT = tSec;
    },
    jumpTo(newRate, tSec) {
      const minR = cfg.minRate ?? 0.67;
      const maxR = cfg.maxRate ?? 3.00;
      const clamped = Math.max(minR, Math.min(maxR, newRate));
      rate = clamped;
      anchorRate = Math.abs(clamped - 1.0) <= 0.08 ? 1.0 : clamped;
      fineRate = clamped;
      fineHist = [clamped];
      ema = new Map();
      lastT = tSec;
      lastWideT = tSec;
      lastRefineT = null;
      return rate;
    },
    setFineRate(newFineRate, tSec = null) {
      if (typeof tSec === "number") lastRefineT = tSec;
      if (!Number.isFinite(newFineRate) || newFineRate <= 0) return fineRate;
      const minR = cfg.minRate ?? 0.67;
      const maxR = cfg.maxRate ?? 3.00;
      const clamped = Math.max(minR, Math.min(maxR, newFineRate));
      // Aggregate via 5-sample rolling median so a single noisy 10s window never drags 165 -> 164
      if (fineHist.length > 0 && Math.abs(clamped / fineHist[fineHist.length - 1] - 1.0) > 0.05) {
        fineHist = [clamped];
      } else {
        fineHist.push(clamped);
        if (fineHist.length > 5) fineHist.shift();
      }
      const sorted = fineHist.slice().sort((a, b) => a - b);
      const med = sorted[sorted.length >> 1];
      if (Math.abs(med / fineRate - 1.0) <= 0.04) {
        fineRate = 0.45 * fineRate + 0.55 * med;
      } else {
        fineRate = med;
      }
      return fineRate;
    },
    /** tops: Map<rate, best jointRaw among the songs scored at that rate> */
    update(tSec, tops) {
      const dt = lastT === null ? null : Math.max(0, tSec - lastT);
      lastT = tSec;
      const keep = dt === null ? 0.0 : Math.exp(-dt / Math.max(cfg.liveTempoTauSec, 1e-3));
      // Prune unprobed keys so stale edge/wide rates cannot stay frozen and resurrect during breaks.
      for (const r of [...ema.keys()]) {
        if (!tops.has(r)) ema.delete(r);
      }
      for (const [r, v] of tops) {
        if (!Number.isFinite(v)) continue;
        const prev = ema.get(r);
        ema.set(r, prev === undefined ? v : keep * prev + (1.0 - keep) * v);
      }
      const inNormalRegime = Math.abs(anchorRate - 1.0) <= 0.08;
      const priorKey = inNormalRegime ? 1.0 : anchorRate;
      const priorVal = inNormalRegime ? (cfg.liveTempoPrior ?? 0) : 0.5 * (cfg.liveTempoPrior ?? 0);
      const hasPrior = ema.has(priorKey);
      let best = hasPrior ? priorKey : rate;
      let bestV = hasPrior
        ? ema.get(priorKey) + priorVal
        : ema.has(rate)
        ? ema.get(rate)
        : -Infinity;
      for (const [r, v] of ema) {
        const effV = Math.abs(r - priorKey) < 1e-4 ? v + priorVal : v;
        if (effV > bestV) {
          best = r;
          bestV = effV;
        }
      }
      if (Math.abs(best - rate) > 1e-4) {
        rate = best;
        fineRate = best;
        fineHist = [best];
        lastRefineT = null;
      }
      return rate;
    },
  };
}

const LIVE_TEMPLATE_STRETCH_MAX_DEV = 0.14;

/**
 * Best jointRaw per rate over the given songs (global indices) of a shard.
 * Near-1.0 rates (|r - 1.0| <= 0.14) stretch templates against unresampled audio so probe scores
 * stay apples-to-apples with the 15-frame cached live pipeline (avoiding audio-resampling smoothing
 * bias). Wide rates stretch the single audio window against canonical rate=1.0 templates.
 */
export function probeTempoShard(audioFeat, shardTracks, penJoint, cfg, globalIdxs, rates) {
  const want = new Set(globalIdxs);
  const tops = rates.map(() => -Infinity);
  const circular = useCircularPartial(cfg, audioFeat.frames);
  const useFastCirc = circular && cfg.shifts.length > 2 && audioFeat.frames >= 4;
  const maxBlocks = cfg.partialMaxBlocks ?? 4;
  const wMcRaw = cfg.wMel + cfg.wContrast;
  const wSum = Math.max(cfg.wAll + wMcRaw, 1e-8);
  const alpha = cfg.wAll / wSum;
  const beta = wMcRaw / wSum;

  const nearFftCache = new Map();
  let nearPlan = null;
  const getNearPlan = () => {
    if (nearPlan) return nearPlan;
    if (!useFastCirc) {
      nearPlan = { nBlocks: 0, edges: null, blens: null, maxBl: 0 };
      return nearPlan;
    }
    const nBlocks = chooseBlockCount(audioFeat.frames, cfg, maxBlocks);
    const edges = makeBlockEdges(audioFeat.frames, nBlocks);
    const blens = new Int32Array(nBlocks);
    let maxBl = 0;
    for (let q = 0; q < nBlocks; q++) {
      const bl = edges[q + 1] - edges[q];
      blens[q] = bl;
      if (bl > maxBl) maxBl = bl;
    }
    nearPlan = { nBlocks, edges, blens, maxBl };
    return nearPlan;
  };

  const audioStretchCache = new Map();
  const ratePlans = rates.map((r) => {
    if (Math.abs(r - 1.0) <= LIVE_TEMPLATE_STRETCH_MAX_DEV) {
      const np = getNearPlan();
      return { templateStretch: true, rate: r, af: audioFeat, fftCache: nearFftCache, ...np };
    }
    const af = getStretchedAudioFeat(audioFeat, r, audioStretchCache);
    const fftCache = new Map();
    if (!useFastCirc) return { templateStretch: false, rate: r, af, fftCache, nBlocks: 0, edges: null, blens: null, maxBl: 0 };
    const nBlocks = chooseBlockCount(af.frames, cfg, maxBlocks);
    const edges = makeBlockEdges(af.frames, nBlocks);
    const blens = new Int32Array(nBlocks);
    let maxBl = 0;
    for (let q = 0; q < nBlocks; q++) {
      const bl = edges[q + 1] - edges[q];
      blens[q] = bl;
      if (bl > maxBl) maxBl = bl;
    }
    return { templateStretch: false, rate: r, af, fftCache, nBlocks, edges, blens, maxBl };
  });

  for (const tr of shardTracks) {
    if (!want.has(tr.globalIdx)) continue;
    let stCanon = null;
    for (let ri = 0; ri < rates.length; ri++) {
      const rp = ratePlans[ri];
      let jointScore;
      if (useFastCirc) {
        const st = rp.templateStretch
          ? getStretchedTrack(tr, rp.rate)
          : (stCanon || (stCanon = getStretchedTrack(tr, 1.0)));
        const { eOut, nValid } = blockCorrCircularSingleCue2D(
          rp.af, st, rp.nBlocks, rp.edges, rp.blens, rp.maxBl, cfg, rp.fftCache, alpha, beta
        );
        const vj = viterbiAllLags(
          eOut, rp.nBlocks, cfg.shifts, nValid, cfg.modulationPenalty,
          rp.nBlocks >= 3, cfg.segmentRobustWeight, true,
          cfg.modulationDisplayMinGain ?? 0.035, cfg.modulationDisplayMinEmit ?? 0.32
        );
        jointScore = vj.score;
      } else {
        const res = jointCorrDetails(
          rp.af,
          tr,
          cfg,
          [rp.templateStretch ? rp.rate : 1.0],
          true,
          rp.fftCache,
          maxBlocks,
          false,
          circular,
          false
        );
        jointScore = res.jointScore;
      }
      const v = jointScore - penJoint[tr.globalIdx];
      if (v > tops[ri]) tops[ri] = v;
    }
  }
  return rates.map((r, i) => ({ rate: r, top: tops[i] }));
}

// ============================================================================
// Incremental non-overlapping 15-frame circular unit correlation cache for live monitoring.
//
// Finalized 15-frame (~0.70 s) audio units [u*15, (u+1)*15) are correlated ONCE per track
// using wrapPad=16 (N=288 smooth PFA across ALL tempos 0.94..1.06 for 48/52 tracks!) and
// cached session-phase-aligned on `st.liveUnitCache`.
// Every ~10 s live (sub-)window [gs, ge) (len >= 200) is covered with ZERO window shrinkage
// and ZERO boundary snapping as EXACTLY 7 non-overlapping blocks:
//   head [gs, u0*15) (25..40f) + 5 paired cached 30f blocks (150f) + tail [(u0+10)*15, ge) (25..40f).
// Exact finalized sub-windows (ge <= S, e.g. [0, 215] or exact 5s-hop repeats) are also
// memoized in `st.liveWinCache` (0 ms).
// ============================================================================
const LIVE_CACHE_UNIT = 15;
const LIVE_CACHE_MAX_UNITS = 64;
const LIVE_WIN_CACHE_MAX = 48;

function hashAudioBlock(audioFeat, localStart, bl) {
  const ta = audioFeat.frames;
  const t0 = localStart;
  const t1 = localStart + (bl >> 1);
  const t2 = localStart + bl - 1;
  const a = audioFeat.allCorr;
  const c = audioFeat.melodyContrast;
  let h = bl * 131.0;
  for (let p = 0; p < 12; p++) {
    const off = p * ta;
    const w = p + 1.13;
    h += w * (a[off + t0] * 3.1 + a[off + t1] * 5.7 + a[off + t2] * 7.3 + c[off + t0] * 11.1 + c[off + t2] * 13.7);
  }
  return h;
}

function getOrComputeAudioBlockFft(audioFeat, localStart, bl, nFft, blockFftCache) {
  const key = nFft * 131072 + localStart * 64 + bl;
  let hit = blockFftCache.get(key);
  if (hit) return hit;
  const ta = audioFeat.frames;
  hit = {
    all: fftPitchRows2DHalf(audioFeat.allCorr, ta, nFft, localStart, bl),
    mel: fftPitchRows2DHalf(audioFeat.melodyCorr, ta, nFft, localStart, bl),
    con: fftPitchRows2DHalf(audioFeat.melodyContrast, ta, nFft, localStart, bl),
  };
  blockFftCache.set(key, hit);
  return hit;
}

const liveBlockScratch = {
  cap: 0,
  hJ: new Float32Array(0),
  hM: new Float32Array(0),
  tJ: new Float32Array(0),
  tM: new Float32Array(0),
};

function ensureLiveBlockScratch(size) {
  if (size > liveBlockScratch.cap) {
    liveBlockScratch.cap = size;
    liveBlockScratch.hJ = new Float32Array(size);
    liveBlockScratch.hM = new Float32Array(size);
    liveBlockScratch.tJ = new Float32Array(size);
    liveBlockScratch.tM = new Float32Array(size);
  }
  return liveBlockScratch;
}

function getOrComputeAudioBlockFftScaled(audioFeat, localStart, bl, nFft, alpha, beta, blockFftCache) {
  const key = `j:${nFft}:${localStart}:${bl}:${Math.round(alpha * 1e4)}:${Math.round(beta * 1e4)}`;
  let hit = blockFftCache.get(key);
  if (hit) return hit;
  const base = getOrComputeAudioBlockFft(audioFeat, localStart, bl, nFft, blockFftCache);
  const scaleArr = (src, s) => {
    const out = new Float32Array(src.length);
    for (let i = 0; i < src.length; i++) out[i] = src[i] * s;
    return out;
  };
  hit = {
    all: { re: scaleArr(base.all.re, alpha), im: scaleArr(base.all.im, alpha) },
    mel: { re: scaleArr(base.mel.re, beta), im: scaleArr(base.mel.im, beta) },
    con: { re: scaleArr(base.con.re, beta), im: scaleArr(base.con.im, beta) },
  };
  blockFftCache.set(key, hit);
  return hit;
}

/**
 * Joint-only variant of `computeAlignedCircularBlock` (12 shifts, lag-major `[phi * 12 + si]`).
 * Fuses `all + mel + con` in 1 pitch IDFT + 6 IFFTs (2 shifts packed per IFFT) while reusing
 * the exact same `getTrackCircularFft2D` cache (~2x faster `fullKeyTrack`).
 */
function computeAlignedCircularBlockJointOnly(
  audioFeat,
  st,
  localStart,
  bl,
  gStart,
  cfg,
  blockFftCache,
  dstJoint
) {
  const F = st.frames;
  const minPad = Math.max(38, bl - 1);
  const nFft = nextSmoothFft(F + minPad);
  const wrapPad = nFft - F;
  const half = nFft >> 1;
  const nFreq = half + 1;

  const shifts = cfg.shifts;
  const wMcRaw = cfg.wMel + cfg.wContrast;
  const wMcDenom = Math.max(wMcRaw, 1e-8);
  const wmN = cfg.wMel / wMcDenom;
  const wcN = cfg.wContrast / wMcDenom;
  const wSum = Math.max(cfg.wAll + wMcRaw, 1e-8);
  const alpha = cfg.wAll / wSum;
  const beta = wMcRaw / wSum;
  const invB12 = 1.0 / (12.0 * nFft * Math.max(bl, 1));

  const longFft = getTrackCircularFft2D(st, wrapPad, nFft, wmN, wcN);
  const blk = getOrComputeAudioBlockFftScaled(audioFeat, localStart, bl, nFft, alpha, beta, blockFftCache);
  const { plan, tw, allShiftRe, allShiftIm, zRe, zIm } = getFftScratch(nFft);

  correlate3Cue2dPrescaled(
    longFft.all.re, longFft.all.im,
    longFft.mel.re, longFft.mel.im,
    longFft.con.re, longFft.con.im,
    blk.all.re, blk.all.im,
    blk.mel.re, blk.mel.im,
    blk.con.re, blk.con.im,
    half, nFreq, allShiftRe, allShiftIm
  );

  const eJoint = dstJoint || new Float32Array(12 * F);
  const shiftMod = ((gStart % F) + F) % F;
  const split = F - shiftMod;

  for (let si = 0; si < 12; si += 2) {
    const rA = (12 - (((shifts[si] % 12) + 12) % 12)) % 12;
    const rB = (12 - (((shifts[si + 1] % 12) + 12) % 12)) % 12;
    packAndIfftTwoShifts(allShiftRe, allShiftIm, rA, rB, nFft, zRe, zIm, plan, tw);

    for (let phi = 0, dst = si; phi < split; phi++, dst += 12) {
      const u = phi + shiftMod;
      let va = zRe[u] * invB12;
      if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
      let vb = zIm[u] * invB12;
      if (vb > 1.0) vb = 1.0; else if (vb < -1.0) vb = -1.0;
      eJoint[dst] = va;
      eJoint[dst + 1] = vb;
    }
    for (let phi = split, dst = split * 12 + si; phi < F; phi++, dst += 12) {
      const u = phi - split;
      let va = zRe[u] * invB12;
      if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
      let vb = zIm[u] * invB12;
      if (vb > 1.0) vb = 1.0; else if (vb < -1.0) vb = -1.0;
      eJoint[dst] = va;
      eJoint[dst + 1] = vb;
    }
  }
  return eJoint;
}

function computeAlignedCircularBlock(
  audioFeat,
  st,
  localStart,
  bl,
  gStart,
  cfg,
  blockFftCache,
  dstJoint = null,
  dstMc = null
) {
  const F = st.frames;
  // Unified smooth-FFT circular wrapPad: shares one cached spectrum per smooth nFft across
  // all Live, Window, Wide, and KeyTrack block lengths with zero extra FFT size.
  const minPad = Math.max(38, bl - 1);
  const nFft = nextSmoothFft(F + minPad);
  const wrapPad = nFft - F;

  const shifts = cfg.shifts;
  const nShifts = shifts.length;
  const wMcRaw = cfg.wMel + cfg.wContrast;
  const wMcDenom = Math.max(wMcRaw, 1e-8);
  const wmN = cfg.wMel / wMcDenom;
  const wcN = cfg.wContrast / wMcDenom;
  const wSum = Math.max(cfg.wAll + wMcRaw, 1e-8);
  const invWSum = 1.0 / wSum;
  const wAll = cfg.wAll;
  const invB12 = 1.0 / (12.0 * nFft * Math.max(bl, 1));

  const longFft = getTrackCircularFft2D(st, wrapPad, nFft, wmN, wcN);
  const blk = getOrComputeAudioBlockFft(audioFeat, localStart, bl, nFft, blockFftCache);

  const { plan, tw, allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, zRe, zIm } = getFftScratch(nFft);
  correlate2dToShiftSpectra(longFft, blk, nFft, wmN, wcN, allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, true);

  const eJoint = dstJoint || new Float32Array(nShifts * F);
  const eMc = dstMc || new Float32Array(nShifts * F);
  const shiftMod = ((gStart % F) + F) % F;
  const split = F - shiftMod;

  if (nShifts === 12) {
    // Store lag-major [phi * 12 + si] so register-only Viterbi reads 1 contiguous cache line per lag.
    for (let si = 0; si < 12; si++) {
      const r = ((shifts[si] % 12) + 12) % 12;
      const rIdx = (12 - r) % 12;
      packAndIfftShift(allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, rIdx, nFft, zRe, zIm, plan, tw);

      for (let phi = 0, dst = si; phi < split; phi++, dst += 12) {
        const u = phi + shiftMod;
        let va = zRe[u] * invB12;
        if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
        let vm = zIm[u] * invB12;
        if (vm > 1.0) vm = 1.0; else if (vm < -1.0) vm = -1.0;
        eMc[dst] = vm;
        eJoint[dst] = (wAll * va + wMcRaw * vm) * invWSum;
      }
      for (let phi = split, dst = split * 12 + si; phi < F; phi++, dst += 12) {
        const u = phi - split;
        let va = zRe[u] * invB12;
        if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
        let vm = zIm[u] * invB12;
        if (vm > 1.0) vm = 1.0; else if (vm < -1.0) vm = -1.0;
        eMc[dst] = vm;
        eJoint[dst] = (wAll * va + wMcRaw * vm) * invWSum;
      }
    }
  } else {
    for (let si = 0; si < nShifts; si++) {
      const r = ((shifts[si] % 12) + 12) % 12;
      const rIdx = (12 - r) % 12;
      packAndIfftShift(allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, rIdx, nFft, zRe, zIm, plan, tw);

      const dstOff = si * F;
      for (let phi = 0; phi < split; phi++) {
        const u = phi + shiftMod;
        let va = zRe[u] * invB12;
        if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
        let vm = zIm[u] * invB12;
        if (vm > 1.0) vm = 1.0; else if (vm < -1.0) vm = -1.0;
        eMc[dstOff + phi] = vm;
        eJoint[dstOff + phi] = (wAll * va + wMcRaw * vm) * invWSum;
      }
      for (let phi = split; phi < F; phi++) {
        const u = phi - split;
        let va = zRe[u] * invB12;
        if (va > 1.0) va = 1.0; else if (va < -1.0) va = -1.0;
        let vm = zIm[u] * invB12;
        if (vm > 1.0) vm = 1.0; else if (vm < -1.0) vm = -1.0;
        eMc[dstOff + phi] = vm;
        eJoint[dstOff + phi] = (wAll * va + wMcRaw * vm) * invWSum;
      }
    }
  }
  return { eJoint, eMc };
}

/**
 * Zero-copy lag-outer register-only 12-shift Viterbi over single or paired pre-aligned Float32Array maps.
 * Each block entry is `{ a: Float32Array, b: Float32Array|null, bl: number }`.
 * When `nShifts === 12`, arrays are lag-major `[lag * 12 + si]` and all 12 DP states stay in CPU registers
 * across all blocks (zero `dp` array memory traffic!).
 */
function viterbiAlignedBlocks(
  blocks,
  shifts,
  nValid,
  penalty,
  useSegmentRobust,
  segmentRobustWeight,
  backtrack,
  minDisplayGain,
  minDisplayEmit
) {
  const nBlocks = blocks.length;
  const nShifts = shifts.length;
  const strideQ = nShifts * nValid;

  let totalBl = 0;
  for (let q = 0; q < nBlocks; q++) totalBl += blocks[q].bl;
  const wtScale = nBlocks / Math.max(totalBl, 1);

  let bestTotal = -1e9;
  let lastSi = 0;
  let bestLag = 0;

  if (nShifts === 12) {
    const a0 = blocks[0].a;
    const b0 = blocks[0].b;
    const w0 = blocks[0].bl * wtScale;
    const hw0 = 0.5 * w0;

    // Pre-extract per-block references and weights out of the lag loop
    const aArr = new Array(nBlocks);
    const bArr = new Array(nBlocks);
    const wArr = new Float64Array(nBlocks);
    let anyB = false;
    for (let q = 0; q < nBlocks; q++) {
      aArr[q] = blocks[q].a;
      bArr[q] = blocks[q].b;
      if (blocks[q].b) anyB = true;
      wArr[q] = (blocks[q].b ? 0.5 : 1.0) * blocks[q].bl * wtScale;
    }

    if (!anyB) {
      // Specialized 7-block constant-prefix-weight unrolled Math.max path (~2.0x faster, bit-exact):
      // blocks[0..5] all have equal bl (= 30 in planLiveWindow7Blocks), so factoring out `wP` eliminates
      // 72 multiplications per lag and lowers every transition to branchless ARM64 fmax instructions.
      const bl0 = blocks[0].bl;
      if (
        nBlocks === 7 &&
        bl0 > 0 &&
        blocks[1].bl === bl0 &&
        blocks[2].bl === bl0 &&
        blocks[3].bl === bl0 &&
        blocks[4].bl === bl0 &&
        blocks[5].bl === bl0
      ) {
        const wP = bl0 * wtScale;
        const penS = penalty / wP;
        const wTailRel = blocks[6].bl / bl0;
        const a1 = aArr[1], a2 = aArr[2], a3 = aArr[3], a4 = aArr[4], a5 = aArr[5], a6 = aArr[6];
        for (let l = 0, o = 0; l < nValid; l++, o += 12) {
          let d0 = a0[o], d1 = a0[o + 1], d2 = a0[o + 2], d3 = a0[o + 3];
          let d4 = a0[o + 4], d5 = a0[o + 5], d6 = a0[o + 6], d7 = a0[o + 7];
          let d8 = a0[o + 8], d9 = a0[o + 9], d10 = a0[o + 10], d11 = a0[o + 11];
          let jp = Math.max(Math.max(d0, d1, d2, d3), Math.max(d4, d5, d6, d7), Math.max(d8, d9, d10, d11)) - penS;
          d0 = a1[o] + Math.max(d0, jp); d1 = a1[o + 1] + Math.max(d1, jp);
          d2 = a1[o + 2] + Math.max(d2, jp); d3 = a1[o + 3] + Math.max(d3, jp);
          d4 = a1[o + 4] + Math.max(d4, jp); d5 = a1[o + 5] + Math.max(d5, jp);
          d6 = a1[o + 6] + Math.max(d6, jp); d7 = a1[o + 7] + Math.max(d7, jp);
          d8 = a1[o + 8] + Math.max(d8, jp); d9 = a1[o + 9] + Math.max(d9, jp);
          d10 = a1[o + 10] + Math.max(d10, jp); d11 = a1[o + 11] + Math.max(d11, jp);

          jp = Math.max(Math.max(d0, d1, d2, d3), Math.max(d4, d5, d6, d7), Math.max(d8, d9, d10, d11)) - penS;
          d0 = a2[o] + Math.max(d0, jp); d1 = a2[o + 1] + Math.max(d1, jp);
          d2 = a2[o + 2] + Math.max(d2, jp); d3 = a2[o + 3] + Math.max(d3, jp);
          d4 = a2[o + 4] + Math.max(d4, jp); d5 = a2[o + 5] + Math.max(d5, jp);
          d6 = a2[o + 6] + Math.max(d6, jp); d7 = a2[o + 7] + Math.max(d7, jp);
          d8 = a2[o + 8] + Math.max(d8, jp); d9 = a2[o + 9] + Math.max(d9, jp);
          d10 = a2[o + 10] + Math.max(d10, jp); d11 = a2[o + 11] + Math.max(d11, jp);

          jp = Math.max(Math.max(d0, d1, d2, d3), Math.max(d4, d5, d6, d7), Math.max(d8, d9, d10, d11)) - penS;
          d0 = a3[o] + Math.max(d0, jp); d1 = a3[o + 1] + Math.max(d1, jp);
          d2 = a3[o + 2] + Math.max(d2, jp); d3 = a3[o + 3] + Math.max(d3, jp);
          d4 = a3[o + 4] + Math.max(d4, jp); d5 = a3[o + 5] + Math.max(d5, jp);
          d6 = a3[o + 6] + Math.max(d6, jp); d7 = a3[o + 7] + Math.max(d7, jp);
          d8 = a3[o + 8] + Math.max(d8, jp); d9 = a3[o + 9] + Math.max(d9, jp);
          d10 = a3[o + 10] + Math.max(d10, jp); d11 = a3[o + 11] + Math.max(d11, jp);

          jp = Math.max(Math.max(d0, d1, d2, d3), Math.max(d4, d5, d6, d7), Math.max(d8, d9, d10, d11)) - penS;
          d0 = a4[o] + Math.max(d0, jp); d1 = a4[o + 1] + Math.max(d1, jp);
          d2 = a4[o + 2] + Math.max(d2, jp); d3 = a4[o + 3] + Math.max(d3, jp);
          d4 = a4[o + 4] + Math.max(d4, jp); d5 = a4[o + 5] + Math.max(d5, jp);
          d6 = a4[o + 6] + Math.max(d6, jp); d7 = a4[o + 7] + Math.max(d7, jp);
          d8 = a4[o + 8] + Math.max(d8, jp); d9 = a4[o + 9] + Math.max(d9, jp);
          d10 = a4[o + 10] + Math.max(d10, jp); d11 = a4[o + 11] + Math.max(d11, jp);

          jp = Math.max(Math.max(d0, d1, d2, d3), Math.max(d4, d5, d6, d7), Math.max(d8, d9, d10, d11)) - penS;
          d0 = a5[o] + Math.max(d0, jp); d1 = a5[o + 1] + Math.max(d1, jp);
          d2 = a5[o + 2] + Math.max(d2, jp); d3 = a5[o + 3] + Math.max(d3, jp);
          d4 = a5[o + 4] + Math.max(d4, jp); d5 = a5[o + 5] + Math.max(d5, jp);
          d6 = a5[o + 6] + Math.max(d6, jp); d7 = a5[o + 7] + Math.max(d7, jp);
          d8 = a5[o + 8] + Math.max(d8, jp); d9 = a5[o + 9] + Math.max(d9, jp);
          d10 = a5[o + 10] + Math.max(d10, jp); d11 = a5[o + 11] + Math.max(d11, jp);

          jp = Math.max(Math.max(d0, d1, d2, d3), Math.max(d4, d5, d6, d7), Math.max(d8, d9, d10, d11)) - penS;
          d0 = wTailRel * a6[o] + Math.max(d0, jp); d1 = wTailRel * a6[o + 1] + Math.max(d1, jp);
          d2 = wTailRel * a6[o + 2] + Math.max(d2, jp); d3 = wTailRel * a6[o + 3] + Math.max(d3, jp);
          d4 = wTailRel * a6[o + 4] + Math.max(d4, jp); d5 = wTailRel * a6[o + 5] + Math.max(d5, jp);
          d6 = wTailRel * a6[o + 6] + Math.max(d6, jp); d7 = wTailRel * a6[o + 7] + Math.max(d7, jp);
          d8 = wTailRel * a6[o + 8] + Math.max(d8, jp); d9 = wTailRel * a6[o + 9] + Math.max(d9, jp);
          d10 = wTailRel * a6[o + 10] + Math.max(d10, jp); d11 = wTailRel * a6[o + 11] + Math.max(d11, jp);

          const lMax = Math.max(Math.max(d0, d1, d2, d3), Math.max(d4, d5, d6, d7), Math.max(d8, d9, d10, d11));
          if (lMax > bestTotal) {
            bestTotal = lMax;
            bestLag = l;
            if (d0 === lMax) lastSi = 0; else if (d1 === lMax) lastSi = 1; else if (d2 === lMax) lastSi = 2;
            else if (d3 === lMax) lastSi = 3; else if (d4 === lMax) lastSi = 4; else if (d5 === lMax) lastSi = 5;
            else if (d6 === lMax) lastSi = 6; else if (d7 === lMax) lastSi = 7; else if (d8 === lMax) lastSi = 8;
            else if (d9 === lMax) lastSi = 9; else if (d10 === lMax) lastSi = 10; else lastSi = 11;
          }
        }
        bestTotal *= wP;
      } else {
        // Generic branchless fast path for non-uniform block lengths (e.g. head+5pairs+tail)
        for (let l = 0, o = 0; l < nValid; l++, o += 12) {
          let d0 = w0 * a0[o], d1 = w0 * a0[o + 1], d2 = w0 * a0[o + 2], d3 = w0 * a0[o + 3];
          let d4 = w0 * a0[o + 4], d5 = w0 * a0[o + 5], d6 = w0 * a0[o + 6], d7 = w0 * a0[o + 7];
          let d8 = w0 * a0[o + 8], d9 = w0 * a0[o + 9], d10 = w0 * a0[o + 10], d11 = w0 * a0[o + 11];

          for (let q = 1; q < nBlocks; q++) {
            const jp = Math.max(Math.max(d0, d1, d2, d3), Math.max(d4, d5, d6, d7), Math.max(d8, d9, d10, d11)) - penalty;
            const aq = aArr[q];
            const wq = wArr[q];
            d0 = wq * aq[o] + Math.max(d0, jp); d1 = wq * aq[o + 1] + Math.max(d1, jp);
            d2 = wq * aq[o + 2] + Math.max(d2, jp); d3 = wq * aq[o + 3] + Math.max(d3, jp);
            d4 = wq * aq[o + 4] + Math.max(d4, jp); d5 = wq * aq[o + 5] + Math.max(d5, jp);
            d6 = wq * aq[o + 6] + Math.max(d6, jp); d7 = wq * aq[o + 7] + Math.max(d7, jp);
            d8 = wq * aq[o + 8] + Math.max(d8, jp); d9 = wq * aq[o + 9] + Math.max(d9, jp);
            d10 = wq * aq[o + 10] + Math.max(d10, jp); d11 = wq * aq[o + 11] + Math.max(d11, jp);
          }

          const lMax = Math.max(Math.max(d0, d1, d2, d3), Math.max(d4, d5, d6, d7), Math.max(d8, d9, d10, d11));
          if (lMax > bestTotal) {
            bestTotal = lMax;
            bestLag = l;
            if (d0 === lMax) lastSi = 0; else if (d1 === lMax) lastSi = 1; else if (d2 === lMax) lastSi = 2;
            else if (d3 === lMax) lastSi = 3; else if (d4 === lMax) lastSi = 4; else if (d5 === lMax) lastSi = 5;
            else if (d6 === lMax) lastSi = 6; else if (d7 === lMax) lastSi = 7; else if (d8 === lMax) lastSi = 8;
            else if (d9 === lMax) lastSi = 9; else if (d10 === lMax) lastSi = 10; else lastSi = 11;
          }
        }
      }
    } else {
      for (let l = 0, o = 0; l < nValid; l++, o += 12) {
        let d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11;
        if (b0) {
          d0 = hw0 * (a0[o] + b0[o]); d1 = hw0 * (a0[o + 1] + b0[o + 1]);
          d2 = hw0 * (a0[o + 2] + b0[o + 2]); d3 = hw0 * (a0[o + 3] + b0[o + 3]);
          d4 = hw0 * (a0[o + 4] + b0[o + 4]); d5 = hw0 * (a0[o + 5] + b0[o + 5]);
          d6 = hw0 * (a0[o + 6] + b0[o + 6]); d7 = hw0 * (a0[o + 7] + b0[o + 7]);
          d8 = hw0 * (a0[o + 8] + b0[o + 8]); d9 = hw0 * (a0[o + 9] + b0[o + 9]);
          d10 = hw0 * (a0[o + 10] + b0[o + 10]); d11 = hw0 * (a0[o + 11] + b0[o + 11]);
        } else {
          d0 = w0 * a0[o]; d1 = w0 * a0[o + 1]; d2 = w0 * a0[o + 2]; d3 = w0 * a0[o + 3];
          d4 = w0 * a0[o + 4]; d5 = w0 * a0[o + 5]; d6 = w0 * a0[o + 6]; d7 = w0 * a0[o + 7];
          d8 = w0 * a0[o + 8]; d9 = w0 * a0[o + 9]; d10 = w0 * a0[o + 10]; d11 = w0 * a0[o + 11];
        }

        for (let q = 1; q < nBlocks; q++) {
          let m = d0;
          if (d1 > m) m = d1; if (d2 > m) m = d2; if (d3 > m) m = d3;
          if (d4 > m) m = d4; if (d5 > m) m = d5; if (d6 > m) m = d6;
          if (d7 > m) m = d7; if (d8 > m) m = d8; if (d9 > m) m = d9;
          if (d10 > m) m = d10; if (d11 > m) m = d11;
          const jp = m - penalty;
          const aq = aArr[q];
          const bq = bArr[q];
          const wq = wArr[q];
          if (bq) {
            d0 = wq * (aq[o] + bq[o]) + (d0 >= jp ? d0 : jp);
            d1 = wq * (aq[o + 1] + bq[o + 1]) + (d1 >= jp ? d1 : jp);
            d2 = wq * (aq[o + 2] + bq[o + 2]) + (d2 >= jp ? d2 : jp);
            d3 = wq * (aq[o + 3] + bq[o + 3]) + (d3 >= jp ? d3 : jp);
            d4 = wq * (aq[o + 4] + bq[o + 4]) + (d4 >= jp ? d4 : jp);
            d5 = wq * (aq[o + 5] + bq[o + 5]) + (d5 >= jp ? d5 : jp);
            d6 = wq * (aq[o + 6] + bq[o + 6]) + (d6 >= jp ? d6 : jp);
            d7 = wq * (aq[o + 7] + bq[o + 7]) + (d7 >= jp ? d7 : jp);
            d8 = wq * (aq[o + 8] + bq[o + 8]) + (d8 >= jp ? d8 : jp);
            d9 = wq * (aq[o + 9] + bq[o + 9]) + (d9 >= jp ? d9 : jp);
            d10 = wq * (aq[o + 10] + bq[o + 10]) + (d10 >= jp ? d10 : jp);
            d11 = wq * (aq[o + 11] + bq[o + 11]) + (d11 >= jp ? d11 : jp);
          } else {
            d0 = wq * aq[o] + (d0 >= jp ? d0 : jp);
            d1 = wq * aq[o + 1] + (d1 >= jp ? d1 : jp);
            d2 = wq * aq[o + 2] + (d2 >= jp ? d2 : jp);
            d3 = wq * aq[o + 3] + (d3 >= jp ? d3 : jp);
            d4 = wq * aq[o + 4] + (d4 >= jp ? d4 : jp);
            d5 = wq * aq[o + 5] + (d5 >= jp ? d5 : jp);
            d6 = wq * aq[o + 6] + (d6 >= jp ? d6 : jp);
            d7 = wq * aq[o + 7] + (d7 >= jp ? d7 : jp);
            d8 = wq * aq[o + 8] + (d8 >= jp ? d8 : jp);
            d9 = wq * aq[o + 9] + (d9 >= jp ? d9 : jp);
            d10 = wq * aq[o + 10] + (d10 >= jp ? d10 : jp);
            d11 = wq * aq[o + 11] + (d11 >= jp ? d11 : jp);
          }
        }

        if (d0 > bestTotal) { bestTotal = d0; lastSi = 0; bestLag = l; }
        if (d1 > bestTotal) { bestTotal = d1; lastSi = 1; bestLag = l; }
        if (d2 > bestTotal) { bestTotal = d2; lastSi = 2; bestLag = l; }
        if (d3 > bestTotal) { bestTotal = d3; lastSi = 3; bestLag = l; }
        if (d4 > bestTotal) { bestTotal = d4; lastSi = 4; bestLag = l; }
        if (d5 > bestTotal) { bestTotal = d5; lastSi = 5; bestLag = l; }
        if (d6 > bestTotal) { bestTotal = d6; lastSi = 6; bestLag = l; }
        if (d7 > bestTotal) { bestTotal = d7; lastSi = 7; bestLag = l; }
        if (d8 > bestTotal) { bestTotal = d8; lastSi = 8; bestLag = l; }
        if (d9 > bestTotal) { bestTotal = d9; lastSi = 9; bestLag = l; }
        if (d10 > bestTotal) { bestTotal = d10; lastSi = 10; bestLag = l; }
        if (d11 > bestTotal) { bestTotal = d11; lastSi = 11; bestLag = l; }
      }
    }
  } else {
    const scr = ensureViterbiScratch(strideQ, nBlocks, nShifts, nValid, backtrack);
    let dp = scr.dp;
    let nextDp = scr.nextDp;
    const bestPrevVal = scr.bestPrevVal;
    const a0 = blocks[0].a;
    const b0 = blocks[0].b;
    const w0 = blocks[0].bl * wtScale;
    if (b0) {
      const hw0 = 0.5 * w0;
      for (let i = 0; i < strideQ; i++) dp[i] = hw0 * (a0[i] + b0[i]);
    } else {
      for (let i = 0; i < strideQ; i++) dp[i] = w0 * a0[i];
    }
    for (let q = 1; q < nBlocks; q++) {
      for (let l = 0; l < nValid; l++) bestPrevVal[l] = dp[l];
      for (let si = 1; si < nShifts; si++) {
        const sOff = si * nValid;
        for (let l = 0; l < nValid; l++) {
          const v = dp[sOff + l];
          if (v > bestPrevVal[l]) bestPrevVal[l] = v;
        }
      }
      for (let l = 0; l < nValid; l++) bestPrevVal[l] -= penalty;
      const aq = blocks[q].a;
      const bq = blocks[q].b;
      const wq = blocks[q].bl * wtScale;
      const hwq = 0.5 * wq;
      for (let si = 0; si < nShifts; si++) {
        const sOff = si * nValid;
        if (bq) {
          for (let l = 0; l < nValid; l++) {
            const st = dp[sOff + l], jp = bestPrevVal[l];
            nextDp[sOff + l] = hwq * (aq[sOff + l] + bq[sOff + l]) + (st >= jp ? st : jp);
          }
        } else {
          for (let l = 0; l < nValid; l++) {
            const st = dp[sOff + l], jp = bestPrevVal[l];
            nextDp[sOff + l] = wq * aq[sOff + l] + (st >= jp ? st : jp);
          }
        }
      }
      const tmp = dp; dp = nextDp; nextDp = tmp;
    }
    for (let si = 0; si < nShifts; si++) {
      const sOff = si * nValid;
      for (let lag = 0; lag < nValid; lag++) {
        const v = dp[sOff + lag];
        if (v > bestTotal) { bestTotal = v; lastSi = si; bestLag = lag; }
      }
    }
  }

  if (!backtrack) {
    const sh = shifts[lastSi];
    return { score: bestTotal / nBlocks, dominantShift: sh, bestLag, pathShifts: [sh], confirmedPath: [sh], modGain: 0.0 };
  }

  const scr = ensureViterbiScratch(0, nBlocks, nShifts, 0, true);
  const lagMajor = nShifts === 12;
  const rawEmitAt = (q, si) => {
    const idx = lagMajor ? bestLag * 12 + si : si * nValid + bestLag;
    const bq = blocks[q].b;
    return bq ? 0.5 * (blocks[q].a[idx] + bq[idx]) : blocks[q].a[idx];
  };
  let mDp = scr.miniDp;
  let mNext = scr.miniNext;
  const mBack = scr.miniBack;
  const w0b = blocks[0].bl * wtScale;
  for (let si = 0; si < nShifts; si++) {
    mDp[si] = w0b * rawEmitAt(0, si);
    mBack[si] = si;
  }
  for (let q = 1; q < nBlocks; q++) {
    let bestP = mDp[0];
    let bestPi = 0;
    for (let si = 1; si < nShifts; si++) {
      if (mDp[si] > bestP) { bestP = mDp[si]; bestPi = si; }
    }
    const jumpVal = bestP - penalty;
    const bOff = q * nShifts;
    const wq = blocks[q].bl * wtScale;
    for (let si = 0; si < nShifts; si++) {
      const stayVal = mDp[si];
      const em = wq * rawEmitAt(q, si);
      if (stayVal >= jumpVal) {
        mNext[si] = em + stayVal;
        mBack[bOff + si] = si;
      } else {
        mNext[si] = em + jumpVal;
        mBack[bOff + si] = bestPi;
      }
    }
    const tmp = mDp; mDp = mNext; mNext = tmp;
  }

  let exactBestTotal = -1e9;
  let exactLastSi = 0;
  for (let si = 0; si < nShifts; si++) {
    if (mDp[si] > exactBestTotal) { exactBestTotal = mDp[si]; exactLastSi = si; }
  }
  const rawScore = exactBestTotal / nBlocks;

  const pathIdx = new Int8Array(nBlocks);
  let curr = exactLastSi;
  for (let q = nBlocks - 1; q >= 0; q--) {
    pathIdx[q] = curr;
    curr = mBack[q * nShifts + curr];
  }

  const pathShifts = new Array(nBlocks);
  const pathEmits = new Array(nBlocks);
  let nSwitches = 0;
  const shiftWeight = new Map();
  for (let q = 0; q < nBlocks; q++) {
    const si = pathIdx[q];
    const sh = shifts[si];
    const em = rawEmitAt(q, si);
    pathShifts[q] = sh;
    pathEmits[q] = em;
    if (q > 0 && si !== pathIdx[q - 1]) nSwitches++;
    shiftWeight.set(sh, (shiftWeight.get(sh) || 0.0) + blocks[q].bl * (Math.max(em, 0.0) + 1e-6));
  }

  let bestConst = -1e9;
  for (let si = 0; si < nShifts; si++) {
    let acc = 0.0;
    for (let q = 0; q < nBlocks; q++) acc += blocks[q].bl * rawEmitAt(q, si);
    const mean = acc / Math.max(totalBl, 1);
    if (mean > bestConst) bestConst = mean;
  }
  const modGain = Math.max(0.0, rawScore - bestConst);

  let domShift = pathShifts[0];
  let bestW = -1;
  for (const [sh, w] of shiftWeight.entries()) {
    if (w > bestW) { bestW = w; domShift = sh; }
  }
  const confirmedPath = filterConfirmedShiftPath(
    pathShifts,
    pathEmits,
    domShift,
    modGain,
    minDisplayGain,
    minDisplayEmit
  );

  let finalScore = rawScore;
  if (useSegmentRobust && segmentRobustWeight > 0.0 && nBlocks >= 3) {
    let minIdx = 0;
    for (let q = 1; q < nBlocks; q++) {
      if (pathEmits[q] < pathEmits[minIdx]) minIdx = q;
    }
    let wSum = 0.0;
    let blSum = 0;
    for (let q = 0; q < nBlocks; q++) {
      if (q === minIdx) continue;
      wSum += blocks[q].bl * pathEmits[q];
      blSum += blocks[q].bl;
    }
    const robEmit = wSum / Math.max(blSum, 1);
    const robScore = robEmit - (penalty * nSwitches) / nBlocks;
    finalScore = (1.0 - segmentRobustWeight) * rawScore + segmentRobustWeight * robScore;
  }

  return { score: finalScore, dominantShift: domShift, bestLag, pathShifts, confirmedPath, modGain };
}

/**
 * Key track over a whole recording for one song (used for the "whole" results).
 *
 * Stage 1 aligns ONE template loop inside the recording, so a key change between loops (the
 * usual place for it) never shows up in its shift path. Here the recording is cut into ~1.4 s
 * blocks, each correlated circularly with the looped template, and a Viterbi over
 * (template phase, key) states follows the song through the whole recording: the key may
 * change, the phase may drift by a frame (residual tempo error) or re-sync (inserted bars),
 * and blocks where the song is not playing (intro, breaks, other material) fall to a null
 * state. Returns the keys in playing order, or null when too little of the song was found.
 */
export function fullKeyTrack(audioFeat, track, rate, cfg = DEFAULT_CONFIG, blockFftCache = new Map(), liveCache = false, audioStretchCache = null) {
  const effRate = rate || 1.0;
  const stretchAudio = liveCache
    ? Math.abs(effRate - 1.0) > LIVE_TEMPLATE_STRETCH_MAX_DEV
    : Math.abs(effRate - 1.0) > 0.03;
  const af = stretchAudio ? getStretchedAudioFeat(audioFeat, effRate, audioStretchCache) : audioFeat;
  const T = af.frames;
  const B = cfg.keyTrackBlockFrames ?? 30;
  if (cfg.shifts.length !== 12) return null;
  // Blocks sit on a global grid (multiples of B since the session start) so live updates reuse
  // the emissions of finalized blocks.
  const useLiveCache = liveCache && !stretchAudio;
  const g0 = !stretchAudio && typeof audioFeat.startFrame === "number" ? audioFeat.startFrame : 0;
  const firstG = Math.ceil(g0 / B) * B;
  const nB = Math.max(0, Math.floor((g0 + T - firstG) / B));
  if (nB < 2) return null;
  // Audio-side stretching keeps the template at canonical rate=1.0 (F~=250, N=288) even for ultra-slow songs!
  const st = getStretchedTrack(track, stretchAudio ? 1.0 : effRate);
  const F = st.frames;
  const NS = F * 12;
  const penKey = cfg.keyTrackKeyPenalty ?? 0.6;
  const penSync = cfg.keyTrackSyncPenalty ?? 0.4;
  const penDrift = cfg.keyTrackDriftPenalty ?? 0.04;
  const cNull = cfg.keyTrackNullEmit ?? 0.4;
  const penNull = cfg.keyTrackNullPenalty ?? 0.3;
  const stableEnd = useLiveCache && typeof audioFeat.stableEndFrame === "number" ? audioFeat.stableEndFrame : -1;
  let cache = null;
  if (useLiveCache) {
    if (!st.liveKeyCache) st.liveKeyCache = new Map();
    cache = st.liveKeyCache;
  }

  let dp = new Float64Array(NS);
  let nx = new Float64Array(NS);
  // predecessor state, or -1 = from the null state
  const back = NS < 32767 ? new Int16Array(nB * NS) : new Int32Array(nB * NS);
  const nullBack = new Int32Array(nB); // predecessor of the null state (-1 = null)
  const pBest = new Float64Array(F); // best state per phase (any key)
  const pIdx = new Int32Array(F);
  const kBest = new Float64Array(12); // best state per key (any phase)
  const kIdx = new Int32Array(12);
  const eBuf = new Float32Array(NS);
  let nullV = 0.0;
  const localBlockCache = stretchAudio ? new Map() : blockFftCache;

  for (let b = 0; b < nB; b++) {
    const g = firstG + b * B;
    const local = g - g0;
    let e = null;
    let hash = 0;
    if (cache && g + B <= stableEnd) {
      hash = hashAudioBlock(af, local, B);
      const hit = cache.get(g);
      if (hit && hit.hash === hash) e = hit.e;
    }
    if (!e) {
      e = computeAlignedCircularBlockJointOnly(af, st, local, B, g, cfg, localBlockCache, eBuf);
      if (cache && g + B <= stableEnd) {
        cache.set(g, { hash, e: e.slice() });
        if (cache.size > (cfg.keyTrackCacheBlocks ?? 96)) cache.delete(cache.keys().next().value);
      }
    }
    if (b === 0) {
      for (let i = 0; i < NS; i++) dp[i] = e[i];
      nullV = cNull;
      nullBack[0] = -1;
      continue;
    }
    let gBest = -Infinity;
    let gIdx = 0;
    kBest.fill(-Infinity);
    for (let phi = 0, o = 0; phi < F; phi++, o += 12) {
      let m = dp[o];
      let mi = o;
      for (let si = 0; si < 12; si++) {
        const v = dp[o + si];
        if (v > m) { m = v; mi = o + si; }
        if (v > kBest[si]) { kBest[si] = v; kIdx[si] = o + si; }
      }
      pBest[phi] = m;
      pIdx[phi] = mi;
      if (m > gBest) { gBest = m; gIdx = mi; }
    }
    // Entries shared by every state: re-sync with a key change, or the song (re)starting.
    let sv = gBest - penSync - penKey;
    let sf = gIdx;
    if (nullV - penNull > sv) { sv = nullV - penNull; sf = -1; }
    const bOff = b * NS;
    for (let phi = 0, o = 0; phi < F; phi++, o += 12) {
      const oL = (phi === 0 ? F - 1 : phi - 1) * 12;
      const oR = (phi === F - 1 ? 0 : phi + 1) * 12;
      // Key change at this phase
      let jv = pBest[phi] - penKey;
      let jf = pIdx[phi];
      if (sv > jv) { jv = sv; jf = sf; }
      for (let si = 0; si < 12; si++) {
        let v = dp[o + si];
        let f = o + si;
        const dl = dp[oL + si] - penDrift;
        if (dl > v) { v = dl; f = oL + si; }
        const dr = dp[oR + si] - penDrift;
        if (dr > v) { v = dr; f = oR + si; }
        // Re-sync (inserted or skipped bars) keeping the key
        const ks = kBest[si] - penSync;
        if (ks > v) { v = ks; f = kIdx[si]; }
        if (jv > v) { v = jv; f = jf; }
        nx[o + si] = e[o + si] + v;
        back[bOff + o + si] = f;
      }
    }
    const nullEnter = gBest - penNull;
    if (nullV >= nullEnter) {
      nullV = cNull + nullV;
      nullBack[b] = -1;
    } else {
      nullV = cNull + nullEnter;
      nullBack[b] = gIdx;
    }
    const tmp = dp; dp = nx; nx = tmp;
  }

  let cur = -1;
  let best = nullV;
  for (let i = 0; i < NS; i++) {
    if (dp[i] > best) { best = dp[i]; cur = i; }
  }
  const states = new Int32Array(nB);
  for (let b = nB - 1; b >= 0; b--) {
    states[b] = cur;
    if (b === 0) break;
    cur = cur < 0 ? nullBack[b] : back[b * NS + cur];
  }

  // Keys of the matched blocks in playing order; a key must hold for >= 2 blocks to count.
  const runs = [];
  let matched = 0;
  for (let b = 0; b < nB; b++) {
    if (states[b] < 0) continue;
    matched++;
    const sh = cfg.shifts[states[b] % 12];
    const last = runs[runs.length - 1];
    if (last && last.shift === sh) last.blocks++;
    else runs.push({ shift: sh, blocks: 1, startSec: (firstG - g0 + b * B) / POOLED_FPS });
  }
  if (matched < 3) return null;
  const minRun = cfg.keyTrackMinRunBlocks ?? 2;
  const kept = runs.filter((r) => r.blocks >= minRun);
  const activeRuns = kept.length > 0 ? kept : runs;
  const path = compressShiftPath(activeRuns.map((r) => r.shift));
  const weight = new Map();
  for (const r of activeRuns) weight.set(r.shift, (weight.get(r.shift) || 0) + r.blocks);
  let dominant = path[0];
  for (const [sh, w] of weight) if (w > (weight.get(dominant) || 0)) dominant = sh;
  return { path, dominant, matchedSec: ((matched * B) / POOLED_FPS) * effRate, gain: (best - nB * cNull) / nB, runs };
}

/**
 * Key tracks (and optional fine parabolic BPM refinement for Final top-K) for the requested songs
 * of a shard ({ globalIdx, rate, bestLag, refineBpm } entries; songs of other shards are skipped).
 */
export function evalKeyTrackShard(audioFeat, shardTracks, requests, cfg = DEFAULT_CONFIG, liveCache = false) {
  const byGlobal = new Map();
  for (const tr of shardTracks) byGlobal.set(tr.globalIdx, tr);
  const blockFftCache = new Map();
  const audioStretchCache = new Map();
  const out = [];
  for (const req of requests) {
    const tr = byGlobal.get(req.globalIdx);
    if (!tr) continue;
    let effRate = req.rate || 1.0;
    let refinedRate = null;
    let refinedBpm = null;
    if (req.refineBpm) {
      const ref = refineTrackBpm(
        audioFeat,
        tr,
        effRate,
        cfg,
        audioStretchCache,
        typeof req.bestLag === "number" ? req.bestLag : -1
      );
      refinedRate = ref.rate;
      refinedBpm = ref.bpm;
      effRate = ref.rate;
    }
    const kt = fullKeyTrack(audioFeat, tr, effRate, cfg, blockFftCache, liveCache, audioStretchCache);
    if (kt || refinedRate !== null) {
      out.push({
        globalIdx: req.globalIdx,
        path: kt ? kt.path : null,
        dominant: kt ? kt.dominant : null,
        matchedSec: kt ? kt.matchedSec : 0,
        refinedRate,
        refinedBpm,
      });
    }
  }
  return out;
}

/**
 * The songs that get key tracks (and fine BPM refinement on Final): the top `keyTrackTopK` of a
 * ranked list, and while monitoring (`live`) only those confident enough for a key-change path.
 */
export function keyTrackRequests(ranked, cfg = DEFAULT_CONFIG, live = false) {
  const k = Math.min(ranked.length, Math.max(cfg.keyTrackTopK ?? 0, live ? 0 : cfg.bpmRefineTopK ?? 0));
  const minConf = live ? cfg.keyTrackLiveMinConfidence ?? 0 : 0;
  const doBpm = !live && (cfg.bpmRefineTopK ?? 5) > 0;
  const out = [];
  for (let i = 0; i < k; i++) {
    const r = ranked[i];
    if (typeof r.globalIdx !== "number" || (r.confidence ?? 100) < minConf) continue;
    out.push({
      globalIdx: r.globalIdx,
      rate: r.rate || 1.0,
      bestLag: typeof r.bestLag === "number" ? r.bestLag : -1,
      refineBpm: doBpm && i < (cfg.bpmRefineTopK ?? 5),
    });
  }
  return out;
}

/**
 * Replace shift / shiftPath of ranked items by their whole-recording key tracks when enough of
 * the song was found (keyTrackMinSec), and attach fine-refined rate / BPM estimates.
 */
export function attachKeyTracks(ranked, keyTracks, cfg = DEFAULT_CONFIG) {
  if (!keyTracks || keyTracks.length === 0) return ranked;
  const byIdx = new Map();
  for (const kt of keyTracks) byIdx.set(kt.globalIdx, kt);
  const minSec = cfg.keyTrackMinSec ?? 4.0;
  return ranked.map((r) => {
    const kt = byIdx.get(r.globalIdx);
    if (!kt) return r;
    const applyKt = kt.path && kt.matchedSec >= minSec;
    const hasBpm = typeof kt.refinedBpm === "number" && Number.isFinite(kt.refinedBpm);
    if (!applyKt && !hasBpm) return r;
    const next = { ...r };
    if (applyKt) {
      next.shift = kt.path.length === 1 ? kt.path[0] : kt.dominant;
      next.shiftPath = kt.path;
    }
    if (hasBpm) {
      next.rate = kt.refinedRate;
      next.bpm = kt.refinedBpm;
    }
    return next;
  });
}

/**
 * Plan an EXACT 7-block non-overlapping layout covering the EXACT [gs, ge) live (sub-)window
 * (zero window shrinkage, zero boundary snapping):
 *   head [gs, u0*15) + 5 paired cached 30f blocks [u0*15, (u0+10)*15) + tail [(u0+10)*15, ge).
 */
function planLiveWindow7Blocks(audioFeat, localStart, localEnd, cfg) {
  const W0 = audioFeat.startFrame;
  const W1 = W0 + audioFeat.frames;
  const S = Math.min(W1, audioFeat.stableEndFrame);
  const gs = W0 + localStart;
  const ge = W0 + localEnd;
  const len = ge - gs;
  if (len < 200 || len > 235 || !cfg.enableModulation || (cfg.partialMaxBlocks ?? 4) !== 7) return null;

  const U = LIVE_CACHE_UNIT; // 15 frames
  const mkUnit = (u) => {
    const gStart = u * U;
    const lStart = gStart - W0;
    return { u, gStart, lStart, bl: U, hash: hashAudioBlock(audioFeat, lStart, U) };
  };

  // Fast head-free 7-block layout: snap old left edge to a finalized 15f unit boundary
  // so specs[0..5] (6 paired 30f blocks = 180f = 8.36s) are 100% cached, leaving ONLY
  // the single newest tail block (18..35f) to correlate each tick (nearly 2x fewer FFTs!).
  const uEndSnap = Math.min(Math.floor(S / U), Math.floor((ge - 18) / U));
  const tailSnapBl = ge - uEndSnap * U;
  const uStartSnap = uEndSnap - 12;
  if (uStartSnap * U >= gs && tailSnapBl >= 18 && tailSnapBl <= 42) {
    const specs = new Array(7);
    let winHash = 0;
    for (let q = 0; q < 6; q++) {
      const ua = mkUnit(uStartSnap + q * 2);
      const ub = mkUnit(uStartSnap + q * 2 + 1);
      specs[q] = { kind: "pair", a: ua, b: ub };
      if (ge <= S) winHash += (q + 2.0) * (ua.hash + ub.hash * 1.37);
    }
    const tailG = uEndSnap * U;
    specs[6] = { kind: "single", gStart: tailG, lStart: tailG - W0, bl: tailSnapBl };
    if (ge <= S) {
      winHash += 9.7 * hashAudioBlock(audioFeat, tailG - W0, tailSnapBl);
      return { finalizedKey: gs * 65536 + ge, winHash, specs, gs };
    }
    return { finalizedKey: -1, winHash: 0, specs, gs };
  }

  // Fallback when stableEndFrame lags more than ~35f behind ge: head + 5 pairs + tail
  const midLen = 10 * U; // 150 frames (5 paired 30-frame blocks)
  const targetEdge = (len - midLen) * 0.5; // ~32.5f for len=215
  let u0 = Math.round((gs + targetEdge) / U);
  const uMaxEnd = Math.floor(S / U);
  if (u0 + 10 > uMaxEnd) u0 = uMaxEnd - 10;

  const midStartG = u0 * U;
  const midEndG = (u0 + 10) * U;
  const headBl = midStartG - gs;
  const tailBl = ge - midEndG;
  if (headBl < 18 || headBl > 42 || tailBl < 18 || tailBl > 42) return null;

  const specs = new Array(7);
  specs[0] = { kind: "single", gStart: gs, lStart: localStart, bl: headBl };
  let winHash = 0;
  for (let q = 0; q < 5; q++) {
    const ua = mkUnit(u0 + q * 2);
    const ub = mkUnit(u0 + q * 2 + 1);
    specs[q + 1] = { kind: "pair", a: ua, b: ub };
    if (ge <= S) winHash += (q + 2.0) * (ua.hash + ub.hash * 1.37);
  }
  specs[6] = { kind: "single", gStart: midEndG, lStart: midEndG - W0, bl: tailBl };

  if (ge <= S) {
    winHash += hashAudioBlock(audioFeat, localStart, headBl) + 9.7 * hashAudioBlock(audioFeat, midEndG - W0, tailBl);
    return { finalizedKey: gs * 65536 + ge, winHash, specs, gs };
  }
  return { finalizedKey: -1, winHash: 0, specs, gs };
}

/**
 * Evaluate one or more live sub-windows on a worker shard (or full DB) in a single call,
 * sharing finalized 15-frame unit correlations and finalized sub-window Viterbi results.
 */
export function evalLiveShardWindows(audioFeat, shardTracks, penJoint, penMc, cfg = DEFAULT_CONFIG, rate = null, ranges = null) {
  const rates = rate === null ? cfg.partialRates : [rate];
  const winRanges = ranges && ranges.length > 0 ? ranges : [[0, audioFeat.frames]];
  const singleRate = rates.length === 1 ? rates[0] : null;
  const useTemplateStretch = singleRate !== null && Math.abs(singleRate - 1.0) <= LIVE_TEMPLATE_STRETCH_MAX_DEV;
  const canCache =
    useTemplateStretch &&
    cfg.partialLoopTemplates &&
    cfg.shifts.length > 2 &&
    typeof audioFeat.startFrame === "number" &&
    typeof audioFeat.stableEndFrame === "number" &&
    audioFeat.frames <= Math.round((cfg.liveSubWindowMaxSec ?? Infinity) * POOLED_FPS);

  let plans = null;
  if (canCache) {
    plans = new Array(winRanges.length);
    for (let w = 0; w < winRanges.length; w++) {
      const p = planLiveWindow7Blocks(audioFeat, winRanges[w][0], winRanges[w][1], cfg);
      if (!p) {
        plans = null;
        break;
      }
      plans[w] = p;
    }
  }

  if (!plans) {
    // Wide session rates (|rate - 1.0| > 0.14) stretch the single audio window by `1 / rate` and
    // evaluate all tracks at canonical `rate = 1.0`; near-1.0 rates use template stretching.
    const stretchAudio = singleRate !== null && !useTemplateStretch;
    return winRanges.map(([s, e]) => {
      const wf = s === 0 && e === audioFeat.frames ? audioFeat : sliceAudioFeat(audioFeat, s, e);
      if (stretchAudio) {
        const af = getStretchedAudioFeat(wf, singleRate, null);
        const items = evalPartialShard(af, shardTracks, penJoint, penMc, cfg, 1.0);
        for (let k = 0; k < items.length; k++) items[k].rate = singleRate;
        return items;
      }
      return evalPartialShard(wf, shardTracks, penJoint, penMc, cfg, rate);
    });
  }

  const rVal = rates[0];
  const rateKey = Math.round(rVal * 1000);
  const blockFftCache = new Map();
  const nWin = plans.length;
  const nTr = shardTracks.length;
  const itemsPerWindow = Array.from({ length: nWin }, () => new Array(nTr));
  const minGain = cfg.modulationDisplayMinGain ?? 0.035;
  const minEmit = cfg.modulationDisplayMinEmit ?? 0.32;

  for (let k = 0; k < nTr; k++) {
    const tr = shardTracks[k];
    const gIdx = tr.globalIdx;
    if (tr._liveRateKey !== undefined && tr._liveRateKey !== rateKey) {
      const prevSt = tr.stretchCache.get(tr._liveRateKey);
      if (prevSt) {
        if (prevSt.liveUnitCache) prevSt.liveUnitCache.clear();
        if (prevSt.livePairCache) prevSt.livePairCache.clear();
        if (prevSt.liveWinCache) prevSt.liveWinCache.clear();
        if (prevSt.liveDtwCache) prevSt.liveDtwCache.clear();
        if (prevSt.liveKeyCache) prevSt.liveKeyCache.clear();
      }
    }
    tr._liveRateKey = rateKey;

    const st = getStretchedTrack(tr, rVal);
    const unitCache = st.liveUnitCache;
    const pairCache = st.livePairCache || (st.livePairCache = new Map());
    const winCache = st.liveWinCache;
    const F = st.frames;

    const getUnit = (uSpec) => {
      let entry = unitCache.get(uSpec.u);
      if (!entry || entry.hash !== uSpec.hash) {
        const comp = computeAlignedCircularBlock(audioFeat, st, uSpec.lStart, uSpec.bl, uSpec.gStart, cfg, blockFftCache);
        entry = { hash: uSpec.hash, eJoint: comp.eJoint, eMc: comp.eMc };
        unitCache.set(uSpec.u, entry);
        if (unitCache.size > LIVE_CACHE_MAX_UNITS) {
          unitCache.delete(unitCache.keys().next().value);
        }
      }
      return entry;
    };

    const getPair = (uA, uB) => {
      const pHash = uA.hash + 1.37 * uB.hash;
      let hit = pairCache.get(uA.u);
      if (!hit || hit.hash !== pHash) {
        const ua = getUnit(uA);
        const ub = getUnit(uB);
        const len = ua.eJoint.length;
        const eJoint = new Float32Array(len);
        const eMc = new Float32Array(len);
        const aJ = ua.eJoint, bJ = ub.eJoint, aM = ua.eMc, bM = ub.eMc;
        for (let i = 0; i < len; i++) {
          eJoint[i] = 0.5 * (aJ[i] + bJ[i]);
          eMc[i] = 0.5 * (aM[i] + bM[i]);
        }
        hit = { hash: pHash, eJoint, eMc };
        pairCache.set(uA.u, hit);
        if (pairCache.size > LIVE_CACHE_MAX_UNITS) {
          pairCache.delete(pairCache.keys().next().value);
        }
      }
      return hit;
    };

    for (let w = 0; w < nWin; w++) {
      const plan = plans[w];
      if (plan.finalizedKey >= 0) {
        const cachedWin = winCache.get(plan.finalizedKey);
        if (cachedWin && cachedWin.winHash === plan.winHash) {
          itemsPerWindow[w][k] = cachedWin.item;
          continue;
        }
      }

      const specs = plan.specs;
      const nB = specs.length;
      const jBlocks = new Array(nB);
      const mBlocks = new Array(nB);
      const bScr = ensureLiveBlockScratch(cfg.shifts.length * F);
      for (let q = 0; q < nB; q++) {
        const sp = specs[q];
        if (sp.kind === "pair") {
          const pr = getPair(sp.a, sp.b);
          const pairBl = sp.a.bl + sp.b.bl;
          jBlocks[q] = { a: pr.eJoint, b: null, bl: pairBl };
          mBlocks[q] = { a: pr.eMc, b: null, bl: pairBl };
        } else {
          const dstJ = q === 0 ? bScr.hJ : bScr.tJ;
          const dstM = q === 0 ? bScr.hM : bScr.tM;
          const comp = computeAlignedCircularBlock(audioFeat, st, sp.lStart, sp.bl, sp.gStart, cfg, blockFftCache, dstJ, dstM);
          jBlocks[q] = { a: comp.eJoint, b: null, bl: sp.bl };
          mBlocks[q] = { a: comp.eMc, b: null, bl: sp.bl };
        }
      }

      const vj = viterbiAlignedBlocks(
        jBlocks,
        cfg.shifts,
        F,
        cfg.modulationPenalty,
        true,
        cfg.segmentRobustWeight,
        true,
        minGain,
        minEmit
      );
      const vmc = viterbiAlignedBlocks(
        mBlocks,
        cfg.shifts,
        F,
        cfg.modulationPenalty,
        false,
        0.0,
        false,
        minGain,
        minEmit
      );
      const startLag = ((vj.bestLag + plan.gs) % F + F) % F;
      const mcStartLag = ((vmc.bestLag + plan.gs) % F + F) % F;
      const item = {
        globalIdx: gIdx,
        jointRaw: vj.score - penJoint[gIdx],
        mcRaw: vmc.score - penMc[gIdx],
        jointShift: vj.dominantShift,
        melConShift: vmc.dominantShift,
        confirmedShiftPath: vj.confirmedPath,
        bestLag: startLag,
        mcBestLag: mcStartLag,
        pathShifts: vj.pathShifts,
        rate: rVal,
        circular: true,
        dtwWinKey: plan.finalizedKey,
        dtwWinHash: plan.winHash,
      };
      itemsPerWindow[w][k] = item;

      if (plan.finalizedKey >= 0) {
        winCache.set(plan.finalizedKey, { winHash: plan.winHash, item });
        if (winCache.size > LIVE_WIN_CACHE_MAX) {
          winCache.delete(winCache.keys().next().value);
        }
      }
    }
  }

  return itemsPerWindow;
}

/** The probe input for one live update: Top-3 when confidently locked, Top-10 while searching.
 *  In the normal-tempo regime (anchorRate ~ 1.0, rate within 0.86..1.14), keeps the exact fixed
 *  calibrated grid (extending to 0.88..0.91 / 1.09..1.12 at the edges without ever drifting into
 *  relative-multiply mode). Once wide-BPM discovery jumps to a distant anchorRate, probes a fixed
 *  5-point geometric +-3%/+-6% grid centered on anchorRate so EMA keys stay bounded and drift-free.
 */
export function liveTempoProbePlan(ranked, tracksMeta, rate, cfg = DEFAULT_CONFIG, anchorRate = null) {
  const idxOf = new Map(tracksMeta.map((t, i) => [t.filename, i]));
  const topConf = ranked[0]?.confidence ?? 0;
  const lockedConf = cfg.liveTempoLockedConf ?? 70;
  const k = topConf >= lockedConf ? cfg.liveTempoLockedK ?? 3 : cfg.liveTempoProbeK;
  const idxs = ranked.slice(0, k).map((r) => idxOf.get(r.filename));
  let top = -Infinity;
  for (const r of ranked) if (r.similarity > top) top = r.similarity;
  const minAllowed = cfg.minRate ?? 0.67;
  const maxAllowed = cfg.maxRate ?? 3.00;
  const baseRates = cfg.liveTempoRates ? [...cfg.liveTempoRates] : [];
  if (baseRates.length > 1) {
    const minR = Math.min(...baseRates);
    const maxR = Math.max(...baseRates);
    const inNormalRegime =
      anchorRate !== null
        ? Math.abs(anchorRate - 1.0) <= 0.08
        : rate >= minR - 0.085 && rate <= maxR + 0.085;
    if (!inNormalRegime) {
      // Wide-BPM local tracking: fixed geometric +-3% / +-6% grid centered on anchorRate
      const center = anchorRate !== null ? anchorRate : rate;
      const rels = [0.94, 0.97, 1.0, 1.03, 1.06];
      const probeRates = [];
      for (const mul of rels) {
        const cand = Math.round(Math.max(minAllowed, Math.min(maxAllowed, center * mul)) * 1000) / 1000;
        if (Math.abs(cand - rate) > 0.004 && !probeRates.some((x) => Math.abs(x - cand) < 0.004)) {
          probeRates.push(cand);
        }
      }
      return { idxs, rates: probeRates, currentTop: top };
    }
    if (rate <= minR + 0.005 && minR > 0.89) {
      baseRates.push(0.88, 0.91);
    } else if (rate >= maxR - 0.005 && maxR < 1.11) {
      baseRates.push(1.09, 1.12);
    }
  }
  const seen = [];
  for (const r of baseRates) {
    if (Math.abs(r - rate) > 1e-4 && !seen.some((x) => Math.abs(x - r) < 1e-4)) seen.push(r);
  }
  return { idxs, rates: seen, currentTop: top };
}

/**
 * Single-thread live matching: sub-window rule + session tempo (worker.js does the same with
 * the shard pool). Pass the same `tempo` (createLiveTempo) for every update of a session.
 */
export function liveTempoEnabled(cfg = DEFAULT_CONFIG) {
  return Array.isArray(cfg.liveTempoRates) && cfg.liveTempoRates.length > 1;
}

// ============================================================================
// Live Stage 1.5: Fast Banded Circular Subsequence DTW Reranking (~0.1ms/track).
// Uses Stage 1's bestLag & Viterbi shift path to run elastic local DTW in a
// +/-band diagonal corridor on Top-K shortlist candidates for both dtwChroma
// (Top-K=3 CQT) and melodyContrast.
// ============================================================================
let liveDtwScratch = {
  wCap: 0,
  mCap: 0,
  dP2: null,
  dP1: null,
  dCu: null,
  sP2: null,
  sP1: null,
  sCu: null,
  mWinFM: null,
  aRow: new Float32Array(12),
};

function ensureLiveDtwScratch(W, M) {
  if (liveDtwScratch.wCap < W) {
    const cap = Math.max(64, W);
    liveDtwScratch.dP2 = new Float64Array(cap);
    liveDtwScratch.dP1 = new Float64Array(cap);
    liveDtwScratch.dCu = new Float64Array(cap);
    liveDtwScratch.sP2 = new Int32Array(cap);
    liveDtwScratch.sP1 = new Int32Array(cap);
    liveDtwScratch.sCu = new Int32Array(cap);
    liveDtwScratch.wCap = cap;
  }
  if (liveDtwScratch.mCap < M) {
    const cap = Math.max(512, M);
    liveDtwScratch.mWinFM = new Float32Array(cap * 12);
    liveDtwScratch.mCap = cap;
  }
  return liveDtwScratch;
}

function bandedCircularDtw(aChroma, ta, mChroma, F, startLag, band, shift, pathShifts) {
  const W = 2 * band + 1;
  const Wm1 = W - 1;
  const M = ta + 2 * band;
  const scr = ensureLiveDtwScratch(W, M);
  const mWinFM = scr.mWinFM;
  const baseLag = (((startLag - band) % F) + F) % F;

  for (let m = 0; m < M; m++) {
    let idx = baseLag + m;
    while (idx >= F) idx -= F;
    const dst = m * 12;
    mWinFM[dst] = mChroma[idx];
    mWinFM[dst + 1] = mChroma[F + idx];
    mWinFM[dst + 2] = mChroma[2 * F + idx];
    mWinFM[dst + 3] = mChroma[3 * F + idx];
    mWinFM[dst + 4] = mChroma[4 * F + idx];
    mWinFM[dst + 5] = mChroma[5 * F + idx];
    mWinFM[dst + 6] = mChroma[6 * F + idx];
    mWinFM[dst + 7] = mChroma[7 * F + idx];
    mWinFM[dst + 8] = mChroma[8 * F + idx];
    mWinFM[dst + 9] = mChroma[9 * F + idx];
    mWinFM[dst + 10] = mChroma[10 * F + idx];
    mWinFM[dst + 11] = mChroma[11 * F + idx];
  }

  let prev2 = scr.dP2, prev1 = scr.dP1, curr = scr.dCu;
  let sp2 = scr.sP2, sp1 = scr.sP1, scu = scr.sCu;
  const nB = pathShifts ? pathShifts.length : 1;
  const fixedR = ((shift % 12) + 12) % 12;
  const ta2 = 2 * ta, ta3 = 3 * ta, ta4 = 4 * ta, ta5 = 5 * ta, ta6 = 6 * ta;
  const ta7 = 7 * ta, ta8 = 8 * ta, ta9 = 9 * ta, ta10 = 10 * ta, ta11 = 11 * ta;
  const pOff = [0, ta, ta2, ta3, ta4, ta5, ta6, ta7, ta8, ta9, ta10, ta11];

  {
    const r = pathShifts ? ((pathShifts[0] % 12) + 12) % 12 : fixedR;
    const a0 = aChroma[pOff[r]];
    const a1 = aChroma[pOff[(r + 1) % 12]];
    const a2 = aChroma[pOff[(r + 2) % 12]];
    const a3 = aChroma[pOff[(r + 3) % 12]];
    const a4 = aChroma[pOff[(r + 4) % 12]];
    const a5 = aChroma[pOff[(r + 5) % 12]];
    const a6 = aChroma[pOff[(r + 6) % 12]];
    const a7 = aChroma[pOff[(r + 7) % 12]];
    const a8 = aChroma[pOff[(r + 8) % 12]];
    const a9 = aChroma[pOff[(r + 9) % 12]];
    const a10 = aChroma[pOff[(r + 10) % 12]];
    const a11 = aChroma[pOff[(r + 11) % 12]];
    for (let b = 0, mo = 0; b < W; b++, mo += 12) {
      prev1[b] = Math.max(0.0, 1.0 - (
        a0 * mWinFM[mo] + a1 * mWinFM[mo + 1] + a2 * mWinFM[mo + 2] + a3 * mWinFM[mo + 3] +
        a4 * mWinFM[mo + 4] + a5 * mWinFM[mo + 5] + a6 * mWinFM[mo + 6] + a7 * mWinFM[mo + 7] +
        a8 * mWinFM[mo + 8] + a9 * mWinFM[mo + 9] + a10 * mWinFM[mo + 10] + a11 * mWinFM[mo + 11]
      ));
      sp1[b] = 1;
    }
  }

  if (ta > 1) {
    const r = pathShifts ? ((pathShifts[Math.min(nB - 1, Math.floor(nB / ta))] % 12) + 12) % 12 : fixedR;
    const a0 = aChroma[pOff[r] + 1];
    const a1 = aChroma[pOff[(r + 1) % 12] + 1];
    const a2 = aChroma[pOff[(r + 2) % 12] + 1];
    const a3 = aChroma[pOff[(r + 3) % 12] + 1];
    const a4 = aChroma[pOff[(r + 4) % 12] + 1];
    const a5 = aChroma[pOff[(r + 5) % 12] + 1];
    const a6 = aChroma[pOff[(r + 6) % 12] + 1];
    const a7 = aChroma[pOff[(r + 7) % 12] + 1];
    const a8 = aChroma[pOff[(r + 8) % 12] + 1];
    const a9 = aChroma[pOff[(r + 9) % 12] + 1];
    const a10 = aChroma[pOff[(r + 10) % 12] + 1];
    const a11 = aChroma[pOff[(r + 11) % 12] + 1];
    // b = 0
    {
      const mo = 12;
      const c = Math.max(0.0, 1.0 - (
        a0 * mWinFM[mo] + a1 * mWinFM[mo + 1] + a2 * mWinFM[mo + 2] + a3 * mWinFM[mo + 3] +
        a4 * mWinFM[mo + 4] + a5 * mWinFM[mo + 5] + a6 * mWinFM[mo + 6] + a7 * mWinFM[mo + 7] +
        a8 * mWinFM[mo + 8] + a9 * mWinFM[mo + 9] + a10 * mWinFM[mo + 10] + a11 * mWinFM[mo + 11]
      ));
      curr[0] = prev1[0] + c;
      scu[0] = sp1[0] + 1;
    }
    for (let b = 1, mo = 24; b < W; b++, mo += 12) {
      const c = Math.max(0.0, 1.0 - (
        a0 * mWinFM[mo] + a1 * mWinFM[mo + 1] + a2 * mWinFM[mo + 2] + a3 * mWinFM[mo + 3] +
        a4 * mWinFM[mo + 4] + a5 * mWinFM[mo + 5] + a6 * mWinFM[mo + 6] + a7 * mWinFM[mo + 7] +
        a8 * mWinFM[mo + 8] + a9 * mWinFM[mo + 9] + a10 * mWinFM[mo + 10] + a11 * mWinFM[mo + 11]
      ));
      let best = prev1[b], st = sp1[b];
      const c1 = prev1[b - 1] + 0.1;
      if (c1 < best) { best = c1; st = sp1[b - 1]; }
      curr[b] = best + c;
      scu[b] = st + 1;
    }
    let t = prev2; prev2 = prev1; prev1 = curr; curr = t;
    let ts = sp2; sp2 = sp1; sp1 = scu; scu = ts;
  }

  for (let i = 2; i < ta; i++) {
    const r = pathShifts ? ((pathShifts[Math.min(nB - 1, Math.floor((i * nB) / ta))] % 12) + 12) % 12 : fixedR;
    const a0 = aChroma[pOff[r] + i];
    const a1 = aChroma[pOff[(r + 1) % 12] + i];
    const a2 = aChroma[pOff[(r + 2) % 12] + i];
    const a3 = aChroma[pOff[(r + 3) % 12] + i];
    const a4 = aChroma[pOff[(r + 4) % 12] + i];
    const a5 = aChroma[pOff[(r + 5) % 12] + i];
    const a6 = aChroma[pOff[(r + 6) % 12] + i];
    const a7 = aChroma[pOff[(r + 7) % 12] + i];
    const a8 = aChroma[pOff[(r + 8) % 12] + i];
    const a9 = aChroma[pOff[(r + 9) % 12] + i];
    const a10 = aChroma[pOff[(r + 10) % 12] + i];
    const a11 = aChroma[pOff[(r + 11) % 12] + i];
    let mo = i * 12;
    // b = 0
    {
      const c = Math.max(0.0, 1.0 - (
        a0 * mWinFM[mo] + a1 * mWinFM[mo + 1] + a2 * mWinFM[mo + 2] + a3 * mWinFM[mo + 3] +
        a4 * mWinFM[mo + 4] + a5 * mWinFM[mo + 5] + a6 * mWinFM[mo + 6] + a7 * mWinFM[mo + 7] +
        a8 * mWinFM[mo + 8] + a9 * mWinFM[mo + 9] + a10 * mWinFM[mo + 10] + a11 * mWinFM[mo + 11]
      ));
      let best = prev1[0], st = sp1[0];
      if (W > 1) {
        const c2 = prev2[1] + 0.1;
        if (c2 < best) { best = c2; st = sp2[1]; }
      }
      curr[0] = best + c;
      scu[0] = st + 1;
      mo += 12;
    }
    // 1 <= b < W - 1 (branch-free bounds)
    for (let b = 1; b < Wm1; b++, mo += 12) {
      const c = Math.max(0.0, 1.0 - (
        a0 * mWinFM[mo] + a1 * mWinFM[mo + 1] + a2 * mWinFM[mo + 2] + a3 * mWinFM[mo + 3] +
        a4 * mWinFM[mo + 4] + a5 * mWinFM[mo + 5] + a6 * mWinFM[mo + 6] + a7 * mWinFM[mo + 7] +
        a8 * mWinFM[mo + 8] + a9 * mWinFM[mo + 9] + a10 * mWinFM[mo + 10] + a11 * mWinFM[mo + 11]
      ));
      let best = prev1[b], st = sp1[b];
      const c1 = prev1[b - 1] + 0.1;
      if (c1 < best) { best = c1; st = sp1[b - 1]; }
      const c2 = prev2[b + 1] + 0.1;
      if (c2 < best) { best = c2; st = sp2[b + 1]; }
      curr[b] = best + c;
      scu[b] = st + 1;
    }
    // b = W - 1
    if (Wm1 > 0) {
      const c = Math.max(0.0, 1.0 - (
        a0 * mWinFM[mo] + a1 * mWinFM[mo + 1] + a2 * mWinFM[mo + 2] + a3 * mWinFM[mo + 3] +
        a4 * mWinFM[mo + 4] + a5 * mWinFM[mo + 5] + a6 * mWinFM[mo + 6] + a7 * mWinFM[mo + 7] +
        a8 * mWinFM[mo + 8] + a9 * mWinFM[mo + 9] + a10 * mWinFM[mo + 10] + a11 * mWinFM[mo + 11]
      ));
      let best = prev1[Wm1], st = sp1[Wm1];
      const c1 = prev1[Wm1 - 1] + 0.1;
      if (c1 < best) { best = c1; st = sp1[Wm1 - 1]; }
      curr[Wm1] = best + c;
      scu[Wm1] = st + 1;
    }
    let t = prev2; prev2 = prev1; prev1 = curr; curr = t;
    let ts = sp2; sp2 = sp1; sp1 = scu; scu = ts;
  }

  let bestScore = Infinity;
  for (let b = 0; b < W; b++) {
    const sc = prev1[b] / Math.max(sp1[b], 1);
    if (sc < bestScore) bestScore = sc;
  }
  return bestScore;
}

/**
 * Coordinator: merge Stage 1 shard items for one live sub-window and select Top-K shortlist
 * for fast banded circular DTW reranking.
 */
export function selectLiveDtwShortlist(tracksMeta, shardItemLists, cfg = DEFAULT_CONFIG) {
  const n = tracksMeta.length;
  const jointRaw = new Float64Array(n);
  const mcRaw = new Float64Array(n);
  const byIdx = new Array(n);

  for (let s = 0; s < shardItemLists.length; s++) {
    const list = shardItemLists[s];
    for (let k = 0; k < list.length; k++) {
      const it = list[k];
      byIdx[it.globalIdx] = it;
      jointRaw[it.globalIdx] = it.jointRaw;
      mcRaw[it.globalIdx] = it.mcRaw;
    }
  }

  const zJoint = robustZScoreArray(jointRaw, true);
  const zMc = robustZScoreArray(mcRaw, true);
  const topK = Math.min(n, cfg.liveDtwTopK ?? 10);
  const useDtw = topK > 0 && ((cfg.liveFuseWDtw ?? 0) > 0 || (cfg.liveFuseWDtwContrast ?? 0) > 0);
  let shortlist = [];
  if (useDtw) {
    const ord = new Array(n);
    for (let i = 0; i < n; i++) ord[i] = [i, 0.62 * zJoint[i] + 0.38 * zMc[i]];
    ord.sort((a, b) => a[1] - b[1] || a[0] - b[0]);
    shortlist = ord.slice(0, topK).map(([idx]) => {
      const it = byIdx[idx];
      return {
        globalIdx: idx,
        bestLag: it.bestLag ?? 0,
        mcBestLag: it.mcBestLag ?? it.bestLag ?? 0,
        jointShift: it.jointShift,
        melConShift: it.melConShift ?? it.jointShift,
        pathShifts: it.pathShifts || null,
        rate: it.rate ?? 1.0,
        circular: !!it.circular,
        dtwWinKey: it.dtwWinKey ?? -1,
        dtwWinHash: it.dtwWinHash ?? 0,
      };
    });
  }
  return { byIdx, jointRaw, zJoint, zMc, shortlist };
}

/**
 * Worker shard: evaluate fast banded circular DTW for assigned shortlist tracks across all
 * live sub-windows in a single pass, caching finalized older sub-window DTW scores.
 */
export function evalLiveDtwShardWindows(audioFeat, shardTracks, shortlistsPerWin, cfg = DEFAULT_CONFIG, ranges = null) {
  const nWin = shortlistsPerWin.length;
  const winRanges = ranges && ranges.length > 0 ? ranges : [[0, audioFeat.frames]];
  const band = cfg.liveDtwBand ?? 14;
  const wDtw = cfg.liveFuseWDtw ?? 0;
  const wCon = cfg.liveFuseWDtwContrast ?? 0;
  const hasAudioDtw =
    audioFeat &&
    audioFeat.dtwChroma &&
    audioFeat.dtwChroma.length === 12 * audioFeat.frames &&
    (wDtw > 0 || wCon > 0);

  if (!hasAudioDtw) return Array.from({ length: nWin }, () => []);

  const byGlobal = new Map();
  for (let k = 0; k < shardTracks.length; k++) byGlobal.set(shardTracks[k].globalIdx, shardTracks[k]);

  const outPerWin = new Array(nWin);
  for (let w = 0; w < nWin; w++) {
    const sl = shortlistsPerWin[w];
    const [ws, we] = winRanges[w];
    const wf = ws === 0 && we === audioFeat.frames ? audioFeat : sliceAudioFeat(audioFeat, ws, we);
    const stretchCache = new Map();
    const out = [];
    if (sl && sl.length > 0 && wf.frames >= 16) {
      for (let j = 0; j < sl.length; j++) {
        const ent = sl[j];
        if (!ent.circular) continue;
        const tr = byGlobal.get(ent.globalIdx);
        if (!tr) continue;

        const entRate = ent.rate || 1.0;
        const stretchAudio = Math.abs(entRate - 1.0) > LIVE_TEMPLATE_STRETCH_MAX_DEV;
        const af = stretchAudio ? getStretchedAudioFeat(wf, entRate, stretchCache, true) : wf;
        const ta = af.frames;
        if (ta < 16 || ta > 380) continue;

        const st = getStretchedTrack(tr, stretchAudio ? 1.0 : entRate);
        if (!stretchAudio && ent.dtwWinKey >= 0 && st.liveDtwCache) {
          const hit = st.liveDtwCache.get(ent.dtwWinKey);
          if (hit && hit.hash === ent.dtwWinHash) {
            out.push({ globalIdx: ent.globalIdx, dtwW: hit.dtwW, dtwC: hit.dtwC });
            continue;
          }
        }

        const path = ent.pathShifts;
        const comp = path && path.length > 1 ? compressShiftPath(path) : null;
        const nSwitches = comp ? comp.length - 1 : 0;
        const isMod = nSwitches > 0;
        const modReg = isMod ? 0.015 * nSwitches : 0.0;

        let dtwW = Infinity;
        if (wDtw > 0) {
          dtwW = bandedCircularDtw(af.dtwChroma, ta, st.weighted, st.frames, ent.bestLag, band, ent.jointShift, null);
          if (isMod) {
            const m = bandedCircularDtw(af.dtwChroma, ta, st.weighted, st.frames, ent.bestLag, band, ent.jointShift, path) + modReg;
            if (m < dtwW) dtwW = m;
          }
        }

        let dtwC = Infinity;
        if (wCon > 0) {
          dtwC = bandedCircularDtw(af.melodyContrast, ta, st.contrast, st.frames, ent.bestLag, band, ent.jointShift, null);
          const mcLag = ent.mcBestLag ?? ent.bestLag;
          const mcShift = ent.melConShift ?? ent.jointShift;
          if (mcLag !== ent.bestLag || mcShift !== ent.jointShift) {
            const mMc = bandedCircularDtw(af.melodyContrast, ta, st.contrast, st.frames, mcLag, band, mcShift, null);
            if (mMc < dtwC) dtwC = mMc;
          }
          if (isMod) {
            const m = bandedCircularDtw(af.melodyContrast, ta, st.contrast, st.frames, ent.bestLag, band, ent.jointShift, path) + modReg;
            if (m < dtwC) dtwC = m;
          }
        }

        if (!stretchAudio && ent.dtwWinKey >= 0 && st.liveDtwCache) {
          st.liveDtwCache.set(ent.dtwWinKey, { hash: ent.dtwWinHash, dtwW, dtwC });
          if (st.liveDtwCache.size > LIVE_WIN_CACHE_MAX) {
            st.liveDtwCache.delete(st.liveDtwCache.keys().next().value);
          }
        }
        out.push({ globalIdx: ent.globalIdx, dtwW, dtwC });
      }
    }
    outPerWin[w] = out;
  }
  return outPerWin;
}

/**
 * Coordinator: fuse Stage 1 `(zJoint, zMc)` with Stage 1.5 Banded DTW `(zDtw, zDtwC)` for one live sub-window.
 */
export function mergeLiveWindowWithDtw(tracksMeta, s1State, dtwItemLists, cfg = DEFAULT_CONFIG) {
  const n = tracksMeta.length;
  const { byIdx, jointRaw, zJoint, zMc, shortlist } = s1State;

  const rawByIdx = new Map();
  if (dtwItemLists) {
    for (let s = 0; s < dtwItemLists.length; s++) {
      const list = dtwItemLists[s];
      for (let k = 0; k < list.length; k++) rawByIdx.set(list[k].globalIdx, list[k]);
    }
  }

  let hasDtwW = false;
  let hasDtwC = false;
  const dtwWMap = new Map();
  const dtwCMap = new Map();
  if (shortlist.length > 0 && rawByIdx.size > 0) {
    const wVals = new Float64Array(shortlist.length);
    const cVals = new Float64Array(shortlist.length);
    for (let k = 0; k < shortlist.length; k++) {
      const it = rawByIdx.get(shortlist[k].globalIdx);
      wVals[k] = it && Number.isFinite(it.dtwW) ? it.dtwW : Infinity;
      cVals[k] = it && Number.isFinite(it.dtwC) ? it.dtwC : Infinity;
      if (Number.isFinite(wVals[k])) hasDtwW = true;
      if (Number.isFinite(cVals[k])) hasDtwC = true;
    }
    if (hasDtwW) {
      const zW = robustZScoreArray(wVals, false);
      for (let k = 0; k < shortlist.length; k++) dtwWMap.set(shortlist[k].globalIdx, zW[k]);
    }
    if (hasDtwC) {
      const zC = robustZScoreArray(cVals, false);
      for (let k = 0; k < shortlist.length; k++) dtwCMap.set(shortlist[k].globalIdx, zC[k]);
    }
  }

  const wDtw = hasDtwW ? cfg.liveFuseWDtw ?? 0 : 0;
  const wCon = hasDtwC ? cfg.liveFuseWDtwContrast ?? 0 : 0;
  const wS1 = 1.0 - wDtw - wCon;
  const outPen = cfg.liveOutsideDtwPenalty ?? 1.5;

  const ranked = new Array(n);
  for (let i = 0; i < n; i++) {
    const it = byIdx[i];
    const s1 = 0.62 * zJoint[i] + 0.38 * zMc[i];
    const e1 = liveEvidence(zJoint[i], zMc[i], cfg);
    const dw = wDtw > 0 ? wDtw * (dtwWMap.has(i) ? dtwWMap.get(i) : outPen) : 0.0;
    const dc = wCon > 0 ? wCon * (dtwCMap.has(i) ? dtwCMap.get(i) : outPen) : 0.0;
    const score = wS1 * s1 + dw + dc;
    const evidence = wS1 * e1 + dw + dc;
    const shift = zMc[i] < zJoint[i] ? it.melConShift : it.jointShift;
    const itemRate = it.rate ?? 1.0;
    ranked[i] = {
      name: tracksMeta[i].name,
      filename: tracksMeta[i].filename,
      globalIdx: i,
      rate: itemRate,
      bpm: rateToBpm(itemRate),
      score,
      evidence,
      shift,
      shiftPath: it.confirmedShiftPath,
      similarity: jointRaw[i],
    };
  }
  ranked.sort((a, b) => a.score - b.score);
  return attachConfidence(ranked);
}

export function matchPartialLive(audioFeat, db, cfg = DEFAULT_CONFIG, tempo = null, tSec = 0, wideFeatOpt = null) {
  if (!liveTempoEnabled(cfg)) tempo = null; // fall back to cfg.partialRates for every song
  const { penJoint, penMc } = computeHubnessPenalties(db.tracks, cfg);
  if (!db._liveCompletedWins) db._liveCompletedWins = new Map();
  const winDoneCache = db._liveCompletedWins;
  const scoreFeatAt = (featObj, rate) => {
    const ranges = liveSubWindowRanges(featObj.frames, cfg, featObj.startFrame || 0, rate || 1.0);
    const fuseCfg = liveFusionConfig(cfg, Boolean(ranges));
    if (!ranges) {
      const perWin = evalLiveShardWindows(featObj, db.tracks, penJoint, penMc, cfg, rate, null);
      const s1 = selectLiveDtwShortlist(db.tracks, [perWin[0]], fuseCfg);
      const dtw = evalLiveDtwShardWindows(featObj, db.tracks, [s1.shortlist], cfg, null);
      const list = mergeLiveWindowWithDtw(db.tracks, s1, [dtw[0]], fuseCfg);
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
        let hit = winDoneCache.get(meta.key);
        if (!hit && meta.ageFrames > 220) {
          // Freeze sub-windows >10 s in the past across momentary session-tempo switches
          // so whole-session mode never freezes to re-score 10-20 historical windows.
          hit = winDoneCache.get(meta.anyKey);
        }
        if (hit && hit.hash === meta.hash) {
          lists[w] = hit.list;
          continue;
        }
      }
      missIdxs.push(w);
      missRanges.push(ranges[w]);
    }
    if (missRanges.length > 0) {
      const perWin = evalLiveShardWindows(featObj, db.tracks, penJoint, penMc, cfg, rate, missRanges);
      const s1States = perWin.map((items) => selectLiveDtwShortlist(db.tracks, [items], fuseCfg));
      const shortlistsPerWin = s1States.map((s) => s.shortlist);
      const dtwPerWin = evalLiveDtwShardWindows(featObj, db.tracks, shortlistsPerWin, cfg, missRanges);
      for (let j = 0; j < missIdxs.length; j++) {
        const w = missIdxs[j];
        const list = mergeLiveWindowWithDtw(db.tracks, s1States[j], [dtwPerWin[j]], fuseCfg);
        lists[w] = list;
        const meta = cacheMetas[w];
        if (meta) {
          const entry = { hash: meta.hash, list };
          winDoneCache.set(meta.key, entry);
          winDoneCache.set(meta.anyKey, entry);
          while (winDoneCache.size > LIVE_WIN_CACHE_MAX * 2) {
            winDoneCache.delete(winDoneCache.keys().next().value);
          }
        }
      }
    }
    return { newest: lists[0], ranked: combineLiveSubWindows(lists), ranges };
  };
  const scoreAt = (rate) => scoreFeatAt(audioFeat, rate);
  let rate = tempo ? tempo.rate : null;
  let activeFeat = audioFeat;
  let res = scoreAt(rate);
  let topConf = res.newest[0]?.confidence ?? 0;

  // Wide-BPM discovery when not confidently locked (minimal overhead on normal 165 BPM sessions)
  let jumpedWide = false;
  const liveWideMinF = cfg.liveWideMinFrames ?? 120;
  if (tempo && audioFeat.frames >= liveWideMinF && tempo.shouldWideProbe(tSec, topConf)) {
    tempo.markWideProbed(tSec);
    // Use up to latest 15 s (including rolling ring buffer in 10s mode) with per-rate tail caps:
    // fast rates stay <=10.5 s musical time (1-loop circular-cached), normal 1.0x keeps 10 s,
    // and slow rates use max(10 s, 7.5*r s) so 0.5x gets ~15 s while 0.67x stays ~11 s (no 2-block drift).
    const extraWide = typeof wideFeatOpt === "function" ? wideFeatOpt() : wideFeatOpt;
    const wideSrc = extraWide && extraWide.frames > audioFeat.frames ? extraWide : audioFeat;
    const wideMaxF = Math.round(15.0 * POOLED_FPS);
    const wideFeat =
      wideSrc.frames > wideMaxF
        ? sliceAudioFeat(wideSrc, wideSrc.frames - wideMaxF, wideSrc.frames)
        : wideSrc;
    const liveWideCfg =
      cfg.liveWideMinStretchedFrames && cfg.liveWideMinStretchedFrames !== cfg.wideMinStretchedFrames
        ? { ...cfg, wideMinStretchedFrames: cfg.liveWideMinStretchedFrames }
        : cfg;
    const wideCtx = createWideTempoCtx(wideFeat, liveWideCfg, { maxTemplateSec: 10.5, slowTemplateSec: 7.5 });
    const wideBatch = evalWideTempoBatch(db.tracks, wideCtx, penJoint, penMc, liveWideCfg);
    const jumpRate = pickLiveWideJumpRate([wideBatch], db.tracks.length, wideCtx.wideRates, rate, liveWideCfg);
    if (jumpRate !== null) {
      let verifyFeat = audioFeat;
      if (jumpRate > 1.2 && wideFeat.frames > audioFeat.frames) {
        const vCapF = Math.max(audioFeat.frames, Math.round(7.5 * jumpRate * POOLED_FPS));
        verifyFeat =
          wideFeat.frames > vCapF
            ? sliceAudioFeat(wideFeat, wideFeat.frames - vCapF, wideFeat.frames)
            : wideFeat;
      }
      const candRes = scoreFeatAt(verifyFeat, jumpRate);
      const candConf = candRes.newest[0]?.confidence ?? 0;
      // Only commit a wide jump if full-resolution scoring actually locks meaningfully better
      if (candConf >= Math.max(topConf + 18, 45)) {
        rate = tempo.jumpTo(jumpRate, tSec);
        activeFeat = verifyFeat;
        res = candRes;
        topConf = candConf;
        jumpedWide = true;
      }
    }
  }

  if (tempo && !jumpedWide && tempo.shouldProbe(tSec, topConf)) {
    const newestFeat = res.ranges ? sliceAudioFeat(activeFeat, res.ranges[0][0], res.ranges[0][1]) : activeFeat;
    const plan = liveTempoProbePlan(res.newest, db.tracks, rate, cfg, tempo.anchorRate);
    const tops = new Map([[rate, plan.currentTop]]);
    for (const p of probeTempoShard(newestFeat, db.tracks, penJoint, cfg, plan.idxs, plan.rates)) tops.set(p.rate, p.top);
    const nextRate = tempo.update(tSec, tops);
    if (Math.abs(nextRate - rate) > 1e-4) {
      rate = nextRate;
      res = scoreFeatAt(activeFeat, rate);
      topConf = res.newest[0]?.confidence ?? 0;
    }
  }

  if (tempo && res.newest[0]) {
    const sameSec = tempo.noteTopTrack(res.newest[0].globalIdx, tSec);
    if ((jumpedWide && topConf >= 30) || tempo.shouldRefineBpm(tSec, topConf)) {
      const topTrack = db.tracks[res.newest[0].globalIdx];
      if (topTrack) {
        const newestFeat = res.ranges ? sliceAudioFeat(activeFeat, res.ranges[0][0], res.ranges[0][1]) : activeFeat;
        const targetSec = Math.min(24.0, Math.max(newestFeat.durationSec, sameSec));
        const maxF = Math.round(targetSec * POOLED_FPS);
        const bpmFeat =
          activeFeat.frames > newestFeat.frames && maxF > newestFeat.frames
            ? activeFeat.frames > maxF
              ? sliceAudioFeat(activeFeat, activeFeat.frames - maxF, activeFeat.frames)
              : activeFeat
            : newestFeat;
        const ref = refineTrackBpm(bpmFeat, topTrack, tempo.rate, cfg);
        tempo.setFineRate(ref.rate, tSec);
      }
    }
  }

  let out = res.ranked;
  if (tempo) {
    const sessBpm = tempo.bpm;
    const sessFine = tempo.fineRate;
    out = out.map((r) => ({ ...r, rate: sessFine, bpm: sessBpm }));
  }
  if (liveWantsKeyTracks(audioFeat.frames, cfg)) {
    const kts = evalKeyTrackShard(audioFeat, db.tracks, keyTrackRequests(out, cfg, true), cfg, true);
    return attachKeyTracks(out, kts, cfg);
  }
  return out;
}

// Evidence weight of one update. Successive windows overlap heavily, so an update carries
// only a little more evidence when updates are sparser: weight ~ dt^0.3 (tuned on 0.5/1/2 s).
function liveBetaForStep(cfg, dt) {
  const step = Math.min(Math.max(dt === null ? 1.0 : dt, 0.25), 3.0);
  return cfg.liveBeliefBeta * Math.pow(step, cfg.liveBetaStepExponent ?? 0.3);
}

// Per-window evidence for the live smoother (lower is better, like `score`).
function liveEvidence(zJoint, zMc, cfg) {
  const w = cfg.liveEvidenceJointWeight ?? 0.62;
  return w * zJoint + (1.0 - w) * zMc;
}

/**
 * Temporal smoothing of live (partial) rankings.
 *
 * Successive live windows overlap almost completely, so ranking each update on its own makes
 * the top candidate flicker. This keeps a forward-filtered belief over "which song is playing"
 * (an HMM whose song may switch with hazard 1 / liveSwitchTauSec per second) and re-ranks each
 * update by that belief. Each item keeps its per-window `confidence`: that one stays calibrated,
 * whereas the belief itself is over-confident, so it is used for ordering only.
 *
 * update(ranked, tSec): `ranked` from matchPartial / mergePartialShards, `tSec` = audio time.
 */
export function createLiveSmoother(cfg = DEFAULT_CONFIG) {
  let belief = null; // Map<filename, probability>
  let lastT = null;
  return {
    reset() {
      belief = null;
      lastT = null;
    },
    update(ranked, tSec) {
      if (!cfg.liveSmoothing || !ranked || ranked.length === 0) return ranked;
      const n = ranked.length;
      const dt = lastT === null ? null : Math.max(0.0, tSec - lastT);
      lastT = tSec;
      const pSwitch = dt === null ? 1.0 : 1.0 - Math.exp(-dt / Math.max(cfg.liveSwitchTauSec, 1e-3));

      let minEv = Infinity;
      for (const r of ranked) {
        const ev = Number.isFinite(r.evidence) ? r.evidence : r.score;
        if (ev < minEv) minEv = ev;
      }

      // N-aware SNR-gated observation precision: scales noise threshold by sqrt(2 ln N)
      // relative to the 52-track calibration baseline so larger catalogs (e.g. 168 tracks)
      // do not let pure-noise breaks overwrite established HMM locks, while keeping
      // medley switch hazard (`pSwitch`) full-speed for rapid transitions.
      const peakZ = -minEv;
      const deltaN = nAwareSnrShift(n);
      const zLo = (cfg.liveSnrGateLow ?? 2.4) + deltaN;
      const zHi = (cfg.liveSnrGateHigh ?? 4.0) + deltaN;
      const minG = cfg.liveSnrMinGain ?? 0.05;
      const maxG = cfg.liveSnrMaxGain ?? 1.6;
      const snrT = zHi > zLo ? Math.min(1.0, Math.max(0.0, (peakZ - zLo) / (zHi - zLo))) : 1.0;
      const beta = liveBetaForStep(cfg, dt) * (minG + (maxG - minG) * snrT);
      const next = new Map();
      let sum = 0.0;
      for (const r of ranked) {
        const prev = belief && belief.has(r.filename) ? belief.get(r.filename) : 1.0 / n;
        const prior = (1.0 - pSwitch) * prev + pSwitch / n;
        const ev = Number.isFinite(r.evidence) ? r.evidence : r.score;
        const v = prior * Math.exp(-beta * (ev - minEv));
        next.set(r.filename, v);
        sum += v;
      }
      for (const [k, v] of next) next.set(k, Math.max(v / sum, 1e-12));
      belief = next;

      const order = ranked.map((r, i) => ({ r, i, b: next.get(r.filename) }));
      order.sort((x, y) => y.b - x.b || x.i - y.i);
      return order.map((o) => o.r);
    },
  };
}

/**
 * Full Improved v4.4 two-stage modulation-aware matching with optional progress callback:
 *   onProgress(stageName, pct)
 */
export function matchFinal(audioFeat, db, cfg = DEFAULT_CONFIG, onProgress = null) {
  const tracks = db.tracks;
  const n = tracks.length;
  if (n === 0) return [];
  for (let i = 0; i < n; i++) {
    if (tracks[i].globalIdx === undefined) tracks[i].globalIdx = i;
  }

  const notify = typeof onProgress === "function" ? onProgress : null;
  const { penJoint, penMc } = computeHubnessPenalties(tracks, cfg);

  // Core-first Stage 1a: evaluate normal-tempo [0.92, 1.0, 1.08] first; if an unambiguous lock is
  // found (topZ >= 6.5 & topExcess >= 0.15), skip the 4x wide scan completely (~0 ms overhead!).
  // Otherwise run the wide 4x BPM scan (55..246 BPM) and re-run Stage 1a only if a non-core band wins.
  if (notify) notify("全体照合中…", 20);
  let activeAnchorRates = null;
  let s1a = evalStage1aShard(audioFeat, tracks, penJoint, penMc, cfg, null);
  let coarseLists = [s1a.coarseItems];

  if (shouldTriggerWideFromCore(coarseLists, n, cfg)) {
    if (notify) notify("広域テンポ帯を探索中…", 28);
    const core = cfg.anchorRates && cfg.anchorRates.length >= 3 ? cfg.anchorRates : [0.92, 1.0, 1.08];
    // Reuse core prescreen in wide scan only when audio >= 600f (~28s) so every standard 250f
    // template is non-circular in both core prescreen and evalWideTempoBatch (ta2 >= 2 * tm).
    const reuseCore = s1a.prescreen && !s1a.circular && audioFeat.frames >= 600;
    const wideCtx = createWideTempoCtx(audioFeat, cfg, reuseCore ? { skipRates: s1a.rates } : null);
    const wideBatch = evalWideTempoBatch(tracks, wideCtx, penJoint, penMc, cfg);
    const unified = reuseCore
      ? mergeCoreAndWideResults(s1a.rates, s1a.statesByIdx, wideCtx.wideRates, [wideBatch], n, penJoint, penMc)
      : { wideRates: wideCtx.wideRates, batchList: wideBatch };
    const allowHybrid = !useCircularFinal(cfg, audioFeat.frames, core);
    const picked = selectFinalAnchorRatesFromWide(
      [unified.batchList],
      n,
      unified.wideRates,
      cfg,
      allowHybrid,
      audioFeat.frames
    );
    const sameAsCore =
      picked.length === core.length && picked.every((r, i) => Math.abs(r - core[i]) < 1e-4);
    if (!sameAsCore) {
      activeAnchorRates = picked;
      const synth =
        canReuseWideAsPrescreen(cfg, audioFeat.frames, activeAnchorRates)
          ? buildPrescreenFromWide(unified.wideRates, unified.batchList, activeAnchorRates, penJoint, penMc)
          : null;
      if (synth) {
        s1a = {
          useCoarseToFine: isCoarseToFineEnabled(cfg, activeAnchorRates),
          circular: false,
          prescreen: true,
          rates: activeAnchorRates,
          audioFeatsByR: null,
          audioFftCachesByR: null,
          statesByIdx: synth.statesByIdx,
          audioStretchCache: s1a.audioStretchCache,
          audioFftCachesByKey: s1a.audioFftCachesByKey,
          coarseItems: synth.coarseItems,
        };
      } else {
        s1a = evalStage1aShard(audioFeat, tracks, penJoint, penMc, cfg, activeAnchorRates);
      }
      coarseLists = [s1a.coarseItems];
    }
  }

  let offsets = null;
  const fullTargets = selectStage1FullTargets(coarseLists, n, s1a.prescreen, cfg);
  if (fullTargets.length > 0) {
    const fullItems = evalStage1aFullShard(audioFeat, tracks, s1a, fullTargets, penJoint, penMc, cfg);
    const merged = mergeStage1aFull(coarseLists, [fullItems]);
    coarseLists = merged.coarseItemLists;
    offsets = { offJ: merged.offJ, offM: merged.offM };
  }
  const refineTargets = selectStage1RefineTargets(coarseLists, n, cfg, activeAnchorRates);

  if (notify && refineTargets.length > 0) notify("上位候補のテンポ微調整中…", 42);
  const s1b = evalStage1bRefineShard(audioFeat, tracks, s1a, refineTargets, penJoint, penMc, cfg, offsets);

  const useMultiWin = shouldUseMultiWindow(audioFeat, cfg);
  let winResults = null;
  if (useMultiWin) {
    if (notify) notify("区間別クロスチェック中…", 58);
    winResults = [evalWindowShard(audioFeat, tracks, s1b.detailsByIdx, penJoint, penMc, cfg)];
  }

  const stage1Merged = mergeStage1AndSelectShortlist(tracks, [s1b.items], winResults, useMultiWin, cfg);

  let dtwItemLists = [];
  if (stage1Merged.shortlist.length > 0 && (cfg.fuseWDtw > 0 || cfg.fuseWDtwContrast > 0)) {
    if (notify) notify("上位候補を詳細DTW検証中…", 82);
    dtwItemLists = [evalStage2DtwShard(audioFeat, tracks, s1b.detailsByIdx, stage1Merged.shortlist, cfg)];
  }

  const ranked = mergeFinalShards(tracks, stage1Merged, dtwItemLists, useMultiWin, cfg);
  return attachKeyTracks(ranked, evalKeyTrackShard(audioFeat, tracks, keyTrackRequests(ranked, cfg), cfg), cfg);
}

// ============================================================================
// Shard-parallel evaluation & exact coordinator merge APIs (for Worker pool)
// Guaranteed bit-equivalent to single-thread matchPartial() and matchFinal().
// ============================================================================

/**
 * Evaluate a subset (`shardTracks`) for `matchPartial`.
 * Each track in `shardTracks` must have `.globalIdx`.
 */
export function evalPartialShard(audioFeat, shardTracks, penJoint, penMc, cfg = DEFAULT_CONFIG, rate = null) {
  const rates = rate === null ? cfg.partialRates : [rate];
  const audioFftCache = new Map();
  const items = new Array(shardTracks.length);
  const circular = useCircularPartial(cfg, audioFeat.frames);
  for (let k = 0; k < shardTracks.length; k++) {
    const tr = shardTracks[k];
    const gIdx = tr.globalIdx;
    const res = jointCorrDetails(
      audioFeat,
      tr,
      cfg,
      rates,
      true,
      audioFftCache,
      cfg.partialMaxBlocks ?? 4,
      false,
      circular
    );
    items[k] = {
      globalIdx: gIdx,
      jointRaw: res.jointScore - penJoint[gIdx],
      mcRaw: res.melConScore - penMc[gIdx],
      jointShift: res.jointShift,
      melConShift: res.melConShift,
      confirmedShiftPath: res.confirmedShiftPath,
      bestLag: res.bestLag,
      mcBestLag: res.melConBestLag ?? res.bestLag,
      pathShifts: res.modulationShifts,
      rate: res.bestRate,
      circular,
    };
  }
  return items;
}

/**
 * Merge all worker shard results from `evalPartialShard` into ranked Top-N list.
 */
export function mergePartialShards(tracksMeta, shardItemLists, cfg = DEFAULT_CONFIG) {
  const n = tracksMeta.length;
  const jointRaw = new Float64Array(n);
  const mcRaw = new Float64Array(n);
  const byIdx = new Array(n);

  for (let s = 0; s < shardItemLists.length; s++) {
    const list = shardItemLists[s];
    for (let k = 0; k < list.length; k++) {
      const it = list[k];
      byIdx[it.globalIdx] = it;
      jointRaw[it.globalIdx] = it.jointRaw;
      mcRaw[it.globalIdx] = it.mcRaw;
    }
  }

  const zJoint = robustZScoreArray(jointRaw, true);
  const zMc = robustZScoreArray(mcRaw, true);

  const ranked = [];
  for (let i = 0; i < n; i++) {
    const it = byIdx[i];
    const score = 0.62 * zJoint[i] + 0.38 * zMc[i];
    const shift = zMc[i] < zJoint[i] ? it.melConShift : it.jointShift;
    const itemRate = it.rate ?? 1.0;
    ranked.push({
      name: tracksMeta[i].name,
      filename: tracksMeta[i].filename,
      globalIdx: i,
      rate: itemRate,
      bpm: rateToBpm(itemRate),
      score,
      evidence: liveEvidence(zJoint[i], zMc[i], cfg),
      shift,
      shiftPath: it.confirmedShiftPath,
      similarity: jointRaw[i],
    });
  }
  ranked.sort((a, b) => a.score - b.score);
  return attachConfidence(ranked);
}

function useCircularFinal(cfg, audioFrames, activeRates = null) {
  const maxSec = cfg.finalCircularMaxSec ?? 0;
  if (!cfg.partialLoopTemplates || !(maxSec > 0)) return false;
  const maxFrames = Math.round(maxSec * POOLED_FPS);
  if (audioFrames <= maxFrames) return true;
  // For slow songs (e.g. 66 BPM -> 1 loop = 29 s), any recording < 2 full template loops
  // (~23.3 s in template time) can have its 1-loop span split by the loop seam -> use circular!
  if (Array.isArray(activeRates) && activeRates.length > 0) {
    let hasUnit = false;
    let maxR = 1.0;
    for (let i = 0; i < activeRates.length; i++) {
      if (Math.abs(activeRates[i] - 1.0) < 0.02) hasUnit = true;
      if (activeRates[i] > maxR) maxR = activeRates[i];
    }
    if (!hasUnit && maxR > 1.15 && audioFrames / maxR < maxFrames * 2) return true;
  }
  return false;
}

function repeatFrameMajor(fm, reps) {
  const out = new Float32Array(fm.length * reps);
  for (let r = 0; r < reps; r++) out.set(fm, r * fm.length);
  return out;
}

function isCoarseToFineEnabled(cfg, activeRates = null) {
  if (Array.isArray(activeRates) && activeRates.length >= 2 && (cfg.rateStep || 0) > 0 && (cfg.stage1RefineTopK || 0) > 0) {
    return true;
  }
  return Boolean(
    cfg.anchorRates &&
      cfg.anchorRates.length >= 3 &&
      (cfg.rates.length > cfg.anchorRates.length ||
        (cfg.wideTempoEnabled !== false && Array.isArray(cfg.wideAnchorRates) && cfg.wideAnchorRates.length > 3))
  );
}

function doubleFrameMajor(fm) {
  const out = new Float32Array(fm.length * 2);
  out.set(fm, 0);
  out.set(fm, fm.length);
  return out;
}

/**
 * Stage 1 Pass 1a on a worker shard (3 focused anchor rates, or all rates if coarse-to-fine disabled).
 * Keeps mutable per-track `states` & `audioFftCache` inside the worker for Pass 1b.
 */
export function evalStage1aShard(audioFeat, shardTracks, penJoint, penMc, cfg = DEFAULT_CONFIG, activeRates = null) {
  const audioStretchCache = new Map();
  const audioFftCachesByKey = new Map();
  const useCoarseToFine = isCoarseToFineEnabled(cfg, activeRates);
  const rates =
    Array.isArray(activeRates) && activeRates.length > 0
      ? activeRates
      : useCoarseToFine
      ? cfg.anchorRates
      : cfg.rates;
  const circular = useCircularFinal(cfg, audioFeat.frames, rates);

  const statesByIdx = new Map();
  const coarseItems = new Array(shardTracks.length);

  if (circular) {
    // Short recording (<= ~12.2 s in template time): use looped circular template correlation with
    // audio-side tempo stretching so every track stays at canonical rate=1.0 (F~=250, N=288) and
    // slow recordings benefit from beat-matched melodyContrast recomputation.
    const circAudioFeatsByR = rates.map((r) => getStretchedAudioFeat(audioFeat, r, audioStretchCache));
    const circCachesByR = rates.map((r) => {
      const key = Math.round(r * 1000);
      let m = audioFftCachesByKey.get(key);
      if (!m) { m = new Map(); audioFftCachesByKey.set(key, m); }
      return m;
    });
    for (let k = 0; k < shardTracks.length; k++) {
      const tr = shardTracks[k];
      const gIdx = tr.globalIdx;
      const st = createAlignmentState();
      for (let ri = 0; ri < rates.length; ri++) {
        evalRateIntoBest(circAudioFeatsByR[ri], tr, 1.0, cfg, true, circCachesByR[ri], null, st, false, true, true, rates[ri]);
      }
      st.full = true;
      statesByIdx.set(gIdx, st);
      coarseItems[k] = {
        globalIdx: gIdx,
        coarseScore: 0.65 * (st.bestJoint - penJoint[gIdx]) + 0.35 * (st.bestMc - penMc[gIdx]),
        bestRate: st.bestRate,
      };
    }
    return { useCoarseToFine, circular: true, prescreen: false, rates, statesByIdx, audioStretchCache, audioFftCachesByKey, coarseItems };
  }

  const prescreen = usePrescreen(cfg);
  if (prescreen) {
    // 2x time-pooled single-cue 2-block prescreen: keeps all tracks <= OS_MAX_BL on long clips
    // and fuses 0.65*joint + 0.35*mc into 1 pitch IDFT + 6 IFFTs + 1 Viterbi pass (~4.5x faster).
    const passCfg = prescreenConfig(cfg);
    const pAudioFeatsByR = rates.map((r) => buildWideAudio2xForRate(audioFeat, r));
    const pAudioFftCachesByR = rates.map(() => new Map());
    for (let k = 0; k < shardTracks.length; k++) {
      const tr = shardTracks[k];
      const gIdx = tr.globalIdx;
      const st = createAlignmentState();
      evalTrackMultiRatePrescreenSingleCue(
        pAudioFeatsByR,
        rates,
        getPooledTrack(tr),
        passCfg,
        st,
        pAudioFftCachesByR
      );
      st.full = false;
      statesByIdx.set(gIdx, st);
      coarseItems[k] = {
        globalIdx: gIdx,
        coarseScore: 0.65 * (st.bestJoint - penJoint[gIdx]) + 0.35 * (st.bestMc - penMc[gIdx]),
        bestRate: st.bestRate,
      };
    }
    return {
      useCoarseToFine,
      circular: false,
      prescreen: true,
      rates,
      audioFeatsByR: null,
      audioFftCachesByR: null,
      statesByIdx,
      audioStretchCache,
      audioFftCachesByKey,
      coarseItems,
    };
  }

  const audioFeatsByR = rates.map((r) => getStretchedAudioFeat(audioFeat, r, audioStretchCache));
  const audioFftCachesByR = rates.map((r) => {
    const key = Math.round(r * 1000);
    let m = audioFftCachesByKey.get(key);
    if (!m) { m = new Map(); audioFftCachesByKey.set(key, m); }
    return m;
  });
  for (let k = 0; k < shardTracks.length; k++) {
    const tr = shardTracks[k];
    const gIdx = tr.globalIdx;
    const st = createAlignmentState();
    evalTrackMultiRateAudioStretched(audioFeatsByR, rates, tr, cfg, st, audioFftCachesByR);
    st.full = true;
    statesByIdx.set(gIdx, st);
    coarseItems[k] = {
      globalIdx: gIdx,
      coarseScore: 0.65 * (st.bestJoint - penJoint[gIdx]) + 0.35 * (st.bestMc - penMc[gIdx]),
      bestRate: st.bestRate,
    };
  }
  return {
    useCoarseToFine,
    circular: false,
    prescreen: false,
    rates,
    audioFeatsByR,
    audioFftCachesByR,
    statesByIdx,
    audioStretchCache,
    audioFftCachesByKey,
    coarseItems,
  };
}

function usePrescreen(cfg) {
  const pb = cfg.stage1PrescreenBlocks ?? 0;
  return (cfg.stage1PrescreenTopK ?? 0) > 0 && pb >= 1 && pb < (cfg.viterbiMaxBlocks ?? 7) && cfg.enableModulation;
}

function prescreenConfig(cfg) {
  const pb = cfg.stage1PrescreenBlocks;
  return {
    ...cfg,
    viterbiBlockFrames: Math.max(8, (cfg.viterbiBlockFrames ?? 32) >> 1),
    viterbiMaxBlocks: pb,
    viterbiMinBlocks: Math.min(pb, cfg.viterbiMinBlocks),
  };
}

/**
 * Coordinator: songs that get the full-block Stage 1a pass after the prescreen (empty when the
 * shards did not prescreen, e.g. short looped recordings).
 */
export function selectStage1FullTargets(coarseItemLists, nTracks, prescreened, cfg = DEFAULT_CONFIG) {
  if (!prescreened) return [];
  const all = [];
  for (const list of coarseItemLists) for (const it of list) all.push([it.globalIdx, it.coarseScore]);
  all.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
  return all.slice(0, Math.min(nTracks, cfg.stage1PrescreenTopK)).map((x) => x[0]);
}

/**
 * Full-block Stage 1a for the shard's songs among `targetGlobalIdxs` (after the prescreen).
 * Uses `pre.preRateScores` to prune anchor rates far below the track's prescreen peak,
 * then replaces their states and returns per-song deltas vs. the prescreen.
 */
export function evalStage1aFullShard(audioFeat, shardTracks, stage1aCtx, targetGlobalIdxs, penJoint, penMc, cfg = DEFAULT_CONFIG) {
  const want = new Set(targetGlobalIdxs);
  const out = [];
  if (!stage1aCtx.prescreen) return out;
  const rates = stage1aCtx.rates;
  if (!stage1aCtx.audioFeatsByR) {
    stage1aCtx.audioFeatsByR = rates.map((r) => getStretchedAudioFeat(audioFeat, r, stage1aCtx.audioStretchCache));
    stage1aCtx.audioFftCachesByR = rates.map((r) => {
      const key = Math.round(r * 1000);
      let m = stage1aCtx.audioFftCachesByKey.get(key);
      if (!m) { m = new Map(); stage1aCtx.audioFftCachesByKey.set(key, m); }
      return m;
    });
  }
  const margin = cfg.stage1FullRateMargin ?? 0.0;
  for (const tr of shardTracks) {
    const gIdx = tr.globalIdx;
    if (!want.has(gIdx)) continue;
    const pre = stage1aCtx.statesByIdx.get(gIdx);
    const st = createAlignmentState();
    let rFeats = stage1aCtx.audioFeatsByR;
    let rList = rates;
    let rCaches = stage1aCtx.audioFftCachesByR;
    if (margin > 0.0 && pre && pre.preRateScores && pre.preRateScores.length === rates.length) {
      let mx = -Infinity;
      for (let ri = 0; ri < rates.length; ri++) if (pre.preRateScores[ri] > mx) mx = pre.preRateScores[ri];
      const keep = [];
      for (let ri = 0; ri < rates.length; ri++) if (pre.preRateScores[ri] >= mx - margin) keep.push(ri);
      if (keep.length > 0 && keep.length < rates.length) {
        rFeats = keep.map((i) => stage1aCtx.audioFeatsByR[i]);
        rList = keep.map((i) => rates[i]);
        rCaches = keep.map((i) => stage1aCtx.audioFftCachesByR[i]);
      }
    }
    evalTrackMultiRateAudioStretched(rFeats, rList, tr, cfg, st, rCaches);
    st.full = true;
    stage1aCtx.statesByIdx.set(gIdx, st);
    out.push({
      globalIdx: gIdx,
      dJ: st.bestJoint - pre.bestJoint,
      dM: st.bestMc - pre.bestMc,
      coarseScore: 0.65 * (st.bestJoint - penJoint[gIdx]) + 0.35 * (st.bestMc - penMc[gIdx]),
    });
  }
  return out;
}

function medianOf(vals) {
  if (vals.length === 0) return 0.0;
  const v = vals.slice().sort((a, b) => a - b);
  const m = v.length >> 1;
  return v.length % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

/**
 * Coordinator: after the full pass, songs left at the prescreen get its median score change
 * (offJ / offM) so all songs share one scale; returns those offsets and the merged coarse lists.
 */
export function mergeStage1aFull(preCoarseLists, fullReplyLists) {
  const full = new Map();
  const dJ = [];
  const dM = [];
  for (const list of fullReplyLists) {
    for (const it of list) {
      full.set(it.globalIdx, it.coarseScore);
      dJ.push(it.dJ);
      dM.push(it.dM);
    }
  }
  const offJ = medianOf(dJ);
  const offM = medianOf(dM);
  const coarseShift = 0.65 * offJ + 0.35 * offM;
  const coarseItemLists = preCoarseLists.map((list) =>
    list.map((it) => ({
      globalIdx: it.globalIdx,
      coarseScore: full.has(it.globalIdx) ? full.get(it.globalIdx) : it.coarseScore + coarseShift,
    }))
  );
  return { offJ, offM, coarseItemLists };
}

/**
 * Coordinator: select top-K global track indices for Stage 1 Pass 1b neighbor-rate refinement.
 */
export function selectStage1RefineTargets(coarseItemLists, nTracks, cfg = DEFAULT_CONFIG, activeRates = null) {
  const useCoarseToFine = isCoarseToFineEnabled(cfg, activeRates);
  if (!useCoarseToFine) return [];

  const all = new Array(nTracks);
  for (let s = 0; s < coarseItemLists.length; s++) {
    const list = coarseItemLists[s];
    for (let k = 0; k < list.length; k++) {
      const it = list[k];
      all[it.globalIdx] = [it.globalIdx, it.coarseScore];
    }
  }
  // Stable deterministic order identical to single-thread `coarseScore.sort((a, b) => b[1] - a[1])`
  all.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
  const refineK = Math.min(nTracks, cfg.stage1RefineTopK || 24);
  return all.slice(0, refineK).map((x) => x[0]);
}

/**
 * Stage 1 Pass 1b on a worker shard: refine selected targets at neighbor rates and finalize all shard tracks.
 */
export function evalStage1bRefineShard(
  audioFeat,
  shardTracks,
  stage1aCtx,
  targetGlobalIdxs,
  penJoint,
  penMc,
  cfg = DEFAULT_CONFIG,
  offsets = null
) {
  const { useCoarseToFine, circular, statesByIdx, audioStretchCache, audioFftCachesByKey } = stage1aCtx;
  if (stage1aCtx.prescreen && offsets) {
    for (const st of statesByIdx.values()) {
      if (st.full) continue;
      st.bestJoint += offsets.offJ;
      st.bestMc += offsets.offM;
    }
  }

  if (useCoarseToFine && targetGlobalIdxs && targetGlobalIdxs.length > 0) {
    const targetSet = new Set(targetGlobalIdxs);
    const activeAnchors = stage1aCtx.rates || cfg.anchorRates || [0.92, 1.0, 1.08];
    const step = cfg.rateStep || 0.04;
    const minR = cfg.wideTempoEnabled !== false ? (cfg.minRate ?? 0.67) : cfg.rates[0];
    const maxR = cfg.wideTempoEnabled !== false ? (cfg.maxRate ?? 3.00) : cfg.rates[cfg.rates.length - 1];

    for (let k = 0; k < shardTracks.length; k++) {
      const tr = shardTracks[k];
      const gIdx = tr.globalIdx;
      if (!targetSet.has(gIdx)) continue;
      const st = statesByIdx.get(gIdx);
      const center = st.bestRate;
      // Geometric +-step neighbors (exact [0.96, 1.04] at center=1.0; uniform +-4% across 55..246 BPM)
      const rawCands =
        Math.abs(center - 1.0) < 1e-4
          ? [1.0 - step, 1.0 + step]
          : [center * (1.0 - step), center * (1.0 + step)];
      const candRates = [];
      for (const cand of rawCands) {
        const rounded = Math.round(cand * 1000) / 1000;
        if (
          rounded >= minR - 1e-4 &&
          rounded <= maxR + 1e-4 &&
          !activeAnchors.some((a) => Math.abs(a - rounded) < 0.008)
        ) {
          candRates.push(rounded);
        }
      }
      if (candRates.length > 0) {
        if (circular) {
          for (let ri = 0; ri < candRates.length; ri++) {
            const r = candRates[ri];
            const af = getStretchedAudioFeat(audioFeat, r, audioStretchCache);
            const key = Math.round(r * 1000);
            let m = audioFftCachesByKey.get(key);
            if (!m) { m = new Map(); audioFftCachesByKey.set(key, m); }
            evalRateIntoBest(af, tr, 1.0, cfg, true, m, null, st, false, true, true, r);
          }
        } else {
          const candAudio = candRates.map((r) => getStretchedAudioFeat(audioFeat, r, audioStretchCache));
          const candCaches = candRates.map((r) => {
            const key = Math.round(r * 1000);
            let m = audioFftCachesByKey.get(key);
            if (!m) { m = new Map(); audioFftCachesByKey.set(key, m); }
            return m;
          });
          evalTrackMultiRateAudioStretched(candAudio, candRates, tr, cfg, st, candCaches);
        }
      }
    }
  }

  const detailsByIdx = new Map();
  const items = new Array(shardTracks.length);
  for (let k = 0; k < shardTracks.length; k++) {
    const tr = shardTracks[k];
    const gIdx = tr.globalIdx;
    const st = statesByIdx.get(gIdx);
    const bestAudio = circular ? audioFeat : getStretchedAudioFeat(audioFeat, st.bestRate, audioStretchCache);
    const res = finalizeAlignmentState(bestAudio, st, cfg, true);
    res.circular = Boolean(circular);
    res.full = st.full !== false;
    detailsByIdx.set(gIdx, res);
    items[k] = {
      globalIdx: gIdx,
      jointRaw: res.jointScore - penJoint[gIdx],
      mcRaw: res.melConScore - penMc[gIdx],
      details: res,
    };
  }
  return { detailsByIdx, items };
}

function serializeAlignmentState(st) {
  return {
    bestJoint: st.bestJoint,
    bestJointShift: st.bestJointShift,
    bestJointPath: st.bestJointPath,
    bestConfirmedPath: st.bestConfirmedPath,
    bestModGain: st.bestModGain,
    bestMidiShorter: st.bestMidiShorter,
    bestRate: st.bestRate,
    bestFixedLag: st.bestFixedLag,
    bestMc: st.bestMc,
    bestMcShift: st.bestMcShift,
    bestMcLag: st.bestMcLag,
    bestAll: st.bestAll,
    bestAllShift: st.bestAllShift,
    preRateScores: st.preRateScores || null,
    preRateShifts: st.preRateShifts || null,
    preRateLags: st.preRateLags || null,
    full: st.full !== false,
  };
}

/**
 * Create a reusable per-worker Stage 1a/1b context for dynamic work-stealing batch evaluation.
 * Shares audio stretching & FFT caches across every batch pulled by the same worker.
 */
export function createFinalWorkerCtx(audioFeat, cfg = DEFAULT_CONFIG, activeRates = null, skipPrescreenPrep = false) {
  const useCoarseToFine = isCoarseToFineEnabled(cfg, activeRates);
  const rates =
    Array.isArray(activeRates) && activeRates.length > 0
      ? activeRates
      : useCoarseToFine
      ? cfg.anchorRates
      : cfg.rates;
  const circular = useCircularFinal(cfg, audioFeat.frames, rates);
  const prescreen = !circular && usePrescreen(cfg);
  const audioStretchCache = new Map();
  const audioFftCachesByKey = new Map();
  let pAudioFeatsByR = null;
  let pAudioFftCachesByR = null;
  let audioFeatsByR = null;
  let audioFftCachesByR = null;
  let circAudioFeatsByR = null;
  let circCachesByR = null;

  if (circular) {
    circAudioFeatsByR = rates.map((r) => getStretchedAudioFeat(audioFeat, r, audioStretchCache));
    circCachesByR = rates.map((r) => {
      const key = Math.round(r * 1000);
      let m = audioFftCachesByKey.get(key);
      if (!m) { m = new Map(); audioFftCachesByKey.set(key, m); }
      return m;
    });
  } else if (prescreen) {
    if (!skipPrescreenPrep) {
      pAudioFeatsByR = rates.map((r) => buildWideAudio2xForRate(audioFeat, r));
      pAudioFftCachesByR = rates.map(() => new Map());
    }
  } else {
    audioFeatsByR = rates.map((r) => getStretchedAudioFeat(audioFeat, r, audioStretchCache));
    audioFftCachesByR = rates.map((r) => {
      const key = Math.round(r * 1000);
      let m = audioFftCachesByKey.get(key);
      if (!m) { m = new Map(); audioFftCachesByKey.set(key, m); }
      return m;
    });
  }

  return {
    useCoarseToFine,
    circular,
    prescreen,
    rates,
    pAudioFeatsByR,
    pAudioFftCachesByR,
    audioFeatsByR,
    audioFftCachesByR,
    circAudioFeatsByR,
    circCachesByR,
    statesByIdx: new Map(),
    audioStretchCache,
    audioFftCachesByKey,
  };
}

/**
 * Evaluate a dynamic Stage 1a batch of tracks using a shared worker context (`createFinalWorkerCtx`).
 * Returns `{ coarseItems, states }` so any worker can seamlessly pick up Stage 1a Full or 1b batches.
 */
export function evalStage1aBatch(audioFeat, batchTracks, ctx, penJoint, penMc, cfg = DEFAULT_CONFIG) {
  const coarseItems = new Array(batchTracks.length);
  const states = new Array(batchTracks.length);
  const { circular, prescreen, rates } = ctx;

  if (circular) {
    for (let k = 0; k < batchTracks.length; k++) {
      const tr = batchTracks[k];
      const gIdx = tr.globalIdx;
      const st = createAlignmentState();
      for (let ri = 0; ri < rates.length; ri++) {
        evalRateIntoBest(ctx.circAudioFeatsByR[ri], tr, 1.0, cfg, true, ctx.circCachesByR[ri], null, st, false, true, true, rates[ri]);
      }
      st.full = true;
      ctx.statesByIdx.set(gIdx, st);
      coarseItems[k] = {
        globalIdx: gIdx,
        coarseScore: 0.65 * (st.bestJoint - penJoint[gIdx]) + 0.35 * (st.bestMc - penMc[gIdx]),
        bestRate: st.bestRate,
      };
      states[k] = { globalIdx: gIdx, state: serializeAlignmentState(st) };
    }
    return { coarseItems, states, prescreen: false };
  }

  if (prescreen) {
    const passCfg = prescreenConfig(cfg);
    for (let k = 0; k < batchTracks.length; k++) {
      const tr = batchTracks[k];
      const gIdx = tr.globalIdx;
      const st = createAlignmentState();
      evalTrackMultiRatePrescreenSingleCue(
        ctx.pAudioFeatsByR,
        rates,
        getPooledTrack(tr),
        passCfg,
        st,
        ctx.pAudioFftCachesByR
      );
      st.full = false;
      ctx.statesByIdx.set(gIdx, st);
      coarseItems[k] = {
        globalIdx: gIdx,
        coarseScore: 0.65 * (st.bestJoint - penJoint[gIdx]) + 0.35 * (st.bestMc - penMc[gIdx]),
        bestRate: st.bestRate,
      };
      states[k] = { globalIdx: gIdx, state: serializeAlignmentState(st) };
    }
    return { coarseItems, states, prescreen: true };
  }

  for (let k = 0; k < batchTracks.length; k++) {
    const tr = batchTracks[k];
    const gIdx = tr.globalIdx;
    const st = createAlignmentState();
    evalTrackMultiRateAudioStretched(ctx.audioFeatsByR, rates, tr, cfg, st, ctx.audioFftCachesByR);
    st.full = true;
    ctx.statesByIdx.set(gIdx, st);
    coarseItems[k] = {
      globalIdx: gIdx,
      coarseScore: 0.65 * (st.bestJoint - penJoint[gIdx]) + 0.35 * (st.bestMc - penMc[gIdx]),
      bestRate: st.bestRate,
    };
    states[k] = { globalIdx: gIdx, state: serializeAlignmentState(st) };
  }
  return { coarseItems, states, prescreen: false };
}

/**
 * Evaluate a dynamic Stage 1a Full batch on any worker given serialized prescreen states.
 */
export function evalStage1aFullBatch(audioFeat, batchTracks, ctx, entries, penJoint, penMc, cfg = DEFAULT_CONFIG) {
  const targetIdxs = new Array(entries.length);
  for (let i = 0; i < entries.length; i++) {
    const e = entries[i];
    targetIdxs[i] = e.globalIdx;
    ctx.statesByIdx.set(e.globalIdx, { ...e.state, bestFixedRateObj: null });
  }
  const fullItems = evalStage1aFullShard(audioFeat, batchTracks, ctx, targetIdxs, penJoint, penMc, cfg);
  const states = fullItems.map((it) => ({
    globalIdx: it.globalIdx,
    state: serializeAlignmentState(ctx.statesByIdx.get(it.globalIdx)),
  }));
  return { fullItems, states };
}

/**
 * Evaluate a dynamic Stage 1b refine batch on any worker given serialized Stage 1a states.
 */
export function evalStage1bBatch(audioFeat, batchTracks, ctx, entries, refineIdxs, penJoint, penMc, cfg = DEFAULT_CONFIG, offsets = null) {
  for (let i = 0; i < entries.length; i++) {
    const e = entries[i];
    ctx.statesByIdx.set(e.globalIdx, { ...e.state, bestFixedRateObj: null });
  }
  const res = evalStage1bRefineShard(audioFeat, batchTracks, ctx, refineIdxs, penJoint, penMc, cfg, offsets);
  return { items: res.items };
}

/**
 * Coordinator helper: finalize an unrefined track state (when `cfg.enableModulation` is true,
 * `finalizeAlignmentState` needs no audio/template array access at all).
 */
export function finalizeUnrefinedStateItem(globalIdx, state, circular, prescreen, offsets, penJoint, penMc) {
  const st = { ...state };
  if (prescreen && offsets && !st.full) {
    st.bestJoint += offsets.offJ;
    st.bestMc += offsets.offM;
  }
  const res = {
    jointScore: st.bestJoint,
    jointShift: st.bestJointShift,
    melConScore: st.bestMc,
    melConShift: st.bestMcShift,
    melConBestLag: st.bestMcLag,
    allShift: st.bestAllShift,
    modulationShifts: st.bestJointPath,
    confirmedShiftPath: st.bestConfirmedPath,
    modulationGain: st.bestModGain,
    midiShorter: st.bestMidiShorter,
    bestRate: st.bestRate,
    bestLag: st.bestFixedLag,
    circular: Boolean(circular),
    full: st.full !== false,
  };
  return {
    globalIdx,
    jointRaw: res.jointScore - penJoint[globalIdx],
    mcRaw: res.melConScore - penMc[globalIdx],
    details: res,
  };
}

export function shouldUseMultiWindow(audioFeat, cfg = DEFAULT_CONFIG) {
  return (
    audioFeat.frames >= Math.floor(Math.max(16, Math.round(cfg.windowSec * POOLED_FPS)) * 1.25) &&
    (cfg.fuseWWindow > 0 || cfg.fuseWPeakWindow > 0)
  );
}

/**
 * Stage 1b window-similarity calculation on a worker shard (independent per track).
 *
 * Uses circular looped template alignment (so 6 s windows straddling the 8-bar loop seam still
 * align cleanly), audio-stretched windows (keeping every track at rate=1.0 to reuse circFft2dCache),
 * and single-cue 2-shift-packed IFFTs fusing `0.65 * joint + 0.35 * mc` (~4x faster & higher accuracy).
 */
export function evalWindowShard(audioFeat, shardTracks, detailsByIdx, penJoint, penMc, cfg = DEFAULT_CONFIG, winCtx = null) {
  const windows = winCtx && winCtx.windows ? winCtx.windows : buildAudioWindows(audioFeat, cfg);
  if (winCtx && !winCtx.windows) winCtx.windows = windows;
  const nWin = windows.length;
  const rows = new Array(shardTracks.length);

  if (cfg.shifts.length > 2 && cfg.partialLoopTemplates) {
    const wMcRaw = cfg.wMel + cfg.wContrast;
    const wSum = Math.max(cfg.wAll + wMcRaw, 1e-8);
    const alpha = (0.65 * cfg.wAll) / wSum;
    const beta = (0.65 * wMcRaw) / wSum + 0.35;
    const minGain = cfg.modulationDisplayMinGain ?? 0.035;
    const minEmit = cfg.modulationDisplayMinEmit ?? 0.32;

    // Cache stretched windows and their audio block FFTs per (pooled, windowIdx, rateKey)
    const pooledWindows = winCtx && winCtx.pooledWindows ? winCtx.pooledWindows : new Array(nWin);
    const rateWinCache = winCtx && winCtx.rateWinCache ? winCtx.rateWinCache : new Map();
    if (winCtx) {
      winCtx.pooledWindows = pooledWindows;
      winCtx.rateWinCache = rateWinCache;
    }
    const getWinRatePlan = (wIdx, rate, pooled) => {
      const rKey = Math.round(rate * 1000);
      const key = (pooled ? 1 : 0) * 1048576 + wIdx * 8192 + rKey;
      let hit = rateWinCache.get(key);
      if (hit) return hit;
      let baseWin = windows[wIdx];
      if (pooled) {
        if (!pooledWindows[wIdx]) pooledWindows[wIdx] = pool2AudioFeat(baseWin);
        baseWin = pooledWindows[wIdx];
      }
      let wf = baseWin;
      if (rKey !== 1000) {
        const invR = 1.0 / rate;
        const a = stretch2d(baseWin.allCorr, baseWin.frames, invR);
        const m = stretch2d(baseWin.melodyCorr, baseWin.frames, invR);
        let cData;
        if (Math.abs(rate - 1.0) > 0.14 && m.frames >= 8) {
          const fpsEff = pooled ? POOLED_FPS * 0.5 : POOLED_FPS;
          const cw = Math.max(5, Math.round(0.75 * fpsEff) | 1);
          cData = localContrastChroma(m.data, m.frames, cw);
        } else {
          cData = stretch2d(baseWin.melodyContrast, baseWin.frames, invR).data;
        }
        wf = { allCorr: a.data, melodyCorr: m.data, melodyContrast: cData, frames: a.frames };
      }
      const nBlocks = chooseBlockCount(wf.frames, pooled ? { ...cfg, viterbiBlockFrames: Math.max(8, (cfg.viterbiBlockFrames ?? 32) >> 1) } : cfg, 3);
      const edges = makeBlockEdges(wf.frames, nBlocks);
      const blens = new Int32Array(nBlocks);
      let maxBl = 0;
      for (let q = 0; q < nBlocks; q++) {
        const bl = edges[q + 1] - edges[q];
        blens[q] = bl;
        if (bl > maxBl) maxBl = bl;
      }
      hit = { wf, nBlocks, edges, blens, maxBl, fftCache: new Map() };
      rateWinCache.set(key, hit);
      return hit;
    };

    for (let k = 0; k < shardTracks.length; k++) {
      const tr = shardTracks[k];
      const gIdx = tr.globalIdx;
      const det = detailsByIdx.get(gIdx);
      const baseRate = det ? det.bestRate : 1.0;
      const usePooled = Boolean(det && det.full === false);
      const st = getStretchedTrack(usePooled ? getPooledTrack(tr) : tr, 1.0);
      const penComb = 0.65 * penJoint[gIdx] + 0.35 * penMc[gIdx];
      const sims = new Float64Array(nWin);
      sims.fill(-1e9);

      for (let w = 0; w < nWin; w++) {
        const wp = getWinRatePlan(w, baseRate, usePooled);
        const { eOut, nValid } = blockCorrCircularSingleCue2D(
          wp.wf, st, wp.nBlocks, wp.edges, wp.blens, wp.maxBl, cfg, wp.fftCache, alpha, beta
        );
        const v = viterbiAllLags(
          eOut, wp.nBlocks, cfg.shifts, nValid, cfg.modulationPenalty,
          wp.nBlocks >= 3, cfg.segmentRobustWeight, wp.nBlocks >= 3, minGain, minEmit
        );
        const sim = v.score - penComb;
        if (sim > sims[w]) sims[w] = sim;
      }
      rows[k] = { globalIdx: gIdx, sims };
    }
    return { nWin, rows };
  }

  const winCaches = Array.from({ length: nWin }, () => new Map());
  for (let k = 0; k < shardTracks.length; k++) {
    const tr = shardTracks[k];
    const gIdx = tr.globalIdx;
    const det = detailsByIdx.get(gIdx);
    const baseRate = det ? det.bestRate : 1.0;
    const st = getStretchedTrack(tr, baseRate);
    const tm = st.frames;
    const sims = new Float64Array(nWin);
    sims.fill(-1e9);

    for (let w = 0; w < nWin; w++) {
      const wf = windows[w];
      const ta = wf.frames;
      const nBlocks = chooseBlockCount(Math.min(ta, tm), cfg, 3);
      const { eJoint, eMc, nValid } = blockCorrJointAndMc(wf, st, nBlocks, cfg, winCaches[w], false);
      const vj = viterbiAllLags(eJoint, nBlocks, cfg.shifts, nValid, cfg.modulationPenalty, false, 0.0, false);
      const vmc = viterbiAllLags(eMc, nBlocks, cfg.shifts, nValid, cfg.modulationPenalty, false, 0.0, false);
      const sim = 0.65 * (vj.score - penJoint[gIdx]) + 0.35 * (vmc.score - penMc[gIdx]);
      if (sim > sims[w]) sims[w] = sim;
    }
    rows[k] = { globalIdx: gIdx, sims };
  }
  return { nWin, rows };
}

/**
 * Coordinator: merge Stage 1 + Stage 1b window shards and select Stage 2 top-K shortlist.
 */
export function mergeStage1AndSelectShortlist(
  tracksMeta,
  stage1ItemLists,
  windowShardResults,
  useMultiWin,
  cfg = DEFAULT_CONFIG
) {
  const n = tracksMeta.length;
  const jointRaw = new Float64Array(n);
  const mcRaw = new Float64Array(n);
  const details = new Array(n);

  for (let s = 0; s < stage1ItemLists.length; s++) {
    const list = stage1ItemLists[s];
    for (let k = 0; k < list.length; k++) {
      const it = list[k];
      jointRaw[it.globalIdx] = it.jointRaw;
      mcRaw[it.globalIdx] = it.mcRaw;
      details[it.globalIdx] = it.details;
    }
  }

  let zWin;
  let zPeak;
  if (useMultiWin && windowShardResults && windowShardResults.length > 0) {
    const nWin = windowShardResults[0].nWin;
    const simMatrix = new Float64Array(nWin * n);
    simMatrix.fill(-1e9);
    for (let s = 0; s < windowShardResults.length; s++) {
      const rows = windowShardResults[s].rows;
      for (let k = 0; k < rows.length; k++) {
        const { globalIdx, sims } = rows[k];
        for (let w = 0; w < nWin; w++) {
          simMatrix[w * n + globalIdx] = sims[w];
        }
      }
    }
    const { votes, peakExcess } = aggregateWindowSimMatrix(simMatrix, nWin, n, cfg);
    zWin = robustZScoreArray(votes, true);
    zPeak = robustZScoreArray(peakExcess, true);
  } else {
    zWin = new Float64Array(n);
    zPeak = new Float64Array(n);
  }

  const zJoint = robustZScoreArray(jointRaw, true);
  const zMc = robustZScoreArray(mcRaw, true);

  const wWinEff = useMultiWin ? cfg.fuseWWindow : 0.0;
  const wPeakEff = useMultiWin ? cfg.fuseWPeakWindow : 0.0;
  const s1Denom = Math.max(cfg.fuseWJoint + cfg.fuseWMelCon + wWinEff + wPeakEff, 1e-8);

  const preOrder = new Array(n);
  for (let i = 0; i < n; i++) {
    const s1 =
      (cfg.fuseWJoint * zJoint[i] +
        cfg.fuseWMelCon * zMc[i] +
        wWinEff * zWin[i] +
        wPeakEff * zPeak[i]) /
      s1Denom;
    preOrder[i] = [i, s1];
  }
  preOrder.sort((a, b) => a[1] - b[1] || a[0] - b[0]);
  const shortlist = preOrder.slice(0, Math.min(cfg.stage2TopK, n)).map((x) => x[0]);

  return { jointRaw, details, zJoint, zMc, zWin, zPeak, shortlist };
}

/**
 * Stage 2 sparse multi-shift + de-modulated DTW on a worker shard for assigned shortlist tracks.
 */
export function evalStage2DtwShard(
  audioFeat,
  shardTracks,
  detailsByIdx,
  shortlistGlobalIdxs,
  cfg = DEFAULT_CONFIG,
  dtwCtx = null
) {
  if (!shortlistGlobalIdxs || shortlistGlobalIdxs.length === 0) return [];
  const targetSet = new Set(shortlistGlobalIdxs);
  const allowedSet = new Set(cfg.shifts);

  const dtwAudioCache = dtwCtx && dtwCtx.dtwAudioCache ? dtwCtx.dtwAudioCache : new Map();
  const audioStretchCache = dtwCtx && dtwCtx.audioStretchCache ? dtwCtx.audioStretchCache : new Map();
  const audioAllFftCache = dtwCtx && dtwCtx.audioAllFftCache ? dtwCtx.audioAllFftCache : new Map();
  if (dtwCtx) {
    if (!dtwCtx.dtwAudioCache) dtwCtx.dtwAudioCache = dtwAudioCache;
    if (!dtwCtx.audioStretchCache) dtwCtx.audioStretchCache = audioStretchCache;
    if (!dtwCtx.audioAllFftCache) dtwCtx.audioAllFftCache = audioAllFftCache;
  }

  const getDtwAudioEntry = (rate) => {
    const rEff = Math.abs(rate - 1.0) > 0.03 ? rate : 1.0;
    const key = Math.round(rEff * 1000);
    let ent = dtwAudioCache.get(key);
    if (ent) return ent;
    const af = rEff === 1.0 ? audioFeat : getStretchedAudioFeat(audioFeat, rEff, audioStretchCache, true);
    ent = { af, dtwFM: null, dtwSparse: null, conFM: null, conSparse: null };
    dtwAudioCache.set(key, ent);
    return ent;
  };

  const out = [];

  for (let k = 0; k < shardTracks.length; k++) {
    const tr = shardTracks[k];
    const gIdx = tr.globalIdx;
    if (!targetSet.has(gIdx)) continue;

    const tm = tr.frames;
    const res = detailsByIdx.get(gIdx);
    const aEnt = getDtwAudioEntry(res.bestRate || 1.0);
    const af = aEnt.af;
    const ta = af.frames;
    const circDtw = Boolean((res.circular || cfg.partialLoopTemplates) && (ta <= tm || (res.circular && ta < tm * 2)));
    const circReps = circDtw ? Math.ceil(ta / Math.max(tm, 1)) + 1 : 1;
    const audioShorter = circDtw ? true : ta <= tm;
    const allShift =
      res.allShift !== null && res.allShift !== undefined
        ? res.allShift
        : computeBestAllShift(audioFeat, tr, res.bestRate, cfg, Boolean(res.circular || ta <= tm), audioAllFftCache, audioStretchCache);
    const localShifts = collectStage2Shifts({ ...res, allShift }, cfg.stage2ShiftRadius, allowedSet);

    let bestDtw = Infinity;
    let bestConDtw = Infinity;
    let bestSh = res.jointShift;
    let loopedWeightedFM = null;
    let loopedContrastFM = null;
    const dtwTm = circDtw ? tm * circReps : tm;

    if (cfg.fuseWDtw > 0) {
      if (audioShorter) {
        if (!aEnt.dtwSparse) aEnt.dtwSparse = toSparseFrames(af.dtwChroma, ta);
        const mFM = circDtw ? (loopedWeightedFM = repeatFrameMajor(getTrackDtwWeightedFM(tr), circReps)) : getTrackDtwWeightedFM(tr);
        for (const sh of localShifts) {
          const r = ((sh % 12) + 12) % 12;
          const sc = subseqDtwPrepared(aEnt.dtwSparse, mFM, dtwTm, (12 - r) % 12, bestDtw);
          if (sc < bestDtw) {
            bestDtw = sc;
            bestSh = sh;
          }
        }
      } else {
        if (!aEnt.dtwFM) aEnt.dtwFM = toFrameMajor(af.dtwChroma, ta);
        const mSparse = getTrackDtwWeightedSparse(tr);
        for (const sh of localShifts) {
          const r = ((sh % 12) + 12) % 12;
          const sc = subseqDtwPrepared(mSparse, aEnt.dtwFM, ta, r, bestDtw);
          if (sc < bestDtw) {
            bestDtw = sc;
            bestSh = sh;
          }
        }
      }
    }

    if (cfg.fuseWDtwContrast > 0) {
      if (audioShorter) {
        if (!aEnt.conSparse) aEnt.conSparse = toSparseFrames(af.melodyContrast, ta);
        const mFM = circDtw ? (loopedContrastFM = repeatFrameMajor(getTrackDtwContrastFM(tr), circReps)) : getTrackDtwContrastFM(tr);
        for (const sh of localShifts) {
          const r = ((sh % 12) + 12) % 12;
          const scC = subseqDtwPrepared(aEnt.conSparse, mFM, dtwTm, (12 - r) % 12, bestConDtw);
          if (scC < bestConDtw) {
            bestConDtw = scC;
            if (cfg.fuseWDtw <= 0) bestSh = sh;
          }
        }
      } else {
        if (!aEnt.conFM) aEnt.conFM = toFrameMajor(af.melodyContrast, ta);
        const mSparse = getTrackDtwContrastSparse(tr);
        for (const sh of localShifts) {
          const r = ((sh % 12) + 12) % 12;
          const scC = subseqDtwPrepared(mSparse, aEnt.conFM, ta, r, bestConDtw);
          if (scC < bestConDtw) {
            bestConDtw = scC;
            if (cfg.fuseWDtw <= 0) bestSh = sh;
          }
        }
      }
    }

    const path = res.modulationShifts;
    const compressed = compressShiftPath(path);
    if (cfg.enableModulation && compressed.length > 1) {
      const dtwModReg = 0.015 * (compressed.length - 1);
      const cutDtw = bestDtw - dtwModReg;
      const cutCon = bestConDtw - dtwModReg;
      if (res.midiShorter) {
        if (cfg.fuseWDtw > 0) {
          const mDtwMod = applyPiecewiseShift(tr.weighted, tm, path, false);
          if (!aEnt.dtwFM && !audioShorter) aEnt.dtwFM = toFrameMajor(af.dtwChroma, ta);
          const scM =
            (audioShorter
              ? subseqDtwPrepared(
                  aEnt.dtwSparse || (aEnt.dtwSparse = toSparseFrames(af.dtwChroma, ta)),
                  circDtw ? repeatFrameMajor(toFrameMajor(mDtwMod, tm), circReps) : toFrameMajor(mDtwMod, tm),
                  dtwTm,
                  0,
                  cutDtw
                )
              : subseqDtwPrepared(toSparseFrames(mDtwMod, tm), aEnt.dtwFM, ta, 0, cutDtw)) + dtwModReg;
          if (scM < bestDtw) {
            bestDtw = scM;
            bestSh = res.jointShift;
          }
        }
        if (cfg.fuseWDtwContrast > 0) {
          const mConMod = applyPiecewiseShift(tr.contrast, tm, path, false);
          if (!aEnt.conFM && !audioShorter) aEnt.conFM = toFrameMajor(af.melodyContrast, ta);
          const scCm =
            (audioShorter
              ? subseqDtwPrepared(
                  aEnt.conSparse || (aEnt.conSparse = toSparseFrames(af.melodyContrast, ta)),
                  circDtw ? repeatFrameMajor(toFrameMajor(mConMod, tm), circReps) : toFrameMajor(mConMod, tm),
                  dtwTm,
                  0,
                  cutCon
                )
              : subseqDtwPrepared(toSparseFrames(mConMod, tm), aEnt.conFM, ta, 0, cutCon)) + dtwModReg;
          if (scCm < bestConDtw) bestConDtw = scCm;
        }
      } else {
        if (cfg.fuseWDtw > 0) {
          const aDtwDemod = applyPiecewiseShift(af.dtwChroma, ta, path, true);
          const mFM = circDtw ? (loopedWeightedFM || repeatFrameMajor(getTrackDtwWeightedFM(tr), circReps)) : getTrackDtwWeightedFM(tr);
          const scM =
            (audioShorter
              ? subseqDtwPrepared(toSparseFrames(aDtwDemod, ta), mFM, dtwTm, 0, cutDtw)
              : subseqDtwPrepared(getTrackDtwWeightedSparse(tr), toFrameMajor(aDtwDemod, ta), ta, 0, cutDtw)) +
            dtwModReg;
          if (scM < bestDtw) {
            bestDtw = scM;
            bestSh = res.jointShift;
          }
        }
        if (cfg.fuseWDtwContrast > 0) {
          const aConDemod = applyPiecewiseShift(af.melodyContrast, ta, path, true);
          const mFM = circDtw ? (loopedContrastFM || repeatFrameMajor(getTrackDtwContrastFM(tr), circReps)) : getTrackDtwContrastFM(tr);
          const scCm =
            (audioShorter
              ? subseqDtwPrepared(toSparseFrames(aConDemod, ta), mFM, dtwTm, 0, cutCon)
              : subseqDtwPrepared(getTrackDtwContrastSparse(tr), toFrameMajor(aConDemod, ta), ta, 0, cutCon)) +
            dtwModReg;
          if (scCm < bestConDtw) bestConDtw = scCm;
        }
      }
    }

    out.push({ globalIdx: gIdx, bestDtw, bestConDtw, bestSh });
  }
  return out;
}

/**
 * Coordinator: merge Stage 2 DTW shard results with Stage 1 merged state into final ranked Top-N list.
 */
export function mergeFinalShards(
  tracksMeta,
  stage1Merged,
  dtwItemLists,
  useMultiWin,
  cfg = DEFAULT_CONFIG
) {
  const n = tracksMeta.length;
  const { jointRaw, details, zJoint, zMc, zWin, zPeak, shortlist } = stage1Merged;

  const dtwMap = new Map();
  const dtwConMap = new Map();
  const dtwShiftMap = new Map();

  if (shortlist.length > 0 && (cfg.fuseWDtw > 0 || cfg.fuseWDtwContrast > 0)) {
    const rawByIdx = new Map();
    for (let s = 0; s < dtwItemLists.length; s++) {
      const list = dtwItemLists[s];
      for (let k = 0; k < list.length; k++) {
        rawByIdx.set(list[k].globalIdx, list[k]);
      }
    }
    const dtwVals = new Array(shortlist.length);
    const dtwConVals = new Array(shortlist.length);
    for (let k = 0; k < shortlist.length; k++) {
      const idx = shortlist[k];
      const it = rawByIdx.get(idx);
      dtwVals[k] = it ? it.bestDtw : Infinity;
      dtwConVals[k] = it ? it.bestConDtw : Infinity;
      dtwShiftMap.set(idx, it ? it.bestSh : details[idx].jointShift);
    }
    const zDtwArr = robustZScoreArray(dtwVals, false);
    const zDtwConArr = robustZScoreArray(dtwConVals, false);
    for (let k = 0; k < shortlist.length; k++) {
      dtwMap.set(shortlist[k], zDtwArr[k]);
      dtwConMap.set(shortlist[k], zDtwConArr[k]);
    }
  }

  const wWinEff = useMultiWin ? cfg.fuseWWindow : 0.0;
  const wPeakEff = useMultiWin ? cfg.fuseWPeakWindow : 0.0;
  const wTotal =
    cfg.fuseWJoint + cfg.fuseWMelCon + wWinEff + wPeakEff + cfg.fuseWDtw + cfg.fuseWDtwContrast;
  const invTotal = 1.0 / Math.max(wTotal, 1e-8);

  const ranked = [];
  for (let i = 0; i < n; i++) {
    const base =
      cfg.fuseWJoint * zJoint[i] +
      cfg.fuseWMelCon * zMc[i] +
      wWinEff * zWin[i] +
      wPeakEff * zPeak[i];
    const dtwTerm = dtwMap.has(i)
      ? cfg.fuseWDtw * dtwMap.get(i)
      : cfg.fuseWDtw * cfg.outsideStage2Penalty;
    const dtwConTerm = dtwConMap.has(i)
      ? cfg.fuseWDtwContrast * dtwConMap.get(i)
      : cfg.fuseWDtwContrast * cfg.outsideStage2Penalty;

    const score = (base + dtwTerm + dtwConTerm) * invTotal;
    const shift = dtwShiftMap.has(i)
      ? dtwShiftMap.get(i)
      : zMc[i] < zJoint[i]
      ? details[i].melConShift
      : details[i].jointShift;
    const shiftPath = details[i].confirmedShiftPath;

    ranked.push({
      name: tracksMeta[i].name,
      filename: tracksMeta[i].filename,
      globalIdx: i,
      rate: details[i].bestRate,
      bpm: rateToBpm(details[i].bestRate),
      bestLag: details[i].bestLag,
      score,
      shift,
      shiftPath,
      similarity: jointRaw[i],
    });
  }

  ranked.sort((a, b) => a.score - b.score);
  return attachConfidence(ranked);
}

/**
 * Warm-up for a shard worker: steps that run every final-stage code path once on a short
 * synthetic recording (a template looped to 30 s with a key change), so the first real
 * "stop and finalize" of a session runs optimized code instead of paying for JIT compilation
 * in every worker (measured: the first final took ~2-3x longer than later ones).
 * Run one step per task so live requests can interleave. Only template-derived caches (which
 * do not depend on the recording) are filled; session caches are not touched.
 */
export function finalWarmUpSteps(shardTracks, penJoint, penMc, cfg = DEFAULT_CONFIG) {
  const sub = shardTracks.slice(0, Math.min(4, shardTracks.length));
  if (sub.length === 0) return [];
  const src = sub[0];
  const F = src.frames;
  const T = Math.round(30 * POOLED_FPS); // > 512 frames: the Overlap-Save path of long recordings
  const tile = (arr, half) => {
    const out = new Float32Array(12 * T);
    for (let t = 0; t < T; t++) {
      const sh = t < (T >> 1) ? 0 : half;
      for (let p = 0; p < 12; p++) out[((p + sh) % 12) * T + t] = arr[p * F + (t % F)];
    }
    return normalizeFramewise(out, T);
  };
  const feat = {
    allCorr: tile(src.weighted, 2),
    melodyCorr: tile(src.melody, 2),
    melodyContrast: tile(src.contrast, 2),
    dtwChroma: normalizeFramewise(filterTopKChroma(tile(src.weighted, 2), T, 3), T),
    frames: T,
    durationSec: T / POOLED_FPS,
    startFrame: 0,
    stableEndFrame: T,
  };
  const ids = sub.map((t) => t.globalIdx);
  const ctx = {};
  return [
    () => {
      if (cfg.wideTempoEnabled !== false && Array.isArray(cfg.wideAnchorRates) && cfg.wideAnchorRates.length > 3) {
        const wCtx = createWideTempoCtx(feat, cfg);
        evalWideTempoBatch(sub.slice(0, 2), wCtx, penJoint, penMc, cfg);
      }
    },
    () => {
      ctx.w = createFinalWorkerCtx(feat, cfg);
      ctx.s1a = evalStage1aBatch(feat, sub, ctx.w, penJoint, penMc, cfg);
    },
    () => {
      ctx.full = evalStage1aFullBatch(feat, sub.slice(0, 2), ctx.w, ctx.s1a.states.slice(0, 2), penJoint, penMc, cfg);
    },
    () => {
      const mergedStates = [...ctx.full.states, ...ctx.s1a.states.slice(2)];
      ctx.s1b = evalStage1bBatch(feat, sub, ctx.w, mergedStates, ids, penJoint, penMc, cfg, { offJ: 0, offM: 0 });
      ctx.det = new Map(ctx.s1b.items.map((it) => [it.globalIdx, it.details]));
    },
    () => {
      evalWindowShard(feat, sub, ctx.det, penJoint, penMc, cfg, {});
    },
    () => {
      evalStage2DtwShard(feat, sub, ctx.det, ids, cfg, {});
    },
    () => {
      evalKeyTrackShard(feat, sub, [{ globalIdx: ids[0], rate: 1.0, bestLag: 0, refineBpm: true }], cfg);
    },
  ];
}
