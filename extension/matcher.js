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
  nextPow2,
  nextSmoothFft,
  normalizeFramewise,
} from "./dsp.js";

export const ALL_SHIFTS = [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5];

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
  hubnessLengthWeight: 0.02,
  shifts: ALL_SHIFTS,
  rates: [0.88, 0.92, 0.96, 1.0, 1.04, 1.08, 1.12],
  anchorRates: [0.92, 1.0, 1.08],
  rateStep: 0.04,
  stage1RefineTopK: 24,
  // Final Stage 1a runs in two passes: every song with only 2 Viterbi blocks (a cheap prescreen
  // that keeps the true song within the top ~12 even at +-8 % tempo), then the full
  // modulation-aware block count for the top stage1PrescreenTopK songs. 0 disables it.
  stage1PrescreenBlocks: 2,
  stage1PrescreenTopK: 48,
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
  // Live windows longer than one template loop (~11.6 s) are judged as overlapping ~10 s
  // sub-windows (each song keeps its best one); beyond liveSubWindowMaxSec (the "whole
  // session" setting) a single window is matched without looping, which then reliably
  // contains whole loops of the song.
  liveSubWindowSec: 10.0,
  liveSubWindowHopSec: 5.0,
  liveSubWindowMaxSec: 30.5,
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
  for (let i = 0; i < db.tracks.length; i++) {
    const tr = db.tracks[i];
    for (const st of tr.stretchCache.values()) {
      if (st.fullFft2dCache) st.fullFft2dCache.clear();
      if (st.circFft2dCache) st.circFft2dCache.clear();
      if (st.liveUnitCache) st.liveUnitCache.clear();
      if (st.liveWinCache) st.liveWinCache.clear();
      if (st.liveDtwCache) st.liveDtwCache.clear();
      if (st.liveKeyCache) st.liveKeyCache.clear();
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
  const inv255 = 1.0 / 255.0;

  const indices = shardIndices || Array.from({ length: header.tracks.length }, (_, i) => i);
  const tracks = indices.map((globalIdx) => {
    const meta = header.tracks[globalIdx];
    const frames = meta.frames;
    const cueSize = 12 * frames;
    const base = payloadStart + meta.offset;

    const weighted = new Float32Array(cueSize);
    const melody = new Float32Array(cueSize);
    const contrast = new Float32Array(cueSize);

    for (let i = 0; i < cueSize; i++) {
      weighted[i] = bytes[base + i] * inv255;
      melody[i] = bytes[base + cueSize + i] * inv255;
      contrast[i] = bytes[base + 2 * cueSize + i] * inv255;
    }

    return {
      globalIdx,
      name: meta.name,
      filename: meta.filename,
      frames,
      arpOverlap: typeof meta.arpOverlap === "number" ? meta.arpOverlap : 0.0,
      weighted: normalizeFramewise(weighted, frames),
      melody: normalizeFramewise(melody, frames),
      contrast: normalizeFramewise(contrast, frames),
      stretchCache: new Map(),
      dtwWeightedFM: null,
      dtwWeightedSparse: null,
      dtwContrastFM: null,
      dtwContrastSparse: null,
    };
  });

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
    liveWinCache: new Map(),
    liveDtwCache: new Map(),
  };
  track.stretchCache.set(key, cached);
  return cached;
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
    : nFft * 128 + wrapPad;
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
    const { hermIdx, hermSign, bufRe, bufIm } = p;
    for (let i = 0; i < nFft; i++) {
      const k = off + hermIdx[i];
      const s = hermSign[i];
      bufRe[i] = allShiftRe[k] - s * mcShiftIm[k];
      bufIm[i] = s * allShiftIm[k] + mcShiftRe[k];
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
  const wrapPad = maxBl <= 33 ? 32 : maxBl - 1;
  const nFft = nextSmoothFft(F + wrapPad);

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

  const scr = ensureViterbiScratch(strideQ, nBlocks, nShifts, nValid, backtrack);
  let dp = scr.dp;
  for (let i = 0; i < strideQ; i++) dp[i] = E[i];

  if (nShifts === 12) {
    // 12-shift unrolled in-place forward pass (all 12 shift states per lag stay in registers; ~1.9x faster)
    const o1 = nValid, o2 = nValid * 2, o3 = nValid * 3, o4 = nValid * 4, o5 = nValid * 5;
    const o6 = nValid * 6, o7 = nValid * 7, o8 = nValid * 8, o9 = nValid * 9, o10 = nValid * 10, o11 = nValid * 11;
    for (let q = 1; q < nBlocks; q++) {
      const qOff = q * strideQ;
      const e1 = qOff + o1, e2 = qOff + o2, e3 = qOff + o3, e4 = qOff + o4, e5 = qOff + o5;
      const e6 = qOff + o6, e7 = qOff + o7, e8 = qOff + o8, e9 = qOff + o9, e10 = qOff + o10, e11 = qOff + o11;
      for (let lag = 0; lag < nValid; lag++) {
        const d0 = dp[lag], d1 = dp[o1 + lag], d2 = dp[o2 + lag], d3 = dp[o3 + lag];
        const d4 = dp[o4 + lag], d5 = dp[o5 + lag], d6 = dp[o6 + lag], d7 = dp[o7 + lag];
        const d8 = dp[o8 + lag], d9 = dp[o9 + lag], d10 = dp[o10 + lag], d11 = dp[o11 + lag];
        let m = d0;
        if (d1 > m) m = d1; if (d2 > m) m = d2; if (d3 > m) m = d3;
        if (d4 > m) m = d4; if (d5 > m) m = d5; if (d6 > m) m = d6;
        if (d7 > m) m = d7; if (d8 > m) m = d8; if (d9 > m) m = d9;
        if (d10 > m) m = d10; if (d11 > m) m = d11;
        const jp = m - penalty;
        dp[lag] = E[qOff + lag] + (d0 >= jp ? d0 : jp);
        dp[o1 + lag] = E[e1 + lag] + (d1 >= jp ? d1 : jp);
        dp[o2 + lag] = E[e2 + lag] + (d2 >= jp ? d2 : jp);
        dp[o3 + lag] = E[e3 + lag] + (d3 >= jp ? d3 : jp);
        dp[o4 + lag] = E[e4 + lag] + (d4 >= jp ? d4 : jp);
        dp[o5 + lag] = E[e5 + lag] + (d5 >= jp ? d5 : jp);
        dp[o6 + lag] = E[e6 + lag] + (d6 >= jp ? d6 : jp);
        dp[o7 + lag] = E[e7 + lag] + (d7 >= jp ? d7 : jp);
        dp[o8 + lag] = E[e8 + lag] + (d8 >= jp ? d8 : jp);
        dp[o9 + lag] = E[e9 + lag] + (d9 >= jp ? d9 : jp);
        dp[o10 + lag] = E[e10 + lag] + (d10 >= jp ? d10 : jp);
        dp[o11 + lag] = E[e11 + lag] + (d11 >= jp ? d11 : jp);
      }
    }
  } else {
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
  }

  let bestTotal = -1e9;
  let lastSi = 0;
  let bestLag = 0;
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

  if (!backtrack) {
    const sh = shifts[lastSi];
    return { score: bestTotal / nBlocks, dominantShift: sh, bestLag, pathShifts: [sh], confirmedPath: [sh], modGain: 0.0 };
  }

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
 * stretching all 168 MIDI templates by `rate`, while keeping every track at `rate = 1.0`
 * so track block 2D-FFTs are computed ONCE across all candidate tempo rates).
 */
function getStretchedAudioFeat(audioFeat, rate, audioStretchCache) {
  const key = Math.round(rate * 1000);
  if (key === 1000) return audioFeat;
  let hit = audioStretchCache.get(key);
  if (hit) return hit;
  const invRate = 1.0 / rate;
  const a = stretch2d(audioFeat.allCorr, audioFeat.frames, invRate);
  const m = stretch2d(audioFeat.melodyCorr, audioFeat.frames, invRate);
  const c = stretch2d(audioFeat.melodyContrast, audioFeat.frames, invRate);
  hit = {
    allCorr: a.data,
    melodyCorr: m.data,
    melodyContrast: c.data,
    dtwChroma: audioFeat.dtwChroma,
    frames: a.frames,
  };
  audioStretchCache.set(key, hit);
  return hit;
}

/**
 * Compute single-block full-clip `all_corr` best shift lazily (only for Stage 2 shortlist tracks).
 */
function computeBestAllShift(audioFeat, track, rate, cfg, circular = false) {
  const st = getStretchedTrack(track, rate || 1.0);
  const ta = audioFeat.frames;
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
  const longAll = midiShorter
    ? fftPitchRows2DHalf(audioFeat.allCorr, ta, nFft, 0, ta)
    : fftPitchRows2DHalf(mWeighted, tm, nFft, 0, tm);
  const shortAll = midiShorter
    ? fftPitchRows2DHalf(mWeighted, tm, nFft, 0, tm)
    : fftPitchRows2DHalf(audioFeat.allCorr, ta, nFft, 0, ta);

  const { plan, tw, allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, zRe, zIm } = getFftScratch(nFft);
  correlateSingleCue2d(longAll.re, longAll.im, shortAll.re, shortAll.im, half, nFreq, allShiftRe, allShiftIm);
  mcShiftRe.fill(0);
  mcShiftIm.fill(0);

  let bestVal = -1e9;
  let bestShift = cfg.shifts[0];
  for (let si = 0; si < cfg.shifts.length; si++) {
    const r = ((cfg.shifts[si] % 12) + 12) % 12;
    const rIdx = midiShorter ? r : (12 - r) % 12;
    packAndIfftShift(allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, rIdx, nFft, zRe, zIm, plan, tw);
    for (let t = 0; t < nValid; t++) {
      if (zRe[t] > bestVal) {
        bestVal = zRe[t];
        bestShift = cfg.shifts[si];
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

  // Fallback to per-rate evaluation when audio is shorter than template or custom tiny shift set
  if (nShifts <= 2 || tm > minTaR || tm < 4) {
    for (let ri = 0; ri < nRates; ri++) {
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
        false,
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
          penMc[i] += arpWeight * ex;
          penJoint[i] += wMcFrac * arpWeight * ex;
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
function subseqDtwPrepared(xSparse, yFM, M, yShiftAdd, cutoff = Infinity) {
  const N = xSparse.frames;
  if (N < 4 || M < 4) return Infinity;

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
export function liveSubWindowRanges(frames, cfg = DEFAULT_CONFIG, startFrame = 0) {
  const sub = Math.round(cfg.liveSubWindowSec * POOLED_FPS);
  const hop = Math.max(1, Math.round(cfg.liveSubWindowHopSec * POOLED_FPS));
  const maxFrames = Math.round(cfg.liveSubWindowMaxSec * POOLED_FPS);
  if (!(sub > 0) || frames <= sub + Math.round(0.5 * POOLED_FPS) || frames > maxFrames) return null;
  const ranges = [];
  if (startFrame > 0) {
    // Anchor older sub-windows to global multiples of `hop` so they remain identical across
    // ~5s of successive updates and hit liveWinCache + liveDtwCache at 0 ms!
    const gStart = startFrame;
    const gNewest = gStart + frames - sub;
    ranges.push([frames - sub, frames]);
    const gFirst = Math.ceil(gStart / hop) * hop;
    const gLast = Math.floor((gNewest - 1) / hop) * hop;
    for (let g = gLast; g >= gFirst; g -= hop) {
      const loc = g - gStart;
      ranges.push([loc, loc + sub]);
    }
    if (ranges.length === 1) ranges.push([0, sub]);
    return ranges;
  }
  for (let s = frames - sub; s > 0; s -= hop) ranges.push([s, s + sub]);
  ranges.push([0, sub]);
  return ranges;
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
  let ema = new Map();
  let lastT = null;
  return {
    get rate() {
      return rate;
    },
    reset() {
      rate = 1.0;
      ema = new Map();
      lastT = null;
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
    /** tops: Map<rate, best jointRaw among the songs scored at that rate> */
    update(tSec, tops) {
      const dt = lastT === null ? null : Math.max(0, tSec - lastT);
      lastT = tSec;
      const keep = dt === null ? 0.0 : Math.exp(-dt / Math.max(cfg.liveTempoTauSec, 1e-3));
      for (const [r, v] of tops) {
        if (!Number.isFinite(v)) continue;
        const prev = ema.get(r);
        ema.set(r, prev === undefined ? v : keep * prev + (1.0 - keep) * v);
      }
      let best = 1.0;
      let bestV = (ema.has(1.0) ? ema.get(1.0) : -Infinity) + (cfg.liveTempoPrior ?? 0);
      for (const [r, v] of ema) {
        if (v > bestV) {
          best = r;
          bestV = v;
        }
      }
      rate = best;
      return rate;
    },
  };
}

/** Best jointRaw per rate over the given songs (global indices) of a shard. */
export function probeTempoShard(audioFeat, shardTracks, penJoint, cfg, globalIdxs, rates) {
  const want = new Set(globalIdxs);
  const audioFftCache = new Map();
  const tops = rates.map(() => -Infinity);
  const circular = useCircularPartial(cfg, audioFeat.frames);
  for (const tr of shardTracks) {
    if (!want.has(tr.globalIdx)) continue;
    for (let ri = 0; ri < rates.length; ri++) {
      // Tempo probing uses only jointScore, so skip the eMc Viterbi pass (needMc = false).
      const res = jointCorrDetails(audioFeat, tr, cfg, [rates[ri]], true, audioFftCache, cfg.partialMaxBlocks ?? 4, false, circular, false);
      const v = res.jointScore - penJoint[tr.globalIdx];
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
const LIVE_WIN_CACHE_MAX = 32;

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
  // Unified circular wrapPad: a single wrapPad=38 (250+38=288 exact!) serves BOTH 15f units
  // and 18..39f tail/head blocks, cutting circFft2dCache RAM & cold-start FFTs in half.
  const wrapPad = bl <= 39 ? 38 : Math.max(42, bl - 1);
  const nFft = nextSmoothFft(F + wrapPad);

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
    for (let q = 0; q < nBlocks; q++) {
      aArr[q] = blocks[q].a;
      bArr[q] = blocks[q].b;
      wArr[q] = (blocks[q].b ? 0.5 : 1.0) * blocks[q].bl * wtScale;
    }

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
export function fullKeyTrack(audioFeat, track, rate, cfg = DEFAULT_CONFIG, blockFftCache = new Map(), liveCache = false) {
  const T = audioFeat.frames;
  const B = cfg.keyTrackBlockFrames ?? 30;
  if (cfg.shifts.length !== 12) return null;
  // Blocks sit on a global grid (multiples of B since the session start) so live updates reuse
  // the emissions of finalized blocks.
  const g0 = typeof audioFeat.startFrame === "number" ? audioFeat.startFrame : 0;
  const firstG = Math.ceil(g0 / B) * B;
  const nB = Math.max(0, Math.floor((g0 + T - firstG) / B));
  if (nB < 2) return null;
  const st = getStretchedTrack(track, rate);
  const F = st.frames;
  const NS = F * 12;
  const penKey = cfg.keyTrackKeyPenalty ?? 0.6;
  const penSync = cfg.keyTrackSyncPenalty ?? 0.4;
  const penDrift = cfg.keyTrackDriftPenalty ?? 0.04;
  const cNull = cfg.keyTrackNullEmit ?? 0.4;
  const penNull = cfg.keyTrackNullPenalty ?? 0.3;
  const stableEnd = liveCache && typeof audioFeat.stableEndFrame === "number" ? audioFeat.stableEndFrame : -1;
  let cache = null;
  if (liveCache) {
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
  const mBuf = new Float32Array(NS);
  let nullV = 0.0;

  for (let b = 0; b < nB; b++) {
    const g = firstG + b * B;
    const local = g - g0;
    let e = null;
    let hash = 0;
    if (cache && g + B <= stableEnd) {
      hash = hashAudioBlock(audioFeat, local, B);
      const hit = cache.get(g);
      if (hit && hit.hash === hash) e = hit.e;
    }
    if (!e) {
      e = computeAlignedCircularBlock(audioFeat, st, local, B, g, cfg, blockFftCache, eBuf, mBuf).eJoint;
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
  const path = compressShiftPath((kept.length > 0 ? kept : runs).map((r) => r.shift));
  const weight = new Map();
  for (const r of runs) weight.set(r.shift, (weight.get(r.shift) || 0) + r.blocks);
  let dominant = path[0];
  for (const [sh, w] of weight) if (w > (weight.get(dominant) || 0)) dominant = sh;
  return { path, dominant, matchedSec: (matched * B) / POOLED_FPS, gain: (best - nB * cNull) / nB, runs };
}

/**
 * Key tracks for the requested songs of a shard ({ globalIdx, rate } entries; songs of other
 * shards are skipped). Returns [{ globalIdx, path, dominant, matchedSec }].
 */
export function evalKeyTrackShard(audioFeat, shardTracks, requests, cfg = DEFAULT_CONFIG, liveCache = false) {
  const byGlobal = new Map();
  for (const tr of shardTracks) byGlobal.set(tr.globalIdx, tr);
  const blockFftCache = new Map();
  const out = [];
  for (const req of requests) {
    const tr = byGlobal.get(req.globalIdx);
    if (!tr) continue;
    const kt = fullKeyTrack(audioFeat, tr, req.rate || 1.0, cfg, blockFftCache, liveCache);
    if (kt) out.push({ globalIdx: req.globalIdx, path: kt.path, dominant: kt.dominant, matchedSec: kt.matchedSec });
  }
  return out;
}

/**
 * The songs that get key tracks: the top `keyTrackTopK` of a ranked list, and while monitoring
 * (`live`) only those confident enough for the side panel to show a key-change path.
 */
export function keyTrackRequests(ranked, cfg = DEFAULT_CONFIG, live = false) {
  const k = Math.min(ranked.length, cfg.keyTrackTopK ?? 0);
  const minConf = live ? cfg.keyTrackLiveMinConfidence ?? 0 : 0;
  const out = [];
  for (let i = 0; i < k; i++) {
    const r = ranked[i];
    if (typeof r.globalIdx !== "number" || (r.confidence ?? 100) < minConf) continue;
    out.push({ globalIdx: r.globalIdx, rate: r.rate || 1.0 });
  }
  return out;
}

/**
 * Replace shift / shiftPath of ranked items by their whole-recording key tracks when enough of
 * the song was found (keyTrackMinSec); other items keep their single-loop shift path.
 */
export function attachKeyTracks(ranked, keyTracks, cfg = DEFAULT_CONFIG) {
  if (!keyTracks || keyTracks.length === 0) return ranked;
  const byIdx = new Map();
  for (const kt of keyTracks) byIdx.set(kt.globalIdx, kt);
  const minSec = cfg.keyTrackMinSec ?? 4.0;
  return ranked.map((r) => {
    const kt = byIdx.get(r.globalIdx);
    if (!kt || kt.matchedSec < minSec) return r;
    return { ...r, shift: kt.path.length === 1 ? kt.path[0] : kt.dominant, shiftPath: kt.path };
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
  const canCache =
    rates.length === 1 &&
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
    return winRanges.map(([s, e]) => {
      const wf = s === 0 && e === audioFeat.frames ? audioFeat : sliceAudioFeat(audioFeat, s, e);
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
        if (prevSt.liveWinCache) prevSt.liveWinCache.clear();
        if (prevSt.liveDtwCache) prevSt.liveDtwCache.clear();
      }
    }
    tr._liveRateKey = rateKey;

    const st = getStretchedTrack(tr, rVal);
    const unitCache = st.liveUnitCache;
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
          const ua = getUnit(sp.a);
          const ub = getUnit(sp.b);
          const pairBl = sp.a.bl + sp.b.bl;
          jBlocks[q] = { a: ua.eJoint, b: ub.eJoint, bl: pairBl };
          mBlocks[q] = { a: ua.eMc, b: ub.eMc, bl: pairBl };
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
 *  When tempo has already moved to the boundary of liveTempoRates (<=0.94 or >=1.06), adaptively
 *  extends the probe grid to 0.88..0.91 or 1.09..1.12 with zero extra cost on normal-speed clips.
 */
export function liveTempoProbePlan(ranked, tracksMeta, rate, cfg = DEFAULT_CONFIG) {
  const idxOf = new Map(tracksMeta.map((t, i) => [t.filename, i]));
  const topConf = ranked[0]?.confidence ?? 0;
  const lockedConf = cfg.liveTempoLockedConf ?? 70;
  const k = topConf >= lockedConf ? cfg.liveTempoLockedK ?? 3 : cfg.liveTempoProbeK;
  const idxs = ranked.slice(0, k).map((r) => idxOf.get(r.filename));
  let top = -Infinity;
  for (const r of ranked) if (r.similarity > top) top = r.similarity;
  const baseRates = cfg.liveTempoRates ? [...cfg.liveTempoRates] : [];
  if (baseRates.length > 1) {
    const minR = Math.min(...baseRates);
    const maxR = Math.max(...baseRates);
    if (rate <= minR + 0.005 && minR > 0.89) {
      baseRates.push(0.88, 0.91);
    } else if (rate >= maxR - 0.005 && maxR < 1.11) {
      baseRates.push(1.09, 1.12);
    }
  }
  return { idxs, rates: baseRates.filter((r) => Math.abs(r - rate) > 1e-4), currentTop: top };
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
  const M = ta + 2 * band;
  const scr = ensureLiveDtwScratch(W, M);
  const mWinFM = scr.mWinFM;
  const aRow = scr.aRow;
  const baseLag = (((startLag - band) % F) + F) % F;

  for (let m = 0; m < M; m++) {
    let idx = baseLag + m;
    while (idx >= F) idx -= F;
    const dst = m * 12;
    for (let p = 0; p < 12; p++) mWinFM[dst + p] = mChroma[p * F + idx];
  }

  let prev2 = scr.dP2, prev1 = scr.dP1, curr = scr.dCu;
  let sp2 = scr.sP2, sp1 = scr.sP1, scu = scr.sCu;
  const nB = pathShifts ? pathShifts.length : 1;

  const loadAudioFrame = (i) => {
    const sh = pathShifts ? pathShifts[Math.min(nB - 1, Math.floor((i * nB) / ta))] : shift;
    const r = ((sh % 12) + 12) % 12;
    for (let p = 0; p < 12; p++) aRow[p] = aChroma[((p + r) % 12) * ta + i];
  };

  loadAudioFrame(0);
  {
    const a0 = aRow[0], a1 = aRow[1], a2 = aRow[2], a3 = aRow[3], a4 = aRow[4], a5 = aRow[5];
    const a6 = aRow[6], a7 = aRow[7], a8 = aRow[8], a9 = aRow[9], a10 = aRow[10], a11 = aRow[11];
    for (let b = 0; b < W; b++) {
      const mo = b * 12;
      let c = 1.0 - (
        a0 * mWinFM[mo] + a1 * mWinFM[mo + 1] + a2 * mWinFM[mo + 2] + a3 * mWinFM[mo + 3] +
        a4 * mWinFM[mo + 4] + a5 * mWinFM[mo + 5] + a6 * mWinFM[mo + 6] + a7 * mWinFM[mo + 7] +
        a8 * mWinFM[mo + 8] + a9 * mWinFM[mo + 9] + a10 * mWinFM[mo + 10] + a11 * mWinFM[mo + 11]
      );
      if (c < 0.0) c = 0.0;
      prev1[b] = c;
      sp1[b] = 1;
    }
  }

  if (ta > 1) {
    loadAudioFrame(1);
    const a0 = aRow[0], a1 = aRow[1], a2 = aRow[2], a3 = aRow[3], a4 = aRow[4], a5 = aRow[5];
    const a6 = aRow[6], a7 = aRow[7], a8 = aRow[8], a9 = aRow[9], a10 = aRow[10], a11 = aRow[11];
    for (let b = 0; b < W; b++) {
      const mo = (1 + b) * 12;
      let c = 1.0 - (
        a0 * mWinFM[mo] + a1 * mWinFM[mo + 1] + a2 * mWinFM[mo + 2] + a3 * mWinFM[mo + 3] +
        a4 * mWinFM[mo + 4] + a5 * mWinFM[mo + 5] + a6 * mWinFM[mo + 6] + a7 * mWinFM[mo + 7] +
        a8 * mWinFM[mo + 8] + a9 * mWinFM[mo + 9] + a10 * mWinFM[mo + 10] + a11 * mWinFM[mo + 11]
      );
      if (c < 0.0) c = 0.0;
      let best = prev1[b], st = sp1[b];
      if (b > 0) {
        const c1 = prev1[b - 1] + 0.1;
        if (c1 < best) { best = c1; st = sp1[b - 1]; }
      }
      curr[b] = best + c;
      scu[b] = st + 1;
    }
    let t = prev2; prev2 = prev1; prev1 = curr; curr = t;
    let ts = sp2; sp2 = sp1; sp1 = scu; scu = ts;
  }

  for (let i = 2; i < ta; i++) {
    loadAudioFrame(i);
    const a0 = aRow[0], a1 = aRow[1], a2 = aRow[2], a3 = aRow[3], a4 = aRow[4], a5 = aRow[5];
    const a6 = aRow[6], a7 = aRow[7], a8 = aRow[8], a9 = aRow[9], a10 = aRow[10], a11 = aRow[11];
    for (let b = 0; b < W; b++) {
      const mo = (i + b) * 12;
      let c = 1.0 - (
        a0 * mWinFM[mo] + a1 * mWinFM[mo + 1] + a2 * mWinFM[mo + 2] + a3 * mWinFM[mo + 3] +
        a4 * mWinFM[mo + 4] + a5 * mWinFM[mo + 5] + a6 * mWinFM[mo + 6] + a7 * mWinFM[mo + 7] +
        a8 * mWinFM[mo + 8] + a9 * mWinFM[mo + 9] + a10 * mWinFM[mo + 10] + a11 * mWinFM[mo + 11]
      );
      if (c < 0.0) c = 0.0;
      let best = prev1[b], st = sp1[b];
      if (b > 0) {
        const c1 = prev1[b - 1] + 0.1;
        if (c1 < best) { best = c1; st = sp1[b - 1]; }
      }
      if (b + 1 < W) {
        const c2 = prev2[b + 1] + 0.1;
        if (c2 < best) { best = c2; st = sp2[b + 1]; }
      }
      curr[b] = best + c;
      scu[b] = st + 1;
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
    const ta = wf.frames;
    const out = [];
    if (sl && sl.length > 0 && ta >= 16 && ta <= 260) {
      for (let j = 0; j < sl.length; j++) {
        const ent = sl[j];
        if (!ent.circular) continue;
        const tr = byGlobal.get(ent.globalIdx);
        if (!tr) continue;

        const st = getStretchedTrack(tr, ent.rate || 1.0);
        if (ent.dtwWinKey >= 0 && st.liveDtwCache) {
          const hit = st.liveDtwCache.get(ent.dtwWinKey);
          if (hit && hit.hash === ent.dtwWinHash) {
            out.push({ globalIdx: ent.globalIdx, dtwW: hit.dtwW, dtwC: hit.dtwC });
            continue;
          }
        }

        const path = ent.pathShifts;
        let isMod = false;
        let nUnique = 1;
        if (path && path.length > 1) {
          const uSet = new Set(path);
          nUnique = uSet.size;
          isMod = nUnique > 1;
        }
        const modReg = isMod ? 0.015 * (nUnique - 1) : 0.0;

        let dtwW = Infinity;
        if (wDtw > 0) {
          dtwW = bandedCircularDtw(wf.dtwChroma, ta, st.weighted, st.frames, ent.bestLag, band, ent.jointShift, null);
          if (isMod) {
            const m = bandedCircularDtw(wf.dtwChroma, ta, st.weighted, st.frames, ent.bestLag, band, ent.jointShift, path) + modReg;
            if (m < dtwW) dtwW = m;
          }
        }

        let dtwC = Infinity;
        if (wCon > 0) {
          dtwC = bandedCircularDtw(wf.melodyContrast, ta, st.contrast, st.frames, ent.bestLag, band, ent.jointShift, null);
          if (isMod) {
            const m = bandedCircularDtw(wf.melodyContrast, ta, st.contrast, st.frames, ent.bestLag, band, ent.jointShift, path) + modReg;
            if (m < dtwC) dtwC = m;
          }
        }

        if (ent.dtwWinKey >= 0 && st.liveDtwCache) {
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
    ranked[i] = {
      name: tracksMeta[i].name,
      filename: tracksMeta[i].filename,
      globalIdx: i,
      rate: it.rate ?? 1.0,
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

export function matchPartialLive(audioFeat, db, cfg = DEFAULT_CONFIG, tempo = null, tSec = 0) {
  if (!liveTempoEnabled(cfg)) tempo = null; // fall back to cfg.partialRates for every song
  const ranges = liveSubWindowRanges(audioFeat.frames, cfg, audioFeat.startFrame || 0);
  const { penJoint, penMc } = computeHubnessPenalties(db.tracks, cfg);
  const fuseCfg = liveFusionConfig(cfg, Boolean(ranges));
  const scoreAt = (rate) => {
    const perWin = evalLiveShardWindows(audioFeat, db.tracks, penJoint, penMc, cfg, rate, ranges);
    const s1States = perWin.map((items) => selectLiveDtwShortlist(db.tracks, [items], fuseCfg));
    const shortlistsPerWin = s1States.map((s) => s.shortlist);
    const dtwPerWin = evalLiveDtwShardWindows(audioFeat, db.tracks, shortlistsPerWin, cfg, ranges);
    const lists = s1States.map((s, w) => mergeLiveWindowWithDtw(db.tracks, s, [dtwPerWin[w]], fuseCfg));
    return { newest: lists[0], ranked: ranges ? combineLiveSubWindows(lists) : lists[0] };
  };
  const rate = tempo ? tempo.rate : null;
  let res = scoreAt(rate);
  const topConf = res.newest[0]?.confidence ?? 0;
  if (tempo && tempo.shouldProbe(tSec, topConf)) {
    const newestFeat = ranges ? sliceAudioFeat(audioFeat, ranges[0][0], ranges[0][1]) : audioFeat;
    const plan = liveTempoProbePlan(res.newest, db.tracks, rate, cfg);
    const tops = new Map([[rate, plan.currentTop]]);
    for (const p of probeTempoShard(newestFeat, db.tracks, penJoint, cfg, plan.idxs, plan.rates)) tops.set(p.rate, p.top);
    if (tempo.update(tSec, tops) !== rate) res = scoreAt(tempo.rate);
  }
  if (liveWantsKeyTracks(audioFeat.frames, cfg)) {
    const kts = evalKeyTrackShard(audioFeat, db.tracks, keyTrackRequests(res.ranked, cfg, true), cfg, true);
    return attachKeyTracks(res.ranked, kts, cfg);
  }
  return res.ranked;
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
  if (notify) notify("全体照合中…", 20);

  const { penJoint, penMc } = computeHubnessPenalties(tracks, cfg);
  const s1a = evalStage1aShard(audioFeat, tracks, penJoint, penMc, cfg);
  let coarseLists = [s1a.coarseItems];
  let offsets = null;
  const fullTargets = selectStage1FullTargets(coarseLists, n, s1a.prescreen, cfg);
  if (fullTargets.length > 0) {
    const fullItems = evalStage1aFullShard(audioFeat, tracks, s1a, fullTargets, penJoint, penMc, cfg);
    const merged = mergeStage1aFull(coarseLists, [fullItems]);
    coarseLists = merged.coarseItemLists;
    offsets = { offJ: merged.offJ, offM: merged.offM };
  }
  const refineTargets = selectStage1RefineTargets(coarseLists, n, cfg);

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
    ranked.push({
      name: tracksMeta[i].name,
      filename: tracksMeta[i].filename,
      globalIdx: i,
      rate: it.rate ?? 1.0,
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

function useCircularFinal(cfg, audioFrames) {
  const maxSec = cfg.finalCircularMaxSec ?? 0;
  return Boolean(cfg.partialLoopTemplates && maxSec > 0 && audioFrames <= Math.round(maxSec * POOLED_FPS));
}

function doubleFrameMajor(fm) {
  const out = new Float32Array(fm.length * 2);
  out.set(fm, 0);
  out.set(fm, fm.length);
  return out;
}

/**
 * Stage 1 Pass 1a on a worker shard (3 anchor rates, or all rates if coarse-to-fine disabled).
 * Keeps mutable per-track `states` & `audioFftCache` inside the worker for Pass 1b.
 */
export function evalStage1aShard(audioFeat, shardTracks, penJoint, penMc, cfg = DEFAULT_CONFIG) {
  const audioStretchCache = new Map();
  const audioFftCachesByKey = new Map();
  const useCoarseToFine =
    cfg.anchorRates && cfg.anchorRates.length >= 3 && cfg.rates.length > cfg.anchorRates.length;
  const rates = useCoarseToFine ? cfg.anchorRates : cfg.rates;
  const circular = useCircularFinal(cfg, audioFeat.frames);

  const statesByIdx = new Map();
  const coarseItems = new Array(shardTracks.length);

  if (circular) {
    // Short recording (<= ~12.2 s): use looped circular template correlation so recordings
    // straddling the 8-bar loop seam still align in one piece across all tempo rates.
    const circAudioCache = new Map();
    audioFftCachesByKey.set(0, circAudioCache);
    for (let k = 0; k < shardTracks.length; k++) {
      const tr = shardTracks[k];
      const gIdx = tr.globalIdx;
      const st = createAlignmentState();
      for (let ri = 0; ri < rates.length; ri++) {
        evalRateIntoBest(audioFeat, tr, rates[ri], cfg, true, circAudioCache, null, st, false, true);
      }
      statesByIdx.set(gIdx, st);
      coarseItems[k] = {
        globalIdx: gIdx,
        coarseScore: 0.65 * (st.bestJoint - penJoint[gIdx]) + 0.35 * (st.bestMc - penMc[gIdx]),
      };
    }
    return { useCoarseToFine, circular: true, statesByIdx, audioStretchCache, audioFftCachesByKey, coarseItems };
  }

  const audioFeatsByR = rates.map((r) => getStretchedAudioFeat(audioFeat, r, audioStretchCache));
  const audioFftCachesByR = rates.map((r) => {
    const key = Math.round(r * 1000);
    let m = audioFftCachesByKey.get(key);
    if (!m) { m = new Map(); audioFftCachesByKey.set(key, m); }
    return m;
  });

  const prescreen = usePrescreen(cfg);
  const passCfg = prescreen ? prescreenConfig(cfg) : cfg;
  for (let k = 0; k < shardTracks.length; k++) {
    const tr = shardTracks[k];
    const gIdx = tr.globalIdx;
    const st = createAlignmentState();
    evalTrackMultiRateAudioStretched(audioFeatsByR, rates, tr, passCfg, st, audioFftCachesByR);
    st.full = !prescreen;
    statesByIdx.set(gIdx, st);
    coarseItems[k] = {
      globalIdx: gIdx,
      coarseScore: 0.65 * (st.bestJoint - penJoint[gIdx]) + 0.35 * (st.bestMc - penMc[gIdx]),
    };
  }
  return {
    useCoarseToFine,
    circular: false,
    prescreen,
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
  return { ...cfg, viterbiMaxBlocks: pb, viterbiMinBlocks: Math.min(pb, cfg.viterbiMinBlocks) };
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
 * Replaces their states and returns, per song, the score change vs. the prescreen and the new
 * coarse score.
 */
export function evalStage1aFullShard(audioFeat, shardTracks, stage1aCtx, targetGlobalIdxs, penJoint, penMc, cfg = DEFAULT_CONFIG) {
  const want = new Set(targetGlobalIdxs);
  const out = [];
  if (!stage1aCtx.prescreen) return out;
  for (const tr of shardTracks) {
    const gIdx = tr.globalIdx;
    if (!want.has(gIdx)) continue;
    const pre = stage1aCtx.statesByIdx.get(gIdx);
    const st = createAlignmentState();
    evalTrackMultiRateAudioStretched(stage1aCtx.audioFeatsByR, stage1aCtx.rates, tr, cfg, st, stage1aCtx.audioFftCachesByR);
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
export function selectStage1RefineTargets(coarseItemLists, nTracks, cfg = DEFAULT_CONFIG) {
  const useCoarseToFine =
    cfg.anchorRates && cfg.anchorRates.length >= 3 && cfg.rates.length > cfg.anchorRates.length;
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
    const anchorSet = new Set(cfg.anchorRates.map((r) => Math.round(r * 1000)));
    const step = cfg.rateStep || 0.04;
    const minR = cfg.rates[0];
    const maxR = cfg.rates[cfg.rates.length - 1];
    const circAudioCache = circular ? audioFftCachesByKey.get(0) || new Map() : null;

    for (let k = 0; k < shardTracks.length; k++) {
      const tr = shardTracks[k];
      const gIdx = tr.globalIdx;
      if (!targetSet.has(gIdx)) continue;
      const st = statesByIdx.get(gIdx);
      const center = st.bestRate;
      const candRates = [];
      for (const cand of [center - step, center + step]) {
        const rounded = Math.round(cand * 100) / 100;
        const key = Math.round(rounded * 1000);
        if (rounded >= minR - 1e-4 && rounded <= maxR + 1e-4 && !anchorSet.has(key)) {
          candRates.push(rounded);
        }
      }
      if (candRates.length > 0) {
        if (circular) {
          for (let ri = 0; ri < candRates.length; ri++) {
            evalRateIntoBest(audioFeat, tr, candRates[ri], cfg, true, circAudioCache, null, st, false, true);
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

export function shouldUseMultiWindow(audioFeat, cfg = DEFAULT_CONFIG) {
  return (
    audioFeat.frames >= Math.floor(Math.max(16, Math.round(cfg.windowSec * POOLED_FPS)) * 1.25) &&
    (cfg.fuseWWindow > 0 || cfg.fuseWPeakWindow > 0)
  );
}

/**
 * Stage 1b window-similarity calculation on a worker shard (independent per track).
 */
export function evalWindowShard(audioFeat, shardTracks, detailsByIdx, penJoint, penMc, cfg = DEFAULT_CONFIG) {
  const windows = buildAudioWindows(audioFeat, cfg);
  const nWin = windows.length;
  const winCaches = Array.from({ length: nWin }, () => new Map());
  const rows = new Array(shardTracks.length);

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
  cfg = DEFAULT_CONFIG
) {
  if (!shortlistGlobalIdxs || shortlistGlobalIdxs.length === 0) return [];
  const targetSet = new Set(shortlistGlobalIdxs);
  const allowedSet = new Set(cfg.shifts);
  const ta = audioFeat.frames;

  let audioDtwFM = null;
  let audioDtwSparse = null;
  let audioConFM = null;
  let audioConSparse = null;
  const out = [];

  for (let k = 0; k < shardTracks.length; k++) {
    const tr = shardTracks[k];
    const gIdx = tr.globalIdx;
    if (!targetSet.has(gIdx)) continue;

    const tm = tr.frames;
    const audioShorter = ta <= tm;
    const res = detailsByIdx.get(gIdx);
    const circDtw = Boolean(res.circular && audioShorter);
    const allShift =
      res.allShift !== null && res.allShift !== undefined
        ? res.allShift
        : computeBestAllShift(audioFeat, tr, res.bestRate, cfg, Boolean(res.circular));
    const localShifts = collectStage2Shifts({ ...res, allShift }, cfg.stage2ShiftRadius, allowedSet);

    let bestDtw = Infinity;
    let bestConDtw = Infinity;
    let bestSh = res.jointShift;
    let loopedWeightedFM = null;
    let loopedContrastFM = null;
    const dtwTm = circDtw ? tm * 2 : tm;

    if (cfg.fuseWDtw > 0) {
      if (audioShorter) {
        if (!audioDtwSparse) audioDtwSparse = toSparseFrames(audioFeat.dtwChroma, ta);
        const mFM = circDtw ? (loopedWeightedFM = doubleFrameMajor(getTrackDtwWeightedFM(tr))) : getTrackDtwWeightedFM(tr);
        for (const sh of localShifts) {
          const r = ((sh % 12) + 12) % 12;
          const sc = subseqDtwPrepared(audioDtwSparse, mFM, dtwTm, (12 - r) % 12, bestDtw);
          if (sc < bestDtw) {
            bestDtw = sc;
            bestSh = sh;
          }
        }
      } else {
        if (!audioDtwFM) audioDtwFM = toFrameMajor(audioFeat.dtwChroma, ta);
        const mSparse = getTrackDtwWeightedSparse(tr);
        for (const sh of localShifts) {
          const r = ((sh % 12) + 12) % 12;
          const sc = subseqDtwPrepared(mSparse, audioDtwFM, ta, r, bestDtw);
          if (sc < bestDtw) {
            bestDtw = sc;
            bestSh = sh;
          }
        }
      }
    }

    if (cfg.fuseWDtwContrast > 0) {
      if (audioShorter) {
        if (!audioConSparse) audioConSparse = toSparseFrames(audioFeat.melodyContrast, ta);
        const mFM = circDtw ? (loopedContrastFM = doubleFrameMajor(getTrackDtwContrastFM(tr))) : getTrackDtwContrastFM(tr);
        for (const sh of localShifts) {
          const r = ((sh % 12) + 12) % 12;
          const scC = subseqDtwPrepared(audioConSparse, mFM, dtwTm, (12 - r) % 12, bestConDtw);
          if (scC < bestConDtw) {
            bestConDtw = scC;
            if (cfg.fuseWDtw <= 0) bestSh = sh;
          }
        }
      } else {
        if (!audioConFM) audioConFM = toFrameMajor(audioFeat.melodyContrast, ta);
        const mSparse = getTrackDtwContrastSparse(tr);
        for (const sh of localShifts) {
          const r = ((sh % 12) + 12) % 12;
          const scC = subseqDtwPrepared(mSparse, audioConFM, ta, r, bestConDtw);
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
          if (!audioDtwFM) audioDtwFM = toFrameMajor(audioFeat.dtwChroma, ta);
          const scM =
            (audioShorter
              ? subseqDtwPrepared(
                  audioDtwSparse || (audioDtwSparse = toSparseFrames(audioFeat.dtwChroma, ta)),
                  circDtw ? doubleFrameMajor(toFrameMajor(mDtwMod, tm)) : toFrameMajor(mDtwMod, tm),
                  dtwTm,
                  0,
                  cutDtw
                )
              : subseqDtwPrepared(toSparseFrames(mDtwMod, tm), audioDtwFM, ta, 0, cutDtw)) + dtwModReg;
          if (scM < bestDtw) {
            bestDtw = scM;
            bestSh = res.jointShift;
          }
        }
        if (cfg.fuseWDtwContrast > 0) {
          const mConMod = applyPiecewiseShift(tr.contrast, tm, path, false);
          if (!audioConFM) audioConFM = toFrameMajor(audioFeat.melodyContrast, ta);
          const scCm =
            (audioShorter
              ? subseqDtwPrepared(
                  audioConSparse || (audioConSparse = toSparseFrames(audioFeat.melodyContrast, ta)),
                  circDtw ? doubleFrameMajor(toFrameMajor(mConMod, tm)) : toFrameMajor(mConMod, tm),
                  dtwTm,
                  0,
                  cutCon
                )
              : subseqDtwPrepared(toSparseFrames(mConMod, tm), audioConFM, ta, 0, cutCon)) + dtwModReg;
          if (scCm < bestConDtw) bestConDtw = scCm;
        }
      } else {
        if (cfg.fuseWDtw > 0) {
          const aDtwDemod = applyPiecewiseShift(audioFeat.dtwChroma, ta, path, true);
          const mFM = circDtw ? (loopedWeightedFM || doubleFrameMajor(getTrackDtwWeightedFM(tr))) : getTrackDtwWeightedFM(tr);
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
          const aConDemod = applyPiecewiseShift(audioFeat.melodyContrast, ta, path, true);
          const mFM = circDtw ? (loopedContrastFM || doubleFrameMajor(getTrackDtwContrastFM(tr))) : getTrackDtwContrastFM(tr);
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
    () => { ctx.s1a = evalStage1aShard(feat, sub, penJoint, penMc, cfg); },
    () => { evalStage1aFullShard(feat, sub, ctx.s1a, ids.slice(0, 2), penJoint, penMc, cfg); },
    () => { ctx.s1b = evalStage1bRefineShard(feat, sub, ctx.s1a, ids, penJoint, penMc, cfg, { offJ: 0, offM: 0 }); },
    () => { evalWindowShard(feat, sub, ctx.s1b.detailsByIdx, penJoint, penMc, cfg); },
    () => { evalStage2DtwShard(feat, sub, ctx.s1b.detailsByIdx, ids, cfg); },
    () => { evalKeyTrackShard(feat, sub, [{ globalIdx: ids[0], rate: 1.0 }], cfg); },
  ];
}
