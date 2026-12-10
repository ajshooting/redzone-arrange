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

import { POOLED_FPS, fftRadix2, nextPow2, normalizeFramewise } from "./dsp.js";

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
  // Live matching scores every song at ONE tempo shared by the whole session (tracked across
  // updates by createLiveTempo) instead of letting each song pick its own best tempo: per-song
  // tempo freedom mostly let wrong songs match by chance. partialRates is the untracked default.
  partialRates: [1.0],
  liveTempoRates: [0.94, 0.97, 1.0, 1.03, 1.06],
  liveTempoProbeK: 10,
  liveTempoProbeEverySec: 2.0,
  liveTempoTauSec: 4.0,
  liveTempoPrior: 0.015,
  // Live (partial) matching aligns each window against two back-to-back copies of the template
  // so windows straddling the loop seam (template end -> start) still match in one piece.
  partialLoopTemplates: true,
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
  liveSwitchTauSec: 3.0,
  windowRates: [0.9, 0.95, 1.0, 1.05, 1.1],
  windowSec: 6.0,
  windowHopSec: 3.0,
  maxWindows: 8,
  windowRrfK: 12,
  stage2TopK: 14,
  stage2ShiftRadius: 1,
  fuseWJoint: 0.28,
  fuseWMelCon: 0.14,
  fuseWWindow: 0.18,
  fuseWPeakWindow: 0.14,
  fuseWDtw: 0.16,
  fuseWDtwContrast: 0.10,
  outsideStage2Penalty: 1.5,
});

const SQRT3_2 = 0.86602540378443864676; // sqrt(3) / 2 for 3-point DFT inside 12-point PFA
const OS_NFFT = 512;
const OS_MAX_BL = 80; // covers all 52 tracks up to rate=1.12 (max block len = 80)
const OS_STEP = OS_NFFT - OS_MAX_BL; // 432 exact output lags per Overlap-Save chunk

// --- Reusable scratch buffers (eliminates GC churn inside hot correlation, Viterbi & DTW loops) ---
const fftScratchCache = new Map();

function getFftScratch(nFft) {
  let s = fftScratchCache.get(nFft);
  if (s) return s;
  const nFreq = (nFft >> 1) + 1;
  s = {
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
  backCap: 0,
  back: new Int8Array(0),
  lagCap: 0,
  bestPrevVal: new Float64Array(0),
  bestPrevIdx: new Int8Array(0),
};

function ensureViterbiScratch(strideQ, nBlocks, nValid, needBack) {
  if (strideQ > viterbiScratch.strideCap) {
    viterbiScratch.strideCap = strideQ;
    viterbiScratch.dp = new Float64Array(strideQ);
    viterbiScratch.nextDp = new Float64Array(strideQ);
  }
  if (nValid > viterbiScratch.lagCap) {
    viterbiScratch.lagCap = nValid;
    viterbiScratch.bestPrevVal = new Float64Array(nValid);
    viterbiScratch.bestPrevIdx = new Int8Array(nValid);
  }
  if (needBack) {
    const need = nBlocks * strideQ;
    if (need > viterbiScratch.backCap) {
      viterbiScratch.backCap = need;
      viterbiScratch.back = new Int8Array(need);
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
 * Retrieve or compute Overlap-Save fixed-size (N=512, step=384) audio chunk 2D-FFTs,
 * shared across all 52 tracks & tempo rates for long audio (ta > 512).
 */
function getCachedAudioOverlapSaveChunks(audioFeat, cache) {
  const key = -1; // dedicated Overlap-Save cache slot
  let chunks = cache.get(key);
  if (chunks) return chunks;

  const ta = audioFeat.frames;
  const nChunks = Math.ceil(ta / OS_STEP);
  chunks = new Array(nChunks);
  for (let c = 0; c < nChunks; c++) {
    const start = c * OS_STEP;
    const len = Math.min(OS_NFFT, ta - start);
    chunks[c] = {
      start,
      len,
      all: fftPitchRows2DHalf(audioFeat.allCorr, ta, OS_NFFT, start, len),
      mel: fftPitchRows2DHalf(audioFeat.melodyCorr, ta, OS_NFFT, start, len),
      con: fftPitchRows2DHalf(audioFeat.melodyContrast, ta, OS_NFFT, start, len),
    };
  }
  cache.set(key, chunks);
  return chunks;
}

/**
 * Retrieve or compute session-cached full-track 2D half-spectrum FFT.
 */
function getTrackFullFft2D(st, nFft) {
  let hit = st.fullFft2dCache.get(nFft);
  if (hit) return hit;
  const tm = st.frames;
  hit = {
    all: fftPitchRows2DHalf(st.weighted, tm, nFft, 0, tm),
    mel: fftPitchRows2DHalf(st.melody, tm, nFft, 0, tm),
    con: fftPitchRows2DHalf(st.contrast, tm, nFft, 0, tm),
  };
  st.fullFft2dCache.set(nFft, hit);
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

function correlate2dToShiftSpectra(
  longFft,
  shortBlk,
  nFft,
  wmN,
  wcN,
  allShiftRe,
  allShiftIm,
  mcShiftRe,
  mcShiftIm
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

/**
 * Pack Hermitian half-spectra `all[r]` and `mc[r]` into `Z = specAll + i * specMc`
 * and run a single unscaled inverse FFT (1/(12*nFft*bl) absorbed at output read).
 */
function packAndIfftShift(allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, rIdx, nFft, zRe, zIm) {
  const half = nFft >> 1;
  const nFreq = half + 1;
  const off = rIdx * nFreq;

  zRe[0] = allShiftRe[off];
  zIm[0] = mcShiftRe[off];
  zRe[half] = allShiftRe[off + half];
  zIm[half] = mcShiftRe[off + half];

  for (let k = 1; k < half; k++) {
    const ar = allShiftRe[off + k];
    const ai = allShiftIm[off + k];
    const mr = mcShiftRe[off + k];
    const mi = mcShiftIm[off + k];
    zRe[k] = ar - mi;
    zIm[k] = ai + mr;
    const kn = nFft - k;
    zRe[kn] = ar + mi;
    zIm[kn] = mr - ai;
  }

  fftRadix2(zRe, zIm, true, true);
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

  const { allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, zRe, zIm, shortBlk } = getFftScratch(nFft);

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
      mcShiftIm
    );

    for (let si = 0; si < nShifts; si++) {
      const r = ((shifts[si] % 12) + 12) % 12;
      // midiShorter=true: sum_p L[p] S*[p-r] -> C[r]
      // midiShorter=false: sum_p L[p-r] S*[p] = sum_q L[q] S*[q+r] -> C[(12-r)%12]
      const rIdx = midiShorter ? r : (12 - r) % 12;

      packAndIfftShift(allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, rIdx, nFft, zRe, zIm);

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
function blockCorrOverlapSave2D(audioChunks, shortTrackSt, edges, blens, nBlocks, nValid, cfg, needAllAcc) {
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

  const { allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, zRe, zIm, shortBlk } = getFftScratch(OS_NFFT);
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
    const cFirst = Math.floor(uStart / OS_STEP);
    const cLast = Math.min(nChunks - 1, Math.floor(uEnd / OS_STEP));

    for (let c = cFirst; c <= cLast; c++) {
      const chunk = audioChunks[c];
      const cStart = chunk.start;
      const cEndExcl = cStart + OS_STEP;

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
        mcShiftIm
      );

      for (let si = 0; si < nShifts; si++) {
        const r = ((shifts[si] % 12) + 12) % 12;
        packAndIfftShift(allShiftRe, allShiftIm, mcShiftRe, mcShiftIm, r, OS_NFFT, zRe, zIm);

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

function blockCorrJointAndMc(
  audioFeat,
  st,
  nBlocks,
  cfg,
  audioFftCache,
  needAllAcc = false
) {
  const ta = audioFeat.frames;
  const tm = st.frames;
  const shortLen = Math.min(ta, tm);
  const longLen = Math.max(ta, tm);
  const midiShorter = tm <= ta;
  const nShifts = cfg.shifts.length;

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
    const audioChunks = getCachedAudioOverlapSaveChunks(audioFeat, audioFftCache);
    return blockCorrOverlapSave2D(audioChunks, st, edges, blens, nBlocks, nValid, cfg, needAllAcc);
  }

  const nFft = nextPow2(longLen);
  if (midiShorter) {
    const longFft = getCachedAudioFft2D(audioFeat, nFft, nBlocks, true, audioFftCache);
    return blockCorrFrom2DFfts(longFft, null, st, edges, blens, nBlocks, nValid, nFft, true, cfg, needAllAcc);
  }

  const longFft = getTrackFullFft2D(st, nFft);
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

  const scr = ensureViterbiScratch(strideQ, nBlocks, nValid, backtrack);
  let dp = scr.dp;
  let nextDp = scr.nextDp;
  for (let i = 0; i < strideQ; i++) dp[i] = E[i];

  const back = backtrack ? scr.back : null;
  if (back) {
    for (let si = 0; si < nShifts; si++) {
      const off = si * nValid;
      back.fill(si, off, off + nValid);
    }
  }

  const bestPrevVal = scr.bestPrevVal;
  const bestPrevIdx = scr.bestPrevIdx;

  for (let q = 1; q < nBlocks; q++) {
    // Sequential cache-friendly scan for best previous state per lag
    for (let lag = 0; lag < nValid; lag++) {
      bestPrevVal[lag] = dp[lag];
      bestPrevIdx[lag] = 0;
    }
    for (let si = 1; si < nShifts; si++) {
      const sOff = si * nValid;
      for (let lag = 0; lag < nValid; lag++) {
        const v = dp[sOff + lag];
        if (v > bestPrevVal[lag]) {
          bestPrevVal[lag] = v;
          bestPrevIdx[lag] = si;
        }
      }
    }
    for (let lag = 0; lag < nValid; lag++) {
      bestPrevVal[lag] -= penalty;
    }

    const qOff = q * strideQ;
    if (back) {
      for (let si = 0; si < nShifts; si++) {
        const sOff = si * nValid;
        const eOff = qOff + sOff;
        for (let lag = 0; lag < nValid; lag++) {
          const stayVal = dp[sOff + lag];
          const jumpVal = bestPrevVal[lag];
          if (stayVal >= jumpVal) {
            nextDp[sOff + lag] = E[eOff + lag] + stayVal;
            back[eOff + lag] = si;
          } else {
            nextDp[sOff + lag] = E[eOff + lag] + jumpVal;
            back[eOff + lag] = bestPrevIdx[lag];
          }
        }
      }
    } else {
      for (let si = 0; si < nShifts; si++) {
        const sOff = si * nValid;
        const eOff = qOff + sOff;
        for (let lag = 0; lag < nValid; lag++) {
          const stayVal = dp[sOff + lag];
          const jumpVal = bestPrevVal[lag];
          nextDp[sOff + lag] = E[eOff + lag] + (stayVal >= jumpVal ? stayVal : jumpVal);
        }
      }
    }
    const tmp = dp;
    dp = nextDp;
    nextDp = tmp;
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

  const rawScore = bestTotal / nBlocks;
  if (!back) {
    const sh = shifts[lastSi];
    return { score: rawScore, dominantShift: sh, bestLag, pathShifts: [sh], confirmedPath: [sh], modGain: 0.0 };
  }

  const pathIdx = new Int8Array(nBlocks);
  let curr = lastSi;
  for (let q = nBlocks - 1; q >= 0; q--) {
    pathIdx[q] = curr;
    curr = back[q * strideQ + curr * nValid + bestLag];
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
function evalRateIntoBest(
  audioFeat,
  track,
  rate,
  cfg,
  useSegmentRobust,
  audioFftCache,
  maxBlocksOverride,
  state,
  needAllShift = true
) {
  const st = getStretchedTrack(track, rate);
  const ta = audioFeat.frames;
  const tm = st.frames;
  const nBlocks = chooseBlockCount(Math.min(ta, tm), cfg, maxBlocksOverride);

  const { eJoint, eMc, allAcc, blens, nValid, midiShorter } = blockCorrJointAndMc(
    audioFeat,
    st,
    nBlocks,
    cfg,
    audioFftCache,
    needAllShift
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
    state.bestRate = rate;
    state.bestFixedLag = vj.bestLag;
    if (nBlocks === 1) state.bestFixedRateObj = st;
  }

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
    bestAll: -1e9,
    bestAllShift: 0,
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
    allShift: state.bestAllShift,
    modulationShifts: state.bestJointPath,
    confirmedShiftPath: state.bestConfirmedPath,
    modulationGain: state.bestModGain,
    midiShorter: state.bestMidiShorter,
    bestRate: state.bestRate,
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
  needAllShift = true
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
      needAllShift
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

  for (let p = 0; p < 12; p++) {
    const sOff = p * oldF + st;
    const dOff = p * newF;
    allCorr.set(audioFeat.allCorr.subarray(sOff, sOff + newF), dOff);
    melodyCorr.set(audioFeat.melodyCorr.subarray(sOff, sOff + newF), dOff);
    melodyContrast.set(audioFeat.melodyContrast.subarray(sOff, sOff + newF), dOff);
  }
  return {
    allCorr,
    melodyCorr,
    melodyContrast,
    dtwChroma: audioFeat.dtwChroma,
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
    const rateList = Math.abs(baseRate - 1.0) > 0.01 ? [baseRate, 1.0] : [1.0];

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
function subseqDtwPrepared(xSparse, yFM, M, yShiftAdd) {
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
        if (c < 0.0) c = 0.0; else if (c > 2.0) c = 2.0;
        dPrev1[j] = c;
        sPrev1[j] = 1;
      }
    } else if (cnt === 2) {
      const p0 = (idxs[0] + yShiftAdd) % 12, v0 = vals[0];
      const p1 = (idxs[1] + yShiftAdd) % 12, v1 = vals[1];
      for (let j = 0; j < M; j++) {
        const yo = j * 12;
        let c = 1.0 - (v0 * yFM[yo + p0] + v1 * yFM[yo + p1]);
        if (c < 0.0) c = 0.0; else if (c > 2.0) c = 2.0;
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
        if (c < 0.0) c = 0.0; else if (c > 2.0) c = 2.0;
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
        if (c < 0.0) c = 0.0; else if (c > 2.0) c = 2.0;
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

    // Pre-shifted indices for row 1
    const sp = new Int32Array(cnt);
    for (let k = 0; k < cnt; k++) sp[k] = (idxs[base + k] + yShiftAdd) % 12;

    for (let j = 1; j < M; j++) {
      const yo = j * 12;
      let dot = 0.0;
      for (let k = 0; k < cnt; k++) dot += vals[base + k] * yFM[yo + sp[k]];
      let c = 1.0 - dot;
      if (c < 0.0) c = 0.0; else if (c > 2.0) c = 2.0;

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

  // Rows 2..N-1: branch-free hot loops specialized by row sparsity (cnt = 0, 1, 2, 3, 4, dense 12)
  for (let i = 2; i < N; i++) {
    const base = i * 12;
    const cnt = counts[i];

    // j = 0: unreachable
    dCurr[0] = INF;
    sCurr[0] = 1;

    if (cnt === 0) {
      // j = 1
      {
        let best = dPrev1[0];
        let steps = sPrev1[0];
        const c2 = dPrev2[0] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[0]; }
        dCurr[1] = best + 1.0;
        sCurr[1] = steps + 1;
      }
      for (let j = 2; j < M; j++) {
        let best = dPrev1[j - 1];
        let steps = sPrev1[j - 1];
        const c1 = dPrev1[j - 2] + 0.1;
        if (c1 < best) { best = c1; steps = sPrev1[j - 2]; }
        const c2 = dPrev2[j - 1] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[j - 1]; }
        dCurr[j] = best + 1.0;
        sCurr[j] = steps + 1;
      }
    } else if (cnt === 1) {
      const p0 = (idxs[base] + yShiftAdd) % 12, v0 = vals[base];
      {
        let c = 1.0 - v0 * yFM[12 + p0];
        if (c < 0.0) c = 0.0; else if (c > 2.0) c = 2.0;
        let best = dPrev1[0];
        let steps = sPrev1[0];
        const c2 = dPrev2[0] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[0]; }
        dCurr[1] = best + c;
        sCurr[1] = steps + 1;
      }
      for (let j = 2, yo = 24; j < M; j++, yo += 12) {
        let c = 1.0 - v0 * yFM[yo + p0];
        if (c < 0.0) c = 0.0; else if (c > 2.0) c = 2.0;
        let best = dPrev1[j - 1];
        let steps = sPrev1[j - 1];
        const c1 = dPrev1[j - 2] + 0.1;
        if (c1 < best) { best = c1; steps = sPrev1[j - 2]; }
        const c2 = dPrev2[j - 1] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[j - 1]; }
        dCurr[j] = best + c;
        sCurr[j] = steps + 1;
      }
    } else if (cnt === 2) {
      const p0 = (idxs[base] + yShiftAdd) % 12, v0 = vals[base];
      const p1 = (idxs[base + 1] + yShiftAdd) % 12, v1 = vals[base + 1];
      {
        let c = 1.0 - (v0 * yFM[12 + p0] + v1 * yFM[12 + p1]);
        if (c < 0.0) c = 0.0; else if (c > 2.0) c = 2.0;
        let best = dPrev1[0];
        let steps = sPrev1[0];
        const c2 = dPrev2[0] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[0]; }
        dCurr[1] = best + c;
        sCurr[1] = steps + 1;
      }
      for (let j = 2, yo = 24; j < M; j++, yo += 12) {
        let c = 1.0 - (v0 * yFM[yo + p0] + v1 * yFM[yo + p1]);
        if (c < 0.0) c = 0.0; else if (c > 2.0) c = 2.0;
        let best = dPrev1[j - 1];
        let steps = sPrev1[j - 1];
        const c1 = dPrev1[j - 2] + 0.1;
        if (c1 < best) { best = c1; steps = sPrev1[j - 2]; }
        const c2 = dPrev2[j - 1] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[j - 1]; }
        dCurr[j] = best + c;
        sCurr[j] = steps + 1;
      }
    } else if (cnt === 3) {
      const p0 = (idxs[base] + yShiftAdd) % 12, v0 = vals[base];
      const p1 = (idxs[base + 1] + yShiftAdd) % 12, v1 = vals[base + 1];
      const p2 = (idxs[base + 2] + yShiftAdd) % 12, v2 = vals[base + 2];
      {
        let c = 1.0 - (v0 * yFM[12 + p0] + v1 * yFM[12 + p1] + v2 * yFM[12 + p2]);
        if (c < 0.0) c = 0.0; else if (c > 2.0) c = 2.0;
        let best = dPrev1[0];
        let steps = sPrev1[0];
        const c2 = dPrev2[0] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[0]; }
        dCurr[1] = best + c;
        sCurr[1] = steps + 1;
      }
      for (let j = 2, yo = 24; j < M; j++, yo += 12) {
        let c = 1.0 - (v0 * yFM[yo + p0] + v1 * yFM[yo + p1] + v2 * yFM[yo + p2]);
        if (c < 0.0) c = 0.0; else if (c > 2.0) c = 2.0;
        let best = dPrev1[j - 1];
        let steps = sPrev1[j - 1];
        const c1 = dPrev1[j - 2] + 0.1;
        if (c1 < best) { best = c1; steps = sPrev1[j - 2]; }
        const c2 = dPrev2[j - 1] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[j - 1]; }
        dCurr[j] = best + c;
        sCurr[j] = steps + 1;
      }
    } else if (cnt === 4) {
      const p0 = (idxs[base] + yShiftAdd) % 12, v0 = vals[base];
      const p1 = (idxs[base + 1] + yShiftAdd) % 12, v1 = vals[base + 1];
      const p2 = (idxs[base + 2] + yShiftAdd) % 12, v2 = vals[base + 2];
      const p3 = (idxs[base + 3] + yShiftAdd) % 12, v3 = vals[base + 3];
      {
        let c = 1.0 - (v0 * yFM[12 + p0] + v1 * yFM[12 + p1] + v2 * yFM[12 + p2] + v3 * yFM[12 + p3]);
        if (c < 0.0) c = 0.0; else if (c > 2.0) c = 2.0;
        let best = dPrev1[0];
        let steps = sPrev1[0];
        const c2 = dPrev2[0] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[0]; }
        dCurr[1] = best + c;
        sCurr[1] = steps + 1;
      }
      for (let j = 2, yo = 24; j < M; j++, yo += 12) {
        let c = 1.0 - (v0 * yFM[yo + p0] + v1 * yFM[yo + p1] + v2 * yFM[yo + p2] + v3 * yFM[yo + p3]);
        if (c < 0.0) c = 0.0; else if (c > 2.0) c = 2.0;
        let best = dPrev1[j - 1];
        let steps = sPrev1[j - 1];
        const c1 = dPrev1[j - 2] + 0.1;
        if (c1 < best) { best = c1; steps = sPrev1[j - 2]; }
        const c2 = dPrev2[j - 1] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[j - 1]; }
        dCurr[j] = best + c;
        sCurr[j] = steps + 1;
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
        if (c < 0.0) c = 0.0; else if (c > 2.0) c = 2.0;
        let best = dPrev1[0];
        let steps = sPrev1[0];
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
        if (c < 0.0) c = 0.0; else if (c > 2.0) c = 2.0;
        let best = dPrev1[j - 1];
        let steps = sPrev1[j - 1];
        const c1 = dPrev1[j - 2] + 0.1;
        if (c1 < best) { best = c1; steps = sPrev1[j - 2]; }
        const c2 = dPrev2[j - 1] + 0.1;
        if (c2 < best) { best = c2; steps = sPrev2[j - 1]; }
        dCurr[j] = best + c;
        sCurr[j] = steps + 1;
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

  // Scale by both Z-score separation and calibrated raw similarity so silence,
  // noise, or arpeggio-only backing (similarity ~0.35-0.38 after No-Arp) stays low-confidence.
  const absStrength = Math.max(0.0, Math.min(1.0, (-best - 0.8) / 3.2));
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
export function matchPartial(audioFeat, db, cfg = DEFAULT_CONFIG, rate = null) {
  const tracks = db.tracks;
  const rates = rate === null ? cfg.partialRates : [rate];
  const n = tracks.length;
  const { penJoint, penMc } = computeHubnessPenalties(tracks, cfg);
  const jointRaw = new Float64Array(n);
  const mcRaw = new Float64Array(n);
  const details = new Array(n);
  const audioFftCache = new Map();

  for (let i = 0; i < n; i++) {
    const res = jointCorrDetails(
      audioFeat,
      partialTrack(tracks[i], cfg, audioFeat.frames),
      cfg,
      rates,
      true,
      audioFftCache,
      cfg.partialMaxBlocks ?? 4,
      false // allShift is unused in matchPartial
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
export function liveSubWindowRanges(frames, cfg = DEFAULT_CONFIG) {
  const sub = Math.round(cfg.liveSubWindowSec * POOLED_FPS);
  const hop = Math.max(1, Math.round(cfg.liveSubWindowHopSec * POOLED_FPS));
  const maxFrames = Math.round(cfg.liveSubWindowMaxSec * POOLED_FPS);
  if (!(sub > 0) || frames <= sub + Math.round(0.5 * POOLED_FPS) || frames > maxFrames) return null;
  const ranges = [];
  for (let s = frames - sub; s > 0; s -= hop) ranges.push([s, s + sub]);
  ranges.push([0, sub]);
  return ranges;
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
 * All songs are scored at one shared rate. Every liveTempoProbeEverySec the best score reached at every
 * candidate rate (the tracked rate from the full pass, the others from probeTempoShard on the
 * current top songs) feeds an exponential average with time constant liveTempoTauSec; the rate
 * with the highest average is used (when it changes, the update is re-scored at the new rate).
 * 1.0 gets a small head start (liveTempoPrior) so noise alone never moves the tempo off the
 * original speed.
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
    /** Tempo drifts slowly, so the other rates are only probed every liveTempoProbeEverySec. */
    shouldProbe(tSec) {
      return lastT === null || tSec - lastT >= (cfg.liveTempoProbeEverySec ?? 0) - 1e-6;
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
  for (const tr of shardTracks) {
    if (!want.has(tr.globalIdx)) continue;
    const t = partialTrack(tr, cfg, audioFeat.frames);
    for (let ri = 0; ri < rates.length; ri++) {
      const res = jointCorrDetails(audioFeat, t, cfg, [rates[ri]], true, audioFftCache, cfg.partialMaxBlocks ?? 4, false);
      const v = res.jointScore - penJoint[tr.globalIdx];
      if (v > tops[ri]) tops[ri] = v;
    }
  }
  return rates.map((r, i) => ({ rate: r, top: tops[i] }));
}

/** The probe input for one live update: top-K songs of the newest (sub-)window ranking. */
export function liveTempoProbePlan(ranked, tracksMeta, rate, cfg = DEFAULT_CONFIG) {
  const idxOf = new Map(tracksMeta.map((t, i) => [t.filename, i]));
  const idxs = ranked.slice(0, cfg.liveTempoProbeK).map((r) => idxOf.get(r.filename));
  let top = -Infinity;
  for (const r of ranked) if (r.similarity > top) top = r.similarity;
  return { idxs, rates: cfg.liveTempoRates.filter((r) => r !== rate), currentTop: top };
}

/**
 * Single-thread live matching: sub-window rule + session tempo (worker.js does the same with
 * the shard pool). Pass the same `tempo` (createLiveTempo) for every update of a session.
 */
export function liveTempoEnabled(cfg = DEFAULT_CONFIG) {
  return Array.isArray(cfg.liveTempoRates) && cfg.liveTempoRates.length > 1;
}

export function matchPartialLive(audioFeat, db, cfg = DEFAULT_CONFIG, tempo = null, tSec = 0) {
  if (!liveTempoEnabled(cfg)) tempo = null; // fall back to cfg.partialRates for every song
  const ranges = liveSubWindowRanges(audioFeat.frames, cfg);
  const newestFeat = ranges ? sliceAudioFeat(audioFeat, ranges[0][0], ranges[0][1]) : audioFeat;
  const scoreAt = (rate) => {
    const lists = [matchPartial(newestFeat, db, cfg, rate)];
    if (ranges) for (const [s, e] of ranges.slice(1)) lists.push(matchPartial(sliceAudioFeat(audioFeat, s, e), db, cfg, rate));
    return { newest: lists[0], ranked: ranges ? combineLiveSubWindows(lists) : lists[0] };
  };
  const rate = tempo ? tempo.rate : null;
  let res = scoreAt(rate);
  if (tempo && tempo.shouldProbe(tSec)) {
    const plan = liveTempoProbePlan(res.newest, db.tracks, rate, cfg);
    const { penJoint } = computeHubnessPenalties(db.tracks, cfg);
    const tops = new Map([[rate, plan.currentTop]]);
    for (const p of probeTempoShard(newestFeat, db.tracks, penJoint, cfg, plan.idxs, plan.rates)) tops.set(p.rate, p.top);
    if (tempo.update(tSec, tops) !== rate) res = scoreAt(tempo.rate);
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
      const beta = liveBetaForStep(cfg, dt);

      let minEv = Infinity;
      for (const r of ranked) {
        const ev = Number.isFinite(r.evidence) ? r.evidence : r.score;
        if (ev < minEv) minEv = ev;
      }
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

  const notify = typeof onProgress === "function" ? onProgress : null;
  if (notify) notify("全体照合中…", 20);

  // Stage 1: 2-pass coarse-to-fine All-Lag Block-Viterbi alignment:
  //   Pass 1a: all 52 tracks at 3 anchor rates [0.92, 1.00, 1.08]
  //   Pass 1b: top-24 tracks refined at immediate neighbor rates (bestAnchor +/- 0.04)
  const { penJoint, penMc } = computeHubnessPenalties(tracks, cfg);
  const jointRaw = new Float64Array(n);
  const mcRaw = new Float64Array(n);
  const details = new Array(n);
  const audioFftCache = new Map();

  if (cfg.anchorRates && cfg.anchorRates.length >= 3 && cfg.rates.length > cfg.anchorRates.length) {
    const states = new Array(n);
    const coarseScore = new Array(n);
    for (let i = 0; i < n; i++) {
      const st = createAlignmentState();
      for (let ri = 0; ri < cfg.anchorRates.length; ri++) {
        evalRateIntoBest(audioFeat, tracks[i], cfg.anchorRates[ri], cfg, true, audioFftCache, null, st, true);
      }
      states[i] = st;
      coarseScore[i] = [i, 0.65 * (st.bestJoint - penJoint[i]) + 0.35 * (st.bestMc - penMc[i])];
    }
    coarseScore.sort((a, b) => b[1] - a[1]);

    if (notify) notify("上位候補のテンポ微調整中…", 42);
    const refineK = Math.min(n, cfg.stage1RefineTopK || 24);
    const anchorSet = new Set(cfg.anchorRates.map((r) => Math.round(r * 1000)));
    const step = cfg.rateStep || 0.04;
    const minR = cfg.rates[0];
    const maxR = cfg.rates[cfg.rates.length - 1];

    for (let k = 0; k < refineK; k++) {
      const idx = coarseScore[k][0];
      const st = states[idx];
      const center = st.bestRate;
      for (const cand of [center - step, center + step]) {
        const rounded = Math.round(cand * 100) / 100;
        const key = Math.round(rounded * 1000);
        if (rounded >= minR - 1e-4 && rounded <= maxR + 1e-4 && !anchorSet.has(key)) {
          evalRateIntoBest(audioFeat, tracks[idx], rounded, cfg, true, audioFftCache, null, st, true);
        }
      }
    }

    for (let i = 0; i < n; i++) {
      const res = finalizeAlignmentState(audioFeat, states[i], cfg, true);
      details[i] = res;
      jointRaw[i] = res.jointScore - penJoint[i];
      mcRaw[i] = res.melConScore - penMc[i];
    }
  } else {
    for (let i = 0; i < n; i++) {
      const res = jointCorrDetails(audioFeat, tracks[i], cfg, cfg.rates, true, audioFftCache, null, true);
      details[i] = res;
      jointRaw[i] = res.jointScore - penJoint[i];
      mcRaw[i] = res.melConScore - penMc[i];
    }
  }

  // Stage 1b: Fast inverted-loop multi-window RRF + peak-window excess
  const useMultiWin =
    audioFeat.frames >= Math.floor(Math.max(16, Math.round(cfg.windowSec * POOLED_FPS)) * 1.25) &&
    (cfg.fuseWWindow > 0 || cfg.fuseWPeakWindow > 0);

  let zWin;
  let zPeak;
  if (useMultiWin) {
    if (notify) notify("区間別クロスチェック中…", 58);
    const { votes, peakExcess } = windowVoteAndPeak(audioFeat, tracks, cfg, penJoint, penMc, details);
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

  const preOrder = [];
  for (let i = 0; i < n; i++) {
    const s1 =
      (cfg.fuseWJoint * zJoint[i] +
        cfg.fuseWMelCon * zMc[i] +
        wWinEff * zWin[i] +
        wPeakEff * zPeak[i]) /
      s1Denom;
    preOrder.push([i, s1]);
  }
  preOrder.sort((a, b) => a[1] - b[1]);
  const shortlist = preOrder.slice(0, Math.min(cfg.stage2TopK, n)).map((x) => x[0]);

  // Stage 2: Targeted multi-shift + de-modulated 2-cue sparse rolling DTW on top-K shortlist
  const dtwMap = new Map();
  const dtwConMap = new Map();
  const dtwShiftMap = new Map();
  const allowedSet = new Set(cfg.shifts);

  if (shortlist.length > 0 && (cfg.fuseWDtw > 0 || cfg.fuseWDtwContrast > 0)) {
    if (notify) notify("上位候補を詳細DTW検証中…", 82);
    const dtwVals = [];
    const dtwConVals = [];
    const ta = audioFeat.frames;

    // Prepare audio representations lazily at most ONCE across all shortlist tracks & shifts
    let audioDtwFM = null;
    let audioDtwSparse = null;
    let audioConFM = null;
    let audioConSparse = null;

    for (const idx of shortlist) {
      const tr = tracks[idx];
      const tm = tr.frames;
      const audioShorter = ta <= tm;
      const res = details[idx];
      const localShifts = collectStage2Shifts(res, cfg.stage2ShiftRadius, allowedSet);

      let bestDtw = Infinity;
      let bestConDtw = Infinity;
      let bestSh = res.jointShift;

      if (cfg.fuseWDtw > 0) {
        if (audioShorter) {
          if (!audioDtwSparse) audioDtwSparse = toSparseFrames(audioFeat.dtwChroma, ta);
          const mFM = getTrackDtwWeightedFM(tr);
          for (const sh of localShifts) {
            const r = ((sh % 12) + 12) % 12;
            const sc = subseqDtwPrepared(audioDtwSparse, mFM, tm, (12 - r) % 12);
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
            const sc = subseqDtwPrepared(mSparse, audioDtwFM, ta, r);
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
          const mFM = getTrackDtwContrastFM(tr);
          for (const sh of localShifts) {
            const r = ((sh % 12) + 12) % 12;
            const scC = subseqDtwPrepared(audioConSparse, mFM, tm, (12 - r) % 12);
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
            const scC = subseqDtwPrepared(mSparse, audioConFM, ta, r);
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
        if (res.midiShorter) {
          if (cfg.fuseWDtw > 0) {
            const mDtwMod = applyPiecewiseShift(tr.weighted, tm, path, false);
            if (!audioDtwFM) audioDtwFM = toFrameMajor(audioFeat.dtwChroma, ta);
            const scM =
              (audioShorter
                ? subseqDtwPrepared(audioDtwSparse || (audioDtwSparse = toSparseFrames(audioFeat.dtwChroma, ta)), toFrameMajor(mDtwMod, tm), tm, 0)
                : subseqDtwPrepared(toSparseFrames(mDtwMod, tm), audioDtwFM, ta, 0)) + dtwModReg;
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
                ? subseqDtwPrepared(audioConSparse || (audioConSparse = toSparseFrames(audioFeat.melodyContrast, ta)), toFrameMajor(mConMod, tm), tm, 0)
                : subseqDtwPrepared(toSparseFrames(mConMod, tm), audioConFM, ta, 0)) + dtwModReg;
            if (scCm < bestConDtw) bestConDtw = scCm;
          }
        } else {
          if (cfg.fuseWDtw > 0) {
            const aDtwDemod = applyPiecewiseShift(audioFeat.dtwChroma, ta, path, true);
            const scM =
              (audioShorter
                ? subseqDtwPrepared(toSparseFrames(aDtwDemod, ta), getTrackDtwWeightedFM(tr), tm, 0)
                : subseqDtwPrepared(getTrackDtwWeightedSparse(tr), toFrameMajor(aDtwDemod, ta), ta, 0)) + dtwModReg;
            if (scM < bestDtw) {
              bestDtw = scM;
              bestSh = res.jointShift;
            }
          }
          if (cfg.fuseWDtwContrast > 0) {
            const aConDemod = applyPiecewiseShift(audioFeat.melodyContrast, ta, path, true);
            const scCm =
              (audioShorter
                ? subseqDtwPrepared(toSparseFrames(aConDemod, ta), getTrackDtwContrastFM(tr), tm, 0)
                : subseqDtwPrepared(getTrackDtwContrastSparse(tr), toFrameMajor(aConDemod, ta), ta, 0)) + dtwModReg;
            if (scCm < bestConDtw) bestConDtw = scCm;
          }
        }
      }

      dtwVals.push(bestDtw);
      dtwConVals.push(bestConDtw);
      dtwShiftMap.set(idx, bestSh);
    }

    const zDtwArr = robustZScoreArray(dtwVals, false);
    const zDtwConArr = robustZScoreArray(dtwConVals, false);
    for (let k = 0; k < shortlist.length; k++) {
      dtwMap.set(shortlist[k], zDtwArr[k]);
      dtwConMap.set(shortlist[k], zDtwConArr[k]);
    }
  }

  // Stage 3: Robust Z-score fusion (renormalized gracefully if short clip skipped Stage 1b)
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
      name: tracks[i].name,
      filename: tracks[i].filename,
      score,
      shift,
      shiftPath,
      similarity: jointRaw[i],
    });
  }

  ranked.sort((a, b) => a.score - b.score);
  return attachConfidence(ranked);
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
  for (let k = 0; k < shardTracks.length; k++) {
    const tr = shardTracks[k];
    const gIdx = tr.globalIdx;
    const res = jointCorrDetails(
      audioFeat,
      partialTrack(tr, cfg, audioFeat.frames),
      cfg,
      rates,
      true,
      audioFftCache,
      cfg.partialMaxBlocks ?? 4,
      false
    );
    items[k] = {
      globalIdx: gIdx,
      jointRaw: res.jointScore - penJoint[gIdx],
      mcRaw: res.melConScore - penMc[gIdx],
      jointShift: res.jointShift,
      melConShift: res.melConShift,
      confirmedShiftPath: res.confirmedShiftPath,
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

/**
 * Stage 1 Pass 1a on a worker shard (3 anchor rates, or all rates if coarse-to-fine disabled).
 * Keeps mutable per-track `states` & `audioFftCache` inside the worker for Pass 1b.
 */
export function evalStage1aShard(audioFeat, shardTracks, penJoint, penMc, cfg = DEFAULT_CONFIG) {
  const audioFftCache = new Map();
  const useCoarseToFine =
    cfg.anchorRates && cfg.anchorRates.length >= 3 && cfg.rates.length > cfg.anchorRates.length;
  const rates = useCoarseToFine ? cfg.anchorRates : cfg.rates;
  const statesByIdx = new Map();
  const coarseItems = new Array(shardTracks.length);

  for (let k = 0; k < shardTracks.length; k++) {
    const tr = shardTracks[k];
    const gIdx = tr.globalIdx;
    const st = createAlignmentState();
    for (let ri = 0; ri < rates.length; ri++) {
      evalRateIntoBest(audioFeat, tr, rates[ri], cfg, true, audioFftCache, null, st, true);
    }
    statesByIdx.set(gIdx, st);
    coarseItems[k] = {
      globalIdx: gIdx,
      coarseScore: 0.65 * (st.bestJoint - penJoint[gIdx]) + 0.35 * (st.bestMc - penMc[gIdx]),
    };
  }
  return { useCoarseToFine, statesByIdx, audioFftCache, coarseItems };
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
  cfg = DEFAULT_CONFIG
) {
  const { useCoarseToFine, statesByIdx, audioFftCache } = stage1aCtx;

  if (useCoarseToFine && targetGlobalIdxs && targetGlobalIdxs.length > 0) {
    const targetSet = new Set(targetGlobalIdxs);
    const anchorSet = new Set(cfg.anchorRates.map((r) => Math.round(r * 1000)));
    const step = cfg.rateStep || 0.04;
    const minR = cfg.rates[0];
    const maxR = cfg.rates[cfg.rates.length - 1];

    for (let k = 0; k < shardTracks.length; k++) {
      const tr = shardTracks[k];
      const gIdx = tr.globalIdx;
      if (!targetSet.has(gIdx)) continue;
      const st = statesByIdx.get(gIdx);
      const center = st.bestRate;
      for (const cand of [center - step, center + step]) {
        const rounded = Math.round(cand * 100) / 100;
        const key = Math.round(rounded * 1000);
        if (rounded >= minR - 1e-4 && rounded <= maxR + 1e-4 && !anchorSet.has(key)) {
          evalRateIntoBest(audioFeat, tr, rounded, cfg, true, audioFftCache, null, st, true);
        }
      }
    }
  }

  const detailsByIdx = new Map();
  const items = new Array(shardTracks.length);
  for (let k = 0; k < shardTracks.length; k++) {
    const tr = shardTracks[k];
    const gIdx = tr.globalIdx;
    const res = finalizeAlignmentState(audioFeat, statesByIdx.get(gIdx), cfg, true);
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
    const rateList = Math.abs(baseRate - 1.0) > 0.01 ? [baseRate, 1.0] : [1.0];
    const sims = new Float64Array(nWin);
    sims.fill(-1e9);

    for (let ri = 0; ri < rateList.length; ri++) {
      const st = getStretchedTrack(tr, rateList[ri]);
      const tm = st.frames;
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
    const localShifts = collectStage2Shifts(res, cfg.stage2ShiftRadius, allowedSet);

    let bestDtw = Infinity;
    let bestConDtw = Infinity;
    let bestSh = res.jointShift;

    if (cfg.fuseWDtw > 0) {
      if (audioShorter) {
        if (!audioDtwSparse) audioDtwSparse = toSparseFrames(audioFeat.dtwChroma, ta);
        const mFM = getTrackDtwWeightedFM(tr);
        for (const sh of localShifts) {
          const r = ((sh % 12) + 12) % 12;
          const sc = subseqDtwPrepared(audioDtwSparse, mFM, tm, (12 - r) % 12);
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
          const sc = subseqDtwPrepared(mSparse, audioDtwFM, ta, r);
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
        const mFM = getTrackDtwContrastFM(tr);
        for (const sh of localShifts) {
          const r = ((sh % 12) + 12) % 12;
          const scC = subseqDtwPrepared(audioConSparse, mFM, tm, (12 - r) % 12);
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
          const scC = subseqDtwPrepared(mSparse, audioConFM, ta, r);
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
      if (res.midiShorter) {
        if (cfg.fuseWDtw > 0) {
          const mDtwMod = applyPiecewiseShift(tr.weighted, tm, path, false);
          if (!audioDtwFM) audioDtwFM = toFrameMajor(audioFeat.dtwChroma, ta);
          const scM =
            (audioShorter
              ? subseqDtwPrepared(
                  audioDtwSparse || (audioDtwSparse = toSparseFrames(audioFeat.dtwChroma, ta)),
                  toFrameMajor(mDtwMod, tm),
                  tm,
                  0
                )
              : subseqDtwPrepared(toSparseFrames(mDtwMod, tm), audioDtwFM, ta, 0)) + dtwModReg;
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
                  toFrameMajor(mConMod, tm),
                  tm,
                  0
                )
              : subseqDtwPrepared(toSparseFrames(mConMod, tm), audioConFM, ta, 0)) + dtwModReg;
          if (scCm < bestConDtw) bestConDtw = scCm;
        }
      } else {
        if (cfg.fuseWDtw > 0) {
          const aDtwDemod = applyPiecewiseShift(audioFeat.dtwChroma, ta, path, true);
          const scM =
            (audioShorter
              ? subseqDtwPrepared(toSparseFrames(aDtwDemod, ta), getTrackDtwWeightedFM(tr), tm, 0)
              : subseqDtwPrepared(getTrackDtwWeightedSparse(tr), toFrameMajor(aDtwDemod, ta), ta, 0)) +
            dtwModReg;
          if (scM < bestDtw) {
            bestDtw = scM;
            bestSh = res.jointShift;
          }
        }
        if (cfg.fuseWDtwContrast > 0) {
          const aConDemod = applyPiecewiseShift(audioFeat.melodyContrast, ta, path, true);
          const scCm =
            (audioShorter
              ? subseqDtwPrepared(toSparseFrames(aConDemod, ta), getTrackDtwContrastFM(tr), tm, 0)
              : subseqDtwPrepared(getTrackDtwContrastSparse(tr), toFrameMajor(aConDemod, ta), ta, 0)) +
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
      score,
      shift,
      shiftPath,
      similarity: jointRaw[i],
    });
  }

  ranked.sort((a, b) => a.score - b.score);
  return attachConfidence(ranked);
}
