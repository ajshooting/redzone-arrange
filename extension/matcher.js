/**
 * Pure JavaScript port of the Improved v4 RED ZONE matcher (modulation-resilient).
 *
 * Mirrors redzone_arrange/improved.py with zero changes to RZFP v1 binary size:
 *   - Compact RZFP v1 uint8 binary fingerprint loader (488 KB, 52 tracks)
 *   - 2-for-1 real FFT/IFFT packing + frequency-domain cue fusion + per-query audio FFT cache
 *   - Exact All-Lag Block-Viterbi DP over (~1.5s blocks x 12 semitones x all time lags L0)
 *     for both joint 3-cue and melody+contrast cues + top-(K-1)-of-K burst robustness
 *   - Modulation-aware confidence-weighted multi-window RRF + peak-window excess pooling
 *   - Stage 2 Top-K multi-shift + piecewise de-modulated 2-cue subsequence DTW
 *   - Upper-tail-only (+3.0) MAD robust Z-score fusion + UI confidence & shift-path output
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
  modulationPenalty: 0.10,
  modulationDisplayMinGain: 0.05,
  modulationDisplayMinEmit: 0.35,
  viterbiBlockFrames: 32,
  viterbiMinBlocks: 3,
  viterbiMaxBlocks: 8,
  hubnessArpWeight: 0.80,
  hubnessLengthWeight: 0.02,
  shifts: ALL_SHIFTS,
  rates: [0.88, 0.92, 0.96, 1.0, 1.04, 1.08, 1.12],
  partialRates: [0.94, 1.0, 1.06],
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

// Reusable FFT scratch buffers keyed by nFft to avoid GC churn inside hot loops.
const fftScratchCache = new Map();

function getFftScratch(nFft) {
  let s = fftScratchCache.get(nFft);
  if (s) return s;
  s = {
    rowRe: new Float64Array(nFft),
    rowIm: new Float64Array(nFft),
    zRe: new Float64Array(nFft),
    zIm: new Float64Array(nFft),
  };
  fftScratchCache.set(nFft, s);
  return s;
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
 * Parse RZFP v1 binary fingerprint ArrayBuffer into in-memory Float32 tracks.
 * @param {ArrayBuffer} buffer
 */
export function parseFingerprints(buffer) {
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
  const payloadStart = 12 + headerLen;
  const inv255 = 1.0 / 255.0;

  const tracks = header.tracks.map((meta) => {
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
      name: meta.name,
      filename: meta.filename,
      frames,
      arpOverlap: typeof meta.arpOverlap === "number" ? meta.arpOverlap : 0.0,
      weighted: normalizeFramewise(weighted, frames),
      melody: normalizeFramewise(melody, frames),
      contrast: normalizeFramewise(contrast, frames),
      stretchCache: new Map(),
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
  };
  track.stretchCache.set(key, cached);
  return cached;
}

/**
 * Compute 1D FFT of all 12 real pitch rows [startFrame .. startFrame+len) padded to nFft,
 * packing 2 real rows per complex FFT (exact 2x speedup, zero approximation).
 */
function fftPitchRowsSlice(chroma, totalFrames, nFft, startFrame = 0, len = totalFrames) {
  const re = new Float64Array(12 * nFft);
  const im = new Float64Array(12 * nFft);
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

    const dst0 = p0 * nFft;
    const dst1 = p1 * nFft;
    for (let k = 0; k < nFft; k++) {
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
 * Retrieve or compute cached full-audio or per-block audio FFTs for a given (nFft, nBlocks).
 * Eliminates ~98% of redundant audio FFTs across the 52 tracks x 7 rates.
 */
function getCachedAudioFft(audioFeat, nFft, nBlocks, isLong, cache) {
  const key = isLong ? nFft * 64 : nFft * 64 + nBlocks;
  let hit = cache.get(key);
  if (hit) return hit;

  const ta = audioFeat.frames;
  if (isLong) {
    hit = {
      all: fftPitchRowsSlice(audioFeat.allCorr, ta, nFft, 0, ta),
      mel: fftPitchRowsSlice(audioFeat.melodyCorr, ta, nFft, 0, ta),
      con: fftPitchRowsSlice(audioFeat.melodyContrast, ta, nFft, 0, ta),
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
        all: fftPitchRowsSlice(audioFeat.allCorr, ta, nFft, s0, bl),
        mel: fftPitchRowsSlice(audioFeat.melodyCorr, ta, nFft, s0, bl),
        con: fftPitchRowsSlice(audioFeat.melodyContrast, ta, nFft, s0, bl),
      };
    }
    hit = { edges, blocks };
  }
  cache.set(key, hit);
  return hit;
}

/**
 * Compute exact per-block emission tensors E_joint, E_mc, E_all across ALL global lags L0
 * using 2-for-1 complex IFFT packing (Z = specAll + i * specMc -> 1 IFFT per block x shift).
 *
 * Layout: Float32Array indexed as ((q * nShifts + si) * nValid + lag).
 */
function blockCorrJointAndMc(audioFeat, st, nBlocks, cfg, audioFftCache) {
  const ta = audioFeat.frames;
  const tm = st.frames;
  const shortLen = Math.min(ta, tm);
  const longLen = Math.max(ta, tm);
  const midiShorter = tm <= ta;
  const shifts = cfg.shifts;
  const nShifts = shifts.length;

  if (shortLen < 4 || nShifts === 0) {
    const z = new Float32Array(Math.max(nShifts, 1));
    return {
      eJoint: z,
      eMc: z,
      eAll: z,
      blens: Int32Array.from([Math.max(shortLen, 1)]),
      nBlocks: 1,
      nValid: 1,
      midiShorter,
    };
  }

  const nValid = longLen - shortLen + 1;
  const nFft = nextPow2(longLen);
  const edges = makeBlockEdges(shortLen, nBlocks);
  const blens = new Int32Array(nBlocks);
  for (let q = 0; q < nBlocks; q++) blens[q] = edges[q + 1] - edges[q];

  let longFft;
  let shortBlocks;
  if (midiShorter) {
    longFft = getCachedAudioFft(audioFeat, nFft, nBlocks, true, audioFftCache);
    shortBlocks = new Array(nBlocks);
    for (let q = 0; q < nBlocks; q++) {
      const s0 = edges[q];
      const bl = blens[q];
      shortBlocks[q] = {
        s0,
        bl,
        all: fftPitchRowsSlice(st.weighted, tm, nFft, s0, bl),
        mel: fftPitchRowsSlice(st.melody, tm, nFft, s0, bl),
        con: fftPitchRowsSlice(st.contrast, tm, nFft, s0, bl),
      };
    }
  } else {
    longFft = {
      all: fftPitchRowsSlice(st.weighted, tm, nFft, 0, tm),
      mel: fftPitchRowsSlice(st.melody, tm, nFft, 0, tm),
      con: fftPitchRowsSlice(st.contrast, tm, nFft, 0, tm),
    };
    shortBlocks = getCachedAudioFft(audioFeat, nFft, nBlocks, false, audioFftCache).blocks;
  }

  const wMcRaw = cfg.wMel + cfg.wContrast;
  const wMcDenom = Math.max(wMcRaw, 1e-8);
  const wmN = cfg.wMel / wMcDenom;
  const wcN = cfg.wContrast / wMcDenom;
  const wSum = Math.max(cfg.wAll + wMcRaw, 1e-8);
  const invWSum = 1.0 / wSum;

  const totalSize = nBlocks * nShifts * nValid;
  const eAll = new Float32Array(totalSize);
  const eMc = new Float32Array(totalSize);
  const eJoint = new Float32Array(totalSize);

  const { zRe, zIm } = getFftScratch(nFft);
  const laRe = longFft.all.re;
  const laIm = longFft.all.im;
  const lmRe = longFft.mel.re;
  const lmIm = longFft.mel.im;
  const lcRe = longFft.con.re;
  const lcIm = longFft.con.im;

  for (let q = 0; q < nBlocks; q++) {
    const blk = shortBlocks[q];
    const s0 = blk.s0;
    const invB = 1.0 / Math.max(blk.bl, 1);
    const saRe = blk.all.re;
    const saIm = blk.all.im;
    const smRe = blk.mel.re;
    const smIm = blk.mel.im;
    const scRe = blk.con.re;
    const scIm = blk.con.im;
    const qOff = q * nShifts * nValid;

    for (let si = 0; si < nShifts; si++) {
      const r = ((shifts[si] % 12) + 12) % 12;
      zRe.fill(0);
      zIm.fill(0);

      // Accumulate Z[k] = specAll[k] + i * specMc[k] directly across 12 pitch classes.
      for (let p = 0; p < 12; p++) {
        const pLong = midiShorter ? p : (p - r + 12) % 12;
        const pShort = midiShorter ? (p - r + 12) % 12 : p;
        const lOff = pLong * nFft;
        const sOff = pShort * nFft;

        for (let k = 0; k < nFft; k++) {
          const lk = lOff + k;
          const sk = sOff + k;

          const lrA = laRe[lk];
          const liA = laIm[lk];
          const srA = saRe[sk];
          const siA = saIm[sk];
          const allRe = lrA * srA + liA * siA;
          const allIm = liA * srA - lrA * siA;

          const lrM = lmRe[lk];
          const liM = lmIm[lk];
          const srM = smRe[sk];
          const siM = smIm[sk];

          const lrC = lcRe[lk];
          const liC = lcIm[lk];
          const srC = scRe[sk];
          const siC = scIm[sk];

          const mcRe = wmN * (lrM * srM + liM * siM) + wcN * (lrC * srC + liC * siC);
          const mcIm = wmN * (liM * srM - lrM * siM) + wcN * (liC * srC - lrC * siC);

          zRe[k] += allRe - mcIm;
          zIm[k] += allIm + mcRe;
        }
      }

      // Single IFFT yields exact E_all in zRe and exact E_mc in zIm!
      fftRadix2(zRe, zIm, true);
      const dstOff = qOff + si * nValid;
      for (let t = 0; t < nValid; t++) {
        let va = zRe[s0 + t] * invB;
        if (va > 1.0) va = 1.0;
        else if (va < -1.0) va = -1.0;

        let vm = zIm[s0 + t] * invB;
        if (vm > 1.0) vm = 1.0;
        else if (vm < -1.0) vm = -1.0;

        eAll[dstOff + t] = va;
        eMc[dstOff + t] = vm;
        eJoint[dstOff + t] = (cfg.wAll * va + wMcRaw * vm) * invWSum;
      }
    }
  }

  return { eJoint, eMc, eAll, blens, nBlocks, nValid, midiShorter };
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
  minDisplayGain = 0.05,
  minDisplayEmit = 0.35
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

  let dp = new Float64Array(strideQ);
  let nextDp = new Float64Array(strideQ);
  for (let i = 0; i < strideQ; i++) dp[i] = E[i];

  const back = backtrack ? new Int8Array(nBlocks * strideQ) : null;
  if (back) {
    for (let si = 0; si < nShifts; si++) {
      const off = si * nValid;
      for (let lag = 0; lag < nValid; lag++) back[off + lag] = si;
    }
  }

  const bestPrevVal = new Float64Array(nValid);
  const bestPrevIdx = new Int8Array(nValid);

  for (let q = 1; q < nBlocks; q++) {
    // 1. Best previous shift per lag
    for (let lag = 0; lag < nValid; lag++) {
      let bv = dp[lag];
      let bi = 0;
      for (let si = 1; si < nShifts; si++) {
        const v = dp[si * nValid + lag];
        if (v > bv) {
          bv = v;
          bi = si;
        }
      }
      bestPrevVal[lag] = bv - penalty;
      bestPrevIdx[lag] = bi;
    }

    // 2. DP update (stay vs jump)
    const qOff = q * strideQ;
    for (let si = 0; si < nShifts; si++) {
      const sOff = si * nValid;
      const eOff = qOff + sOff;
      for (let lag = 0; lag < nValid; lag++) {
        const stayVal = dp[sOff + lag];
        const jumpVal = bestPrevVal[lag];
        if (stayVal >= jumpVal) {
          nextDp[sOff + lag] = E[eOff + lag] + stayVal;
          if (back) back[eOff + lag] = si;
        } else {
          nextDp[sOff + lag] = E[eOff + lag] + jumpVal;
          if (back) back[eOff + lag] = bestPrevIdx[lag];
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

  // Backtrack along winning lag only: O(nBlocks)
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

  // Compare Viterbi path against best constant-shift mean at the same winning lag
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
 * Shared-FFT All-Lag Block-Viterbi alignment returning joint, mel+con, all-chroma, and shift path.
 */
function jointCorrDetails(
  audioFeat,
  track,
  cfg,
  rates,
  useSegmentRobust,
  audioFftCache,
  maxBlocksOverride = null
) {
  let bestJoint = -1e9;
  let bestJointShift = 0;
  let bestJointPath = [0];
  let bestConfirmedPath = [0];
  let bestModGain = 0.0;
  let bestMidiShorter = true;
  let bestFixedLag = 0;
  let bestFixedRateObj = null;

  let bestMc = -1e9;
  let bestMcShift = 0;

  let bestAll = -1e9;
  let bestAllShift = 0;

  const ta = audioFeat.frames;
  const shifts = cfg.shifts;
  const nShifts = shifts.length;

  for (let ri = 0; ri < rates.length; ri++) {
    const st = getStretchedTrack(track, rates[ri]);
    const tm = st.frames;
    const nBlocks = chooseBlockCount(Math.min(ta, tm), cfg, maxBlocksOverride);

    const { eJoint, eMc, eAll, blens, nValid, midiShorter } = blockCorrJointAndMc(
      audioFeat,
      st,
      nBlocks,
      cfg,
      audioFftCache
    );

    // 1. All-Lag Block-Viterbi on joint cues
    const vj = viterbiAllLags(
      eJoint,
      nBlocks,
      shifts,
      nValid,
      cfg.modulationPenalty,
      useSegmentRobust && nBlocks >= 3,
      cfg.segmentRobustWeight,
      true,
      cfg.modulationDisplayMinGain ?? 0.05,
      cfg.modulationDisplayMinEmit ?? 0.35
    );
    if (vj.score > bestJoint) {
      bestJoint = vj.score;
      bestJointShift = vj.dominantShift;
      bestJointPath = vj.pathShifts;
      bestConfirmedPath = vj.confirmedPath;
      bestModGain = vj.modGain;
      bestMidiShorter = midiShorter;
      bestFixedLag = vj.bestLag;
      if (nBlocks === 1) bestFixedRateObj = st;
    }

    // 2. All-Lag Block-Viterbi on melody+contrast cues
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
    if (vmc.score > bestMc) {
      bestMc = vmc.score;
      bestMcShift = vmc.dominantShift;
    }

    // 3. Fixed-shift all-chroma peak (weighted mean across blocks = exact full-clip corr)
    let totalB = 0;
    for (let q = 0; q < nBlocks; q++) totalB += blens[q];
    const invTotalB = 1.0 / Math.max(totalB, 1);
    const strideQ = nShifts * nValid;

    for (let si = 0; si < nShifts; si++) {
      const sOff = si * nValid;
      let maxA = -1e9;
      for (let lag = 0; lag < nValid; lag++) {
        let acc = 0.0;
        for (let q = 0; q < nBlocks; q++) {
          acc += blens[q] * eAll[q * strideQ + sOff + lag];
        }
        const v = acc * invTotalB;
        if (v > maxA) maxA = v;
      }
      if (maxA > bestAll) {
        bestAll = maxA;
        bestAllShift = shifts[si];
      }
    }
  }

  let finalJoint = bestJoint;
  if (
    !cfg.enableModulation &&
    useSegmentRobust &&
    bestFixedRateObj &&
    cfg.segmentRobustWeight > 0.0
  ) {
    const segScore = segmentRobustScore(
      audioFeat,
      bestFixedRateObj,
      bestJointShift,
      bestFixedLag,
      bestMidiShorter,
      cfg
    );
    const ws = cfg.segmentRobustWeight;
    finalJoint = (1.0 - ws) * bestJoint + ws * segScore;
  }

  return {
    jointScore: finalJoint,
    jointShift: bestJointShift,
    melConScore: bestMc,
    melConShift: bestMcShift,
    allShift: bestAllShift,
    modulationShifts: bestJointPath,
    confirmedShiftPath: bestConfirmedPath,
    modulationGain: bestModGain,
    midiShorter: bestMidiShorter,
  };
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
 * Trims extreme arpeggio-overlapping melodies (e.g. HINA/CHINESETEA/NATSU/KAGIYAMA) and 2x-length
 * templates (24s PETAN/RED ZONE SHRINE) without adding any bonus to low-overlap tracks.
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

function windowVoteAndPeak(audioFeat, tracks, cfg, penJoint, penMc) {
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

  const nTracks = tracks.length;
  const votes = new Float64Array(nTracks);
  const fallbackVotes = new Float64Array(nTracks);
  const peakExcess = new Float64Array(nTracks);
  let totalConf = 0.0;

  for (const wf of windows) {
    const winFftCache = new Map();
    const scored = [];
    for (let i = 0; i < nTracks; i++) {
      const res = jointCorrDetails(wf, tracks[i], cfg, cfg.windowRates, false, winFftCache, 3);
      const sim = 0.65 * (res.jointScore - penJoint[i]) + 0.35 * (res.melConScore - penMc[i]);
      scored.push([i, sim]);
    }
    scored.sort((a, b) => b[1] - a[1]);

    const sims = scored.map((x) => x[1]);
    const mid = sims.length >> 1;
    const medSim = (sims.length & 1) === 1 ? sims[mid] : 0.5 * (sims[mid - 1] + sims[mid]);

    const conf = Math.pow(Math.max(scored[0][1] - medSim, 0.0), 2);
    totalConf += conf;

    for (let rk = 0; rk < scored.length; rk++) {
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
    const invW = 1.0 / Math.max(windows.length, 1);
    for (let i = 0; i < nTracks; i++) votes[i] = fallbackVotes[i] * invW;
  }
  return { votes, peakExcess };
}

/**
 * Exact cosine subsequence DTW with step sizes {[1,1], [1,2], [2,1]} and additive weights [0, 0.1, 0.1].
 * Tracks path length directly during DP so we get normalized distance without backtracking overhead.
 */
export function subseqDtwScore(audioCh, ta, midiCh, tm, shift) {
  const r = ((shift % 12) + 12) % 12;
  const audioShorter = ta <= tm;
  const N = audioShorter ? ta : tm;
  const M = audioShorter ? tm : ta;
  if (N < 4 || M < 4) return Infinity;

  // Build cosine cost matrix C[i * M + j] = 1 - dot(x[:, i], y[:, j])
  const cost = new Float32Array(N * M);
  for (let i = 0; i < N; i++) {
    const rowOff = i * M;
    for (let j = 0; j < M; j++) {
      let dot = 0.0;
      const at = audioShorter ? i : j;
      const mt = audioShorter ? j : i;
      for (let p = 0; p < 12; p++) {
        const mp = (p - r + 12) % 12;
        dot += audioCh[p * ta + at] * midiCh[mp * tm + mt];
      }
      let c = 1.0 - dot;
      if (c < 0.0) c = 0.0;
      else if (c > 2.0) c = 2.0;
      cost[rowOff + j] = c;
    }
  }

  // Subsequence DTW DP: free start on row 0, step sizes (1,1), (1,2), (2,1) with add [0, 0.1, 0.1]
  const INF = 1e18;
  const D = new Float64Array(N * M);
  const steps = new Int32Array(N * M);
  D.fill(INF);

  for (let j = 0; j < M; j++) {
    D[j] = cost[j];
    steps[j] = 1;
  }

  for (let i = 1; i < N; i++) {
    const rowOff = i * M;
    const prev1 = (i - 1) * M;
    const prev2 = i >= 2 ? (i - 2) * M : -1;

    for (let j = 0; j < M; j++) {
      let bestPrev = INF;
      let bestSteps = 1;
      const c = cost[rowOff + j];

      // (1, 1): weight_add = 0.0
      if (j >= 1) {
        const cand = D[prev1 + j - 1] + c;
        if (cand < bestPrev) {
          bestPrev = cand;
          bestSteps = steps[prev1 + j - 1] + 1;
        }
      }
      // (1, 2): weight_add = 0.1
      if (j >= 2) {
        const cand = D[prev1 + j - 2] + c + 0.1;
        if (cand < bestPrev) {
          bestPrev = cand;
          bestSteps = steps[prev1 + j - 2] + 1;
        }
      }
      // (2, 1): weight_add = 0.1
      if (prev2 >= 0 && j >= 1) {
        const cand = D[prev2 + j - 1] + c + 0.1;
        if (cand < bestPrev) {
          bestPrev = cand;
          bestSteps = steps[prev2 + j - 1] + 1;
        }
      }

      D[rowOff + j] = bestPrev;
      steps[rowOff + j] = bestSteps;
    }
  }

  const lastRow = (N - 1) * M;
  let minVal = INF;
  let minIdx = -1;
  for (let j = 0; j < M; j++) {
    if (D[lastRow + j] < minVal) {
      minVal = D[lastRow + j];
      minIdx = j;
    }
  }
  if (minIdx < 0 || !Number.isFinite(minVal) || minVal >= INF * 0.5) return Infinity;
  return minVal / Math.max(steps[lastRow + minIdx], 1);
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
 * Uses 3 tempo rates + up to 4 Viterbi blocks (2-for-1 FFT packed + audio FFT cached).
 */
export function matchPartial(audioFeat, db, cfg = DEFAULT_CONFIG) {
  const tracks = db.tracks;
  const n = tracks.length;
  const { penJoint, penMc } = computeHubnessPenalties(tracks, cfg);
  const jointRaw = new Float64Array(n);
  const mcRaw = new Float64Array(n);
  const details = new Array(n);
  const audioFftCache = new Map();

  for (let i = 0; i < n; i++) {
    const res = jointCorrDetails(
      audioFeat,
      tracks[i],
      cfg,
      cfg.partialRates,
      true,
      audioFftCache,
      4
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
      shift,
      shiftPath,
      similarity: jointRaw[i],
    });
  }
  ranked.sort((a, b) => a.score - b.score);
  return attachConfidence(ranked);
}

/**
 * Full Improved v4 two-stage modulation-aware matching:
 * Stage 1 All-Lag Block-Viterbi + Stage 1b window/peak + Stage 2 multi-shift & de-modulated DTW.
 */
export function matchFinal(audioFeat, db, cfg = DEFAULT_CONFIG) {
  const tracks = db.tracks;
  const n = tracks.length;
  if (n === 0) return [];

  // Stage 1: Full-rate grid All-Lag Block-Viterbi joint + mel+con alignment
  const { penJoint, penMc } = computeHubnessPenalties(tracks, cfg);
  const jointRaw = new Float64Array(n);
  const mcRaw = new Float64Array(n);
  const details = new Array(n);
  const audioFftCache = new Map();

  for (let i = 0; i < n; i++) {
    const res = jointCorrDetails(audioFeat, tracks[i], cfg, cfg.rates, true, audioFftCache);
    details[i] = res;
    jointRaw[i] = res.jointScore - penJoint[i];
    mcRaw[i] = res.melConScore - penMc[i];
  }

  // Stage 1b: Multi-window RRF + peak-window excess (skipped cleanly if clip <= 1 window)
  const useMultiWin =
    audioFeat.frames >= Math.floor(Math.max(16, Math.round(cfg.windowSec * POOLED_FPS)) * 1.25) &&
    (cfg.fuseWWindow > 0 || cfg.fuseWPeakWindow > 0);

  let zWin;
  let zPeak;
  if (useMultiWin) {
    const { votes, peakExcess } = windowVoteAndPeak(audioFeat, tracks, cfg, penJoint, penMc);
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

  // Stage 2: Targeted multi-shift + de-modulated 2-cue DTW on top-K shortlist
  const dtwMap = new Map();
  const dtwConMap = new Map();
  const dtwShiftMap = new Map();
  const allowedSet = new Set(cfg.shifts);

  if (shortlist.length > 0 && (cfg.fuseWDtw > 0 || cfg.fuseWDtwContrast > 0)) {
    const dtwVals = [];
    const dtwConVals = [];

    for (const idx of shortlist) {
      const tr = tracks[idx];
      const res = details[idx];
      const localShifts = collectStage2Shifts(res, cfg.stage2ShiftRadius, allowedSet);

      let bestDtw = Infinity;
      let bestConDtw = Infinity;
      let bestSh = res.jointShift;

      for (const sh of localShifts) {
        if (cfg.fuseWDtw > 0) {
          const sc = subseqDtwScore(audioFeat.dtwChroma, audioFeat.frames, tr.weighted, tr.frames, sh);
          if (sc < bestDtw) {
            bestDtw = sc;
            bestSh = sh;
          }
        }
        if (cfg.fuseWDtwContrast > 0) {
          const scC = subseqDtwScore(
            audioFeat.melodyContrast,
            audioFeat.frames,
            tr.contrast,
            tr.frames,
            sh
          );
          if (scC < bestConDtw) {
            bestConDtw = scC;
            if (cfg.fuseWDtw <= 0) bestSh = sh;
          }
        }
      }

      // Piecewise de-modulated DTW when Viterbi detected mid-clip modulation
      const path = res.modulationShifts;
      const compressed = compressShiftPath(path);
      if (cfg.enableModulation && compressed.length > 1) {
        const dtwModReg = 0.015 * (compressed.length - 1);
        if (res.midiShorter) {
          if (cfg.fuseWDtw > 0) {
            const mDtwMod = applyPiecewiseShift(tr.weighted, tr.frames, path, false);
            const scM = subseqDtwScore(audioFeat.dtwChroma, audioFeat.frames, mDtwMod, tr.frames, 0) + dtwModReg;
            if (scM < bestDtw) {
              bestDtw = scM;
              bestSh = res.jointShift;
            }
          }
          if (cfg.fuseWDtwContrast > 0) {
            const mConMod = applyPiecewiseShift(tr.contrast, tr.frames, path, false);
            const scCm = subseqDtwScore(audioFeat.melodyContrast, audioFeat.frames, mConMod, tr.frames, 0) + dtwModReg;
            if (scCm < bestConDtw) bestConDtw = scCm;
          }
        } else {
          if (cfg.fuseWDtw > 0) {
            const aDtwDemod = applyPiecewiseShift(audioFeat.dtwChroma, audioFeat.frames, path, true);
            const scM = subseqDtwScore(aDtwDemod, audioFeat.frames, tr.weighted, tr.frames, 0) + dtwModReg;
            if (scM < bestDtw) {
              bestDtw = scM;
              bestSh = res.jointShift;
            }
          }
          if (cfg.fuseWDtwContrast > 0) {
            const aConDemod = applyPiecewiseShift(audioFeat.melodyContrast, audioFeat.frames, path, true);
            const scCm = subseqDtwScore(aConDemod, audioFeat.frames, tr.contrast, tr.frames, 0) + dtwModReg;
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
