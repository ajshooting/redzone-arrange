/**
 * Pure JavaScript port of the Improved v4.3 RED ZONE matcher (fast & modulation-resilient).
 *
 * Mirrors redzone_arrange/improved.py with high-throughput Pure JS optimizations:
 *   - Compact RZFP v1 uint8 binary fingerprint loader (489 KB, 52 tracks, arpOverlap metadata)
 *   - 2-for-1 real FFT/IFFT packing + Hermitian half-spectrum (N/2+1) Float32 correlation
 *   - Coarse-to-fine tempo search (3 anchor + 2 neighbor rates) & per-query audio FFT cache
 *   - Exact All-Lag Block-Viterbi DP over (~1.5-2.0s blocks x 12 semitones x all time lags L0)
 *   - Inverted-loop Stage 1b window voting (computes track FFT once across all windows, reusing Stage 1 tempo)
 *   - Cache-friendly frame-major 3-row rolling Stage 2 multi-shift + piecewise de-modulated DTW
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

// Reusable FFT & half-spectrum scratch buffers keyed by nFft to avoid GC churn inside hot loops.
const fftScratchCache = new Map();

function getFftScratch(nFft) {
  let s = fftScratchCache.get(nFft);
  if (s) return s;
  const nFreq = (nFft >> 1) + 1;
  s = {
    rowRe: new Float64Array(nFft),
    rowIm: new Float64Array(nFft),
    aRe: new Float64Array(nFreq),
    aIm: new Float64Array(nFreq),
    mRe: new Float64Array(nFreq),
    mIm: new Float64Array(nFreq),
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
 * Compute half-spectrum (bins 0..nFft/2) 1D FFT of all 12 real pitch rows [startFrame .. startFrame+len),
 * packing 2 real rows per complex FFT and storing compact Float32 arrays (4x less memory bandwidth).
 */
function fftPitchRowsHalf(chroma, totalFrames, nFft, startFrame = 0, len = totalFrames) {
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
 * Retrieve or compute cached half-spectrum full-audio or per-block audio FFTs.
 */
function getCachedAudioFft(audioFeat, nFft, nBlocks, isLong, cache) {
  const key = isLong ? nFft * 64 : nFft * 64 + nBlocks;
  let hit = cache.get(key);
  if (hit) return hit;

  const ta = audioFeat.frames;
  if (isLong) {
    hit = {
      all: fftPitchRowsHalf(audioFeat.allCorr, ta, nFft, 0, ta),
      mel: fftPitchRowsHalf(audioFeat.melodyCorr, ta, nFft, 0, ta),
      con: fftPitchRowsHalf(audioFeat.melodyContrast, ta, nFft, 0, ta),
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
        all: fftPitchRowsHalf(audioFeat.allCorr, ta, nFft, s0, bl),
        mel: fftPitchRowsHalf(audioFeat.melodyCorr, ta, nFft, s0, bl),
        con: fftPitchRowsHalf(audioFeat.melodyContrast, ta, nFft, s0, bl),
      };
    }
    hit = { edges, blocks };
  }
  cache.set(key, hit);
  return hit;
}

function computeTrackFullFft(st, nFft) {
  const tm = st.frames;
  return {
    all: fftPitchRowsHalf(st.weighted, tm, nFft, 0, tm),
    mel: fftPitchRowsHalf(st.melody, tm, nFft, 0, tm),
    con: fftPitchRowsHalf(st.contrast, tm, nFft, 0, tm),
  };
}

/**
 * Core exact half-spectrum block cross-correlation engine.
 * Exploits Hermitian conjugate symmetry (only computes bins 0..nFft/2 -> exact 2x inner-loop speedup)
 * and packs specAll + i * specMc into a SINGLE inverse FFT per (block, shift).
 */
function blockCorrFromFfts(longFft, shortBlocks, blens, nBlocks, nValid, nFft, midiShorter, cfg) {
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

  const totalSize = nBlocks * nShifts * nValid;
  const eAll = new Float32Array(totalSize);
  const eMc = new Float32Array(totalSize);
  const eJoint = new Float32Array(totalSize);

  const { aRe, aIm, mRe, mIm, zRe, zIm } = getFftScratch(nFft);
  const laRe = longFft.all.re;
  const laIm = longFft.all.im;
  const lmRe = longFft.mel.re;
  const lmIm = longFft.mel.im;
  const lcRe = longFft.con.re;
  const lcIm = longFft.con.im;

  for (let q = 0; q < nBlocks; q++) {
    const blk = shortBlocks[q];
    const s0 = blk.s0;
    const invB = 1.0 / Math.max(blens[q], 1);
    const saRe = blk.all.re;
    const saIm = blk.all.im;
    const smRe = blk.mel.re;
    const smIm = blk.mel.im;
    const scRe = blk.con.re;
    const scIm = blk.con.im;
    const qOff = q * nShifts * nValid;

    for (let si = 0; si < nShifts; si++) {
      const r = ((shifts[si] % 12) + 12) % 12;
      aRe.fill(0);
      aIm.fill(0);
      mRe.fill(0);
      mIm.fill(0);

      // Accumulate half-spectrum bins 0..half across all 12 pitch classes (exact 2x fewer ops).
      for (let p = 0; p < 12; p++) {
        const pLong = midiShorter ? p : (p - r + 12) % 12;
        const pShort = midiShorter ? (p - r + 12) % 12 : p;
        const lOff = pLong * nFreq;
        const sOff = pShort * nFreq;

        for (let k = 0; k <= half; k++) {
          const lk = lOff + k;
          const sk = sOff + k;

          const lrA = laRe[lk];
          const liA = laIm[lk];
          const srA = saRe[sk];
          const siA = saIm[sk];
          aRe[k] += lrA * srA + liA * siA;
          aIm[k] += liA * srA - lrA * siA;

          const lrM = lmRe[lk];
          const liM = lmIm[lk];
          const srM = smRe[sk];
          const siM = smIm[sk];

          const lrC = lcRe[lk];
          const liC = lcIm[lk];
          const srC = scRe[sk];
          const siC = scIm[sk];

          mRe[k] += wmN * (lrM * srM + liM * siM) + wcN * (lrC * srC + liC * siC);
          mIm[k] += wmN * (liM * srM - lrM * siM) + wcN * (liC * srC - lrC * siC);
        }
      }

      // Pack Z[k] = specAll[k] + i * specMc[k] using exact Hermitian symmetry:
      // spec[N-k] = conj(spec[k]) => Z[N-k] = (ar + mi) + i * (mr - ai).
      zRe[0] = aRe[0];
      zIm[0] = mRe[0];
      zRe[half] = aRe[half];
      zIm[half] = mRe[half];
      for (let k = 1; k < half; k++) {
        const ar = aRe[k];
        const ai = aIm[k];
        const mr = mRe[k];
        const mi = mIm[k];
        zRe[k] = ar - mi;
        zIm[k] = ai + mr;
        const kn = nFft - k;
        zRe[kn] = ar + mi;
        zIm[kn] = mr - ai;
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
        eJoint[dstOff + t] = (wAll * va + wMcRaw * vm) * invWSum;
      }
    }
  }

  return { eJoint, eMc, eAll, blens, nBlocks, nValid, midiShorter };
}

function blockCorrJointAndMc(audioFeat, st, nBlocks, cfg, audioFftCache, precomputedTrackLongFft = null) {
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
        all: fftPitchRowsHalf(st.weighted, tm, nFft, s0, bl),
        mel: fftPitchRowsHalf(st.melody, tm, nFft, s0, bl),
        con: fftPitchRowsHalf(st.contrast, tm, nFft, s0, bl),
      };
    }
  } else {
    longFft = precomputedTrackLongFft || computeTrackFullFft(st, nFft);
    shortBlocks = getCachedAudioFft(audioFeat, nFft, nBlocks, false, audioFftCache).blocks;
  }

  return blockCorrFromFfts(longFft, shortBlocks, blens, nBlocks, nValid, nFft, midiShorter, cfg);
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
function evalRateIntoBest(audioFeat, track, rate, cfg, useSegmentRobust, audioFftCache, maxBlocksOverride, state) {
  const st = getStretchedTrack(track, rate);
  const ta = audioFeat.frames;
  const tm = st.frames;
  const nBlocks = chooseBlockCount(Math.min(ta, tm), cfg, maxBlocksOverride);

  const { eJoint, eMc, eAll, blens, nValid, midiShorter } = blockCorrJointAndMc(
    audioFeat,
    st,
    nBlocks,
    cfg,
    audioFftCache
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
    if (maxA > state.bestAll) {
      state.bestAll = maxA;
      state.bestAllShift = shifts[si];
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
  maxBlocksOverride = null
) {
  const state = createAlignmentState();
  for (let ri = 0; ri < rates.length; ri++) {
    evalRateIntoBest(audioFeat, track, rates[ri], cfg, useSegmentRobust, audioFftCache, maxBlocksOverride, state);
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

/**
 * Fast inverted-loop Stage 1b window voting + peak-window excess pooling.
 * Reuses each track's Stage 1 tempo rate (and 1.00 anchor if different) and computes
 * each track's FFT ONCE across all windows (up to 8x fewer track FFTs, zero extra persistent RAM).
 */
function windowVoteAndPeak(audioFeat, tracks, cfg, penJoint, penMc, stage1Details) {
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

  const nWin = windows.length;
  const nTracks = tracks.length;
  const winCaches = Array.from({ length: nWin }, () => new Map());
  // simMatrix[w * nTracks + i]: best calibrated window similarity for track i on window w
  const simMatrix = new Float64Array(nWin * nTracks);
  simMatrix.fill(-1e9);

  // Inverted outer loop: track -> rate -> windows (computes track FFT ONCE for all windows!)
  for (let i = 0; i < nTracks; i++) {
    const tr = tracks[i];
    const baseRate = stage1Details && stage1Details[i] ? stage1Details[i].bestRate : 1.0;
    const rateList = Math.abs(baseRate - 1.0) > 0.01 ? [baseRate, 1.0] : [1.0];

    for (let ri = 0; ri < rateList.length; ri++) {
      const st = getStretchedTrack(tr, rateList[ri]);
      const tm = st.frames;
      const trackLongCache = new Map(); // nFft -> full half-spectrum FFT of st

      for (let w = 0; w < nWin; w++) {
        const wf = windows[w];
        const ta = wf.frames;
        const nBlocks = chooseBlockCount(Math.min(ta, tm), cfg, 3);

        let preLongFft = null;
        if (tm > ta) {
          const nFft = nextPow2(tm);
          preLongFft = trackLongCache.get(nFft);
          if (!preLongFft) {
            preLongFft = computeTrackFullFft(st, nFft);
            trackLongCache.set(nFft, preLongFft);
          }
        }

        const { eJoint, eMc, nValid } = blockCorrJointAndMc(
          wf,
          st,
          nBlocks,
          cfg,
          winCaches[w],
          preLongFft
        );
        const vj = viterbiAllLags(eJoint, nBlocks, cfg.shifts, nValid, cfg.modulationPenalty, false, 0.0, false);
        const vmc = viterbiAllLags(eMc, nBlocks, cfg.shifts, nValid, cfg.modulationPenalty, false, 0.0, false);
        const sim = 0.65 * (vj.score - penJoint[i]) + 0.35 * (vmc.score - penMc[i]);
        const cell = w * nTracks + i;
        if (sim > simMatrix[cell]) simMatrix[cell] = sim;
      }
    }
  }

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
 * Transpose pitch-major chroma [12 * frames] into contiguous frame-major [frames * 12],
 * optionally pre-applying a circular pitch shift `r` (eliminating modulo & stride misses in DTW).
 */
function toFrameMajor(chroma, frames, shiftMod12 = 0) {
  const out = new Float32Array(frames * 12);
  if (shiftMod12 === 0) {
    for (let p = 0; p < 12; p++) {
      const pOff = p * frames;
      for (let t = 0; t < frames; t++) out[t * 12 + p] = chroma[pOff + t];
    }
  } else {
    for (let p = 0; p < 12; p++) {
      const mp = (p - shiftMod12 + 12) % 12;
      const pOff = mp * frames;
      for (let t = 0; t < frames; t++) out[t * 12 + p] = chroma[pOff + t];
    }
  }
  return out;
}

/**
 * Exact cosine subsequence DTW with step sizes {[1,1], [1,2], [2,1]} and additive weights [0, 0.1, 0.1].
 * Uses frame-major unrolled 12-dim dot products + 3 rolling DP rows (O(M) memory, ~3-4x faster, bit-exact).
 */
export function subseqDtwScore(audioCh, ta, midiCh, tm, shift) {
  const r = ((shift % 12) + 12) % 12;
  const audioShorter = ta <= tm;
  const N = audioShorter ? ta : tm;
  const M = audioShorter ? tm : ta;
  if (N < 4 || M < 4) return Infinity;

  const aFM = toFrameMajor(audioCh, ta, 0);
  const mFM = toFrameMajor(midiCh, tm, r);
  const xFM = audioShorter ? aFM : mFM;
  const yFM = audioShorter ? mFM : aFM;

  const INF = 1e18;
  let dPrev2 = new Float64Array(M);
  let dPrev1 = new Float64Array(M);
  let dCurr = new Float64Array(M);
  let sPrev2 = new Int32Array(M);
  let sPrev1 = new Int32Array(M);
  let sCurr = new Int32Array(M);

  // Row 0: free subsequence start along j = 0..M-1
  const x0 = xFM[0], x1 = xFM[1], x2 = xFM[2], x3 = xFM[3], x4 = xFM[4], x5 = xFM[5];
  const x6 = xFM[6], x7 = xFM[7], x8 = xFM[8], x9 = xFM[9], x10 = xFM[10], x11 = xFM[11];
  for (let j = 0; j < M; j++) {
    const yo = j * 12;
    const dot =
      x0 * yFM[yo] + x1 * yFM[yo + 1] + x2 * yFM[yo + 2] + x3 * yFM[yo + 3] +
      x4 * yFM[yo + 4] + x5 * yFM[yo + 5] + x6 * yFM[yo + 6] + x7 * yFM[yo + 7] +
      x8 * yFM[yo + 8] + x9 * yFM[yo + 9] + x10 * yFM[yo + 10] + x11 * yFM[yo + 11];
    let c = 1.0 - dot;
    if (c < 0.0) c = 0.0;
    else if (c > 2.0) c = 2.0;
    dPrev1[j] = c;
    sPrev1[j] = 1;
  }

  for (let i = 1; i < N; i++) {
    const xo = i * 12;
    const a0 = xFM[xo], a1 = xFM[xo + 1], a2 = xFM[xo + 2], a3 = xFM[xo + 3];
    const a4 = xFM[xo + 4], a5 = xFM[xo + 5], a6 = xFM[xo + 6], a7 = xFM[xo + 7];
    const a8 = xFM[xo + 8], a9 = xFM[xo + 9], a10 = xFM[xo + 10], a11 = xFM[xo + 11];
    const hasPrev2 = i >= 2;

    for (let j = 0; j < M; j++) {
      const yo = j * 12;
      const dot =
        a0 * yFM[yo] + a1 * yFM[yo + 1] + a2 * yFM[yo + 2] + a3 * yFM[yo + 3] +
        a4 * yFM[yo + 4] + a5 * yFM[yo + 5] + a6 * yFM[yo + 6] + a7 * yFM[yo + 7] +
        a8 * yFM[yo + 8] + a9 * yFM[yo + 9] + a10 * yFM[yo + 10] + a11 * yFM[yo + 11];
      let c = 1.0 - dot;
      if (c < 0.0) c = 0.0;
      else if (c > 2.0) c = 2.0;

      let bestPrev = INF;
      let bestSteps = 1;

      if (j >= 1) {
        const cand = dPrev1[j - 1] + c;
        if (cand < bestPrev) {
          bestPrev = cand;
          bestSteps = sPrev1[j - 1] + 1;
        }
      }
      if (j >= 2) {
        const cand = dPrev1[j - 2] + c + 0.1;
        if (cand < bestPrev) {
          bestPrev = cand;
          bestSteps = sPrev1[j - 2] + 1;
        }
      }
      if (hasPrev2 && j >= 1) {
        const cand = dPrev2[j - 1] + c + 0.1;
        if (cand < bestPrev) {
          bestPrev = cand;
          bestSteps = sPrev2[j - 1] + 1;
        }
      }

      dCurr[j] = bestPrev;
      sCurr[j] = bestSteps;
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
 * Full Improved v4.3 two-stage modulation-aware matching with optional progress callback:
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
        evalRateIntoBest(audioFeat, tracks[i], cfg.anchorRates[ri], cfg, true, audioFftCache, null, st);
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
          evalRateIntoBest(audioFeat, tracks[idx], rounded, cfg, true, audioFftCache, null, st);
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
      const res = jointCorrDetails(audioFeat, tracks[i], cfg, cfg.rates, true, audioFftCache, null);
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

  // Stage 2: Targeted multi-shift + de-modulated 2-cue rolling DTW on top-K shortlist
  const dtwMap = new Map();
  const dtwConMap = new Map();
  const dtwShiftMap = new Map();
  const allowedSet = new Set(cfg.shifts);

  if (shortlist.length > 0 && (cfg.fuseWDtw > 0 || cfg.fuseWDtwContrast > 0)) {
    if (notify) notify("上位候補を詳細DTW検証中…", 82);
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
