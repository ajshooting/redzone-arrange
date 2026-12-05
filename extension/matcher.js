/**
 * Pure JavaScript port of the Improved v3 RED ZONE matcher.
 *
 * Mirrors redzone_arrange/improved.py:
 *   - Compact RZFP v1 uint8 binary fingerprint loader
 *   - Shared 1D-FFT exact valid cross-correlation across all 12 semitones (-6..+5)
 *   - Joint 3-cue + mel+con parallel alignment + 4-quarter segment-robust verification
 *   - Confidence-weighted multi-window RRF + peak-window excess pooling
 *   - Stage 2 Top-K multi-shift 2-cue subsequence DTW (weighted_corr + melody_contrast)
 *   - Upper-tail-only (+3.0) MAD robust Z-score fusion + UI confidence estimation
 */

import { POOLED_FPS, fftRadix2, nextPow2, normalizeFramewise } from "./dsp.js";

export const ALL_SHIFTS = [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5];

export const DEFAULT_CONFIG = Object.freeze({
  wAll: 0.35,
  wMel: 0.30,
  wContrast: 0.35,
  segmentRobustWeight: 0.35,
  nSegments: 4,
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
  fuseWJoint: 0.25,
  fuseWMelCon: 0.15,
  fuseWWindow: 0.15,
  fuseWPeakWindow: 0.15,
  fuseWDtw: 0.18,
  fuseWDtwContrast: 0.12,
  outsideStage2Penalty: 1.5,
});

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
 * Compute 1D FFT of all 12 pitch rows padded to nFft.
 * Returns { re: Float64Array[12 * nFft], im: Float64Array[12 * nFft] }.
 */
function fftPitchRows(chroma, frames, nFft) {
  const re = new Float64Array(12 * nFft);
  const im = new Float64Array(12 * nFft);
  const rowRe = new Float64Array(nFft);
  const rowIm = new Float64Array(nFft);

  for (let p = 0; p < 12; p++) {
    rowRe.fill(0);
    rowIm.fill(0);
    const srcOff = p * frames;
    for (let t = 0; t < frames; t++) rowRe[t] = chroma[srcOff + t];
    fftRadix2(rowRe, rowIm, false);
    const dstOff = p * nFft;
    re.set(rowRe, dstOff);
    im.set(rowIm, dstOff);
  }
  return { re, im };
}

/**
 * Compute exact valid cross-correlation curves for all requested pitch shifts via shared 1D FFT.
 * Matches Python `corr_curves_2d_all_shifts`.
 */
function corrCurvesAllShifts(audioCh, ta, midiCh, tm, shifts) {
  const shortLen = Math.min(ta, tm);
  const longLen = Math.max(ta, tm);
  const midiShorter = tm <= ta;

  if (shortLen < 4) {
    const empty = new Float32Array(1);
    const curves = new Map();
    for (const s of shifts) curves.set(s, empty);
    return { curves, midiShorter, nValid: 1 };
  }

  const nValid = longLen - shortLen + 1;
  const nFft = nextPow2(longLen);
  const invLen = 1.0 / shortLen;

  const fLong = midiShorter ? fftPitchRows(audioCh, ta, nFft) : fftPitchRows(midiCh, tm, nFft);
  const fShort = midiShorter ? fftPitchRows(midiCh, tm, nFft) : fftPitchRows(audioCh, ta, nFft);

  const specRe = new Float64Array(nFft);
  const specIm = new Float64Array(nFft);
  const curves = new Map();

  for (let si = 0; si < shifts.length; si++) {
    const shift = shifts[si];
    const r = ((shift % 12) + 12) % 12;
    specRe.fill(0);
    specIm.fill(0);

    for (let p = 0; p < 12; p++) {
      const pLong = midiShorter ? p : (p - r + 12) % 12;
      const pShort = midiShorter ? (p - r + 12) % 12 : p;
      const lOff = pLong * nFft;
      const sOff = pShort * nFft;

      // fLong * conj(fShort) = (lr + i*li) * (sr - i*si)
      for (let k = 0; k < nFft; k++) {
        const lr = fLong.re[lOff + k];
        const li = fLong.im[lOff + k];
        const sr = fShort.re[sOff + k];
        const siVal = fShort.im[sOff + k];
        specRe[k] += lr * sr + li * siVal;
        specIm[k] += li * sr - lr * siVal;
      }
    }

    fftRadix2(specRe, specIm, true);
    const curve = new Float32Array(nValid);
    for (let t = 0; t < nValid; t++) {
      let v = specRe[t] * invLen;
      if (v > 1.0) v = 1.0;
      else if (v < -1.0) v = -1.0;
      curve[t] = v;
    }
    curves.set(shift, curve);
  }

  return { curves, midiShorter, nValid };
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
 * Shared-FFT multi-cue alignment returning joint, mel+con, and all-chroma peaks.
 */
function jointCorrDetails(audioFeat, track, cfg, rates, useSegmentRobust) {
  const wSum = Math.max(cfg.wAll + cfg.wMel + cfg.wContrast, 1e-8);
  const wMcSum = Math.max(cfg.wMel + cfg.wContrast, 1e-8);

  let bestJoint = -1e9;
  let bestJointShift = 0;
  let bestLag = 0;
  let bestRateObj = null;
  let bestMidiShorter = true;

  let bestMc = -1e9;
  let bestMcShift = 0;

  let bestAll = -1e9;
  let bestAllShift = 0;

  const ta = audioFeat.frames;
  for (let ri = 0; ri < rates.length; ri++) {
    const st = getStretchedTrack(track, rates[ri]);
    const tm = st.frames;

    const rAll = corrCurvesAllShifts(audioFeat.allCorr, ta, st.weighted, tm, cfg.shifts);
    const rMel = corrCurvesAllShifts(audioFeat.melodyCorr, ta, st.melody, tm, cfg.shifts);
    const rCon = corrCurvesAllShifts(audioFeat.melodyContrast, ta, st.contrast, tm, cfg.shifts);
    const nValid = rAll.nValid;

    for (let si = 0; si < cfg.shifts.length; si++) {
      const shift = cfg.shifts[si];
      const ca = rAll.curves.get(shift);
      const cm = rMel.curves.get(shift);
      const cc = rCon.curves.get(shift);

      let maxJoint = -1e9;
      let argLag = 0;
      let maxMc = -1e9;
      let maxA = -1e9;

      for (let t = 0; t < nValid; t++) {
        const aVal = ca[t];
        const mVal = cm[t];
        const cVal = cc[t];

        const jVal = (cfg.wAll * aVal + cfg.wMel * mVal + cfg.wContrast * cVal) / wSum;
        if (jVal > maxJoint) {
          maxJoint = jVal;
          argLag = t;
        }
        const mcVal = (cfg.wMel * mVal + cfg.wContrast * cVal) / wMcSum;
        if (mcVal > maxMc) maxMc = mcVal;
        if (aVal > maxA) maxA = aVal;
      }

      if (maxJoint > bestJoint) {
        bestJoint = maxJoint;
        bestJointShift = shift;
        bestLag = argLag;
        bestRateObj = st;
        bestMidiShorter = rAll.midiShorter;
      }
      if (maxMc > bestMc) {
        bestMc = maxMc;
        bestMcShift = shift;
      }
      if (maxA > bestAll) {
        bestAll = maxA;
        bestAllShift = shift;
      }
    }
  }

  let finalJoint = bestJoint;
  if (useSegmentRobust && bestRateObj && cfg.segmentRobustWeight > 0.0) {
    const segScore = segmentRobustScore(
      audioFeat,
      bestRateObj,
      bestJointShift,
      bestLag,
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

function windowVoteAndPeak(audioFeat, tracks, cfg) {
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
    const scored = [];
    for (let i = 0; i < nTracks; i++) {
      const res = jointCorrDetails(wf, tracks[i], cfg, cfg.windowRates, false);
      const sim = 0.65 * res.jointScore + 0.35 * res.melConScore;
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
    const s = (((res.jointShift + d + 6) % 12) + 12) % 12 - 6;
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
  // Softmax-like relative probability over top-10 inverted Z-scores with margin scaling
  const topSlice = ranked.slice(0, Math.min(10, ranked.length));
  const best = topSlice[0].score;
  const temp = 0.85;
  let denom = 0.0;
  const exps = topSlice.map((r) => {
    const e = Math.exp(-(r.score - best) / temp);
    denom += e;
    return e;
  });

  // Also scale by absolute strength of #1 (-best Z magnitude) so pure silence shows low confidence.
  const absStrength = Math.max(0.0, Math.min(1.0, (-best - 0.8) / 3.2));

  return ranked.map((r, i) => {
    const rel = i < exps.length && denom > 0 ? exps[i] / denom : 0.0;
    const confidence = Math.round(Math.max(0, Math.min(99, rel * (0.35 + 0.65 * absStrength) * 100)));
    return { ...r, confidence };
  });
}

/**
 * Fast semi-realtime Stage 1 matching for incremental updates while recording.
 * Runs in ~30-60 ms on 52 tracks (3 tempo rates, no DTW).
 */
export function matchPartial(audioFeat, db, cfg = DEFAULT_CONFIG) {
  const tracks = db.tracks;
  const n = tracks.length;
  const jointRaw = new Float64Array(n);
  const mcRaw = new Float64Array(n);
  const details = new Array(n);

  for (let i = 0; i < n; i++) {
    const res = jointCorrDetails(audioFeat, tracks[i], cfg, cfg.partialRates, true);
    details[i] = res;
    jointRaw[i] = res.jointScore;
    mcRaw[i] = res.melConScore;
  }

  const zJoint = robustZScoreArray(jointRaw, true);
  const zMc = robustZScoreArray(mcRaw, true);

  const ranked = [];
  for (let i = 0; i < n; i++) {
    const score = 0.62 * zJoint[i] + 0.38 * zMc[i];
    const shift = zMc[i] < zJoint[i] ? details[i].melConShift : details[i].jointShift;
    ranked.push({
      name: tracks[i].name,
      filename: tracks[i].filename,
      score,
      shift,
      similarity: jointRaw[i],
    });
  }
  ranked.sort((a, b) => a.score - b.score);
  return attachConfidence(ranked);
}

/**
 * Full Improved v3 two-stage matching (Stage 1 FFT + Stage 1b window/peak + Stage 2 2-cue DTW).
 */
export function matchFinal(audioFeat, db, cfg = DEFAULT_CONFIG) {
  const tracks = db.tracks;
  const n = tracks.length;
  if (n === 0) return [];

  // Stage 1: Full-rate grid shared-FFT joint + mel+con alignment
  const jointRaw = new Float64Array(n);
  const mcRaw = new Float64Array(n);
  const details = new Array(n);

  for (let i = 0; i < n; i++) {
    const res = jointCorrDetails(audioFeat, tracks[i], cfg, cfg.rates, true);
    details[i] = res;
    jointRaw[i] = res.jointScore;
    mcRaw[i] = res.melConScore;
  }

  // Stage 1b: Multi-window RRF + peak-window excess (skipped cleanly if clip <= 1 window)
  const useMultiWin =
    audioFeat.frames >= Math.floor(Math.max(16, Math.round(cfg.windowSec * POOLED_FPS)) * 1.25) &&
    (cfg.fuseWWindow > 0 || cfg.fuseWPeakWindow > 0);

  let zWin;
  let zPeak;
  if (useMultiWin) {
    const { votes, peakExcess } = windowVoteAndPeak(audioFeat, tracks, cfg);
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

  // Stage 2: Targeted multi-shift 2-cue DTW on top-K shortlist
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

    ranked.push({
      name: tracks[i].name,
      filename: tracks[i].filename,
      score,
      shift,
      similarity: jointRaw[i],
    });
  }

  ranked.sort((a, b) => a.score - b.score);
  return attachConfidence(ranked);
}
