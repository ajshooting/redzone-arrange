/**
 * Pure JavaScript audio DSP engine for RED ZONE arrange identification.
 *
 * Zero DOM/browser globals so it runs identically in Chrome/Brave Web Workers
 * and command-line JavaScript runtimes (e.g. macOS JavaScriptCore).
 *
 * Pipeline (mirrors redzone_arrange/features.py):
 *   1. Anti-aliased windowed-sinc resampling from any hardware sample rate -> 22050 Hz
 *   2. STFT (n_fft=4096, hop=512, Hann window) -> exact 43.0664 fps
 *   3. Band-limited median-filter HPSS (0..2500 Hz musical range)
 *   4. Semitone-spaced CQT-like chroma filterbanks:
 *        - all_corr:        C2..B6 harmonic CENS-style chroma (pooled 2x -> 21.5332 fps)
 *        - melody_corr:     G3..G6 pre-emphasized melody chroma (pooled 2x)
 *        - melody_contrast: 1.5s local-mean-subtracted melody chroma (chord/formant suppression)
 *        - dtw_chroma:      Top-K=3 masked pooled chroma for fast Stage 2 DTW
 */

export const TARGET_SR = 22050;
export const HOP_LENGTH = 512;
export const N_FFT = 4096;
export const POOL = 2;
export const POOLED_FPS = TARGET_SR / HOP_LENGTH / POOL; // 21.533203125 Hz

// Musical bins cover 0..~2450 Hz (up to D#7), avoiding wasted HPSS work on high noise.
const MAX_MUSICAL_BIN = Math.min(N_FFT / 2, Math.ceil((2500 * N_FFT) / TARGET_SR));

// --- Cached FFT twiddle tables (power-of-2 sizes) ---
const twiddleCache = new Map();

function getTwiddles(n) {
  let entry = twiddleCache.get(n);
  if (entry) return entry;

  const half = n >> 1;
  const cos = new Float64Array(half);
  const sin = new Float64Array(half);
  const step = (-2.0 * Math.PI) / n;
  for (let i = 0; i < half; i++) {
    const angle = step * i;
    cos[i] = Math.cos(angle);
    sin[i] = Math.sin(angle);
  }
  const bitRev = new Uint32Array(n);
  const bits = Math.round(Math.log2(n));
  for (let i = 0; i < n; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    bitRev[i] = r;
  }
  entry = { cos, sin, bitRev };
  twiddleCache.set(n, entry);
  return entry;
}

export function nextPow2(n) {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

/**
 * In-place iterative Cooley-Tukey radix-2 FFT / IFFT.
 * @param {Float64Array|Float32Array} re
 * @param {Float64Array|Float32Array} im
 * @param {boolean} inverse
 */
export function fftRadix2(re, im, inverse = false) {
  const n = re.length;
  const { cos, sin, bitRev } = getTwiddles(n);

  for (let i = 0; i < n; i++) {
    const j = bitRev[i];
    if (j > i) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  const sign = inverse ? -1.0 : 1.0;
  for (let len = 2; len <= n; len <<= 1) {
    const halfLen = len >> 1;
    const stride = n / len;
    for (let i = 0; i < n; i += len) {
      let twIdx = 0;
      for (let j = 0; j < halfLen; j++) {
        const wr = cos[twIdx];
        const wi = sign * sin[twIdx];
        const uIdx = i + j;
        const vIdx = uIdx + halfLen;

        const vr = re[vIdx] * wr - im[vIdx] * wi;
        const vi = re[vIdx] * wi + im[vIdx] * wr;

        re[vIdx] = re[uIdx] - vr;
        im[vIdx] = im[uIdx] - vi;
        re[uIdx] += vr;
        im[uIdx] += vi;
        twIdx += stride;
      }
    }
  }

  if (inverse) {
    const invN = 1.0 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

/**
 * Anti-aliased windowed-sinc resampler from arbitrary hardware sample rate to 22050 Hz.
 * Uses Hamming-windowed sinc FIR interpolation with low-pass cutoff below the target
 * Nyquist frequency so high-frequency content does not alias into musical pitch bins.
 *
 * @param {Float32Array} input
 * @param {number} inputSr
 * @param {number} targetSr
 * @returns {Float32Array}
 */
const sincLutCache = new Map();

function getSincLut(ratio) {
  const key = Math.round(ratio * 10000);
  let entry = sincLutCache.get(key);
  if (entry) return entry;

  const cutoff = ratio > 1.0 ? 0.45 / ratio : 0.45;
  const halfWidth = ratio > 1.0 ? Math.min(24, Math.max(8, Math.ceil(6 * ratio))) : 8;
  const twoPiCutoff = 2.0 * Math.PI * cutoff;
  const invHalfWidth = 1.0 / halfWidth;
  const lutSteps = 2048;
  const lut = new Float32Array(lutSteps + 2);
  const scale = lutSteps * invHalfWidth;

  lut[0] = 2.0 * cutoff;
  for (let i = 1; i <= lutSteps; i++) {
    const dx = (i / lutSteps) * halfWidth;
    const sinc = Math.sin(twoPiCutoff * dx) / (Math.PI * dx);
    const win = 0.54 + 0.46 * Math.cos(Math.PI * dx * invHalfWidth);
    lut[i] = sinc * win;
  }
  lut[lutSteps + 1] = 0.0;
  entry = { halfWidth, lut, lutSteps, scale };
  sincLutCache.set(key, entry);
  return entry;
}

export function resampleToTarget(input, inputSr, targetSr = TARGET_SR) {
  if (!input || input.length === 0) return new Float32Array(0);
  if (Math.abs(inputSr - targetSr) < 1.0) {
    return input instanceof Float32Array ? input.slice() : Float32Array.from(input);
  }

  const ratio = inputSr / targetSr;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(outLen);
  const { halfWidth, lut, lutSteps, scale } = getSincLut(ratio);
  const inLen = input.length;

  for (let i = 0; i < outLen; i++) {
    const center = i * ratio;
    const base = Math.floor(center);
    const start = Math.max(0, base - halfWidth + 1);
    const end = Math.min(inLen - 1, base + halfWidth);

    let sum = 0.0;
    let wSum = 0.0;
    for (let j = start; j <= end; j++) {
      const adx = Math.abs(j - center);
      const pos = adx * scale;
      if (pos >= lutSteps) continue;
      const idx = pos | 0;
      const frac = pos - idx;
      const w = lut[idx] + (lut[idx + 1] - lut[idx]) * frac;
      sum += input[j] * w;
      wSum += w;
    }
    out[i] = wSum > 1e-8 ? sum / wSum : 0.0;
  }

  return out;
}

// --- Precomputed Hann window and semitone-spaced CQT-like filterbanks ---
let cachedStftAssets = null;

function buildChromaFilterbank(minMidi, maxMidi, sr, nFft, applyPreemphasis) {
  const numBins = MAX_MUSICAL_BIN + 1;
  // Sparse list per pitch class: { bins: Int32Array, weights: Float32Array }
  const accum = Array.from({ length: 12 }, () => new Float64Array(numBins));
  const binHz = sr / nFft;

  for (let midi = minMidi; midi <= maxMidi; midi++) {
    const pc = ((midi % 12) + 12) % 12;
    const fCenter = 440.0 * Math.pow(2.0, (midi - 69) / 12.0);
    const fLow = 440.0 * Math.pow(2.0, (midi - 69 - 0.5) / 12.0);
    const fHigh = 440.0 * Math.pow(2.0, (midi - 69 + 0.5) / 12.0);
    const bwHz = Math.max(fHigh - fLow, binHz * 1.1);
    const sigmaHz = bwHz * 0.42;

    const kStart = Math.max(1, Math.floor((fCenter - 2.6 * sigmaHz) / binHz));
    const kEnd = Math.min(numBins - 1, Math.ceil((fCenter + 2.6 * sigmaHz) / binHz));

    let norm = 0.0;
    const tmp = [];
    for (let k = kStart; k <= kEnd; k++) {
      const f = k * binHz;
      const z = (f - fCenter) / sigmaHz;
      const w = Math.exp(-0.5 * z * z);
      tmp.push([k, w]);
      norm += w;
    }
    if (norm <= 1e-12) continue;
    for (let i = 0; i < tmp.length; i++) {
      const k = tmp[i][0];
      let w = tmp[i][1] / norm;
      if (applyPreemphasis) {
        // Magnitude response of H(z) = 1 - 0.97 z^-1
        const omega = (2.0 * Math.PI * k) / nFft;
        const reH = 1.0 - 0.97 * Math.cos(omega);
        const imH = 0.97 * Math.sin(omega);
        w *= Math.hypot(reH, imH);
      }
      accum[pc][k] += w;
    }
  }

  // Convert dense rows to compact sparse lists for fast inner loops.
  return accum.map((row) => {
    const idxList = [];
    const valList = [];
    for (let k = 0; k < numBins; k++) {
      if (row[k] > 1e-6) {
        idxList.push(k);
        valList.push(row[k]);
      }
    }
    return {
      bins: Int32Array.from(idxList),
      weights: Float32Array.from(valList),
    };
  });
}

function getStftAssets() {
  if (cachedStftAssets) return cachedStftAssets;

  const hann = new Float32Array(N_FFT);
  for (let i = 0; i < N_FFT; i++) {
    hann[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / N_FFT));
  }

  // C2 (MIDI 36, 65.4 Hz) .. B6 (MIDI 95, 1975.5 Hz)
  const bankAll = buildChromaFilterbank(36, 95, TARGET_SR, N_FFT, false);
  // G3 (MIDI 55, 196.0 Hz) .. G6 (MIDI 91, 1568.0 Hz) with pre-emphasis
  const bankMel = buildChromaFilterbank(55, 91, TARGET_SR, N_FFT, true);

  cachedStftAssets = { hann, bankAll, bankMel };
  return cachedStftAssets;
}

/**
 * Compute band-limited magnitude spectrogram (bins 0..MAX_MUSICAL_BIN x nFrames).
 * Stored frame-major: mag[t * nBins + k].
 */
function computeStftMagnitude(y) {
  const { hann } = getStftAssets();
  const nBins = MAX_MUSICAL_BIN + 1;
  const pad = N_FFT >> 1;
  const nFrames = Math.max(1, Math.floor(y.length / HOP_LENGTH) + 1);
  const mag = new Float32Array(nFrames * nBins);
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  const yLen = y.length;

  for (let t = 0; t < nFrames; t++) {
    const center = t * HOP_LENGTH;
    const start = center - pad;
    re.fill(0);
    im.fill(0);

    for (let i = 0; i < N_FFT; i++) {
      const idx = start + i;
      if (idx >= 0 && idx < yLen) {
        re[i] = y[idx] * hann[i];
      }
    }
    fftRadix2(re, im, false);

    const frameOff = t * nBins;
    for (let k = 0; k < nBins; k++) {
      mag[frameOff + k] = Math.hypot(re[k], im[k]);
    }
  }
  return { mag, nFrames, nBins };
}

/**
 * Insertion-sort median over small reusable scratch buffer (len <= 21).
 */
function smallMedian(buf, len) {
  for (let i = 1; i < len; i++) {
    const v = buf[i];
    let j = i - 1;
    while (j >= 0 && buf[j] > v) {
      buf[j + 1] = buf[j];
      j--;
    }
    buf[j + 1] = v;
  }
  const mid = len >> 1;
  return (len & 1) === 1 ? buf[mid] : 0.5 * (buf[mid - 1] + buf[mid]);
}

/**
 * Fast band-limited Harmonic-Percussive Source Separation on magnitude spectrogram.
 * Returns harmonic magnitude spectrogram with identical layout [t * nBins + k].
 */
function hpssHarmonicMagnitude(mag, nFrames, nBins, kernelTime = 17, kernelFreq = 17) {
  if (nFrames < 5) return mag;

  const halfT = kernelTime >> 1;
  const halfF = kernelFreq >> 1;
  const harmMed = new Float32Array(nFrames * nBins);
  const percMed = new Float32Array(nFrames * nBins);
  const scratch = new Float32Array(Math.max(kernelTime, kernelFreq));

  // 1. Horizontal (time) median -> harmonic estimate
  for (let k = 0; k < nBins; k++) {
    for (let t = 0; t < nFrames; t++) {
      let c = 0;
      const t0 = Math.max(0, t - halfT);
      const t1 = Math.min(nFrames - 1, t + halfT);
      for (let ti = t0; ti <= t1; ti++) {
        scratch[c++] = mag[ti * nBins + k];
      }
      harmMed[t * nBins + k] = smallMedian(scratch, c);
    }
  }

  // 2. Vertical (frequency) median -> percussive estimate
  for (let t = 0; t < nFrames; t++) {
    const off = t * nBins;
    for (let k = 0; k < nBins; k++) {
      let c = 0;
      const k0 = Math.max(0, k - halfF);
      const k1 = Math.min(nBins - 1, k + halfF);
      for (let ki = k0; ki <= k1; ki++) {
        scratch[c++] = mag[off + ki];
      }
      percMed[off + k] = smallMedian(scratch, c);
    }
  }

  // 3. Soft Wiener mask (power=2)
  const out = new Float32Array(nFrames * nBins);
  for (let i = 0; i < out.length; i++) {
    const h2 = harmMed[i] * harmMed[i];
    const p2 = percMed[i] * percMed[i];
    const denom = h2 + p2;
    out[i] = denom > 1e-12 ? mag[i] * (h2 / denom) : 0.0;
  }
  return out;
}

/**
 * Project frame-major spectrogram into pitch-major chroma [p * nFrames + t].
 */
function projectChroma(mag, nFrames, nBins, bank, censCompress = false) {
  const chroma = new Float32Array(12 * nFrames);

  for (let t = 0; t < nFrames; t++) {
    const off = t * nBins;
    for (let p = 0; p < 12; p++) {
      const { bins, weights } = bank[p];
      let acc = 0.0;
      for (let i = 0; i < bins.length; i++) {
        acc += mag[off + bins[i]] * weights[i];
      }
      chroma[p * nFrames + t] = acc;
    }

    if (censCompress) {
      // CENS-like L1 normalization + concave compression to flatten loudness spikes
      let l1 = 0.0;
      for (let p = 0; p < 12; p++) l1 += chroma[p * nFrames + t];
      const invL1 = l1 > 1e-8 ? 1.0 / l1 : 0.0;
      for (let p = 0; p < 12; p++) {
        const v = chroma[p * nFrames + t] * invL1;
        chroma[p * nFrames + t] = Math.sqrt(v);
      }
    }
  }
  return chroma;
}

export function uniformFilterTime(chroma, nFrames, size = 5) {
  if (size <= 1 || nFrames < 2) return chroma.slice();
  const out = new Float32Array(12 * nFrames);
  const half = size >> 1;

  for (let p = 0; p < 12; p++) {
    const base = p * nFrames;
    for (let t = 0; t < nFrames; t++) {
      let sum = 0.0;
      for (let d = -half; d <= half; d++) {
        const idx = t + d < 0 ? 0 : t + d >= nFrames ? nFrames - 1 : t + d;
        sum += chroma[base + idx];
      }
      out[base + t] = sum / (2 * half + 1);
    }
  }
  return out;
}

export function normalizeFramewise(chroma, nFrames) {
  const out = new Float32Array(12 * nFrames);
  for (let t = 0; t < nFrames; t++) {
    let sumSq = 0.0;
    for (let p = 0; p < 12; p++) {
      const v = chroma[p * nFrames + t];
      if (Number.isFinite(v)) sumSq += v * v;
    }
    const norm = Math.sqrt(sumSq);
    if (norm > 1e-8) {
      const inv = 1.0 / norm;
      for (let p = 0; p < 12; p++) {
        const v = chroma[p * nFrames + t];
        out[p * nFrames + t] = Number.isFinite(v) ? v * inv : 0.0;
      }
    }
  }
  return out;
}

export function pool2d(chroma, nFrames, factor = POOL) {
  if (factor <= 1 || nFrames < factor * 8) {
    return { data: chroma.slice(), frames: nFrames };
  }
  const newFrames = Math.floor(nFrames / factor);
  const out = new Float32Array(12 * newFrames);
  const invF = 1.0 / factor;
  for (let p = 0; p < 12; p++) {
    const srcBase = p * nFrames;
    const dstBase = p * newFrames;
    for (let t = 0; t < newFrames; t++) {
      let s = 0.0;
      const st = t * factor;
      for (let k = 0; k < factor; k++) s += chroma[srcBase + st + k];
      out[dstBase + t] = s * invF;
    }
  }
  return { data: out, frames: newFrames };
}

export function localContrastChroma(chroma, nFrames, winFrames = 33) {
  if (nFrames < 4) return normalizeFramewise(chroma, nFrames);
  const size = Math.max(3, Math.min(winFrames, nFrames) | 1);
  const mean = uniformFilterTime(chroma, nFrames, size);
  const diff = new Float32Array(12 * nFrames);
  for (let i = 0; i < diff.length; i++) {
    const v = chroma[i] - mean[i];
    diff[i] = v > 0.0 ? v : 0.0;
  }
  return normalizeFramewise(diff, nFrames);
}

export function filterTopKChroma(chroma, nFrames, k = 3) {
  const out = new Float32Array(12 * nFrames);
  const vals = new Float32Array(12);
  const idxs = new Int32Array(12);

  for (let t = 0; t < nFrames; t++) {
    for (let p = 0; p < 12; p++) {
      vals[p] = chroma[p * nFrames + t];
      idxs[p] = p;
    }
    // Partial selection sort for top-k elements (k=3 out of 12)
    for (let i = 0; i < k; i++) {
      let maxPos = i;
      for (let j = i + 1; j < 12; j++) {
        if (vals[j] > vals[maxPos]) maxPos = j;
      }
      if (maxPos !== i) {
        const tv = vals[i];
        vals[i] = vals[maxPos];
        vals[maxPos] = tv;
        const ti = idxs[i];
        idxs[i] = idxs[maxPos];
        idxs[maxPos] = ti;
      }
      out[idxs[i] * nFrames + t] = vals[i];
    }
  }
  return out;
}

/**
 * Extract all audio features needed by matcher.js from raw mono PCM at any sample rate.
 *
 * @param {Float32Array} pcmMono
 * @param {number} inputSr
 * @param {object} [opts]
 * @returns {{ allCorr: Float32Array, melodyCorr: Float32Array, melodyContrast: Float32Array, dtwChroma: Float32Array, frames: number, durationSec: number }}
 */
export function extractAudioFeaturesJS(pcmMono, inputSr, opts = {}) {
  const useHpss = opts.useHpss !== false;
  const contrastSec = opts.contrastSec ?? 1.5;

  const y = resampleToTarget(pcmMono, inputSr, TARGET_SR);
  const durationSec = y.length / TARGET_SR;

  const { mag, nFrames, nBins } = computeStftMagnitude(y);
  const hMag = useHpss ? hpssHarmonicMagnitude(mag, nFrames, nBins, 17, 17) : mag;

  const { bankAll, bankMel } = getStftAssets();

  // 1. Full harmonic CENS-style chroma (all_corr)
  const rawAll = projectChroma(hMag, nFrames, nBins, bankAll, true);
  const smoothAll = uniformFilterTime(rawAll, nFrames, 5);
  const pooledAll = pool2d(normalizeFramewise(smoothAll, nFrames), nFrames, POOL);
  const allCorr = normalizeFramewise(pooledAll.data, pooledAll.frames);

  // 2. Melody-register pre-emphasized chroma (melody_corr)
  const rawMel = projectChroma(hMag, nFrames, nBins, bankMel, false);
  const smoothMel = uniformFilterTime(rawMel, nFrames, 5);
  const pooledMel = pool2d(normalizeFramewise(smoothMel, nFrames), nFrames, POOL);
  const melodyCorr = normalizeFramewise(pooledMel.data, pooledMel.frames);

  // 3. Local-contrast (chord/formant-suppressed) melody chroma
  const frames = Math.min(pooledAll.frames, pooledMel.frames);
  const contrastWin = Math.max(5, Math.round(contrastSec * POOLED_FPS) | 1);
  const melodyContrast = localContrastChroma(melodyCorr, frames, contrastWin);

  // 4. Top-K=3 masked pooled CQT-like chroma for fast Stage 2 DTW
  const rawCqt = projectChroma(hMag, nFrames, nBins, bankAll, false);
  const pooledCqt = pool2d(rawCqt, nFrames, POOL);
  const dtwChroma = normalizeFramewise(filterTopKChroma(pooledCqt.data, frames, 3), frames);

  return {
    allCorr,
    melodyCorr,
    melodyContrast,
    dtwChroma,
    frames,
    durationSec,
  };
}
