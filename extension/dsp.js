/**
 * Pure JavaScript audio DSP engine for RED ZONE arrange identification.
 *
 * Zero DOM/browser globals so it runs identically in Chrome/Brave Web Workers
 * and command-line JavaScript runtimes (e.g. macOS JavaScriptCore).
 *
 * Pipeline (mirrors redzone_arrange/features.py):
 *   1. Anti-aliased windowed-sinc polyphase resampling from any hardware sample rate -> 22050 Hz
 *   2. STFT (n_fft=4096, hop=512, Hann window, 2-for-1 real FFT packing) -> exact 43.0664 fps
 *   3. Band-limited sliding-median HPSS (0..2500 Hz musical range)
 *   4. Semitone-spaced CQT-like chroma filterbanks:
 *        - all_corr:        C2..B6 harmonic CENS-style chroma (pooled 2x -> 21.5332 fps)
 *        - melody_corr:     C4..B6 pre-emphasized melody chroma (pooled 2x)
 *        - melody_contrast: 0.75s local-mean-subtracted melody chroma (chord/formant suppression)
 *        - dtw_chroma:      Top-K=3 masked pooled chroma for fast Stage 2 DTW
 *
 * Also provides StreamingAudioExtractor for incremental chunk-by-chunk DSP inside worker.js,
 * eliminating redundant full-buffer recomputation during partial & final analysis ticks.
 */

export const TARGET_SR = 22050;
export const HOP_LENGTH = 512;
export const N_FFT = 4096;
export const POOL = 2;
export const POOLED_FPS = TARGET_SR / HOP_LENGTH / POOL; // 21.533203125 Hz

// Musical bins cover 0..~2450 Hz (up to D#7), avoiding wasted HPSS work on high noise.
const MAX_MUSICAL_BIN = Math.min(N_FFT / 2, Math.ceil((2500 * N_FFT) / TARGET_SR));
const N_BINS = MAX_MUSICAL_BIN + 1;
const HPSS_KERNEL_T = 17;
const HPSS_KERNEL_F = 17;
const HPSS_HALF_T = HPSS_KERNEL_T >> 1;
const HPSS_HALF_F = HPSS_KERNEL_F >> 1;

// --- Cached FFT twiddle tables (power-of-2 sizes, Radix-4 + Radix-2) ---
const twiddleCache = new Map();

export function getTwiddles(n) {
  let entry = twiddleCache.get(n);
  if (entry) return entry;

  const cos = new Float64Array(n);
  const sin = new Float64Array(n);
  const step = (-2.0 * Math.PI) / n;
  for (let i = 0; i < n; i++) {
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
  // Fused Hermitian-unpack + bit-reversal tables for branch-free 2-for-1 IFFT packing
  const half = n >> 1;
  const hermIdx = new Int32Array(n);
  const hermSign = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const idx = bitRev[i];
    if (idx === 0 || idx === half) {
      hermIdx[i] = idx;
      hermSign[i] = 0.0;
    } else if (idx < half) {
      hermIdx[i] = idx;
      hermSign[i] = 1.0;
    } else {
      hermIdx[i] = n - idx;
      hermSign[i] = -1.0;
    }
  }
  entry = { cos, sin, bitRev, bits, hermIdx, hermSign };
  twiddleCache.set(n, entry);
  return entry;
}

export function nextPow2(n) {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

// Smooth sizes of the form 2^k or M * 2^k (M in {3, 5, 9}, gcd(M, 2^k)=1) for zero-twiddle PFA FFT.
const SMOOTH_FFT_SIZES = [
  16, 32, 48, 64, 80, 96, 128, 144, 160, 192, 256, 288, 320, 384, 512, 576, 640, 768, 1024, 1152,
  1280, 1536, 2048, 2304, 2560, 3072, 4096,
];

export function nextSmoothFft(n) {
  for (let i = 0; i < SMOOTH_FFT_SIZES.length; i++) {
    if (SMOOTH_FFT_SIZES[i] >= n) return SMOOTH_FFT_SIZES[i];
  }
  return nextPow2(n);
}

const PFA_SQRT3_2 = 0.86602540378443864676;
const PFA_C5_1 = Math.cos((2.0 * Math.PI) / 5.0);
const PFA_S5_1 = Math.sin((2.0 * Math.PI) / 5.0);
const PFA_C5_2 = Math.cos((4.0 * Math.PI) / 5.0);
const PFA_S5_2 = Math.sin((4.0 * Math.PI) / 5.0);
const PFA_C9_1 = Math.cos((2.0 * Math.PI) / 9.0);
const PFA_S9_1 = Math.sin((2.0 * Math.PI) / 9.0);
const PFA_C9_2 = Math.cos((4.0 * Math.PI) / 9.0);
const PFA_S9_2 = Math.sin((4.0 * Math.PI) / 9.0);
const PFA_C9_4 = Math.cos((8.0 * Math.PI) / 9.0);
const PFA_S9_4 = Math.sin((8.0 * Math.PI) / 9.0);

const pfaPlanCache = new Map();

function modInvInt(a, m) {
  a = ((a % m) + m) % m;
  for (let x = 1; x < m; x++) {
    if ((a * x) % m === 1) return x;
  }
  throw new Error(`No modular inverse for ${a} mod ${m}`);
}

/**
 * Factor N = M * P where P = 2^k and M in {1, 3, 5, 9}, building a cached zero-twiddle PFA plan
 * whose gather table fuses bit-reversal for the inner P-point Radix-4/2 FFT.
 */
export function getPfaPlan(n) {
  if ((n & (n - 1)) === 0) return null; // pure power-of-2 uses fftRadix2 directly
  let plan = pfaPlanCache.get(n);
  if (plan) return plan;

  let P = 1;
  while ((n & (P << 1) - 1) === 0) P <<= 1;
  const M = n / P;
  if (M !== 3 && M !== 5 && M !== 9) {
    throw new Error(`Unsupported smooth FFT size: ${n} (M=${M}, P=${P})`);
  }

  const pTw = getTwiddles(P);
  const { bitRev } = pTw;
  const invP = modInvInt(P, M);
  const invM = modInvInt(M, P);

  // Fused input gather map: sub[m][p] reads input[inBitRevMap[m * P + p]],
  // already in bit-reversed order for the P-point FFT!
  const inBitRevMap = new Int32Array(n);
  const half = n >> 1;
  const hermIdx = new Int32Array(n);
  const hermSign = new Float64Array(n);
  for (let m = 0; m < M; m++) {
    const base = m * P;
    for (let p = 0; p < P; p++) {
      const idx = (P * m + M * bitRev[p]) % n;
      inBitRevMap[base + p] = idx;
      if (idx === 0 || idx === half) {
        hermIdx[base + p] = idx;
        hermSign[base + p] = 0.0;
      } else if (idx < half) {
        hermIdx[base + p] = idx;
        hermSign[base + p] = 1.0;
      } else {
        hermIdx[base + p] = n - idx;
        hermSign[base + p] = -1.0;
      }
    }
  }

  // Output scatter map: [k2 * M + k1] -> output index in 0..N-1
  const outMap = new Int32Array(n);
  for (let k2 = 0; k2 < P; k2++) {
    const base = k2 * M;
    for (let k1 = 0; k1 < M; k1++) {
      outMap[base + k1] = (P * invP * k1 + M * invM * k2) % n;
    }
  }

  // Pad sub-array stride for P >= 128 (e.g. N=768 -> P=256) to break L1 cache-set aliasing
  // when M-point butterflies read buf[0*stride+k], buf[1*stride+k], ..., buf[(M-1)*stride+k].
  const stride = P >= 128 ? P + 8 : P;
  const bufRe = new Float64Array(M * stride);
  const bufIm = new Float64Array(M * stride);
  const subRe = Array.from({ length: M }, (_, m) => bufRe.subarray(m * stride, m * stride + P));
  const subIm = Array.from({ length: M }, (_, m) => bufIm.subarray(m * stride, m * stride + P));

  plan = { M, P, N: n, stride, pTw, inBitRevMap, hermIdx, hermSign, outMap, bufRe, bufIm, subRe, subIm };
  pfaPlanCache.set(n, plan);
  return plan;
}

/**
 * In-place iterative mixed Radix-4 / Radix-2 Cooley-Tukey FFT / IFFT.
 * Uses multiplication-free initial stages (len=2 or len=4) followed by Radix-4
 * butterflies to cut stage count and memory traffic nearly in half.
 *
 * @param {Float64Array|Float32Array} re
 * @param {Float64Array|Float32Array} im
 * @param {boolean} inverse
 */
export function fftRadix2(re, im, inverse = false, skipInverseScale = false) {
  const n = re.length;
  if (n <= 1) return;

  const tw = getTwiddles(n);
  const { bitRev } = tw;

  // Bit-reversal permutation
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

  fftRadix2NoBitRev(re, im, inverse, skipInverseScale, tw);
}

/**
 * In-place Radix-4 / Radix-2 FFT assuming input is already bit-reversed.
 */
export function fftRadix2NoBitRev(re, im, inverse = false, skipInverseScale = false, tw = null) {
  const n = re.length;
  if (n <= 1) return;

  const { cos, sin, bits } = tw || getTwiddles(n);

  let quarter;
  if ((bits & 1) === 1) {
    // Odd log2(n): start with multiplication-free len=2 stage, then Radix-4 from len=8.
    for (let i = 0; i < n; i += 2) {
      const r0 = re[i];
      const i0 = im[i];
      const r1 = re[i + 1];
      const i1 = im[i + 1];
      re[i] = r0 + r1;
      im[i] = i0 + i1;
      re[i + 1] = r0 - r1;
      im[i + 1] = i0 - i1;
    }
    quarter = 2;
  } else {
    // Even log2(n): start with multiplication-free len=4 stage, then Radix-4 from len=16.
    if (!inverse) {
      for (let i = 0; i < n; i += 4) {
        const r0 = re[i], i0 = im[i];
        const r1 = re[i + 1], i1 = im[i + 1];
        const r2 = re[i + 2], i2 = im[i + 2];
        const r3 = re[i + 3], i3 = im[i + 3];

        const p0r = r0 + r1, p0i = i0 + i1;
        const p1r = r0 - r1, p1i = i0 - i1;
        const q0r = r2 + r3, q0i = i2 + i3;
        const q1r = r2 - r3, q1i = i2 - i3;

        re[i] = p0r + q0r;
        im[i] = p0i + q0i;
        re[i + 2] = p0r - q0r;
        im[i + 2] = p0i - q0i;
        re[i + 1] = p1r + q1i;
        im[i + 1] = p1i - q1r;
        re[i + 3] = p1r - q1i;
        im[i + 3] = p1i + q1r;
      }
    } else {
      for (let i = 0; i < n; i += 4) {
        const r0 = re[i], i0 = im[i];
        const r1 = re[i + 1], i1 = im[i + 1];
        const r2 = re[i + 2], i2 = im[i + 2];
        const r3 = re[i + 3], i3 = im[i + 3];

        const p0r = r0 + r1, p0i = i0 + i1;
        const p1r = r0 - r1, p1i = i0 - i1;
        const q0r = r2 + r3, q0i = i2 + i3;
        const q1r = r2 - r3, q1i = i2 - i3;

        re[i] = p0r + q0r;
        im[i] = p0i + q0i;
        re[i + 2] = p0r - q0r;
        im[i + 2] = p0i - q0i;
        re[i + 1] = p1r - q1i;
        im[i + 1] = p1i + q1r;
        re[i + 3] = p1r + q1i;
        im[i + 3] = p1i - q1r;
      }
    }
    quarter = 4;
  }

  // Remaining stages are all exact Radix-4
  if (!inverse) {
    for (; quarter < n; quarter <<= 2) {
      const len = quarter << 2;
      const half = quarter << 1;
      const threeQ = half + quarter;
      const stride = n / len;
      for (let i = 0; i < n; i += len) {
        // j = 0 (twiddles are all 1 + 0i)
        {
          const r0 = re[i], i0 = im[i];
          const r1 = re[i + quarter], i1 = im[i + quarter];
          const r2 = re[i + half], i2 = im[i + half];
          const r3 = re[i + threeQ], i3 = im[i + threeQ];

          const p0r = r0 + r1, p0i = i0 + i1;
          const p1r = r0 - r1, p1i = i0 - i1;
          const q0r = r2 + r3, q0i = i2 + i3;
          const q1r = r2 - r3, q1i = i2 - i3;

          re[i] = p0r + q0r;
          im[i] = p0i + q0i;
          re[i + half] = p0r - q0r;
          im[i + half] = p0i - q0i;
          re[i + quarter] = p1r + q1i;
          im[i + quarter] = p1i - q1r;
          re[i + threeQ] = p1r - q1i;
          im[i + threeQ] = p1i + q1r;
        }
        let tw1 = stride;
        for (let j = 1; j < quarter; j++, tw1 += stride) {
          const tw2 = tw1 + tw1;
          const tw3 = tw2 + tw1;
          const idx0 = i + j;
          const idx1 = idx0 + quarter;
          const idx2 = idx0 + half;
          const idx3 = idx0 + threeQ;

          const r0 = re[idx0], i0 = im[idx0];

          const c2 = cos[tw2], s2 = sin[tw2];
          const x1r = re[idx1], x1i = im[idx1];
          const r1 = x1r * c2 - x1i * s2;
          const i1 = x1r * s2 + x1i * c2;

          const c1 = cos[tw1], s1 = sin[tw1];
          const x2r = re[idx2], x2i = im[idx2];
          const r2 = x2r * c1 - x2i * s1;
          const i2 = x2r * s1 + x2i * c1;

          const c3 = cos[tw3], s3 = sin[tw3];
          const x3r = re[idx3], x3i = im[idx3];
          const r3 = x3r * c3 - x3i * s3;
          const i3 = x3r * s3 + x3i * c3;

          const p0r = r0 + r1, p0i = i0 + i1;
          const p1r = r0 - r1, p1i = i0 - i1;
          const q0r = r2 + r3, q0i = i2 + i3;
          const q1r = r2 - r3, q1i = i2 - i3;

          re[idx0] = p0r + q0r;
          im[idx0] = p0i + q0i;
          re[idx2] = p0r - q0r;
          im[idx2] = p0i - q0i;
          re[idx1] = p1r + q1i;
          im[idx1] = p1i - q1r;
          re[idx3] = p1r - q1i;
          im[idx3] = p1i + q1r;
        }
      }
    }
  } else {
    for (; quarter < n; quarter <<= 2) {
      const len = quarter << 2;
      const half = quarter << 1;
      const threeQ = half + quarter;
      const stride = n / len;
      for (let i = 0; i < n; i += len) {
        // j = 0 (twiddles are all 1 + 0i)
        {
          const r0 = re[i], i0 = im[i];
          const r1 = re[i + quarter], i1 = im[i + quarter];
          const r2 = re[i + half], i2 = im[i + half];
          const r3 = re[i + threeQ], i3 = im[i + threeQ];

          const p0r = r0 + r1, p0i = i0 + i1;
          const p1r = r0 - r1, p1i = i0 - i1;
          const q0r = r2 + r3, q0i = i2 + i3;
          const q1r = r2 - r3, q1i = i2 - i3;

          re[i] = p0r + q0r;
          im[i] = p0i + q0i;
          re[i + half] = p0r - q0r;
          im[i + half] = p0i - q0i;
          re[i + quarter] = p1r - q1i;
          im[i + quarter] = p1i + q1r;
          re[i + threeQ] = p1r + q1i;
          im[i + threeQ] = p1i - q1r;
        }
        let tw1 = stride;
        for (let j = 1; j < quarter; j++, tw1 += stride) {
          const tw2 = tw1 + tw1;
          const tw3 = tw2 + tw1;
          const idx0 = i + j;
          const idx1 = idx0 + quarter;
          const idx2 = idx0 + half;
          const idx3 = idx0 + threeQ;

          const r0 = re[idx0], i0 = im[idx0];

          const c2 = cos[tw2], s2 = sin[tw2];
          const x1r = re[idx1], x1i = im[idx1];
          const r1 = x1r * c2 + x1i * s2;
          const i1 = x1i * c2 - x1r * s2;

          const c1 = cos[tw1], s1 = sin[tw1];
          const x2r = re[idx2], x2i = im[idx2];
          const r2 = x2r * c1 + x2i * s1;
          const i2 = x2i * c1 - x2r * s1;

          const c3 = cos[tw3], s3 = sin[tw3];
          const x3r = re[idx3], x3i = im[idx3];
          const r3 = x3r * c3 + x3i * s3;
          const i3 = x3i * c3 - x3r * s3;

          const p0r = r0 + r1, p0i = i0 + i1;
          const p1r = r0 - r1, p1i = i0 - i1;
          const q0r = r2 + r3, q0i = i2 + i3;
          const q1r = r2 - r3, q1i = i2 - i3;

          re[idx0] = p0r + q0r;
          im[idx0] = p0i + q0i;
          re[idx2] = p0r - q0r;
          im[idx2] = p0i - q0i;
          re[idx1] = p1r - q1i;
          im[idx1] = p1i + q1r;
          re[idx3] = p1r + q1i;
          im[idx3] = p1i - q1r;
        }
      }
    }

    if (!skipInverseScale) {
      const invN = 1.0 / n;
      for (let i = 0; i < n; i++) {
        re[i] *= invN;
        im[i] *= invN;
      }
    }
  }
}

/**
 * Execute the second stage of a PFA FFT (inner P-point FFTs already gathered in plan.subRe/subIm
 * in bit-reversed order) and scatter results into `re, im`.
 */
export function fftPfaFromPreGathered(re, im, plan, inverse = false, skipInverseScale = false) {
  const { M, P, N, stride, pTw, outMap, bufRe, bufIm, subRe, subIm } = plan;

  for (let m = 0; m < M; m++) {
    fftRadix2NoBitRev(subRe[m], subIm[m], inverse, true, pTw);
  }

  const sgn = inverse ? 1.0 : -1.0;
  if (M === 3) {
    const sq = sgn * PFA_SQRT3_2;
    const p1 = stride;
    const p2 = stride * 2;
    for (let k2 = 0; k2 < P; k2++) {
      const x0r = bufRe[k2], x0i = bufIm[k2];
      const x1r = bufRe[p1 + k2], x1i = bufIm[p1 + k2];
      const x2r = bufRe[p2 + k2], x2i = bufIm[p2 + k2];
      const t1r = x1r + x2r, t1i = x1i + x2i;
      const t2r = x1r - x2r, t2i = x1i - x2i;
      const mr = x0r - 0.5 * t1r, mi = x0i - 0.5 * t1i;
      const o = k2 * 3;
      let idx = outMap[o];
      re[idx] = x0r + t1r; im[idx] = x0i + t1i;
      idx = outMap[o + 1];
      re[idx] = mr - sq * t2i; im[idx] = mi + sq * t2r;
      idx = outMap[o + 2];
      re[idx] = mr + sq * t2i; im[idx] = mi - sq * t2r;
    }
  } else if (M === 5) {
    const s1 = sgn * PFA_S5_1;
    const s2 = sgn * PFA_S5_2;
    const p1 = stride, p2 = stride * 2, p3 = stride * 3, p4 = stride * 4;
    for (let k2 = 0; k2 < P; k2++) {
      const x0r = bufRe[k2], x0i = bufIm[k2];
      const x1r = bufRe[p1 + k2], x1i = bufIm[p1 + k2];
      const x2r = bufRe[p2 + k2], x2i = bufIm[p2 + k2];
      const x3r = bufRe[p3 + k2], x3i = bufIm[p3 + k2];
      const x4r = bufRe[p4 + k2], x4i = bufIm[p4 + k2];

      const t1r = x1r + x4r, t1i = x1i + x4i;
      const t2r = x2r + x3r, t2i = x2i + x3i;
      const t3r = x1r - x4r, t3i = x1i - x4i;
      const t4r = x2r - x3r, t4i = x2i - x3i;

      const o = k2 * 5;
      let idx = outMap[o];
      re[idx] = x0r + t1r + t2r;
      im[idx] = x0i + t1i + t2i;

      const m1r = x0r + PFA_C5_1 * t1r + PFA_C5_2 * t2r;
      const m1i = x0i + PFA_C5_1 * t1i + PFA_C5_2 * t2i;
      const n1r = s1 * t3r + s2 * t4r;
      const n1i = s1 * t3i + s2 * t4i;

      const m2r = x0r + PFA_C5_2 * t1r + PFA_C5_1 * t2r;
      const m2i = x0i + PFA_C5_2 * t1i + PFA_C5_1 * t2i;
      const n2r = s2 * t3r - s1 * t4r;
      const n2i = s2 * t3i - s1 * t4i;

      idx = outMap[o + 1]; re[idx] = m1r - n1i; im[idx] = m1i + n1r;
      idx = outMap[o + 4]; re[idx] = m1r + n1i; im[idx] = m1i - n1r;
      idx = outMap[o + 2]; re[idx] = m2r - n2i; im[idx] = m2i + n2r;
      idx = outMap[o + 3]; re[idx] = m2r + n2i; im[idx] = m2i - n2r;
    }
  } else {
    // M === 9 via 3x3 Cooley-Tukey
    const sq = sgn * PFA_SQRT3_2;
    const s1 = sgn * PFA_S9_1;
    const s2 = sgn * PFA_S9_2;
    const s4 = sgn * PFA_S9_4;
    const p1 = stride, p2 = stride * 2, p3 = stride * 3, p4 = stride * 4, p5 = stride * 5, p6 = stride * 6, p7 = stride * 7, p8 = stride * 8;
    for (let k2 = 0; k2 < P; k2++) {
      let a0r = bufRe[k2], a0i = bufIm[k2];
      let a1r = bufRe[p3 + k2], a1i = bufIm[p3 + k2];
      let a2r = bufRe[p6 + k2], a2i = bufIm[p6 + k2];
      let t1r = a1r + a2r, t1i = a1i + a2i, t2r = a1r - a2r, t2i = a1i - a2i;
      const g00r = a0r + t1r, g00i = a0i + t1i;
      let mr = a0r - 0.5 * t1r, mi = a0i - 0.5 * t1i;
      const g01r = mr - sq * t2i, g01i = mi + sq * t2r;
      const g02r = mr + sq * t2i, g02i = mi - sq * t2r;

      a0r = bufRe[p1 + k2]; a0i = bufIm[p1 + k2];
      a1r = bufRe[p4 + k2]; a1i = bufIm[p4 + k2];
      a2r = bufRe[p7 + k2]; a2i = bufIm[p7 + k2];
      t1r = a1r + a2r; t1i = a1i + a2i; t2r = a1r - a2r; t2i = a1i - a2i;
      const g10r = a0r + t1r, g10i = a0i + t1i;
      mr = a0r - 0.5 * t1r; mi = a0i - 0.5 * t1i;
      const g11r = mr - sq * t2i, g11i = mi + sq * t2r;
      const g12r = mr + sq * t2i, g12i = mi - sq * t2r;

      a0r = bufRe[p2 + k2]; a0i = bufIm[p2 + k2];
      a1r = bufRe[p5 + k2]; a1i = bufIm[p5 + k2];
      a2r = bufRe[p8 + k2]; a2i = bufIm[p8 + k2];
      t1r = a1r + a2r; t1i = a1i + a2i; t2r = a1r - a2r; t2i = a1i - a2i;
      const g20r = a0r + t1r, g20i = a0i + t1i;
      mr = a0r - 0.5 * t1r; mi = a0i - 0.5 * t1i;
      const g21r = mr - sq * t2i, g21i = mi + sq * t2r;
      const g22r = mr + sq * t2i, g22i = mi - sq * t2r;

      const o = k2 * 9;
      t1r = g10r + g20r; t1i = g10i + g20i; t2r = g10r - g20r; t2i = g10i - g20i;
      let idx = outMap[o]; re[idx] = g00r + t1r; im[idx] = g00i + t1i;
      mr = g00r - 0.5 * t1r; mi = g00i - 0.5 * t1i;
      idx = outMap[o + 3]; re[idx] = mr - sq * t2i; im[idx] = mi + sq * t2r;
      idx = outMap[o + 6]; re[idx] = mr + sq * t2i; im[idx] = mi - sq * t2r;

      const u1r = g11r * PFA_C9_1 - g11i * s1, u1i = g11r * s1 + g11i * PFA_C9_1;
      const u2r = g21r * PFA_C9_2 - g21i * s2, u2i = g21r * s2 + g21i * PFA_C9_2;
      t1r = u1r + u2r; t1i = u1i + u2i; t2r = u1r - u2r; t2i = u1i - u2i;
      idx = outMap[o + 1]; re[idx] = g01r + t1r; im[idx] = g01i + t1i;
      mr = g01r - 0.5 * t1r; mi = g01i - 0.5 * t1i;
      idx = outMap[o + 4]; re[idx] = mr - sq * t2i; im[idx] = mi + sq * t2r;
      idx = outMap[o + 7]; re[idx] = mr + sq * t2i; im[idx] = mi - sq * t2r;

      const v1r = g12r * PFA_C9_2 - g12i * s2, v1i = g12r * s2 + g12i * PFA_C9_2;
      const v2r = g22r * PFA_C9_4 - g22i * s4, v2i = g22r * s4 + g22i * PFA_C9_4;
      t1r = v1r + v2r; t1i = v1i + v2i; t2r = v1r - v2r; t2i = v1i - v2i;
      idx = outMap[o + 2]; re[idx] = g02r + t1r; im[idx] = g02i + t1i;
      mr = g02r - 0.5 * t1r; mi = g02i - 0.5 * t1i;
      idx = outMap[o + 5]; re[idx] = mr - sq * t2i; im[idx] = mi + sq * t2r;
      idx = outMap[o + 8]; re[idx] = mr + sq * t2i; im[idx] = mi - sq * t2r;
    }
  }

  if (inverse && !skipInverseScale) {
    const invN = 1.0 / N;
    for (let i = 0; i < N; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

/**
 * In-place smooth FFT / IFFT supporting power-of-2 and M * 2^k (M in {3, 5, 9}) via zero-twiddle PFA.
 */
export function fftSmooth(re, im, inverse = false, skipInverseScale = false) {
  const n = re.length;
  if (n <= 1) return;
  const plan = getPfaPlan(n);
  if (!plan) {
    fftRadix2(re, im, inverse, skipInverseScale);
    return;
  }
  const { M, P, stride, inBitRevMap, bufRe, bufIm } = plan;
  if (stride === P) {
    for (let i = 0; i < n; i++) {
      const idx = inBitRevMap[i];
      bufRe[i] = re[idx];
      bufIm[i] = im[idx];
    }
  } else {
    for (let m = 0; m < M; m++) {
      const srcBase = m * P;
      const dstBase = m * stride;
      for (let p = 0; p < P; p++) {
        const idx = inBitRevMap[srcBase + p];
        bufRe[dstBase + p] = re[idx];
        bufIm[dstBase + p] = im[idx];
      }
    }
  }
  fftPfaFromPreGathered(re, im, plan, inverse, skipInverseScale);
}

/**
 * Anti-aliased windowed-sinc resampler from arbitrary hardware sample rate to 22050 Hz.
 * Uses pre-normalized rational polyphase FIR tables for all standard sample rates
 * (48k, 44.1k, 96k, 32k, 16k -> 22.05kHz) and falls back to interpolated LUT otherwise.
 */
const sincLutCache = new Map();
const polyphaseCache = new Map();

function gcdInt(a, b) {
  a = Math.abs(a | 0);
  b = Math.abs(b | 0);
  while (b !== 0) {
    const t = a % b;
    a = b;
    b = t;
  }
  return a || 1;
}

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
  entry = { halfWidth, lut, lutSteps, scale, cutoff };
  sincLutCache.set(key, entry);
  return entry;
}

function getPolyphaseTable(inputSr, targetSr) {
  const rIn = Math.round(inputSr);
  const rOut = Math.round(targetSr);
  if (Math.abs(inputSr - rIn) > 1e-6 || Math.abs(targetSr - rOut) > 1e-6) return null;

  const g = gcdInt(rIn, rOut);
  const down = rIn / g;
  const up = rOut / g;
  if (up > 512) return null;

  const key = `${down}:${up}`;
  let entry = polyphaseCache.get(key);
  if (entry) return entry;

  const ratio = down / up;
  const cutoff = ratio > 1.0 ? 0.45 / ratio : 0.45;
  const halfWidth = ratio > 1.0 ? Math.min(24, Math.max(8, Math.ceil(6 * ratio))) : 8;
  const taps = halfWidth * 2;
  const twoPiCutoff = 2.0 * Math.PI * cutoff;
  const invHalfWidth = 1.0 / halfWidth;

  // Store both normalized coefficients (for fast interior dot products) and raw coefficients
  // (for exact edge-renormalized boundary samples).
  const normCoeffs = new Float32Array(up * taps);
  const rawCoeffs = new Float32Array(up * taps);

  for (let ph = 0; ph < up; ph++) {
    const frac = ph / up;
    const off = ph * taps;
    let wSum = 0.0;
    for (let k = 0; k < taps; k++) {
      const adx = Math.abs(k - halfWidth + 1 - frac);
      let w = 0.0;
      if (adx < halfWidth) {
        if (adx < 1e-12) {
          w = 2.0 * cutoff;
        } else {
          const sinc = Math.sin(twoPiCutoff * adx) / (Math.PI * adx);
          const win = 0.54 + 0.46 * Math.cos(Math.PI * adx * invHalfWidth);
          w = sinc * win;
        }
      }
      rawCoeffs[off + k] = w;
      wSum += w;
    }
    const invW = wSum > 1e-8 ? 1.0 / wSum : 0.0;
    for (let k = 0; k < taps; k++) {
      normCoeffs[off + k] = rawCoeffs[off + k] * invW;
    }
  }

  entry = {
    up,
    down,
    stepInt: Math.floor(down / up),
    stepRem: down % up,
    halfWidth,
    taps,
    normCoeffs,
    rawCoeffs,
  };
  polyphaseCache.set(key, entry);
  return entry;
}

export function resampleToTarget(input, inputSr, targetSr = TARGET_SR) {
  if (!input || input.length === 0) return new Float32Array(0);
  if (Math.abs(inputSr - targetSr) < 1.0) {
    return input instanceof Float32Array ? input.slice() : Float32Array.from(input);
  }

  const ratio = inputSr / targetSr;
  const inLen = input.length;
  const outLen = Math.max(1, Math.floor(inLen / ratio));
  const out = new Float32Array(outLen);

  // Fast exact rational polyphase path (covers 48k, 44.1k, 96k, 32k, 16k -> 22.05kHz)
  const poly = getPolyphaseTable(inputSr, targetSr);
  if (poly) {
    const { up, stepInt, stepRem, halfWidth, taps, normCoeffs, rawCoeffs } = poly;
    const safeStartMin = halfWidth - 1;
    const safeEndMax = inLen - 1 - halfWidth;

    let base = 0;
    let rem = 0;
    for (let i = 0; i < outLen; i++) {
      const pOff = rem * taps;
      if (base >= safeStartMin && base <= safeEndMax) {
        const start = base - halfWidth + 1;
        let sum = 0.0;
        let k = 0;
        // 4x unrolled inner loop
        const lim4 = taps - 3;
        for (; k < lim4; k += 4) {
          sum +=
            input[start + k] * normCoeffs[pOff + k] +
            input[start + k + 1] * normCoeffs[pOff + k + 1] +
            input[start + k + 2] * normCoeffs[pOff + k + 2] +
            input[start + k + 3] * normCoeffs[pOff + k + 3];
        }
        for (; k < taps; k++) {
          sum += input[start + k] * normCoeffs[pOff + k];
        }
        out[i] = sum;
      } else {
        const jOrigin = base - halfWidth + 1;
        const kStart = jOrigin < 0 ? -jOrigin : 0;
        const kEnd = jOrigin + taps > inLen ? inLen - jOrigin : taps;
        let sum = 0.0;
        let wSum = 0.0;
        for (let k = kStart; k < kEnd; k++) {
          const w = rawCoeffs[pOff + k];
          sum += input[jOrigin + k] * w;
          wSum += w;
        }
        out[i] = wSum > 1e-8 ? sum / wSum : 0.0;
      }

      base += stepInt;
      rem += stepRem;
      if (rem >= up) {
        rem -= up;
        base++;
      }
    }
    return out;
  }

  // General arbitrary-ratio LUT fallback
  const { halfWidth, lut, lutSteps, scale } = getSincLut(ratio);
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

// --- Precomputed Hann window, STFT work buffers, and semitone-spaced CQT-like filterbanks ---
// Quarter-tone tuning bank phases covering [-0.5, +0.5] semitones with <= 12.5 cents max error.
// Phase 0 (0.0 st = A=440 Hz) is preferred unless another phase improves mean melody chroma
// sharpness sum(c^2)/sum(c)^2 by >= 6.5% (leaving normal A=440 clips bit-identical even in short
// 10 s live windows, while cleanly catching truly detuned recordings >= ~35-50 cents off).
const TUNING_SHIFTS = [0.0, 0.25, 0.5, -0.25];
const TUNING_SHARP_GATE = 1.065;
const TUNING_LIVE_KEEP = 1.04;
const TUNING_LIVE_HYST = 1.015;
let cachedStftAssets = null;

function buildChromaFilterbank(minMidi, maxMidi, sr, nFft, applyPreemphasis, tuningShift = 0.0) {
  const numBins = N_BINS;
  const accum = Array.from({ length: 12 }, () => new Float64Array(numBins));
  const binHz = sr / nFft;

  for (let midi = minMidi; midi <= maxMidi; midi++) {
    const pc = ((midi % 12) + 12) % 12;
    const mShift = midi + tuningShift;
    const fCenter = 440.0 * Math.pow(2.0, (mShift - 69) / 12.0);
    const fLow = 440.0 * Math.pow(2.0, (mShift - 69 - 0.5) / 12.0);
    const fHigh = 440.0 * Math.pow(2.0, (mShift - 69 + 0.5) / 12.0);
    const bwHz = Math.max(fHigh - fLow, binHz * 1.1);
    const sigmaHz = bwHz * 0.42;

    const kStart = Math.max(1, Math.floor((fCenter - 2.6 * sigmaHz) / binHz));
    const kEnd = Math.min(numBins - 1, Math.ceil((fCenter + 2.6 * sigmaHz) / binHz));

    let normSq = 0.0;
    const tmp = [];
    for (let k = kStart; k <= kEnd; k++) {
      const f = k * binHz;
      const z = (f - fCenter) / sigmaHz;
      const w = Math.exp(-0.5 * z * z);
      tmp.push([k, w]);
      normSq += w * w;
    }
    if (normSq <= 1e-12) continue;
    const invNorm = 1.0 / Math.sqrt(normSq);
    for (let i = 0; i < tmp.length; i++) {
      const k = tmp[i][0];
      let w = tmp[i][1] * invNorm;
      if (applyPreemphasis) {
        // Magnitude response of H(z) = 1 - 0.97 z^-1
        const omega = (2.0 * Math.PI * k) / nFft;
        const reH = 1.0 - 0.97 * Math.cos(omega);
        const imH = 0.97 * Math.sin(omega);
        w *= Math.sqrt(reH * reH + imH * imH);
      }
      accum[pc][k] += w;
    }
  }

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

  // 4 quarter-tone tuning phases: C2..B6 (full) and C4..B6 with pre-emphasis (melody register)
  const banksAll = TUNING_SHIFTS.map((sh) => buildChromaFilterbank(36, 95, TARGET_SR, N_FFT, false, sh));
  const banksMel = TUNING_SHIFTS.map((sh) => buildChromaFilterbank(60, 95, TARGET_SR, N_FFT, true, sh));
  const bankAll = banksAll[0];
  const bankMel = banksMel[0];

  const stftRe = new Float64Array(N_FFT);
  const stftIm = new Float64Array(N_FFT);

  cachedStftAssets = { hann, bankAll, bankMel, banksAll, banksMel, stftRe, stftIm };
  return cachedStftAssets;
}

/**
 * Fill one windowed STFT frame into `dst` (Float64Array of length N_FFT) from `y` starting at `start`.
 */
function fillWindowedFrame(y, yLen, start, hann, dst) {
  if (start >= 0 && start + N_FFT <= yLen) {
    for (let i = 0; i < N_FFT; i++) {
      dst[i] = y[start + i] * hann[i];
    }
  } else {
    dst.fill(0);
    const i0 = start < 0 ? -start : 0;
    const i1 = start + N_FFT > yLen ? yLen - start : N_FFT;
    for (let i = i0; i < i1; i++) {
      dst[i] = y[start + i] * hann[i];
    }
  }
}

/**
 * Compute band-limited magnitude spectrogram (bins 0..MAX_MUSICAL_BIN x nFrames)
 * using 2-for-1 real FFT packing (2 frames per single complex FFT).
 * Stored frame-major: mag[t * nBins + k].
 */
function computeStftMagnitude(y) {
  const { hann, stftRe: re, stftIm: im } = getStftAssets();
  const nBins = N_BINS;
  const pad = N_FFT >> 1;
  const yLen = y.length;
  const nFrames = Math.max(1, Math.floor(yLen / HOP_LENGTH) + 1);
  const mag = new Float32Array(nFrames * nBins);

  let t = 0;
  for (; t + 1 < nFrames; t += 2) {
    fillWindowedFrame(y, yLen, t * HOP_LENGTH - pad, hann, re);
    fillWindowedFrame(y, yLen, (t + 1) * HOP_LENGTH - pad, hann, im);
    fftRadix2(re, im, false);

    const off0 = t * nBins;
    const off1 = off0 + nBins;
    mag[off0] = Math.abs(re[0]);
    mag[off1] = Math.abs(im[0]);

    for (let k = 1; k < nBins; k++) {
      const kn = N_FFT - k;
      const rk = re[k];
      const ik = im[k];
      const rn = re[kn];
      const ineg = im[kn];
      const r0 = 0.5 * (rk + rn);
      const i0 = 0.5 * (ik - ineg);
      const r1 = 0.5 * (ik + ineg);
      const i1 = 0.5 * (rn - rk);
      mag[off0 + k] = Math.sqrt(r0 * r0 + i0 * i0);
      mag[off1 + k] = Math.sqrt(r1 * r1 + i1 * i1);
    }
  }

  // Remaining odd frame
  if (t < nFrames) {
    fillWindowedFrame(y, yLen, t * HOP_LENGTH - pad, hann, re);
    im.fill(0);
    fftRadix2(re, im, false);
    const off = t * nBins;
    for (let k = 0; k < nBins; k++) {
      const rk = re[k];
      const ik = im[k];
      mag[off + k] = Math.sqrt(rk * rk + ik * ik);
    }
  }

  return { mag, nFrames, nBins };
}

/**
 * Compute sliding-window median over a contiguous 1D Float32 slice `src[0..len-1]`
 * with half-window `half`, writing results to `dst[0..len-1]`.
 * Uses O(kernel) single-pass sorted-window delete+insert instead of O(kernel^2) full sort.
 */
function slidingMedian1D(src, len, half, dst, win) {
  let wLen = 0;
  const initEnd = Math.min(len - 1, half);
  for (let i = 0; i <= initEnd; i++) {
    const v = src[i];
    let p = wLen - 1;
    while (p >= 0 && win[p] > v) {
      win[p + 1] = win[p];
      p--;
    }
    win[p + 1] = v;
    wLen++;
  }

  let prevLo = 0;
  let prevHi = initEnd;
  {
    const mid = wLen >> 1;
    dst[0] = (wLen & 1) === 1 ? win[mid] : 0.5 * (win[mid - 1] + win[mid]);
  }

  const fullStart = half + 1;
  const fullEnd = len - 1 - half;

  // Growing prefix (window expands on the right)
  const growEnd = Math.min(len - 1, half);
  for (let i = 1; i <= growEnd; i++) {
    const hi = Math.min(len - 1, i + half);
    if (hi > prevHi) {
      const v = src[hi];
      let p = wLen - 1;
      while (p >= 0 && win[p] > v) {
        win[p + 1] = win[p];
        p--;
      }
      win[p + 1] = v;
      wLen++;
      prevHi = hi;
    }
    const mid = wLen >> 1;
    dst[i] = (wLen & 1) === 1 ? win[mid] : 0.5 * (win[mid - 1] + win[mid]);
  }

  // Interior fast path: window size is constant (2*half + 1, odd), one-pass replace
  if (fullStart <= fullEnd) {
    const mid = half;
    const lastIdx = wLen - 1;
    for (let i = fullStart; i <= fullEnd; i++) {
      const oldVal = src[i - half - 1];
      const newVal = src[i + half];
      if (oldVal !== newVal) {
        // Locate oldVal in small sorted array (len <= 17)
        let pos = 0;
        while (pos < lastIdx && win[pos] !== oldVal) pos++;
        if (newVal > oldVal) {
          while (pos < lastIdx && win[pos + 1] < newVal) {
            win[pos] = win[pos + 1];
            pos++;
          }
          win[pos] = newVal;
        } else {
          while (pos > 0 && win[pos - 1] > newVal) {
            win[pos] = win[pos - 1];
            pos--;
          }
          win[pos] = newVal;
        }
      }
      dst[i] = win[mid];
    }
    prevLo = fullEnd - half;
    prevHi = fullEnd + half;
  }

  // Shrinking suffix (window shrinks on the left; handles short len < 2*half+1 too)
  const tailStart = Math.max(growEnd + 1, fullEnd + 1);
  for (let i = tailStart; i < len; i++) {
    const lo = Math.max(0, i - half);
    const hi = Math.min(len - 1, i + half);
    if (lo > prevLo && hi > prevHi) {
      const oldVal = src[prevLo];
      const newVal = src[hi];
      if (oldVal !== newVal) {
        let pos = 0;
        const lastIdx = wLen - 1;
        while (pos < lastIdx && win[pos] !== oldVal) pos++;
        if (newVal > oldVal) {
          while (pos < lastIdx && win[pos + 1] < newVal) {
            win[pos] = win[pos + 1];
            pos++;
          }
          win[pos] = newVal;
        } else {
          while (pos > 0 && win[pos - 1] > newVal) {
            win[pos] = win[pos - 1];
            pos--;
          }
          win[pos] = newVal;
        }
      }
      prevLo = lo;
      prevHi = hi;
    } else {
      if (lo > prevLo) {
        const oldVal = src[prevLo];
        let pos = 0;
        while (pos < wLen - 1 && win[pos] !== oldVal) pos++;
        for (let m = pos; m < wLen - 1; m++) win[m] = win[m + 1];
        wLen--;
        prevLo = lo;
      }
      if (hi > prevHi) {
        const newVal = src[hi];
        let p = wLen - 1;
        while (p >= 0 && win[p] > newVal) {
          win[p + 1] = win[p];
          p--;
        }
        win[p + 1] = newVal;
        wLen++;
        prevHi = hi;
      }
    }
    const mid = wLen >> 1;
    dst[i] = (wLen & 1) === 1 ? win[mid] : 0.5 * (win[mid - 1] + win[mid]);
  }
}

/**
 * Insertion-sort median over small scratch buffer (used by StreamingAudioExtractor for single-frame updates).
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
 * Uses cache-tiled column extraction + one-pass sliding-window median + in-place Wiener mask
 * (eliminating percMed & separate output buffer allocations).
 * Returns harmonic magnitude spectrogram with identical layout [t * nBins + k].
 */
function hpssHarmonicMagnitude(mag, nFrames, nBins, kernelTime = HPSS_KERNEL_T, kernelFreq = HPSS_KERNEL_F) {
  if (nFrames < 5) return mag;

  const halfT = kernelTime >> 1;
  const halfF = kernelFreq >> 1;
  const out = new Float32Array(nFrames * nBins); // holds harmMed first, then overwritten in-place with harmonic mag
  const win = new Float32Array(Math.max(kernelTime, kernelFreq));

  // 1. Horizontal (time) median in cache-friendly 16-bin tiles (1 cache line = 16 floats)
  const TILE = 16;
  const tileSrc = new Float32Array(TILE * nFrames);
  const tileDst = new Float32Array(nFrames);

  for (let k0 = 0; k0 < nBins; k0 += TILE) {
    const cols = Math.min(TILE, nBins - k0);
    // Gather `cols` contiguous frequency bins per frame into column-major tile
    for (let t = 0; t < nFrames; t++) {
      const mOff = t * nBins + k0;
      for (let c = 0; c < cols; c++) {
        tileSrc[c * nFrames + t] = mag[mOff + c];
      }
    }
    // Sliding median along each contiguous column, scatter into `out`
    for (let c = 0; c < cols; c++) {
      const colView = tileSrc.subarray(c * nFrames, (c + 1) * nFrames);
      slidingMedian1D(colView, nFrames, halfT, tileDst, win);
      const k = k0 + c;
      for (let t = 0; t < nFrames; t++) {
        out[t * nBins + k] = tileDst[t];
      }
    }
  }

  // 2. Vertical (frequency) sliding median + fused in-place Wiener soft mask (power=2)
  const percRow = new Float32Array(nBins);
  for (let t = 0; t < nFrames; t++) {
    const off = t * nBins;
    const rowView = mag.subarray(off, off + nBins);
    slidingMedian1D(rowView, nBins, halfF, percRow, win);
    for (let k = 0; k < nBins; k++) {
      const h = out[off + k];
      const p = percRow[k];
      const h2 = h * h;
      const denom = h2 + p * p;
      out[off + k] = denom > 1e-12 ? mag[off + k] * (h2 / denom) : 0.0;
    }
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

/**
 * Compute CENS-compressed copy of raw pitch-major chroma without recomputing filterbank projection.
 */
function censCompressChroma(rawChroma, nFrames) {
  const out = new Float32Array(12 * nFrames);
  for (let t = 0; t < nFrames; t++) {
    let l1 = 0.0;
    for (let p = 0; p < 12; p++) l1 += rawChroma[p * nFrames + t];
    if (l1 > 1e-8) {
      const invL1 = 1.0 / l1;
      for (let p = 0; p < 12; p++) {
        out[p * nFrames + t] = Math.sqrt(rawChroma[p * nFrames + t] * invL1);
      }
    }
  }
  return out;
}

/**
 * O(T) sliding-sum edge-clamped uniform filter along time axis of pitch-major chroma [12 * nFrames].
 */
export function uniformFilterTime(chroma, nFrames, size = 5) {
  if (size <= 1 || nFrames < 2) return chroma.slice();
  const out = new Float32Array(12 * nFrames);
  const half = size >> 1;
  const winLen = 2 * half + 1;
  const invW = 1.0 / winLen;

  for (let p = 0; p < 12; p++) {
    const base = p * nFrames;
    let sum = 0.0;
    for (let d = -half; d <= half; d++) {
      const idx = d < 0 ? 0 : d >= nFrames ? nFrames - 1 : d;
      sum += chroma[base + idx];
    }
    out[base] = sum * invW;

    for (let t = 1; t < nFrames; t++) {
      const remIdx = t - half - 1;
      const addIdx = t + half;
      const remVal = chroma[base + (remIdx < 0 ? 0 : remIdx)];
      const addVal = chroma[base + (addIdx >= nFrames ? nFrames - 1 : addIdx)];
      sum += addVal - remVal;
      out[base + t] = sum * invW;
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
 * Remove broadband DC chroma floor (`alpha * mean_p(x)`) per frame and L2-renormalize.
 * Eliminates the flat spectral-floor bias toward high-L1 (dense-chord) MIDI templates
 * without shifting the cosine-similarity scale or breaking frame-wise locality.
 */
function centerFloorChroma(chroma, nFrames, alpha = 0.75) {
  const out = new Float32Array(12 * nFrames);
  const scale = alpha / 12.0;
  for (let t = 0; t < nFrames; t++) {
    let sum = 0.0;
    for (let p = 0; p < 12; p++) sum += chroma[p * nFrames + t];
    const floor = sum * scale;
    let sumSq = 0.0;
    for (let p = 0; p < 12; p++) {
      const v = chroma[p * nFrames + t] - floor;
      out[p * nFrames + t] = v;
      sumSq += v * v;
    }
    if (sumSq > 1e-12) {
      const inv = 1.0 / Math.sqrt(sumSq);
      for (let p = 0; p < 12; p++) out[p * nFrames + t] *= inv;
    }
  }
  return out;
}

/**
 * Shared post-projection feature assembly from raw harmonic chroma arrays
 * (rawCqt = bankAll linear, rawAll = bankAll CENS, rawMel = bankMel linear).
 */
function finalizeFeaturesFromRawChroma(rawAll, rawMel, rawCqt, nFrames, durationSec, contrastSec = 0.75) {
  // 1. Full harmonic CENS-style chroma (all_corr)
  const smoothAll = uniformFilterTime(rawAll, nFrames, 5);
  const pooledAll = pool2d(normalizeFramewise(smoothAll, nFrames), nFrames, POOL);
  const allCorrBase = normalizeFramewise(pooledAll.data, pooledAll.frames);

  // 2. Melody-register pre-emphasized chroma (melody_corr)
  const smoothMel = uniformFilterTime(rawMel, nFrames, 5);
  const pooledMel = pool2d(normalizeFramewise(smoothMel, nFrames), nFrames, POOL);
  const melodyCorrBase = normalizeFramewise(pooledMel.data, pooledMel.frames);

  // 3. Local-contrast (chord/formant-suppressed) melody chroma (computed before pitch-floor centering)
  const frames = Math.min(pooledAll.frames, pooledMel.frames);
  const contrastWin = Math.max(5, Math.round(contrastSec * POOLED_FPS) | 1);
  const melodyContrast = localContrastChroma(melodyCorrBase, frames, contrastWin);

  // Remove per-frame broadband chroma floor so dense MIDI templates do not gain DC noise bias
  const allCorr = centerFloorChroma(allCorrBase, pooledAll.frames, 0.75);
  const melodyCorr = centerFloorChroma(melodyCorrBase, pooledMel.frames, 0.75);

  // 4. Top-K=3 masked pooled CQT-like chroma for fast Stage 2 DTW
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

/**
 * Extract all audio features needed by matcher.js from raw mono PCM at any sample rate.
 *
 * @param {Float32Array} pcmMono
 * @param {number} inputSr
 * @param {object} [opts]
 * @returns {{ allCorr: Float32Array, melodyCorr: Float32Array, melodyContrast: Float32Array, dtwChroma: Float32Array, frames: number, durationSec: number }}
 */
function selectTuningPhase(sharpSums, sharpCounts, prevQ = -1) {
  let bestQ = 0;
  let bestMean = sharpCounts[0] > 0 ? sharpSums[0] / sharpCounts[0] : 0.0;
  const mean0 = bestMean;
  const means = [mean0, 0.0, 0.0, 0.0];
  for (let q = 1; q < 4; q++) {
    const m = sharpCounts[q] > 0 ? sharpSums[q] / sharpCounts[q] : 0.0;
    means[q] = m;
    if (m > bestMean) {
      bestMean = m;
      bestQ = q;
    }
  }
  if (bestQ !== 0 && bestMean < mean0 * TUNING_SHARP_GATE) {
    // Schmitt trigger: stay on an already-locked detuned phase only while it still beats A=440
    // by TUNING_LIVE_KEEP; otherwise immediately return to standard A=440 (phase 0).
    if (prevQ > 0 && prevQ < 4 && means[prevQ] >= mean0 * TUNING_LIVE_KEEP) {
      return prevQ;
    }
    return 0;
  }
  if (prevQ > 0 && prevQ < 4 && bestQ !== prevQ) {
    const prevMean = means[prevQ];
    if (prevMean >= mean0 * TUNING_LIVE_KEEP && means[bestQ] < prevMean * TUNING_LIVE_HYST) {
      return prevQ;
    }
  }
  return bestQ;
}

export function extractAudioFeaturesJS(pcmMono, inputSr, opts = {}) {
  const useHpss = opts.useHpss !== false;
  const contrastSec = opts.contrastSec ?? 0.75;
  const adaptiveTuning = opts.adaptiveTuning !== false;

  const y = resampleToTarget(pcmMono, inputSr, TARGET_SR);
  const durationSec = y.length / TARGET_SR;

  const { mag, nFrames, nBins } = computeStftMagnitude(y);
  const hMag = useHpss ? hpssHarmonicMagnitude(mag, nFrames, nBins, HPSS_KERNEL_T, HPSS_KERNEL_F) : mag;

  const { banksAll, banksMel } = getStftAssets();

  let bestQ = 0;
  let rawMel;
  if (adaptiveTuning) {
    const mels = new Array(4);
    const sharpSums = new Float64Array(4);
    const sharpCounts = new Int32Array(4);
    for (let q = 0; q < 4; q++) {
      const m = projectChroma(hMag, nFrames, nBins, banksMel[q], false);
      mels[q] = m;
      let s = 0.0;
      let cnt = 0;
      for (let t = 0; t < nFrames; t++) {
        let s1 = 0.0;
        let s2 = 0.0;
        for (let p = 0; p < 12; p++) {
          const v = m[p * nFrames + t];
          s1 += v;
          s2 += v * v;
        }
        if (s1 > 1e-4) {
          s += s2 / (s1 * s1);
          cnt++;
        }
      }
      sharpSums[q] = s;
      sharpCounts[q] = cnt;
    }
    bestQ = selectTuningPhase(sharpSums, sharpCounts);
    rawMel = mels[bestQ];
  } else {
    rawMel = projectChroma(hMag, nFrames, nBins, banksMel[0], false);
  }

  // Project bankAll ONCE for the selected tuning phase and derive CENS rawAll directly.
  const rawCqt = projectChroma(hMag, nFrames, nBins, banksAll[bestQ], false);
  const rawAll = censCompressChroma(rawCqt, nFrames);

  const feat = finalizeFeaturesFromRawChroma(rawAll, rawMel, rawCqt, nFrames, durationSec, contrastSec);
  feat.tuningShift = TUNING_SHIFTS[bestQ];
  return feat;
}

/**
 * Incremental streaming DSP extractor for real-time Web Worker audio ingestion.
 *
 * Resamples, computes 2-for-1 STFT magnitudes, frequency-median percussive estimates,
 * and committed HPSS + chroma projections incrementally as PCM chunks arrive.
 * Keeps peak RAM under ~1 MB even for 120s continuous sessions and reduces both
 * ANALYZE_PARTIAL and ANALYZE_FINAL DSP latency to a few milliseconds while matching
 * extractAudioFeaturesJS() numerically.
 */
export class StreamingAudioExtractor {
  constructor(inputSr, rollingMaxSec = 120, contrastSec = 0.75) {
    this.inputSr = inputSr || 48000;
    this.rollingMaxSec = Math.max(6, rollingMaxSec || 120);
    this.contrastSec = contrastSec;
    this.isIdentitySr = Math.abs(this.inputSr - TARGET_SR) < 1.0;
    this.ratio = this.inputSr / TARGET_SR;
    this.poly = this.isIdentitySr ? null : getPolyphaseTable(this.inputSr, TARGET_SR);
    this.sincLut = !this.isIdentitySr && !this.poly ? getSincLut(this.ratio) : null;
    this.halfWidth = this.isIdentitySr
      ? 0
      : this.poly
      ? this.poly.halfWidth
      : this.sincLut.halfWidth;

    // Input PCM tail buffer (only keeps unprocessed input + halfWidth lookbehind)
    this.inBuf = new Float32Array(16384);
    this.inLen = 0;
    this.inOffset = 0; // global input sample index corresponding to inBuf[0]
    this.totalInputSamples = 0;

    // Resampler output cursor
    this.resampOutCount = 0;
    this.resampBase = 0;
    this.resampRem = 0;

    // 22050 Hz PCM sliding window for STFT (seeded with pad = N_FFT/2 leading zeros)
    this.pad = N_FFT >> 1;
    this.yBuf = new Float32Array(16384);
    this.yLen = this.pad; // first `pad` entries are 0.0
    this.yOffset = 0; // logical index of yBuf[0] (logical idx `pad + i` === y[i])
    this.nextStftFrame = 0;

    // Recent STFT magnitudes & per-frame frequency medians for HPSS time window
    this.stftRingCap = 64;
    this.magRing = new Float32Array(this.stftRingCap * N_BINS);
    this.percRing = new Float32Array(this.stftRingCap * N_BINS);
    this.stftTotalFrames = 0; // total STFT frames pushed into magRing
    this.hpssCommittedFrames = 0; // frames whose HPSS + chroma are permanently finalized

    // Committed frame-major chroma ring buffers for all 4 quarter-tone tuning phases
    // (rawAll is derived on snapshot via sqrt(rawCqt/L1), keeping 120s RAM under ~4 MB).
    const maxStftFrames = Math.ceil((this.rollingMaxSec * TARGET_SR) / HOP_LENGTH) + 32;
    this.chromaCap = maxStftFrames;
    this.rawCqtRings = Array.from({ length: 4 }, () => new Float32Array(this.chromaCap * 12));
    this.rawMelRings = Array.from({ length: 4 }, () => new Float32Array(this.chromaCap * 12));
    this.sharpRings = Array.from({ length: 4 }, () => new Float32Array(this.chromaCap));
    this.chromaHead = 0;
    this.chromaCount = 0;
    this._lastLiveTuningQ = -1;

    // Lightweight per-chunk energy log for O(chunks) RMS silence check over any trailing window
    this.rmsChunks = [];
    this.rmsTotalSamples = 0;
    this.maxRmsSamples = Math.round(this.inputSr * this.rollingMaxSec);

    // Scratch buffers reused across chunks
    this._hpssScratch = new Float32Array(HPSS_KERNEL_T);
    this._percWin = new Float32Array(HPSS_KERNEL_F);
    this._hMagFrame = new Float32Array(N_BINS);
    // Incremental O(K) sorted sliding-window buffer for committed time-axis HPSS median (N_BINS * 17 = ~31 KB)
    this._hpssTimeWin = new Float32Array(N_BINS * HPSS_KERNEL_T);
    this._hpssTimeReady = false;
    this._tmpMag0 = new Float32Array(N_BINS);
    this._tmpMag1 = new Float32Array(N_BINS);
  }

  get totalDurationSec() {
    return this.totalInputSamples / Math.max(this.inputSr, 1);
  }

  /**
   * Compute RMS loudness over the latest `windowSec` seconds (0 = entire retained rolling window).
   */
  getTailRms(windowSec = 0) {
    if (this.rmsChunks.length === 0 || this.rmsTotalSamples === 0) return 0.0;
    const limit =
      windowSec > 0
        ? Math.min(this.rmsTotalSamples, Math.round(this.inputSr * windowSec))
        : this.rmsTotalSamples;
    let remaining = limit;
    let sqSum = 0.0;
    let counted = 0;
    for (let i = this.rmsChunks.length - 1; i >= 0 && remaining > 0; i--) {
      const c = this.rmsChunks[i];
      if (c.samples <= remaining) {
        sqSum += c.sqSum;
        counted += c.samples;
        remaining -= c.samples;
      } else {
        const frac = remaining / c.samples;
        sqSum += c.sqSum * frac;
        counted += remaining;
        remaining = 0;
      }
    }
    return counted > 0 ? Math.sqrt(sqSum / counted) : 0.0;
  }

  _ensureInCap(needed) {
    if (needed <= this.inBuf.length) return;
    let cap = this.inBuf.length;
    while (cap < needed) cap <<= 1;
    const next = new Float32Array(cap);
    next.set(this.inBuf.subarray(0, this.inLen), 0);
    this.inBuf = next;
  }

  _ensureYCap(needed) {
    if (needed <= this.yBuf.length) return;
    let cap = this.yBuf.length;
    while (cap < needed) cap <<= 1;
    const next = new Float32Array(cap);
    next.set(this.yBuf.subarray(0, this.yLen), 0);
    this.yBuf = next;
  }

  /**
   * Ingest a new raw mono PCM chunk at native `inputSr` and advance incremental DSP.
   */
  pushChunk(pcm) {
    if (!pcm || pcm.length === 0) return;

    // 1. Update rolling RMS log (subsampled by 4, matching worker.js)
    let sq = 0.0;
    let nSub = 0;
    for (let i = 0; i < pcm.length; i += 4) {
      const v = pcm[i];
      sq += v * v;
      nSub++;
    }
    const estSqSum = nSub > 0 ? (sq / nSub) * pcm.length : 0.0;
    this.rmsChunks.push({ samples: pcm.length, sqSum: estSqSum });
    this.rmsTotalSamples += pcm.length;
    while (this.rmsTotalSamples > this.maxRmsSamples && this.rmsChunks.length > 1) {
      const excess = this.rmsTotalSamples - this.maxRmsSamples;
      if (this.rmsChunks[0].samples <= excess) {
        this.rmsTotalSamples -= this.rmsChunks[0].samples;
        this.rmsChunks.shift();
      } else {
        const keepFrac = (this.rmsChunks[0].samples - excess) / this.rmsChunks[0].samples;
        this.rmsChunks[0].samples -= excess;
        this.rmsChunks[0].sqSum *= keepFrac;
        this.rmsTotalSamples -= excess;
      }
    }

    // 2. Append to input tail buffer & advance resampler as far as fully determined
    this._ensureInCap(this.inLen + pcm.length);
    this.inBuf.set(pcm, this.inLen);
    this.inLen += pcm.length;
    this.totalInputSamples += pcm.length;

    this._advanceResampler();
    this._advanceStft();
    this._commitReadyHpssFrames();
  }

  _advanceResampler() {
    if (this.isIdentitySr) {
      if (this.inLen > 0) {
        this._ensureYCap(this.yLen + this.inLen);
        this.yBuf.set(this.inBuf.subarray(0, this.inLen), this.yLen);
        this.yLen += this.inLen;
        this.resampOutCount += this.inLen;
        this.inOffset += this.inLen;
        this.inLen = 0;
      }
      return;
    }

    const hw = this.halfWidth;
    const globalEnd = this.inOffset + this.inLen;

    if (this.poly) {
      const { up, stepInt, stepRem, taps, normCoeffs, rawCoeffs } = this.poly;
      // Reserve output space generously
      const estOut = Math.ceil(this.inLen / this.ratio) + 8;
      this._ensureYCap(this.yLen + estOut);

      while (this.resampBase + hw < globalEnd) {
        const base = this.resampBase;
        const pOff = this.resampRem * taps;
        const localBase = base - this.inOffset;

        if (base >= hw - 1) {
          const start = localBase - hw + 1;
          let sum = 0.0;
          let k = 0;
          const lim4 = taps - 3;
          for (; k < lim4; k += 4) {
            sum +=
              this.inBuf[start + k] * normCoeffs[pOff + k] +
              this.inBuf[start + k + 1] * normCoeffs[pOff + k + 1] +
              this.inBuf[start + k + 2] * normCoeffs[pOff + k + 2] +
              this.inBuf[start + k + 3] * normCoeffs[pOff + k + 3];
          }
          for (; k < taps; k++) {
            sum += this.inBuf[start + k] * normCoeffs[pOff + k];
          }
          this.yBuf[this.yLen++] = sum;
        } else {
          // Leading edge (first few samples where global index < 0 is clipped)
          const gOrigin = base - hw + 1;
          const kStart = gOrigin < 0 ? -gOrigin : 0;
          let sum = 0.0;
          let wSum = 0.0;
          for (let k = kStart; k < taps; k++) {
            const w = rawCoeffs[pOff + k];
            sum += this.inBuf[gOrigin + k - this.inOffset] * w;
            wSum += w;
          }
          this.yBuf[this.yLen++] = wSum > 1e-8 ? sum / wSum : 0.0;
        }

        this.resampOutCount++;
        this.resampBase += stepInt;
        this.resampRem += stepRem;
        if (this.resampRem >= up) {
          this.resampRem -= up;
          this.resampBase++;
        }
      }

      // Discard input samples older than next needed lookbehind
      const keepFromGlobal = Math.max(this.inOffset, this.resampBase - hw + 1);
      const drop = keepFromGlobal - this.inOffset;
      if (drop > 0) {
        this.inBuf.copyWithin(0, drop, this.inLen);
        this.inLen -= drop;
        this.inOffset += drop;
      }
      return;
    }

    // General LUT fallback
    const { lut, lutSteps, scale } = this.sincLut;
    const estOut = Math.ceil(this.inLen / this.ratio) + 8;
    this._ensureYCap(this.yLen + estOut);

    while (true) {
      const center = this.resampOutCount * this.ratio;
      const base = Math.floor(center);
      if (base + hw >= globalEnd) break;

      const gStart = Math.max(0, base - hw + 1);
      const gEnd = base + hw;
      let sum = 0.0;
      let wSum = 0.0;
      for (let g = gStart; g <= gEnd; g++) {
        const adx = Math.abs(g - center);
        const pos = adx * scale;
        if (pos >= lutSteps) continue;
        const idx = pos | 0;
        const frac = pos - idx;
        const w = lut[idx] + (lut[idx + 1] - lut[idx]) * frac;
        sum += this.inBuf[g - this.inOffset] * w;
        wSum += w;
      }
      this.yBuf[this.yLen++] = wSum > 1e-8 ? sum / wSum : 0.0;
      this.resampOutCount++;
    }

    const nextBase = Math.floor(this.resampOutCount * this.ratio);
    const keepFromGlobal = Math.max(this.inOffset, nextBase - hw + 1);
    const drop = keepFromGlobal - this.inOffset;
    if (drop > 0) {
      this.inBuf.copyWithin(0, drop, this.inLen);
      this.inLen -= drop;
      this.inOffset += drop;
    }
  }

  _pushStftFrame(frameIdx, magSrc, magOffset) {
    // Ensure we never overwrite an uncommitted HPSS frame in magRing
    const slot = frameIdx % this.stftRingCap;
    const dstOff = slot * N_BINS;
    this.magRing.set(magSrc.subarray(magOffset, magOffset + N_BINS), dstOff);
    const rowView = this.magRing.subarray(dstOff, dstOff + N_BINS);
    const percDst = this.percRing.subarray(dstOff, dstOff + N_BINS);
    slidingMedian1D(rowView, N_BINS, HPSS_HALF_F, percDst, this._percWin);
    this.stftTotalFrames = frameIdx + 1;
  }

  _advanceStft() {
    const yLogicalEnd = this.yOffset + this.yLen;
    // Count how many full N_FFT frames are completely available
    let readyCount = 0;
    while ((this.nextStftFrame + readyCount) * HOP_LENGTH + N_FFT <= yLogicalEnd) {
      readyCount++;
    }
    if (readyCount === 0) return;

    const { hann, stftRe: re, stftIm: im } = getStftAssets();
    const tmpMag0 = this._tmpMag0;
    const tmpMag1 = this._tmpMag1;

    let done = 0;
    while (done + 1 < readyCount) {
      const f0 = this.nextStftFrame + done;
      const f1 = f0 + 1;
      const off0 = f0 * HOP_LENGTH - this.yOffset;
      const off1 = f1 * HOP_LENGTH - this.yOffset;
      for (let i = 0; i < N_FFT; i++) {
        re[i] = this.yBuf[off0 + i] * hann[i];
        im[i] = this.yBuf[off1 + i] * hann[i];
      }
      fftRadix2(re, im, false);

      tmpMag0[0] = Math.abs(re[0]);
      tmpMag1[0] = Math.abs(im[0]);
      for (let k = 1; k < N_BINS; k++) {
        const kn = N_FFT - k;
        const rk = re[k], ik = im[k], rn = re[kn], ineg = im[kn];
        const r0 = 0.5 * (rk + rn), i0 = 0.5 * (ik - ineg);
        const r1 = 0.5 * (ik + ineg), i1 = 0.5 * (rn - rk);
        tmpMag0[k] = Math.sqrt(r0 * r0 + i0 * i0);
        tmpMag1[k] = Math.sqrt(r1 * r1 + i1 * i1);
      }

      this._pushStftFrame(f0, tmpMag0, 0);
      this._pushStftFrame(f1, tmpMag1, 0);
      done += 2;
      // Commit HPSS periodically so stftRingCap (64) can never overflow even on huge chunks
      if (this.stftTotalFrames - this.hpssCommittedFrames >= this.stftRingCap - 16) {
        this._commitReadyHpssFrames();
      }
    }

    if (done < readyCount) {
      const f0 = this.nextStftFrame + done;
      const off0 = f0 * HOP_LENGTH - this.yOffset;
      for (let i = 0; i < N_FFT; i++) {
        re[i] = this.yBuf[off0 + i] * hann[i];
        im[i] = 0.0;
      }
      fftRadix2(re, im, false);
      for (let k = 0; k < N_BINS; k++) {
        const rk = re[k], ik = im[k];
        tmpMag0[k] = Math.sqrt(rk * rk + ik * ik);
      }
      this._pushStftFrame(f0, tmpMag0, 0);
    }

    this.nextStftFrame += readyCount;

    // Compact consumed yBuf samples before the next STFT window start
    const nextStartLogical = this.nextStftFrame * HOP_LENGTH;
    const dropY = nextStartLogical - this.yOffset;
    if (dropY > 0) {
      if (dropY < this.yLen) {
        this.yBuf.copyWithin(0, dropY, this.yLen);
        this.yLen -= dropY;
      } else {
        this.yLen = 0;
      }
      this.yOffset += dropY;
    }
  }

  _projectSingleFrameAllPhases(hMag, cqtRings, melRings, sharpRings, frameIdx) {
    const { banksAll, banksMel } = getStftAssets();
    const dstOff = frameIdx * 12;
    for (let q = 0; q < 4; q++) {
      const bAll = banksAll[q];
      const bMel = banksMel[q];
      const dstCqt = cqtRings[q];
      const dstMel = melRings[q];
      for (let p = 0; p < 12; p++) {
        const { bins, weights } = bAll[p];
        let acc = 0.0;
        for (let i = 0; i < bins.length; i++) acc += hMag[bins[i]] * weights[i];
        dstCqt[dstOff + p] = acc;
      }
      let s1 = 0.0;
      let s2 = 0.0;
      for (let p = 0; p < 12; p++) {
        const { bins, weights } = bMel[p];
        let acc = 0.0;
        for (let i = 0; i < bins.length; i++) acc += hMag[bins[i]] * weights[i];
        dstMel[dstOff + p] = acc;
        s1 += acc;
        s2 += acc * acc;
      }
      sharpRings[q][frameIdx] = s1 > 1e-4 ? s2 / (s1 * s1) : -1.0;
    }
  }

  _commitReadyHpssFrames() {
    const scratch = this._hpssScratch;
    const hMag = this._hMagFrame;
    const magRing = this.magRing;
    const percRing = this.percRing;
    const timeWin = this._hpssTimeWin;
    const ringMask = this.stftRingCap - 1;

    // Frame `f` is permanently finalized once frame `f + HPSS_HALF_T` exists
    while (this.hpssCommittedFrames + HPSS_HALF_T < this.stftTotalFrames) {
      const f = this.hpssCommittedFrames;
      const fSlotOff = (f & ringMask) * N_BINS;

      if (f < HPSS_HALF_T) {
        // Growing prefix (f = 0..7): window has fewer than HPSS_KERNEL_T frames
        const t1 = f + HPSS_HALF_T;
        const count = t1 + 1;
        for (let k = 0; k < N_BINS; k++) {
          for (let ti = 0; ti <= t1; ti++) {
            scratch[ti] = magRing[(ti & ringMask) * N_BINS + k];
          }
          const h = smallMedian(scratch, count);
          const p = percRing[fSlotOff + k];
          const h2 = h * h;
          const denom = h2 + p * p;
          hMag[k] = denom > 1e-12 ? magRing[fSlotOff + k] * (h2 / denom) : 0.0;
        }
      } else if (!this._hpssTimeReady) {
        // First full-width frame (f === HPSS_HALF_T): seed persistent sorted window per bin
        const t0 = f - HPSS_HALF_T;
        const t1 = f + HPSS_HALF_T;
        for (let k = 0; k < N_BINS; k++) {
          const wOff = k * HPSS_KERNEL_T;
          let c = 0;
          for (let ti = t0; ti <= t1; ti++) {
            const v = magRing[(ti & ringMask) * N_BINS + k];
            let pos = c - 1;
            while (pos >= 0 && timeWin[wOff + pos] > v) {
              timeWin[wOff + pos + 1] = timeWin[wOff + pos];
              pos--;
            }
            timeWin[wOff + pos + 1] = v;
            c++;
          }
          const h = timeWin[wOff + HPSS_HALF_T];
          const p = percRing[fSlotOff + k];
          const h2 = h * h;
          const denom = h2 + p * p;
          hMag[k] = denom > 1e-12 ? magRing[fSlotOff + k] * (h2 / denom) : 0.0;
        }
        this._hpssTimeReady = true;
      } else {
        // Steady-state O(K) single-element replace per bin (eliminates O(K^2) sort per frame)
        const oldOff = ((f - HPSS_HALF_T - 1) & ringMask) * N_BINS;
        const newOff = ((f + HPSS_HALF_T) & ringMask) * N_BINS;
        const lastIdx = HPSS_KERNEL_T - 1;
        for (let k = 0; k < N_BINS; k++) {
          const wOff = k * HPSS_KERNEL_T;
          const oldVal = magRing[oldOff + k];
          const newVal = magRing[newOff + k];
          if (oldVal !== newVal) {
            let pos = 0;
            while (pos < lastIdx && timeWin[wOff + pos] !== oldVal) pos++;
            if (newVal > oldVal) {
              while (pos < lastIdx && timeWin[wOff + pos + 1] < newVal) {
                timeWin[wOff + pos] = timeWin[wOff + pos + 1];
                pos++;
              }
              timeWin[wOff + pos] = newVal;
            } else {
              while (pos > 0 && timeWin[wOff + pos - 1] > newVal) {
                timeWin[wOff + pos] = timeWin[wOff + pos - 1];
                pos--;
              }
              timeWin[wOff + pos] = newVal;
            }
          }
          const h = timeWin[wOff + HPSS_HALF_T];
          const p = percRing[fSlotOff + k];
          const h2 = h * h;
          const denom = h2 + p * p;
          hMag[k] = denom > 1e-12 ? magRing[fSlotOff + k] * (h2 / denom) : 0.0;
        }
      }

      // Append to bounded circular chroma buffer
      let writeIdx;
      if (this.chromaCount < this.chromaCap) {
        writeIdx = (this.chromaHead + this.chromaCount) % this.chromaCap;
        this.chromaCount++;
      } else {
        writeIdx = this.chromaHead;
        this.chromaHead = (this.chromaHead + 1) % this.chromaCap;
      }
      this._projectSingleFrameAllPhases(
        hMag,
        this.rawCqtRings,
        this.rawMelRings,
        this.sharpRings,
        writeIdx
      );
      this.hpssCommittedFrames++;
    }
  }

  /**
   * Non-destructively snapshot audio features for either:
   *  - the latest `windowSec` seconds (when windowSec > 0, e.g. 10s for ANALYZE_PARTIAL), or
   *  - the entire retained rolling session (when windowSec <= 0, e.g. ANALYZE_FINAL).
   *
   * Flushes the small uncommitted tail (~0.2s) on temporary scratch buffers so the
   * output matches batch `extractAudioFeaturesJS()` down to the exact final frame.
   */
  extractFeatures(windowSec = 0) {
    // 1. Temporarily resample remaining trailing input samples (edge-renormalized, non-destructive)
    const totalResampExpected = this.isIdentitySr
      ? this.totalInputSamples
      : Math.max(1, Math.floor(this.totalInputSamples / this.ratio));
    const tailYCount = Math.max(0, totalResampExpected - this.resampOutCount);
    const tailY = new Float32Array(this.yLen + tailYCount);
    tailY.set(this.yBuf.subarray(0, this.yLen), 0);

    if (tailYCount > 0 && !this.isIdentitySr) {
      const hw = this.halfWidth;
      const globalEnd = this.inOffset + this.inLen;
      if (this.poly) {
        const { up, stepInt, stepRem, taps, rawCoeffs } = this.poly;
        let base = this.resampBase;
        let rem = this.resampRem;
        for (let i = 0; i < tailYCount; i++) {
          const pOff = rem * taps;
          const gOrigin = base - hw + 1;
          const kStart = gOrigin < 0 ? -gOrigin : 0;
          const kEnd = gOrigin + taps > globalEnd ? globalEnd - gOrigin : taps;
          let sum = 0.0;
          let wSum = 0.0;
          for (let k = kStart; k < kEnd; k++) {
            const w = rawCoeffs[pOff + k];
            sum += this.inBuf[gOrigin + k - this.inOffset] * w;
            wSum += w;
          }
          tailY[this.yLen + i] = wSum > 1e-8 ? sum / wSum : 0.0;
          base += stepInt;
          rem += stepRem;
          if (rem >= up) {
            rem -= up;
            base++;
          }
        }
      } else {
        const { lut, lutSteps, scale } = this.sincLut;
        for (let i = 0; i < tailYCount; i++) {
          const center = (this.resampOutCount + i) * this.ratio;
          const base = Math.floor(center);
          const gStart = Math.max(0, base - hw + 1);
          const gEnd = Math.min(globalEnd - 1, base + hw);
          let sum = 0.0;
          let wSum = 0.0;
          for (let g = gStart; g <= gEnd; g++) {
            const adx = Math.abs(g - center);
            const pos = adx * scale;
            if (pos >= lutSteps) continue;
            const idx = pos | 0;
            const frac = pos - idx;
            const w = lut[idx] + (lut[idx + 1] - lut[idx]) * frac;
            sum += this.inBuf[g - this.inOffset] * w;
            wSum += w;
          }
          tailY[this.yLen + i] = wSum > 1e-8 ? sum / wSum : 0.0;
        }
      }
    }

    // 2. Compute remaining zero-padded trailing STFT frames (~4-5 frames)
    const totalStftExpected = Math.max(1, Math.floor(totalResampExpected / HOP_LENGTH) + 1);
    const extraStft = Math.max(0, totalStftExpected - this.stftTotalFrames);
    const extraMag = new Float32Array(extraStft * N_BINS);
    const extraPerc = new Float32Array(extraStft * N_BINS);

    if (extraStft > 0) {
      const { hann, stftRe: re, stftIm: im } = getStftAssets();
      for (let e = 0; e < extraStft; e++) {
        const fIdx = this.stftTotalFrames + e;
        const localStart = fIdx * HOP_LENGTH - this.yOffset;
        fillWindowedFrame(tailY, tailY.length, localStart, hann, re);
        im.fill(0);
        fftRadix2(re, im, false);
        const off = e * N_BINS;
        for (let k = 0; k < N_BINS; k++) {
          const rk = re[k], ik = im[k];
          extraMag[off + k] = Math.sqrt(rk * rk + ik * ik);
        }
        const rowView = extraMag.subarray(off, off + N_BINS);
        const percDst = extraPerc.subarray(off, off + N_BINS);
        slidingMedian1D(rowView, N_BINS, HPSS_HALF_F, percDst, this._percWin);
      }
    }

    // Helper to read mag/perc of any recent frame f >= max(0, hpssCommittedFrames - HPSS_HALF_T)
    const stftCommitted = this.stftTotalFrames;
    const ringCap = this.stftRingCap;
    const getMag = (f, k) =>
      f < stftCommitted
        ? this.magRing[(f % ringCap) * N_BINS + k]
        : extraMag[(f - stftCommitted) * N_BINS + k];
    const getPerc = (f, k) =>
      f < stftCommitted
        ? this.percRing[(f % ringCap) * N_BINS + k]
        : extraPerc[(f - stftCommitted) * N_BINS + k];

    // 3. Temporarily finalize uncommitted HPSS tail frames (~8-13 frames) across all 4 tuning phases
    const tailHpssCount = Math.max(0, totalStftExpected - this.hpssCommittedFrames);
    const tailCqtRings = Array.from({ length: 4 }, () => new Float32Array(tailHpssCount * 12));
    const tailMelRings = Array.from({ length: 4 }, () => new Float32Array(tailHpssCount * 12));
    const tailSharpRings = Array.from({ length: 4 }, () => new Float32Array(tailHpssCount));
    const scratch = this._hpssScratch;
    const hMag = this._hMagFrame;
    const useHpss = totalStftExpected >= 5;

    for (let u = 0; u < tailHpssCount; u++) {
      const f = this.hpssCommittedFrames + u;
      if (useHpss) {
        const t0 = Math.max(0, f - HPSS_HALF_T);
        const t1 = Math.min(totalStftExpected - 1, f + HPSS_HALF_T);
        const count = t1 - t0 + 1;
        for (let k = 0; k < N_BINS; k++) {
          let c = 0;
          for (let ti = t0; ti <= t1; ti++) scratch[c++] = getMag(ti, k);
          const h = smallMedian(scratch, count);
          const p = getPerc(f, k);
          const h2 = h * h;
          const denom = h2 + p * p;
          hMag[k] = denom > 1e-12 ? getMag(f, k) * (h2 / denom) : 0.0;
        }
      } else {
        for (let k = 0; k < N_BINS; k++) hMag[k] = getMag(f, k);
      }
      this._projectSingleFrameAllPhases(hMag, tailCqtRings, tailMelRings, tailSharpRings, u);
    }

    // 4. Assemble pitch-major [12 * nFrames] for the requested window (capped at rollingMaxSec)
    const availTotalFrames = this.chromaCount + tailHpssCount;
    const effectiveSec = windowSec > 0 ? Math.min(windowSec, this.rollingMaxSec) : this.rollingMaxSec;
    const requestedFrames = Math.max(1, Math.floor((effectiveSec * TARGET_SR) / HOP_LENGTH) + 1);
    let nFrames = Math.min(availTotalFrames, requestedFrames);
    let startOffsetInAvail = availTotalFrames - nFrames;
    // Keep partial window cuts aligned to even global STFT frames so POOL=2 frame boundaries
    // remain invariant across successive live updates (enables exact incremental block caching).
    const globalAvailStart = totalStftExpected - availTotalFrames;
    let globalStftStart = globalAvailStart + startOffsetInAvail;
    if (windowSec > 0 && startOffsetInAvail > 0 && (globalStftStart & 1) === 1 && nFrames > 2) {
      startOffsetInAvail++;
      globalStftStart++;
      nFrames--;
    }

    // Select optimal quarter-tone tuning phase over the requested window (with hysteresis on live
    // partial ticks to avoid boundary flicker, and stateless exact parity on final windowSec <= 0).
    const sharpSums = new Float64Array(4);
    const sharpCounts = new Int32Array(4);
    const sharpCommitEnd = Math.min(availTotalFrames, this.chromaCount);
    for (let q = 0; q < 4; q++) {
      const sRing = this.sharpRings[q];
      const tRing = tailSharpRings[q];
      let sum = 0.0;
      let cnt = 0;
      for (let i = startOffsetInAvail; i < sharpCommitEnd; i++) {
        const v = sRing[(this.chromaHead + i) % this.chromaCap];
        if (v >= 0.0) { sum += v; cnt++; }
      }
      const tFrom = Math.max(0, startOffsetInAvail - this.chromaCount);
      for (let u = tFrom; u < tailHpssCount; u++) {
        const v = tRing[u];
        if (v >= 0.0) { sum += v; cnt++; }
      }
      sharpSums[q] = sum;
      sharpCounts[q] = cnt;
    }
    const bestQ = selectTuningPhase(sharpSums, sharpCounts, windowSec > 0 ? this._lastLiveTuningQ : -1);
    if (windowSec > 0) this._lastLiveTuningQ = bestQ;

    // Include left history context (when available) so uniformFilterTime(5) & localContrastChroma
    // have exact context at the left edge of partial windows and produce frame-invariant features.
    const contrastHalf = (Math.max(5, Math.round(this.contrastSec * POOLED_FPS) | 1) >> 1) + 1;
    const padPooled = windowSec > 0 && startOffsetInAvail > 0 ? Math.min(Math.floor(startOffsetInAvail / POOL), contrastHalf + 2) : 0;
    const padStft = padPooled * POOL;
    const extStartInAvail = startOffsetInAvail - padStft;
    const extFrames = nFrames + padStft;

    const rawMel = new Float32Array(12 * extFrames);
    const rawCqt = new Float32Array(12 * extFrames);
    const srcCqtRing = this.rawCqtRings[bestQ];
    const srcMelRing = this.rawMelRings[bestQ];
    const srcTailCqt = tailCqtRings[bestQ];
    const srcTailMel = tailMelRings[bestQ];

    const committedUsed = Math.max(0, this.chromaCount - extStartInAvail);
    const committedStart = Math.max(0, extStartInAvail);
    for (let i = 0; i < committedUsed; i++) {
      const ringIdx = ((this.chromaHead + committedStart + i) % this.chromaCap) * 12;
      for (let p = 0; p < 12; p++) {
        rawMel[p * extFrames + i] = srcMelRing[ringIdx + p];
        rawCqt[p * extFrames + i] = srcCqtRing[ringIdx + p];
      }
    }

    const tailStart = Math.max(0, extStartInAvail - this.chromaCount);
    for (let u = tailStart; u < tailHpssCount; u++) {
      const dstT = committedUsed + (u - tailStart);
      const srcOff = u * 12;
      for (let p = 0; p < 12; p++) {
        rawMel[p * extFrames + dstT] = srcTailMel[srcOff + p];
        rawCqt[p * extFrames + dstT] = srcTailCqt[srcOff + p];
      }
    }
    const rawAll = censCompressChroma(rawCqt, extFrames);

    const fullDurationSec = totalResampExpected / TARGET_SR;
    const durationSec =
      windowSec > 0 ? Math.min(fullDurationSec, windowSec) : Math.min(fullDurationSec, this.rollingMaxSec);

    let feat = finalizeFeaturesFromRawChroma(rawAll, rawMel, rawCqt, extFrames, durationSec, this.contrastSec);
    if (padPooled > 0 && feat.frames > padPooled) {
      const oldF = feat.frames;
      const newF = oldF - padPooled;
      const trim = (src) => {
        const dst = new Float32Array(12 * newF);
        for (let p = 0; p < 12; p++) {
          dst.set(src.subarray(p * oldF + padPooled, p * oldF + oldF), p * newF);
        }
        return dst;
      };
      feat = {
        allCorr: trim(feat.allCorr),
        melodyCorr: trim(feat.melodyCorr),
        melodyContrast: trim(feat.melodyContrast),
        dtwChroma: trim(feat.dtwChroma),
        frames: newF,
        durationSec,
      };
    }
    // Attach global pooled frame coordinates for live incremental block caching:
    const committedPooledEnd = Math.floor(Math.max(0, this.hpssCommittedFrames - 2) / POOL);
    feat.startFrame = Math.floor(globalStftStart / POOL);
    feat.stableEndFrame = Math.max(feat.startFrame, committedPooledEnd - contrastHalf);
    feat.tuningShift = TUNING_SHIFTS[bestQ];
    return feat;
  }
}
