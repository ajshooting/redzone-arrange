/**
 * Lightweight JS unit tests for the Chrome extension DSP & matcher (runs in macOS jsc).
 * Verifies:
 *   1. Multi-sample-rate resampling (48kHz, 44.1kHz, 96kHz, 16kHz -> 22050Hz) preserves exact pitch classes
 *   2. RZFP binary fingerprint parsing (52 tracks)
 *   3. Stage 2 DTW silent-frame safety
 *   4. matchPartial & matchFinal recover a planted shifted song (+4 semitones) at Rank 1
 */

import { TARGET_SR, extractAudioFeaturesJS, resampleToTarget } from "../extension/dsp.js";
import {
  matchFinal,
  matchPartial,
  parseFingerprints,
  subseqDtwScore,
} from "../extension/matcher.js";

function assert(cond, msg) {
  if (!cond) throw new Error(`Assertion failed: ${msg}`);
}

// 1. Multi-sample-rate resampling pitch accuracy test (A4=440Hz -> PC 9, E5=659.255Hz -> PC 4)
for (const sr of [48000, 44100, 96000, 22050, 16000]) {
  const dur = 2.0;
  const n = Math.round(sr * dur);
  const pcm = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    pcm[i] = 0.5 * Math.sin(2 * Math.PI * 440.0 * t) + 0.35 * Math.sin(2 * Math.PI * 659.255 * t);
  }
  const resampled = resampleToTarget(pcm, sr, TARGET_SR);
  assert(
    Math.abs(resampled.length - Math.round(dur * TARGET_SR)) <= 4,
    `resampled length mismatch for sr=${sr}: got ${resampled.length}`
  );

  const feat = extractAudioFeaturesJS(pcm, sr, { useHpss: false });
  // Average pitch energy across middle frames
  const pcMean = new Float64Array(12);
  const fStart = Math.floor(feat.frames * 0.25);
  const fEnd = Math.floor(feat.frames * 0.75);
  for (let p = 0; p < 12; p++) {
    let s = 0;
    for (let t = fStart; t < fEnd; t++) s += feat.melodyCorr[p * feat.frames + t];
    pcMean[p] = s / Math.max(fEnd - fStart, 1);
  }
  const order = Array.from({ length: 12 }, (_, p) => [p, pcMean[p]]).sort((a, b) => b[1] - a[1]);
  const top2 = new Set([order[0][0], order[1][0]]);
  assert(top2.has(9) && top2.has(4), `sr=${sr} expected top2 {9(A), 4(E)}, got ${JSON.stringify(order.slice(0, 3))}`);
}
print("PASS: multi-sample-rate resampling (48k/44.1k/96k/22.05k/16k -> 22.05kHz)");

// 2. RZFP binary loading
const fpBuf = readFile("extension/data/fingerprints.bin", "binary").buffer;
const db = parseFingerprints(fpBuf);
assert(db.tracks.length === 52, `expected 52 tracks, got ${db.tracks.length}`);
for (const tr of db.tracks) {
  assert(tr.frames > 20, `track ${tr.name} too short: ${tr.frames}`);
  assert(tr.weighted.length === 12 * tr.frames, "weighted length mismatch");
}
print("PASS: parseFingerprints (52 tracks valid)");

// 3. DTW silent-frame safety
const dummyT = 40;
const aCh = new Float32Array(12 * dummyT);
for (let t = 0; t < dummyT; t++) aCh[(t % 12) * dummyT + t] = 1.0;
const mCh = aCh.slice();
// Zero out last frame (silent frame)
for (let p = 0; p < 12; p++) mCh[p * dummyT + (dummyT - 1)] = 0.0;
const dtwSc = subseqDtwScore(aCh, dummyT, mCh, dummyT, 0);
assert(Number.isFinite(dtwSc) && dtwSc < 0.1, `expected finite low DTW with silent frame, got ${dtwSc}`);
print("PASS: subseqDtwScore silent-frame safety");

// 4. Planted +4 semitone recovery on matchPartial & matchFinal
const target = db.tracks.find((t) => t.name === "ILLUSION ZONE") || db.tracks[0];
const shift = 4;
const fLen = 130; // ~6s slice
const rollSlice = (src, srcFrames, len, sh) => {
  const out = new Float32Array(12 * len);
  const r = ((sh % 12) + 12) % 12;
  for (let p = 0; p < 12; p++) {
    const srcP = (p - r + 12) % 12;
    for (let t = 0; t < len; t++) {
      out[p * len + t] = src[srcP * srcFrames + t];
    }
  }
  return out;
};
const plantedFeat = {
  allCorr: rollSlice(target.weighted, target.frames, fLen, shift),
  melodyCorr: rollSlice(target.melody, target.frames, fLen, shift),
  melodyContrast: rollSlice(target.contrast, target.frames, fLen, shift),
  dtwChroma: rollSlice(target.weighted, target.frames, fLen, shift),
  frames: fLen,
  durationSec: fLen / 21.533203125,
};
const partialRes = matchPartial(plantedFeat, db);
assert(partialRes[0].name === target.name && partialRes[0].shift === shift, `matchPartial failed: ${JSON.stringify(partialRes[0])}`);
const finalRes = matchFinal(plantedFeat, db);
assert(finalRes[0].name === target.name && finalRes[0].shift === shift, `matchFinal failed: ${JSON.stringify(finalRes[0])}`);
print(`PASS: matchPartial & matchFinal recovered ${target.name} (+${shift} semitones, conf=${finalRes[0].confidence}%)`);
