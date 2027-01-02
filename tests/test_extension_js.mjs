/**
 * Lightweight JS unit tests for the Chrome extension DSP & matcher (runs in macOS jsc).
 * Verifies:
 *   1. Multi-sample-rate resampling (48kHz, 44.1kHz, 96kHz, 16kHz -> 22050Hz) preserves exact pitch classes
 *   2. RZFP binary fingerprint parsing (every track valid, names unique)
 *   3. Stage 2 DTW silent-frame safety
 *   4. matchPartial & matchFinal recover a planted shifted song (+4 semitones) at Rank 1
 */

import {
  POOLED_FPS,
  StreamingAudioExtractor,
  TARGET_SR,
  extractAudioFeaturesJS,
  fftSmooth,
  filterTopKChroma,
  nextSmoothFft,
  normalizeFramewise,
  resampleToTarget,
} from "../extension/dsp.js";
import {
  DEFAULT_CONFIG,
  REF_BPM,
  applyPiecewiseShift,
  attachKeyTracks,
  buildCanonicalTracksMeta,
  buildPrescreenFromWide,
  canReuseWideAsPrescreen,
  clearSessionCaches,
  combineLiveSubWindows,
  compressShiftPath,
  computeHubnessPenalties,
  createLiveSmoother,
  createLiveTempo,
  createWideTempoCtx,
  evalKeyTrackShard,
  evalLiveDtwShardWindows,
  evalLiveShardWindows,
  evalPartialShard,
  keyTrackRequests,
  liveFusionConfig,
  liveSubWindowRanges,
  liveTempoProbePlan,
  evalStage1aFullShard,
  evalStage1aShard,
  evalStage1bRefineShard,
  evalStage2DtwShard,
  evalWideTempoBatch,
  evalWindowShard,
  finalWarmUpSteps,
  matchFinal,
  matchPartial,
  matchPartialLive,
  mergeCoreAndWideResults,
  mergeFinalShards,
  mergeLiveWindowWithDtw,
  mergePartialShards,
  mergeStage1AndSelectShortlist,
  mergeStage1aFull,
  parseFingerprints,
  parseFingerprintsHeader,
  selectFinalAnchorRatesFromWide,
  selectLiveDtwShortlist,
  selectStage1FullTargets,
  shouldTriggerWideFromCore,
  selectStage1RefineTargets,
  shouldUseMultiWindow,
  subseqDtwScore,
} from "../extension/matcher.js";

const log = typeof print === "function" ? print : console.log;

async function readBinaryFile(path) {
  if (typeof readFile === "function") {
    return readFile(path, "binary").buffer;
  }
  const fs = await import("node:fs");
  const buf = fs.readFileSync(path);
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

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
log("PASS: multi-sample-rate resampling (48k/44.1k/96k/22.05k/16k -> 22.05kHz)");

// 2. RZFP binary loading
const fpBuf = await readBinaryFile("extension/data/fingerprints.bin");
const db = parseFingerprints(fpBuf);
assert(db.tracks.length >= 52, `expected at least the 52 original arranges, got ${db.tracks.length}`);
assert(new Set(db.tracks.map((t) => t.name)).size === db.tracks.length, "track names must be unique");
for (const tr of db.tracks) {
  assert(tr.frames > 20, `track ${tr.name} too short: ${tr.frames}`);
  assert(tr.weighted.length === 12 * tr.frames, "weighted length mismatch");
}
log(`PASS: parseFingerprints (${db.tracks.length} tracks valid)`);

// 3. DTW silent-frame safety
const dummyT = 40;
const aCh = new Float32Array(12 * dummyT);
for (let t = 0; t < dummyT; t++) aCh[(t % 12) * dummyT + t] = 1.0;
const mCh = aCh.slice();
// Zero out last frame (silent frame)
for (let p = 0; p < 12; p++) mCh[p * dummyT + (dummyT - 1)] = 0.0;
const dtwSc = subseqDtwScore(aCh, dummyT, mCh, dummyT, 0);
assert(Number.isFinite(dtwSc) && dtwSc < 0.1, `expected finite low DTW with silent frame, got ${dtwSc}`);
log("PASS: subseqDtwScore silent-frame safety");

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
log(`PASS: matchPartial & matchFinal recovered ${target.name} (+${shift} semitones, conf=${finalRes[0].confidence}%)`);

// 4b. Live window straddling the template loop seam (last 5 s + first 5 s) still ranks first
{
  const half = 108; // ~5 s each side
  const seamLen = 2 * half;
  const seam = (src) => {
    const out = new Float32Array(12 * seamLen);
    const r = ((shift % 12) + 12) % 12;
    for (let p = 0; p < 12; p++) {
      const srcP = (p - r + 12) % 12;
      for (let t = 0; t < seamLen; t++) {
        const ft = t < half ? target.frames - half + t : t - half;
        out[p * seamLen + t] = src[srcP * target.frames + ft];
      }
    }
    return out;
  };
  const seamFeat = {
    allCorr: seam(target.weighted),
    melodyCorr: seam(target.melody),
    melodyContrast: seam(target.contrast),
    dtwChroma: seam(target.weighted),
    frames: seamLen,
    durationSec: seamLen / 21.533203125,
  };
  const seamRes = matchPartial(seamFeat, db);
  assert(seamRes[0].name === target.name && seamRes[0].shift === shift, `loop-seam matchPartial failed: ${JSON.stringify(seamRes[0])}`);
  const seamFinalRes = matchFinal(seamFeat, db);
  assert(seamFinalRes[0].name === target.name && seamFinalRes[0].shift === shift, `loop-seam matchFinal failed: ${JSON.stringify(seamFinalRes[0])}`);
  const noLoop = matchPartial(seamFeat, db, { ...DEFAULT_CONFIG, partialLoopTemplates: false });
  const noLoopRank = noLoop.findIndex((r) => r.name === target.name) + 1;
  log(`PASS: loop-seam live & short final recovered ${target.name} (rank 1 with looped templates; rank ${noLoopRank} without)`);
  clearSessionCaches(db);
}

// 4c. Live smoother: one noisy update must not flip the top song; a real switch is followed quickly
{
  const sm = createLiveSmoother(DEFAULT_CONFIG);
  const mk = (best) =>
    ["A", "B", "C", "D", "E"].map((f) => ({ filename: f, name: f, score: f === best ? -3 : 0, evidence: f === best ? -3 : f === "B" ? -1 : 0 }));
  // Near-tie flicker: C edges out A by 0.4 for a single update
  const nearTie = ["A", "B", "C", "D", "E"].map((f) => ({ filename: f, name: f, score: 0, evidence: f === "C" ? -1.6 : f === "A" ? -1.2 : 0 }));
  let t = 0;
  let top = null;
  for (let k = 0; k < 8; k++) top = sm.update(mk("A"), (t += 0.5))[0].filename;
  assert(top === "A", `smoother warm-up top=${top}`);
  const noisy = sm.update(nearTie, (t += 0.5))[0].filename;
  assert(noisy === "A", `one noisy update flipped the top song to ${noisy}`);
  let switchedAfter = -1;
  for (let k = 1; k <= 10; k++) {
    if (sm.update(mk("C"), (t += 0.5))[0].filename === "C") {
      switchedAfter = k;
      break;
    }
  }
  assert(switchedAfter > 0 && switchedAfter <= 4, `smoother switch took ${switchedAfter} updates`);
  sm.reset();
  assert(sm.update(mk("D"), 0.5)[0].filename === "D", "smoother reset");
  log(`PASS: live smoother ignores a single near-tie flicker and follows a real switch within ${switchedAfter + 1} updates`);
}

// 4e. Session tempo: a window played 6 % faster moves the tracked tempo off 1.0 and keeps the song on top
{
  const speed = 1.06;
  const len = 200; // ~9.3 s of audio
  const fast = (src) => {
    const out = new Float32Array(12 * len);
    for (let p = 0; p < 12; p++) {
      for (let t = 0; t < len; t++) {
        const pos = Math.min(target.frames - 1, 20 + t * speed);
        const i0 = Math.floor(pos);
        const i1 = Math.min(target.frames - 1, i0 + 1);
        const fr = pos - i0;
        out[p * len + t] = src[p * target.frames + i0] * (1 - fr) + src[p * target.frames + i1] * fr;
      }
    }
    return out;
  };
  const fastFeat = {
    allCorr: normalizeFramewise(fast(target.weighted), len),
    melodyCorr: normalizeFramewise(fast(target.melody), len),
    melodyContrast: normalizeFramewise(fast(target.contrast), len),
    dtwChroma: normalizeFramewise(fast(target.weighted), len),
    frames: len,
    durationSec: len / 21.533203125,
  };
  const tempo = createLiveTempo(DEFAULT_CONFIG);
  let ranked = null;
  for (let k = 1; k <= 8; k++) ranked = matchPartialLive(fastFeat, db, DEFAULT_CONFIG, tempo, 2 * k);
  assert(tempo.rate < 1.0, `tempo should follow the faster audio (template rate < 1), got ${tempo.rate}`);
  assert(ranked[0].name === target.name, `tempo-tracked top-1 ${ranked[0].name}`);
  const pNorm = liveTempoProbePlan(ranked, db.tracks, 1.0, DEFAULT_CONFIG);
  assert(pNorm.rates.length === 4 && !pNorm.rates.includes(0.88) && !pNorm.rates.includes(1.12), `normal probe rates=${pNorm.rates}`);
  const pLow = liveTempoProbePlan(ranked, db.tracks, 0.94, DEFAULT_CONFIG);
  assert(pLow.rates.includes(0.88) && pLow.rates.includes(0.91), `low-edge probe rates=${pLow.rates}`);
  const pHigh = liveTempoProbePlan(ranked, db.tracks, 1.06, DEFAULT_CONFIG);
  assert(pHigh.rates.includes(1.09) && pHigh.rates.includes(1.12), `high-edge probe rates=${pHigh.rates}`);
  // Edge rates (1.09 / 0.88) must stay on the fixed normal grid (always keeping 1.0 reachable, never entering wide drift)
  const pEdgeHi = liveTempoProbePlan(ranked, db.tracks, 1.09, DEFAULT_CONFIG, 1.0);
  assert(pEdgeHi.rates.includes(1.0) && pEdgeHi.rates.includes(1.12) && !pEdgeHi.rates.some((r) => r > 1.13), `edge-hi drifted: ${pEdgeHi.rates}`);
  const pEdgeLo = liveTempoProbePlan(ranked, db.tracks, 0.88, DEFAULT_CONFIG, 1.0);
  assert(pEdgeLo.rates.includes(1.0) && pEdgeLo.rates.includes(0.91) && !pEdgeLo.rates.some((r) => r < 0.87), `edge-lo drifted: ${pEdgeLo.rates}`);
  // Wide regime probes a fixed geometric grid around anchorRate (no random-walk drift across steps)
  const tWide = createLiveTempo(DEFAULT_CONFIG);
  tWide.jumpTo(2.0, 10.0);
  assert(tWide.anchorRate === 2.0, `expected anchorRate=2.0, got ${tWide.anchorRate}`);
  const pW1 = liveTempoProbePlan(ranked, db.tracks, 2.06, DEFAULT_CONFIG, tWide.anchorRate);
  assert(pW1.rates.includes(2.0) && pW1.rates.includes(2.12) && !pW1.rates.some((r) => r > 2.13), `wide grid drifted from anchor: ${pW1.rates}`);
  // Ghost-key pruning: an unprobed historical edge rate with a high old score must never resurrect during a quiet dip
  const tGhost = createLiveTempo(DEFAULT_CONFIG);
  tGhost.update(2.0, new Map([[0.88, 0.90], [0.94, 0.50], [1.0, 0.50]]));
  assert(Math.abs(tGhost.rate - 0.88) < 1e-4, "setup ghost test");
  tGhost.update(4.0, new Map([[0.94, 0.60], [1.0, 0.80]])); // 0.88 no longer probed -> pruned
  assert(Math.abs(tGhost.rate - 1.0) < 1e-4, "returned to 1.0");
  tGhost.update(6.0, new Map([[0.94, 0.40], [1.0, 0.42]])); // quiet dip: stale 0.88 (0.90) must stay gone!
  assert(Math.abs(tGhost.rate - 1.0) < 1e-4, `stale ghost rate resurrected: ${tGhost.rate}`);
  clearSessionCaches(db);
  log(`PASS: session tempo follows 6% faster audio (template rate ${tempo.rate}, top-1 ${ranked[0].name}, adaptive edge probe OK)`);
}

// 4d. Live sub-window layout: short windows stay whole; longer windows (20 s .. 120 s) use anchored 10 s sub-windows
{
  const fps = 21.533203125;
  assert(liveSubWindowRanges(Math.round(10 * fps)) === null, "10 s window should be matched whole");
  const f60 = Math.round(60 * fps);
  const r60 = liveSubWindowRanges(f60);
  assert(r60 && r60.length >= 10 && r60[0][1] === f60 && r60[r60.length - 1][0] === 0, `60 s anchored sub-windows ${JSON.stringify(r60)}`);
  const f20 = Math.round(20 * fps);
  const r20 = liveSubWindowRanges(f20);
  assert(r20 && r20.length === 3 && r20[0][1] === f20 && r20[r20.length - 1][0] === 0, `20 s sub-windows ${JSON.stringify(r20)}`);
  for (const [a, b] of r20) assert(b - a === Math.round(10 * fps), "sub-window length must be 10 s");
  // Older sub-windows stay anchored to global hop multiples even when startFrame === 0
  const r21 = liveSubWindowRanges(f20 + 22, DEFAULT_CONFIG, 0);
  const r22 = liveSubWindowRanges(f20 + 44, DEFAULT_CONFIG, 0);
  assert(r21[1][0] === r22[1][0] && r21[1][1] === r22[1][1], `anchored older sub-window shifted: ${JSON.stringify(r21[1])} vs ${JSON.stringify(r22[1])}`);
  log(`PASS: live sub-window layout (20 s -> ${r20.length} x 10 s, 60 s -> ${r60.length} x 10 s, anchored at startFrame=0)`);
}

// 5. Harsh 3-modulation 6-second recovery (0 -> +2 -> +4 -> -5 across 4 quarters)
const modTarget = db.tracks.find((t) => t.name === "LUNATE ZONE") || db.tracks[1];
const modShifts = [0, 2, 4, -5];
const modLen = 128; // ~6s slice (4 exact 32-frame blocks)
const modStart = Math.min(32, Math.max(0, modTarget.frames - modLen));
const buildModSlice = (src, srcFrames, startOff, len, shifts) => {
  const out = new Float32Array(12 * len);
  const k = shifts.length;
  for (let q = 0; q < k; q++) {
    const s0 = Math.floor((q * len) / k);
    const s1 = Math.floor(((q + 1) * len) / k);
    const r = ((shifts[q] % 12) + 12) % 12;
    for (let p = 0; p < 12; p++) {
      const srcP = (p - r + 12) % 12;
      for (let t = s0; t < s1; t++) {
        out[p * len + t] = src[srcP * srcFrames + startOff + t];
      }
    }
  }
  return out;
};
const modFeat = {
  allCorr: buildModSlice(modTarget.weighted, modTarget.frames, modStart, modLen, modShifts),
  melodyCorr: buildModSlice(modTarget.melody, modTarget.frames, modStart, modLen, modShifts),
  melodyContrast: buildModSlice(modTarget.contrast, modTarget.frames, modStart, modLen, modShifts),
  dtwChroma: buildModSlice(modTarget.weighted, modTarget.frames, modStart, modLen, modShifts),
  frames: modLen,
  durationSec: modLen / 21.533203125,
};
const modPartial = matchPartial(modFeat, db);
assert(
  modPartial[0].name === modTarget.name,
  `3-mod matchPartial expected ${modTarget.name}, got ${JSON.stringify(modPartial[0])}`
);
const modFinal = matchFinal(modFeat, db);
assert(
  modFinal[0].name === modTarget.name,
  `3-mod matchFinal expected ${modTarget.name}, got ${JSON.stringify(modFinal[0])}`
);
assert(
  JSON.stringify(modFinal[0].shiftPath) === JSON.stringify(modShifts),
  `3-mod shiftPath mismatch: expected ${JSON.stringify(modShifts)}, got ${JSON.stringify(modFinal[0].shiftPath)}`
);
// Verify piecewise de-modulation recovers exact original chroma
const demod = applyPiecewiseShift(modFeat.allCorr, modLen, modShifts, true);
let maxDiff = 0.0;
for (let p = 0; p < 12; p++) {
  for (let t = 0; t < modLen; t++) {
    const d = Math.abs(demod[p * modLen + t] - modTarget.weighted[p * modTarget.frames + modStart + t]);
    if (d > maxDiff) maxDiff = d;
  }
}
assert(maxDiff < 1e-6, `applyPiecewiseShift maxDiff=${maxDiff}`);
assert(JSON.stringify(compressShiftPath([0, 0, 2, 2, 4])) === JSON.stringify([0, 2, 4]), "compressShiftPath failed");
log(`PASS: 3-modulation 6s JS recovery (${modTarget.name}, path=${JSON.stringify(modFinal[0].shiftPath)}, conf=${modFinal[0].confidence}%)`);

// 6. One-sided hubness & template-length calibration metadata check
const { penJoint, penMc } = computeHubnessPenalties(db.tracks, DEFAULT_CONFIG);
const hinaIdx = db.tracks.findIndex((t) => t.name === "HINA ZONE");
const redIdx = db.tracks.findIndex((t) => t.name === "RED ZONE");
assert(hinaIdx >= 0 && redIdx >= 0, "expected HINA/RED in fingerprints");
assert(db.tracks[hinaIdx].arpOverlap > 0.38, `expected HINA arpOverlap > 0.38, got ${db.tracks[hinaIdx].arpOverlap}`);
// The threshold is the 75th percentile of the loaded set, so the size of HINA's penalty depends on the set;
// what must hold is that only high-overlap templates are penalised.
assert(penMc[hinaIdx] > 0.02 && penMc[redIdx] < 0.01, `expected HINA hubness penalty > 0.02 & RED < 0.01, got ${penMc[hinaIdx]} vs ${penMc[redIdx]}`);
// Length calibration: a template twice the median length gets ~hubnessLengthWeight, the others none extra
const lensSorted = db.tracks.map((t) => t.frames).sort((a, b) => a - b);
const medFrames = lensSorted[Math.floor(lensSorted.length / 2)];
const longTracks = db.tracks.map((t, i) => (i === redIdx ? { ...t, frames: 2 * medFrames } : t));
const { penMc: penLong } = computeHubnessPenalties(longTracks, DEFAULT_CONFIG);
assert(penLong[redIdx] - penMc[redIdx] >= 0.015, `expected a 2x-long template to get a length penalty >= 0.015, got ${penLong[redIdx] - penMc[redIdx]}`);
// Extreme arpeggio overlap (e.g. 0.70 on large catalogs) must saturate smoothly instead of blowing up
const extremeTracks = db.tracks.map((t, i) => (i === redIdx ? { ...t, arpOverlap: 0.70 } : t));
const { penMc: penExt } = computeHubnessPenalties(extremeTracks, DEFAULT_CONFIG);
assert(penExt[redIdx] > 0.06 && penExt[redIdx] <= (DEFAULT_CONFIG.hubnessArpCap ?? 0.08) + 0.01, `expected saturated hubness cap, got ${penExt[redIdx]}`);
for (let i = 0; i < db.tracks.length; i++) {
  assert(penJoint[i] >= 0 && penMc[i] >= 0, "hubness penalty must be non-negative");
}
log(`PASS: one-sided saturating hubness calibration (HINA penMc=${penMc[hinaIdx].toFixed(3)}, RED=${penMc[redIdx].toFixed(3)}, extreme=${penExt[redIdx].toFixed(3)}, 2x-long RED=${penLong[redIdx].toFixed(3)})`);

// 7. StreamingAudioExtractor parity with batch extractAudioFeaturesJS + non-destructive snapshots + rolling cap
for (const sr of [48000, 44100]) {
  const dur = 4.0;
  const n = Math.round(sr * dur);
  const pcm = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    pcm[i] = 0.45 * Math.sin(2 * Math.PI * 440.0 * t) + 0.3 * Math.sin(2 * Math.PI * 659.255 * t);
  }
  const batch = extractAudioFeaturesJS(pcm, sr);
  const ext = new StreamingAudioExtractor(sr, 120);
  let tookPartial = false;
  for (let off = 0; off < n; off += 4096) {
    ext.pushChunk(pcm.subarray(off, Math.min(n, off + 4096)));
    if (!tookPartial && off >= sr * 2.0) {
      const pFeat = ext.extractFeatures(2.0);
      assert(pFeat.frames > 20, `streaming partial snapshot too short for sr=${sr}`);
      tookPartial = true;
    }
  }
  const streamed = ext.extractFeatures(0);
  assert(streamed.frames === batch.frames, `streaming frames mismatch sr=${sr}: ${streamed.frames} vs ${batch.frames}`);
  let maxStreamDiff = 0.0;
  for (const key of ["allCorr", "melodyCorr", "melodyContrast", "dtwChroma"]) {
    for (let i = 0; i < batch[key].length; i++) {
      const d = Math.abs(batch[key][i] - streamed[key][i]);
      if (d > maxStreamDiff) maxStreamDiff = d;
    }
  }
  assert(maxStreamDiff < 1e-5, `streaming vs batch maxDiff=${maxStreamDiff} for sr=${sr}`);
}
{
  const sr = 48000;
  const ext = new StreamingAudioExtractor(sr, 6);
  const pcm = new Float32Array(sr * 10);
  for (let i = 0; i < pcm.length; i++) pcm[i] = 0.4 * Math.sin(2 * Math.PI * 523.25 * (i / sr));
  for (let off = 0; off < pcm.length; off += 4096) {
    ext.pushChunk(pcm.subarray(off, Math.min(pcm.length, off + 4096)));
  }
  const capped = ext.extractFeatures(0);
  assert(capped.durationSec <= 6.05 && capped.frames >= 125 && capped.frames <= 135, `rolling cap failed: dur=${capped.durationSec} frames=${capped.frames}`);
}
// 7b. 4-phase adaptive tuning detects a -0.50 semitone detuned signal identically in batch & streaming
{
  const sr = 48000;
  const dur = 3.0;
  const n = Math.round(sr * dur);
  const detune = Math.pow(2, -0.5 / 12);
  const pcm = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    pcm[i] = 0.45 * Math.sin(2 * Math.PI * 440.0 * detune * t) + 0.35 * Math.sin(2 * Math.PI * 659.255 * detune * t);
  }
  const batch = extractAudioFeaturesJS(pcm, sr);
  const ext = new StreamingAudioExtractor(sr, 120);
  for (let off = 0; off < n; off += 4096) ext.pushChunk(pcm.subarray(off, Math.min(n, off + 4096)));
  const streamed = ext.extractFeatures(0);
  assert(batch.tuningShift === 0.5 && streamed.tuningShift === 0.5, `expected half-semitone phase 0.5, got batch=${batch.tuningShift} stream=${streamed.tuningShift}`);
  let maxDiff = 0.0;
  for (const key of ["allCorr", "melodyCorr", "melodyContrast", "dtwChroma"]) {
    for (let i = 0; i < batch[key].length; i++) {
      const d = Math.abs(batch[key][i] - streamed[key][i]);
      if (d > maxDiff) maxDiff = d;
    }
  }
  assert(maxDiff < 1e-5, `detuned streaming vs batch maxDiff=${maxDiff}`);
}
log("PASS: StreamingAudioExtractor exact batch parity (standard + detuned), non-destructive partial snapshot & rolling cap");

// 8. Long-clip (30s) Overlap-Save 2D-FFT path recovery with mid-song modulation & cache cleanup
{
  const longFrames = Math.round(30 * POOLED_FPS); // 646 frames > OS_NFFT(512) -> exercises Overlap-Save path
  const aAll = new Float32Array(12 * longFrames);
  const aMel = new Float32Array(12 * longFrames);
  const aCon = new Float32Array(12 * longFrames);
  const aDtw = new Float32Array(12 * longFrames);
  let seed = 12345;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  for (let i = 0; i < 12 * longFrames; i++) {
    const r = rand() * 0.12;
    aAll[i] = r;
    aMel[i] = r;
    aCon[i] = r * 0.5;
    aDtw[i] = r;
  }
  const offset = Math.floor((longFrames - target.frames) / 2);
  const halfT = Math.floor(target.frames / 2);
  for (let t = 0; t < target.frames; t++) {
    const sh = t < halfT ? -2 : 1;
    const r = ((sh % 12) + 12) % 12;
    for (let p = 0; p < 12; p++) {
      const sp = (p - r + 12) % 12;
      const dst = p * longFrames + offset + t;
      const src = sp * target.frames + t;
      aAll[dst] += target.weighted[src];
      aMel[dst] += target.melody[src];
      aCon[dst] += target.contrast[src];
      aDtw[dst] += target.weighted[src];
    }
  }
  const longFeat = {
    allCorr: normalizeFramewise(aAll, longFrames),
    melodyCorr: normalizeFramewise(aMel, longFrames),
    melodyContrast: normalizeFramewise(aCon, longFrames),
    dtwChroma: normalizeFramewise(filterTopKChroma(aDtw, longFrames, 3), longFrames),
    frames: longFrames,
    durationSec: 30.0,
  };
  const longFinal = matchFinal(longFeat, db);
  clearSessionCaches(db);
  assert(
    longFinal[0].name === target.name && JSON.stringify(longFinal[0].shiftPath) === JSON.stringify([-2, 1]),
    `30s Overlap-Save recovery failed: ${JSON.stringify(longFinal[0])}`
  );
  log(`PASS: 30s Overlap-Save 2D-FFT recovery (${longFinal[0].name}, path=${JSON.stringify(longFinal[0].shiftPath)}, conf=${longFinal[0].confidence}%)`);

  // Key change BETWEEN loops (loops 1-2 at +3, loop 3 at +4): Stage 1 aligns a single loop, so
  // only the whole-recording key track can report it.
  {
    const F = target.frames;
    const nLoop = 3 * F;
    const bAll = new Float32Array(12 * nLoop);
    const bMel = new Float32Array(12 * nLoop);
    const bCon = new Float32Array(12 * nLoop);
    const bDtw = new Float32Array(12 * nLoop);
    for (let i = 0; i < 12 * nLoop; i++) {
      const r = rand() * 0.12;
      bAll[i] = r;
      bMel[i] = r;
      bCon[i] = r * 0.5;
      bDtw[i] = r;
    }
    for (let t = 0; t < nLoop; t++) {
      const sh = t < 2 * F ? 3 : 4;
      for (let p = 0; p < 12; p++) {
        const sp = (p - sh + 12) % 12;
        const dst = p * nLoop + t;
        const src = sp * F + (t % F);
        bAll[dst] += target.weighted[src];
        bMel[dst] += target.melody[src];
        bCon[dst] += target.contrast[src];
        bDtw[dst] += target.weighted[src];
      }
    }
    const loopFeat = {
      allCorr: normalizeFramewise(bAll, nLoop),
      melodyCorr: normalizeFramewise(bMel, nLoop),
      melodyContrast: normalizeFramewise(bCon, nLoop),
      dtwChroma: normalizeFramewise(filterTopKChroma(bDtw, nLoop, 3), nLoop),
      frames: nLoop,
      durationSec: nLoop / POOLED_FPS,
    };
    const loopFinal = matchFinal(loopFeat, db);
    clearSessionCaches(db);
    assert(
      loopFinal[0].name === target.name && JSON.stringify(loopFinal[0].shiftPath) === JSON.stringify([3, 4]),
      `between-loop key change not reported: ${JSON.stringify(loopFinal[0])}`
    );
    log(`PASS: whole-recording key track reports a key change between loops (${loopFinal[0].name}, path=${JSON.stringify(loopFinal[0].shiftPath)})`);
  }

  // 9. 4-shard round-robin parallel API bit-exact parity with single-thread matchPartial & matchFinal
  const { header: shardHeader } = parseFingerprintsHeader(fpBuf);
  const metaList = buildCanonicalTracksMeta(shardHeader);
  const W = 4;
  const shardDbs = Array.from({ length: W }, (_, w) => {
    const idxs = [];
    for (let i = 0; i < metaList.length; i++) if (i % W === w) idxs.push(i);
    return parseFingerprints(fpBuf, idxs);
  });

  const singlePartial = matchPartial(longFeat, db);
  const shardPartial = mergePartialShards(
    metaList,
    shardDbs.map((sdb) => evalPartialShard(longFeat, sdb.tracks, penJoint, penMc, DEFAULT_CONFIG)),
    DEFAULT_CONFIG
  );
  for (let i = 0; i < singlePartial.length; i++) {
    assert(
      singlePartial[i].name === shardPartial[i].name &&
        singlePartial[i].shift === shardPartial[i].shift &&
        Math.abs(singlePartial[i].score - shardPartial[i].score) < 1e-12,
      `4-shard partial mismatch at rank ${i}`
    );
  }

  const s1a = shardDbs.map((sdb) => evalStage1aShard(longFeat, sdb.tracks, penJoint, penMc, DEFAULT_CONFIG));
  let coarseLists = s1a.map((x) => x.coarseItems);
  let offsets = null;
  const fullTargets = selectStage1FullTargets(coarseLists, metaList.length, s1a.some((x) => x.prescreen), DEFAULT_CONFIG);
  assert(fullTargets.length === DEFAULT_CONFIG.stage1PrescreenTopK, "30 s final should prescreen then run the full pass");
  if (fullTargets.length > 0) {
    const fullItems = shardDbs.map((sdb, w) =>
      evalStage1aFullShard(longFeat, sdb.tracks, s1a[w], fullTargets.filter((idx) => idx % W === w), penJoint, penMc, DEFAULT_CONFIG)
    );
    const merged = mergeStage1aFull(coarseLists, fullItems);
    coarseLists = merged.coarseItemLists;
    offsets = { offJ: merged.offJ, offM: merged.offM };
  }
  const refineTargets = selectStage1RefineTargets(coarseLists, metaList.length, DEFAULT_CONFIG);
  const s1b = shardDbs.map((sdb, w) =>
    evalStage1bRefineShard(
      longFeat,
      sdb.tracks,
      s1a[w],
      refineTargets.filter((idx) => idx % W === w),
      penJoint,
      penMc,
      DEFAULT_CONFIG,
      offsets
    )
  );
  const useWin = shouldUseMultiWindow(longFeat, DEFAULT_CONFIG);
  const winRes = useWin
    ? shardDbs.map((sdb, w) => evalWindowShard(longFeat, sdb.tracks, s1b[w].detailsByIdx, penJoint, penMc, DEFAULT_CONFIG))
    : null;
  const mergedS1 = mergeStage1AndSelectShortlist(
    metaList,
    s1b.map((x) => x.items),
    winRes,
    useWin,
    DEFAULT_CONFIG
  );
  const dtwRes = shardDbs.map((sdb, w) =>
    evalStage2DtwShard(
      longFeat,
      sdb.tracks,
      s1b[w].detailsByIdx,
      mergedS1.shortlist.filter((idx) => idx % W === w),
      DEFAULT_CONFIG
    )
  );
  const shardRanked = mergeFinalShards(metaList, mergedS1, dtwRes, useWin, DEFAULT_CONFIG);
  const ktReqs = keyTrackRequests(shardRanked, DEFAULT_CONFIG);
  const shardFinal = attachKeyTracks(
    shardRanked,
    shardDbs.flatMap((sdb) => evalKeyTrackShard(longFeat, sdb.tracks, ktReqs, DEFAULT_CONFIG)),
    DEFAULT_CONFIG
  );
  for (let i = 0; i < longFinal.length; i++) {
    assert(
      longFinal[i].name === shardFinal[i].name &&
        longFinal[i].shift === shardFinal[i].shift &&
        longFinal[i].confidence === shardFinal[i].confidence &&
        JSON.stringify(longFinal[i].shiftPath) === JSON.stringify(shardFinal[i].shiftPath) &&
        Math.abs(longFinal[i].score - shardFinal[i].score) < 1e-12,
      `4-shard final mismatch at rank ${i}`
    );
  }
  for (const sdb of shardDbs) clearSessionCaches(sdb);
  log(`PASS: 4-shard parallel API bit-exact parity (all ${db.tracks.length} ranks, shifts, paths & scores identical)`);
}

// 10. Smooth PFA FFT exactness (N = 288, 320, 384, 576, 640, 768) vs direct DFT & round-trip
{
  let s = 424242;
  const rnd = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return (s / 4294967296) * 2.0 - 1.0;
  };
  assert(nextSmoothFft(280) === 288 && nextSmoothFft(300) === 320 && nextSmoothFft(540) === 576, "nextSmoothFft mismatch");
  for (const N of [288, 320, 384, 576, 640, 768]) {
    const inRe = new Float64Array(N);
    const inIm = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      inRe[i] = rnd();
      inIm[i] = rnd();
    }
    const re = inRe.slice();
    const im = inIm.slice();
    fftSmooth(re, im, false);
    // Spot-check 5 arbitrary bins against exact O(N) direct DFT formula
    for (const k of [0, 1, 7, N >> 1, N - 3]) {
      let dr = 0.0;
      let di = 0.0;
      const step = (-2.0 * Math.PI * k) / N;
      for (let n = 0; n < N; n++) {
        const ang = step * n;
        const c = Math.cos(ang);
        const sn = Math.sin(ang);
        dr += inRe[n] * c - inIm[n] * sn;
        di += inRe[n] * sn + inIm[n] * c;
      }
      const err = Math.hypot(re[k] - dr, im[k] - di);
      assert(err < 1e-10, `fftSmooth(N=${N}) DFT bin ${k} err=${err}`);
    }
    fftSmooth(re, im, true);
    let rtErr = 0.0;
    for (let i = 0; i < N; i++) {
      const e = Math.hypot(re[i] - inRe[i], im[i] - inIm[i]);
      if (e > rtErr) rtErr = e;
    }
    assert(rtErr < 1e-12, `fftSmooth(N=${N}) round-trip err=${rtErr}`);
  }
  log("PASS: Smooth PFA FFT (288/320/384/576/640/768) exact DFT & round-trip < 1e-12");
}

// 11. 4-shard live pipeline (unit cache + sub-window cache + Stage 1.5 Banded Circular DTW) bit-exact parity
{
  const { header: shardHeader } = parseFingerprintsHeader(fpBuf);
  const metaList = buildCanonicalTracksMeta(shardHeader);
  const W = 4;
  const shardDbs = Array.from({ length: W }, (_, w) => {
    const idxs = [];
    for (let i = 0; i < metaList.length; i++) if (i % W === w) idxs.push(i);
    return parseFingerprints(fpBuf, idxs);
  });

  // Synthesize a 22s streaming-like feature timeline with startFrame & stableEndFrame across 2 consecutive ticks
  const totalF = Math.round(22 * POOLED_FPS); // ~474 frames
  const mkTimelineFeat = (startF, lenF, stableEnd) => {
    const aAll = new Float32Array(12 * lenF);
    const aMel = new Float32Array(12 * lenF);
    const aCon = new Float32Array(12 * lenF);
    const aDtw = new Float32Array(12 * lenF);
    for (let t = 0; t < lenF; t++) {
      const gt = startF + t;
      const ft = gt % target.frames;
      const sh = gt < 250 ? 2 : 5;
      const r = ((sh % 12) + 12) % 12;
      for (let p = 0; p < 12; p++) {
        const sp = (p - r + 12) % 12;
        const dst = p * lenF + t;
        const src = sp * target.frames + ft;
        aAll[dst] = target.weighted[src];
        aMel[dst] = target.melody[src];
        aCon[dst] = target.contrast[src];
        aDtw[dst] = target.weighted[src];
      }
    }
    return {
      allCorr: normalizeFramewise(aAll, lenF),
      melodyCorr: normalizeFramewise(aMel, lenF),
      melodyContrast: normalizeFramewise(aCon, lenF),
      dtwChroma: normalizeFramewise(filterTopKChroma(aDtw, lenF, 3), lenF),
      frames: lenF,
      durationSec: lenF / POOLED_FPS,
      startFrame: startF,
      stableEndFrame: stableEnd,
    };
  };

  const win20 = Math.round(20 * POOLED_FPS); // 431 frames -> 3 x 10s sub-windows
  const ticks = [
    mkTimelineFeat(0, win20, win20 - 8),
    mkTimelineFeat(22, win20, 22 + win20 - 8), // +1s advance: exercises liveUnitCache, liveWinCache & liveDtwCache hits
  ];
  assert(totalF >= 22 + win20, "timeline length check");

  for (let ti = 0; ti < ticks.length; ti++) {
    const feat = ticks[ti];
    const single = matchPartialLive(feat, db, DEFAULT_CONFIG, null, 20 + ti);
    const ranges = liveSubWindowRanges(feat.frames, DEFAULT_CONFIG, feat.startFrame || 0);
    assert(ranges && ranges.length === 3, `expected 3 sub-windows on 20s tick ${ti}`);
    const perWinByShard = shardDbs.map((sdb) =>
      evalLiveShardWindows(feat, sdb.tracks, penJoint, penMc, DEFAULT_CONFIG, null, ranges)
    );
    const fuseCfg = liveFusionConfig(DEFAULT_CONFIG, true);
    const s1States = ranges.map((_, w) =>
      selectLiveDtwShortlist(metaList, perWinByShard.map((r) => r[w]), fuseCfg)
    );
    const shortlistsPerWin = s1States.map((s) => s.shortlist);
    const dtwByShard = shardDbs.map((sdb) =>
      evalLiveDtwShardWindows(feat, sdb.tracks, shortlistsPerWin, DEFAULT_CONFIG, ranges)
    );
    const lists = s1States.map((s, w) =>
      mergeLiveWindowWithDtw(metaList, s, dtwByShard.map((r) => r[w]), fuseCfg)
    );
    const combined = combineLiveSubWindows(lists);
    const sharded = attachKeyTracks(
      combined,
      shardDbs.flatMap((sdb) => evalKeyTrackShard(feat, sdb.tracks, keyTrackRequests(combined, DEFAULT_CONFIG, true), DEFAULT_CONFIG, true)),
      DEFAULT_CONFIG
    );

    assert(single[0].name === target.name, `live 20s tick ${ti} expected ${target.name}, got ${single[0].name}`);
    // The key change at global frame 250 (+2 -> +5) spans two loops of the 20 s window.
    assert(
      JSON.stringify(single[0].shiftPath) === JSON.stringify([2, 5]),
      `live 20s tick ${ti} whole-window key track expected [2,5], got ${JSON.stringify(single[0].shiftPath)}`
    );
    for (let i = 0; i < single.length; i++) {
      assert(
        single[i].name === sharded[i].name &&
          single[i].shift === sharded[i].shift &&
          single[i].confidence === sharded[i].confidence &&
          JSON.stringify(single[i].shiftPath) === JSON.stringify(sharded[i].shiftPath) &&
          Math.abs(single[i].score - sharded[i].score) < 1e-12 &&
          Math.abs(single[i].evidence - sharded[i].evidence) < 1e-12,
        `4-shard live parity mismatch at tick ${ti} rank ${i}`
      );
    }
  }
  clearSessionCaches(db);
  for (const sdb of shardDbs) clearSessionCaches(sdb);
  log("PASS: 4-shard live pipeline (unit/window/DTW/key-track cache + Banded Circular DTW) bit-exact parity, 20 s key track [2,5]");
}

// 12. Wide-BPM tolerance (ultra-slow 66 BPM .. fast 220 BPM) + fine BPM estimation + short slow loop-seam
{
  const synthTempoClip = (tr, targetBpm, durSec, shiftSt = 0, startOffsetFrac = 0.0, noiseAmp = 0.08) => {
    const speed = targetBpm / REF_BPM; // >1 faster, <1 slower
    const F = tr.frames;
    const nFrames = Math.round(durSec * POOLED_FPS);
    const aAll = new Float32Array(12 * nFrames);
    const aMel = new Float32Array(12 * nFrames);
    const aCon = new Float32Array(12 * nFrames);
    const aDtw = new Float32Array(12 * nFrames);
    let seed = Math.round(targetBpm * 100) + 999;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    const r = ((shiftSt % 12) + 12) % 12;
    const startPos = startOffsetFrac * F;
    for (let t = 0; t < nFrames; t++) {
      const pos = (startPos + t * speed) % F;
      const i0 = Math.floor(pos);
      const i1 = (i0 + 1) % F;
      const fr = pos - i0;
      for (let p = 0; p < 12; p++) {
        const sp = (p - r + 12) % 12;
        const dst = p * nFrames + t;
        const s0 = sp * F + i0;
        const s1 = sp * F + i1;
        const n = rand() * noiseAmp;
        aAll[dst] = tr.weighted[s0] * (1 - fr) + tr.weighted[s1] * fr + n;
        aMel[dst] = tr.melody[s0] * (1 - fr) + tr.melody[s1] * fr + n;
        aCon[dst] = tr.contrast[s0] * (1 - fr) + tr.contrast[s1] * fr + n * 0.5;
        aDtw[dst] = tr.weighted[s0] * (1 - fr) + tr.weighted[s1] * fr + n;
      }
    }
    return {
      allCorr: normalizeFramewise(aAll, nFrames),
      melodyCorr: normalizeFramewise(aMel, nFrames),
      melodyContrast: normalizeFramewise(aCon, nFrames),
      dtwChroma: normalizeFramewise(filterTopKChroma(aDtw, nFrames, 3), nFrames),
      frames: nFrames,
      durationSec: durSec,
    };
  };

  // Test ultra-slow (66 BPM = 0.40x), half-time (82.5 BPM = 0.50x), slow (110 BPM), boundary (140 & 195 BPM),
  // fast (220 BPM = 1.33x), plus short 14 s half-time clip straddling the loop seam.
  const cases = [
    { bpm: 66.0, dur: 38.0, shift: 3, off: 0.1, label: "66 BPM (0.40x)" },
    { bpm: 82.5, dur: 30.0, shift: -2, off: 0.2, label: "82.5 BPM (0.50x)" },
    { bpm: 110.0, dur: 24.0, shift: 5, off: 0.0, label: "110 BPM (0.67x)" },
    { bpm: 140.0, dur: 20.0, shift: 2, off: 0.05, label: "140 BPM boundary (0.85x)" },
    { bpm: 195.0, dur: 20.0, shift: -1, off: 0.1, label: "195 BPM boundary (1.18x)" },
    { bpm: 220.0, dur: 18.0, shift: -4, off: 0.15, label: "220 BPM (1.33x)" },
    { bpm: 82.5, dur: 14.0, shift: 1, off: 0.65, label: "82.5 BPM short seam (14s)" },
  ];
  for (const c of cases) {
    const feat = synthTempoClip(target, c.bpm, c.dur, c.shift, c.off);
    const res = matchFinal(feat, db);
    clearSessionCaches(db);
    assert(
      res[0].name === target.name && res[0].shift === c.shift,
      `wide Final ${c.label} failed: got ${JSON.stringify(res[0])}`
    );
    assert(
      typeof res[0].bpm === "number" && Math.abs(res[0].bpm - c.bpm) <= 1.5,
      `wide Final ${c.label} BPM mismatch: expected ~${c.bpm}, got ${res[0].bpm}`
    );
  }
  // Core-first gate check: clean 165 BPM skips wide scan; 140 BPM boundary triggers wide scan.
  {
    const f165 = synthTempoClip(target, 165.0, 20.0, 0, 0.0, 0.05);
    const s165 = evalStage1aShard(f165, db.tracks, penJoint, penMc, DEFAULT_CONFIG, null);
    assert(
      shouldTriggerWideFromCore([s165.coarseItems], db.tracks.length, DEFAULT_CONFIG) === false,
      "clean 165 BPM clip should skip wide scan (Core-First 0 ms overhead)"
    );
    const f140 = synthTempoClip(target, 140.0, 20.0, 0, 0.0, 0.05);
    const s140 = evalStage1aShard(f140, db.tracks, penJoint, penMc, DEFAULT_CONFIG, null);
    assert(
      shouldTriggerWideFromCore([s140.coarseItems], db.tracks.length, DEFAULT_CONFIG) === true,
      "140 BPM boundary clip must trigger wide scan"
    );
    clearSessionCaches(db);
  }
  log("PASS: wide-BPM Final recovery & fine BPM estimation (66 / 82.5 / 110 / 140 / 195 / 220 BPM + short seam + Core-First gate)");

  // 13. Live wide-BPM discovery & real-time BPM tracking (82.5 BPM ultra-slow & 220 BPM fast)
  for (const liveBpm of [82.5, 220.0]) {
    const liveFeat = synthTempoClip(target, liveBpm, 10.0, 2, 0.25, 0.05);
    const tempo = createLiveTempo(DEFAULT_CONFIG);
    let ranked = null;
    for (let k = 1; k <= 4; k++) {
      ranked = matchPartialLive(liveFeat, db, DEFAULT_CONFIG, tempo, k * 2.5);
    }
    clearSessionCaches(db);
    assert(
      ranked[0].name === target.name && ranked[0].shift === 2,
      `live wide BPM ${liveBpm} failed: got ${JSON.stringify(ranked[0])} (tempo.rate=${tempo.rate})`
    );
    assert(
      typeof ranked[0].bpm === "number" && Math.abs(ranked[0].bpm - liveBpm) <= 2.5,
      `live wide BPM ${liveBpm} estimate out of range: got ${ranked[0].bpm}`
    );
  }
  log("PASS: Live wide-BPM discovery & tracking (82.5 BPM & 220 BPM jumped and locked within +-2.5 BPM)");

  // 14. 4-shard wide-BPM Final bit-exact parity at 82.5 BPM
  {
    const slowFeat = synthTempoClip(target, 82.5, 30.0, -3, 0.1);
    const single = matchFinal(slowFeat, db);
    clearSessionCaches(db);

    const { header: shHdr } = parseFingerprintsHeader(fpBuf);
    const metaList = buildCanonicalTracksMeta(shHdr);
    const W = 4;
    const shardDbs = Array.from({ length: W }, (_, w) => {
      const idxs = [];
      for (let i = 0; i < metaList.length; i++) if (i % W === w) idxs.push(i);
      return parseFingerprints(fpBuf, idxs);
    });
    const wideCtx = createWideTempoCtx(slowFeat, DEFAULT_CONFIG);
    const wideLists = shardDbs.map((sdb) => evalWideTempoBatch(sdb.tracks, wideCtx, penJoint, penMc, DEFAULT_CONFIG));
    const activeRates = selectFinalAnchorRatesFromWide(wideLists, metaList.length, wideCtx.wideRates, DEFAULT_CONFIG);
    assert(activeRates.some((r) => Math.abs(r - 2.0) < 0.05), `expected wide anchor ~2.0, got ${JSON.stringify(activeRates)}`);

    const s1a = shardDbs.map((sdb) => evalStage1aShard(slowFeat, sdb.tracks, penJoint, penMc, DEFAULT_CONFIG, activeRates));
    let coarseLists = s1a.map((x) => x.coarseItems);
    let offsets = null;
    const fullTargets = selectStage1FullTargets(coarseLists, metaList.length, s1a.some((x) => x.prescreen), DEFAULT_CONFIG);
    if (fullTargets.length > 0) {
      const fullItems = shardDbs.map((sdb, w) =>
        evalStage1aFullShard(slowFeat, sdb.tracks, s1a[w], fullTargets.filter((idx) => idx % W === w), penJoint, penMc, DEFAULT_CONFIG)
      );
      const merged = mergeStage1aFull(coarseLists, fullItems);
      coarseLists = merged.coarseItemLists;
      offsets = { offJ: merged.offJ, offM: merged.offM };
    }
    const refineTargets = selectStage1RefineTargets(coarseLists, metaList.length, DEFAULT_CONFIG, activeRates);
    const s1b = shardDbs.map((sdb, w) =>
      evalStage1bRefineShard(slowFeat, sdb.tracks, s1a[w], refineTargets.filter((idx) => idx % W === w), penJoint, penMc, DEFAULT_CONFIG, offsets)
    );
    const useWin = shouldUseMultiWindow(slowFeat, DEFAULT_CONFIG);
    const winRes = useWin
      ? shardDbs.map((sdb, w) => evalWindowShard(slowFeat, sdb.tracks, s1b[w].detailsByIdx, penJoint, penMc, DEFAULT_CONFIG))
      : null;
    const mergedS1 = mergeStage1AndSelectShortlist(metaList, s1b.map((x) => x.items), winRes, useWin, DEFAULT_CONFIG);
    const dtwRes = shardDbs.map((sdb, w) =>
      evalStage2DtwShard(slowFeat, sdb.tracks, s1b[w].detailsByIdx, mergedS1.shortlist.filter((idx) => idx % W === w), DEFAULT_CONFIG)
    );
    const shardRanked = mergeFinalShards(metaList, mergedS1, dtwRes, useWin, DEFAULT_CONFIG);
    const ktReqs = keyTrackRequests(shardRanked, DEFAULT_CONFIG);
    const shardFinal = attachKeyTracks(
      shardRanked,
      shardDbs.flatMap((sdb) => evalKeyTrackShard(slowFeat, sdb.tracks, ktReqs, DEFAULT_CONFIG)),
      DEFAULT_CONFIG
    );
    for (let i = 0; i < single.length; i++) {
      assert(
        single[i].name === shardFinal[i].name &&
          single[i].shift === shardFinal[i].shift &&
          single[i].bpm === shardFinal[i].bpm &&
          Math.abs(single[i].score - shardFinal[i].score) < 1e-12,
        `4-shard wide-BPM final parity mismatch at rank ${i}: ${JSON.stringify(single[i])} vs ${JSON.stringify(shardFinal[i])}`
      );
    }
    for (const sdb of shardDbs) clearSessionCaches(sdb);
    log(`PASS: 4-shard wide-BPM Final bit-exact parity at 82.5 BPM (est=${single[0].bpm} BPM, all ${single.length} tracks identical)`);
  }

  // 14b. 4-shard non-circular wide-BPM Final bit-exact parity (exercises skipRates core-reuse + 0ms buildPrescreenFromWide)
  {
    const fastLongFeat = synthTempoClip(target, 220.0, 32.0, 2, 0.15); // 689f >= 600f -> non-circular, reuseCore & 0ms 1aRe!
    const single = matchFinal(fastLongFeat, db);
    clearSessionCaches(db);
    assert(single[0].name === target.name && single[0].shift === 2 && Math.abs(single[0].bpm - 220.0) <= 1.5,
      `non-circular wide Final 220 BPM failed: ${JSON.stringify(single[0])}`);

    const { header: shHdr } = parseFingerprintsHeader(fpBuf);
    const metaList = buildCanonicalTracksMeta(shHdr);
    const W = 4;
    const shardDbs = Array.from({ length: W }, (_, w) => {
      const idxs = [];
      for (let i = 0; i < metaList.length; i++) if (i % W === w) idxs.push(i);
      return parseFingerprints(fpBuf, idxs);
    });
    const core = DEFAULT_CONFIG.anchorRates;
    const coreS1a = shardDbs.map((sdb) => evalStage1aShard(fastLongFeat, sdb.tracks, penJoint, penMc, DEFAULT_CONFIG, null));
    const coreStates = new Map();
    for (const x of coreS1a) for (const [k, v] of x.statesByIdx) coreStates.set(k, v);
    const wideCtx = createWideTempoCtx(fastLongFeat, DEFAULT_CONFIG, { skipRates: core });
    assert(!wideCtx.wideRates.some((r) => Math.abs(r - 1.0) < 1e-4), "skipRates should omit core 1.0");
    const wideLists = shardDbs.map((sdb) => evalWideTempoBatch(sdb.tracks, wideCtx, penJoint, penMc, DEFAULT_CONFIG));
    const unified = mergeCoreAndWideResults(core, coreStates, wideCtx.wideRates, wideLists, metaList.length, penJoint, penMc);
    const activeRates = selectFinalAnchorRatesFromWide([unified.batchList], metaList.length, unified.wideRates, DEFAULT_CONFIG, true, fastLongFeat.frames);
    assert(canReuseWideAsPrescreen(DEFAULT_CONFIG, fastLongFeat.frames, activeRates), "expected prescreen reuse on 32s 220 BPM");
    const synth = buildPrescreenFromWide(unified.wideRates, unified.batchList, activeRates, penJoint, penMc);
    const shardCtxs = shardDbs.map((_, w) => {
      const stMap = new Map();
      for (const tr of shardDbs[w].tracks) stMap.set(tr.globalIdx, synth.statesByIdx.get(tr.globalIdx));
      return {
        useCoarseToFine: true,
        circular: false,
        prescreen: true,
        rates: activeRates,
        audioFeatsByR: null,
        audioFftCachesByR: null,
        statesByIdx: stMap,
        audioStretchCache: new Map(),
        audioFftCachesByKey: new Map(),
        coarseItems: synth.coarseItems.filter((it) => it.globalIdx % W === w),
      };
    });
    let coarseLists = [synth.coarseItems];
    const fullTargets = selectStage1FullTargets(coarseLists, metaList.length, true, DEFAULT_CONFIG);
    const fullItems = shardDbs.map((sdb, w) =>
      evalStage1aFullShard(fastLongFeat, sdb.tracks, shardCtxs[w], fullTargets.filter((idx) => idx % W === w), penJoint, penMc, DEFAULT_CONFIG)
    );
    const merged = mergeStage1aFull(coarseLists, fullItems);
    coarseLists = merged.coarseItemLists;
    const offsets = { offJ: merged.offJ, offM: merged.offM };
    const refineTargets = selectStage1RefineTargets(coarseLists, metaList.length, DEFAULT_CONFIG, activeRates);
    const s1b = shardDbs.map((sdb, w) =>
      evalStage1bRefineShard(fastLongFeat, sdb.tracks, shardCtxs[w], refineTargets.filter((idx) => idx % W === w), penJoint, penMc, DEFAULT_CONFIG, offsets)
    );
    const useWin = shouldUseMultiWindow(fastLongFeat, DEFAULT_CONFIG);
    const winRes = useWin
      ? shardDbs.map((sdb, w) => evalWindowShard(fastLongFeat, sdb.tracks, s1b[w].detailsByIdx, penJoint, penMc, DEFAULT_CONFIG))
      : null;
    const mergedS1 = mergeStage1AndSelectShortlist(metaList, s1b.map((x) => x.items), winRes, useWin, DEFAULT_CONFIG);
    const dtwRes = shardDbs.map((sdb, w) =>
      evalStage2DtwShard(fastLongFeat, sdb.tracks, s1b[w].detailsByIdx, mergedS1.shortlist.filter((idx) => idx % W === w), DEFAULT_CONFIG)
    );
    const shardRanked = mergeFinalShards(metaList, mergedS1, dtwRes, useWin, DEFAULT_CONFIG);
    const ktReqs = keyTrackRequests(shardRanked, DEFAULT_CONFIG);
    const shardFinal = attachKeyTracks(
      shardRanked,
      shardDbs.flatMap((sdb) => evalKeyTrackShard(fastLongFeat, sdb.tracks, ktReqs, DEFAULT_CONFIG)),
      DEFAULT_CONFIG
    );
    for (let i = 0; i < single.length; i++) {
      assert(
        single[i].name === shardFinal[i].name &&
          single[i].shift === shardFinal[i].shift &&
          single[i].bpm === shardFinal[i].bpm &&
          Math.abs(single[i].score - shardFinal[i].score) < 1e-12,
        `4-shard non-circular wide parity mismatch at rank ${i}`
      );
    }
    for (const sdb of shardDbs) clearSessionCaches(sdb);
    log(`PASS: 4-shard non-circular wide-BPM Final bit-exact parity at 220 BPM (core-reuse + 0ms prescreen, est=${single[0].bpm} BPM)`);
  }

  // 15. Canonical 165 BPM normalization of non-165 templates (e.g. MELANCHOLIC 140 BPM -> 165 BPM) & warm-up steps
  const mel = db.tracks.find((t) => t.name === "MELANCHOLIC ZONE");
  if (mel) {
    assert(mel.origBpm === 140 && mel.baseBpm === REF_BPM && Math.abs(mel.frames - 250) <= 2,
      `expected MELANCHOLIC normalized 140->165 BPM (~250f), got origBpm=${mel.origBpm} frames=${mel.frames}`);
    const feat165 = synthTempoClip(mel, 165.0, 16.0, 0, 0.0, 0.05);
    const res165 = matchFinal(feat165, db);
    clearSessionCaches(db);
    assert(res165[0].name === "MELANCHOLIC ZONE" && Math.abs(res165[0].bpm - 165.0) <= 1.5,
      `MELANCHOLIC 165 BPM failed: ${JSON.stringify(res165[0])}`);
    log(`PASS: non-165 template canonicalization (MELANCHOLIC 140->165 BPM, frames=${mel.frames}, est=${res165[0].bpm} BPM)`);
  }
  {
    const steps = finalWarmUpSteps(db.tracks.slice(0, 6), penJoint, penMc, DEFAULT_CONFIG);
    assert(steps.length >= 6, `expected >=6 warm-up steps, got ${steps.length}`);
    for (const step of steps) step();
    clearSessionCaches(db);
    log(`PASS: finalWarmUpSteps (${steps.length} steps) executed cleanly`);
  }
}
