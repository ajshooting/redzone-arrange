/**
 * Accuracy check for the extension's continuous monitor (live "直近 N 秒" estimation).
 *
 * Replays every clip in zone_sounds2/ through the extension's own code path, the same way
 * extension/worker.js does while monitoring: audio is pushed into StreamingAudioExtractor and
 * every --step seconds the latest --window seconds are matched with matchPartialLive() and
 * smoothed with createLiveSmoother(). Reports how often the right song is ranked first.
 *
 *   node experiments/eval_live.mjs                      # 10 s window, one update per second
 *   node experiments/eval_live.mjs --window 20
 *   node experiments/eval_live.mjs --mod                # synthetic key change every 4-8 s
 *   node experiments/eval_live.mjs --medley             # 2-song medleys, adds switch latency
 *   node experiments/eval_live.mjs --set liveSmoothing=false --set partialMaxBlocks=4
 *   node experiments/eval_live.mjs --labels             # list clips and their inferred song
 *
 * --set overrides any DEFAULT_CONFIG key of extension/matcher.js, so each improvement can be
 * switched off. The state before the 2026-12 live-accuracy work is:
 *   --set partialLoopTemplates=false --set partialMaxBlocks=4 --set liveSmoothing=false \
 *   --set liveSubWindowSec=Infinity --set "partialRates=[0.94,1.0,1.06]" --set "liveTempoRates=[1.0]"
 * and v1.1.0 (before the session tempo) is:
 *   --set "partialRates=[0.94,1.0,1.06]" --set "liveTempoRates=[1.0]"
 *   node experiments/eval_live.mjs --tempo 1.06       # every clip played 6 % faster
 *   node experiments/eval_live.mjs --contrast 1.5     # melody local-contrast window (s) of the audio side
 *
 * Needs node and ffmpeg (mp3s are decoded through a pipe; nothing is written to disk).
 * One full run takes a few minutes; separate configs can run in parallel shells.
 */

import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { StreamingAudioExtractor, TARGET_SR } from "../extension/dsp.js";
import { DEFAULT_CONFIG, createLiveSmoother, createLiveTempo, matchPartialLive, parseFingerprints } from "../extension/matcher.js";

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");

// ---- CLI ----
const opts = { window: 10, step: 1, mod: false, medley: false, limit: Infinity, verbose: false, labels: false, tempo: 1, contrast: undefined, set: {} };
for (let i = 2; i < process.argv.length; i++) {
  const a = process.argv[i];
  const next = () => process.argv[++i];
  if (a === "--window") opts.window = Number(next());
  else if (a === "--step") opts.step = Number(next());
  else if (a === "--mod") opts.mod = true;
  else if (a === "--medley") opts.medley = true;
  else if (a === "--limit") opts.limit = Number(next());
  else if (a === "--verbose") opts.verbose = true;
  else if (a === "--labels") opts.labels = true;
  else if (a === "--tempo") opts.tempo = Number(next());
  else if (a === "--contrast") opts.contrast = Number(next());
  else if (a === "--set") {
    const [k, v] = next().split("=");
    opts.set[k] = v === "Infinity" ? Infinity : JSON.parse(v);
  } else throw new Error(`unknown option ${a}`);
}
const cfg = { ...DEFAULT_CONFIG, ...opts.set };

// ---- data ----
const buf = fs.readFileSync(path.join(ROOT, "extension/data/fingerprints.bin"));
const db = parseFingerprints(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));

// Ground truth from the file name (same results as redzone_arrange/labels.py infer_label on
// zone_sounds2), except that the "Mermaid …" arranges count as MAR-MAID, as in the README.
function inferLabel(fileName) {
  const norm = (s) => ` ${s.toUpperCase().replace(/[^A-Z0-9]+/g, " ").trim()} `;
  const title = norm(fileName.replace(/\.\w+$/, "").replace(/\s*\[[A-Za-z0-9_-]{8,15}\]\s*$/, ""));
  if (title.includes(" MERMAID ")) return "MAR-MAID.mid";
  let best = null;
  for (const t of db.tracks) {
    const name = norm(t.name).trim();
    if (!name) continue; // a name without ASCII letters (e.g. Japanese only) cannot be matched to a file name
    const words = name.split(" ");
    const zi = words.indexOf("ZONE");
    const core = zi > 0 ? words.slice(0, zi).join(" ") : name;
    for (const p of [name, core, core.replace(/ /g, "") + "ZONE"]) {
      // most specific pattern wins; ties go to the shorter song name (RED ZONE over RED ZONE SHRINE)
      const score = p.length * 100 - name.length;
      if (title.includes(` ${p} `) && (!best || score > best.score)) best = { file: t.filename, score };
    }
  }
  return best ? best.file : null;
}

function decode(file) {
  return new Promise((resolve, reject) => {
    // --tempo: change the speed without changing the pitch (ffmpeg atempo)
    const filter = opts.tempo !== 1 ? ["-af", `atempo=${opts.tempo}`] : [];
    const p = spawn("ffmpeg", ["-v", "error", "-i", file, ...filter, "-ac", "1", "-ar", String(TARGET_SR), "-f", "f32le", "-"]);
    const chunks = [];
    p.stdout.on("data", (c) => chunks.push(c));
    p.on("error", reject);
    p.on("close", (code) => {
      if (code !== 0) return reject(new Error(`ffmpeg failed (${code}) on ${file}`));
      const b = Buffer.concat(chunks);
      resolve(new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4).slice());
    });
  });
}

function rng(seed) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
}

// Synthetic modulation: key shift (semitones) as a function of time, changing every 4-8 s.
function modSchedule(seed, durationSec) {
  const r = rng(seed);
  const segs = [];
  let t = 0;
  let cur = 0;
  while (t < durationSec + 1) {
    const len = 4 + 4 * r();
    segs.push({ t0: t, t1: t + len, shift: cur });
    let step = 0;
    while (step === 0) step = Math.round((r() * 2 - 1) * 5);
    cur = ((((cur + step + 6) % 12) + 12) % 12) - 6;
    t += len;
  }
  return (sec) => (segs.find((s) => sec >= s.t0 && sec < s.t1) || segs[segs.length - 1]).shift;
}

// Roll the pitch axis of every frame of a live feature window by the shift at its time.
function applyMod(feat, shiftAt, tEnd) {
  const F = feat.frames;
  const fps = F / feat.durationSec;
  const out = { ...feat };
  for (const key of ["allCorr", "melodyCorr", "melodyContrast", "dtwChroma"]) {
    const src = feat[key];
    const dst = new Float32Array(src.length);
    for (let f = 0; f < F; f++) {
      const sh = shiftAt(tEnd - (F - f) / fps);
      for (let p = 0; p < 12; p++) dst[((((p + sh) % 12) + 12) % 12) * F + f] = src[p * F + f];
    }
    out[key] = dst;
  }
  return out;
}

const audioDir = path.join(ROOT, "zone_sounds2");
if (opts.labels) {
  for (const name of fs.readdirSync(audioDir).filter((f) => f.endsWith(".mp3")).sort()) {
    console.log(`${String(inferLabel(name)).padEnd(24)} ${name}`);
  }
  process.exit(0);
}
let clips = [];
for (const name of fs.readdirSync(audioDir).filter((f) => f.endsWith(".mp3")).sort()) {
  const label = inferLabel(name);
  if (!label) {
    console.warn(`skip (no label): ${name}`);
    continue;
  }
  clips.push({ name, label, pcm: await decode(path.join(audioDir, name)) });
  if (clips.length >= opts.limit) break;
}

// Medleys: first 20 s of clip A followed by the first 20 s of clip B (different songs).
if (opts.medley) {
  const r = rng(7);
  const pairs = [];
  const n20 = 20 * TARGET_SR;
  while (pairs.length < 24) {
    const a = clips[Math.floor(r() * clips.length)];
    const b = clips[Math.floor(r() * clips.length)];
    if (a.label === b.label) continue;
    const pa = a.pcm.subarray(0, Math.min(n20, a.pcm.length));
    const pb = b.pcm.subarray(0, Math.min(n20, b.pcm.length));
    const pcm = new Float32Array(pa.length + pb.length);
    pcm.set(pa, 0);
    pcm.set(pb, pa.length);
    const boundary = pa.length / TARGET_SR;
    pairs.push({ name: `${a.name.slice(0, 20)} + ${b.name.slice(0, 20)}`, label: a.label, labelB: b.label, boundary, pcm });
  }
  clips = pairs;
}

// ---- replay ----
let n = 0, top1 = 0, top3 = 0, rr = 0, flips = 0, flipDen = 0, ms = 0;
const latencies = [];
for (const [ci, clip] of clips.entries()) {
  const ext = new StreamingAudioExtractor(TARGET_SR, 120, opts.contrast);
  const smoother = createLiveSmoother(cfg);
  const tempo = createLiveTempo(cfg);
  const shiftAt = opts.mod ? modSchedule(1000 + ci, clip.pcm.length / TARGET_SR) : null;
  const dur = clip.pcm.length / TARGET_SR;
  let pushed = 0, prevTop = null, switchedAt = null, hits = 0, cn = 0;
  for (let t = 3; t <= dur + 1e-6; t += opts.step) {
    const upto = Math.min(clip.pcm.length, Math.round(t * TARGET_SR));
    for (; pushed < upto; pushed += 4096) ext.pushChunk(clip.pcm.subarray(pushed, Math.min(upto, pushed + 4096)));
    pushed = upto;
    if (ext.getTailRms(opts.window) < 0.0012) continue; // the worker skips silent windows too
    let feat = ext.extractFeatures(opts.window);
    if (shiftAt) feat = applyMod(feat, shiftAt, t);
    const t0 = performance.now();
    const ranked = smoother.update(matchPartialLive(feat, db, cfg, tempo, t), t);
    ms += performance.now() - t0;

    const label = clip.boundary !== undefined && t > clip.boundary ? clip.labelB : clip.label;
    const rank = ranked.findIndex((r) => r.filename === label);
    n++, cn++;
    if (rank === 0) top1++, hits++;
    if (rank >= 0 && rank < 3) top3++;
    if (rank >= 0) rr += 1 / (rank + 1);
    const top = ranked[0].filename;
    if (prevTop !== null) flipDen++, (flips += top !== prevTop ? 1 : 0);
    prevTop = top;
    if (clip.boundary !== undefined && t >= clip.boundary && switchedAt === null && top === clip.labelB) switchedAt = t;
  }
  if (clip.boundary !== undefined) latencies.push((switchedAt ?? dur + 5) - clip.boundary);
  if (opts.verbose) console.log(`${String(Math.round((100 * hits) / Math.max(cn, 1))).padStart(4)}%  ${clip.label.padEnd(20)} ${clip.name}`);
}

const pct = (x) => `${(100 * x).toFixed(1)}%`;
const setDesc = Object.keys(opts.set).length
  ? ` set ${Object.entries(opts.set).map(([k, v]) => `${k}=${v}`).join(" ")}`
  : "";
console.log(
  `window=${opts.window || "全体"}s step=${opts.step}s${opts.mod ? " mod" : ""}${opts.medley ? " medley" : ""}${opts.tempo !== 1 ? ` tempo=${opts.tempo}` : ""}${setDesc}\n` +
    `  clips=${clips.length} updates=${n}  top1 ${pct(top1 / n)}  top3 ${pct(top3 / n)}  MRR ${(rr / n).toFixed(3)}` +
    `  flip ${pct(flips / Math.max(flipDen, 1))}  ${(ms / n).toFixed(0)} ms/update (1 thread)` +
    (latencies.length ? `  switch ${(latencies.reduce((a, b) => a + b, 0) / latencies.length).toFixed(1)} s` : "")
);
