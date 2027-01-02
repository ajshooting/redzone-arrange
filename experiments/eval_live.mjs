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
 *   node experiments/eval_live.mjs --collab 8           # whole clips back to back, 8 per sequence
 *   node experiments/eval_live.mjs --dir <folder> --label-file <tsv>   # another clip folder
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
 * --collab K plays the clips (shuffled with a fixed seed) back to back in sequences of K whole
 * clips, the way a collab video strings parts together, and reports the switch latency too.
 * --label-file reads "<file name or its trailing [id]>\t<song name>" lines instead of inferring
 * the song from the file name.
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
const opts = { window: 10, step: 1, mod: false, medley: false, collab: 0, dir: null, labelFile: null, limit: Infinity, verbose: false, labels: false, tempo: 1, contrast: undefined, set: {} };
for (let i = 2; i < process.argv.length; i++) {
  const a = process.argv[i];
  const next = () => process.argv[++i];
  if (a === "--window") opts.window = Number(next());
  else if (a === "--step") opts.step = Number(next());
  else if (a === "--mod") opts.mod = true;
  else if (a === "--medley") opts.medley = true;
  else if (a === "--collab") opts.collab = Number(next());
  else if (a === "--dir") opts.dir = next();
  else if (a === "--label-file") opts.labelFile = next();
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
let inferLabel = function inferLabelFromFileName(fileName) {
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
};

function buildAtempoFilter(tempo) {
  if (Math.abs(tempo - 1) < 1e-6) return [];
  const parts = [];
  let rem = tempo;
  while (rem < 0.5) {
    parts.push("atempo=0.5");
    rem /= 0.5;
  }
  while (rem > 2.0) {
    parts.push("atempo=2.0");
    rem /= 2.0;
  }
  parts.push(`atempo=${rem.toFixed(6)}`);
  return ["-af", parts.join(",")];
}

function decode(file) {
  return new Promise((resolve, reject) => {
    // --tempo: change the speed without changing the pitch (chains ffmpeg atempo for <0.5x or >2x)
    const filter = buildAtempoFilter(opts.tempo);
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

const audioDir = opts.dir ? path.resolve(opts.dir) : path.join(ROOT, "zone_sounds2");
if (opts.labelFile) {
  // "<file name or its trailing [id]>\t<song name>" lines
  const byKey = new Map(
    fs.readFileSync(opts.labelFile, "utf8").split("\n").filter((l) => l.includes("\t")).map((l) => l.split("\t").map((x) => x.trim()))
  );
  const byName = new Map(db.tracks.map((t) => [t.name, t.filename]));
  const fromFile = inferLabel;
  inferLabel = (fileName) => {
    const id = (fileName.match(/\[([A-Za-z0-9_-]{8,15})\]\.\w+$/) || [])[1];
    const name = byKey.get(fileName) ?? (id ? byKey.get(id) : undefined);
    return name ? byName.get(name) ?? null : fromFile(fileName);
  };
}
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
    const segs = [{ t0: 0, label: a.label }, { t0: pa.length / TARGET_SR, label: b.label }];
    pairs.push({ name: `${a.name.slice(0, 20)} + ${b.name.slice(0, 20)}`, label: a.label, segs, pcm });
  }
  clips = pairs;
}

// Collabs: whole clips back to back (fixed shuffle), K clips per sequence; labels follow the clip.
if (opts.collab > 0) {
  const r = rng(11);
  const order = clips.map((c, i) => [r(), i]).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
  const seqs = [];
  for (let s0 = 0; s0 < order.length; s0 += opts.collab) {
    const part = order.slice(s0, s0 + opts.collab).map((i) => clips[i]);
    const pcm = new Float32Array(part.reduce((a, c) => a + c.pcm.length, 0));
    const segs = [];
    let off = 0;
    for (const c of part) {
      pcm.set(c.pcm, off);
      segs.push({ t0: off / TARGET_SR, label: c.label });
      off += c.pcm.length;
    }
    seqs.push({ name: part.map((c) => c.name.slice(0, 12)).join(" + "), label: part[0].label, segs, pcm });
  }
  clips = seqs;
}

// ---- replay ----
let n = 0, top1 = 0, top3 = 0, rr = 0, flips = 0, flipDen = 0, ms = 0;
const latencies = [];
const bpmHits = [];
for (const [ci, clip] of clips.entries()) {
  const ext = new StreamingAudioExtractor(TARGET_SR, 120, opts.contrast);
  const smoother = createLiveSmoother(cfg);
  const tempo = createLiveTempo(cfg);
  const shiftAt = opts.mod ? modSchedule(1000 + ci, clip.pcm.length / TARGET_SR) : null;
  const dur = clip.pcm.length / TARGET_SR;
  const segs = clip.segs || [{ t0: 0, label: clip.label }];
  // Switch latency: from each change of song until the new song is first ranked on top
  // (segment end + 5 s if it never is).
  const switches = segs.map((sg, i) => ({ t0: sg.t0, label: sg.label, end: i + 1 < segs.length ? segs[i + 1].t0 : dur, check: i > 0 && sg.label !== segs[i - 1].label, at: null }));
  let pushed = 0, prevTop = null, hits = 0, cn = 0;
  for (let t = 3; t <= dur + 1e-6; t += opts.step) {
    const upto = Math.min(clip.pcm.length, Math.round(t * TARGET_SR));
    for (; pushed < upto; pushed += 4096) ext.pushChunk(clip.pcm.subarray(pushed, Math.min(upto, pushed + 4096)));
    pushed = upto;
    if (ext.getTailRms(opts.window) < 0.0012) continue; // the worker skips silent windows too
    const effWin = opts.window > 0 && tempo.rate > 1.2 ? Math.min(20.0, opts.window * tempo.rate) : opts.window;
    let feat = ext.extractFeatures(effWin);
    if (shiftAt) feat = applyMod(feat, shiftAt, t);
    const wideGetter =
      opts.window > 0 && effWin < 14.5 && ext.totalDurationSec > feat.durationSec + 1.0
        ? () => {
            const wf = ext.extractFeatures(Math.min(15.0, ext.totalDurationSec));
            return shiftAt ? applyMod(wf, shiftAt, t) : wf;
          }
        : null;
    const t0 = performance.now();
    const ranked = smoother.update(matchPartialLive(feat, db, cfg, tempo, t, wideGetter), t);
    ms += performance.now() - t0;

    let si = 0;
    for (let k = 1; k < segs.length; k++) if (t > segs[k].t0) si = k;
    const label = segs[si].label;
    const rank = ranked.findIndex((r) => r.filename === label);
    n++, cn++;
    if (rank === 0) {
      top1++, hits++;
      if (typeof ranked[0].bpm === "number") bpmHits.push(ranked[0].bpm);
    }
    if (rank >= 0 && rank < 3) top3++;
    if (rank >= 0) rr += 1 / (rank + 1);
    const top = ranked[0].filename;
    if (prevTop !== null) flipDen++, (flips += top !== prevTop ? 1 : 0);
    prevTop = top;
    for (const sw of switches) if (sw.check && sw.at === null && t >= sw.t0 && t < sw.end + 1e-6 && top === sw.label) sw.at = t;
  }
  for (const sw of switches) if (sw.check) latencies.push((sw.at ?? sw.end + 5) - sw.t0);
  if (opts.verbose) console.log(`${String(Math.round((100 * hits) / Math.max(cn, 1))).padStart(4)}%  ${clip.label.padEnd(20)} ${clip.name}`);
}

const pct = (x) => `${(100 * x).toFixed(1)}%`;
const medBpm = bpmHits.length ? bpmHits.slice().sort((a, b) => a - b)[bpmHits.length >> 1] : null;
const setDesc = Object.keys(opts.set).length
  ? ` set ${Object.entries(opts.set).map(([k, v]) => `${k}=${v}`).join(" ")}`
  : "";
console.log(
  `window=${opts.window || "全体"}s step=${opts.step}s${opts.mod ? " mod" : ""}${opts.medley ? " medley" : ""}${opts.collab ? ` collab=${opts.collab}` : ""}${opts.tempo !== 1 ? ` tempo=${opts.tempo}` : ""}${setDesc}\n` +
    `  clips=${clips.length} updates=${n}  top1 ${pct(top1 / n)}  top3 ${pct(top3 / n)}  MRR ${(rr / n).toFixed(3)}` +
    `  flip ${pct(flips / Math.max(flipDen, 1))}  ${(ms / n).toFixed(0)} ms/update (1 thread)` +
    (medBpm !== null ? `  medBPM ${medBpm.toFixed(1)}` : "") +
    (latencies.length ? `  switch ${(latencies.reduce((a, b) => a + b, 0) / latencies.length).toFixed(1)} s` : "")
);
