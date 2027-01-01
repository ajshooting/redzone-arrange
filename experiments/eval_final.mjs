/**
 * Accuracy check for the extension's "stop and finalize" result (matchFinal on the whole
 * recording), including the whole-recording key track.
 *
 *   node experiments/eval_final.mjs                       # every clip of zone_sounds2/
 *   node experiments/eval_final.mjs --mod 2               # +2 semitones from the middle of each clip
 *   node experiments/eval_final.mjs --crop 10             # a random 10 s excerpt of each clip
 *   node experiments/eval_final.mjs --dir <folder> --label-file <tsv>
 *   node experiments/eval_final.mjs --set stage1PrescreenTopK=0 --verbose
 *
 * With --mod k the key change happens between the two halves of the clip, usually between
 * loops, so it is reported only by the whole-recording key track; "key change shown" counts
 * the identified clips whose top result shows a key path that contains a step of +k.
 * --label-file and --set work as in experiments/eval_live.mjs. Needs node and ffmpeg.
 */

import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { StreamingAudioExtractor, TARGET_SR } from "../extension/dsp.js";
import { DEFAULT_CONFIG, matchFinal, parseFingerprints } from "../extension/matcher.js";

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");

const opts = { mod: 0, crop: 0, tempo: 1, dir: null, labelFile: null, verbose: false, limit: Infinity, set: {} };
for (let i = 2; i < process.argv.length; i++) {
  const a = process.argv[i];
  const next = () => process.argv[++i];
  if (a === "--mod") opts.mod = Number(next());
  else if (a === "--crop") opts.crop = Number(next());
  else if (a === "--tempo") opts.tempo = Number(next());
  else if (a === "--dir") opts.dir = next();
  else if (a === "--label-file") opts.labelFile = next();
  else if (a === "--limit") opts.limit = Number(next());
  else if (a === "--verbose") opts.verbose = true;
  else if (a === "--set") {
    const [k, v] = next().split("=");
    opts.set[k] = v === "Infinity" ? Infinity : JSON.parse(v);
  } else throw new Error(`unknown option ${a}`);
}
const cfg = { ...DEFAULT_CONFIG, ...opts.set };

const buf = fs.readFileSync(path.join(ROOT, "extension/data/fingerprints.bin"));
const db = parseFingerprints(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));

// Song from the file name, as in experiments/eval_live.mjs (Mermaid arranges count as MAR-MAID).
function labelFromFileName(fileName) {
  const norm = (s) => ` ${s.toUpperCase().replace(/[^A-Z0-9]+/g, " ").trim()} `;
  const title = norm(fileName.replace(/\.\w+$/, "").replace(/\s*\[[A-Za-z0-9_-]{8,15}\]\s*$/, ""));
  if (title.includes(" MERMAID ")) return "MAR-MAID";
  let best = null;
  for (const t of db.tracks) {
    const name = norm(t.name).trim();
    if (!name) continue;
    const words = name.split(" ");
    const zi = words.indexOf("ZONE");
    const core = zi > 0 ? words.slice(0, zi).join(" ") : name;
    for (const p of [name, core, core.replace(/ /g, "") + "ZONE"]) {
      const score = p.length * 100 - name.length;
      if (title.includes(` ${p} `) && (!best || score > best.score)) best = { name: t.name, score };
    }
  }
  return best ? best.name : null;
}
let labelOf = labelFromFileName;
if (opts.labelFile) {
  const byKey = new Map(
    fs.readFileSync(opts.labelFile, "utf8").split("\n").filter((l) => l.includes("\t")).map((l) => l.split("\t").map((x) => x.trim()))
  );
  labelOf = (fileName) => {
    const id = (fileName.match(/\[([A-Za-z0-9_-]{8,15})\]\.\w+$/) || [])[1];
    return byKey.get(fileName) ?? (id ? byKey.get(id) : undefined) ?? labelFromFileName(fileName);
  };
}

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

let seed = 5;
const rand = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
const wrap = (x) => ((((x + 6) % 12) + 12) % 12) - 6;

const audioDir = opts.dir ? path.resolve(opts.dir) : path.join(ROOT, "zone_sounds2");
let n = 0, top1 = 0, top3 = 0, rr = 0, ms = 0, shown = 0;
const bpmHits = [];
for (const name of fs.readdirSync(audioDir).filter((f) => f.endsWith(".mp3")).sort()) {
  if (n >= opts.limit) break;
  const label = labelOf(name);
  if (!label || !db.tracks.some((t) => t.name === label)) {
    console.warn(`skip (no label): ${name}`);
    continue;
  }
  let pcm = await decode(path.join(audioDir, name));
  if (opts.crop > 0) {
    const len = Math.round(opts.crop * TARGET_SR);
    if (pcm.length > len) {
      const s0 = Math.floor(rand() * (pcm.length - len));
      pcm = pcm.subarray(s0, s0 + len);
    }
  }
  const ext = new StreamingAudioExtractor(TARGET_SR, 120);
  for (let i = 0; i < pcm.length; i += 4096) ext.pushChunk(pcm.subarray(i, Math.min(pcm.length, i + 4096)));
  const feat = ext.extractFeatures(0);
  if (opts.mod) {
    // Roll the pitch axis of the second half up by --mod semitones (an exact key change).
    const F = feat.frames;
    const half = F >> 1;
    for (const key of ["allCorr", "melodyCorr", "melodyContrast", "dtwChroma"]) {
      const src = feat[key];
      const dst = new Float32Array(src.length);
      for (let p = 0; p < 12; p++) {
        for (let f = 0; f < F; f++) dst[((f >= half ? p + opts.mod : p) % 12) * F + f] = src[p * F + f];
      }
      feat[key] = dst;
    }
  }
  const t0 = performance.now();
  const ranked = matchFinal(feat, db, cfg);
  ms += performance.now() - t0;
  const rank = ranked.findIndex((r) => r.name === label);
  n++;
  if (rank === 0) top1++;
  if (rank >= 0 && rank < 3) top3++;
  if (rank >= 0) rr += 1 / (rank + 1);
  const top = ranked[0];
  if (rank === 0 && typeof top.bpm === "number") bpmHits.push(top.bpm);
  const keyPath = top.shiftPath && top.shiftPath.length > 1 ? top.shiftPath : [top.shift];
  if (opts.mod && rank === 0 && keyPath.some((s, i) => i > 0 && wrap(s - keyPath[i - 1]) === wrap(opts.mod))) shown++;
  if (opts.verbose || rank !== 0) {
    const bpmStr = typeof top.bpm === "number" ? ` bpm=${top.bpm.toFixed(1)}` : "";
    console.log(`${rank === 0 ? "ok" : "NG"} rank=${rank + 1} ${label.padEnd(16)} top=${top.name.padEnd(16)} conf=${String(top.confidence).padStart(2)}${bpmStr} key=${keyPath.join(">")}  ${name.slice(0, 40)}`);
  }
}
const pct = (x) => `${(100 * x).toFixed(1)}%`;
const medBpm = bpmHits.length ? bpmHits.slice().sort((a, b) => a - b)[bpmHits.length >> 1] : null;
console.log(
  `final${opts.mod ? ` mod=+${opts.mod}` : ""}${opts.crop ? ` crop=${opts.crop}s` : ""}${opts.tempo !== 1 ? ` tempo=${opts.tempo}` : ""} clips=${n}  top1 ${pct(top1 / n)}  top3 ${pct(top3 / n)}  MRR ${(rr / n).toFixed(3)}  ${(ms / n).toFixed(0)} ms/clip (1 thread)` +
    (medBpm !== null ? `  medBPM ${medBpm.toFixed(1)}` : "") +
    (opts.mod ? `  key change shown ${shown}/${top1}` : "")
);
