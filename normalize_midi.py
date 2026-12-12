"""Convert MIDI files into the canonical template format (see redzone_arrange/midi_spec.py).

Examples:
  # every .mid/.midi under a folder (recursively) -> out/
  .venv/bin/python normalize_midi.py path/to/midis -o out/

  # a folder that holds one file per instrument (arp.mid, bass.mid, main.mid ...) = one song
  .venv/bin/python normalize_midi.py path/to/song_parts --merge-dir -o out/

  # validate files that are already in the canonical format
  .venv/bin/python normalize_midi.py out/ --check

Overrides (--overrides file.json) fix what the heuristics get wrong; keys are the
titles derived from the input paths (see --title-depth):
  {"SONG": {"title": "SONG ZONE", "bpm": 165, "body_start_bar": 1, "technique_bar": 9,
            "roles": {"t2c0": "melody", "Piano": "chord", "5": "ignore"}}}
Role keys may be a part key from the report (t<track>c<channel>), a track name or a part index.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List

from redzone_arrange.midi_spec import Override, check_file, merge_folder_parts, normalize, read_parts

EXTS = (".mid", ".midi")


def collect_inputs(specs: List[str]) -> List[str]:
    paths: List[str] = []
    for spec in specs:
        if os.path.isdir(spec):
            for dp, _, files in os.walk(spec):
                paths += [os.path.join(dp, f) for f in files if f.lower().endswith(EXTS)]
        elif os.path.isfile(spec):  # a real name such as "Song [V2].mid" is not a glob pattern
            paths.append(spec)
        else:
            paths += [p for p in glob.glob(spec) if p.lower().endswith(EXTS)]
    return sorted(set(paths))


def load_overrides(path: str | None) -> Dict[str, Override]:
    if not path:
        return {}
    raw = json.load(open(path, encoding="utf-8"))
    return {k: Override(**v) for k, v in raw.items()}


def path_title(path: str, depth: int) -> str:
    """Last `depth` path components (file extension dropped) joined by spaces."""
    comps = os.path.normpath(os.path.splitext(path)[0] if os.path.isfile(path) else path).split(os.sep)
    return " ".join(c for c in comps[-depth:] if c not in ("", "."))


def unique_path(out_dir: str, title: str) -> str:
    safe = "".join("_" if c in '/\\:*?"<>|' else c for c in title).strip() or "untitled"
    path = os.path.join(out_dir, safe + ".mid")
    k = 2
    while os.path.exists(path):
        path = os.path.join(out_dir, f"{safe} ({k}).mid")
        k += 1
    return path


def run_check(paths: List[str]) -> int:
    bad = 0
    for p in paths:
        issues = check_file(p)
        errors = [m for lvl, m in issues if lvl == "error"]
        bad += bool(errors)
        status = "NG" if errors else ("ok*" if issues else "ok")
        print(f"{status:3s} {p}" + ("" if not issues else "\n     " + "\n     ".join(f"{l}: {m}" for l, m in issues)))
    print(f"\n{len(paths) - bad}/{len(paths)} files pass")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Normalize MIDI files into the canonical template format")
    ap.add_argument("inputs", nargs="+", help="MIDI files, folders (searched recursively) or globs")
    ap.add_argument("-o", "--out", help="output folder")
    ap.add_argument("--merge-dir", action="store_true", help="each input folder is one song made of single-part files")
    ap.add_argument("--overrides", help="JSON with per-input corrections")
    ap.add_argument("--report", help="write a JSON report here")
    ap.add_argument("--bpm-range", nargs=2, type=float, default=(90.0, 250.0), metavar=("LO", "HI"),
                    help="fold the tempo by octaves into this range (default 90 250)")
    ap.add_argument("--title-depth", type=int, default=1,
                    help="title = last N path components (default 1: file stem, or folder name with --merge-dir)")
    ap.add_argument("--check", action="store_true", help="only validate inputs against the format")
    args = ap.parse_args()

    if args.check:
        return run_check(collect_inputs(args.inputs))
    if not args.out:
        ap.error("--out is required unless --check")
    os.makedirs(args.out, exist_ok=True)
    overrides = load_overrides(args.overrides)

    jobs = []  # (key, title, loader)
    if args.merge_dir:
        for d in args.inputs:
            files = collect_inputs([d])
            jobs.append((path_title(d, args.title_depth), d, lambda files=files: merge_folder_parts(files)))
    else:
        for p in collect_inputs(args.inputs):
            jobs.append((path_title(p, args.title_depth), p, lambda p=p: read_parts(p)[:2]))

    report = []
    for key, src, load in jobs:
        ov = overrides.get(key)
        title = (ov.title if ov and ov.title else key)
        try:
            parts, tempos = load()
            res = normalize(parts, tempos, title, ov, tuple(args.bpm_range))
            out = unique_path(args.out, title)
            res.midi.save(out)
        except Exception as e:  # keep going; the report says what failed
            print(f"FAIL {src}: {type(e).__name__}: {e}", file=sys.stderr)
            report.append({"input": src, "error": f"{type(e).__name__}: {e}"})
            continue
        tech = next(b for n, b in res.sections if n == "technique")
        print(f"{os.path.basename(out)[:40]:40s} {res.bpm:7.2f}bpm bars {res.end_bar:3d} technique@{tech}"
              f"{'?' if res.technique_guessed else ' '} roles " + " ".join(f"{r}:{len(v)}" for r, v in res.roles.items())
              + (f"  ! {'; '.join(res.warnings)}" if res.warnings else ""))
        report.append({"input": src, "output": out, "key": key, "bpm": res.bpm, "source_bpms": res.source_bpms,
                       "roles": res.roles, "sections": res.sections, "end_bar": res.end_bar,
                       "technique_guessed": res.technique_guessed, "warnings": res.warnings})
    if args.report:
        json.dump(report, open(args.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
