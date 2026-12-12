"""Canonical template MIDI format: normalization and validation.

Any Standard MIDI File is rewritten into one layout so the matcher no longer has
to guess tempo, sections or track roles:

- SMF type 1, 960 PPQ, one tempo, 4/4.
- Track 0 (conductor): title, tempo, time signature and section markers.
- One track per role, named after the role: ``melody`` (monophonic), ``chord``,
  ``arpeggio``, ``bass``, ``sub`` (counter-lines / harmonies) and ``drums``.
- Uniform velocity, onsets snapped to the 16th / triplet grid.
- Markers split the body into 8-bar sections; one of them is ``technique``.
  Notes before the first marker are a pickup and are not used as a template.

Roles come from track names when they say so, otherwise from register,
rhythm and density. ``Override`` fixes anything the heuristics get wrong.
"""

from __future__ import annotations

import io
import math
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import mido
import numpy as np

ROLES: Tuple[str, ...] = ("melody", "chord", "arpeggio", "bass", "sub", "drums")
ROLE_CHANNEL: Dict[str, int] = {"melody": 0, "chord": 1, "arpeggio": 2, "bass": 3, "sub": 4, "drums": 9}
OUT_PPQ = 960
VELOCITY = 100
BAR_BEATS = 4
SECTION_BARS = 8
TECHNIQUE = "technique"
END_MARKER = "end"
SNAP_TOL_BEATS = 1.0 / 24.0
MAX_NOTE_BEATS = 16.0  # longer notes are hung notes (missing note-off), not music
STRAY_GAP_BEATS = 256.0  # notes this far after the rest of the song are corrupt data

# Ordered: the first matching role wins. Names are matched case-insensitively.
NAME_HINTS: Tuple[Tuple[str, str], ...] = (
    ("drums", r"drum|^perc|percussion$|kick|snare|hi-?hat|cymbal|ドラム|打楽器|パーカッション"),
    ("bass", r"bass(?!oon)|ベース|低音"),
    ("arpeggio", r"(?<![a-z])arp|アルペ"),
    ("chord", r"chord|(?<![a-z])pad|コード|和音|パッド|伴奏|バッキング|backing"),
    ("sub", r"harm|counter|(?<![a-z])sub(?![a-z])|裏|サブ|ハモ|副旋律|対旋律"),
    ("melody", r"melody|(?<![a-z])main|lead|vocal|メロ|主旋律|旋律|リード|ボーカル|歌"),
)
PRIMARY_MELODY_HINT = re.compile(r"main|lead|主旋律|メイン", re.I)


@dataclass
class Note:
    start: float  # beats
    end: float  # beats
    pitch: int


@dataclass
class Part:
    """Notes of one (track, channel) pair, or of one file when merging a folder."""

    key: str
    name: str
    channel: int
    notes: List[Note] = field(default_factory=list)

    @property
    def is_drum(self) -> bool:
        return self.channel == 9


@dataclass
class Override:
    """Manual corrections for one input (all fields optional)."""

    title: Optional[str] = None
    bpm: Optional[float] = None  # the true tempo; notes keep their real time
    beat_bpm: Optional[float] = None  # tempo to write while notes keep their beats (file tempo missing or wrong)
    roles: Dict[str, str] = field(default_factory=dict)  # part key / track name / index -> role
    body_start_bar: Optional[int] = None  # first bar after the pickup (0-based)
    technique_bar: Optional[int] = None  # first bar of the technique section (0-based)


@dataclass
class NormalizeResult:
    title: str
    bpm: float
    source_bpms: List[float]
    roles: Dict[str, List[str]]  # role -> part keys
    sections: List[Tuple[str, int]]  # (name, start bar)
    end_bar: int
    technique_guessed: bool
    warnings: List[str]
    midi: mido.MidiFile


# --------------------------------------------------------------------------- reading


def decode_text(text: str) -> str:
    """mido reads meta text as latin-1; recover UTF-8 or Shift_JIS (common in Japanese MIDI)."""
    raw = text.encode("latin-1", errors="ignore")
    for codec in ("utf-8", "cp932"):
        try:
            return raw.decode(codec)
        except UnicodeDecodeError:
            continue
    return text


def encode_text(text: str) -> str:
    """Inverse of decode_text for writing: UTF-8 bytes carried in mido's latin-1 strings."""
    return text.encode("utf-8").decode("latin-1")


def _vlq(body: bytes, j: int) -> Tuple[int, int]:
    value = 0
    while True:
        c = body[j]
        j += 1
        value = (value << 7) | (c & 0x7F)
        if c < 0x80:
            return value, j


def _vlq_bytes(value: int) -> bytes:
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


def _clean_track(body: bytes) -> bytes:
    """Re-encode one track's events, dropping fragments a strict reader cannot parse.

    A channel event whose data bytes include a status byte is a dangling status
    (seen as ``00 90 00 90 3c 64``): it is skipped and parsing resumes at its data.
    Anything after the last complete event is dropped and an end-of-track added.
    """
    out = bytearray()
    j, status, carry = 0, None, 0
    while j < len(body):
        try:
            delta, k = _vlq(body, j)
            c = body[k]
            if c == 0xFF:
                length, m = _vlq(body, k + 2)
                if m + length > len(body):
                    break
                out += _vlq_bytes(carry + delta) + body[k:m + length]
                carry, j = 0, m + length
                if body[k + 1] == 0x2F:
                    return bytes(out)
                continue
            if c in (0xF0, 0xF7):
                length, m = _vlq(body, k + 1)
                if m + length > len(body):
                    break
                out += _vlq_bytes(carry + delta) + body[k:m + length]
                carry, j = 0, m + length
                continue
            if c >= 0x80:
                status, k = c, k + 1
            if status is None:
                break
            n = 1 if status & 0xF0 in (0xC0, 0xD0) else 2
            data = body[k:k + n]
            if len(data) < n:
                break
            if any(x >= 0x80 for x in data):
                carry, j = carry + delta, k
                continue
            out += _vlq_bytes(carry + delta) + bytes([status]) + data
            carry, j = 0, k + n
        except IndexError:
            break
    return bytes(out) + b"\x00\xff\x2f\x00"


def repair_midi_bytes(data: bytes) -> bytes:
    """Rebuild a Standard MIDI File that strict readers reject.

    Each MTrk is taken to run up to the next MTrk (or the end of the file) and
    its events are re-encoded by ``_clean_track``. This covers track lengths that
    are a few bytes off and stray status bytes, both written by some editors.
    """
    starts = [m.start() for m in re.finditer(b"MTrk", data)]
    if not data.startswith(b"MThd") or not starts:
        return data
    header = bytearray(data[:starts[0]])
    header[10:12] = len(starts).to_bytes(2, "big")
    out = bytearray(header)
    for i, s in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(data)
        body = _clean_track(data[s + 8:end])
        out += b"MTrk" + len(body).to_bytes(4, "big") + body
    return bytes(out)


def open_midi(path: str) -> mido.MidiFile:
    """mido.MidiFile, retrying once on a repaired copy when the file is malformed."""
    try:
        return mido.MidiFile(path, clip=True)
    except (EOFError, OSError, ValueError, KeyError, IndexError):
        with open(path, "rb") as f:
            fixed = repair_midi_bytes(f.read())
        return mido.MidiFile(file=io.BytesIO(fixed), clip=True)


def read_parts(path: str) -> Tuple[List[Part], List[Tuple[float, float]], int]:
    """Return parts, tempo map [(beat, bpm)] and the source PPQ."""
    mf = open_midi(path)
    ppq = mf.ticks_per_beat
    tempos: List[Tuple[float, float]] = []
    parts: Dict[Tuple[int, int], Part] = {}
    for ti, track in enumerate(mf.tracks):
        tick = 0
        name = ""
        open_notes: Dict[Tuple[int, int], List[int]] = {}
        for msg in track:
            tick += msg.time
            if msg.type == "track_name" and not name:
                name = decode_text(msg.name).strip()
            elif msg.type == "set_tempo":
                tempos.append((tick / ppq, mido.tempo2bpm(msg.tempo)))
            elif msg.type == "note_on" and msg.velocity > 0:
                open_notes.setdefault((msg.channel, msg.note), []).append(tick)
            elif msg.type in ("note_off", "note_on"):
                starts = open_notes.get((msg.channel, msg.note))
                if starts:
                    s = starts.pop(0)
                    if tick > s:
                        part = parts.setdefault((ti, msg.channel), Part(f"t{ti}c{msg.channel}", "", msg.channel))
                        part.notes.append(Note(s / ppq, tick / ppq, msg.note))
        for (t, _c), part in parts.items():
            if t == ti:
                part.name = name
    tempos.sort()
    return [p for p in parts.values() if p.notes], tempos, ppq  # tempos is empty when the file has none


def merge_folder_parts(paths: Sequence[str]) -> Tuple[List[Part], List[Tuple[float, float]]]:
    """Treat several single-part files (one file per instrument) as one song."""
    parts: List[Part] = []
    tempos: List[Tuple[float, float]] = []
    for p in sorted(paths):
        sub, tmap, _ = read_parts(p)
        tempos = tempos or tmap
        stem = os.path.splitext(os.path.basename(p))[0]
        for i, part in enumerate(sub):
            part.key = stem if len(sub) == 1 else f"{stem}:{part.key}"
            part.name = stem if len(sub) == 1 else f"{stem} {part.name}".strip()
            parts.append(part)
    return parts, tempos


def drop_stray_notes(parts: List[Part]) -> int:
    """Remove notes separated from the song by a huge silent gap. Returns how many were dropped."""
    starts = sorted(n.start for p in parts for n in p.notes)
    cut = next((b for a, b in zip(starts, starts[1:]) if b - a > STRAY_GAP_BEATS), None)
    if cut is None:
        return 0
    dropped = 0
    for p in parts:
        kept = [n for n in p.notes if n.start < cut]
        dropped += len(p.notes) - len(kept)
        p.notes = kept
    parts[:] = [p for p in parts if p.notes]
    return dropped


# --------------------------------------------------------------------------- tempo


def dominant_tempo(tempos: List[Tuple[float, float]], parts: Iterable[Part]) -> float:
    """Tempo under which most note onsets fall (ties: the longest segment)."""
    onsets = np.array(sorted(n.start for p in parts for n in p.notes)) if parts else np.zeros(0)
    bounds = [b for b, _ in tempos] + [math.inf]
    best = (-1, -1.0, tempos[0][1])
    for i, (b0, bpm) in enumerate(tempos):
        b1 = bounds[i + 1]
        count = int(np.sum((onsets >= b0) & (onsets < b1))) if onsets.size else 0
        length = (min(b1, onsets.max() if onsets.size else b0) - b0) if b1 > b0 else 0.0
        if (count, length) > best[:2]:
            best = (count, length, bpm)
    return float(best[2])


def fold_tempo(bpm: float, lo: float, hi: float) -> Tuple[float, float]:
    """Bring bpm into [lo, hi] by octaves. Returns (new_bpm, beat_scale) keeping real time."""
    scale = 1.0
    while bpm > hi:
        bpm /= 2.0
        scale /= 2.0
    while bpm < lo:
        bpm *= 2.0
        scale *= 2.0
    return bpm, scale


# --------------------------------------------------------------------------- roles


def _onset_grid(notes: Sequence[Note]) -> set:
    return {int(round(n.start * 4)) for n in notes}


def _stats(notes: Sequence[Note]) -> Dict[str, float]:
    notes = sorted(notes, key=lambda n: (n.start, n.pitch))
    pitches = np.array([n.pitch for n in notes], dtype=float)
    onsets = sorted(_onset_grid(notes))
    span_beats = max((onsets[-1] - onsets[0]) / 4.0 + 0.25, 0.25) if onsets else 0.25
    overlaps = sum(1 for a, b in zip(notes, notes[1:]) if b.start < a.end - 1e-3)
    bars = {o // 16 for o in onsets}
    covered = sum(1 for b in bars for k in range(16) if b * 16 + k in set(onsets))
    return {
        "n": float(len(notes)),
        "median": float(np.median(pitches)),
        "poly": overlaps / max(len(notes) - 1, 1),
        "onsets_per_beat": len(onsets) / span_beats,
        "coverage16": covered / max(len(bars) * 16, 1),
        "start": notes[0].start,
    }


def _name_role(name: str) -> Optional[str]:
    for role, pattern in NAME_HINTS:
        if re.search(pattern, name, re.I):
            return role
    return None


def _rhythm_groups(parts: List[Part]) -> List[List[Part]]:
    """Group monophonic parts that play the same rhythm (chords or harmonies split per voice)."""
    groups: List[List[Part]] = []
    for part in parts:
        if _stats(part.notes)["poly"] >= 0.1:
            groups.append([part])
            continue
        grid = _onset_grid(part.notes)
        med = float(np.median([n.pitch for n in part.notes]))
        for g in groups:
            if _stats(g[0].notes)["poly"] >= 0.1:
                continue
            ref = _onset_grid(g[0].notes)
            jac = len(grid & ref) / max(len(grid | ref), 1)
            ratio = min(len(grid), len(ref)) / max(len(grid), len(ref), 1)
            gmed = float(np.median([n.pitch for n in g[0].notes]))
            if jac >= 0.85 and ratio >= 0.85 and abs(med - gmed) <= 15:
                g.append(part)
                break
        else:
            groups.append([part])
    return groups


def assign_roles(parts: List[Part], override: Optional[Override] = None) -> Tuple[Dict[str, List[Part]], List[str]]:
    """Map every part to a role. Returns role -> parts and warnings."""
    warnings: List[str] = []
    roles: Dict[str, List[Part]] = {r: [] for r in ROLES}
    forced = dict(override.roles) if override else {}
    pending: List[Part] = []
    for i, part in enumerate(parts):
        role = forced.get(part.key) or forced.get(part.name) or forced.get(str(i))
        if role is None and part.is_drum:
            role = "drums"
        if role is None and part.name:
            role = _name_role(part.name)
        if role is None:
            pending.append(part)
        elif role != "ignore":
            roles[role].append(part)

    # Unnamed parts: bass and drums by register, then group same-rhythm voices.
    for group in _rhythm_groups(pending):
        notes = [n for p in group for n in p.notes]
        st = _stats(notes)
        voices = len(group)
        if st["median"] < 50 or (st["median"] < 55 and st["poly"] < 0.2 and st["onsets_per_beat"] <= 2.5):
            role = "bass"
        elif st["coverage16"] >= 0.85 and st["onsets_per_beat"] >= 3.4:
            role = "arpeggio"
        elif (voices >= 2 and st["onsets_per_beat"] <= 1.5) or (st["poly"] >= 0.3 and st["onsets_per_beat"] <= 2.5):
            role = "chord"
        else:
            role = "melody"
        roles[role].extend(group)

    # Exactly one melody part: prefer an explicit "main/lead" name, then the busiest line.
    mel = roles["melody"]
    if len(mel) > 1:
        def rank(p: Part) -> Tuple[int, float, float]:
            st = _stats(p.notes)
            return (1 if PRIMARY_MELODY_HINT.search(p.name or "") else 0, st["n"], st["median"])

        mel.sort(key=rank, reverse=True)
        roles["sub"].extend(mel[1:])
        roles["melody"] = mel[:1]
    if not roles["melody"]:
        arps = sorted(roles["arpeggio"], key=lambda p: _stats(p.notes)["coverage16"])
        cands = roles["sub"] + arps[:-1] + [p for p in roles["chord"] if _stats(p.notes)["poly"] < 0.3]
        if cands:
            best = max(cands, key=lambda p: (_stats(p.notes)["n"], _stats(p.notes)["median"]))
            for r in ("sub", "arpeggio", "chord"):
                if best in roles[r]:
                    roles[r].remove(best)
            roles["melody"] = [best]
            warnings.append("no melody-like track; promoted the busiest other line")
        else:
            warnings.append("no melody found")
    return roles, warnings


# --------------------------------------------------------------------------- notes


def _snap(beat: float) -> float:
    cands = [round(beat * 4) / 4, round(beat * 6) / 6, round(beat * 3) / 3]
    best = min(cands, key=lambda c: abs(c - beat))
    return best if abs(best - beat) <= SNAP_TOL_BEATS else beat


def clean_notes(notes: Iterable[Note], scale: float = 1.0) -> List[Note]:
    """Scale, snap to grid, drop zero-length and duplicate notes."""
    out: Dict[Tuple[float, int], Note] = {}
    for n in notes:
        s, e = _snap(n.start * scale), _snap(n.end * scale)
        e = min(e, s + MAX_NOTE_BEATS)
        if e - s < 1.0 / 16:
            e = s + 1.0 / 16
        if s < 0 or not 0 <= n.pitch <= 127:
            continue
        key = (round(s, 4), n.pitch)
        if key not in out or out[key].end < e:
            out[key] = Note(s, e, n.pitch)
    return sorted(out.values(), key=lambda n: (n.start, n.pitch))


def monophonic(notes: List[Note]) -> Tuple[List[Note], List[Note]]:
    """Skyline: keep the highest note per onset, cut overlaps. Returns (kept, removed)."""
    by_start: Dict[float, List[Note]] = {}
    for n in notes:
        by_start.setdefault(round(n.start, 4), []).append(n)
    kept: List[Note] = []
    removed: List[Note] = []
    for s in sorted(by_start):
        group = sorted(by_start[s], key=lambda n: n.pitch, reverse=True)
        kept.append(Note(group[0].start, group[0].end, group[0].pitch))
        removed.extend(group[1:])
    for a, b in zip(kept, kept[1:]):
        if a.end > b.start:
            a.end = b.start
    return kept, removed


# --------------------------------------------------------------------------- sections


def _melody_bar_matrix(notes: Sequence[Note], n_bars: int) -> np.ndarray:
    """(n_bars, 16, 12) pitch-class occupancy of the melody on a 16th grid."""
    m = np.zeros((n_bars, 16, 12), dtype=np.float32)
    for n in notes:
        a, b = int(round(n.start * 4)), max(int(round(n.end * 4)), int(round(n.start * 4)) + 1)
        for k in range(a, b):
            bar, step = divmod(k, 16)
            if 0 <= bar < n_bars:
                m[bar, step, n.pitch % 12] = 1.0
    return m


def guess_technique_bar(melody: Sequence[Note], body_start: int, end_bar: int) -> Tuple[int, bool]:
    """First bar of the hook: an 8-bar melody window that repeats elsewhere in the song.

    Verses repeat too, so among windows that repeat about as often as the best one,
    the busiest and highest-pitched (the hook) wins. Returns (bar, found).
    """
    if end_bar - body_start <= SECTION_BARS + 2:
        return body_start, False
    flat = _melody_bar_matrix(melody, end_bar).reshape(end_bar, -1)
    starts = list(range(body_start, end_bar - SECTION_BARS + 1))
    scored: List[Tuple[float, int]] = []
    for a in starts:
        wa = flat[a:a + SECTION_BARS]
        if np.count_nonzero(wa.sum(axis=1)) < SECTION_BARS // 2:
            continue
        score, compared = 0.0, 0
        for b in starts:
            if abs(a - b) < SECTION_BARS:
                continue
            wb = flat[b:b + SECTION_BARS]
            sim = float(np.sum(wa * wb) / (np.linalg.norm(wa) * np.linalg.norm(wb) + 1e-9))
            score += sim if sim >= 0.8 else 0.0
            compared += 1
        # a rate, so windows near either end (fewer partners) are not penalized
        scored.append((score / max(compared, 1), a))
    best = max((s for s, _ in scored), default=0.0)
    if best <= 0.0:
        return body_start, False

    def salience(bar: int) -> Tuple[float, float]:
        notes = [n for n in melody if bar * BAR_BEATS <= n.start < (bar + SECTION_BARS) * BAR_BEATS]
        return (len(notes), float(np.mean([n.pitch for n in notes])) if notes else 0.0)

    near = [a for s, a in scored if s >= 0.9 * best]
    return max(near, key=lambda a: (salience(a), -a)), True


def plan_sections(body_start: int, end_bar: int, technique_bar: int) -> List[Tuple[str, int]]:
    """8-bar sections on a grid aligned to the technique; leftovers at the head become an intro."""
    origin = body_start + ((technique_bar - body_start) % SECTION_BARS)
    sections: List[Tuple[str, int]] = []
    if origin > body_start:
        sections.append(("intro", body_start))
    k = 1
    for bar in range(origin, end_bar, SECTION_BARS):
        name = TECHNIQUE if bar == technique_bar else f"part{k:02d}"
        if name != TECHNIQUE:
            k += 1
        sections.append((name, bar))
    if not any(n == TECHNIQUE for n, _ in sections) and sections:
        # technique fell between grid points (override); put it first in line
        sections = [(n if b != origin else TECHNIQUE, b) for n, b in sections]
    return sections


# --------------------------------------------------------------------------- writing


def _note_events(notes: Sequence[Note], channel: int) -> List[Tuple[int, int, mido.Message]]:
    ev = []
    for n in notes:
        s, e = int(round(n.start * OUT_PPQ)), int(round(n.end * OUT_PPQ))
        ev.append((s, 1, mido.Message("note_on", channel=channel, note=n.pitch, velocity=VELOCITY)))
        ev.append((e, 0, mido.Message("note_off", channel=channel, note=n.pitch, velocity=0)))
    ev.sort(key=lambda x: (x[0], x[1]))
    return ev


def _to_track(events: List[Tuple[int, int, mido.MetaMessage]], name: str) -> mido.MidiTrack:
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name=encode_text(name), time=0))
    last = 0
    for tick, _, msg in events:
        track.append(msg.copy(time=tick - last))
        last = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    return track


def build_midi(title: str, bpm: float, sections: List[Tuple[str, int]], end_bar: int,
               role_notes: Dict[str, List[Note]]) -> mido.MidiFile:
    mf = mido.MidiFile(type=1, ticks_per_beat=OUT_PPQ)
    cond: List[Tuple[int, int, mido.MetaMessage]] = [
        (0, 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm))),
        (0, 1, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
    ]
    for name, bar in sections:
        cond.append((bar * BAR_BEATS * OUT_PPQ, 2, mido.MetaMessage("marker", text=name)))
    cond.append((end_bar * BAR_BEATS * OUT_PPQ, 2, mido.MetaMessage("marker", text=END_MARKER)))
    cond.sort(key=lambda x: (x[0], x[1]))
    mf.tracks.append(_to_track(cond, title))
    for role in ROLES:
        notes = role_notes.get(role) or []
        if notes:
            mf.tracks.append(_to_track(_note_events(notes, ROLE_CHANNEL[role]), role))
    return mf


# --------------------------------------------------------------------------- pipeline


def normalize(parts: List[Part], tempos: List[Tuple[float, float]], title: str,
              override: Optional[Override] = None, bpm_range: Tuple[float, float] = (90.0, 250.0)) -> NormalizeResult:
    override = override or Override()
    warnings: List[str] = []
    stray = drop_stray_notes(parts)
    if stray:
        warnings.append(f"dropped {stray} notes far after the end of the song")
    if not tempos:
        tempos = [(0.0, 120.0)]
        if not override.bpm and not override.beat_bpm:
            warnings.append("no tempo in file; assumed 120 BPM")
    src_bpms = sorted({round(b, 2) for _, b in tempos})
    if len(src_bpms) > 1:
        warnings.append(f"tempo changes {src_bpms} collapsed to one tempo")

    bpm = dominant_tempo(tempos, parts)
    bpm, scale = fold_tempo(bpm, *bpm_range)
    if scale != 1.0:
        warnings.append(f"tempo folded by x{scale:g} into {bpm_range}")
    if override.bpm:
        scale *= override.bpm / bpm
        bpm = override.bpm
    if override.beat_bpm:
        scale, bpm = 1.0, override.beat_bpm

    roles, w = assign_roles(parts, override)
    warnings += w
    role_notes: Dict[str, List[Note]] = {r: clean_notes((n for p in roles[r] for n in p.notes), scale) for r in ROLES}
    mel, extra = monophonic(role_notes["melody"])
    role_notes["melody"] = mel
    if extra:
        role_notes["sub"] = clean_notes(role_notes["sub"] + extra)
        warnings.append(f"melody made monophonic ({len(extra)} notes moved to sub)")

    pitched = [n for r in ROLES if r != "drums" for n in role_notes[r]]
    if not pitched:
        raise ValueError("no pitched notes")
    end_bar = int(math.ceil(max(n.end for n in pitched) / BAR_BEATS - 1e-6))
    backing = [n for r in ("chord", "arpeggio", "bass") for n in role_notes[r]]
    body_start = int(min(n.start for n in backing) // BAR_BEATS) if backing else int(min(n.start for n in mel) // BAR_BEATS)
    if override.body_start_bar is not None:
        body_start = override.body_start_bar
    if body_start >= end_bar:
        body_start = 0
    if override.technique_bar is not None:
        tech, guessed = override.technique_bar, False
    else:
        tech, found = guess_technique_bar(mel, body_start, end_bar)
        guessed = end_bar - body_start > SECTION_BARS + 2
        if guessed and not found:
            warnings.append("technique section not found by repetition; using the first body bar")
    body_bars = end_bar - body_start
    if body_bars % 4:
        warnings.append(f"body is {body_bars} bars (not a multiple of 4)")
    sections = plan_sections(body_start, end_bar, tech)
    midi = build_midi(title, bpm, sections, end_bar, role_notes)
    return NormalizeResult(
        title=title, bpm=round(bpm, 3), source_bpms=src_bpms,
        roles={r: [p.key + (f" ({p.name})" if p.name else "") for p in roles[r]] for r in ROLES if roles[r]},
        sections=sections, end_bar=end_bar, technique_guessed=guessed, warnings=warnings, midi=midi)


# --------------------------------------------------------------------------- validation


def check_file(path: str) -> List[Tuple[str, str]]:
    """Validate a file against the canonical format. Returns [(level, message)], level = error|warn."""
    issues: List[Tuple[str, str]] = []
    mf = mido.MidiFile(path, clip=True)
    if mf.type != 1:
        issues.append(("error", f"SMF type {mf.type} (want 1)"))
    tempos, sigs, markers = [], [], []
    for track in mf.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                tempos.append(mido.tempo2bpm(msg.tempo))
            elif msg.type == "time_signature":
                sigs.append((msg.numerator, msg.denominator))
            elif msg.type == "marker":
                markers.append((tick / mf.ticks_per_beat, decode_text(msg.text)))
    if len(set(round(t, 3) for t in tempos)) != 1:
        issues.append(("error", f"need exactly one tempo, found {sorted(set(round(t, 2) for t in tempos))}"))
    if any(s != (4, 4) for s in sigs):
        issues.append(("error", f"time signature {sorted(set(sigs))} (want 4/4)"))
    names = [decode_text(next((m.name for m in t if m.type == "track_name"), "")) for t in mf.tracks[1:]]
    for name in names:
        if name not in ROLES:
            issues.append(("error", f"track name {name!r} is not a role"))
    if len(set(names)) != len(names):
        issues.append(("error", "a role appears in more than one track"))
    if "melody" not in names:
        issues.append(("error", "no melody track"))
    for name, track in zip(names, mf.tracks[1:]):
        tick, active, vels, chans, overlap = 0, 0, set(), set(), 0
        for msg in track:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                if name == "melody" and active > 0:
                    overlap += 1
                active += 1
                vels.add(msg.velocity)
                chans.add(msg.channel)
            elif msg.type in ("note_off", "note_on"):
                active = max(active - 1, 0)
        if name in ROLE_CHANNEL and chans and chans != {ROLE_CHANNEL[name]}:
            issues.append(("warn", f"{name}: channel {sorted(chans)} (want {ROLE_CHANNEL[name]})"))
        if overlap:
            issues.append(("error", f"melody has {overlap} overlapping notes"))
        if len(vels) > 1:
            issues.append(("warn", f"{name}: velocity not uniform"))
    texts = [t for _, t in markers]
    if TECHNIQUE not in texts:
        issues.append(("error", "no 'technique' marker"))
    if END_MARKER not in texts:
        issues.append(("error", "no 'end' marker"))
    beats = sorted(b for b, _ in markers)
    for a, b in zip(beats, beats[1:]):
        if (b - a) % (4 * BAR_BEATS) > 1e-6:
            issues.append(("warn", f"section of {(b - a) / BAR_BEATS:g} bars (want a multiple of 4)"))
    return issues


def read_sections(pm_or_path) -> List[Tuple[str, float, float]]:
    """Section list [(name, start_sec, end_sec)] from a normalized file's markers (empty if none)."""
    mf = mido.MidiFile(pm_or_path, clip=True) if isinstance(pm_or_path, str) else pm_or_path
    tempo = 500000
    markers: List[Tuple[int, str]] = []
    for track in mf.tracks[:1]:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                tempo = msg.tempo
            elif msg.type == "marker":
                markers.append((tick, decode_text(msg.text)))
    sec = lambda t: mido.tick2second(t, mf.ticks_per_beat, tempo)
    out = []
    for (t0, name), (t1, _) in zip(markers, markers[1:]):
        if name != END_MARKER:
            out.append((name, sec(t0), sec(t1)))
    return out
