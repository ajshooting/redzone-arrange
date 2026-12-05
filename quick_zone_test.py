import argparse
import os
from typing import Optional

import librosa
import numpy as np
import pretty_midi

from redzone_arrange.config import (
    DEFAULT_MIDI_GLOB,
    FPS,
    HOP_LENGTH as HOP,
    SR,
    resolve_audio_paths,
    resolve_midi_paths,
)
from redzone_arrange.features import normalize_framewise, select_melody_instrument, trim_start_frame
from redzone_arrange.matching import subseq_dtw_score


def midi_chroma(path: str) -> Optional[np.ndarray]:
    try:
        pm = pretty_midi.PrettyMIDI(path)
    except Exception:
        return None
    inst = select_melody_instrument(pm)
    if inst is None:
        return None
    tmp = pretty_midi.PrettyMIDI()
    tmp.instruments.append(inst)
    ch = tmp.get_chroma(fs=FPS)
    st = trim_start_frame(ch.shape[1], pm.get_beats(), fs=FPS)
    ch = ch[:, st:]
    if ch.shape[1] < 8:
        return None
    return normalize_framewise(ch)


def audio_chroma(path: str) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True)
    y_h, _ = librosa.effects.hpss(y)
    y_h = librosa.effects.preemphasis(y_h)
    ch = librosa.feature.chroma_cqt(
        y=y_h,
        sr=SR,
        hop_length=HOP,
        bins_per_octave=36,
        fmin=librosa.note_to_hz("C4"),
        n_octaves=3,
    )
    return normalize_framewise(ch)


def hist(ch: np.ndarray) -> np.ndarray:
    h = ch.mean(axis=1)
    return h / (h.sum() + 1e-8)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def score(a: np.ndarray, m: np.ndarray):
    ha = hist(a)
    hm = hist(m)
    sims = [(s, cos(ha, np.roll(hm, s))) for s in range(12)]
    sims.sort(key=lambda x: x[1], reverse=True)
    center = sims[0][0]
    shifts = [(center + d) % 12 for d in range(-3, 4)]
    best = (float("inf"), 0)
    for s in shifts:
        sc = subseq_dtw_score(a, m, s)
        if sc < best[0]:
            best = (sc, s)
    return best


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quick melody-only DTW test")
    parser.add_argument("--audio-glob", default=None, help="Audio file/dir/glob")
    parser.add_argument("--midi-glob", default=DEFAULT_MIDI_GLOB, help="MIDI dir/glob")
    return parser.parse_args()


def main(audio_glob: Optional[str] = None, midi_glob: Optional[str] = DEFAULT_MIDI_GLOB) -> None:
    midi_paths = resolve_midi_paths(midi_glob)
    audio_paths = resolve_audio_paths(audio_glob)
    if not midi_paths or not audio_paths:
        raise RuntimeError("Missing input files")

    midi_feats = {}
    for p in midi_paths:
        ch = midi_chroma(p)
        if ch is not None:
            midi_feats[os.path.basename(p)] = ch

    for ap in audio_paths:
        a = audio_chroma(ap)
        rows = []
        for name, m in midi_feats.items():
            sc, sh = score(a, m)
            rows.append((sc, name, sh))
        rows.sort()
        print("\n" + os.path.basename(ap))
        for i, (sc, name, sh) in enumerate(rows[:5], 1):
            print(f"{i}. {name} score={sc:.4f} shift={sh:+d}")


if __name__ == "__main__":
    args = parse_args()
    main(audio_glob=args.audio_glob, midi_glob=args.midi_glob)
