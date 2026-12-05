import glob
import os

import librosa
import numpy as np
import pretty_midi


SR = 22050
HOP = 512
FPS = SR / HOP


def select_melody_inst(pm: pretty_midi.PrettyMIDI):
    cand = []
    for inst in pm.instruments:
        if inst.is_drum or not inst.notes:
            continue
        pitches = np.array([n.pitch for n in inst.notes])
        cand.append((float(np.median(pitches)), float(np.mean(pitches)), len(inst.notes), inst))
    if not cand:
        return None
    cand.sort(reverse=True, key=lambda x: (x[0], x[1], x[2]))
    return cand[0][3]


def midi_chroma(path: str):
    pm = pretty_midi.PrettyMIDI(path)
    inst = select_melody_inst(pm)
    if inst is None:
        return None
    tmp = pretty_midi.PrettyMIDI()
    tmp.instruments.append(inst)
    ch = tmp.get_chroma(fs=FPS)
    beats = pm.get_beats()
    if len(beats) >= 5:
        st = int(beats[4] * FPS)
        if st < ch.shape[1] - 8:
            ch = ch[:, st:]
    ch = np.nan_to_num(ch)
    ch = ch / (np.linalg.norm(ch, axis=0, keepdims=True) + 1e-8)
    return ch


def audio_chroma(path: str):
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
    ch = np.nan_to_num(ch)
    ch = ch / (np.linalg.norm(ch, axis=0, keepdims=True) + 1e-8)
    return ch


def hist(ch):
    h = ch.mean(axis=1)
    return h / (h.sum() + 1e-8)


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def score(a, m):
    ha = hist(a)
    hm = hist(m)
    sims = [(s, cos(ha, np.roll(hm, s))) for s in range(12)]
    sims.sort(key=lambda x: x[1], reverse=True)
    center = sims[0][0]
    shifts = [(center + d) % 12 for d in range(-3, 4)]
    best = (1e9, 0)
    for s in shifts:
        mm = np.roll(m, s, axis=0)
        x, y = (a, mm) if a.shape[1] <= mm.shape[1] else (mm, a)
        try:
            d, wp = librosa.sequence.dtw(
                X=x,
                Y=y,
                metric="cosine",
                subseq=True,
                step_sizes_sigma=np.array([[1, 1], [1, 2], [2, 1]]),
                weights_add=np.array([0.0, 0.1, 0.1]),
            )
            sc = float(np.nanmin(d[-1, :])) / max(len(wp), 1)
        except Exception:
            sc = 1e9
        if sc < best[0]:
            best = (sc, s)
    return best


midi_feats = {}
for p in sorted(glob.glob("ZONES_midi/*.mid")):
    ch = midi_chroma(p)
    if ch is not None:
        midi_feats[os.path.basename(p)] = ch

for ap in sorted(glob.glob("zone_sounds/*.mp3")):
    a = audio_chroma(ap)
    rows = []
    for name, m in midi_feats.items():
        sc, sh = score(a, m)
        rows.append((sc, name, sh))
    rows.sort()
    print("\n" + os.path.basename(ap))
    for i, (sc, name, sh) in enumerate(rows[:5], 1):
        print(f"{i}. {name} score={sc:.4f} shift={sh:+d}")
