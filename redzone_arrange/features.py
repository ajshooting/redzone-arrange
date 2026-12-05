"""Feature extraction for MY-BEST (Top-K CQT) and V3 (CENS + high-CQT + onset)."""

from __future__ import annotations

from typing import Optional, Tuple

import librosa
import numpy as np
import pretty_midi
from scipy import ndimage

from .config import CHROMA_FS, FPS, HOP_LENGTH, POOL, SR, TOP_K_PITCHES


def frame_max_normalize(chroma: np.ndarray) -> np.ndarray:
    """Normalize each frame by its maximum value."""
    chroma = np.nan_to_num(chroma, nan=0.0, posinf=0.0, neginf=0.0)
    m = np.max(chroma, axis=0)
    m[m == 0.0] = 1.0
    return chroma / m


def normalize_framewise(chroma: np.ndarray) -> np.ndarray:
    """L2-normalize each frame (column) safely."""
    chroma = np.nan_to_num(chroma, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(chroma, axis=0, keepdims=True)
    return chroma / np.maximum(norms, 1e-8)


def filter_top_k_chroma(chroma: np.ndarray, k: int = TOP_K_PITCHES) -> np.ndarray:
    """Keep only the top-k pitch classes per frame and zero out the rest."""
    if k <= 0:
        return np.zeros_like(chroma)
    if k >= chroma.shape[0]:
        return chroma.copy()

    out = np.zeros_like(chroma)
    top_idx = np.argsort(chroma, axis=0)[-k:, :]
    top_vals = np.take_along_axis(chroma, top_idx, axis=0)
    np.put_along_axis(out, top_idx, top_vals, axis=0)
    return out


def pool_2d(x: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1 or x.shape[1] < factor * 8:
        return x
    usable = (x.shape[1] // factor) * factor
    return x[:, :usable].reshape(x.shape[0], -1, factor).mean(axis=2)


def pool_1d(x: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1 or x.shape[0] < factor * 8:
        return x
    usable = (x.shape[0] // factor) * factor
    return x[:usable].reshape(-1, factor).mean(axis=1)


def standardize_1d(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    mu = float(np.mean(x))
    sd = float(np.std(x))
    if sd <= 1e-8:
        return np.zeros_like(x)
    return (x - mu) / sd


def trim_start_frame(total_frames: int, beat_times: np.ndarray, fs: float = FPS) -> int:
    """Return frame index after the first 4 beats (1 bar), if safe to trim."""
    if beat_times.size >= 5:
        start = int(round(beat_times[4] * fs))
        if 0 <= start < total_frames - 8:
            return start
    return 0


def select_melody_instrument(pm: pretty_midi.PrettyMIDI) -> Optional[pretty_midi.Instrument]:
    """Select the highest-register non-drum instrument as melody proxy."""
    candidates = []
    for inst in pm.instruments:
        if inst.is_drum or not inst.notes:
            continue
        pitches = np.array([n.pitch for n in inst.notes], dtype=np.float64)
        candidates.append(
            (float(np.percentile(pitches, 75)), float(np.median(pitches)), len(inst.notes), inst)
        )
    if not candidates:
        return None
    candidates.sort(reverse=True, key=lambda x: (x[0], x[1], x[2]))
    return candidates[0][3]


# --- MY-BEST feature extractors ---


def extract_audio_mybest(
    y: np.ndarray,
    sr: int = SR,
    hop_length: int = HOP_LENGTH,
    top_k: int = TOP_K_PITCHES,
) -> np.ndarray:
    """Extract Top-K masked, frame-max-normalized CQT chroma from harmonic audio."""
    y_harm, _ = librosa.effects.hpss(y)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop_length)
    chroma = np.nan_to_num(chroma, nan=0.0)
    chroma = filter_top_k_chroma(chroma, k=top_k)
    return frame_max_normalize(chroma)


def extract_midi_mybest(midi_path: str, fs: float = CHROMA_FS) -> Optional[np.ndarray]:
    """Extract non-drum, intro-trimmed, frame-max-normalized MIDI chroma."""
    try:
        midi = pretty_midi.PrettyMIDI(midi_path)
    except Exception:
        return None

    filtered = pretty_midi.PrettyMIDI()
    for inst in midi.instruments:
        if not inst.is_drum:
            filtered.instruments.append(inst)

    if not filtered.instruments:
        return None

    chroma = filtered.get_chroma(fs=fs)
    beats = midi.get_beats()
    trim_time = beats[4] if len(beats) >= 5 else 0.0
    trim_frames = int(trim_time * fs)
    if trim_frames >= chroma.shape[1]:
        return None

    chroma = chroma[:, trim_frames:]
    if chroma.shape[1] == 0:
        return None
    return frame_max_normalize(chroma)


# --- V3 feature extractors ---


def extract_midi_onset(
    pm: pretty_midi.PrettyMIDI,
    total_frames: int,
    start_frame: int,
    fs: float = FPS,
    pool: int = POOL,
) -> np.ndarray:
    onset = np.zeros(total_frames, dtype=np.float64)
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            idx = int(round(note.start * fs))
            if 0 <= idx < total_frames:
                onset[idx] += max(note.velocity, 1) / 127.0
    onset = onset[start_frame:]
    onset = ndimage.gaussian_filter1d(onset, sigma=1.0)
    onset = pool_1d(onset, pool)
    return standardize_1d(onset)


def extract_midi_features(
    midi_path: str,
    fs: float = FPS,
    pool: int = POOL,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extract (all_chroma, melody_chroma, onset) features for V3 matching."""
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
    except Exception:
        return None

    all_pm = pretty_midi.PrettyMIDI()
    for inst in pm.instruments:
        if not inst.is_drum:
            all_pm.instruments.append(inst)
    if not all_pm.instruments:
        return None

    mel_inst = select_melody_instrument(pm)
    if mel_inst is None:
        return None
    mel_pm = pretty_midi.PrettyMIDI()
    mel_pm.instruments.append(mel_inst)

    all_ch = all_pm.get_chroma(fs=fs)
    mel_ch = mel_pm.get_chroma(fs=fs)

    if all_ch.shape[1] < 8 or mel_ch.shape[1] < 8:
        return None

    min_frames = min(all_ch.shape[1], mel_ch.shape[1])
    start = trim_start_frame(min_frames, pm.get_beats(), fs=fs)
    all_ch = all_ch[:, start:]
    mel_ch = mel_ch[:, start:]

    all_ch = ndimage.uniform_filter1d(all_ch, size=5, axis=1, mode="nearest")
    mel_ch = ndimage.uniform_filter1d(mel_ch, size=5, axis=1, mode="nearest")

    all_ch = pool_2d(normalize_framewise(all_ch), pool)
    mel_ch = pool_2d(normalize_framewise(mel_ch), pool)

    if all_ch.shape[1] < 8 or mel_ch.shape[1] < 8:
        return None

    total_frames = int(np.ceil(pm.get_end_time() * fs)) + 1
    if start >= total_frames - 8:
        return None
    onset = extract_midi_onset(pm, total_frames, start, fs=fs, pool=pool)
    if onset.shape[0] < 8:
        return None

    return all_ch, mel_ch, onset


def extract_audio_features(
    y: np.ndarray,
    sr: int = SR,
    hop_length: int = HOP_LENGTH,
    pool: int = POOL,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (all_chroma CENS, melody_chroma high-CQT, onset) for V3 matching."""
    y_h, y_p = librosa.effects.hpss(y)

    ch_all = librosa.feature.chroma_cens(y=y_h, sr=sr, hop_length=hop_length)
    y_mel = librosa.effects.preemphasis(y_h)
    ch_mel = librosa.feature.chroma_cqt(
        y=y_mel,
        sr=sr,
        hop_length=hop_length,
        bins_per_octave=36,
        fmin=librosa.note_to_hz("C4"),
        n_octaves=3,
    )

    onset = librosa.onset.onset_strength(y=y_p, sr=sr, hop_length=hop_length)

    ch_all = ndimage.uniform_filter1d(ch_all, size=5, axis=1, mode="nearest")
    ch_mel = ndimage.uniform_filter1d(ch_mel, size=5, axis=1, mode="nearest")

    ch_all = pool_2d(normalize_framewise(ch_all), pool)
    ch_mel = pool_2d(normalize_framewise(ch_mel), pool)
    onset = pool_1d(ndimage.gaussian_filter1d(onset, sigma=1.0), pool)
    onset = standardize_1d(onset)

    return ch_all, ch_mel, onset
