"""DTW and vectorized FFT cross-correlation matching routines."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import librosa
import numpy as np
from scipy import fft, signal

from .config import SHIFT_RANGE, V3Config
from .features import normalize_framewise


def stretch_2d(x: np.ndarray, rate: float) -> np.ndarray:
    n_old = x.shape[1]
    n_new = max(8, int(round(n_old * rate)))
    if n_new == n_old:
        return x
    old_idx = np.arange(n_old, dtype=np.float64)
    new_idx = np.linspace(0, n_old - 1, n_new)
    y = np.vstack([np.interp(new_idx, old_idx, row) for row in x])
    return normalize_framewise(y)


def stretch_1d(x: np.ndarray, rate: float) -> np.ndarray:
    n_old = x.shape[0]
    n_new = max(8, int(round(n_old * rate)))
    if n_new == n_old:
        return x
    old_idx = np.arange(n_old, dtype=np.float64)
    new_idx = np.linspace(0, n_old - 1, n_new)
    return np.interp(new_idx, old_idx, x)


def subseq_dtw_score(
    chroma_audio: np.ndarray,
    chroma_midi: np.ndarray,
    shift: int,
) -> float:
    """Compute normalized cosine subsequence-DTW distance for a fixed pitch shift.

    Uses an explicit L2-normalized cosine cost matrix ``C = 1 - X^T Y`` so
    occasional silent (all-zero) MIDI frames yield distance 1.0 instead of NaN.
    """
    shifted = np.roll(chroma_midi, shift % 12, axis=0)
    if chroma_audio.shape[1] <= shifted.shape[1]:
        x, y = chroma_audio, shifted
    else:
        x, y = shifted, chroma_audio

    x_clean = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    y_clean = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    x_norm = np.linalg.norm(x_clean, axis=0, keepdims=True)
    y_norm = np.linalg.norm(y_clean, axis=0, keepdims=True)
    x_u = np.divide(x_clean, x_norm, out=np.zeros_like(x_clean, dtype=np.float64), where=x_norm > 1e-8)
    y_u = np.divide(y_clean, y_norm, out=np.zeros_like(y_clean, dtype=np.float64), where=y_norm > 1e-8)

    cost = np.clip(1.0 - (x_u.T @ y_u), 0.0, 2.0)

    try:
        d, wp = librosa.sequence.dtw(
            C=cost,
            subseq=True,
            step_sizes_sigma=np.array([[1, 1], [1, 2], [2, 1]]),
            weights_add=np.array([0.0, 0.1, 0.1]),
        )
        return float(np.nanmin(d[-1, :])) / max(len(wp), 1)
    except Exception:
        return float("inf")


def dtw_mybest_score(
    chroma_audio: np.ndarray,
    chroma_midi: np.ndarray,
    shifts: Sequence[int] = SHIFT_RANGE,
) -> Tuple[float, int]:
    """Return best (normalized DTW distance, shift) over candidate pitch shifts."""
    best_score = float("inf")
    best_shift = 0
    for shift in shifts:
        sc = subseq_dtw_score(chroma_audio, chroma_midi, shift)
        if sc < best_score:
            best_score = sc
            best_shift = shift
    return best_score, best_shift


def corr_similarity_2d(short_x: np.ndarray, long_y: np.ndarray) -> float:
    """Single-shift 2D valid cross-correlation similarity averaged over short length."""
    if short_x.shape[1] > long_y.shape[1]:
        short_x, long_y = long_y, short_x
    if short_x.shape[1] < 4:
        return 0.0

    c = None
    for k in range(short_x.shape[0]):
        ck = signal.correlate(long_y[k], short_x[k], mode="valid")
        c = ck if c is None else (c + ck)

    best = float(np.max(c)) / max(short_x.shape[1], 1)
    return float(np.clip(best, -1.0, 1.0))


def corr_similarity_2d_all_shifts(
    audio_ch: np.ndarray,
    midi_ch: np.ndarray,
    shifts: Sequence[int],
) -> Tuple[float, int]:
    """Exact valid cross-correlation across multiple pitch shifts using 1D FFT.

    Mathematically identical to summing ``scipy.signal.correlate(long[k], short[k],
    mode='valid')`` for each shifted ``midi_ch``, while computing the time-axis FFT
    only once per array instead of once per (pitch_class, shift).
    """
    n_pitch = audio_ch.shape[0]
    ta = audio_ch.shape[1]
    tm = midi_ch.shape[1]
    short_len = min(ta, tm)
    long_len = max(ta, tm)
    if short_len < 4:
        return 0.0, shifts[0] if shifts else 0

    n_valid = long_len - short_len + 1
    n_fft = fft.next_fast_len(long_len)

    if tm <= ta:
        # long = audio, short = shifted midi
        f_long = fft.rfft(audio_ch, n=n_fft, axis=1)
        f_short_conj = np.conj(fft.rfft(midi_ch, n=n_fft, axis=1))
        roll_short = True
    else:
        # long = shifted midi, short = audio
        f_long = fft.rfft(midi_ch, n=n_fft, axis=1)
        f_short_conj = np.conj(fft.rfft(audio_ch, n=n_fft, axis=1))
        roll_short = False

    best_sim = -1e9
    best_shift = shifts[0] if shifts else 0
    inv_len = 1.0 / short_len

    for shift in shifts:
        r = shift % n_pitch
        if roll_short:
            spec = np.sum(f_long * np.roll(f_short_conj, r, axis=0), axis=0)
        else:
            spec = np.sum(np.roll(f_long, r, axis=0) * f_short_conj, axis=0)
        corr = fft.irfft(spec, n=n_fft)[:n_valid]
        sim = float(np.clip(float(np.max(corr)) * inv_len, -1.0, 1.0))
        if sim > best_sim:
            best_sim = sim
            best_shift = shift

    return best_sim, best_shift


def corr_similarity_1d(short_x: np.ndarray, long_y: np.ndarray) -> float:
    if short_x.shape[0] > long_y.shape[0]:
        short_x, long_y = long_y, short_x
    if short_x.shape[0] < 4:
        return 0.0

    c = signal.correlate(long_y, short_x, mode="valid")
    best = float(np.max(c)) / max(short_x.shape[0], 1)
    return float(np.clip(best, -3.0, 3.0))


def best_similarity_2d(
    audio_ch: np.ndarray,
    midi_ch: np.ndarray,
    shifts: Sequence[int],
    rates: Sequence[float],
) -> Tuple[float, int]:
    """Search best 2D chroma cross-correlation over (rate, shift).

    Stretches once per rate (since pitch rolling commutes with time stretching)
    and evaluates all shifts via shared FFT spectra.
    """
    best = -1e9
    best_shift = 0
    for rate in rates:
        stretched = stretch_2d(midi_ch, rate)
        sim, shift = corr_similarity_2d_all_shifts(audio_ch, stretched, shifts)
        if sim > best:
            best = sim
            best_shift = shift
    return best, best_shift


def best_similarity_1d(
    audio_onset: np.ndarray,
    midi_onset: np.ndarray,
    rates: Sequence[float],
) -> float:
    best = -1e9
    for rate in rates:
        stretched = stretch_1d(midi_onset, rate)
        sim = corr_similarity_1d(stretched, audio_onset)
        if sim > best:
            best = sim
    return best


def minmax(d: Dict[str, float], reverse: bool = False) -> Dict[str, float]:
    """Min-max normalize score dict into [0, 1]. If reverse=True, higher raw becomes 0."""
    vals = np.array([v for v in d.values() if np.isfinite(v)], dtype=np.float64)
    if vals.size == 0:
        return {k: 1.0 for k in d.keys()}
    lo = float(vals.min())
    hi = float(vals.max())
    out: Dict[str, float] = {}
    if hi - lo < 1e-8:
        for k, v in d.items():
            out[k] = 0.0 if np.isfinite(v) else 1.0
        return out
    for k, v in d.items():
        if not np.isfinite(v):
            out[k] = 1.0
            continue
        nv = (v - lo) / (hi - lo)
        out[k] = 1.0 - nv if reverse else nv
    return out


def rank_query(
    audio_feat: Tuple[np.ndarray, np.ndarray, np.ndarray],
    midi_feat: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    cfg: V3Config,
) -> List[Tuple[str, float, int]]:
    """Rank all candidate MIDIs for a single audio query using V3 features."""
    a_all, a_mel, a_on = audio_feat

    raw_scores: Dict[str, float] = {}
    best_shift: Dict[str, int] = {}

    for name, (m_all, m_mel, m_on) in midi_feat.items():
        sim_all, sh_all = (
            best_similarity_2d(a_all, m_all, cfg.shifts, cfg.rates)
            if cfg.w_all > 0.0
            else (0.0, 0)
        )
        sim_mel, sh_mel = (
            best_similarity_2d(a_mel, m_mel, cfg.shifts, cfg.rates)
            if cfg.w_mel > 0.0
            else (0.0, 0)
        )
        sim_on = (
            best_similarity_1d(a_on, m_on, cfg.rates)
            if cfg.w_onset > 0.0
            else 0.0
        )

        wsum = cfg.w_all + cfg.w_mel + cfg.w_onset
        sim = (cfg.w_all * sim_all + cfg.w_mel * sim_mel + cfg.w_onset * sim_on) / max(wsum, 1e-8)
        raw_scores[name] = sim
        best_shift[name] = sh_mel if cfg.w_mel > cfg.w_all else sh_all

    base = minmax(raw_scores, reverse=True)

    if cfg.w_dtw <= 0.0 or cfg.dtw_topk <= 0:
        ranked = [(name, base[name], best_shift[name]) for name in midi_feat.keys()]
        ranked.sort(key=lambda x: x[1])
        return ranked

    top_names = sorted(base.keys(), key=lambda n: base[n])[: cfg.dtw_topk]
    dtw_raw: Dict[str, float] = {}
    for name in top_names:
        m_all, _, _ = midi_feat[name]
        dtw_raw[name] = subseq_dtw_score(a_all, m_all, best_shift[name])

    dtw_norm = minmax(dtw_raw, reverse=False)

    combined: List[Tuple[str, float, int]] = []
    for name in midi_feat.keys():
        if name in dtw_norm:
            score = (1.0 - cfg.w_dtw) * base[name] + cfg.w_dtw * dtw_norm[name]
        else:
            score = base[name] + 0.2
        combined.append((name, score, best_shift[name]))

    combined.sort(key=lambda x: x[1])
    return combined
