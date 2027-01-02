"""DTW and vectorized FFT cross-correlation matching routines."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import librosa
import numpy as np
from scipy import fft, signal

from .config import SHIFT_RANGE, V3Config
from .features import normalize_framewise


_NUMBA_DTW_FN = None
_NUMBA_DTW_CHECKED = False


def _subseq_dtw_numpy(cost: np.ndarray) -> float:
    """Exact 3-row rolling subsequence DTW matching librosa step sizes (1,1),(1,2),(2,1)."""
    n, m = cost.shape
    if n == 0 or m == 0:
        return float("inf")
    d_prev2 = np.full(m, np.inf, dtype=np.float64)
    p_prev2 = np.zeros(m, dtype=np.int32)
    d_prev1 = np.array(cost[0], dtype=np.float64, copy=True)
    p_prev1 = np.ones(m, dtype=np.int32)
    for i in range(1, n):
        d_cur = np.full(m, np.inf, dtype=np.float64)
        p_cur = np.ones(m, dtype=np.int32)
        if m > 1:
            d_cur[1:] = d_prev1[:-1]
            p_cur[1:] = p_prev1[:-1] + 1
        if m > 2:
            v12 = d_prev1[:-2] + 0.1
            mask = v12 < d_cur[2:]
            d_cur[2:] = np.where(mask, v12, d_cur[2:])
            p_cur[2:] = np.where(mask, p_prev1[:-2] + 1, p_cur[2:])
        if i >= 2 and m > 1:
            v21 = d_prev2[:-1] + 0.1
            mask = v21 < d_cur[1:]
            d_cur[1:] = np.where(mask, v21, d_cur[1:])
            p_cur[1:] = np.where(mask, p_prev2[:-1] + 1, p_cur[1:])
        d_cur += cost[i]
        d_prev2, p_prev2 = d_prev1, p_prev1
        d_prev1, p_prev1 = d_cur, p_cur
    best_j = int(np.argmin(d_prev1))
    val = float(d_prev1[best_j])
    if not np.isfinite(val):
        return float("inf")
    return val / max(int(p_prev1[best_j]), 1)


def _get_numba_subseq_dtw():
    global _NUMBA_DTW_FN, _NUMBA_DTW_CHECKED
    if _NUMBA_DTW_CHECKED:
        return _NUMBA_DTW_FN
    _NUMBA_DTW_CHECKED = True
    try:
        from numba import njit

        @njit(cache=False)
        def _subseq_dtw_rolling(cost: np.ndarray) -> float:
            """Exact 2-pass branchless rolling subsequence DTW on BLAS-computed cosine cost."""
            n, m = cost.shape
            if n == 0 or m == 0:
                return np.inf

            # Pass 1 (for long targets): exact branchless DP without step arrays to locate best_j.
            if m > 2 * n + 64:
                d_p2 = np.full(m, np.inf, dtype=np.float64)
                d_p1 = np.empty(m, dtype=np.float64)
                d_c = np.empty(m, dtype=np.float64)
                for j in range(m):
                    c = cost[0, j]
                    d_p1[j] = 0.0 if c < 0.0 else (2.0 if c > 2.0 else c)
                for i in range(1, n):
                    d_c[0] = np.inf
                    if i >= 2:
                        if m > 1:
                            c1 = cost[i, 1]
                            c1 = 0.0 if c1 < 0.0 else (2.0 if c1 > 2.0 else c1)
                            d_c[1] = min(d_p1[0], d_p2[0] + 0.1) + c1
                        for j in range(2, m):
                            c = cost[i, j]
                            c = 0.0 if c < 0.0 else (2.0 if c > 2.0 else c)
                            v = min(d_p1[j - 1], min(d_p1[j - 2], d_p2[j - 1]) + 0.1)
                            d_c[j] = v + c
                    else:
                        if m > 1:
                            c1 = cost[i, 1]
                            c1 = 0.0 if c1 < 0.0 else (2.0 if c1 > 2.0 else c1)
                            d_c[1] = d_p1[0] + c1
                        for j in range(2, m):
                            c = cost[i, j]
                            c = 0.0 if c < 0.0 else (2.0 if c > 2.0 else c)
                            d_c[j] = min(d_p1[j - 1], d_p1[j - 2] + 0.1) + c
                    d_p2, d_p1, d_c = d_p1, d_c, d_p2
                best_end = np.inf
                best_j = 0
                for j in range(m):
                    if d_p1[j] < best_end:
                        best_end = d_p1[j]
                        best_j = j
                if not np.isfinite(best_end):
                    return np.inf
                j_start = best_j - 2 * n
                if j_start < 0:
                    j_start = 0
                sub_m = best_j - j_start + 1
                # Pass 2: exact step-tracking strictly on [j_start .. best_j]
                s_p2 = np.full(sub_m, np.inf, dtype=np.float64)
                p_p2 = np.zeros(sub_m, dtype=np.int32)
                s_p1 = np.empty(sub_m, dtype=np.float64)
                p_p1 = np.ones(sub_m, dtype=np.int32)
                s_c = np.empty(sub_m, dtype=np.float64)
                p_c = np.empty(sub_m, dtype=np.int32)
                for sj in range(sub_m):
                    c = cost[0, j_start + sj]
                    s_p1[sj] = 0.0 if c < 0.0 else (2.0 if c > 2.0 else c)
                for i in range(1, n):
                    s_c[0] = np.inf
                    p_c[0] = 1
                    has_p2 = i >= 2
                    for sj in range(1, sub_m):
                        best = s_p1[sj - 1]
                        blen = p_p1[sj - 1] + 1
                        if sj >= 2:
                            v = s_p1[sj - 2] + 0.1
                            if v < best:
                                best = v
                                blen = p_p1[sj - 2] + 1
                        if has_p2:
                            v = s_p2[sj - 1] + 0.1
                            if v < best:
                                best = v
                                blen = p_p2[sj - 1] + 1
                        c = cost[i, j_start + sj]
                        c = 0.0 if c < 0.0 else (2.0 if c > 2.0 else c)
                        s_c[sj] = best + c
                        p_c[sj] = blen
                    s_p2, s_p1, s_c = s_p1, s_c, s_p2
                    p_p2, p_p1, p_c = p_p1, p_c, p_p2
                val = s_p1[sub_m - 1]
                if not np.isfinite(val):
                    return np.inf
                return val / max(p_p1[sub_m - 1], 1)

            # Direct single-pass step-tracking for short targets
            d_prev2 = np.full(m, np.inf, dtype=np.float64)
            p_prev2 = np.zeros(m, dtype=np.int32)
            d_prev1 = np.empty(m, dtype=np.float64)
            p_prev1 = np.ones(m, dtype=np.int32)
            d_cur = np.empty(m, dtype=np.float64)
            p_cur = np.empty(m, dtype=np.int32)
            for j in range(m):
                c = cost[0, j]
                d_prev1[j] = 0.0 if c < 0.0 else (2.0 if c > 2.0 else c)
            for i in range(1, n):
                d_cur[0] = np.inf
                p_cur[0] = 1
                has_p2 = i >= 2
                for j in range(1, m):
                    best = d_prev1[j - 1]
                    blen = p_prev1[j - 1] + 1
                    if j >= 2:
                        v = d_prev1[j - 2] + 0.1
                        if v < best:
                            best = v
                            blen = p_prev1[j - 2] + 1
                    if has_p2:
                        v = d_prev2[j - 1] + 0.1
                        if v < best:
                            best = v
                            blen = p_prev2[j - 1] + 1
                    c = cost[i, j]
                    c = 0.0 if c < 0.0 else (2.0 if c > 2.0 else c)
                    d_cur[j] = best + c
                    p_cur[j] = blen
                d_prev2, d_prev1, d_cur = d_prev1, d_cur, d_prev2
                p_prev2, p_prev1, p_cur = p_prev1, p_cur, p_prev2
            best_end = np.inf
            best_j = 0
            for j in range(m):
                if d_prev1[j] < best_end:
                    best_end = d_prev1[j]
                    best_j = j
            if not np.isfinite(best_end):
                return np.inf
            return best_end / max(p_prev1[best_j], 1)

        _NUMBA_DTW_FN = _subseq_dtw_rolling
    except Exception:
        _NUMBA_DTW_FN = None
    return _NUMBA_DTW_FN


def stretch_2d(x: np.ndarray, rate: float) -> np.ndarray:
    n_old = x.shape[1]
    n_new = max(8, int(round(n_old * rate)))
    if n_new == n_old:
        return x
    if n_old <= 1:
        return normalize_framewise(np.repeat(x, n_new, axis=1))
    pos = np.linspace(0.0, float(n_old - 1), n_new, dtype=np.float64)
    i0 = np.floor(pos).astype(np.intp)
    i1 = np.minimum(i0 + 1, n_old - 1)
    frac = pos - i0
    y = x[:, i0] * (1.0 - frac) + x[:, i1] * frac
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
    s = shift % 12
    shifted = np.roll(chroma_midi, s, axis=0) if s != 0 else chroma_midi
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

    try:
        cost = 1.0 - (x_u.T @ y_u)
        if cost.size >= 4000:
            fn = _get_numba_subseq_dtw()
            if fn is not None:
                return float(fn(np.ascontiguousarray(cost, dtype=np.float64)))
        np.clip(cost, 0.0, 2.0, out=cost)
        return _subseq_dtw_numpy(cost)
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
