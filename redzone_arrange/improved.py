"""Improved two-stage RED ZONE matcher.

Key domain-driven improvements over MY-BEST + V3:
1. Joint multi-cue FFT alignment: weighted full chroma + true Track-0 melody chroma
   + local-contrast (chord-suppressed) melody chroma are summed at the *exact same*
   (pitch_shift, tempo_rate, time_lag), eliminating contradictory alignments.
2. Segment-robust alignment verification: evaluates 4 equal sub-segments of the best
   aligned loop and blends full-loop correlation with top-3-of-4 segment mean so a
   localized 1-bar MAD SFX/cut does not ruin the true match.
3. Multi-window audio voting: slices longer audio clips into overlapping windows and
   aggregates reciprocal-rank votes across windows.
4. Two-stage lightweight candidate shortlisting: Stage 1 (fast FFT) shortlists 52 -> K
   candidates and estimates each candidate's pitch shift; Stage 2 runs track-weighted
   subsequence DTW ONLY on top-K candidates and only over (best_shift +/- 1), cutting
   DTW compute by ~10x.
5. Robust Z-score fusion: replaces fragile Min-Max scaling with clipped median/MAD
   Z-scores so single outliers cannot distort score blending.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import fft

from .config import FPS, POOL, SHIFT_RANGE
from .features import AudioImprovedFeatures, MidiImprovedFeatures
from .matching import stretch_2d, subseq_dtw_score

RankedList = List[Tuple[str, float, int]]


@dataclass(frozen=True)
class ImprovedConfig:
    """Hyperparameters for the improved two-stage matching pipeline."""

    # Stage 1: joint multi-cue alignment weights
    w_all: float = 0.45
    w_mel: float = 0.30
    w_contrast: float = 0.25
    # Blend between full aligned loop and top-3-of-4 robust segment mean
    segment_robust_weight: float = 0.35
    n_segments: int = 4
    # Search space (full 12 semitones in Stage 1 FFT handles >=4 semitone transpositions)
    shifts: Tuple[int, ...] = (-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5)
    rates: Tuple[float, ...] = (0.92, 0.96, 1.00, 1.04, 1.08)
    window_rates: Tuple[float, ...] = (0.96, 1.00, 1.04)
    # Stage 1b: multi-window audio voting
    window_sec: float = 6.0
    window_hop_sec: float = 3.0
    max_windows: int = 8
    window_rrf_k: int = 12
    # Stage 2: targeted top-K track-weighted DTW reranking
    stage2_topk: int = 12
    stage2_shift_radius: int = 1
    # Stage 3: robust Z-score fusion weights (lower score = better match)
    fuse_w_joint: float = 0.45
    fuse_w_window: float = 0.20
    fuse_w_dtw: float = 0.35
    outside_stage2_penalty: float = 1.5


def corr_curves_2d_all_shifts(
    audio_ch: np.ndarray,
    midi_ch: np.ndarray,
    shifts: Sequence[int],
) -> Tuple[Dict[int, np.ndarray], bool]:
    """Compute exact valid cross-correlation curve for every shift via shared 1D FFT.

    Returns:
      (curves_by_shift, midi_is_shorter)
      where each curve has length ``abs(ta - tm) + 1`` and is normalized by
      ``min(ta, tm)`` (framewise mean dot product in ``[-1, 1]``).
    """
    n_pitch = audio_ch.shape[0]
    ta = audio_ch.shape[1]
    tm = midi_ch.shape[1]
    short_len = min(ta, tm)
    long_len = max(ta, tm)

    if short_len < 4:
        empty = np.zeros(1, dtype=np.float64)
        return {s: empty for s in shifts}, (tm <= ta)

    n_valid = long_len - short_len + 1
    n_fft = fft.next_fast_len(long_len)
    inv_len = 1.0 / short_len
    midi_is_shorter = tm <= ta

    if midi_is_shorter:
        f_long = fft.rfft(audio_ch, n=n_fft, axis=1)
        f_short_conj = np.conj(fft.rfft(midi_ch, n=n_fft, axis=1))
    else:
        f_long = fft.rfft(midi_ch, n=n_fft, axis=1)
        f_short_conj = np.conj(fft.rfft(audio_ch, n=n_fft, axis=1))

    curves: Dict[int, np.ndarray] = {}
    for shift in shifts:
        r = shift % n_pitch
        if midi_is_shorter:
            spec = np.sum(f_long * np.roll(f_short_conj, r, axis=0), axis=0)
        else:
            spec = np.sum(np.roll(f_long, r, axis=0) * f_short_conj, axis=0)
        corr = fft.irfft(spec, n=n_fft)[:n_valid] * inv_len
        curves[shift] = np.clip(corr, -1.0, 1.0)

    return curves, midi_is_shorter


def _segment_robust_score(
    a_all: np.ndarray,
    a_mel: np.ndarray,
    a_con: np.ndarray,
    m_all: np.ndarray,
    m_mel: np.ndarray,
    m_con: np.ndarray,
    shift: int,
    lag: int,
    midi_is_shorter: bool,
    cfg: ImprovedConfig,
) -> float:
    """Compute top-(K-1)-of-K segment mean joint similarity at a fixed alignment."""
    r = shift % a_all.shape[0]
    m_all_s = np.roll(m_all, r, axis=0)
    m_mel_s = np.roll(m_mel, r, axis=0)
    m_con_s = np.roll(m_con, r, axis=0)

    L = min(a_all.shape[1], m_all_s.shape[1])
    if midi_is_shorter:
        aa, am, ac = a_all[:, lag : lag + L], a_mel[:, lag : lag + L], a_con[:, lag : lag + L]
        ma, mm, mc = m_all_s[:, :L], m_mel_s[:, :L], m_con_s[:, :L]
    else:
        aa, am, ac = a_all[:, :L], a_mel[:, :L], a_con[:, :L]
        ma, mm, mc = m_all_s[:, lag : lag + L], m_mel_s[:, lag : lag + L], m_con_s[:, lag : lag + L]

    wsum = max(cfg.w_all + cfg.w_mel + cfg.w_contrast, 1e-8)
    frame_sim = (
        cfg.w_all * np.sum(aa * ma, axis=0)
        + cfg.w_mel * np.sum(am * mm, axis=0)
        + cfg.w_contrast * np.sum(ac * mc, axis=0)
    ) / wsum

    n_seg = cfg.n_segments
    if L < n_seg * 4 or n_seg < 2:
        return float(np.mean(frame_sim))

    seg_edges = np.linspace(0, L, n_seg + 1, dtype=int)
    seg_means = [
        float(np.mean(frame_sim[seg_edges[i] : seg_edges[i + 1]]))
        for i in range(n_seg)
        if seg_edges[i + 1] > seg_edges[i]
    ]
    if len(seg_means) < 2:
        return float(np.mean(frame_sim))

    # Drop the single worst segment to tolerate a 1-bar MAD gag / sound effect / break.
    seg_means.sort()
    return float(np.mean(seg_means[1:]))


def joint_corr_score(
    audio_feat: AudioImprovedFeatures,
    midi_feat: MidiImprovedFeatures,
    cfg: ImprovedConfig,
    rates: Optional[Sequence[float]] = None,
    use_segment_robust: bool = True,
) -> Tuple[float, int]:
    """Find best joint (shift, rate, time_lag) alignment across all three cues."""
    rate_grid = rates if rates is not None else cfg.rates
    wsum = max(cfg.w_all + cfg.w_mel + cfg.w_contrast, 1e-8)

    best_joint = -1e9
    best_shift = 0
    best_lag = 0
    best_rate_arrays: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = None

    for rate in rate_grid:
        m_all = stretch_2d(midi_feat.weighted_corr, rate)
        m_mel = stretch_2d(midi_feat.melody_corr, rate)
        m_con = stretch_2d(midi_feat.melody_contrast, rate)

        # Ensure all 3 stretched MIDI arrays share exact length.
        mlen = min(m_all.shape[1], m_mel.shape[1], m_con.shape[1])
        m_all, m_mel, m_con = m_all[:, :mlen], m_mel[:, :mlen], m_con[:, :mlen]

        alen = min(
            audio_feat.all_corr.shape[1],
            audio_feat.melody_corr.shape[1],
            audio_feat.melody_contrast.shape[1],
        )
        a_all = audio_feat.all_corr[:, :alen]
        a_mel = audio_feat.melody_corr[:, :alen]
        a_con = audio_feat.melody_contrast[:, :alen]

        c_all, midi_shorter = corr_curves_2d_all_shifts(a_all, m_all, cfg.shifts)
        c_mel, _ = corr_curves_2d_all_shifts(a_mel, m_mel, cfg.shifts)
        c_con, _ = corr_curves_2d_all_shifts(a_con, m_con, cfg.shifts)

        for shift in cfg.shifts:
            joint_curve = (
                cfg.w_all * c_all[shift]
                + cfg.w_mel * c_mel[shift]
                + cfg.w_contrast * c_con[shift]
            ) / wsum
            lag = int(np.argmax(joint_curve))
            val = float(joint_curve[lag])
            if val > best_joint:
                best_joint = val
                best_shift = shift
                best_lag = lag
                best_rate_arrays = (m_all, m_mel, m_con, midi_shorter)

    if not use_segment_robust or best_rate_arrays is None or cfg.segment_robust_weight <= 0.0:
        return best_joint, best_shift

    m_all, m_mel, m_con, midi_shorter = best_rate_arrays
    alen = min(
        audio_feat.all_corr.shape[1],
        audio_feat.melody_corr.shape[1],
        audio_feat.melody_contrast.shape[1],
    )
    seg_score = _segment_robust_score(
        audio_feat.all_corr[:, :alen],
        audio_feat.melody_corr[:, :alen],
        audio_feat.melody_contrast[:, :alen],
        m_all,
        m_mel,
        m_con,
        best_shift,
        best_lag,
        midi_shorter,
        cfg,
    )
    w_seg = cfg.segment_robust_weight
    blended = (1.0 - w_seg) * best_joint + w_seg * seg_score
    return float(blended), best_shift


def slice_audio_windows(
    audio_feat: AudioImprovedFeatures,
    window_sec: float,
    hop_sec: float,
    max_windows: int,
    pooled_fps: float = FPS / POOL,
) -> List[AudioImprovedFeatures]:
    """Slice pooled audio features into overlapping windows for multi-window voting."""
    total_frames = min(
        audio_feat.all_corr.shape[1],
        audio_feat.melody_corr.shape[1],
        audio_feat.melody_contrast.shape[1],
    )
    win_frames = max(16, int(round(window_sec * pooled_fps)))
    hop_frames = max(8, int(round(hop_sec * pooled_fps)))

    if total_frames < int(win_frames * 1.25):
        return [audio_feat]

    starts = list(range(0, max(total_frames - win_frames, 0) + 1, hop_frames))
    if starts[-1] + win_frames < total_frames:
        starts.append(total_frames - win_frames)

    if len(starts) > max_windows:
        idx = np.linspace(0, len(starts) - 1, max_windows, dtype=int)
        starts = [starts[i] for i in idx]

    windows: List[AudioImprovedFeatures] = []
    for st in starts:
        ed = st + win_frames
        windows.append(
            AudioImprovedFeatures(
                all_corr=audio_feat.all_corr[:, st:ed],
                melody_corr=audio_feat.melody_corr[:, st:ed],
                melody_contrast=audio_feat.melody_contrast[:, st:ed],
                dtw_chroma=audio_feat.dtw_chroma,
            )
        )
    return windows


def window_vote_scores(
    audio_feat: AudioImprovedFeatures,
    midi_feats: Dict[str, MidiImprovedFeatures],
    cfg: ImprovedConfig,
    pooled_fps: float = FPS / POOL,
) -> Dict[str, float]:
    """Rank candidates per audio window and aggregate reciprocal-rank votes (higher=better)."""
    windows = slice_audio_windows(
        audio_feat,
        window_sec=cfg.window_sec,
        hop_sec=cfg.window_hop_sec,
        max_windows=cfg.max_windows,
        pooled_fps=pooled_fps,
    )
    votes: Dict[str, float] = {name: 0.0 for name in midi_feats.keys()}
    if not windows or not midi_feats:
        return votes

    total_conf = 0.0
    fallback_votes: Dict[str, float] = {name: 0.0 for name in midi_feats.keys()}

    for w_feat in windows:
        w_scores = []
        for name, m_feat in midi_feats.items():
            sim, _ = joint_corr_score(
                w_feat,
                m_feat,
                cfg,
                rates=cfg.window_rates,
                use_segment_robust=False,
            )
            w_scores.append((name, sim))
        w_scores.sort(key=lambda x: x[1], reverse=True)

        sims = np.array([s for _, s in w_scores], dtype=np.float64)
        med_sim = float(np.median(sims))
        # Weight each window by how strongly its top match stands out above the
        # candidate median, automatically suppressing non-ZONE intro/outro/SFX windows.
        conf = max(float(w_scores[0][1]) - med_sim, 0.0) ** 2
        total_conf += conf

        for rank_idx, (name, _) in enumerate(w_scores, start=1):
            rrf = 1.0 / (cfg.window_rrf_k + rank_idx) + (0.02 if rank_idx <= 3 else 0.0)
            votes[name] += conf * rrf
            fallback_votes[name] += rrf

    if total_conf > 1e-12:
        return {name: v / total_conf for name, v in votes.items()}
    inv_n = 1.0 / len(windows)
    return {name: v * inv_n for name, v in fallback_votes.items()}


def robust_zscore(
    scores: Dict[str, float],
    higher_is_better: bool = False,
    clip_bad: float = 3.0,
) -> Dict[str, float]:
    """Convert raw scores into lower-is-better robust Z-scores.

    Uses median and MAD (falling back to std) and clips ONLY the bad outlier tail
    (``+clip_bad``) so winning candidates in the good tail (negative Z) retain
    full resolution and never tie artificially.
    """
    finite_vals = np.array([v for v in scores.values() if np.isfinite(v)], dtype=np.float64)
    if finite_vals.size == 0:
        return {k: clip_bad for k in scores.keys()}

    med = float(np.median(finite_vals))
    mad = float(np.median(np.abs(finite_vals - med))) * 1.4826
    sd = float(np.std(finite_vals))
    scale = mad if mad > 1e-6 else max(sd, 1e-6)

    out: Dict[str, float] = {}
    for k, v in scores.items():
        if not np.isfinite(v):
            out[k] = clip_bad
            continue
        z = (med - v) / scale if higher_is_better else (v - med) / scale
        out[k] = float(min(z, clip_bad))
    return out


def rank_query_improved(
    audio_feat: AudioImprovedFeatures,
    midi_feats: Dict[str, MidiImprovedFeatures],
    cfg: Optional[ImprovedConfig] = None,
    pooled_fps: float = FPS / POOL,
) -> Tuple[RankedList, Dict[str, Dict[str, float]]]:
    """Run the full two-stage improved matching pipeline for a single query.

    Returns:
      (ranked_list, diagnostics)
      where ``ranked_list`` is sorted lower-score-first ``[(name, score, shift), ...]``,
      and ``diagnostics`` exposes raw Stage 1, window-vote, and Stage 2 DTW scores.
    """
    cfg = cfg or ImprovedConfig()
    if not midi_feats:
        return [], {}

    # --- Stage 1: Fast joint multi-cue FFT alignment over all candidates ---
    joint_raw: Dict[str, float] = {}
    stage1_shifts: Dict[str, int] = {}
    for name, m_feat in midi_feats.items():
        sim, shift = joint_corr_score(audio_feat, m_feat, cfg, use_segment_robust=True)
        joint_raw[name] = sim
        stage1_shifts[name] = shift

    # --- Stage 1b: Multi-window audio voting ---
    win_raw = (
        window_vote_scores(audio_feat, midi_feats, cfg, pooled_fps=pooled_fps)
        if cfg.fuse_w_window > 0.0
        else {name: 0.0 for name in midi_feats.keys()}
    )

    z_joint = robust_zscore(joint_raw, higher_is_better=True)
    z_win = robust_zscore(win_raw, higher_is_better=True) if cfg.fuse_w_window > 0.0 else {n: 0.0 for n in midi_feats}

    # Pre-rank for Stage 2 shortlisting
    s1_denom = max(cfg.fuse_w_joint + cfg.fuse_w_window, 1e-8)
    s1_combined = {
        name: (cfg.fuse_w_joint * z_joint[name] + cfg.fuse_w_window * z_win[name]) / s1_denom
        for name in midi_feats.keys()
    }
    shortlist = sorted(s1_combined.keys(), key=lambda n: s1_combined[n])[: max(cfg.stage2_topk, 0)]

    # --- Stage 2: Targeted Track-Weighted DTW reranking on top-K only ---
    dtw_raw: Dict[str, float] = {}
    dtw_shifts: Dict[str, int] = {}
    allowed_shifts = set(cfg.shifts)

    if cfg.fuse_w_dtw > 0.0 and shortlist:
        for name in shortlist:
            center = stage1_shifts[name]
            local_shifts = []
            for d in range(-cfg.stage2_shift_radius, cfg.stage2_shift_radius + 1):
                # Wrap cleanly into [-6, +5] semitones
                s_wrapped = ((center + d + 6) % 12) - 6
                if s_wrapped in allowed_shifts and s_wrapped not in local_shifts:
                    local_shifts.append(s_wrapped)
            if not local_shifts:
                local_shifts = [center]

            best_dtw = float("inf")
            best_sh = center
            m_dtw = midi_feats[name].weighted_dtw
            for sh in local_shifts:
                sc = subseq_dtw_score(audio_feat.dtw_chroma, m_dtw, sh)
                if sc < best_dtw:
                    best_dtw = sc
                    best_sh = sh
            dtw_raw[name] = best_dtw
            dtw_shifts[name] = best_sh

    z_dtw = robust_zscore(dtw_raw, higher_is_better=False) if dtw_raw else {}

    # --- Stage 3: Robust Z-score fusion ---
    final_rows: RankedList = []
    for name in midi_feats.keys():
        if name in z_dtw:
            score = (
                cfg.fuse_w_joint * z_joint[name]
                + cfg.fuse_w_window * z_win[name]
                + cfg.fuse_w_dtw * z_dtw[name]
            )
            shift = dtw_shifts[name] if cfg.fuse_w_dtw >= cfg.fuse_w_joint else stage1_shifts[name]
        else:
            score = (
                cfg.fuse_w_joint * z_joint[name]
                + cfg.fuse_w_window * z_win[name]
                + cfg.fuse_w_dtw * cfg.outside_stage2_penalty
            )
            shift = stage1_shifts[name]
        final_rows.append((name, float(score), int(shift)))

    final_rows.sort(key=lambda x: x[1])
    diagnostics = {
        "joint_raw": joint_raw,
        "window_raw": win_raw,
        "dtw_raw": dtw_raw,
    }
    return final_rows, diagnostics


def save_midi_cache(cache_path: str, midi_feats: Dict[str, MidiImprovedFeatures]) -> None:
    """Opt-in helper to save extracted MIDI features to a compact compressed .npz file."""
    arrays: Dict[str, np.ndarray] = {}
    names = sorted(midi_feats.keys())
    arrays["__names__"] = np.array(names, dtype=object)
    for idx, name in enumerate(names):
        f = midi_feats[name]
        arrays[f"w_{idx}"] = f.weighted_corr.astype(np.float32)
        arrays[f"m_{idx}"] = f.melody_corr.astype(np.float32)
        arrays[f"c_{idx}"] = f.melody_contrast.astype(np.float32)
        arrays[f"d_{idx}"] = f.weighted_dtw.astype(np.float32)
    np.savez_compressed(cache_path, **arrays)


def load_midi_cache(cache_path: str) -> Dict[str, MidiImprovedFeatures]:
    """Load extracted MIDI features previously saved via ``save_midi_cache``."""
    data = np.load(cache_path, allow_pickle=True)
    names = [str(n) for n in data["__names__"]]
    out: Dict[str, MidiImprovedFeatures] = {}
    for idx, name in enumerate(names):
        out[name] = MidiImprovedFeatures(
            weighted_corr=data[f"w_{idx}"].astype(np.float64),
            melody_corr=data[f"m_{idx}"].astype(np.float64),
            melody_contrast=data[f"c_{idx}"].astype(np.float64),
            weighted_dtw=data[f"d_{idx}"].astype(np.float64),
        )
    return out
