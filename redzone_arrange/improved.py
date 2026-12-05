"""Improved two-stage RED ZONE matcher with multi-shift recovery and timeline mode.

Key domain-driven improvements over MY-BEST + V3:
1. Joint multi-cue FFT alignment: weighted full chroma + true Track-0 melody chroma
   + local-contrast (chord-suppressed) melody chroma are summed at the *exact same*
   (pitch_shift, tempo_rate, time_lag), eliminating contradictory alignments.
2. Parallel melody-focused (`mel+con`) alignment tracking: tracks the best
   (melody + local-contrast) score and shift alongside the full joint score at zero
   extra FFT cost. This prevents noisy/reharmonized backing tracks (e.g. railway
   MADs) from hijacking the pitch shift to a perfect-5th (+7 semitone) harmonic ghost.
3. Segment-robust alignment verification: evaluates 4 equal sub-segments of the best
   aligned loop and blends full-loop correlation with top-3-of-4 segment mean so a
   localized 1-bar MAD SFX/cut does not ruin the true match.
4. Confidence-weighted multi-window audio voting: slices longer audio clips into
   overlapping windows across a wide tempo grid and weights each window by its
   top1-vs-median margin, automatically suppressing non-ZONE intro/outro windows.
5. Two-stage lightweight candidate shortlisting with multi-peak shift DTW: Stage 1
   shortlists 52 -> K candidates; Stage 2 runs track-weighted subsequence DTW ONLY
   on top-K candidates across the unique union of (joint_shift +/- 1) plus
   melody-best and all-best shifts — eliminating single-shift lock-in while still
   cutting DTW compute by ~8x.
6. Robust Z-score fusion (upper-tail clip only) + timeline segmentation for medleys.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import fft

from .config import FPS, POOL
from .features import AudioImprovedFeatures, MidiImprovedFeatures
from .matching import stretch_2d, subseq_dtw_score

RankedList = List[Tuple[str, float, int]]


@dataclass(frozen=True)
class JointAlignmentResult:
    """Alignment outputs extracted from a single shared-FFT pass over (rate, shift)."""

    joint_score: float
    joint_shift: int
    mel_con_score: float
    mel_con_shift: int
    all_shift: int


@dataclass(frozen=True)
class TimelineSegment:
    """Predicted ZONE arrange for a time range inside a longer audio / medley."""

    start_sec: float
    end_sec: float
    name: str
    shift: int
    confidence: float
    similarity: float


@dataclass(frozen=True)
class ImprovedConfig:
    """Hyperparameters for the improved two-stage matching pipeline."""

    # Stage 1: joint multi-cue alignment weights
    w_all: float = 0.35
    w_mel: float = 0.30
    w_contrast: float = 0.35
    # Blend between full aligned loop and top-3-of-4 robust segment mean
    segment_robust_weight: float = 0.35
    n_segments: int = 4
    # Search space (full 12 semitones + wide tempo range for fast/slow 音MADs)
    shifts: Tuple[int, ...] = (-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5)
    rates: Tuple[float, ...] = (0.88, 0.92, 0.96, 1.00, 1.04, 1.08, 1.12)
    window_rates: Tuple[float, ...] = (0.90, 0.95, 1.00, 1.05, 1.10)
    # Stage 1b: multi-window audio voting
    window_sec: float = 6.0
    window_hop_sec: float = 3.0
    max_windows: int = 8
    window_rrf_k: int = 12
    # Stage 2: targeted top-K track-weighted DTW reranking (multi-peak shifts)
    stage2_topk: int = 14
    stage2_shift_radius: int = 1
    # Stage 3: robust Z-score fusion weights (lower score = better match)
    fuse_w_joint: float = 0.25
    fuse_w_mel_con: float = 0.15
    fuse_w_window: float = 0.15
    fuse_w_peak_window: float = 0.15
    fuse_w_dtw: float = 0.18
    fuse_w_dtw_contrast: float = 0.12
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


def joint_corr_details(
    audio_feat: AudioImprovedFeatures,
    midi_feat: MidiImprovedFeatures,
    cfg: ImprovedConfig,
    rates: Optional[Sequence[float]] = None,
    use_segment_robust: bool = True,
) -> JointAlignmentResult:
    """Compute joint, melody+contrast, and all-chroma peaks in a single shared-FFT pass."""
    rate_grid = rates if rates is not None else cfg.rates
    wsum = max(cfg.w_all + cfg.w_mel + cfg.w_contrast, 1e-8)
    w_mc_sum = max(cfg.w_mel + cfg.w_contrast, 1e-8)

    best_joint = -1e9
    best_joint_shift = 0
    best_lag = 0
    best_rate_arrays: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = None

    best_mc = -1e9
    best_mc_shift = 0

    best_all = -1e9
    best_all_shift = 0

    alen = min(
        audio_feat.all_corr.shape[1],
        audio_feat.melody_corr.shape[1],
        audio_feat.melody_contrast.shape[1],
    )
    a_all = audio_feat.all_corr[:, :alen]
    a_mel = audio_feat.melody_corr[:, :alen]
    a_con = audio_feat.melody_contrast[:, :alen]

    for rate in rate_grid:
        m_all = stretch_2d(midi_feat.weighted_corr, rate)
        m_mel = stretch_2d(midi_feat.melody_corr, rate)
        m_con = stretch_2d(midi_feat.melody_contrast, rate)

        mlen = min(m_all.shape[1], m_mel.shape[1], m_con.shape[1])
        m_all, m_mel, m_con = m_all[:, :mlen], m_mel[:, :mlen], m_con[:, :mlen]

        c_all, midi_shorter = corr_curves_2d_all_shifts(a_all, m_all, cfg.shifts)
        c_mel, _ = corr_curves_2d_all_shifts(a_mel, m_mel, cfg.shifts)
        c_con, _ = corr_curves_2d_all_shifts(a_con, m_con, cfg.shifts)

        for shift in cfg.shifts:
            ca = c_all[shift]
            cm = c_mel[shift]
            cc = c_con[shift]

            joint_curve = (cfg.w_all * ca + cfg.w_mel * cm + cfg.w_contrast * cc) / wsum
            lag = int(np.argmax(joint_curve))
            val = float(joint_curve[lag])
            if val > best_joint:
                best_joint = val
                best_joint_shift = shift
                best_lag = lag
                best_rate_arrays = (m_all, m_mel, m_con, midi_shorter)

            mc_curve = (cfg.w_mel * cm + cfg.w_contrast * cc) / w_mc_sum
            mc_val = float(np.max(mc_curve))
            if mc_val > best_mc:
                best_mc = mc_val
                best_mc_shift = shift

            all_val = float(np.max(ca))
            if all_val > best_all:
                best_all = all_val
                best_all_shift = shift

    final_joint = best_joint
    if use_segment_robust and best_rate_arrays is not None and cfg.segment_robust_weight > 0.0:
        m_all, m_mel, m_con, midi_shorter = best_rate_arrays
        seg_score = _segment_robust_score(
            a_all,
            a_mel,
            a_con,
            m_all,
            m_mel,
            m_con,
            best_joint_shift,
            best_lag,
            midi_shorter,
            cfg,
        )
        w_seg = cfg.segment_robust_weight
        final_joint = float((1.0 - w_seg) * best_joint + w_seg * seg_score)

    return JointAlignmentResult(
        joint_score=final_joint,
        joint_shift=best_joint_shift,
        mel_con_score=best_mc,
        mel_con_shift=best_mc_shift,
        all_shift=best_all_shift,
    )


def joint_corr_score(
    audio_feat: AudioImprovedFeatures,
    midi_feat: MidiImprovedFeatures,
    cfg: ImprovedConfig,
    rates: Optional[Sequence[float]] = None,
    use_segment_robust: bool = True,
) -> Tuple[float, int]:
    """Return best joint (similarity, pitch_shift) across all three cues."""
    res = joint_corr_details(
        audio_feat,
        midi_feat,
        cfg,
        rates=rates,
        use_segment_robust=use_segment_robust,
    )
    return res.joint_score, res.joint_shift


def slice_audio_windows_with_bounds(
    audio_feat: AudioImprovedFeatures,
    window_sec: float,
    hop_sec: float,
    max_windows: Optional[int],
    pooled_fps: float = FPS / POOL,
) -> List[Tuple[float, float, AudioImprovedFeatures]]:
    """Slice pooled audio features into overlapping windows with (start_sec, end_sec)."""
    total_frames = min(
        audio_feat.all_corr.shape[1],
        audio_feat.melody_corr.shape[1],
        audio_feat.melody_contrast.shape[1],
    )
    total_sec = total_frames / max(pooled_fps, 1e-8)
    win_frames = max(16, int(round(window_sec * pooled_fps)))
    hop_frames = max(8, int(round(hop_sec * pooled_fps)))

    if total_frames < int(win_frames * 1.25):
        return [(0.0, total_sec, audio_feat)]

    starts = list(range(0, max(total_frames - win_frames, 0) + 1, hop_frames))
    if starts[-1] + win_frames < total_frames:
        starts.append(total_frames - win_frames)

    if max_windows is not None and len(starts) > max_windows:
        idx = np.linspace(0, len(starts) - 1, max_windows, dtype=int)
        starts = [starts[i] for i in idx]

    windows: List[Tuple[float, float, AudioImprovedFeatures]] = []
    for st in starts:
        ed = st + win_frames
        windows.append(
            (
                st / pooled_fps,
                ed / pooled_fps,
                AudioImprovedFeatures(
                    all_corr=audio_feat.all_corr[:, st:ed],
                    melody_corr=audio_feat.melody_corr[:, st:ed],
                    melody_contrast=audio_feat.melody_contrast[:, st:ed],
                    dtw_chroma=audio_feat.dtw_chroma,
                ),
            )
        )
    return windows


def slice_audio_windows(
    audio_feat: AudioImprovedFeatures,
    window_sec: float,
    hop_sec: float,
    max_windows: int,
    pooled_fps: float = FPS / POOL,
) -> List[AudioImprovedFeatures]:
    """Slice pooled audio features into overlapping windows for multi-window voting."""
    return [
        wf
        for _, _, wf in slice_audio_windows_with_bounds(
            audio_feat,
            window_sec=window_sec,
            hop_sec=hop_sec,
            max_windows=max_windows,
            pooled_fps=pooled_fps,
        )
    ]


def window_vote_and_peak_scores(
    audio_feat: AudioImprovedFeatures,
    midi_feats: Dict[str, MidiImprovedFeatures],
    cfg: ImprovedConfig,
    pooled_fps: float = FPS / POOL,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute both confidence-weighted RRF votes and peak single-window Z-scores.

    - ``votes`` (higher=better): rewards sustained agreement across windows.
    - ``peak_z`` (higher=better): candidate's maximum within-window standardized
      standout score across all windows, rescuing long clips where the ZONE
      chorus only occupies 1-2 windows (e.g. 6s out of a 28s railway MAD).
    """
    windows = slice_audio_windows(
        audio_feat,
        window_sec=cfg.window_sec,
        hop_sec=cfg.window_hop_sec,
        max_windows=cfg.max_windows,
        pooled_fps=pooled_fps,
    )
    votes: Dict[str, float] = {name: 0.0 for name in midi_feats.keys()}
    peak_excess: Dict[str, float] = {name: 0.0 for name in midi_feats.keys()}
    if not windows or not midi_feats:
        return votes, peak_excess

    total_conf = 0.0
    fallback_votes: Dict[str, float] = {name: 0.0 for name in midi_feats.keys()}

    for w_feat in windows:
        w_scores = []
        for name, m_feat in midi_feats.items():
            res = joint_corr_details(
                w_feat,
                m_feat,
                cfg,
                rates=cfg.window_rates,
                use_segment_robust=False,
            )
            # Blend joint + melody-focused score per window to resist backing noise
            sim = 0.65 * res.joint_score + 0.35 * res.mel_con_score
            w_scores.append((name, sim))
        w_scores.sort(key=lambda x: x[1], reverse=True)

        sims = np.array([s for _, s in w_scores], dtype=np.float64)
        med_sim = float(np.median(sims))

        conf = max(float(w_scores[0][1]) - med_sim, 0.0) ** 2
        total_conf += conf

        for rank_idx, (name, sim) in enumerate(w_scores, start=1):
            rrf = 1.0 / (cfg.window_rrf_k + rank_idx) + (0.02 if rank_idx <= 3 else 0.0)
            votes[name] += conf * rrf
            fallback_votes[name] += rrf

            # Raw excess over window median (not divided by tiny noise MAD) avoids
            # inflating flat non-ZONE noise windows while preserving true chorus spikes.
            excess = max(float(sim) - med_sim, 0.0)
            if excess > peak_excess[name]:
                peak_excess[name] = excess

    if total_conf > 1e-12:
        return {name: v / total_conf for name, v in votes.items()}, peak_excess
    inv_n = 1.0 / len(windows)
    return {name: v * inv_n for name, v in fallback_votes.items()}, peak_excess


def window_vote_scores(
    audio_feat: AudioImprovedFeatures,
    midi_feats: Dict[str, MidiImprovedFeatures],
    cfg: ImprovedConfig,
    pooled_fps: float = FPS / POOL,
) -> Dict[str, float]:
    """Rank candidates per audio window with confidence-weighted RRF voting (higher=better)."""
    votes, _ = window_vote_and_peak_scores(audio_feat, midi_feats, cfg, pooled_fps=pooled_fps)
    return votes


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


def _collect_stage2_shifts(
    res: JointAlignmentResult,
    radius: int,
    allowed_shifts: set[int],
) -> List[int]:
    """Build multi-peak candidate shift set for Stage 2 DTW.

    Includes ``joint_shift +/- radius`` plus the melody+contrast peak and
    all-chroma peak so a fifth-harmonic ghost on ``all`` cannot lock out the
    true melody shift.
    """
    shifts: List[int] = []
    # Put Stage 1 center shift first so exact DTW ties preserve the Stage 1 shift.
    offsets = [0]
    for step in range(1, radius + 1):
        offsets.extend((-step, step))
    for d in offsets:
        s_wrapped = ((res.joint_shift + d + 6) % 12) - 6
        if s_wrapped in allowed_shifts and s_wrapped not in shifts:
            shifts.append(s_wrapped)
    for extra in (res.mel_con_shift, res.all_shift):
        if extra in allowed_shifts and extra not in shifts:
            shifts.append(extra)
    if not shifts:
        shifts.append(res.joint_shift)
    return shifts


def rank_query_improved(
    audio_feat: AudioImprovedFeatures,
    midi_feats: Dict[str, MidiImprovedFeatures],
    cfg: Optional[ImprovedConfig] = None,
    pooled_fps: float = FPS / POOL,
) -> Tuple[RankedList, Dict[str, Dict[str, float]]]:
    """Run the full two-stage improved matching pipeline for a single query.

    Returns:
      (ranked_list, diagnostics)
      where ``ranked_list`` is sorted lower-score-first ``[(name, score, shift), ...]``.
    """
    cfg = cfg or ImprovedConfig()
    if not midi_feats:
        return [], {}

    # --- Stage 1: Fast shared-FFT joint + melody-focused alignment over all candidates ---
    joint_raw: Dict[str, float] = {}
    mel_con_raw: Dict[str, float] = {}
    stage1_details: Dict[str, JointAlignmentResult] = {}

    for name, m_feat in midi_feats.items():
        res = joint_corr_details(audio_feat, m_feat, cfg, use_segment_robust=True)
        stage1_details[name] = res
        joint_raw[name] = res.joint_score
        mel_con_raw[name] = res.mel_con_score

    # --- Stage 1b: Confidence-weighted multi-window voting + peak-window Z-pooling ---
    need_win = (cfg.fuse_w_window > 0.0) or (cfg.fuse_w_peak_window > 0.0)
    if need_win:
        win_raw, peak_win_raw = window_vote_and_peak_scores(
            audio_feat, midi_feats, cfg, pooled_fps=pooled_fps
        )
    else:
        win_raw = {name: 0.0 for name in midi_feats.keys()}
        peak_win_raw = {name: 0.0 for name in midi_feats.keys()}

    z_joint = robust_zscore(joint_raw, higher_is_better=True)
    z_mc = robust_zscore(mel_con_raw, higher_is_better=True)
    z_win = (
        robust_zscore(win_raw, higher_is_better=True)
        if cfg.fuse_w_window > 0.0
        else {n: 0.0 for n in midi_feats}
    )
    z_peak = (
        robust_zscore(peak_win_raw, higher_is_better=True)
        if cfg.fuse_w_peak_window > 0.0
        else {n: 0.0 for n in midi_feats}
    )

    # Pre-rank for Stage 2 shortlisting (combines global, melody+contrast, window vote, and peak window)
    s1_denom = max(
        cfg.fuse_w_joint + cfg.fuse_w_mel_con + cfg.fuse_w_window + cfg.fuse_w_peak_window,
        1e-8,
    )
    s1_combined = {
        name: (
            cfg.fuse_w_joint * z_joint[name]
            + cfg.fuse_w_mel_con * z_mc[name]
            + cfg.fuse_w_window * z_win[name]
            + cfg.fuse_w_peak_window * z_peak[name]
        )
        / s1_denom
        for name in midi_feats.keys()
    }
    shortlist = sorted(s1_combined.keys(), key=lambda n: s1_combined[n])[: max(cfg.stage2_topk, 0)]

    # --- Stage 2: Targeted Multi-Shift Track-Weighted DTW + Local-Contrast DTW on top-K only ---
    dtw_raw: Dict[str, float] = {}
    dtw_con_raw: Dict[str, float] = {}
    dtw_shifts: Dict[str, int] = {}
    allowed_shifts = set(cfg.shifts)
    need_dtw = (cfg.fuse_w_dtw > 0.0 or cfg.fuse_w_dtw_contrast > 0.0) and bool(shortlist)

    if need_dtw:
        for name in shortlist:
            res = stage1_details[name]
            local_shifts = _collect_stage2_shifts(res, cfg.stage2_shift_radius, allowed_shifts)

            best_dtw = float("inf")
            best_con_dtw = float("inf")
            best_sh = res.joint_shift
            m_feat = midi_feats[name]

            for sh in local_shifts:
                if cfg.fuse_w_dtw > 0.0:
                    sc = subseq_dtw_score(audio_feat.dtw_chroma, m_feat.weighted_dtw, sh)
                    if sc < best_dtw:
                        best_dtw = sc
                        best_sh = sh
                if cfg.fuse_w_dtw_contrast > 0.0:
                    sc_c = subseq_dtw_score(audio_feat.melody_contrast, m_feat.melody_contrast, sh)
                    if sc_c < best_con_dtw:
                        best_con_dtw = sc_c
                        if cfg.fuse_w_dtw <= 0.0:
                            best_sh = sh

            if cfg.fuse_w_dtw > 0.0:
                dtw_raw[name] = best_dtw
            if cfg.fuse_w_dtw_contrast > 0.0:
                dtw_con_raw[name] = best_con_dtw
            dtw_shifts[name] = best_sh

    z_dtw = robust_zscore(dtw_raw, higher_is_better=False) if dtw_raw else {}
    z_dtw_con = robust_zscore(dtw_con_raw, higher_is_better=False) if dtw_con_raw else {}

    # --- Stage 3: Robust Z-score fusion ---
    final_rows: RankedList = []
    for name in midi_feats.keys():
        res = stage1_details[name]
        base = (
            cfg.fuse_w_joint * z_joint[name]
            + cfg.fuse_w_mel_con * z_mc[name]
            + cfg.fuse_w_window * z_win[name]
            + cfg.fuse_w_peak_window * z_peak[name]
        )
        dtw_term = (
            cfg.fuse_w_dtw * z_dtw[name]
            if name in z_dtw
            else cfg.fuse_w_dtw * cfg.outside_stage2_penalty
        )
        dtw_con_term = (
            cfg.fuse_w_dtw_contrast * z_dtw_con[name]
            if name in z_dtw_con
            else cfg.fuse_w_dtw_contrast * cfg.outside_stage2_penalty
        )
        score = base + dtw_term + dtw_con_term
        if name in dtw_shifts:
            shift = dtw_shifts[name]
        else:
            shift = res.mel_con_shift if z_mc[name] < z_joint[name] else res.joint_shift
        final_rows.append((name, float(score), int(shift)))

    final_rows.sort(key=lambda x: x[1])
    diagnostics = {
        "joint_raw": joint_raw,
        "mel_con_raw": mel_con_raw,
        "window_raw": win_raw,
        "peak_window_raw": peak_win_raw,
        "dtw_raw": dtw_raw,
        "dtw_contrast_raw": dtw_con_raw,
    }
    return final_rows, diagnostics


def analyze_timeline(
    audio_feat: AudioImprovedFeatures,
    midi_feats: Dict[str, MidiImprovedFeatures],
    cfg: Optional[ImprovedConfig] = None,
    window_sec: float = 6.0,
    hop_sec: float = 3.0,
    min_confidence: float = 0.0,
    merge_adjacent: bool = True,
    pooled_fps: float = FPS / POOL,
) -> List[TimelineSegment]:
    """Identify which ZONE arrange plays across sliding time windows (for medleys/collabs)."""
    cfg = cfg or ImprovedConfig()
    if not midi_feats:
        return []

    windows = slice_audio_windows_with_bounds(
        audio_feat,
        window_sec=window_sec,
        hop_sec=hop_sec,
        max_windows=None,
        pooled_fps=pooled_fps,
    )

    raw_segments: List[TimelineSegment] = []
    for st_sec, ed_sec, w_feat in windows:
        scored: List[Tuple[str, float, int]] = []
        for name, m_feat in midi_feats.items():
            res = joint_corr_details(
                w_feat,
                m_feat,
                cfg,
                rates=cfg.window_rates,
                use_segment_robust=False,
            )
            sim = 0.65 * res.joint_score + 0.35 * res.mel_con_score
            scored.append((name, sim, res.joint_shift))
        scored.sort(key=lambda x: x[1], reverse=True)

        med_sim = float(np.median([s for _, s, _ in scored]))
        top_name, top_sim, top_sh = scored[0]
        conf = max(top_sim - med_sim, 0.0)
        label = top_name if conf >= min_confidence else "(unknown / non-ZONE)"
        raw_segments.append(
            TimelineSegment(
                start_sec=st_sec,
                end_sec=ed_sec,
                name=label,
                shift=top_sh if label != "(unknown / non-ZONE)" else 0,
                confidence=conf,
                similarity=top_sim,
            )
        )

    if not merge_adjacent or len(raw_segments) <= 1:
        return raw_segments

    merged: List[TimelineSegment] = [raw_segments[0]]
    for seg in raw_segments[1:]:
        prev = merged[-1]
        if seg.name == prev.name and seg.shift == prev.shift:
            merged[-1] = TimelineSegment(
                start_sec=prev.start_sec,
                end_sec=seg.end_sec,
                name=prev.name,
                shift=prev.shift,
                confidence=max(prev.confidence, seg.confidence),
                similarity=max(prev.similarity, seg.similarity),
            )
        else:
            merged.append(seg)
    return merged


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
