"""Improved two-stage RED ZONE matcher with All-Lag Block-Viterbi modulation tracking.

Key domain-driven improvements over MY-BEST + V3:
1. Joint multi-cue FFT alignment: weighted full chroma + true Track-0 melody chroma
   + local-contrast (chord-suppressed) melody chroma are fused in the frequency domain
   at the *exact same* (pitch_shift, tempo_rate, time_lag).
2. Exact All-Lag Block-Viterbi DP (v4 modulation resilience): partitions the shorter
   sequence into ~1.5s blocks, computes exact block cross-correlations across ALL
   global time lags L0 and all 12 pitch shifts in two batched IFFTs, and runs
   vectorized Viterbi DP over (block, shift) at every lag L0 simultaneously.
   - Non-modulating clips pay zero transition penalty and stay on a constant shift
     (exact equivalence to fixed-key matching).
   - Multi-modulating clips (e.g., 2-3 key changes in 6-16s) recover the true global
     time alignment and exact piecewise pitch-shift trajectory.
3. Parallel melody-focused (`mel+con`) All-Lag Viterbi tracking: prevents noisy or
   reharmonized backing tracks (e.g. railway MADs) from hijacking the pitch shift,
   and separates shared-backing RED ZONE families even across modulations.
4. Segment-robust alignment verification: blends full-path Viterbi similarity with
   top-(K-1)-of-K block emissions along the winning path so a localized 1-bar MAD
   SFX/cut does not ruin the true match.
5. Confidence-weighted multi-window audio voting + peak-window excess pooling:
   each sliding window also runs modulation-aware Block-Viterbi alignment.
6. Two-stage lightweight candidate shortlisting with multi-shift + de-modulated DTW:
   Stage 1 shortlists 52 -> K candidates; Stage 2 runs track-weighted + local-contrast
   subsequence DTW across local candidate shifts AND (when Viterbi detects a key
   change) on the piecewise de-modulated trajectory.
7. Robust Z-score fusion (upper-tail clip only) + timeline segmentation for medleys.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import fft

from .config import FPS, POOL
from .features import AudioImprovedFeatures, MidiImprovedFeatures
from .matching import stretch_2d, subseq_dtw_score

RankedList = List[Tuple[str, float, int]]


def group_members(names: Sequence[str], groups: Optional[Mapping[str, str]]) -> Dict[str, List[str]]:
    """Map each arrange label to its templates (a template without a label is its own label)."""
    members: Dict[str, List[str]] = {}
    for n in names:
        members.setdefault(groups.get(n, n) if groups else n, []).append(n)
    return members


@dataclass(frozen=True)
class JointAlignmentResult:
    """Alignment outputs extracted from a single shared-FFT pass over (rate, shift)."""

    joint_score: float
    joint_shift: int
    mel_con_score: float
    mel_con_shift: int
    all_shift: int
    modulation_shifts: Tuple[int, ...] = ()
    confirmed_modulation_shifts: Tuple[int, ...] = ()
    modulation_gain: float = 0.0
    midi_is_shorter: bool = True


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
    # Blend between full aligned path and top-(K-1)-of-K robust block mean
    segment_robust_weight: float = 0.35
    n_segments: int = 4
    # Modulation resilience (All-Lag Block-Viterbi DP)
    enable_modulation: bool = True
    modulation_penalty: float = 0.10
    modulation_display_min_gain: float = 0.05
    modulation_display_min_emit: float = 0.35
    viterbi_block_frames: int = 32  # ~1.5s per block at 21.53 fps
    viterbi_min_blocks: int = 3
    viterbi_max_blocks: int = 8
    # One-sided pure-MIDI hubness & template-length calibration (zero audio labels):
    # trims only extreme arpeggio-overlapping melodies (e.g. HINA/CHINESETEA/NATSU/KAGIYAMA)
    # and 2x-length templates (e.g. 24s PETAN/RED ZONE SHRINE) without boosting low-overlap tracks.
    hubness_arp_weight: float = 0.80
    hubness_length_weight: float = 0.02
    # Search space (full 12 semitones + wide tempo range for fast/slow 音MADs)
    shifts: Tuple[int, ...] = (-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5)
    rates: Tuple[float, ...] = (0.88, 0.92, 0.96, 1.00, 1.04, 1.08, 1.12)
    window_rates: Tuple[float, ...] = (0.90, 0.95, 1.00, 1.05, 1.10)
    # Stage 1b: multi-window audio voting
    window_sec: float = 6.0
    window_hop_sec: float = 3.0
    max_windows: int = 8
    window_rrf_k: int = 12
    # Short clips (<= ~12.2 s, shorter than one 8-bar loop) and short timeline windows use
    # looped circular template correlation so audio straddling the loop seam matches in one piece.
    circular_max_sec: float = 12.2
    # Stage 2: targeted top-K track-weighted DTW reranking (multi-peak + de-modulated)
    stage2_topk: int = 14
    stage2_shift_radius: int = 1
    # When several templates share one arrange label, DTW-rescore only its best few templates
    stage2_templates_per_label: int = 2
    # Stage 3: robust Z-score fusion weights (lower score = better match)
    fuse_w_joint: float = 0.28
    fuse_w_mel_con: float = 0.14
    fuse_w_window: float = 0.18
    fuse_w_peak_window: float = 0.14
    fuse_w_dtw: float = 0.16
    fuse_w_dtw_contrast: float = 0.10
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


def _choose_block_count(short_len: int, cfg: ImprovedConfig, max_blocks_override: Optional[int] = None) -> int:
    """Choose number of ~1.5s Viterbi blocks given the shorter sequence length."""
    if not cfg.enable_modulation or short_len < 18:
        return 1
    max_b = max_blocks_override if max_blocks_override is not None else cfg.viterbi_max_blocks
    max_feasible = max(1, short_len // 6)
    target = int(round(short_len / max(float(cfg.viterbi_block_frames), 1.0)))
    return max(min(cfg.viterbi_min_blocks, max_feasible), min(max_b, max_feasible, target))


def _rfft2_pitch_time(arr: np.ndarray, n_fft: int) -> np.ndarray:
    """Compute exact 2D half-spectrum: temporal RFFT + 12-point pitch DFT."""
    return fft.fft(fft.rfft(arr, n=n_fft, axis=-1), axis=-2)


def _get_stretched_midi(
    midi_feat: MidiImprovedFeatures,
    rate: float,
    cache: Optional[Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = (id(midi_feat), int(round(rate * 1000)))
    if cache is not None and key in cache:
        return cache[key]
    m_all = stretch_2d(midi_feat.weighted_corr, rate)
    m_mel = stretch_2d(midi_feat.melody_corr, rate)
    m_con = stretch_2d(midi_feat.melody_contrast, rate)
    mlen = min(m_all.shape[1], m_mel.shape[1], m_con.shape[1])
    res = (m_all[:, :mlen], m_mel[:, :mlen], m_con[:, :mlen])
    if cache is not None:
        cache[key] = res
    return res


def block_corr_joint_and_mc(
    a_all: np.ndarray,
    a_mel: np.ndarray,
    a_con: np.ndarray,
    m_all: np.ndarray,
    m_mel: np.ndarray,
    m_con: np.ndarray,
    n_blocks: int,
    cfg: ImprovedConfig,
    audio_fft_cache: Optional[Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    midi_fft_cache: Optional[Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    circular: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Compute exact per-block (E_joint, E_mc, E_all, blens, midi_is_shorter) across ALL lags L0.

    Uses 2D-FFT (12-point pitch DFT + temporal RFFT) with frequency-domain cue fusion
    so all 3 cues across all blocks and all 12 pitch shifts require only ONE batched
    2D inverse FFT call (stacking `all` and `mc`) and ZERO per-shift Python loops.
    When ``circular=True`` and audio is shorter than the template, correlates against
    two back-to-back copies of the template across all ``tm`` circular lags so clips
    straddling the loop seam align in one piece.

    Returns arrays of shape ``(n_blocks, len(cfg.shifts), n_valid)``.
    """
    ta = a_all.shape[1]
    tm_orig = m_all.shape[1]
    use_circ = bool(circular and ta <= tm_orig and tm_orig >= 4)
    tm = tm_orig * 2 if use_circ else tm_orig
    short_len = min(ta, tm)
    long_len = max(ta, tm)
    midi_is_shorter = False if use_circ else (tm <= ta)
    n_shifts = len(cfg.shifts)

    if short_len < 4 or n_shifts == 0:
        z = np.zeros((1, max(n_shifts, 1), 1), dtype=np.float64)
        return z, z, z, np.array([max(short_len, 1)], dtype=np.float64), midi_is_shorter

    n_valid = tm_orig if use_circ else (long_len - short_len + 1)
    n_fft = fft.next_fast_len(long_len)
    edges = np.linspace(0, short_len, n_blocks + 1, dtype=int)
    blens = np.diff(edges)
    max_blen = int(np.max(blens))

    def _batch_short_fft2(s_a: np.ndarray, s_m: np.ndarray, s_c: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sb = np.zeros((3, n_blocks, 12, max_blen), dtype=np.float64)
        for q in range(n_blocks):
            s0, s1 = int(edges[q]), int(edges[q + 1])
            bl = s1 - s0
            if bl > 0:
                sb[0, q, :, :bl] = s_a[:, s0:s1]
                sb[1, q, :, :bl] = s_m[:, s0:s1]
                sb[2, q, :, :bl] = s_c[:, s0:s1]
        fb = np.conj(_rfft2_pitch_time(sb, n_fft))
        return fb[0], fb[1], fb[2]

    if midi_is_shorter:
        a_key = (id(a_all), n_fft, 0)
        if audio_fft_cache is not None and a_key in audio_fft_cache:
            fl_a, fl_m, fl_c = audio_fft_cache[a_key]
        else:
            fl = _rfft2_pitch_time(np.stack((a_all, a_mel, a_con), axis=0), n_fft)
            fl_a, fl_m, fl_c = fl[0], fl[1], fl[2]
            if audio_fft_cache is not None:
                audio_fft_cache[a_key] = (fl_a, fl_m, fl_c)
        m_key = (id(m_all), n_fft, n_blocks)
        if midi_fft_cache is not None and m_key in midi_fft_cache:
            fs_a, fs_m, fs_c = midi_fft_cache[m_key]
        else:
            fs_a, fs_m, fs_c = _batch_short_fft2(m_all, m_mel, m_con)
            if midi_fft_cache is not None:
                midi_fft_cache[m_key] = (fs_a, fs_m, fs_c)
    else:
        m_key = (id(m_all), n_fft, -1 if use_circ else 0)
        if midi_fft_cache is not None and m_key in midi_fft_cache:
            fl_a, fl_m, fl_c = midi_fft_cache[m_key]
        else:
            if use_circ:
                m_stack = np.concatenate(
                    [np.stack((m_all, m_mel, m_con), axis=0), np.stack((m_all, m_mel, m_con), axis=0)],
                    axis=2,
                )
            else:
                m_stack = np.stack((m_all, m_mel, m_con), axis=0)
            fl = _rfft2_pitch_time(m_stack, n_fft)
            fl_a, fl_m, fl_c = fl[0], fl[1], fl[2]
            if midi_fft_cache is not None:
                midi_fft_cache[m_key] = (fl_a, fl_m, fl_c)
        a_key = (id(a_all), n_fft, n_blocks)
        if audio_fft_cache is not None and a_key in audio_fft_cache:
            fs_a, fs_m, fs_c = audio_fft_cache[a_key]
        else:
            fs_a, fs_m, fs_c = _batch_short_fft2(a_all, a_mel, a_con)
            if audio_fft_cache is not None:
                audio_fft_cache[a_key] = (fs_a, fs_m, fs_c)

    w_mc_raw = cfg.w_mel + cfg.w_contrast
    w_mc_denom = max(w_mc_raw, 1e-8)
    wm_n = cfg.w_mel / w_mc_denom
    wc_n = cfg.w_contrast / w_mc_denom
    w_sum = max(cfg.w_all + w_mc_raw, 1e-8)

    # Stack `all` and `mc` spectra into one batched 2D inverse FFT call across all blocks & shifts.
    spec_pair = np.empty((2, n_blocks, 12, fl_a.shape[-1]), dtype=np.complex128)
    np.multiply(fl_a[None, :, :], fs_a, out=spec_pair[0])
    np.multiply(fl_m[None, :, :], fs_m, out=spec_pair[1])
    spec_pair[1] *= wm_n
    spec_pair[1] += wc_n * (fl_c[None, :, :] * fs_c)

    raw_pair = fft.irfft(fft.ifft(spec_pair, axis=2), n=n_fft, axis=-1)  # (2, n_blocks, 12, n_fft)
    raw_all, raw_mc = raw_pair[0], raw_pair[1]

    shift_idx = np.array(
        [(sh % 12) if midi_is_shorter else ((-sh) % 12) for sh in cfg.shifts],
        dtype=np.intp,
    )

    E_all = np.empty((n_blocks, n_shifts, n_valid), dtype=np.float64)
    E_mc = np.empty((n_blocks, n_shifts, n_valid), dtype=np.float64)
    for q in range(n_blocks):
        s0 = int(edges[q])
        bl = int(blens[q])
        inv_b = 1.0 / max(bl, 1)
        E_all[q] = np.clip(raw_all[q, shift_idx, s0 : s0 + n_valid] * inv_b, -1.0, 1.0)
        E_mc[q] = np.clip(raw_mc[q, shift_idx, s0 : s0 + n_valid] * inv_b, -1.0, 1.0)

    E_joint = (cfg.w_all * E_all + w_mc_raw * E_mc) / w_sum
    return E_joint, E_mc, E_all, blens.astype(np.float64), midi_is_shorter


def _filter_confirmed_shift_path(
    path_shifts: Sequence[int],
    path_emits: Sequence[float],
    dom_shift: int,
    mod_gain: float,
    min_gain: float,
    min_emit: float,
) -> Tuple[int, ...]:
    """Return compressed shift trajectory only when modulation clearly beats constant-key."""
    if mod_gain < min_gain:
        return (int(dom_shift),)
    kept = [int(sh) for sh, em in zip(path_shifts, path_emits) if em >= min_emit]
    if not kept:
        return (int(dom_shift),)
    comp = [kept[0]]
    for sh in kept[1:]:
        if sh != comp[-1]:
            comp.append(sh)
    return tuple(comp)


def viterbi_all_lags(
    E: np.ndarray,
    shifts: Sequence[int],
    penalty: float,
    use_segment_robust: bool = False,
    segment_robust_weight: float = 0.35,
    backtrack: bool = True,
    min_display_gain: float = 0.05,
    min_display_emit: float = 0.35,
) -> Tuple[float, int, int, Tuple[int, ...], Tuple[int, ...], float]:
    """Exact vectorized Viterbi DP across all global time lags simultaneously.

    Returns:
      ``(best_score, dominant_shift, best_lag, path_shifts, confirmed_path, mod_gain)``
    """
    n_blocks, n_shifts, n_valid = E.shape
    if n_blocks == 1:
        flat_idx = int(np.argmax(E[0]))
        si, lag = divmod(flat_idx, n_valid)
        sh = int(shifts[si])
        return float(E[0, si, lag]), sh, int(lag), (sh,), (sh,), 0.0

    # Forward-only pass across all lags simultaneously (zero full-lag backpointer matrix!)
    dp = E[0].copy()  # (n_shifts, n_valid)
    for q in range(1, n_blocks):
        jump_val = np.max(dp, axis=0, keepdims=True) - penalty
        np.maximum(dp, jump_val, out=dp)
        dp += E[q]

    flat_idx = int(np.argmax(dp))
    last_si, best_lag = divmod(flat_idx, n_valid)
    raw_score = float(dp[last_si, best_lag]) / float(n_blocks)

    if not backtrack:
        sh = int(shifts[last_si])
        return raw_score, sh, int(best_lag), (sh,), (sh,), 0.0

    # Exact 1D Viterbi backtrack ONLY on the winning lag column (n_blocks x n_shifts)
    col = E[:, :, best_lag]  # (n_blocks, n_shifts)
    dp1 = col[0].copy()
    back1 = np.empty((n_blocks, n_shifts), dtype=np.int16)
    shift_arange = np.arange(n_shifts, dtype=np.int16)
    back1[0] = shift_arange
    for q in range(1, n_blocks):
        best_prev_idx = int(np.argmax(dp1))
        jump = dp1[best_prev_idx] - penalty
        stay = dp1 >= jump
        dp1 = col[q] + np.where(stay, dp1, jump)
        back1[q] = np.where(stay, shift_arange, best_prev_idx)

    path_idx = [0] * n_blocks
    curr = last_si
    for q in range(n_blocks - 1, -1, -1):
        path_idx[q] = curr
        curr = int(back1[q, curr])

    path_shifts = tuple(int(shifts[i]) for i in path_idx)
    path_emits = [float(col[q, path_idx[q]]) for q in range(n_blocks)]
    n_switches = sum(1 for a, b in zip(path_idx, path_idx[1:]) if a != b)

    # Compare Viterbi path against best constant-shift mean at the same winning lag
    best_const_score = float(np.max(np.mean(E[:, :, best_lag], axis=0)))
    mod_gain = max(0.0, raw_score - best_const_score)

    # Dominant shift: highest total emission weight across blocks along the path
    shift_weight: Dict[int, float] = {}
    for sh, em in zip(path_shifts, path_emits):
        shift_weight[sh] = shift_weight.get(sh, 0.0) + max(em, 0.0) + 1e-6
    dom_shift = max(shift_weight.items(), key=lambda x: x[1])[0]

    confirmed_path = _filter_confirmed_shift_path(
        path_shifts,
        path_emits,
        dom_shift,
        mod_gain,
        min_gain=min_display_gain,
        min_emit=min_display_emit,
    )

    final_score = raw_score
    if use_segment_robust and segment_robust_weight > 0.0 and n_blocks >= 3:
        sorted_emits = sorted(path_emits)
        rob_emit = float(np.mean(sorted_emits[1:]))
        rob_score = rob_emit - (penalty * n_switches) / float(n_blocks)
        final_score = float((1.0 - segment_robust_weight) * raw_score + segment_robust_weight * rob_score)

    return final_score, int(dom_shift), int(best_lag), path_shifts, confirmed_path, float(mod_gain)


def apply_piecewise_shift(
    chroma: np.ndarray,
    block_shifts: Sequence[int],
    negate: bool = False,
) -> np.ndarray:
    """Apply per-block circular pitch shifts to a ``(12, T)`` chroma matrix.

    Used in Stage 2 DTW to de-modulate a multi-key audio clip (``negate=True`` when
    audio was partitioned) or modulate the MIDI loop (``negate=False`` when MIDI was
    partitioned) along the recovered Viterbi shift trajectory.
    """
    n_blocks = len(block_shifts)
    total_frames = chroma.shape[1]
    if n_blocks <= 1 or total_frames == 0:
        sh = -int(block_shifts[0]) if (n_blocks == 1 and negate) else (int(block_shifts[0]) if n_blocks == 1 else 0)
        return np.roll(chroma, sh % 12, axis=0) if (sh % 12) != 0 else chroma

    out = np.empty_like(chroma)
    edges = np.linspace(0, total_frames, n_blocks + 1, dtype=int)
    for q, sh in enumerate(block_shifts):
        s0, s1 = int(edges[q]), int(edges[q + 1])
        if s1 <= s0:
            continue
        r = (-int(sh) if negate else int(sh)) % 12
        out[:, s0:s1] = np.roll(chroma[:, s0:s1], r, axis=0) if r != 0 else chroma[:, s0:s1]
    return out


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

    seg_means.sort()
    return float(np.mean(seg_means[1:]))


def joint_corr_details(
    audio_feat: AudioImprovedFeatures,
    midi_feat: MidiImprovedFeatures,
    cfg: ImprovedConfig,
    rates: Optional[Sequence[float]] = None,
    use_segment_robust: bool = True,
    max_blocks_override: Optional[int] = None,
    audio_fft_cache: Optional[Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    midi_fft_cache: Optional[Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    stretched_cache: Optional[Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    need_all_shift: bool = True,
    circular: bool = False,
) -> JointAlignmentResult:
    """Compute modulation-aware All-Lag Block-Viterbi joint, mel+con, and all-chroma peaks."""
    rate_grid = rates if rates is not None else cfg.rates

    alen = min(
        audio_feat.all_corr.shape[1],
        audio_feat.melody_corr.shape[1],
        audio_feat.melody_contrast.shape[1],
    )
    a_all = audio_feat.all_corr if audio_feat.all_corr.shape[1] == alen else audio_feat.all_corr[:, :alen]
    a_mel = audio_feat.melody_corr if audio_feat.melody_corr.shape[1] == alen else audio_feat.melody_corr[:, :alen]
    a_con = (
        audio_feat.melody_contrast
        if audio_feat.melody_contrast.shape[1] == alen
        else audio_feat.melody_contrast[:, :alen]
    )

    best_joint = -1e9
    best_joint_shift = 0
    best_joint_path: Tuple[int, ...] = (0,)
    best_confirmed_path: Tuple[int, ...] = (0,)
    best_mod_gain = 0.0
    best_midi_shorter = True
    best_fixed_lag = 0
    best_fixed_rate_arrays: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = None

    best_mc = -1e9
    best_mc_shift = 0

    best_all = -1e9
    best_all_shift = 0

    for rate in rate_grid:
        m_all, m_mel, m_con = _get_stretched_midi(midi_feat, rate, stretched_cache)
        mlen = m_all.shape[1]

        n_blocks = _choose_block_count(
            alen if (circular and alen <= mlen) else min(alen, mlen),
            cfg,
            max_blocks_override=max_blocks_override,
        )
        E_joint, E_mc, E_all, blens, midi_shorter = block_corr_joint_and_mc(
            a_all,
            a_mel,
            a_con,
            m_all,
            m_mel,
            m_con,
            n_blocks,
            cfg,
            audio_fft_cache=audio_fft_cache,
            midi_fft_cache=midi_fft_cache,
            circular=circular,
        )

        # 1. Exact All-Lag Block-Viterbi on joint cues
        vj_score, vj_shift, vj_lag, vj_path, vj_conf, vj_gain = viterbi_all_lags(
            E_joint,
            cfg.shifts,
            penalty=cfg.modulation_penalty,
            use_segment_robust=(use_segment_robust and n_blocks >= 3),
            segment_robust_weight=cfg.segment_robust_weight,
            backtrack=True,
            min_display_gain=cfg.modulation_display_min_gain,
            min_display_emit=cfg.modulation_display_min_emit,
        )
        if vj_score > best_joint:
            best_joint = vj_score
            best_joint_shift = vj_shift
            best_joint_path = vj_path
            best_confirmed_path = vj_conf
            best_mod_gain = vj_gain
            best_midi_shorter = midi_shorter
            best_fixed_lag = vj_lag
            if n_blocks == 1:
                best_fixed_rate_arrays = (m_all, m_mel, m_con, midi_shorter)

        # 2. Exact All-Lag Block-Viterbi on melody+contrast cues
        vmc_score, vmc_shift, _, _, _, _ = viterbi_all_lags(
            E_mc,
            cfg.shifts,
            penalty=cfg.modulation_penalty,
            use_segment_robust=False,
            backtrack=False,
        )
        if vmc_score > best_mc:
            best_mc = vmc_score
            best_mc_shift = vmc_shift

        # 3. Fixed-shift all-chroma peak (weighted mean across blocks = exact full-clip corr)
        if need_all_shift:
            bw = blens / max(float(np.sum(blens)), 1.0)
            full_all = np.tensordot(bw, E_all, axes=(0, 0))  # (n_shifts, n_valid)
            all_flat = int(np.argmax(full_all))
            all_si = all_flat // full_all.shape[1]
            all_val = float(full_all.flat[all_flat])
            if all_val > best_all:
                best_all = all_val
                best_all_shift = int(cfg.shifts[all_si])

    # Fallback segment-robust check when modulation is disabled (n_blocks == 1)
    final_joint = best_joint
    if (
        not cfg.enable_modulation
        and use_segment_robust
        and best_fixed_rate_arrays is not None
        and cfg.segment_robust_weight > 0.0
    ):
        m_all, m_mel, m_con, midi_shorter = best_fixed_rate_arrays
        seg_score = _segment_robust_score(
            a_all,
            a_mel,
            a_con,
            m_all,
            m_mel,
            m_con,
            best_joint_shift,
            best_fixed_lag,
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
        modulation_shifts=best_joint_path,
        confirmed_modulation_shifts=best_confirmed_path,
        modulation_gain=best_mod_gain,
        midi_is_shorter=best_midi_shorter,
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


def compute_hubness_penalties(
    midi_feats: Dict[str, MidiImprovedFeatures],
    cfg: ImprovedConfig,
    groups: Optional[Mapping[str, str]] = None,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute one-sided per-MIDI calibration penalties (pen_joint, pen_mc) from MIDI metadata only.

    - Arpeggio-overlap excess: penalizes only MIDIs above the 75th percentile of Track-0 melody
      overlap with their own Track-2 arpeggio (prevents arpeggio-only false-positive hijacking).
    - Length excess: mildly penalizes templates significantly longer than the median (e.g. 24s vs 11.6s)
      to neutralize extreme-value multiple-lag bias on short clips. With ``groups`` the median is
      taken over each arrange's shortest template, so extra long section templates of some arranges
      do not shift the reference length of all the others.
    """
    names = list(midi_feats.keys())
    pen_joint: Dict[str, float] = {n: 0.0 for n in names}
    pen_mc: Dict[str, float] = {n: 0.0 for n in names}
    if len(names) < 4:
        return pen_joint, pen_mc

    w_mc_frac = (cfg.w_mel + cfg.w_contrast) / max(cfg.w_all + cfg.w_mel + cfg.w_contrast, 1e-8)

    if cfg.hubness_arp_weight > 0.0:
        ovs = [float(midi_feats[n].arpeggio_overlap) for n in names if midi_feats[n].arpeggio_overlap > 0.0]
        if len(ovs) >= 4:
            q75 = float(np.percentile(ovs, 75))
            for n in names:
                ex = max(0.0, float(midi_feats[n].arpeggio_overlap) - q75)
                if ex > 0.0:
                    pen_mc[n] += cfg.hubness_arp_weight * ex
                    pen_joint[n] += w_mc_frac * cfg.hubness_arp_weight * ex

    if cfg.hubness_length_weight > 0.0:
        lengths = [
            min(float(midi_feats[n].weighted_corr.shape[1]) for n in ms)
            for ms in group_members(names, groups).values()
        ]
        med_len = max(float(np.median(lengths)), 1.0)
        for n in names:
            ex_len = max(0.0, float(np.log2(midi_feats[n].weighted_corr.shape[1] / med_len)))
            if ex_len > 0.0:
                p_len = cfg.hubness_length_weight * ex_len
                pen_mc[n] += p_len
                pen_joint[n] += p_len

    return pen_joint, pen_mc


def window_vote_and_peak_scores(
    audio_feat: AudioImprovedFeatures,
    midi_feats: Dict[str, MidiImprovedFeatures],
    cfg: ImprovedConfig,
    pooled_fps: float = FPS / POOL,
    groups: Optional[Mapping[str, str]] = None,
    stretched_cache: Optional[Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    midi_fft_cache: Optional[Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute both confidence-weighted RRF votes and peak single-window excess scores.

    Each window runs modulation-aware Block-Viterbi (capped at 3 blocks = ~2s each)
    so windows straddling a mid-clip key modulation remain accurate without heavy overhead.
    With ``groups`` (template -> arrange label), each window ranks labels by their best template,
    so variants of one arrange neither split its votes nor crowd out other arranges.
    """
    members = group_members(list(midi_feats.keys()), groups)
    windows = slice_audio_windows(
        audio_feat,
        window_sec=cfg.window_sec,
        hop_sec=cfg.window_hop_sec,
        max_windows=cfg.max_windows,
        pooled_fps=pooled_fps,
    )
    votes: Dict[str, float] = {label: 0.0 for label in members}
    peak_excess: Dict[str, float] = {label: 0.0 for label in members}
    if not windows or not midi_feats:
        return votes, peak_excess

    pen_joint, pen_mc = compute_hubness_penalties(midi_feats, cfg, groups)
    total_conf = 0.0
    fallback_votes: Dict[str, float] = {label: 0.0 for label in members}
    st_cache = stretched_cache if stretched_cache is not None else {}
    m_fft_cache = midi_fft_cache if midi_fft_cache is not None else {}

    for w_feat in windows:
        w_audio_cache: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        t_sims: Dict[str, float] = {}
        for name, m_feat in midi_feats.items():
            res = joint_corr_details(
                w_feat,
                m_feat,
                cfg,
                rates=cfg.window_rates,
                use_segment_robust=False,
                max_blocks_override=3,
                audio_fft_cache=w_audio_cache,
                midi_fft_cache=m_fft_cache,
                stretched_cache=st_cache,
                need_all_shift=False,
            )
            t_sims[name] = 0.65 * (res.joint_score - pen_joint[name]) + 0.35 * (res.mel_con_score - pen_mc[name])
        w_scores = [(label, max(t_sims[n] for n in ms)) for label, ms in members.items()]
        w_scores.sort(key=lambda x: x[1], reverse=True)

        sims = np.array([s for _, s in w_scores], dtype=np.float64)
        med_sim = float(np.median(sims))

        conf = max(float(w_scores[0][1]) - med_sim, 0.0) ** 2
        total_conf += conf

        for rank_idx, (name, sim) in enumerate(w_scores, start=1):
            rrf = 1.0 / (cfg.window_rrf_k + rank_idx) + (0.02 if rank_idx <= 3 else 0.0)
            votes[name] += conf * rrf
            fallback_votes[name] += rrf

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
    """Convert raw scores into lower-is-better robust Z-scores (upper-tail clip only)."""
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
    """Build multi-peak candidate shift set for Stage 2 DTW."""
    shifts: List[int] = []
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
    groups: Optional[Mapping[str, str]] = None,
    stretched_cache: Optional[Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    midi_fft_cache: Optional[Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> Tuple[RankedList, Dict[str, Dict[str, float]]]:
    """Run the full two-stage modulation-aware matching pipeline for a single query.

    ``groups`` maps template names to arrange labels. Each label is scored by its best
    template, so the ranking and the robust Z-scores are over arranges, not templates;
    without it every template is its own label (the original behaviour).

    Returns:
      (ranked_list, diagnostics)
      where ``ranked_list`` is sorted lower-score-first ``[(label, score, shift), ...]``.
    """
    cfg = cfg or ImprovedConfig()
    if not midi_feats:
        return [], {}
    members = group_members(list(midi_feats.keys()), groups)

    # --- Stage 1: Exact All-Lag Block-Viterbi joint + melody-focused alignment ---
    pen_joint, pen_mc = compute_hubness_penalties(midi_feats, cfg, groups)
    t_joint: Dict[str, float] = {}
    t_mc: Dict[str, float] = {}
    t_details: Dict[str, JointAlignmentResult] = {}
    audio_fft_cache: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if midi_fft_cache is None:
        midi_fft_cache = {}
    if stretched_cache is None:
        stretched_cache = {}
    use_circular = (
        cfg.circular_max_sec > 0.0
        and audio_feat.all_corr.shape[1] <= int(round(cfg.circular_max_sec * pooled_fps))
    )

    for name, m_feat in midi_feats.items():
        res = joint_corr_details(
            audio_feat,
            m_feat,
            cfg,
            use_segment_robust=True,
            audio_fft_cache=audio_fft_cache,
            midi_fft_cache=midi_fft_cache,
            stretched_cache=stretched_cache,
            circular=use_circular,
        )
        t_details[name] = res
        t_joint[name] = res.joint_score - pen_joint[name]
        t_mc[name] = res.mel_con_score - pen_mc[name]

    # Per label: best template by joint score (its alignment details stand for the label)
    joint_raw: Dict[str, float] = {}
    mel_con_raw: Dict[str, float] = {}
    stage1_details: Dict[str, JointAlignmentResult] = {}
    best_template: Dict[str, str] = {}
    for label, ms in members.items():
        rep = max(ms, key=lambda n: t_joint[n])
        best_template[label] = rep
        stage1_details[label] = t_details[rep]
        joint_raw[label] = t_joint[rep]
        mel_con_raw[label] = max(t_mc[n] for n in ms)

    # --- Stage 1b: Confidence-weighted multi-window voting + peak-window excess pooling ---
    need_win = (cfg.fuse_w_window > 0.0) or (cfg.fuse_w_peak_window > 0.0)
    if need_win:
        win_raw, peak_win_raw = window_vote_and_peak_scores(
            audio_feat,
            midi_feats,
            cfg,
            pooled_fps=pooled_fps,
            groups=groups,
            stretched_cache=stretched_cache,
            midi_fft_cache=midi_fft_cache,
        )
    else:
        win_raw = {label: 0.0 for label in members}
        peak_win_raw = {label: 0.0 for label in members}

    z_joint = robust_zscore(joint_raw, higher_is_better=True)
    z_mc = robust_zscore(mel_con_raw, higher_is_better=True)
    z_win = (
        robust_zscore(win_raw, higher_is_better=True)
        if cfg.fuse_w_window > 0.0
        else {n: 0.0 for n in members}
    )
    z_peak = (
        robust_zscore(peak_win_raw, higher_is_better=True)
        if cfg.fuse_w_peak_window > 0.0
        else {n: 0.0 for n in members}
    )

    # Pre-rank for Stage 2 shortlisting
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
        for name in members
    }
    shortlist = sorted(s1_combined.keys(), key=lambda n: s1_combined[n])[: max(cfg.stage2_topk, 0)]

    # --- Stage 2: Multi-Shift + De-Modulated Track-Weighted & Local-Contrast DTW ---
    dtw_raw: Dict[str, float] = {}
    dtw_con_raw: Dict[str, float] = {}
    dtw_shifts: Dict[str, int] = {}
    allowed_shifts = set(cfg.shifts)
    need_dtw = (cfg.fuse_w_dtw > 0.0 or cfg.fuse_w_dtw_contrast > 0.0) and bool(shortlist)

    def _template_dtw(name: str) -> Tuple[float, float, int]:
        res = t_details[name]
        local_shifts = _collect_stage2_shifts(res, cfg.stage2_shift_radius, allowed_shifts)

        best_dtw = float("inf")
        best_con_dtw = float("inf")
        best_sh = res.joint_shift
        m_feat = midi_feats[name]
        m_dtw = (
            np.concatenate([m_feat.weighted_dtw, m_feat.weighted_dtw], axis=1)
            if (use_circular and audio_feat.dtw_chroma.shape[1] <= m_feat.weighted_dtw.shape[1])
            else m_feat.weighted_dtw
        )
        m_con = (
            np.concatenate([m_feat.melody_contrast, m_feat.melody_contrast], axis=1)
            if (use_circular and audio_feat.melody_contrast.shape[1] <= m_feat.melody_contrast.shape[1])
            else m_feat.melody_contrast
        )

        for sh in local_shifts:
            if cfg.fuse_w_dtw > 0.0:
                sc = subseq_dtw_score(audio_feat.dtw_chroma, m_dtw, sh)
                if sc < best_dtw:
                    best_dtw = sc
                    best_sh = sh
            if cfg.fuse_w_dtw_contrast > 0.0:
                sc_c = subseq_dtw_score(audio_feat.melody_contrast, m_con, sh)
                if sc_c < best_con_dtw:
                    best_con_dtw = sc_c
                    if cfg.fuse_w_dtw <= 0.0:
                        best_sh = sh

        # When Viterbi detected mid-clip modulation, also score the piecewise de-modulated
        # trajectory (with a tiny per-switch regularization so unmodulated paths aren't hurt).
        if cfg.enable_modulation and len(set(res.modulation_shifts)) > 1:
            n_sw = sum(
                1
                for a, b in zip(res.modulation_shifts, res.modulation_shifts[1:])
                if a != b
            )
            dtw_mod_reg = 0.015 * n_sw
            if res.midi_is_shorter:
                if cfg.fuse_w_dtw > 0.0:
                    m_dtw_mod = apply_piecewise_shift(
                        m_feat.weighted_dtw, res.modulation_shifts, negate=False
                    )
                    sc_m = subseq_dtw_score(audio_feat.dtw_chroma, m_dtw_mod, shift=0) + dtw_mod_reg
                    if sc_m < best_dtw:
                        best_dtw = sc_m
                        best_sh = res.joint_shift
                if cfg.fuse_w_dtw_contrast > 0.0:
                    m_con_mod = apply_piecewise_shift(
                        m_feat.melody_contrast, res.modulation_shifts, negate=False
                    )
                    sc_cm = subseq_dtw_score(audio_feat.melody_contrast, m_con_mod, shift=0) + dtw_mod_reg
                    if sc_cm < best_con_dtw:
                        best_con_dtw = sc_cm
            else:
                if cfg.fuse_w_dtw > 0.0:
                    a_dtw_demod = apply_piecewise_shift(
                        audio_feat.dtw_chroma, res.modulation_shifts, negate=True
                    )
                    sc_m = subseq_dtw_score(a_dtw_demod, m_dtw, shift=0) + dtw_mod_reg
                    if sc_m < best_dtw:
                        best_dtw = sc_m
                        best_sh = res.joint_shift
                if cfg.fuse_w_dtw_contrast > 0.0:
                    a_con_demod = apply_piecewise_shift(
                        audio_feat.melody_contrast, res.modulation_shifts, negate=True
                    )
                    sc_cm = subseq_dtw_score(a_con_demod, m_con, shift=0) + dtw_mod_reg
                    if sc_cm < best_con_dtw:
                        best_con_dtw = sc_cm
        return best_dtw, best_con_dtw, best_sh

    if need_dtw:
        for label in shortlist:
            ranked_t = sorted(members[label], key=lambda n: t_joint[n] + t_mc[n], reverse=True)
            best_dtw, best_con_dtw, best_sh = float("inf"), float("inf"), stage1_details[label].joint_shift
            for name in ranked_t[: max(cfg.stage2_templates_per_label, 1)]:
                d, c, sh = _template_dtw(name)
                if d < best_dtw or (cfg.fuse_w_dtw <= 0.0 and c < best_con_dtw):
                    best_sh = sh
                best_dtw = min(best_dtw, d)
                best_con_dtw = min(best_con_dtw, c)
            if cfg.fuse_w_dtw > 0.0:
                dtw_raw[label] = best_dtw
            if cfg.fuse_w_dtw_contrast > 0.0:
                dtw_con_raw[label] = best_con_dtw
            dtw_shifts[label] = best_sh

    z_dtw = robust_zscore(dtw_raw, higher_is_better=False) if dtw_raw else {}
    z_dtw_con = robust_zscore(dtw_con_raw, higher_is_better=False) if dtw_con_raw else {}

    # --- Stage 3: Robust Z-score fusion ---
    final_rows: RankedList = []
    for name in members:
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
        "modulation_paths": {name: res.modulation_shifts for name, res in stage1_details.items()},
        "confirmed_modulation_paths": {
            name: res.confirmed_modulation_shifts for name, res in stage1_details.items()
        },
        "best_template": best_template,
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
    groups: Optional[Mapping[str, str]] = None,
    stretched_cache: Optional[Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    midi_fft_cache: Optional[Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> List[TimelineSegment]:
    """Identify which ZONE arrange plays across sliding time windows (for medleys/collabs).

    With ``groups`` (template -> arrange label) each window ranks labels by their best template.
    """
    cfg = cfg or ImprovedConfig()
    if not midi_feats:
        return []
    members = group_members(list(midi_feats.keys()), groups)

    windows = slice_audio_windows_with_bounds(
        audio_feat,
        window_sec=window_sec,
        hop_sec=hop_sec,
        max_windows=None,
        pooled_fps=pooled_fps,
    )

    pen_joint, pen_mc = compute_hubness_penalties(midi_feats, cfg, groups)
    if midi_fft_cache is None:
        midi_fft_cache = {}
    if stretched_cache is None:
        stretched_cache = {}
    raw_segments: List[TimelineSegment] = []
    use_circular = cfg.circular_max_sec > 0.0 and window_sec <= cfg.circular_max_sec
    for st_sec, ed_sec, w_feat in windows:
        w_audio_cache: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        scored: List[Tuple[str, float, int]] = []
        for name, m_feat in midi_feats.items():
            res = joint_corr_details(
                w_feat,
                m_feat,
                cfg,
                rates=cfg.window_rates,
                use_segment_robust=False,
                max_blocks_override=3,
                audio_fft_cache=w_audio_cache,
                midi_fft_cache=midi_fft_cache,
                stretched_cache=stretched_cache,
                need_all_shift=False,
                circular=use_circular,
            )
            sim = 0.65 * (res.joint_score - pen_joint[name]) + 0.35 * (res.mel_con_score - pen_mc[name])
            scored.append((name, sim, res.joint_shift))
        if groups:
            t_best = {n: (sim, sh) for n, sim, sh in scored}
            scored = []
            for label, ms in members.items():
                rep = max(ms, key=lambda n: t_best[n][0])
                scored.append((label, t_best[rep][0], t_best[rep][1]))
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
    arrays["__arp_overlap__"] = np.array(
        [float(midi_feats[n].arpeggio_overlap) for n in names], dtype=np.float32
    )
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
    arp_ovs = data["__arp_overlap__"] if "__arp_overlap__" in data else np.zeros(len(names))
    out: Dict[str, MidiImprovedFeatures] = {}
    for idx, name in enumerate(names):
        out[name] = MidiImprovedFeatures(
            weighted_corr=data[f"w_{idx}"].astype(np.float64),
            melody_corr=data[f"m_{idx}"].astype(np.float64),
            melody_contrast=data[f"c_{idx}"].astype(np.float64),
            weighted_dtw=data[f"d_{idx}"].astype(np.float64),
            arpeggio_overlap=float(arp_ovs[idx]),
        )
    return out
