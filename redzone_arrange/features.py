"""Feature extraction for MY-BEST (Top-K CQT), V3, and improved multi-track matching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import librosa
import numpy as np
import pretty_midi
from scipy import ndimage

from .config import CHROMA_FS, FPS, HOP_LENGTH, POOL, SR, TOP_K_PITCHES

DEFAULT_TRACK_WEIGHTS: Dict[str, float] = {
    "melody": 0.55,
    "chord": 0.25,
    "arpeggio": 0.0,
    "bass": 0.20,
}


@dataclass(frozen=True)
class MidiImprovedFeatures:
    """Multi-cue MIDI features separating melody from shared backing tracks."""

    weighted_corr: np.ndarray  # (12, T_pool) track-weighted full chroma
    melody_corr: np.ndarray  # (12, T_pool) pure Track-0 melody chroma
    melody_contrast: np.ndarray  # (12, T_pool) local-contrast melody chroma
    weighted_dtw: np.ndarray  # (12, T_full) frame-max normalized track-weighted chroma for DTW
    arpeggio_overlap: float = 0.0  # self-similarity of Track-0 melody to own Track-2 arpeggio (debias prior)
    base_bpm: float = 165.0  # template reference BPM from MIDI tempo map


@dataclass(frozen=True)
class AudioImprovedFeatures:
    """Multi-cue audio features aligned with MidiImprovedFeatures."""

    all_corr: np.ndarray  # (12, T_pool) harmonic CENS chroma
    melody_corr: np.ndarray  # (12, T_pool) melody-register (G3..G6) CQT chroma
    melody_contrast: np.ndarray  # (12, T_pool) local-contrast (chord-suppressed) melody chroma
    dtw_chroma: np.ndarray  # (12, T_full) Top-K masked CQT chroma for DTW reranking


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


def local_contrast_chroma(chroma: np.ndarray, win_frames: int = 33) -> np.ndarray:
    """Subtract a slow temporal moving average per pitch class and L2-normalize.

    This temporal high-pass filter suppresses:
      - slow-changing backing chords and sustained bass roots (~1-2 bars), and
      - static vocal-formant / EQ coloration across the clip,
    while preserving rapid melody pitch transitions (8th/16th notes).
    """
    chroma = np.nan_to_num(chroma, nan=0.0, posinf=0.0, neginf=0.0)
    if chroma.shape[1] < 4:
        return normalize_framewise(chroma)
    size = max(3, min(win_frames, chroma.shape[1]))
    local_mean = ndimage.uniform_filter1d(chroma, size=size, axis=1, mode="nearest")
    contrast = np.maximum(chroma - local_mean, 0.0)
    return normalize_framewise(contrast)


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


def trim_start_frame(
    total_frames: int,
    beat_times: np.ndarray,
    fs: float = FPS,
    roles: Optional[Dict[str, pretty_midi.Instrument]] = None,
) -> int:
    """Return frame index after the first 4 beats (1 bar) when a pickup bar exists.

    If ``roles`` is provided, only trims the first bar when backing tracks
    (chord/arpeggio/bass) actually start near or after ``beat_times[4]``.
    Songs whose full backing already begins at t=0 (e.g. ``MAR-MAID.mid``)
    are kept untrimmed so Bar 1 is preserved.
    """
    if beat_times.size >= 5:
        beat4_time = float(beat_times[4])
        if roles is not None:
            backing_starts = [
                min(n.start for n in inst.notes)
                for role, inst in roles.items()
                if role != "melody" and inst.notes
            ]
            if backing_starts and min(backing_starts) < 0.5 * beat4_time:
                return 0
        start = int(round(beat4_time * fs))
        if 0 <= start < total_frames - 8:
            return start
    return 0


def classify_midi_tracks(pm: pretty_midi.PrettyMIDI) -> Dict[str, pretty_midi.Instrument]:
    """Classify non-drum MIDI instruments into musical roles: melody, chord, arpeggio, bass.

    Previously, sorting tracks by 75th-percentile pitch mistakenly selected the
    high-register 16th-note arpeggio track (MIDI ~80-93) instead of the actual
    lead melody track (MIDI ~63-76). This classifier distinguishes roles using
    pitch register, note density (notes/sec), and note-overlap polyphony ratio.
    """
    non_drum = [inst for inst in pm.instruments if not inst.is_drum and inst.notes]
    if not non_drum:
        return {}

    # Files in the canonical format (redzone_arrange/midi_spec.py) name each track after its
    # role; trust that and leave out extra lines such as "sub" instead of guessing.
    named = {inst.name.strip().lower(): inst for inst in non_drum}
    if "melody" in named:
        return {r: named[r] for r in ("melody", "chord", "arpeggio", "bass") if r in named}

    if len(non_drum) == 1:
        return {"melody": non_drum[0]}

    stats = []
    for idx, inst in enumerate(non_drum):
        notes = sorted(inst.notes, key=lambda n: n.start)
        pitches = np.array([n.pitch for n in notes], dtype=np.float64)
        dur = max(max(n.end for n in notes) - notes[0].start, 1e-3)
        density = len(notes) / dur
        overlaps = sum(1 for a, b in zip(notes, notes[1:]) if b.start < a.end - 0.03)
        poly = overlaps / max(len(notes) - 1, 1)
        stats.append(
            {
                "idx": idx,
                "inst": inst,
                "med": float(np.median(pitches)),
                "density": density,
                "poly": poly,
                "n": len(notes),
            }
        )

    # 1. Bass: lowest median pitch register.
    bass = min(stats, key=lambda s: s["med"])
    rem = [s for s in stats if s["idx"] != bass["idx"]]
    if not rem:
        return {"melody": bass["inst"]}

    if len(rem) == 1:
        return {"melody": rem[0]["inst"], "bass": bass["inst"]}

    # 2. Arpeggio: fast monophonic/low-polyphony high-register figure.
    arp_cands = [s for s in rem if s["density"] >= 7.0 and s["poly"] < 0.35]
    arp = (
        max(arp_cands, key=lambda s: (s["med"], s["density"]))
        if arp_cands
        else max(rem, key=lambda s: s["med"])
    )
    rem = [s for s in rem if s["idx"] != arp["idx"]]

    if len(rem) >= 2:
        # 3. Chord vs Melody: chords have higher simultaneous note overlap and lower pitch.
        chord = max(rem, key=lambda s: (s["poly"], -s["med"]))
        mel_rem = [s for s in rem if s["idx"] != chord["idx"]]
        melody = max(mel_rem, key=lambda s: (s["med"], s["n"]))
        return {
            "melody": melody["inst"],
            "chord": chord["inst"],
            "arpeggio": arp["inst"],
            "bass": bass["inst"],
        }

    # 3 tracks total (e.g., melody + arpeggio + bass)
    return {
        "melody": rem[0]["inst"],
        "arpeggio": arp["inst"],
        "bass": bass["inst"],
    }


def select_melody_instrument(pm: pretty_midi.PrettyMIDI) -> Optional[pretty_midi.Instrument]:
    """Select the lead melody instrument (avoiding high-register arpeggios)."""
    roles = classify_midi_tracks(pm)
    return roles.get("melody")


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

    end_time = pm.get_end_time()
    n_frames = int(np.ceil(end_time * fs))
    if n_frames < 8:
        return None
    times = np.arange(n_frames, dtype=np.float64) / fs

    all_ch = all_pm.get_chroma(fs=fs, times=times)
    mel_ch = mel_inst.get_chroma(fs=fs, times=times)

    start = trim_start_frame(n_frames, pm.get_beats(), fs=fs)
    all_ch = all_ch[:, start:]
    mel_ch = mel_ch[:, start:]

    all_ch = ndimage.uniform_filter1d(all_ch, size=5, axis=1, mode="nearest")
    mel_ch = ndimage.uniform_filter1d(mel_ch, size=5, axis=1, mode="nearest")

    all_ch = pool_2d(normalize_framewise(all_ch), pool)
    mel_ch = pool_2d(normalize_framewise(mel_ch), pool)

    if all_ch.shape[1] < 8 or mel_ch.shape[1] < 8:
        return None

    total_frames = n_frames + 1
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
        fmin=librosa.note_to_hz("G3"),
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


# --- Improved multi-track / local-contrast feature extractors ---


def build_track_weighted_chroma(
    role_chromas: Dict[str, np.ndarray],
    track_weights: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Combine per-role chromas after individual track normalization.

    Normalizing each track individually prevents polyphonic chords (3-4 notes)
    and rapid 16th-note arpeggios from drowning out the monophonic melody track.
    """
    weights = track_weights or DEFAULT_TRACK_WEIGHTS
    acc: Optional[np.ndarray] = None
    total_w = 0.0

    for role, ch in role_chromas.items():
        w = float(weights.get(role, 0.15))
        if w <= 0.0:
            continue
        # Normalize each track by its active frame energy (L2) so single-note
        # melody frames match multi-note chord frames in energy before weighting.
        norm_ch = normalize_framewise(ch)
        if acc is None:
            acc = w * norm_ch
        else:
            acc = acc + w * norm_ch
        total_w += w

    if acc is None:
        raise ValueError("role_chromas must contain at least one positive-weight track")
    return acc / max(total_w, 1e-8)


def estimate_midi_base_bpm(pm: pretty_midi.PrettyMIDI, default_bpm: float = 165.0) -> float:
    """Return the dominant tempo (BPM) from a PrettyMIDI tempo map."""
    try:
        times, tempi = pm.get_tempo_changes()
    except Exception:
        return default_bpm
    if len(tempi) == 0:
        return default_bpm
    if len(tempi) == 1:
        val = float(tempi[0])
        return val if np.isfinite(val) and val > 10.0 else default_bpm
    end_t = max(float(pm.get_end_time()), float(times[-1]) + 1.0)
    best_bpm = float(tempi[0])
    best_dur = -1.0
    for idx, bpm in enumerate(tempi):
        t0 = float(times[idx])
        t1 = float(times[idx + 1]) if idx + 1 < len(times) else end_t
        dur = max(0.0, t1 - t0)
        if np.isfinite(bpm) and bpm > 10.0 and dur > best_dur:
            best_dur = dur
            best_bpm = float(bpm)
    return best_bpm


def extract_midi_improved(
    midi_path: str,
    fs: float = FPS,
    pool: int = POOL,
    track_weights: Optional[Dict[str, float]] = None,
    contrast_sec: float = 0.75,
) -> Optional[MidiImprovedFeatures]:
    """Extract track-balanced, melody-separated, and local-contrast MIDI features."""
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
    except Exception:
        return None

    roles = classify_midi_tracks(pm)
    if "melody" not in roles:
        return None

    end_time = pm.get_end_time()
    n_frames = int(np.floor(end_time * fs))
    if n_frames < 16:
        return None
    times = np.arange(n_frames, dtype=np.float64) / fs

    role_chromas = {role: inst.get_chroma(fs=fs, times=times) for role, inst in roles.items()}
    start = trim_start_frame(n_frames, pm.get_beats(), fs=fs, roles=roles)
    role_chromas = {role: ch[:, start:] for role, ch in role_chromas.items()}

    if role_chromas["melody"].shape[1] < 16:
        return None

    weighted_full = build_track_weighted_chroma(role_chromas, track_weights=track_weights)
    melody_full = role_chromas["melody"]

    # Stage 2 DTW chroma (full frame rate, frame-max normalized)
    weighted_dtw = frame_max_normalize(weighted_full)

    # Stage 1 correlation chromas (smoothed + pooled)
    w_smooth = ndimage.uniform_filter1d(weighted_full, size=5, axis=1, mode="nearest")
    m_smooth = ndimage.uniform_filter1d(melody_full, size=5, axis=1, mode="nearest")

    weighted_corr = pool_2d(normalize_framewise(w_smooth), pool)
    melody_corr = pool_2d(normalize_framewise(m_smooth), pool)

    if weighted_corr.shape[1] < 8 or melody_corr.shape[1] < 8:
        return None

    pooled_fps = fs / max(pool, 1)
    contrast_win = max(5, int(round(contrast_sec * pooled_fps)) | 1)
    melody_contrast = local_contrast_chroma(melody_corr, win_frames=contrast_win)

    # Measure Track-0 melody overlap with own Track-2 arpeggio (O(1) per MIDI, zero audio labels).
    # Tracks whose melody heavily coincides with shared 16th-note arpeggios (e.g. HINA/CHINESETEA)
    # otherwise act as false-positive magnets on arpeggio-only or backing-heavy audio.
    arp_overlap = 0.0
    if "arpeggio" in role_chromas:
        arp_s = ndimage.uniform_filter1d(role_chromas["arpeggio"], size=5, axis=1, mode="nearest")
        arp_corr = pool_2d(normalize_framewise(arp_s), pool)
        arp_con = local_contrast_chroma(arp_corr, win_frames=contrast_win)
        ov_len = min(melody_corr.shape[1], arp_corr.shape[1])
        if ov_len >= 4:
            s_m = float(np.mean(np.sum(melody_corr[:, :ov_len] * arp_corr[:, :ov_len], axis=0)))
            s_c = float(np.mean(np.sum(melody_contrast[:, :ov_len] * arp_con[:, :ov_len], axis=0)))
            arp_overlap = float((0.30 * s_m + 0.35 * s_c) / 0.65)

    return MidiImprovedFeatures(
        weighted_corr=weighted_corr,
        melody_corr=melody_corr,
        melody_contrast=melody_contrast,
        weighted_dtw=weighted_dtw,
        arpeggio_overlap=arp_overlap,
        base_bpm=estimate_midi_base_bpm(pm),
    )


def _hpss_harmonic_bandlimited(
    y: np.ndarray,
    sr: int = SR,
    n_fft: int = 2048,
    hop_length: int = HOP_LENGTH,
    fmax: float = 4500.0,
    kernel_size: int = 17,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Fast band-limited STFT HPSS restricted to musical frequencies (0..4500 Hz).

    Downstream 7-octave CQT (C1..B7) tops out at ~3951 Hz, so filtering only bins
    below 4500 Hz (~42% of STFT bins) with a 17-frame/bin median kernel yields ~5x
    faster harmonic separation while returning the harmonic magnitude spectrogram
    so `estimate_tuning` avoids a redundant second STFT.
    """
    if y.size < max(n_fft // 4, 64):
        return y, None
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    if D.shape[1] < 2:
        return y, None
    max_bin = min(D.shape[0], int(np.ceil(fmax * n_fft / float(sr))) + 16)
    D_sub = D[:max_bin]
    mag = np.abs(D_sub).astype(np.float32, copy=False)
    k = max(3, int(kernel_size) | 1)
    harm = ndimage.median_filter(mag, size=(1, k), mode="reflect")
    perc = ndimage.median_filter(mag, size=(k, 1), mode="reflect")
    h2 = harm * harm
    p2 = perc * perc
    denom = h2 + p2
    mask_h = np.divide(h2, denom, out=np.zeros_like(h2), where=denom > 1e-12)
    D_h = np.zeros_like(D)
    D_h[:max_bin] = D_sub * mask_h
    S_harm = np.zeros((D.shape[0], D.shape[1]), dtype=np.float32)
    S_harm[:max_bin] = mag * mask_h
    y_h = librosa.istft(D_h, hop_length=hop_length, n_fft=n_fft, length=len(y))
    return y_h, S_harm


def extract_audio_improved(
    y: np.ndarray,
    sr: int = SR,
    hop_length: int = HOP_LENGTH,
    pool: int = POOL,
    top_k: int = TOP_K_PITCHES,
    contrast_sec: float = 0.75,
) -> AudioImprovedFeatures:
    """Extract harmonic CENS, melody-register CQT, local-contrast melody, and DTW chroma.

    Computes band-limited HPSS once and reuses its harmonic STFT for tuning estimation.
    """
    y_h, s_harm = _hpss_harmonic_bandlimited(y, sr=sr, hop_length=hop_length)

    # Estimate tuning once (reusing harmonic STFT) and share the 7-octave CQT across all cues.
    if s_harm is not None:
        tuning = float(librosa.estimate_tuning(S=s_harm, sr=sr, bins_per_octave=36))
    else:
        tuning = float(librosa.estimate_tuning(y=y_h, sr=sr, bins_per_octave=36))
    c_full = np.abs(
        librosa.cqt(
            y=y_h,
            sr=sr,
            hop_length=hop_length,
            fmin=librosa.note_to_hz("C1"),
            n_bins=7 * 36,
            bins_per_octave=36,
            tuning=tuning,
        )
    )

    # 1. Full harmonic CENS (robust to timbre/arrangement variations)
    ch_all = librosa.feature.chroma_cens(C=c_full, sr=sr, hop_length=hop_length, bins_per_octave=36)

    # 2. Melody-register CQT (C4..B6, the lead melody register 63-76 plus its harmonics).
    #    Reuse exact bins [3*36 : 6*36] of c_full multiplied by the analytical pre-emphasis
    #    magnitude response |1 - 0.97 * exp(-j*2*pi*f/sr)|, eliminating a redundant 2nd CQT.
    c_mel_bins = c_full[3 * 36 : 6 * 36]
    mel_freqs = librosa.cqt_frequencies(
        3 * 36, fmin=librosa.note_to_hz("C4"), bins_per_octave=36
    ) * (2.0 ** (tuning / 36.0))
    omega = (2.0 * np.pi * mel_freqs) / float(sr)
    pre_gain = np.hypot(1.0 - 0.97 * np.cos(omega), 0.97 * np.sin(omega))
    ch_mel_raw = librosa.feature.chroma_cqt(
        C=c_mel_bins * pre_gain[:, None],
        sr=sr,
        hop_length=hop_length,
        bins_per_octave=36,
        fmin=librosa.note_to_hz("C4"),
        n_octaves=3,
    )
    ch_mel_raw = np.nan_to_num(ch_mel_raw, nan=0.0)

    # 3. MY-BEST style Top-K masked full-band CQT chroma for Stage 2 DTW reranking
    ch_cqt_full = librosa.feature.chroma_cqt(C=c_full, sr=sr, hop_length=hop_length, bins_per_octave=36)
    ch_cqt_full = np.nan_to_num(ch_cqt_full, nan=0.0)
    dtw_chroma = frame_max_normalize(filter_top_k_chroma(ch_cqt_full, k=top_k))

    # Smooth & pool Stage 1 correlation chromas
    ch_all_s = ndimage.uniform_filter1d(ch_all, size=5, axis=1, mode="nearest")
    ch_mel_s = ndimage.uniform_filter1d(ch_mel_raw, size=5, axis=1, mode="nearest")

    all_corr = pool_2d(normalize_framewise(ch_all_s), pool)
    melody_corr = pool_2d(normalize_framewise(ch_mel_s), pool)

    pooled_fps = (sr / hop_length) / max(pool, 1)
    contrast_win = max(5, int(round(contrast_sec * pooled_fps)) | 1)
    melody_contrast = local_contrast_chroma(melody_corr, win_frames=contrast_win)

    return AudioImprovedFeatures(
        all_corr=all_corr,
        melody_corr=melody_corr,
        melody_contrast=melody_contrast,
        dtw_chroma=dtw_chroma,
    )
