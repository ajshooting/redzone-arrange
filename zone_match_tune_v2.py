import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import pretty_midi
from scipy import ndimage

from redzone_arrange.config import (
    DEFAULT_AUDIO_GLOB as AUDIO_GLOB,
    DEFAULT_MIDI_GLOB as MIDI_GLOB,
    FPS,
    HOP_LENGTH,
    SR,
    resolve_audio_paths,
    resolve_midi_paths,
)
from redzone_arrange.labels import infer_label

TEMPORAL_POOL = 3
PREFILTER_K = 18


@dataclass(frozen=True)
class Strategy:
    name: str
    w_chroma: float
    w_contour: float


def normalize_framewise(chroma: np.ndarray) -> np.ndarray:
    chroma = np.nan_to_num(chroma, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(chroma, axis=0, keepdims=True)
    return chroma / np.maximum(norms, 1e-8)


def prepare_chroma(chroma: np.ndarray) -> np.ndarray:
    chroma = normalize_framewise(chroma)
    chroma = ndimage.uniform_filter1d(chroma, size=5, axis=1, mode="nearest")
    if TEMPORAL_POOL > 1 and chroma.shape[1] >= TEMPORAL_POOL * 8:
        usable = (chroma.shape[1] // TEMPORAL_POOL) * TEMPORAL_POOL
        chroma = chroma[:, :usable]
        chroma = np.median(chroma.reshape(12, -1, TEMPORAL_POOL), axis=2)
    return normalize_framewise(chroma)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def chroma_histogram(chroma: np.ndarray) -> np.ndarray:
    h = np.mean(chroma, axis=1)
    s = float(np.sum(h))
    if s <= 1e-8:
        return np.ones(12, dtype=np.float64) / 12.0
    return h / s


def trim_midi_intro(chroma: np.ndarray, beat_times: np.ndarray) -> np.ndarray:
    if beat_times.size >= 5:
        start_frame = int(beat_times[4] * FPS)
        if 0 <= start_frame < chroma.shape[1] - 4:
            return chroma[:, start_frame:]
    return chroma


def extract_midi_chroma(midi_path: str) -> Optional[np.ndarray]:
    pm = pretty_midi.PrettyMIDI(midi_path)
    filtered = pretty_midi.PrettyMIDI()
    for inst in pm.instruments:
        if not inst.is_drum:
            filtered.instruments.append(inst)
    if not filtered.instruments:
        return None

    chroma = filtered.get_chroma(fs=FPS)
    if chroma.shape[1] < 8:
        return None

    chroma = trim_midi_intro(chroma, pm.get_beats())
    if chroma.shape[1] < 8:
        return None

    return prepare_chroma(chroma)


def extract_audio_chroma(y: np.ndarray) -> np.ndarray:
    y_harmonic, _ = librosa.effects.hpss(y)
    chroma = librosa.feature.chroma_cens(y=y_harmonic, sr=SR, hop_length=HOP_LENGTH)
    return prepare_chroma(chroma)


def highest_pitch_contour(pm: pretty_midi.PrettyMIDI) -> Optional[np.ndarray]:
    end_time = pm.get_end_time()
    n_frames = int(np.ceil(end_time * FPS)) + 1
    if n_frames < 8:
        return None

    contour = np.full(n_frames, np.nan, dtype=np.float64)
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            s = max(0, int(np.floor(note.start * FPS)))
            e = min(n_frames, int(np.ceil(note.end * FPS)))
            if e <= s:
                continue
            current = contour[s:e]
            pitch_vec = np.full(e - s, float(note.pitch), dtype=np.float64)
            mask = np.isnan(current)
            current[mask] = pitch_vec[mask]
            current[~mask] = np.maximum(current[~mask], pitch_vec[~mask])
            contour[s:e] = current

    if np.isfinite(contour).sum() < 12:
        return None

    idx = np.arange(contour.size)
    valid = np.isfinite(contour)
    contour = np.interp(idx, idx[valid], contour[valid])
    contour = ndimage.median_filter(contour, size=5)

    if TEMPORAL_POOL > 1 and contour.size >= TEMPORAL_POOL * 8:
        usable = (contour.size // TEMPORAL_POOL) * TEMPORAL_POOL
        contour = contour[:usable].reshape(-1, TEMPORAL_POOL).mean(axis=1)

    delta = np.diff(contour, prepend=contour[0])
    std = float(np.std(delta))
    if std <= 1e-8:
        return None
    return (delta - float(np.mean(delta))) / std


def extract_midi_contour(midi_path: str) -> Optional[np.ndarray]:
    pm = pretty_midi.PrettyMIDI(midi_path)
    contour = highest_pitch_contour(pm)
    if contour is None:
        return None

    beats = pm.get_beats()
    if beats.size >= 5:
        start_idx = int(beats[4] * FPS / TEMPORAL_POOL)
        if 0 <= start_idx < contour.size - 8:
            contour = contour[start_idx:]

    if contour.size < 8:
        return None
    return contour


def extract_audio_contour(y: np.ndarray) -> Optional[np.ndarray]:
    y_harmonic, _ = librosa.effects.hpss(y)
    f0, _, _ = librosa.pyin(
        y_harmonic,
        sr=SR,
        hop_length=HOP_LENGTH,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
    )

    pitch = librosa.hz_to_midi(f0)
    valid = np.isfinite(pitch)
    if valid.sum() < 20:
        return None

    idx = np.arange(pitch.size)
    pitch = np.interp(idx, idx[valid], pitch[valid])
    pitch = ndimage.median_filter(pitch, size=7)

    if TEMPORAL_POOL > 1 and pitch.size >= TEMPORAL_POOL * 8:
        usable = (pitch.size // TEMPORAL_POOL) * TEMPORAL_POOL
        pitch = pitch[:usable].reshape(-1, TEMPORAL_POOL).mean(axis=1)

    delta = np.diff(pitch, prepend=pitch[0])
    std = float(np.std(delta))
    if std <= 1e-8:
        return None
    return (delta - float(np.mean(delta))) / std


def get_shift_candidates(audio_chroma: np.ndarray, midi_chroma: np.ndarray, window: int = 3) -> List[int]:
    h_audio = chroma_histogram(audio_chroma)
    h_midi = chroma_histogram(midi_chroma)

    sims = []
    for s in range(12):
        sims.append((s, cosine_similarity(h_audio, np.roll(h_midi, s))))
    sims.sort(key=lambda x: x[1], reverse=True)
    center = sims[0][0]
    return sorted({(center + d) % 12 for d in range(-window, window + 1)})


def best_hist_penalty(audio_chroma: np.ndarray, midi_chroma: np.ndarray) -> float:
    h_audio = chroma_histogram(audio_chroma)
    h_midi = chroma_histogram(midi_chroma)
    best = -1.0
    for s in range(12):
        best = max(best, cosine_similarity(h_audio, np.roll(h_midi, s)))
    return 1.0 - best


def subseq_dtw_score_2d(audio_chroma: np.ndarray, midi_chroma: np.ndarray, shift: int) -> float:
    shifted = np.roll(midi_chroma, shift % 12, axis=0)
    if audio_chroma.shape[1] <= shifted.shape[1]:
        x = audio_chroma
        y = shifted
    else:
        x = shifted
        y = audio_chroma

    try:
        d, wp = librosa.sequence.dtw(
            X=x,
            Y=y,
            metric="cosine",
            subseq=True,
            step_sizes_sigma=np.array([[1, 1], [1, 2], [2, 1]]),
            weights_add=np.array([0.0, 0.1, 0.1]),
        )
    except Exception:
        return float("inf")

    return float(np.nanmin(d[-1, :])) / max(len(wp), 1)


def subseq_dtw_score_1d(audio_contour: np.ndarray, midi_contour: np.ndarray) -> float:
    x = audio_contour[None, :]
    y = midi_contour[None, :]
    if x.shape[1] > y.shape[1]:
        x, y = y, x

    try:
        d, wp = librosa.sequence.dtw(
            X=x,
            Y=y,
            metric="euclidean",
            subseq=True,
            step_sizes_sigma=np.array([[1, 1], [1, 2], [2, 1]]),
            weights_add=np.array([0.0, 0.1, 0.1]),
        )
    except Exception:
        return float("inf")

    return float(np.nanmin(d[-1, :])) / max(len(wp), 1)


def minmax_normalize(scores: Dict[str, float]) -> Dict[str, float]:
    vals = np.array([v for v in scores.values() if np.isfinite(v)], dtype=np.float64)
    if vals.size == 0:
        return {k: 1.0 for k in scores.keys()}
    lo = float(vals.min())
    hi = float(vals.max())
    if hi - lo < 1e-8:
        return {k: 0.0 if np.isfinite(v) else 1.0 for k, v in scores.items()}
    out: Dict[str, float] = {}
    for k, v in scores.items():
        if np.isfinite(v):
            out[k] = (v - lo) / (hi - lo)
        else:
            out[k] = 1.0
    return out


def infer_known_label(audio_name: str, midi_names: Sequence[str]) -> Optional[str]:
    return infer_label(audio_name, midi_names)


def generate_synthetic_queries(midi_paths: List[str], n_queries: int, seed: int) -> List[Tuple[str, np.ndarray, str]]:
    rng = np.random.default_rng(seed)
    picks = list(rng.choice(midi_paths, size=min(n_queries, len(midi_paths)), replace=False))

    out: List[Tuple[str, np.ndarray, str]] = []
    for idx, midi_path in enumerate(picks):
        pm = pretty_midi.PrettyMIDI(midi_path)
        y = pm.synthesize(fs=SR)
        if y.size < SR * 4:
            continue

        shift = int(rng.integers(-3, 4))
        if shift != 0:
            y = librosa.effects.pitch_shift(y, sr=SR, n_steps=shift)

        rate = float(rng.uniform(0.92, 1.08))
        y = librosa.effects.time_stretch(y, rate=rate)

        pre = rng.normal(0.0, 0.004, int(rng.uniform(0.8, 2.5) * SR))
        post = rng.normal(0.0, 0.004, int(rng.uniform(0.8, 2.5) * SR))
        y_mix = np.concatenate([pre, y, post])
        y_mix += rng.normal(0.0, 0.003, y_mix.size)

        peak = float(np.max(np.abs(y_mix)))
        if peak > 1e-8:
            y_mix = y_mix / peak

        out.append((f"synthetic_{idx:02d}_{os.path.basename(midi_path)}", y_mix.astype(np.float32), os.path.basename(midi_path)))
    return out


def compute_pair_scores(
    audio_chroma: np.ndarray,
    audio_contour: Optional[np.ndarray],
    midi_chroma: Dict[str, np.ndarray],
    midi_contour: Dict[str, np.ndarray],
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, int]]:
    chroma_hist = []
    for name, m_ch in midi_chroma.items():
        chroma_hist.append((name, best_hist_penalty(audio_chroma, m_ch)))
    chroma_hist.sort(key=lambda x: x[1])
    selected = {name for name, _ in chroma_hist[:PREFILTER_K]}

    chroma_scores: Dict[str, float] = {}
    best_shifts: Dict[str, int] = {}
    for name, m_ch in midi_chroma.items():
        if name not in selected:
            chroma_scores[name] = float("inf")
            best_shifts[name] = 0
            continue

        shifts = get_shift_candidates(audio_chroma, m_ch, window=3)
        best = float("inf")
        best_shift = 0
        for s in shifts:
            sc = subseq_dtw_score_2d(audio_chroma, m_ch, s)
            if sc < best:
                best = sc
                best_shift = s
        chroma_scores[name] = best
        best_shifts[name] = best_shift

    contour_scores: Dict[str, float] = {}
    for name, m_ct in midi_contour.items():
        if audio_contour is None:
            contour_scores[name] = float("inf")
        else:
            contour_scores[name] = subseq_dtw_score_1d(audio_contour, m_ct)

    return chroma_scores, contour_scores, best_shifts


def rank_by_strategy(
    chroma_scores: Dict[str, float],
    contour_scores: Dict[str, float],
    shifts: Dict[str, int],
    strategy: Strategy,
) -> List[Tuple[str, float, int]]:
    c_norm = minmax_normalize(chroma_scores)
    t_norm = minmax_normalize(contour_scores)

    merged: List[Tuple[str, float, int]] = []
    for name in chroma_scores.keys():
        score = strategy.w_chroma * c_norm[name] + strategy.w_contour * t_norm[name]
        merged.append((name, score, shifts.get(name, 0)))
    merged.sort(key=lambda x: x[1])
    return merged


def evaluate_strategy(
    strategy: Strategy,
    queries: List[Tuple[str, Dict[str, float], Dict[str, float], Dict[str, int], Optional[str]]],
) -> Tuple[float, float]:
    total = 0
    top1 = 0
    top3 = 0
    for _, chroma_scores, contour_scores, shifts, label in queries:
        if label is None:
            continue
        ranked = rank_by_strategy(chroma_scores, contour_scores, shifts, strategy)
        total += 1
        if ranked and ranked[0][0] == label:
            top1 += 1
        if label in [n for n, _, _ in ranked[:3]]:
            top3 += 1

    if total == 0:
        return 0.0, 0.0
    return top1 / total, top3 / total


def evaluate_synth_top1(
    strategy: Strategy,
    synth_queries: List[Tuple[str, Dict[str, float], Dict[str, float], Dict[str, int], str]],
) -> float:
    total = 0
    hit = 0
    for _, chroma_scores, contour_scores, shifts, answer in synth_queries:
        ranked = rank_by_strategy(chroma_scores, contour_scores, shifts, strategy)
        total += 1
        if ranked and ranked[0][0] == answer:
            hit += 1
    return (hit / total) if total else 0.0


def main(audio_glob: Optional[str] = None, midi_glob: Optional[str] = MIDI_GLOB) -> None:
    midi_paths = resolve_midi_paths(midi_glob)
    audio_paths = resolve_audio_paths(audio_glob)
    if not midi_paths or not audio_paths:
        raise RuntimeError("Input files are missing")

    midi_chroma: Dict[str, np.ndarray] = {}
    midi_contour: Dict[str, np.ndarray] = {}
    for mp in midi_paths:
        name = os.path.basename(mp)
        m_ch = extract_midi_chroma(mp)
        m_ct = extract_midi_contour(mp)
        if m_ch is not None and m_ct is not None:
            midi_chroma[name] = m_ch
            midi_contour[name] = m_ct

    midi_names = sorted(midi_chroma.keys())
    print(f"Usable MIDI candidates: {len(midi_names)}")

    real_query_data: List[Tuple[str, Dict[str, float], Dict[str, float], Dict[str, int], Optional[str]]] = []
    for ap in audio_paths:
        q_name = os.path.basename(ap)
        y, _ = librosa.load(ap, sr=SR, mono=True)
        a_ch = extract_audio_chroma(y)
        a_ct = extract_audio_contour(y)
        ch_s, ct_s, shifts = compute_pair_scores(a_ch, a_ct, midi_chroma, midi_contour)
        label = infer_known_label(q_name, midi_names)
        real_query_data.append((q_name, ch_s, ct_s, shifts, label))

    synth_waves = generate_synthetic_queries(midi_paths, n_queries=8, seed=20260421)
    synth_query_data: List[Tuple[str, Dict[str, float], Dict[str, float], Dict[str, int], str]] = []
    for q_name, y, answer in synth_waves:
        a_ch = extract_audio_chroma(y)
        a_ct = extract_audio_contour(y)
        ch_s, ct_s, shifts = compute_pair_scores(a_ch, a_ct, midi_chroma, midi_contour)
        synth_query_data.append((q_name, ch_s, ct_s, shifts, answer))

    strategies = [
        Strategy("chroma_only", 1.0, 0.0),
        Strategy("contour_only", 0.0, 1.0),
        Strategy("hybrid_20_80", 0.2, 0.8),
        Strategy("hybrid_40_60", 0.4, 0.6),
        Strategy("hybrid_60_40", 0.6, 0.4),
        Strategy("hybrid_80_20", 0.8, 0.2),
    ]

    print("\nRunning strategy comparison...")
    rows = []
    for st in strategies:
        real_top1, real_top3 = evaluate_strategy(st, real_query_data)
        synth_top1 = evaluate_synth_top1(st, synth_query_data)
        objective = 0.55 * real_top1 + 0.25 * real_top3 + 0.20 * synth_top1
        rows.append((st, objective, real_top1, real_top3, synth_top1))
        print(
            f"[{st.name}] objective={objective:.3f} "
            f"real_top1={real_top1:.3f} real_top3={real_top3:.3f} synth_top1={synth_top1:.3f}"
        )

    rows.sort(key=lambda x: x[1], reverse=True)
    best_strategy = rows[0][0]

    print("\n==== Strategy Summary (sorted) ====")
    for st, objective, real_top1, real_top3, synth_top1 in rows:
        print(
            f"{st.name:14s} objective={objective:.3f} "
            f"real_top1={real_top1:.3f} real_top3={real_top3:.3f} synth_top1={synth_top1:.3f}"
        )

    print(f"\nBest strategy: {best_strategy.name}")
    print("\n==== Best Strategy Predictions (Top-5) ====")
    for q_name, ch_s, ct_s, shifts, _ in sorted(real_query_data, key=lambda x: x[0]):
        ranked = rank_by_strategy(ch_s, ct_s, shifts, best_strategy)
        print(f"\nQuery: {q_name}")
        for i, (name, score, shift) in enumerate(ranked[:5], start=1):
            print(f"  {i}. {name:28s} score={score:.4f} shift={shift:+d}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V2 chroma + pyin contour comparison")
    parser.add_argument("--audio-glob", default=None)
    parser.add_argument("--midi-glob", default=MIDI_GLOB)
    args = parser.parse_args()
    main(audio_glob=args.audio_glob, midi_glob=args.midi_glob)
