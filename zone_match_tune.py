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


@dataclass(frozen=True)
class Config:
    name: str
    features: Tuple[str, ...]
    use_hpss: bool
    beat_sync: bool
    trim_intro_bar: bool
    smooth_width: int
    shift_window: int
    prefilter_k: int
    w_dtw: float
    w_hist: float


def normalize_framewise(chroma: np.ndarray) -> np.ndarray:
    chroma = np.nan_to_num(chroma, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(chroma, axis=0, keepdims=True)
    return chroma / np.maximum(norms, 1e-8)


def smooth_chroma(chroma: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return chroma
    return ndimage.uniform_filter1d(chroma, size=width, axis=1, mode="nearest")


def prepare_chroma(chroma: np.ndarray, smooth_width: int) -> np.ndarray:
    chroma = normalize_framewise(chroma)
    chroma = smooth_chroma(chroma, smooth_width)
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


def beat_sync_midi_chroma(chroma: np.ndarray, beat_times: np.ndarray) -> np.ndarray:
    beat_frames = (beat_times * FPS).astype(int)
    beat_frames = beat_frames[(beat_frames > 0) & (beat_frames < chroma.shape[1])]
    if beat_frames.size >= 4:
        return librosa.util.sync(chroma, beat_frames, aggregate=np.median)
    return chroma


def extract_midi_chroma(midi_path: str, cfg: Config) -> Optional[np.ndarray]:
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

    beat_times = pm.get_beats()
    if cfg.trim_intro_bar:
        chroma = trim_midi_intro(chroma, beat_times)

    if chroma.shape[1] < 8:
        return None

    if cfg.beat_sync:
        chroma = beat_sync_midi_chroma(chroma, beat_times)

    if chroma.shape[1] < 8:
        return None

    return prepare_chroma(chroma, cfg.smooth_width)


def beat_sync_audio_chroma(chroma: np.ndarray, y: np.ndarray) -> np.ndarray:
    _, beats = librosa.beat.beat_track(y=y, sr=SR, hop_length=HOP_LENGTH)
    if beats.size >= 4:
        return librosa.util.sync(chroma, beats, aggregate=np.median)
    return chroma


def extract_audio_feature(y: np.ndarray, cfg: Config, feature: str) -> np.ndarray:
    y_in = y
    if cfg.use_hpss:
        y_in, _ = librosa.effects.hpss(y_in)

    if feature == "cens":
        chroma = librosa.feature.chroma_cens(y=y_in, sr=SR, hop_length=HOP_LENGTH)
    elif feature == "cqt":
        chroma = librosa.feature.chroma_cqt(
            y=y_in,
            sr=SR,
            hop_length=HOP_LENGTH,
            bins_per_octave=36,
        )
    else:
        raise ValueError(f"Unsupported feature: {feature}")

    if cfg.beat_sync:
        chroma = beat_sync_audio_chroma(chroma, y_in)

    return prepare_chroma(chroma, cfg.smooth_width)


def get_shift_candidates(
    audio_chroma: np.ndarray,
    midi_chroma: np.ndarray,
    shift_window: int,
) -> Tuple[List[int], float]:
    h_audio = chroma_histogram(audio_chroma)
    h_midi = chroma_histogram(midi_chroma)

    sims = []
    for s in range(12):
        sims.append((s, cosine_similarity(h_audio, np.roll(h_midi, s))))
    sims.sort(key=lambda x: x[1], reverse=True)

    best_shift, best_sim = sims[0]
    candidates = sorted({(best_shift + d) % 12 for d in range(-shift_window, shift_window + 1)})
    return candidates, best_sim


def subseq_dtw_score(audio_chroma: np.ndarray, midi_chroma: np.ndarray, shift: int) -> float:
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

    score = float(np.nanmin(d[-1, :]))
    return score / max(len(wp), 1)


def rank_midi_for_audio(
    audio_features: Dict[str, np.ndarray],
    midi_features: Dict[str, np.ndarray],
    cfg: Config,
) -> List[Tuple[str, float, int]]:
    primary = "cqt" if "cqt" in cfg.features else cfg.features[0]
    audio_primary = audio_features[primary]

    hist_candidates: List[Tuple[str, float]] = []
    for midi_name, midi_chroma in midi_features.items():
        _, best_hist_sim = get_shift_candidates(audio_primary, midi_chroma, cfg.shift_window)
        hist_penalty = 1.0 - best_hist_sim
        hist_candidates.append((midi_name, hist_penalty))

    hist_candidates.sort(key=lambda x: x[1])
    if cfg.prefilter_k > 0:
        selected = {name for name, _ in hist_candidates[: cfg.prefilter_k]}
    else:
        selected = set(midi_features.keys())

    ranked: List[Tuple[str, float, int]] = []
    for midi_name, midi_chroma in midi_features.items():
        if midi_name not in selected:
            ranked.append((midi_name, float("inf"), 0))
            continue

        shifts, _ = get_shift_candidates(audio_primary, midi_chroma, cfg.shift_window)

        best_total = float("inf")
        best_shift = 0

        for shift in shifts:
            dtw_values = []
            for feat in cfg.features:
                dtw_values.append(subseq_dtw_score(audio_features[feat], midi_chroma, shift))

            dtw_score = float(np.mean(dtw_values))
            h_audio = chroma_histogram(audio_primary)
            h_midi = chroma_histogram(midi_chroma)
            hist_penalty = 1.0 - cosine_similarity(h_audio, np.roll(h_midi, shift))

            total = cfg.w_dtw * dtw_score + cfg.w_hist * hist_penalty
            if total < best_total:
                best_total = total
                best_shift = shift

        ranked.append((midi_name, best_total, best_shift))

    ranked.sort(key=lambda x: x[1])
    return ranked


def infer_known_label(audio_name: str, midi_names: Sequence[str]) -> Optional[str]:
    return infer_label(audio_name, midi_names)


def generate_synthetic_queries(midi_paths: List[str], n_queries: int, seed: int) -> List[Tuple[str, np.ndarray, str]]:
    rng = np.random.default_rng(seed)
    n = min(n_queries, len(midi_paths))
    picks = list(rng.choice(midi_paths, size=n, replace=False))

    queries: List[Tuple[str, np.ndarray, str]] = []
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

        pre_sec = float(rng.uniform(0.8, 3.0))
        post_sec = float(rng.uniform(0.8, 3.0))
        pre = rng.normal(0.0, 0.004, int(pre_sec * SR))
        post = rng.normal(0.0, 0.004, int(post_sec * SR))

        y_mix = np.concatenate([pre, y, post])
        y_mix += rng.normal(0.0, 0.003, y_mix.shape[0])

        peak = float(np.max(np.abs(y_mix)))
        if peak > 1e-8:
            y_mix = y_mix / peak

        q_name = f"synthetic_{idx:02d}_{os.path.basename(midi_path)}"
        queries.append((q_name, y_mix.astype(np.float32), os.path.basename(midi_path)))

    return queries


def build_configs() -> List[Config]:
    return [
        Config("baseline_cens", ("cens",), True, False, True, 5, 3, 0, 1.0, 0.0),
        Config("cens_prefilter", ("cens",), True, False, True, 5, 3, 18, 1.0, 0.1),
        Config("cens_beat", ("cens",), True, True, True, 3, 2, 14, 1.0, 0.15),
        Config("cqt_only", ("cqt",), True, False, True, 5, 3, 18, 1.0, 0.1),
        Config("cqt_beat", ("cqt",), True, True, True, 3, 2, 14, 1.0, 0.15),
        Config("hybrid", ("cens", "cqt"), True, False, True, 5, 3, 18, 1.0, 0.2),
        Config("hybrid_beat", ("cens", "cqt"), True, True, True, 3, 2, 14, 1.0, 0.25),
    ]


def evaluate_config(
    cfg: Config,
    midi_paths: List[str],
    real_queries: List[Tuple[str, np.ndarray]],
    synth_queries: List[Tuple[str, np.ndarray, str]],
) -> Tuple[float, float, float, Dict[str, List[Tuple[str, float, int]]]]:
    midi_features: Dict[str, np.ndarray] = {}
    for midi_path in midi_paths:
        midi_name = os.path.basename(midi_path)
        chroma = extract_midi_chroma(midi_path, cfg)
        if chroma is not None:
            midi_features[midi_name] = chroma

    if not midi_features:
        return 0.0, 0.0, 0.0, {}

    midi_names = list(midi_features.keys())
    predictions: Dict[str, List[Tuple[str, float, int]]] = {}

    known_total = 0
    known_top1 = 0
    known_top3 = 0

    for q_name, y in real_queries:
        feats = {feat: extract_audio_feature(y, cfg, feat) for feat in cfg.features}
        ranked = rank_midi_for_audio(feats, midi_features, cfg)
        predictions[q_name] = ranked

        label = infer_known_label(q_name, midi_names)
        if label is not None:
            known_total += 1
            top = [name for name, _, _ in ranked[:3]]
            if ranked and ranked[0][0] == label:
                known_top1 += 1
            if label in top:
                known_top3 += 1

    synth_total = 0
    synth_top1 = 0
    for q_name, y, answer in synth_queries:
        feats = {feat: extract_audio_feature(y, cfg, feat) for feat in cfg.features}
        ranked = rank_midi_for_audio(feats, midi_features, cfg)
        if ranked:
            synth_total += 1
            if ranked[0][0] == answer:
                synth_top1 += 1

    real_top1_acc = (known_top1 / known_total) if known_total else 0.0
    real_top3_acc = (known_top3 / known_total) if known_total else 0.0
    synth_top1_acc = (synth_top1 / synth_total) if synth_total else 0.0

    return real_top1_acc, real_top3_acc, synth_top1_acc, predictions


def main(audio_glob: Optional[str] = None, midi_glob: Optional[str] = MIDI_GLOB) -> None:
    midi_paths = resolve_midi_paths(midi_glob)
    audio_paths = resolve_audio_paths(audio_glob)

    if not midi_paths:
        raise RuntimeError("No MIDI files found")
    if not audio_paths:
        raise RuntimeError("No audio files found")

    real_queries: List[Tuple[str, np.ndarray]] = []
    for ap in audio_paths:
        y, _ = librosa.load(ap, sr=SR, mono=True)
        real_queries.append((os.path.basename(ap), y))

    synth_queries = generate_synthetic_queries(midi_paths, n_queries=8, seed=20260421)

    configs = build_configs()

    print("Running config search...")
    print(f"MIDI files: {len(midi_paths)}")
    print(f"Real queries: {len(real_queries)}")
    print(f"Synthetic queries: {len(synth_queries)}")

    rows = []
    all_predictions: Dict[str, Dict[str, List[Tuple[str, float, int]]]] = {}

    for cfg in configs:
        real_top1, real_top3, synth_top1, preds = evaluate_config(
            cfg,
            midi_paths,
            real_queries,
            synth_queries,
        )
        # Weighted objective: prioritize real known labels, then synthetic robustness.
        objective = 0.6 * real_top1 + 0.25 * real_top3 + 0.15 * synth_top1

        rows.append((cfg.name, objective, real_top1, real_top3, synth_top1))
        all_predictions[cfg.name] = preds

        print(
            f"[{cfg.name}] score={objective:.3f} "
            f"real_top1={real_top1:.3f} real_top3={real_top3:.3f} synth_top1={synth_top1:.3f}"
        )

    rows.sort(key=lambda x: x[1], reverse=True)
    best_name = rows[0][0]

    print("\n==== Summary (sorted) ====")
    for name, objective, real_top1, real_top3, synth_top1 in rows:
        print(
            f"{name:18s} objective={objective:.3f} "
            f"real_top1={real_top1:.3f} real_top3={real_top3:.3f} synth_top1={synth_top1:.3f}"
        )

    print(f"\nBest config: {best_name}")
    print("\n==== Best Config Predictions (Top-5) ====")

    best_preds = all_predictions[best_name]
    for q_name in sorted(best_preds.keys()):
        print(f"\nQuery: {q_name}")
        for rank, (midi_name, score, shift) in enumerate(best_preds[q_name][:5], start=1):
            print(f"  {rank}. {midi_name:28s} score={score:.4f} shift={shift:+d}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V1 chroma/DTW config comparison")
    parser.add_argument("--audio-glob", default=None)
    parser.add_argument("--midi-glob", default=MIDI_GLOB)
    args = parser.parse_args()
    main(audio_glob=args.audio_glob, midi_glob=args.midi_glob)
