import argparse
import os
from typing import Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import pretty_midi

from redzone_arrange.config import (
    DEFAULT_AUDIO_GLOB as AUDIO_GLOB,
    DEFAULT_MIDI_GLOB as MIDI_GLOB,
    FPS,
    HOP_LENGTH,
    POOL,
    SR,
    V3Config as Config,
    resolve_audio_paths,
    resolve_midi_paths,
)
from redzone_arrange.features import (
    extract_audio_features,
    extract_midi_features,
    extract_midi_onset,
    normalize_framewise,
    pool_1d,
    pool_2d,
    select_melody_instrument,
    standardize_1d,
    trim_start_frame,
)
from redzone_arrange.labels import infer_label
from redzone_arrange.matching import (
    best_similarity_1d,
    best_similarity_2d,
    corr_similarity_1d,
    corr_similarity_2d,
    minmax,
    rank_query,
    stretch_1d,
    stretch_2d,
    subseq_dtw_score,
)


def infer_known_label(audio_name: str, midi_names: Sequence[str]) -> Optional[str]:
    """Infer ground-truth MIDI label from audio filename."""
    return infer_label(audio_name, midi_names)


def generate_synthetic_queries(
    midi_paths: List[str],
    n_queries: int,
    seed: int,
) -> List[Tuple[str, np.ndarray, str]]:
    rng = np.random.default_rng(seed)
    picks = list(rng.choice(midi_paths, size=min(n_queries, len(midi_paths)), replace=False))
    out: List[Tuple[str, np.ndarray, str]] = []

    for idx, mp in enumerate(picks):
        pm = pretty_midi.PrettyMIDI(mp)
        y = pm.synthesize(fs=SR)
        if y.size < SR * 3:
            continue

        shift = int(rng.integers(-3, 4))
        if shift != 0:
            y = librosa.effects.pitch_shift(y, sr=SR, n_steps=shift)

        rate = float(rng.uniform(0.92, 1.08))
        y = librosa.effects.time_stretch(y, rate=rate)

        pre = rng.normal(0.0, 0.0035, int(rng.uniform(0.8, 2.5) * SR))
        post = rng.normal(0.0, 0.0035, int(rng.uniform(0.8, 2.5) * SR))
        y_mix = np.concatenate([pre, y, post])
        y_mix += rng.normal(0.0, 0.0025, y_mix.shape[0])

        peak = float(np.max(np.abs(y_mix)))
        if peak > 1e-8:
            y_mix /= peak

        out.append((f"synthetic_{idx:02d}_{os.path.basename(mp)}", y_mix.astype(np.float32), os.path.basename(mp)))

    return out


def evaluate(
    cfg: Config,
    midi_feat: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    real_queries: List[Tuple[str, np.ndarray]],
    synth_queries: List[Tuple[str, np.ndarray, str]],
) -> Tuple[float, float, float, Dict[str, List[Tuple[str, float, int]]]]:
    midi_names = list(midi_feat.keys())
    preds: Dict[str, List[Tuple[str, float, int]]] = {}

    known_total = 0
    known_top1 = 0
    known_top3 = 0

    for q_name, y in real_queries:
        a_feat = extract_audio_features(y)
        ranked = rank_query(a_feat, midi_feat, cfg)
        preds[q_name] = ranked

        label = infer_known_label(q_name, midi_names)
        if label is not None:
            known_total += 1
            if ranked and ranked[0][0] == label:
                known_top1 += 1
            if label in [n for n, _, _ in ranked[:3]]:
                known_top3 += 1

    synth_total = 0
    synth_top1 = 0
    for _, y, ans in synth_queries:
        a_feat = extract_audio_features(y)
        ranked = rank_query(a_feat, midi_feat, cfg)
        if ranked:
            synth_total += 1
            if ranked[0][0] == ans:
                synth_top1 += 1

    r1 = (known_top1 / known_total) if known_total else 0.0
    r3 = (known_top3 / known_total) if known_total else 0.0
    s1 = (synth_top1 / synth_total) if synth_total else 0.0
    return r1, r3, s1, preds


def build_configs() -> List[Config]:
    shifts = (-3, -2, -1, 0, 1, 2, 3)
    rates_a = (0.94, 0.98, 1.00, 1.02, 1.06)
    rates_b = (0.92, 0.96, 1.00, 1.04, 1.08)

    return [
        Config("corr_all", 1.0, 0.0, 0.0, 0.0, 0, rates_a, shifts),
        Config("corr_mel_mix", 0.7, 0.3, 0.0, 0.0, 0, rates_a, shifts),
        Config("corr_mel_strong", 0.4, 0.6, 0.0, 0.0, 0, rates_a, shifts),
        Config("corr_with_onset", 0.6, 0.3, 0.1, 0.0, 0, rates_b, shifts),
        Config("corr_dtw_top10", 0.6, 0.3, 0.1, 0.35, 10, rates_b, shifts),
        Config("corr_dtw_top16", 0.7, 0.2, 0.1, 0.35, 16, rates_b, shifts),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare V3 correlation-based configurations")
    parser.add_argument("--audio-glob", default=None, help="Audio file/dir/glob")
    parser.add_argument("--midi-glob", default=MIDI_GLOB, help="MIDI dir/glob")
    parser.add_argument("--n-synth", type=int, default=10, help="Number of synthetic queries")
    return parser.parse_args()


def main(
    audio_glob: Optional[str] = None,
    midi_glob: Optional[str] = MIDI_GLOB,
    n_synth: int = 10,
) -> None:
    midi_paths = resolve_midi_paths(midi_glob)
    audio_paths = resolve_audio_paths(audio_glob)

    if not midi_paths or not audio_paths:
        raise RuntimeError("Missing input files")

    midi_feat: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for mp in midi_paths:
        feat = extract_midi_features(mp)
        if feat is not None:
            midi_feat[os.path.basename(mp)] = feat

    if not midi_feat:
        raise RuntimeError("No usable MIDI features")

    real_queries: List[Tuple[str, np.ndarray]] = []
    for ap in audio_paths:
        y, _ = librosa.load(ap, sr=SR, mono=True)
        real_queries.append((os.path.basename(ap), y))

    synth_queries = generate_synthetic_queries(midi_paths, n_queries=n_synth, seed=20260421)

    print(f"Usable MIDI: {len(midi_feat)}")
    print(f"Real queries: {len(real_queries)}")
    print(f"Synthetic queries: {len(synth_queries)}")
    print("\nRunning config comparison...")

    rows = []
    predictions_by_cfg: Dict[str, Dict[str, List[Tuple[str, float, int]]]] = {}

    for cfg in build_configs():
        r1, r3, s1, preds = evaluate(cfg, midi_feat, real_queries, synth_queries)
        objective = 0.60 * r1 + 0.20 * r3 + 0.20 * s1
        rows.append((cfg.name, objective, r1, r3, s1))
        predictions_by_cfg[cfg.name] = preds
        print(
            f"[{cfg.name}] objective={objective:.3f} "
            f"real_top1={r1:.3f} real_top3={r3:.3f} synth_top1={s1:.3f}"
        )

    rows.sort(key=lambda x: x[1], reverse=True)
    best_name = rows[0][0]

    print("\n==== Summary (sorted) ====")
    for name, objective, r1, r3, s1 in rows:
        print(
            f"{name:16s} objective={objective:.3f} "
            f"real_top1={r1:.3f} real_top3={r3:.3f} synth_top1={s1:.3f}"
        )

    print(f"\nBest config: {best_name}")
    print("\n==== Best Config Predictions (Top-5) ====")

    best_preds = predictions_by_cfg[best_name]
    for q_name in sorted(best_preds.keys()):
        print(f"\nQuery: {q_name}")
        for i, (name, score, shift) in enumerate(best_preds[q_name][:5], start=1):
            print(f"  {i}. {name:28s} score={score:.4f} shift={shift:+d}")


if __name__ == "__main__":
    args = parse_args()
    main(audio_glob=args.audio_glob, midi_glob=args.midi_glob, n_synth=args.n_synth)
