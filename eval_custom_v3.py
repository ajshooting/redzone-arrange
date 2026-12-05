import argparse
import os
from typing import Optional

import librosa

from redzone_arrange.config import (
    DEFAULT_MIDI_GLOB,
    SR,
    build_v3_config,
    resolve_audio_paths,
    resolve_midi_paths,
)
from redzone_arrange.features import extract_midi_features
from zone_match_tune_v3 import build_configs, evaluate, generate_synthetic_queries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate default vs tuned V3 configs")
    parser.add_argument("--audio-glob", default=None, help="Audio file/dir/glob")
    parser.add_argument("--midi-glob", default=DEFAULT_MIDI_GLOB, help="MIDI dir/glob")
    parser.add_argument("--n-synth", type=int, default=10, help="Number of synthetic queries")
    return parser.parse_args()


def main(
    audio_glob: Optional[str] = None,
    midi_glob: Optional[str] = DEFAULT_MIDI_GLOB,
    n_synth: int = 10,
) -> None:
    midi_paths = resolve_midi_paths(midi_glob)
    audio_paths = resolve_audio_paths(audio_glob)
    if not midi_paths or not audio_paths:
        raise RuntimeError("Missing input files")

    midi_feat = {}
    for mp in midi_paths:
        f = extract_midi_features(mp)
        if f is not None:
            midi_feat[os.path.basename(mp)] = f

    real_queries = []
    for ap in audio_paths:
        y, _ = librosa.load(ap, sr=SR, mono=True)
        real_queries.append((os.path.basename(ap), y))

    synth_queries = generate_synthetic_queries(midi_paths, n_queries=n_synth, seed=20260421)

    cfg_default = build_configs()[0]
    cfg_custom = build_v3_config(name="corr_tuned")

    for cfg in [cfg_default, cfg_custom]:
        r1, r3, s1, preds = evaluate(cfg, midi_feat, real_queries, synth_queries)
        objective = 0.60 * r1 + 0.20 * r3 + 0.20 * s1
        print(
            f"{cfg.name}: objective={objective:.3f} "
            f"real_top1={r1:.3f} real_top3={r3:.3f} synth_top1={s1:.3f}"
        )
        for q in sorted(preds.keys()):
            print(f"  {q}")
            for i, (name, score, shift) in enumerate(preds[q][:3], start=1):
                print(f"    {i}. {name} score={score:.4f} shift={shift:+d}")


if __name__ == "__main__":
    args = parse_args()
    main(audio_glob=args.audio_glob, midi_glob=args.midi_glob, n_synth=args.n_synth)
