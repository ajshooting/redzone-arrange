import argparse
import os
from typing import Dict, Optional

import librosa

from redzone_arrange.config import (
    DEFAULT_MIDI_GLOB,
    SR,
    build_v3_config,
    resolve_audio_paths,
    resolve_midi_paths,
)
from redzone_arrange.features import (
    extract_audio_features,
    extract_audio_mybest,
    extract_midi_features,
    extract_midi_mybest,
)
from redzone_arrange.fusion import FusionParam, fuse_scores
from redzone_arrange.matching import dtw_mybest_score, rank_query


def run_fusion(
    audio_glob: Optional[str] = None,
    midi_glob: Optional[str] = DEFAULT_MIDI_GLOB,
    topn: int = 10,
    fusion_param: Optional[FusionParam] = None,
) -> None:
    midi_paths = resolve_midi_paths(midi_glob)
    audio_paths = resolve_audio_paths(audio_glob)

    if not midi_paths or not audio_paths:
        raise RuntimeError("Missing audio or MIDI files")

    midi_v3 = {}
    midi_my = {}
    for mp in midi_paths:
        name = os.path.basename(mp)
        feat = extract_midi_features(mp)
        if feat is not None:
            midi_v3[name] = feat
        ch = extract_midi_mybest(mp)
        if ch is not None:
            midi_my[name] = ch

    cfg_v3 = build_v3_config()
    if fusion_param is None:
        # Chosen from automatic search on zone_sounds2.
        fusion_param = FusionParam(alpha_v3=0.20, topk_from_v3=8, outside_penalty=0.05)

    print(f"Audio files: {len(audio_paths)}")
    print(f"MIDI files: {len(midi_paths)}")
    print(
        f"Fusion params: alpha_v3={fusion_param.alpha_v3:.2f}, "
        f"topk_from_v3={fusion_param.topk_from_v3}, "
        f"outside_penalty={fusion_param.outside_penalty:.2f}"
    )

    for ap in audio_paths:
        q_name = os.path.basename(ap)
        y, _ = librosa.load(ap, sr=SR, mono=True)

        # v3 branch
        ranked_v3 = rank_query(extract_audio_features(y), midi_v3, cfg_v3)
        v3_scores: Dict[str, float] = {n: s for n, s, _ in ranked_v3}
        v3_shifts: Dict[str, int] = {n: sh for n, _, sh in ranked_v3}

        # MY-BEST branch
        a_my = extract_audio_mybest(y)
        my_scores: Dict[str, float] = {}
        my_shifts: Dict[str, int] = {}
        for name, m_ch in midi_my.items():
            sc, sh = dtw_mybest_score(a_my, m_ch)
            my_scores[name] = sc
            my_shifts[name] = sh

        fused = fuse_scores(v3_scores, v3_shifts, my_scores, my_shifts, fusion_param)

        print("\n==================================================")
        print(f"Query: {q_name}")
        for i, (name, score, shift) in enumerate(fused[:topn], start=1):
            print(f" {i:2d}. {name:28s} score={score:.4f} shift={shift:+d}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed MY-BEST + V3 fusion matcher")
    parser.add_argument("--audio-glob", default=None, help="Audio file/dir/glob")
    parser.add_argument("--midi-glob", default=DEFAULT_MIDI_GLOB, help="MIDI dir/glob")
    parser.add_argument("--top-n", type=int, default=10, help="Top-N predictions to display")
    parser.add_argument("--alpha-v3", type=float, default=0.20)
    parser.add_argument("--topk-from-v3", type=int, default=8)
    parser.add_argument("--outside-penalty", type=float, default=0.05)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    param = FusionParam(
        alpha_v3=args.alpha_v3,
        topk_from_v3=args.topk_from_v3,
        outside_penalty=args.outside_penalty,
    )
    run_fusion(
        audio_glob=args.audio_glob,
        midi_glob=args.midi_glob,
        topn=args.top_n,
        fusion_param=param,
    )
