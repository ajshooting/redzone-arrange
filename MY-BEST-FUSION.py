import glob
import os
from typing import Dict, List, Tuple

import librosa

from compare_and_fuse import (
    AUDIO_GLOB,
    MIDI_GLOB,
    FusionParam,
    build_v3_config,
    dtw_mybest_score,
    extract_audio_mybest,
    extract_midi_mybest,
    fuse_scores,
)
from zone_match_tune_v3 import extract_audio_features, extract_midi_features, rank_query


def run_fusion(audio_glob: str = AUDIO_GLOB, topn: int = 10) -> None:
    midi_paths = sorted(glob.glob(MIDI_GLOB))
    audio_paths = sorted(glob.glob(audio_glob))

    if not midi_paths or not audio_paths:
        raise RuntimeError("Missing audio or MIDI files")

    midi_v3 = {}
    for mp in midi_paths:
        feat = extract_midi_features(mp)
        if feat is not None:
            midi_v3[os.path.basename(mp)] = feat

    midi_my = {}
    for mp in midi_paths:
        ch = extract_midi_mybest(mp)
        if ch is not None:
            midi_my[os.path.basename(mp)] = ch

    cfg_v3 = build_v3_config()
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
        y, _ = librosa.load(ap, sr=22050, mono=True)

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


if __name__ == "__main__":
    run_fusion()
