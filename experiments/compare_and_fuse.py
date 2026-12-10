import argparse
import os
from typing import Dict, List, Optional, Tuple

import librosa

from redzone_arrange.config import (
    CHROMA_FS,
    DEFAULT_AUDIO_GLOB as AUDIO_GLOB,
    DEFAULT_MIDI_GLOB as MIDI_GLOB,
    HOP_LENGTH,
    SHIFT_RANGE,
    SR,
    TOP_K_PITCHES,
    build_v3_config,
    resolve_audio_paths,
    resolve_midi_paths,
)
from redzone_arrange.features import (
    extract_audio_features,
    extract_audio_mybest,
    extract_midi_features,
    extract_midi_mybest,
    filter_top_k_chroma,
    frame_max_normalize,
)
from redzone_arrange.fusion import (
    FusionParam,
    fuse_scores,
    minmax_lower_better,
    rank_from_scores,
)
from redzone_arrange.labels import (
    evaluate_loocv,
    evaluate_method,
    evaluate_mrr,
    infer_label,
    midi_patterns,
    normalize_text,
)
from redzone_arrange.matching import dtw_mybest_score, rank_query


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare MY-BEST, V3, and linear fusion (+ LOOCV)")
    parser.add_argument("--audio-glob", default=None, help="Audio file/dir/glob")
    parser.add_argument("--midi-glob", default=MIDI_GLOB, help="MIDI dir/glob")
    return parser.parse_args()


def main(audio_glob: Optional[str] = None, midi_glob: Optional[str] = MIDI_GLOB) -> None:
    midi_paths = resolve_midi_paths(midi_glob)
    audio_paths = resolve_audio_paths(audio_glob)

    if not midi_paths or not audio_paths:
        raise RuntimeError("Missing dataset files")

    midi_names = [os.path.basename(p) for p in midi_paths]

    labels: Dict[str, str] = {}
    for ap in audio_paths:
        q_name = os.path.basename(ap)
        label = infer_label(q_name, midi_names)
        if label is not None:
            labels[q_name] = label

    print(f"Audio files: {len(audio_paths)}")
    print(f"MIDI files: {len(midi_paths)}")
    print(f"Labeled queries: {len(labels)}")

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

    v3_preds: Dict[str, List[Tuple[str, float, int]]] = {}
    my_preds: Dict[str, List[Tuple[str, float, int]]] = {}

    per_query_v3_scores: Dict[str, Dict[str, float]] = {}
    per_query_v3_shifts: Dict[str, Dict[str, int]] = {}
    per_query_my_scores: Dict[str, Dict[str, float]] = {}
    per_query_my_shifts: Dict[str, Dict[str, int]] = {}

    for ap in audio_paths:
        q_name = os.path.basename(ap)
        y, _ = librosa.load(ap, sr=SR, mono=True)

        ranked_v3 = rank_query(extract_audio_features(y), midi_v3, cfg_v3)
        v3_preds[q_name] = ranked_v3
        per_query_v3_scores[q_name] = {n: s for n, s, _ in ranked_v3}
        per_query_v3_shifts[q_name] = {n: sh for n, _, sh in ranked_v3}

        a_my = extract_audio_mybest(y)
        my_scores: Dict[str, float] = {}
        my_shifts: Dict[str, int] = {}
        for m_name, m_ch in midi_my.items():
            sc, sh = dtw_mybest_score(a_my, m_ch)
            my_scores[m_name] = sc
            my_shifts[m_name] = sh
        ranked_my = rank_from_scores(my_scores, my_shifts)
        my_preds[q_name] = ranked_my
        per_query_my_scores[q_name] = my_scores
        per_query_my_shifts[q_name] = my_shifts

    v3_top1, v3_top3, v3_ranks = evaluate_method(v3_preds, labels)
    my_top1, my_top3, my_ranks = evaluate_method(my_preds, labels)

    fusion_params: List[FusionParam] = []
    for alpha in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        for topk in (8, 12, 16, 24, 52):
            for pen in (0.05, 0.10, 0.15, 0.20):
                fusion_params.append(FusionParam(alpha_v3=alpha, topk_from_v3=topk, outside_penalty=pen))

    def predict_for_param(q_name: str, p: FusionParam) -> List[Tuple[str, float, int]]:
        return fuse_scores(
            per_query_v3_scores[q_name],
            per_query_v3_shifts[q_name],
            per_query_my_scores[q_name],
            per_query_my_shifts[q_name],
            p,
        )

    best_param = None
    best_obj = -1.0
    best_preds: Dict[str, List[Tuple[str, float, int]]] = {}
    best_ranks: Dict[str, int] = {}
    best_top1 = 0.0
    best_top3 = 0.0

    for p in fusion_params:
        fused_preds = {os.path.basename(ap): predict_for_param(os.path.basename(ap), p) for ap in audio_paths}
        top1, top3, ranks = evaluate_method(fused_preds, labels)
        obj = 0.7 * top1 + 0.3 * top3 + 0.05 * evaluate_mrr(ranks)
        if obj > best_obj:
            best_obj = obj
            best_param = p
            best_preds = fused_preds
            best_ranks = ranks
            best_top1 = top1
            best_top3 = top3

    loocv_top1, loocv_top3, loocv_ranks, _ = evaluate_loocv(fusion_params, labels, predict_for_param)

    print("\n==== Metrics ====")
    print(f"MY-BEST        top1={my_top1:.3f} top3={my_top3:.3f} mrr={evaluate_mrr(my_ranks):.3f}")
    print(f"V3-TUNED       top1={v3_top1:.3f} top3={v3_top3:.3f} mrr={evaluate_mrr(v3_ranks):.3f}")
    print(f"FUSION (in)    top1={best_top1:.3f} top3={best_top3:.3f} mrr={evaluate_mrr(best_ranks):.3f}")
    print(f"FUSION (LOOCV) top1={loocv_top1:.3f} top3={loocv_top3:.3f} mrr={evaluate_mrr(loocv_ranks):.3f}")

    if best_param is not None:
        print("\nBest in-sample fusion params:")
        print(
            f"alpha_v3={best_param.alpha_v3:.2f}, "
            f"topk_from_v3={best_param.topk_from_v3}, "
            f"outside_penalty={best_param.outside_penalty:.2f}"
        )

    print("\n==== True Label Ranks ====")
    for q in sorted(labels.keys()):
        lb = labels[q]
        print(f"{q}")
        print(f"  label={lb}")
        print(f"  MY-BEST rank={my_ranks.get(q, -1)}")
        print(f"  V3 rank={v3_ranks.get(q, -1)}")
        print(f"  FUSION (in) rank={best_ranks.get(q, -1)}")
        print(f"  FUSION (LOOCV) rank={loocv_ranks.get(q, -1)}")

    print("\n==== Fusion Top-5 ====")
    for q in sorted(best_preds.keys()):
        print(f"\nQuery: {q}")
        for i, (name, score, shift) in enumerate(best_preds[q][:5], start=1):
            print(f"  {i}. {name:28s} score={score:.4f} shift={shift:+d}")


if __name__ == "__main__":
    args = parse_args()
    main(audio_glob=args.audio_glob, midi_glob=args.midi_glob)
