import argparse
import os
from typing import Dict, List, Optional, Tuple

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
from redzone_arrange.fusion import RRFParam, rank_fuse_rrf
from redzone_arrange.labels import evaluate_loocv, evaluate_method, evaluate_mrr, infer_label
from redzone_arrange.matching import dtw_mybest_score, rank_query


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search RRF fusion parameters (+ LOOCV)")
    parser.add_argument("--audio-glob", default=None, help="Audio file/dir/glob")
    parser.add_argument("--midi-glob", default=DEFAULT_MIDI_GLOB, help="MIDI dir/glob")
    return parser.parse_args()


def main(audio_glob: Optional[str] = None, midi_glob: Optional[str] = DEFAULT_MIDI_GLOB) -> None:
    midi_paths = resolve_midi_paths(midi_glob)
    audio_paths = resolve_audio_paths(audio_glob)
    if not midi_paths or not audio_paths:
        raise RuntimeError("Missing audio or MIDI files")

    midi_names = [os.path.basename(p) for p in midi_paths]

    labels: Dict[str, str] = {}
    for ap in audio_paths:
        q_name = os.path.basename(ap)
        lb = infer_label(q_name, midi_names)
        if lb is not None:
            labels[q_name] = lb

    midi_v3 = {}
    midi_my = {}
    for mp in midi_paths:
        name = os.path.basename(mp)
        f_v3 = extract_midi_features(mp)
        if f_v3 is not None:
            midi_v3[name] = f_v3
        f_my = extract_midi_mybest(mp)
        if f_my is not None:
            midi_my[name] = f_my

    cfg_v3 = build_v3_config()

    preds_v3: Dict[str, List[Tuple[str, float, int]]] = {}
    preds_my: Dict[str, List[Tuple[str, float, int]]] = {}

    for ap in audio_paths:
        q_name = os.path.basename(ap)
        y, _ = librosa.load(ap, sr=SR, mono=True)

        preds_v3[q_name] = rank_query(extract_audio_features(y), midi_v3, cfg_v3)

        a_my = extract_audio_mybest(y)
        rows = []
        for m_name, m_ch in midi_my.items():
            sc, sh = dtw_mybest_score(a_my, m_ch)
            rows.append((m_name, sc, sh))
        rows.sort(key=lambda x: x[1])
        preds_my[q_name] = rows

    base_v3 = evaluate_method(preds_v3, labels)
    base_my = evaluate_method(preds_my, labels)
    print(f"V3 baseline: top1={base_v3[0]:.3f} top3={base_v3[1]:.3f} mrr={evaluate_mrr(base_v3[2]):.3f}")
    print(f"MY baseline: top1={base_my[0]:.3f} top3={base_my[1]:.3f} mrr={evaluate_mrr(base_my[2]):.3f}")

    params: List[RRFParam] = []
    for alpha in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        for k in (10, 20, 40, 60):
            for n in (5, 8, 10, 12):
                for b in (0.00, 0.01, 0.02, 0.03, 0.05):
                    params.append(RRFParam(alpha, k, n, b))

    def predict_for_param(q_name: str, p: RRFParam) -> List[Tuple[str, float, int]]:
        return rank_fuse_rrf(preds_v3[q_name], preds_my[q_name], p)

    best = None
    best_obj = -1.0
    best_ranks: Dict[str, int] = {}

    for p in params:
        pred_fused = {q_name: predict_for_param(q_name, p) for q_name in preds_v3.keys()}
        t1, t3, ranks = evaluate_method(pred_fused, labels)
        obj = 0.7 * t1 + 0.3 * t3 + 0.05 * evaluate_mrr(ranks)
        if obj > best_obj:
            best_obj = obj
            best = (p, t1, t3)
            best_ranks = ranks

    loocv_t1, loocv_t3, loocv_ranks, _ = evaluate_loocv(params, labels, predict_for_param)

    assert best is not None
    p, t1, t3 = best
    print("\nBest RRF fusion")
    print(
        f"alpha_v3={p.alpha_v3:.2f} k_rrf={p.k_rrf} "
        f"both_top_n={p.both_top_n} both_bonus={p.both_bonus:.2f}"
    )
    print(f"In-sample: top1={t1:.3f} top3={t3:.3f} mrr={evaluate_mrr(best_ranks):.3f}")
    print(f"LOOCV:     top1={loocv_t1:.3f} top3={loocv_t3:.3f} mrr={evaluate_mrr(loocv_ranks):.3f}")

    print("\nRanks (in / LOOCV):")
    for q in sorted(labels.keys()):
        print(f"{q}: label={labels[q]} in={best_ranks.get(q, -1)} loocv={loocv_ranks.get(q, -1)}")


if __name__ == "__main__":
    args = parse_args()
    main(audio_glob=args.audio_glob, midi_glob=args.midi_glob)
