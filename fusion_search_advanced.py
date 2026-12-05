import glob
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import librosa

from compare_and_fuse import (
    AUDIO_GLOB,
    MIDI_GLOB,
    build_v3_config,
    dtw_mybest_score,
    evaluate_method,
    extract_audio_mybest,
    extract_midi_mybest,
    infer_label,
)
from zone_match_tune_v3 import extract_audio_features, extract_midi_features, rank_query


@dataclass(frozen=True)
class RRFParam:
    alpha_v3: float
    k_rrf: int
    both_top_n: int
    both_bonus: float


def build_rank_maps(ranked: List[Tuple[str, float, int]]) -> Dict[str, int]:
    return {name: i + 1 for i, (name, _, _) in enumerate(ranked)}


def rank_fuse_rrf(
    ranked_v3: List[Tuple[str, float, int]],
    ranked_my: List[Tuple[str, float, int]],
    p: RRFParam,
) -> List[Tuple[str, float, int]]:
    rank_v3 = build_rank_maps(ranked_v3)
    rank_my = build_rank_maps(ranked_my)

    top_v3 = {name for name, _, _ in ranked_v3[: p.both_top_n]}
    top_my = {name for name, _, _ in ranked_my[: p.both_top_n]}

    names = list(rank_v3.keys())
    fused = []

    shift_map = {name: sh for name, _, sh in ranked_v3}

    for name in names:
        rv3 = rank_v3[name]
        rmy = rank_my.get(name, len(names) + 1)
        score = p.alpha_v3 / (p.k_rrf + rv3) + (1.0 - p.alpha_v3) / (p.k_rrf + rmy)
        if name in top_v3 and name in top_my:
            score += p.both_bonus
        fused.append((name, score, shift_map.get(name, 0)))

    fused.sort(key=lambda x: x[1], reverse=True)

    # Convert higher-better to lower-better style for evaluate_method compatibility.
    out = []
    for i, (name, score, sh) in enumerate(fused):
        out.append((name, float(i), sh))
    return out


def main() -> None:
    midi_paths = sorted(glob.glob(MIDI_GLOB))
    audio_paths = sorted(glob.glob(AUDIO_GLOB))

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
        y, _ = librosa.load(ap, sr=22050, mono=True)

        rv3 = rank_query(extract_audio_features(y), midi_v3, cfg_v3)
        preds_v3[q_name] = rv3

        a_my = extract_audio_mybest(y)
        rows = []
        for m_name, m_ch in midi_my.items():
            sc, sh = dtw_mybest_score(a_my, m_ch)
            rows.append((m_name, sc, sh))
        rows.sort(key=lambda x: x[1])
        preds_my[q_name] = rows

    base_v3 = evaluate_method(preds_v3, labels)
    base_my = evaluate_method(preds_my, labels)
    print(f"V3 baseline: top1={base_v3[0]:.3f} top3={base_v3[1]:.3f}")
    print(f"MY baseline: top1={base_my[0]:.3f} top3={base_my[1]:.3f}")

    params = []
    for alpha in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        for k in (10, 20, 40, 60):
            for n in (5, 8, 10, 12):
                for b in (0.00, 0.01, 0.02, 0.03, 0.05):
                    params.append(RRFParam(alpha, k, n, b))

    best = None
    best_obj = -1.0
    best_preds = None

    for p in params:
        pred_fused: Dict[str, List[Tuple[str, float, int]]] = {}
        for q_name in preds_v3.keys():
            pred_fused[q_name] = rank_fuse_rrf(preds_v3[q_name], preds_my[q_name], p)

        t1, t3, _ = evaluate_method(pred_fused, labels)
        obj = 0.7 * t1 + 0.3 * t3
        if obj > best_obj:
            best_obj = obj
            best = (p, t1, t3)
            best_preds = pred_fused

    assert best is not None
    p, t1, t3 = best
    print("\nBest RRF fusion")
    print(
        f"alpha_v3={p.alpha_v3:.2f} k_rrf={p.k_rrf} "
        f"both_top_n={p.both_top_n} both_bonus={p.both_bonus:.2f}"
    )
    print(f"top1={t1:.3f} top3={t3:.3f}")

    if best_preds is not None:
        _, _, ranks = evaluate_method(best_preds, labels)
        print("\nRanks:")
        for q in sorted(labels.keys()):
            print(f"{q}: label={labels[q]} rank={ranks.get(q, -1)}")


if __name__ == "__main__":
    main()
