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
    minmax_lower_better,
)
from zone_match_tune_v3 import extract_audio_features, extract_midi_features, rank_query


@dataclass(frozen=True)
class GateParam:
    margin_thr_v3: float
    margin_thr_my: float
    alpha_base: float
    alpha_v3_strong: float
    alpha_my_strong: float


def margin_from_scores(sorted_scores: List[float]) -> float:
    if len(sorted_scores) < 2:
        return 0.0
    return sorted_scores[1] - sorted_scores[0]


def fuse_with_gate(
    v3_scores: Dict[str, float],
    my_scores: Dict[str, float],
    shifts: Dict[str, int],
    p: GateParam,
) -> List[Tuple[str, float, int]]:
    v3n = minmax_lower_better(v3_scores)
    myn = minmax_lower_better(my_scores)

    v3_sorted = sorted(v3_scores.items(), key=lambda x: x[1])
    my_sorted = sorted(my_scores.items(), key=lambda x: x[1])
    m_v3 = margin_from_scores([s for _, s in v3_sorted])
    m_my = margin_from_scores([s for _, s in my_sorted])

    alpha = p.alpha_base
    if m_v3 >= p.margin_thr_v3 and m_v3 > m_my:
        alpha = p.alpha_v3_strong
    elif m_my >= p.margin_thr_my and m_my > m_v3:
        alpha = p.alpha_my_strong

    rows = []
    for name in v3_scores.keys():
        score = alpha * v3n[name] + (1.0 - alpha) * myn[name]
        rows.append((name, score, shifts.get(name, 0)))

    rows.sort(key=lambda x: x[1])
    return rows


def main() -> None:
    midi_paths = sorted(glob.glob(MIDI_GLOB))
    audio_paths = sorted(glob.glob(AUDIO_GLOB))

    labels = {}
    midi_names = [os.path.basename(p) for p in midi_paths]
    for ap in audio_paths:
        q = os.path.basename(ap)
        lb = infer_label(q, midi_names)
        if lb is not None:
            labels[q] = lb

    midi_v3 = {}
    midi_my = {}
    for mp in midi_paths:
        name = os.path.basename(mp)
        fv3 = extract_midi_features(mp)
        if fv3 is not None:
            midi_v3[name] = fv3
        fmy = extract_midi_mybest(mp)
        if fmy is not None:
            midi_my[name] = fmy

    cfg_v3 = build_v3_config()

    data = {}
    for ap in audio_paths:
        q = os.path.basename(ap)
        y, _ = librosa.load(ap, sr=22050, mono=True)

        rv3 = rank_query(extract_audio_features(y), midi_v3, cfg_v3)
        rs_v3 = {n: s for n, s, _ in rv3}
        shifts = {n: sh for n, _, sh in rv3}

        a_my = extract_audio_mybest(y)
        my = {}
        for name, mch in midi_my.items():
            sc, _ = dtw_mybest_score(a_my, mch)
            my[name] = sc

        data[q] = (rs_v3, my, shifts)

    best = None
    best_obj = -1.0
    best_ranks = None

    params = []
    for t_v3 in (0.005, 0.010, 0.015, 0.020, 0.030):
        for t_my in (0.005, 0.010, 0.015, 0.020, 0.030):
            for a_base in (0.2, 0.3, 0.4):
                for a_v3 in (0.5, 0.6, 0.7):
                    for a_my in (0.05, 0.1, 0.15):
                        params.append(GateParam(t_v3, t_my, a_base, a_v3, a_my))

    for p in params:
        preds = {}
        for q, (v3s, mys, shifts) in data.items():
            preds[q] = fuse_with_gate(v3s, mys, shifts, p)

        t1, t3, ranks = evaluate_method(preds, labels)
        obj = 0.7 * t1 + 0.3 * t3
        if obj > best_obj:
            best_obj = obj
            best = (p, t1, t3)
            best_ranks = ranks

    p, t1, t3 = best
    print("Best dynamic gate")
    print(
        f"margin_thr_v3={p.margin_thr_v3:.3f} margin_thr_my={p.margin_thr_my:.3f} "
        f"alpha_base={p.alpha_base:.2f} alpha_v3_strong={p.alpha_v3_strong:.2f} alpha_my_strong={p.alpha_my_strong:.2f}"
    )
    print(f"top1={t1:.3f} top3={t3:.3f}")
    print("Ranks:")
    for q in sorted(labels.keys()):
        print(f"{q}: label={labels[q]} rank={best_ranks.get(q, -1)}")


if __name__ == "__main__":
    main()
