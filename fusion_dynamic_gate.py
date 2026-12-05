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
from redzone_arrange.fusion import GateParam, fuse_with_gate, margin_from_scores
from redzone_arrange.labels import evaluate_loocv, evaluate_method, evaluate_mrr, infer_label
from redzone_arrange.matching import dtw_mybest_score, rank_query


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search normalized dynamic-gate fusion (+ LOOCV)")
    parser.add_argument("--audio-glob", default=None, help="Audio file/dir/glob")
    parser.add_argument("--midi-glob", default=DEFAULT_MIDI_GLOB, help="MIDI dir/glob")
    return parser.parse_args()


def main(audio_glob: Optional[str] = None, midi_glob: Optional[str] = DEFAULT_MIDI_GLOB) -> None:
    midi_paths = resolve_midi_paths(midi_glob)
    audio_paths = resolve_audio_paths(audio_glob)
    if not midi_paths or not audio_paths:
        raise RuntimeError("Missing audio or MIDI files")

    labels: Dict[str, str] = {}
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

    data: Dict[str, Tuple[Dict[str, float], Dict[str, float], Dict[str, int], Dict[str, int]]] = {}
    for ap in audio_paths:
        q = os.path.basename(ap)
        y, _ = librosa.load(ap, sr=SR, mono=True)

        rv3 = rank_query(extract_audio_features(y), midi_v3, cfg_v3)
        rs_v3 = {n: s for n, s, _ in rv3}
        v3_shifts = {n: sh for n, _, sh in rv3}

        a_my = extract_audio_mybest(y)
        my_scores: Dict[str, float] = {}
        my_shifts: Dict[str, int] = {}
        for name, mch in midi_my.items():
            sc, sh = dtw_mybest_score(a_my, mch)
            my_scores[name] = sc
            my_shifts[name] = sh

        data[q] = (rs_v3, my_scores, v3_shifts, my_shifts)

    params: List[GateParam] = []
    # Thresholds are on [0, 1] min-max normalized margins for both branches.
    for t_v3 in (0.01, 0.03, 0.05, 0.08, 0.12):
        for t_my in (0.01, 0.03, 0.05, 0.08, 0.12):
            for a_base in (0.2, 0.3, 0.4):
                for a_v3 in (0.5, 0.6, 0.7):
                    for a_my in (0.05, 0.1, 0.15):
                        params.append(GateParam(t_v3, t_my, a_base, a_v3, a_my))

    def predict_for_param(q: str, p: GateParam) -> List[Tuple[str, float, int]]:
        v3s, mys, v3_sh, my_sh = data[q]
        return fuse_with_gate(v3s, mys, v3_sh, p, my_shifts=my_sh)

    best = None
    best_obj = -1.0
    best_ranks: Dict[str, int] = {}

    for p in params:
        preds = {q: predict_for_param(q, p) for q in data.keys()}
        t1, t3, ranks = evaluate_method(preds, labels)
        obj = 0.7 * t1 + 0.3 * t3 + 0.05 * evaluate_mrr(ranks)
        if obj > best_obj:
            best_obj = obj
            best = (p, t1, t3)
            best_ranks = ranks

    loocv_t1, loocv_t3, loocv_ranks, _ = evaluate_loocv(params, labels, predict_for_param)

    assert best is not None
    p, t1, t3 = best
    print("Best dynamic gate (normalized margins)")
    print(
        f"margin_thr_v3={p.margin_thr_v3:.3f} margin_thr_my={p.margin_thr_my:.3f} "
        f"alpha_base={p.alpha_base:.2f} alpha_v3_strong={p.alpha_v3_strong:.2f} alpha_my_strong={p.alpha_my_strong:.2f}"
    )
    print(f"In-sample: top1={t1:.3f} top3={t3:.3f} mrr={evaluate_mrr(best_ranks):.3f}")
    print(f"LOOCV:     top1={loocv_t1:.3f} top3={loocv_t3:.3f} mrr={evaluate_mrr(loocv_ranks):.3f}")
    print("Ranks (in / LOOCV):")
    for q in sorted(labels.keys()):
        print(f"{q}: label={labels[q]} in={best_ranks.get(q, -1)} loocv={loocv_ranks.get(q, -1)}")


if __name__ == "__main__":
    args = parse_args()
    main(audio_glob=args.audio_glob, midi_glob=args.midi_glob)
