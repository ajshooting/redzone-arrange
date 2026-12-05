import glob
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import pretty_midi

from zone_match_tune_v3 import Config, extract_audio_features, extract_midi_features, rank_query


SR = 22050
HOP_LENGTH = 512
CHROMA_FS = SR / HOP_LENGTH
SHIFT_RANGE = (-3, -2, -1, 0, 1, 2, 3)
TOP_K_PITCHES = 3

AUDIO_GLOB = "zone_sounds2/*.mp3"
MIDI_GLOB = "ZONES_midi/*.mid"


@dataclass(frozen=True)
class FusionParam:
    alpha_v3: float
    topk_from_v3: int
    outside_penalty: float


def normalize_text(s: str) -> str:
    s = s.upper()
    s = re.sub(r"[^A-Z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def midi_patterns(midi_name: str) -> List[str]:
    stem = os.path.splitext(midi_name)[0]
    n = normalize_text(stem)
    words = n.split()

    patterns = [n]

    if "ZONE" in words:
        idx = words.index("ZONE")
        core = words[:idx]
        if core:
            patterns.append(" ".join(core))
            patterns.append(core[0])

    if words:
        patterns.append(words[0])

    uniq = []
    for p in patterns:
        if p and p not in uniq:
            uniq.append(p)
    return uniq


def infer_label(audio_name: str, midi_names: Sequence[str]) -> Optional[str]:
    t = normalize_text(audio_name)

    matches = []
    for midi in midi_names:
        best_score = -1
        for p in midi_patterns(midi):
            if p in t:
                best_score = max(best_score, len(p.split()))
        if best_score >= 0:
            matches.append((best_score, len(normalize_text(midi)), midi))

    if not matches:
        return None

    matches.sort(reverse=True)
    return matches[0][2]


def filter_top_k_chroma(chroma: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros_like(chroma)
    for i in range(chroma.shape[1]):
        frame = chroma[:, i]
        idx = np.argsort(frame)[-k:]
        out[idx, i] = frame[idx]
    return out


def frame_max_normalize(chroma: np.ndarray) -> np.ndarray:
    chroma = np.nan_to_num(chroma, nan=0.0, posinf=0.0, neginf=0.0)
    m = np.max(chroma, axis=0)
    m[m == 0.0] = 1.0
    return chroma / m


def extract_audio_mybest(y: np.ndarray) -> np.ndarray:
    y_harm, _ = librosa.effects.hpss(y)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=SR, hop_length=HOP_LENGTH)
    chroma = filter_top_k_chroma(chroma, k=TOP_K_PITCHES)
    return frame_max_normalize(chroma)


def extract_midi_mybest(midi_path: str) -> Optional[np.ndarray]:
    try:
        midi = pretty_midi.PrettyMIDI(midi_path)
    except Exception:
        return None

    filtered = pretty_midi.PrettyMIDI()
    for inst in midi.instruments:
        if not inst.is_drum:
            filtered.instruments.append(inst)

    if not filtered.instruments:
        return None

    chroma = filtered.get_chroma(fs=CHROMA_FS)
    beats = midi.get_beats()
    trim_time = beats[4] if len(beats) >= 5 else 0.0
    trim_frames = int(trim_time * CHROMA_FS)
    if trim_frames >= chroma.shape[1]:
        return None

    chroma = chroma[:, trim_frames:]
    return frame_max_normalize(chroma)


def dtw_mybest_score(chroma_audio: np.ndarray, chroma_midi: np.ndarray) -> Tuple[float, int]:
    best_score = float("inf")
    best_shift = 0

    step_sizes = np.array([[1, 1], [1, 2], [2, 1]])
    step_weights = np.array([0.0, 0.1, 0.1])

    for shift in SHIFT_RANGE:
        shifted = np.roll(chroma_midi, shift % 12, axis=0)

        if chroma_audio.shape[1] <= shifted.shape[1]:
            x = chroma_audio
            y = shifted
        else:
            x = shifted
            y = chroma_audio

        try:
            d, wp = librosa.sequence.dtw(
                X=x,
                Y=y,
                metric="cosine",
                subseq=True,
                step_sizes_sigma=step_sizes,
                weights_add=step_weights,
            )
            sc = float(np.nanmin(d[-1, :])) / max(len(wp), 1)
        except Exception:
            sc = float("inf")

        if sc < best_score:
            best_score = sc
            best_shift = shift

    return best_score, best_shift


def minmax_lower_better(scores: Dict[str, float]) -> Dict[str, float]:
    vals = np.array([v for v in scores.values() if np.isfinite(v)], dtype=np.float64)
    if vals.size == 0:
        return {k: 1.0 for k in scores.keys()}

    lo = float(np.min(vals))
    hi = float(np.max(vals))

    out: Dict[str, float] = {}
    if hi - lo < 1e-8:
        for k, v in scores.items():
            out[k] = 0.0 if np.isfinite(v) else 1.0
        return out

    for k, v in scores.items():
        if np.isfinite(v):
            out[k] = (v - lo) / (hi - lo)
        else:
            out[k] = 1.0
    return out


def rank_from_scores(scores: Dict[str, float], shifts: Dict[str, int]) -> List[Tuple[str, float, int]]:
    rows = [(k, v, shifts.get(k, 0)) for k, v in scores.items()]
    rows.sort(key=lambda x: x[1])
    return rows


def evaluate_method(
    predictions: Dict[str, List[Tuple[str, float, int]]],
    labels: Dict[str, str],
) -> Tuple[float, float, Dict[str, int]]:
    total = 0
    hit1 = 0
    hit3 = 0
    ranks: Dict[str, int] = {}

    for q_name, label in labels.items():
        ranked = predictions[q_name]
        names = [n for n, _, _ in ranked]
        if label not in names:
            continue
        total += 1
        r = names.index(label) + 1
        ranks[q_name] = r
        if r == 1:
            hit1 += 1
        if r <= 3:
            hit3 += 1

    if total == 0:
        return 0.0, 0.0, ranks
    return hit1 / total, hit3 / total, ranks


def build_v3_config() -> Config:
    return Config(
        name="v3_tuned",
        w_all=0.8,
        w_mel=0.2,
        w_onset=0.0,
        w_dtw=0.0,
        dtw_topk=0,
        rates=(0.96, 1.00, 1.04),
        shifts=SHIFT_RANGE,
    )


def fuse_scores(
    v3_scores: Dict[str, float],
    v3_shifts: Dict[str, int],
    my_scores: Dict[str, float],
    my_shifts: Dict[str, int],
    param: FusionParam,
) -> List[Tuple[str, float, int]]:
    v3_n = minmax_lower_better(v3_scores)
    my_n = minmax_lower_better(my_scores)

    v3_rank = sorted(v3_scores.keys(), key=lambda k: v3_scores[k])
    selected = set(v3_rank[: param.topk_from_v3])

    fused: Dict[str, float] = {}
    fused_shift: Dict[str, int] = {}

    for name in v3_scores.keys():
        score = param.alpha_v3 * v3_n[name] + (1.0 - param.alpha_v3) * my_n[name]
        if name not in selected:
            score += param.outside_penalty
        fused[name] = score
        fused_shift[name] = v3_shifts.get(name, my_shifts.get(name, 0))

    return rank_from_scores(fused, fused_shift)


def main() -> None:
    midi_paths = sorted(glob.glob(MIDI_GLOB))
    audio_paths = sorted(glob.glob(AUDIO_GLOB))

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

    # Prepare V3 midi features.
    midi_v3: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for mp in midi_paths:
        feat = extract_midi_features(mp)
        if feat is not None:
            midi_v3[os.path.basename(mp)] = feat

    # Prepare MY-BEST midi features.
    midi_my: Dict[str, np.ndarray] = {}
    for mp in midi_paths:
        ch = extract_midi_mybest(mp)
        if ch is not None:
            midi_my[os.path.basename(mp)] = ch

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

        # v3 prediction
        a_v3 = extract_audio_features(y)
        ranked_v3 = rank_query(a_v3, midi_v3, cfg_v3)
        v3_preds[q_name] = ranked_v3
        per_query_v3_scores[q_name] = {n: s for n, s, _ in ranked_v3}
        per_query_v3_shifts[q_name] = {n: sh for n, _, sh in ranked_v3}

        # MY-BEST prediction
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

    # Evaluate baselines.
    v3_top1, v3_top3, v3_ranks = evaluate_method(v3_preds, labels)
    my_top1, my_top3, my_ranks = evaluate_method(my_preds, labels)

    # Fusion search.
    fusion_params: List[FusionParam] = []
    for alpha in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        for topk in (8, 12, 16, 24, 52):
            for pen in (0.05, 0.10, 0.15, 0.20):
                fusion_params.append(FusionParam(alpha_v3=alpha, topk_from_v3=topk, outside_penalty=pen))

    best_param = None
    best_obj = -1.0
    best_preds: Dict[str, List[Tuple[str, float, int]]] = {}
    best_ranks: Dict[str, int] = {}
    best_top1 = 0.0
    best_top3 = 0.0

    for p in fusion_params:
        fused_preds: Dict[str, List[Tuple[str, float, int]]] = {}
        for ap in audio_paths:
            q_name = os.path.basename(ap)
            fused_preds[q_name] = fuse_scores(
                per_query_v3_scores[q_name],
                per_query_v3_shifts[q_name],
                per_query_my_scores[q_name],
                per_query_my_shifts[q_name],
                p,
            )

        top1, top3, ranks = evaluate_method(fused_preds, labels)
        obj = 0.7 * top1 + 0.3 * top3
        if obj > best_obj:
            best_obj = obj
            best_param = p
            best_preds = fused_preds
            best_ranks = ranks
            best_top1 = top1
            best_top3 = top3

    print("\n==== Metrics on zone_sounds2 ====")
    print(f"MY-BEST   top1={my_top1:.3f} top3={my_top3:.3f}")
    print(f"V3-TUNED  top1={v3_top1:.3f} top3={v3_top3:.3f}")
    print(f"FUSION    top1={best_top1:.3f} top3={best_top3:.3f}")

    if best_param is not None:
        print("\nBest fusion params:")
        print(
            f"alpha_v3={best_param.alpha_v3:.2f}, "
            f"topk_from_v3={best_param.topk_from_v3}, "
            f"outside_penalty={best_param.outside_penalty:.2f}"
        )

    print("\n==== True Label Ranks ====")
    for q in sorted(labels.keys()):
        lb = labels[q]
        r_my = my_ranks.get(q, -1)
        r_v3 = v3_ranks.get(q, -1)
        r_fu = best_ranks.get(q, -1)
        print(f"{q}")
        print(f"  label={lb}")
        print(f"  MY-BEST rank={r_my}")
        print(f"  V3 rank={r_v3}")
        print(f"  FUSION rank={r_fu}")

    print("\n==== Fusion Top-5 ====")
    for q in sorted(best_preds.keys()):
        print(f"\nQuery: {q}")
        for i, (name, score, shift) in enumerate(best_preds[q][:5], start=1):
            print(f"  {i}. {name:28s} score={score:.4f} shift={shift:+d}")


if __name__ == "__main__":
    main()
