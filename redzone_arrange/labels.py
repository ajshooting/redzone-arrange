"""Label inference from audio filenames and ranking evaluation metrics."""

from __future__ import annotations

import os
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

TParam = TypeVar("TParam")
RankedList = List[Tuple[str, float, int]]

_YOUTUBE_ID_RE = re.compile(r"\s*\[[A-Za-z0-9_-]{8,15}\]\s*$")


def strip_audio_metadata(filename: str) -> str:
    """Strip file extension and trailing YouTube-style [video_id] suffix."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    stem = _YOUTUBE_ID_RE.sub("", stem)
    return stem.strip()


def normalize_text(s: str) -> str:
    """Normalize ASCII tokens to uppercase space-separated words."""
    s = s.upper()
    s = re.sub(r"[^A-Z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def midi_patterns(midi_name: str) -> List[str]:
    """Build candidate normalized title patterns from a MIDI filename."""
    stem = os.path.splitext(os.path.basename(midi_name))[0]
    n = normalize_text(stem)
    words = n.split()

    patterns = [n]
    if "ZONE" in words:
        idx = words.index("ZONE")
        core = words[:idx]
        if core:
            patterns.append(" ".join(core))
            if len(core) > 1:
                patterns.append(core[0])

    uniq: List[str] = []
    for p in patterns:
        if p and p not in uniq:
            uniq.append(p)
    return uniq


def _match_pattern_quality(pattern: str, normalized_title: str) -> Optional[Tuple[int, int, int]]:
    """Return match quality tuple if pattern matches title, else None.

    Quality tuple ordering (higher is better):
      1. match_kind:
         - 3: exact word-boundary match (e.g. ``SECOND`` in ``SECOND KANA ZONE``)
         - 2: concatenated ZONE prefix match (e.g. ``YOUKAI`` in ``YOUKAIZONE``)
      2. number of matched words
      3. character length of matched pattern
    """
    word_re = re.compile(rf"(?:^| ){re.escape(pattern)}(?:$| )")
    if word_re.search(normalized_title):
        return (3, len(pattern.split()), len(pattern))

    # Handle concatenated forms like "YOUKAIZONE" or "MORIYAZONE"
    if " " not in pattern and pattern != "ZONE":
        concat_re = re.compile(rf"(?:^| ){re.escape(pattern)}ZONE(?:$| )")
        if concat_re.search(normalized_title):
            return (2, 1, len(pattern))

    return None


def infer_label(audio_name: str, midi_names: Sequence[str]) -> Optional[str]:
    """Infer ground-truth MIDI filename from an audio filename safely."""
    clean_title = strip_audio_metadata(audio_name)
    normalized_title = normalize_text(clean_title)
    if not normalized_title:
        return None

    matches: List[Tuple[Tuple[int, int, int], int, str]] = []
    for midi in midi_names:
        best_q: Optional[Tuple[int, int, int]] = None
        for p in midi_patterns(midi):
            q = _match_pattern_quality(p, normalized_title)
            if q is not None and (best_q is None or q > best_q):
                best_q = q
        if best_q is not None:
            # On equal match quality, prefer the shorter/more exact MIDI stem
            # (e.g. "RED ZONE.mid" over "RED ZONE SHRINE.mid" when title is "REDZONE").
            matches.append((best_q, -len(normalize_text(os.path.splitext(midi)[0])), midi))

    if not matches:
        return None

    matches.sort(reverse=True)
    return matches[0][2]


def evaluate_method(
    predictions: Dict[str, RankedList],
    labels: Dict[str, str],
) -> Tuple[float, float, Dict[str, int]]:
    """Compute Top-1, Top-3 accuracy, and per-query ranks."""
    total = 0
    hit1 = 0
    hit3 = 0
    ranks: Dict[str, int] = {}

    for q_name, label in labels.items():
        if q_name not in predictions:
            continue
        names = [n for n, _, _ in predictions[q_name]]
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


def evaluate_mrr(ranks: Dict[str, int]) -> float:
    """Compute Mean Reciprocal Rank (MRR) from rank dictionary."""
    if not ranks:
        return 0.0
    return float(sum(1.0 / r for r in ranks.values() if r > 0) / len(ranks))


def evaluate_loocv(
    params: Sequence[TParam],
    labels: Dict[str, str],
    predict_fn: Callable[[str, TParam], RankedList],
    objective_fn: Optional[Callable[[float, float, Dict[str, int]], float]] = None,
) -> Tuple[float, float, Dict[str, int], Dict[str, TParam]]:
    """Leave-One-Out Cross-Validation over labeled queries.

    For each held-out query, chooses the best parameter on the remaining N-1
    queries, then evaluates that chosen parameter on the held-out query.
    """
    if objective_fn is None:
        objective_fn = lambda t1, t3, rks: 0.7 * t1 + 0.3 * t3 + 0.05 * evaluate_mrr(rks)

    query_names = sorted(labels.keys())
    if len(query_names) < 2 or not params:
        return 0.0, 0.0, {}, {}

    # Precompute predictions per (param_idx, query) to avoid redundant work.
    cache: List[Dict[str, RankedList]] = []
    for p in params:
        cache.append({q: predict_fn(q, p) for q in query_names})

    held_out_preds: Dict[str, RankedList] = {}
    chosen_params: Dict[str, TParam] = {}

    for held_q in query_names:
        train_labels = {q: lb for q, lb in labels.items() if q != held_q}
        best_idx = 0
        best_obj = -1.0
        for idx in range(len(params)):
            t1, t3, rks = evaluate_method(cache[idx], train_labels)
            obj = objective_fn(t1, t3, rks)
            if obj > best_obj:
                best_obj = obj
                best_idx = idx
        held_out_preds[held_q] = cache[best_idx][held_q]
        chosen_params[held_q] = params[best_idx]

    top1, top3, ranks = evaluate_method(held_out_preds, labels)
    return top1, top3, ranks, chosen_params
