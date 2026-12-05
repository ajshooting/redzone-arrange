"""Score normalization and fusion methods (linear, RRF, normalized dynamic gate)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .matching import minmax

RankedList = List[Tuple[str, float, int]]


@dataclass(frozen=True)
class FusionParam:
    alpha_v3: float
    topk_from_v3: int
    outside_penalty: float


@dataclass(frozen=True)
class RRFParam:
    alpha_v3: float
    k_rrf: int
    both_top_n: int
    both_bonus: float


@dataclass(frozen=True)
class GateParam:
    margin_thr_v3: float
    margin_thr_my: float
    alpha_base: float
    alpha_v3_strong: float
    alpha_my_strong: float


def minmax_lower_better(scores: Dict[str, float]) -> Dict[str, float]:
    """Normalize lower-is-better scores into [0, 1]."""
    return minmax(scores, reverse=False)


def rank_from_scores(scores: Dict[str, float], shifts: Dict[str, int]) -> RankedList:
    rows = [(k, v, shifts.get(k, 0)) for k, v in scores.items()]
    rows.sort(key=lambda x: x[1])
    return rows


def _select_shift(
    name: str,
    alpha_v3: float,
    v3_shifts: Dict[str, int],
    my_shifts: Dict[str, int],
) -> int:
    """Pick estimated shift from the higher-weighted branch."""
    if alpha_v3 >= 0.5:
        return v3_shifts.get(name, my_shifts.get(name, 0))
    return my_shifts.get(name, v3_shifts.get(name, 0))


def fuse_scores(
    v3_scores: Dict[str, float],
    v3_shifts: Dict[str, int],
    my_scores: Dict[str, float],
    my_shifts: Dict[str, int],
    param: FusionParam,
) -> RankedList:
    """Linearly fuse min-max normalized V3 and MY-BEST scores with top-K gating."""
    common_names = [n for n in v3_scores.keys() if n in my_scores]
    if not common_names:
        return []

    v3_sub = {n: v3_scores[n] for n in common_names}
    my_sub = {n: my_scores[n] for n in common_names}

    v3_n = minmax_lower_better(v3_sub)
    my_n = minmax_lower_better(my_sub)

    v3_rank = sorted(common_names, key=lambda k: v3_sub[k])
    selected = set(v3_rank[: param.topk_from_v3])

    fused: Dict[str, float] = {}
    fused_shift: Dict[str, int] = {}

    for name in common_names:
        score = param.alpha_v3 * v3_n[name] + (1.0 - param.alpha_v3) * my_n[name]
        if name not in selected:
            score += param.outside_penalty
        fused[name] = score
        fused_shift[name] = _select_shift(name, param.alpha_v3, v3_shifts, my_shifts)

    return rank_from_scores(fused, fused_shift)


def rank_fuse_rrf(
    ranked_v3: RankedList,
    ranked_my: RankedList,
    p: RRFParam,
) -> RankedList:
    """Fuse two ranked lists with Reciprocal Rank Fusion + consensus top-N bonus."""
    rank_v3 = {name: i + 1 for i, (name, _, _) in enumerate(ranked_v3)}
    rank_my = {name: i + 1 for i, (name, _, _) in enumerate(ranked_my)}

    top_v3 = {name for name, _, _ in ranked_v3[: p.both_top_n]}
    top_my = {name for name, _, _ in ranked_my[: p.both_top_n]}

    v3_shifts = {name: sh for name, _, sh in ranked_v3}
    my_shifts = {name: sh for name, _, sh in ranked_my}

    names = list(rank_v3.keys())
    fused: List[Tuple[str, float, int]] = []

    for name in names:
        rv3 = rank_v3[name]
        rmy = rank_my.get(name, len(names) + 1)
        score = p.alpha_v3 / (p.k_rrf + rv3) + (1.0 - p.alpha_v3) / (p.k_rrf + rmy)
        if name in top_v3 and name in top_my:
            score += p.both_bonus
        shift = _select_shift(name, p.alpha_v3, v3_shifts, my_shifts)
        fused.append((name, score, shift))

    fused.sort(key=lambda x: x[1], reverse=True)
    return [(name, -score, sh) for name, score, sh in fused]


def margin_from_scores(sorted_scores: List[float]) -> float:
    """Return 2nd - 1st score margin (for lower-is-better sorted scores)."""
    finite = [s for s in sorted_scores if np.isfinite(s)]
    if len(finite) < 2:
        return 0.0
    return float(finite[1] - finite[0])


def fuse_with_gate(
    v3_scores: Dict[str, float],
    my_scores: Dict[str, float],
    v3_shifts: Dict[str, int],
    p: GateParam,
    my_shifts: Optional[Dict[str, int]] = None,
) -> RankedList:
    """Dynamically choose fusion weight alpha using scale-matched normalized margins.

    Fixes the scale-mismatch bug where raw DTW margins were previously compared
    directly against [0, 1]-normalized V3 margins.
    """
    common_names = [n for n in v3_scores.keys() if n in my_scores]
    if not common_names:
        return []

    v3n = minmax_lower_better({n: v3_scores[n] for n in common_names})
    myn = minmax_lower_better({n: my_scores[n] for n in common_names})

    # Compute margins on the normalized [0, 1] distributions so both branches
    # share an identical scale.
    m_v3 = margin_from_scores(sorted(v3n.values()))
    m_my = margin_from_scores(sorted(myn.values()))

    alpha = p.alpha_base
    if m_v3 >= p.margin_thr_v3 and m_v3 > m_my:
        alpha = p.alpha_v3_strong
    elif m_my >= p.margin_thr_my and m_my > m_v3:
        alpha = p.alpha_my_strong

    my_sh = my_shifts if my_shifts is not None else v3_shifts
    rows: RankedList = []
    for name in common_names:
        score = alpha * v3n[name] + (1.0 - alpha) * myn[name]
        shift = _select_shift(name, alpha, v3_shifts, my_sh)
        rows.append((name, score, shift))

    rows.sort(key=lambda x: x[1])
    return rows
