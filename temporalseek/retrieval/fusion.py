"""Weighted reciprocal rank fusion across evidence channels (embedding spaces are never mixed)."""
from __future__ import annotations

from collections import defaultdict
from typing import Hashable, Sequence


def weighted_rrf(rankings: dict[str, Sequence[Hashable]], weights: dict[str, float] | None = None,
                 k: int = 60) -> list[tuple[Hashable, float]]:
    """S(c) = sum_m w_m / (k + rank_m(c)), rank starting at 1; absent candidates contribute zero.

    `rankings` maps channel name -> candidates ordered best first.
    """
    scores: dict[Hashable, float] = defaultdict(float)
    for channel, ranked in rankings.items():
        w = 1.0 if weights is None else weights.get(channel, 0.0)
        for r, c in enumerate(ranked, start=1):
            scores[c] += w / (k + r)
    return sorted(scores.items(), key=lambda kv: (-kv[1], str(kv[0])))
