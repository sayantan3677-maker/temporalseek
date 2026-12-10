"""VCMR / VR / SVMR recall metrics (TVR-style, as used by VERIFIED) with bootstrap CIs.

VCMR  {m}/r{K}: a query is a hit if any of its top-K corpus moments is in the ground-truth video
                with tIoU >= m.
SVMR  {m}/r{K}: same, with predictions restricted to the ground-truth video.
VR    r{K}:     ground-truth video among the top-K ranked videos.
All values are percentages over ALL queries; queries whose video is not indexed count as misses.
"""
from __future__ import annotations

import numpy as np

from ..retrieval.search import Moment, tiou

KS = (1, 5, 10, 100)
IOUS = (0.5, 0.7)


def first_hit_rank(preds: list[Moment], video_id: str, gs: float, ge: float, iou: float) -> int:
    """1-based rank of the first correct moment, or 0 if none."""
    for r, m in enumerate(preds, start=1):
        if m.video_id == video_id and tiou(m.start_s, m.end_s, gs, ge) >= iou:
            return r
    return 0


def recall_table(ranks: np.ndarray, ks=KS) -> dict[str, float]:
    return {f"r{k}": float(100.0 * np.mean((ranks > 0) & (ranks <= k))) for k in ks}


def bootstrap_ci(hits: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
                 ) -> tuple[float, float]:
    """Percentile bootstrap CI (in %) for the mean of a 0/1 per-query vector."""
    rng = np.random.default_rng(seed)
    n = len(hits)
    means = hits[rng.integers(0, n, size=(n_boot, n))].mean(1) * 100.0
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def moment_metrics(preds: list[list[Moment]], gts: list[tuple[str, float, float]], ks=KS, ious=IOUS
                   ) -> tuple[dict, dict[str, np.ndarray]]:
    """Returns (metrics, per-query first-hit ranks keyed by IoU threshold)."""
    out, ranks_by_iou = {}, {}
    for m in ious:
        ranks = np.array([first_hit_rank(p, v, s, e, m) for p, (v, s, e) in zip(preds, gts)])
        ranks_by_iou[str(m)] = ranks
        tab = recall_table(ranks, ks)
        lo, hi = bootstrap_ci((ranks == 1).astype(np.float64))
        tab["r1_ci95"] = [lo, hi]
        out[str(m)] = tab
    return out, ranks_by_iou


def top1_miou(preds: list[list[Moment]], gts: list[tuple[str, float, float]]) -> float:
    v = [tiou(p[0].start_s, p[0].end_s, s, e) if p and p[0].video_id == vid else 0.0
         for p, (vid, s, e) in zip(preds, gts)]
    return float(100.0 * np.mean(v))
