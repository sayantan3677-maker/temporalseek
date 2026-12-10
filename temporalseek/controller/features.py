"""Cheap per-query uncertainty signals computed from a first-stage ranked moment list.

These are the controller state `x` (blueprint section 6): no extra model calls are needed.
Raw similarities are never interpreted as probabilities; they only feed a fitted calibrator.
"""
from __future__ import annotations

import numpy as np

from ..retrieval.search import Moment

FEATURE_NAMES = [
    "top1_score", "margin_1_2", "margin_1_5", "margin_1_10", "top10_std", "top10_entropy",
    "top10_n_videos", "top10_frac_top1_video", "top1_len_s", "query_n_words",
]


def query_features(preds: list[Moment], query_text: str, temperature: float = 0.02) -> np.ndarray:
    if not preds:
        return np.zeros(len(FEATURE_NAMES), np.float32)
    s = np.array([m.score for m in preds[:10]], np.float64)
    pad = np.pad(s, (0, 10 - len(s)), constant_values=s[-1])
    p = np.exp((pad - pad.max()) / temperature)
    p /= p.sum()
    vids = [m.video_id for m in preds[:10]]
    return np.array([
        pad[0], pad[0] - pad[1], pad[0] - pad[4], pad[0] - pad[9], pad.std(),
        float(-(p * np.log(p + 1e-12)).sum()),
        len(set(vids)), vids.count(vids[0]) / len(vids),
        preds[0].end_s - preds[0].start_s, len(query_text.split()),
    ], np.float32)
