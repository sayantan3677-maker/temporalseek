"""Exact window search over the corpus, temporal NMS, video-level and in-video scoring."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..indexing.store import EmbeddingStore
from ..ingestion.windows import multiscale_windows


@dataclass(frozen=True)
class Moment:
    video_id: str
    start_s: float
    end_s: float
    score: float


def tiou(s1: float, e1: float, s2: float, e2: float) -> float:
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    return inter / union if union > 0 else 0.0


def temporal_nms(cands: list[tuple[int, float, float, float]], thr: float, topk: int
                 ) -> list[tuple[int, float, float, float]]:
    """Greedy NMS over (video_idx, start, end, score) sorted by descending score.
    Suppression only applies between windows of the same video."""
    kept: list[tuple[int, float, float, float]] = []
    by_video: dict[int, list[tuple[float, float]]] = {}
    for v, s, e, sc in cands:
        prev = by_video.setdefault(v, [])
        if any(tiou(s, e, ps, pe) > thr for ps, pe in prev):
            continue
        prev.append((s, e))
        kept.append((v, s, e, sc))
        if len(kept) >= topk:
            break
    return kept


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class WindowIndex:
    """Flat inner-product index over temporal windows; rows are contiguous per video."""

    def __init__(self, emb: np.ndarray, video_idx: np.ndarray, start: np.ndarray, end: np.ndarray,
                 video_ids: list[str]):
        import faiss

        self.emb = np.ascontiguousarray(emb, dtype=np.float32)
        self.video_idx, self.start, self.end = video_idx, start, end
        self.video_ids = video_ids
        self.vid_to_idx = {v: i for i, v in enumerate(video_ids)}
        # first row of each video (rows are grouped by video, in video order)
        self.offsets = np.searchsorted(video_idx, np.arange(len(video_ids)), side="left")
        self.counts = np.diff(np.append(self.offsets, len(video_idx)))
        self.faiss = faiss.IndexFlatIP(self.emb.shape[1])
        self.faiss.add(self.emb)

    # ---- construction -------------------------------------------------------------------
    @classmethod
    def from_frames(cls, store: EmbeddingStore, lengths: list[float], stride_ratio: float = 0.5
                    ) -> "WindowIndex":
        """Pool independent frame vectors (mean, re-normalised) into multi-scale windows."""
        embs, vidx, starts, ends = [], [], [], []
        for i, rec in enumerate(store.videos):
            o, n = rec["row_offset"], rec["row_count"]
            F, pts = store.emb[o:o + n], store.row_start[o:o + n]
            for s, e in multiscale_windows(rec["duration_s"], lengths, stride_ratio):
                m = (pts >= s) & (pts < e)
                if not m.any():  # window between samples: fall back to the nearest frame
                    m = np.zeros(n, bool)
                    m[np.argmin(np.abs(pts - (s + e) / 2))] = True
                embs.append(F[m].mean(0)); vidx.append(i); starts.append(s); ends.append(e)
        return cls(_l2(np.stack(embs)), np.asarray(vidx, np.int32), np.asarray(starts, np.float32),
                   np.asarray(ends, np.float32), [r["video_id"] for r in store.videos])

    @classmethod
    def from_clips(cls, store: EmbeddingStore, lengths: list[float] | None = None) -> "WindowIndex":
        """Use stored clip vectors directly, optionally restricted to given window lengths.
        Whole-video windows of short videos are always kept so every video stays searchable."""
        keep = np.ones(len(store.emb), bool)
        if lengths is not None:
            dur = store.row_end - store.row_start
            full = np.array([abs(d - store.videos[v]["duration_s"]) < 0.05
                             for d, v in zip(dur, store.row_video)])
            keep = np.isin(np.round(dur, 2), np.round(np.asarray(lengths, np.float32), 2)) | full
        return cls(store.emb[keep], store.row_video[keep], store.row_start[keep], store.row_end[keep],
                   [r["video_id"] for r in store.videos])

    # ---- search -------------------------------------------------------------------------
    def search(self, q: np.ndarray, topk_windows: int = 1000, topk_moments: int = 100,
               nms_thr: float = 0.5) -> list[list[Moment]]:
        """Corpus-level moments for each query vector (rows of q)."""
        q = np.ascontiguousarray(np.atleast_2d(q), dtype=np.float32)
        D, I = self.faiss.search(q, min(topk_windows, len(self.emb)))
        out = []
        for d, idx in zip(D, I):
            cands = [(int(self.video_idx[j]), float(self.start[j]), float(self.end[j]), float(s))
                     for s, j in zip(d, idx) if j >= 0]
            out.append([Moment(self.video_ids[v], s, e, sc)
                        for v, s, e, sc in temporal_nms(cands, nms_thr, topk_moments)])
        return out

    def video_scores(self, q: np.ndarray) -> np.ndarray:
        """(Q, V) video relevance = best window score in the video."""
        sims = np.atleast_2d(q).astype(np.float32) @ self.emb.T
        return np.maximum.reduceat(sims, self.offsets, axis=1)

    def search_in_video(self, q: np.ndarray, video_id: str, topk_moments: int = 100,
                        nms_thr: float = 0.5) -> list[Moment]:
        """Single-video moment retrieval (video known): rank only that video's windows."""
        v = self.vid_to_idx.get(video_id)
        if v is None:
            return []
        o, n = int(self.offsets[v]), int(self.counts[v])
        sims = self.emb[o:o + n] @ q.astype(np.float32)
        order = np.argsort(-sims)
        cands = [(v, float(self.start[o + j]), float(self.end[o + j]), float(sims[j])) for j in order]
        return [Moment(video_id, s, e, sc) for _, s, e, sc in temporal_nms(cands, nms_thr, topk_moments)]
