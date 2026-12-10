"""On-disk embedding store: resumable per-video shards consolidated into flat arrays.

Layout of an index directory:
  shards/<video_id>.npz   emb (n,D) float16, start (n,), end (n,)   -- one file per video, atomic
  emb.npy, row_video.npy, row_start.npy, row_end.npy                -- consolidated, rows grouped by video
  videos.jsonl            -- one manifest record per indexed video (id, uri, duration, hash, row range)
  manifest.json           -- model revision, preprocessing config/hash, coverage, build cost

Rows are frames (start == end == pts) for frame encoders, or temporal windows for clip encoders.
Only media-derived data is stored here; dataset annotations never enter the index.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def shard_path(index_dir: Path, video_id: str) -> Path:
    return index_dir / "shards" / f"{video_id}.npz"


def write_shard(index_dir: Path, video_id: str, emb: np.ndarray, start: np.ndarray, end: np.ndarray,
                record: dict) -> None:
    p = shard_path(index_dir, video_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, emb=emb.astype(np.float16), start=np.asarray(start, np.float32),
             end=np.asarray(end, np.float32), record=json.dumps(record))
    os.replace(tmp, p)  # atomic: a shard either exists completely or not at all


def consolidate(index_dir: Path, video_ids: list[str], manifest: dict) -> dict:
    """Merge shards (in the given, deterministic order) into flat arrays + manifests."""
    embs, starts, ends, row_video, records = [], [], [], [], []
    offset = 0
    for vid in video_ids:
        p = shard_path(index_dir, vid)
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=False)
        n = z["emb"].shape[0]
        rec = json.loads(str(z["record"]))
        rec.update({"row_offset": offset, "row_count": n})
        row_video.append(np.full(n, len(records), np.int32))
        records.append(rec)
        embs.append(z["emb"]); starts.append(z["start"]); ends.append(z["end"])
        offset += n
    if not records:
        raise RuntimeError(f"no shards found in {index_dir}")
    np.save(index_dir / "emb.npy", np.concatenate(embs))
    np.save(index_dir / "row_video.npy", np.concatenate(row_video))
    np.save(index_dir / "row_start.npy", np.concatenate(starts))
    np.save(index_dir / "row_end.npy", np.concatenate(ends))
    with open(index_dir / "videos.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    manifest = dict(manifest, n_videos=len(records), n_rows=offset, dim=int(embs[0].shape[1]),
                    emb_bytes=int(sum(e.nbytes for e in embs)))
    with open(index_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


@dataclass
class EmbeddingStore:
    emb: np.ndarray          # (N, D) float32, L2-normalised
    row_video: np.ndarray    # (N,) index into `videos`
    row_start: np.ndarray    # (N,) seconds
    row_end: np.ndarray      # (N,) seconds
    videos: list[dict]
    manifest: dict

    @classmethod
    def load(cls, index_dir: str | Path) -> "EmbeddingStore":
        d = Path(index_dir)
        with open(d / "videos.jsonl", encoding="utf-8") as f:
            videos = [json.loads(l) for l in f]
        with open(d / "manifest.json", encoding="utf-8") as f:
            manifest = json.load(f)
        return cls(np.load(d / "emb.npy").astype(np.float32), np.load(d / "row_video.npy"),
                   np.load(d / "row_start.npy"), np.load(d / "row_end.npy"), videos, manifest)

    def subset(self, video_idx: list[int]) -> "EmbeddingStore":
        """A store restricted to the given videos (rows stay grouped by video, offsets rebuilt)."""
        embs, rv, rs, re_, vids, off = [], [], [], [], [], 0
        for new_i, i in enumerate(video_idx):
            r = dict(self.videos[i]); o, n = r["row_offset"], r["row_count"]
            embs.append(self.emb[o:o + n]); rs.append(self.row_start[o:o + n]); re_.append(self.row_end[o:o + n])
            rv.append(np.full(n, new_i, np.int32))
            r["row_offset"] = off; off += n
            vids.append(r)
        return EmbeddingStore(np.concatenate(embs), np.concatenate(rv), np.concatenate(rs),
                              np.concatenate(re_), vids, self.manifest)
