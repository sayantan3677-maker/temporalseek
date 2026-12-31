"""Offline indexing: probe -> decode (PTS) -> encode -> resumable shards -> consolidated store.

Usage: python scripts/build_index.py configs/<exp>.yaml [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from temporalseek.config import index_dir, load_config, stable_hash  # noqa: E402
from temporalseek.evaluation.verified import corpus_video_ids, load_queries, resolve_videos, select_fold  # noqa: E402
from temporalseek.indexing.store import consolidate, shard_path, write_shard  # noqa: E402
from temporalseek.ingestion.decode import sample_frames  # noqa: E402
from temporalseek.ingestion.probe import probe, sha256_file  # noqa: E402
from temporalseek.ingestion.windows import multiscale_windows  # noqa: E402
from temporalseek.models import build_encoder  # noqa: E402


class VideoDataset(Dataset):
    """Decoding runs in worker processes; failures are returned, not raised, so one corrupt
    file cannot kill a long indexing job. `prep` (optional) turns the frames into model inputs here, so that
    the GPU does not wait for it."""

    def __init__(self, items: list[tuple[str, Path]], fps: float, max_side: int | None, prep=None):
        self.items, self.fps, self.max_side, self.prep = items, fps, max_side, prep

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        vid, path = self.items[i]
        try:
            meta = probe(path)
            pts, frames = sample_frames(path, self.fps, self.max_side)
            if not frames:
                raise ValueError("no decodable frames")
            if not meta["duration_s"]:
                meta["duration_s"] = pts[-1]
            meta["sha256"] = sha256_file(path)
            if self.prep:
                frames = self.prep(frames)
            return {"video_id": vid, "path": str(path), "meta": meta, "pts": pts, "frames": frames}
        except Exception as e:  # noqa: BLE001
            return {"video_id": vid, "path": str(path), "error": f"{type(e).__name__}: {e}"}


def one_thread(_):
    """The workers already run in parallel; more threads in each of them only slow the machine down."""
    torch.set_num_threads(1)
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--limit", type=int, default=None, help="debug only: index the first N videos")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds, ix = cfg["dataset"], cfg["index"]

    # The corpus is defined by the split's video ids only; query text is never read here.
    video_ids = corpus_video_ids(select_fold(load_queries(cfg["paths"]["anno_root"], ds["name"], ds["split"]), ds))
    found, missing = resolve_videos(video_ids, cfg["paths"]["video_root"], ds.get("video_pattern", "{id}.mp4"))
    print(f"corpus: {len(video_ids)} videos, {len(found)} found, {len(missing)} missing")
    out = index_dir(cfg)
    if args.limit:
        video_ids = video_ids[:args.limit]
        out = out.with_name(out.name + f"-debug{args.limit}")
    out.mkdir(parents=True, exist_ok=True)

    todo = [(v, found[v]) for v in video_ids if v in found and not shard_path(out, v).exists()]
    print(f"index dir: {out}\n{len(todo)} videos to encode ({len(video_ids) - len(todo)} done or missing)")

    torch.set_num_threads(ix.get("torch_threads", torch.get_num_threads()))
    encoder = build_encoder(cfg["model"])
    workers = ix.get("decode_workers", 4)
    data = VideoDataset(todo, ix["fps"], ix.get("max_side"), getattr(encoder, "preprocess", None) if workers else None)
    loader = DataLoader(data, batch_size=None, shuffle=False, num_workers=workers, prefetch_factor=2 if workers else None,
                        worker_init_fn=one_thread if workers else None)
    failed, n_rows, t0 = [], 0, time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for item in tqdm(loader, total=len(todo), smoothing=0.05):
        if "error" in item:
            failed.append({"video_id": item["video_id"], "error": item["error"]})
            continue
        pts, frames, meta = np.asarray(item["pts"], np.float32), item["frames"], item["meta"]
        if encoder.granularity == "frame":
            emb, start, end = encoder.encode_frames(frames), pts, pts
        else:
            wins = multiscale_windows(meta["duration_s"], ix["window_lengths"], ix.get("stride_ratio", 0.5))
            clips, keep = [], []
            for s, e in wins:
                sel = [f for t, f in zip(pts, frames) if s <= t < e]
                if sel:
                    clips.append(sel); keep.append((s, e))
            emb = encoder.encode_clips(clips)
            start, end = np.array([w[0] for w in keep]), np.array([w[1] for w in keep])
        record = {"video_id": item["video_id"], "media_uri": item["path"], **meta, "n_frames_sampled": len(frames)}
        write_shard(out, item["video_id"], emb, start, end, record)
        n_rows += len(emb)
    elapsed = time.time() - t0

    manifest = {
        "dataset": ds, "model": cfg["model"], "index": ix,
        "model_revision": encoder.revision, "granularity": encoder.granularity,
        "preprocessing_hash": stable_hash({"model": cfg["model"], "index": ix}),
        "corpus_videos": len(video_ids), "missing_media": missing, "failed": failed,
        "last_build": {"videos": len(todo), "rows": n_rows, "seconds": round(elapsed, 1),
                       "device": "cuda" if torch.cuda.is_available() else "cpu",
                       "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
                       if torch.cuda.is_available() else None},
    }
    prev = out / "manifest.json"
    if prev.exists() and not todo:  # nothing rebuilt: keep the recorded build cost
        manifest["last_build"] = json.loads(prev.read_text())["last_build"]
    m = consolidate(out, video_ids, manifest)
    print(json.dumps({k: m[k] for k in ("n_videos", "n_rows", "dim", "emb_bytes", "last_build")}, indent=2))
    if missing or failed:
        print(f"WARNING: {len(missing)} missing, {len(failed)} failed videos (see manifest.json)")


if __name__ == "__main__":
    main()
