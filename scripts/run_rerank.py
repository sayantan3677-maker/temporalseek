"""E3: fixed-budget reranking of first-stage corpus moments with a cross-encoder VLM.

Usage: python scripts/run_rerank.py configs/<exp>.yaml
The config needs the usual first-stage sections plus:
  rerank: {variant: <search variant name>, top_n: 20, fps: 2.0, max_side: 448, model: {...args}}
Only the top_n first-stage moments are rescored; the tail keeps its first-stage order.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

torch.multiprocessing.set_sharing_strategy("file_system")  # many tensors per item: avoid fd exhaustion

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from temporalseek.config import index_dir, load_config  # noqa: E402
from temporalseek.evaluation.metrics import moment_metrics  # noqa: E402
from temporalseek.evaluation.verified import load_queries, select_fold  # noqa: E402
from temporalseek.indexing.store import EmbeddingStore  # noqa: E402
from temporalseek.ingestion.decode import sample_frames  # noqa: E402
from temporalseek.models import build_encoder  # noqa: E402
from temporalseek.models.qwen3vl_reranker import Qwen3VLReranker  # noqa: E402
from temporalseek.retrieval.search import Moment, WindowIndex  # noqa: E402


class _Frames(Dataset):
    def __init__(self, items, fps, max_side):
        self.items, self.fps, self.max_side = items, fps, max_side

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        vid, path = self.items[i]
        pts, frames = sample_frames(path, self.fps, self.max_side)
        return vid, np.asarray(pts, np.float32), frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--max-queries", type=int, default=None, help="debug only")
    ap.add_argument("--preds", default=None, help="rerank the moments of this candidates file (jsonl with qid, pred) instead of the config's first stage")
    ap.add_argument("--top-n", type=int, default=None, help="overrides rerank.top_n")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds, sc, rc = cfg["dataset"], cfg["search"], cfg["rerank"]

    store = EmbeddingStore.load(index_dir(cfg))
    queries = select_fold(load_queries(cfg["paths"]["anno_root"], ds["name"], ds["split"], ds.get("query_field", "fig_desc")), ds)
    if args.max_queries:
        queries = queries[:args.max_queries]
    gts = [(q.video_id, q.start_s, q.end_s) for q in queries]

    var = next(v for v in sc["variants"] if v["name"] == rc["variant"])
    widx = (WindowIndex.from_frames(store, var["window_lengths"], var.get("stride_ratio", 0.5))
            if store.manifest["granularity"] == "frame" else WindowIndex.from_clips(store, var.get("window_lengths")))
    if args.preds:
        P = {r["qid"]: r["pred"] for r in map(json.loads, open(args.preds))}
        queries = [q for q in queries if q.qid in P]
        gts = [(q.video_id, q.start_s, q.end_s) for q in queries]
        first = [[Moment(m[0], m[1], m[2], m[3]) for m in P[q.qid]] for q in queries]
    else:
        encoder = build_encoder(cfg["model"])
        first = widx.search(encoder.encode_text([q.text for q in queries]), sc["topk_windows"], sc["topk_moments"], sc["nms_thr"])
        del encoder
    torch.cuda.empty_cache()
    base, _ = moment_metrics(first, gts)

    # Frames of every video that appears in some query's top_n (decoded once, kept in RAM)
    top_n = args.top_n or rc["top_n"]
    need = sorted({m.video_id for p in first for m in p[:top_n]})
    uri = {r["video_id"]: r["media_uri"] for r in store.videos}
    cache = {}
    for vid, pts, frames in tqdm(DataLoader(_Frames([(v, uri[v]) for v in need], rc.get("fps", 2.0), rc.get("max_side", 448)),
                                            batch_size=None, num_workers=rc.get("decode_workers", 8)),
                                 total=len(need), desc="decode"):
        cache[vid] = (pts, frames)

    rr = Qwen3VLReranker(**rc["model"])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    reranked, lat = [], []
    max_frames = rc.get("max_frames", 16)

    class _Prep(Dataset):  # CPU preprocessing per query, run in forked workers (frames shared copy-on-write)
        def __len__(self):
            return len(queries)

        def __getitem__(self, qi):
            clips = []
            for m in first[qi][:top_n]:
                pts, frames = cache[m.video_id]
                sel = [f for t, f in zip(pts, frames) if m.start_s <= t < m.end_s] or [frames[int(np.argmin(np.abs(pts - (m.start_s + m.end_s) / 2)))]]
                if len(sel) > max_frames:
                    sel = [sel[i] for i in np.linspace(0, len(sel) - 1, max_frames).round().astype(int)]
                clips.append(sel)
            return rr.prepare(queries[qi].text, clips)

    nw = rc.get("prep_workers", 12)
    loader = DataLoader(_Prep(), batch_size=None, shuffle=False, num_workers=nw,
                        prefetch_factor=2 if nw else None, collate_fn=lambda x: x,
                        worker_init_fn=lambda _: torch.set_num_threads(1),
                        multiprocessing_context="fork" if nw else None)
    t_wall = time.time()
    for p, batches in zip(first, tqdm(loader, total=len(queries), desc="rerank")):
        t0 = time.perf_counter()
        scores = rr.score_prepared(batches)
        order = np.argsort(-np.asarray(scores), kind="stable")
        head = [Moment(p[i].video_id, p[i].start_s, p[i].end_s, float(scores[i])) for i in order]
        reranked.append(head + p[top_n:])
        lat.append(time.perf_counter() - t0)
    t_wall = time.time() - t_wall

    after, ranks = moment_metrics(reranked, gts)
    res = {"run_name": cfg["run_name"], "first_stage_variant": rc["variant"], "top_n": top_n,
           "reranker": rc["model"], "reranker_revision": rr.revision, "n_queries": len(queries),
           "debug_subset": bool(args.max_queries),
           "VCMR_first_stage": base, "VCMR_reranked": after,
           "rerank_calls_per_query": rr.calls / max(1, len(queries)),
           "rerank_wall_s_per_query": t_wall / max(1, len(queries)), "prep_workers": nw,
           "rerank_gpu_s_per_query": {"mean": float(np.mean(lat)), "p50": float(np.percentile(lat, 50)),
                                      "p95": float(np.percentile(lat, 95))},
           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None}
    run_dir = Path(cfg["paths"]["experiments_root"]) / f'{cfg["run_name"]}{"-" + args.tag if args.tag else ""}-{time.strftime("%Y%m%d-%H%M%S")}'
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg["_config_path"], run_dir / "config.yaml")
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    with open(run_dir / "predictions-reranked.jsonl", "w") as f:
        for q, p, r5, r7 in zip(queries, reranked, ranks["0.5"], ranks["0.7"]):
            f.write(json.dumps({"qid": q.qid, "video_id": q.video_id, "gt": [q.start_s, q.end_s], "rank_iou0.5": int(r5),
                                "rank_iou0.7": int(r7), "pred": [[m.video_id, m.start_s, m.end_s, round(m.score, 5)] for m in p[:max(20, top_n)]]}) + "\n")
    for name, t in (("first-stage", base), ("reranked", after)):
        print(f"[{name}] VCMR 0.5: " + " ".join(f"{t['0.5'][f'r{k}']:.2f}" for k in (1, 5, 10, 100))
              + " | 0.7: " + " ".join(f"{t['0.7'][f'r{k}']:.2f}" for k in (1, 5, 10, 100)))
    print(f"wrote {run_dir}/metrics.json")


if __name__ == "__main__":
    main()
