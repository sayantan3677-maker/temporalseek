"""E4: temporal grounding with a generative video-language model.

Usage:
  python scripts/run_grounding.py <config.yaml> [--rerank-preds <predictions-reranked.jsonl>]
                                  [--top-videos V] [--max-queries N] [--tag NAME]

The config needs a `grounding:` section (model, fps, max_side, batch_size, prep_workers).
For every query the grounder is run on
  * the ground-truth video  -> single-video moment retrieval (SVMR), the grounder's own quality;
  * the first V distinct videos of the reranked list (if --rerank-preds is given) -> corpus-level result:
    the grounded span of each of those videos is inserted in front of that video's window moments.
The ground-truth video is only used for the SVMR number; the corpus-level ranking never sees it.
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
import torch.multiprocessing
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

torch.multiprocessing.set_sharing_strategy("file_system")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from temporalseek.config import load_config  # noqa: E402
from temporalseek.evaluation.metrics import bootstrap_ci, moment_metrics  # noqa: E402
from temporalseek.evaluation.verified import load_queries, select_fold  # noqa: E402
from temporalseek.ingestion.decode import sample_frames  # noqa: E402
from temporalseek.models.qwen3vl_grounder import Qwen3VLGrounder  # noqa: E402
from temporalseek.retrieval.search import Moment, tiou  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--rerank-preds", default=None)
    ap.add_argument("--top-videos", type=int, default=1)
    ap.add_argument("--max-queries", type=int, default=None, help="development subset (first N queries)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds, gc = cfg["dataset"], cfg["grounding"]
    queries = select_fold(load_queries(cfg["paths"]["anno_root"], ds["name"], ds["split"], ds.get("query_field", "fig_desc")), ds)
    if args.max_queries:
        queries = queries[:args.max_queries]
    root = Path(cfg["paths"]["video_root"])

    rer = None
    if args.rerank_preds:
        by_qid = {r["qid"]: r for r in map(json.loads, open(args.rerank_preds))}
        rer = [[Moment(v, s, e, sc) for v, s, e, sc in by_qid[q.qid]["pred"]] for q in queries]

    # (query index, video id) pairs to ground; the GT video is always included for SVMR.
    tasks, seen = [], set()
    for qi, q in enumerate(queries):
        vids = [q.video_id]
        if rer is not None:
            for m in rer[qi]:
                if m.video_id not in vids[1:] and len(vids) - 1 < args.top_videos:
                    vids.append(m.video_id)
        for v in dict.fromkeys(vids):
            if (qi, v) not in seen:
                seen.add((qi, v)); tasks.append((qi, v))
    tasks.sort(key=lambda t: t[1])  # same-video tasks adjacent: decode once, similar lengths per batch
    bs = gc.get("batch_size", 8)
    batches = [tasks[i:i + bs] for i in range(0, len(tasks), bs)]
    print(f"{len(queries)} queries, {len(tasks)} grounder calls ({len(tasks) / len(queries):.2f} per query), {len(batches)} batches")

    g = Qwen3VLGrounder(**gc["model"], batch_size=bs)
    fps, max_side = gc.get("fps", 2.0), gc.get("max_side", 448)

    class _Prep(Dataset):
        def __init__(self):
            self.cache = (None, None)

        def __len__(self):
            return len(batches)

        def __getitem__(self, bi):
            items = []
            for qi, v in batches[bi]:
                if self.cache[0] != v:
                    self.cache = (v, sample_frames(root / f"{v}.mp4", fps, max_side)[1])
                items.append((queries[qi].text, self.cache[1], fps))
            return g.prepare(items)

    nw = gc.get("prep_workers", 8)
    loader = DataLoader(_Prep(), batch_size=None, shuffle=False, num_workers=nw, prefetch_factor=2 if nw else None,
                        collate_fn=lambda x: x, worker_init_fn=lambda _: torch.set_num_threads(1),
                        multiprocessing_context="fork" if nw else None)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    spans, raw, lat = {}, {}, []
    t_wall = time.time()
    for b, prepared in zip(batches, tqdm(loader, total=len(batches), desc="ground")):
        t0 = time.perf_counter()
        texts = g.generate_prepared(prepared)
        lat.append((time.perf_counter() - t0) / len(b))
        for key, t in zip(b, texts):
            from temporalseek.models.qwen3vl_grounder import parse_span
            spans[key], raw[key] = parse_span(t), t
    t_wall = time.time() - t_wall

    # ---- SVMR: grounder on the ground-truth video ----------------------------------------------------
    ious = np.array([tiou(*spans[(qi, q.video_id)], q.start_s, q.end_s) if spans[(qi, q.video_id)] else 0.0
                     for qi, q in enumerate(queries)])
    res = {"run_name": cfg["run_name"], "grounder": gc["model"], "fps": fps, "max_side": max_side,
           "n_queries": len(queries), "debug_subset": bool(args.max_queries), "split": ds["split"], "fold": ds.get("fold"),
           "grounder_calls_per_query": len(tasks) / len(queries),
           "grounder_gpu_s_per_call": {"mean": float(np.mean(lat)), "p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95))},
           "wall_s_per_query": t_wall / len(queries),
           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
           "unparseable_frac": float(np.mean([s is None for s in spans.values()])),
           "SVMR_grounder": {"r1@0.5": float(100 * (ious >= 0.5).mean()), "r1@0.7": float(100 * (ious >= 0.7).mean()),
                             "mIoU": float(100 * ious.mean()),
                             "r1@0.5_ci95": list(bootstrap_ci(ious >= 0.5)),
                             "r1@0.7_ci95": list(bootstrap_ci(ious >= 0.7))}}
    print(f'[SVMR grounder] r1@0.5 {res["SVMR_grounder"]["r1@0.5"]:.2f} r1@0.7 {res["SVMR_grounder"]["r1@0.7"]:.2f} '
          f'mIoU {res["SVMR_grounder"]["mIoU"]:.2f} | unparseable {res["unparseable_frac"]:.3f}')

    # ---- VCMR: insert grounded spans in front of the reranked windows of the top videos ------------------
    grounded = None
    if rer is not None:
        gts = [(q.video_id, q.start_s, q.end_s) for q in queries]
        grounded = []
        for qi, p in enumerate(rer):
            top_vids = list(dict.fromkeys(m.video_id for m in p))[:args.top_videos]
            out, done = [], set()
            for m in p:
                if m.video_id in top_vids and m.video_id not in done:
                    done.add(m.video_id)
                    s = spans.get((qi, m.video_id))
                    if s:
                        out.append(Moment(m.video_id, s[0], s[1], m.score))
                out.append(m)
            grounded.append(out)
        res["VCMR_reranked"], _ = moment_metrics(rer, gts)
        res["VCMR_grounded"], ranks = moment_metrics(grounded, gts)
        res["top_videos"] = args.top_videos
        res["top1_video_correct"] = float(100 * np.mean([p[0].video_id == q.video_id for p, q in zip(rer, queries)]))
        for name, t in (("reranked windows", res["VCMR_reranked"]), ("+ grounder", res["VCMR_grounded"])):
            print(f"[{name}] VCMR 0.5: " + " ".join(f"{t['0.5'][f'r{k}']:.2f}" for k in (1, 5, 10, 100))
                  + " | 0.7: " + " ".join(f"{t['0.7'][f'r{k}']:.2f}" for k in (1, 5, 10, 100)))
        print(f"top-1 video correct: {res['top1_video_correct']:.2f}")

    tag = f"-{args.tag}" if args.tag else ""
    run_dir = Path(cfg["paths"]["experiments_root"]) / f'{cfg["run_name"]}{tag}-{time.strftime("%Y%m%d-%H%M%S")}'
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg["_config_path"], run_dir / "config.yaml")
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    per_q = [dict() for _ in queries]
    for (qi, v), s in spans.items():
        per_q[qi][v] = {"span": s, "raw": raw[(qi, v)]}
    with open(run_dir / "predictions-grounding.jsonl", "w") as f:
        for qi, q in enumerate(queries):
            rec = {"qid": q.qid, "video_id": q.video_id, "gt": [q.start_s, q.end_s], "spans": per_q[qi]}
            if grounded is not None:
                rec["pred"] = [[m.video_id, m.start_s, m.end_s, round(m.score, 5)] for m in grounded[qi][:20]]
            f.write(json.dumps(rec) + "\n")
    print(f"wrote {run_dir}/metrics.json")


if __name__ == "__main__":
    main()
