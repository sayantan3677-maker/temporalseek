"""Video re-ranking from cached per-video notes (text-only listwise call) fused with the search order.

Usage:
  python scripts/run_notes_rank.py <config.yaml> --preds <predictions-reranked.jsonl> --notes-model M --rank-model M
        [--top-videos 10] [--fps 2] [--max-side 448] [--max-queries N] [--reasoning none] [--tag NAME]
Candidates are the first `top-videos` distinct videos of --preds, in that order ("search order").
Writes video-level recall for search order / notes order / RRF fusion, and predictions-notesrank.jsonl
(the input moments regrouped by the fused video order) for the grounding stage.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from temporalseek.config import load_config  # noqa: E402
from temporalseek.evaluation.metrics import bootstrap_ci, moment_metrics  # noqa: E402
from temporalseek.evaluation.verified import load_queries, select_fold  # noqa: E402
from temporalseek.ingestion.frame_cache import ensure_frames  # noqa: E402
from temporalseek.models.hosted import HostedClient  # noqa: E402
from temporalseek.retrieval.notes import rank_by_notes, video_notes  # noqa: E402
from temporalseek.retrieval.search import Moment  # noqa: E402

CACHE = "/root/cache/frames"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--preds", required=True)
    ap.add_argument("--notes-model", required=True)
    ap.add_argument("--rank-model", required=True)
    ap.add_argument("--top-videos", type=int, default=10)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--reasoning", default="none")
    ap.add_argument("--rrf-k", type=float, default=60.0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds = cfg["dataset"]
    queries = select_fold(load_queries(cfg["paths"]["anno_root"], ds["name"], ds["split"], ds.get("query_field", "fig_desc")), ds)
    if args.max_queries:
        queries = queries[:args.max_queries]
    by_qid = {r["qid"]: r for r in map(json.loads, open(args.preds))}
    preds = [[Moment(v, s, e, sc) for v, s, e, sc in by_qid[q.qid]["pred"]] for q in queries]
    cands = [list(dict.fromkeys(m.video_id for m in p))[:args.top_videos] for p in preds]
    vids = sorted({v for c in cands for v in c})
    ensure_frames(cfg["paths"]["video_root"], vids, args.fps, args.max_side, CACHE)

    name = f'{cfg["run_name"]}-notesrank-{args.notes_model}-{args.rank_model}'.replace(":", "_") + (f"-{args.tag}" if args.tag else "")
    client = HostedClient(tag=name)
    t0 = time.time()
    notes = dict(zip(vids, client.map(lambda v: video_notes(client, args.notes_model, v, args.fps, args.max_side, CACHE), vids, desc="notes")))
    notes_cost = client.summary()
    print(f"notes for {len(vids)} videos, {sum(n is None for n in notes.values())} unparseable, {notes_cost}", flush=True)
    orders = client.map(lambda qi: rank_by_notes(client, args.rank_model, queries[qi].text, [notes[v] for v in cands[qi]], args.reasoning),
                        list(range(len(queries))), desc="rank")
    wall = time.time() - t0

    def recall(lists):
        return {f"r{k}": float(100 * np.mean([q.video_id in l[:k] for l, q in zip(lists, queries)])) for k in (1, 2, 3, 5, 10)}

    notes_order = [[c[i] for i in o] for c, o in zip(cands, orders)]
    fused = []
    for c, o in zip(cands, orders):
        nr = {i: r for r, i in enumerate(o)}
        sc = [1 / (args.rrf_k + 1 + i) + 1 / (args.rrf_k + 1 + nr[i]) for i in range(len(c))]
        fused.append([c[i] for i in sorted(range(len(c)), key=lambda i: (-sc[i], i))])
    res = {"run_name": name, "n_queries": len(queries), "debug_subset": bool(args.max_queries), "split": ds["split"], "fold": ds.get("fold"),
           "top_videos": args.top_videos, "notes_model": args.notes_model, "rank_model": args.rank_model, "reasoning": args.reasoning,
           "n_videos_with_notes": len(vids), "wall_s": wall, "api_notes": notes_cost, "api_total": client.summary(),
           "VR_search": recall(cands), "VR_notes": recall(notes_order), "VR_fused": recall(fused),
           "VR_fused_r1_ci95": list(bootstrap_ci(np.array([f[0] == q.video_id for f, q in zip(fused, queries)])))}
    out_preds = []
    for p, f in zip(preds, fused):
        rank = {v: i for i, v in enumerate(f)}
        out_preds.append(sorted(p, key=lambda m: rank.get(m.video_id, len(f))))  # stable: window order kept inside a video
    gts = [(q.video_id, q.start_s, q.end_s) for q in queries]
    res["VCMR_input"], _ = moment_metrics(preds, gts)
    res["VCMR_fused"], _ = moment_metrics(out_preds, gts)
    for k in ("VR_search", "VR_notes", "VR_fused"):
        print(k, " ".join(f"{kk} {v:.2f}" for kk, v in res[k].items()))
    print("VCMR r1@0.5 input", round(res["VCMR_input"]["0.5"]["r1"], 2), "fused", round(res["VCMR_fused"]["0.5"]["r1"], 2), "|", client.summary())

    run_dir = Path(cfg["paths"]["experiments_root"]) / f'{name}-{time.strftime("%Y%m%d-%H%M%S")}'
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg["_config_path"], run_dir / "config.yaml")
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    with open(run_dir / "predictions-notesrank.jsonl", "w") as f:
        for q, p, c, o in zip(queries, out_preds, cands, orders):
            f.write(json.dumps({"qid": q.qid, "video_id": q.video_id, "gt": [q.start_s, q.end_s], "cands": c, "notes_order": o,
                                "pred": [[m.video_id, m.start_s, m.end_s, round(m.score, 5)] for m in p]}) + "\n")
    print(f"wrote {run_dir}/metrics.json")


if __name__ == "__main__":
    main()
