"""Video-level candidate lists from stored window embeddings and saved query embeddings (CPU only).

Usage: python scripts/make_video_candidates.py <config.yaml> --qemb <npz> [--top-videos 20] [--windows-per-video 3]
Video score = best window similarity. Writes experiments/<run>-videocands-<ts>/predictions-videocands.jsonl
in the usual format (pred = [video, start, end, score], videos in score order, best windows of each video first).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from temporalseek.config import index_dir, load_config  # noqa: E402
from temporalseek.evaluation.verified import load_queries, select_fold  # noqa: E402
from temporalseek.indexing.store import EmbeddingStore  # noqa: E402
from temporalseek.retrieval.search import WindowIndex  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--qemb", required=True)
    ap.add_argument("--top-videos", type=int, default=20)
    ap.add_argument("--windows-per-video", type=int, default=3)
    ap.add_argument("--bank-qemb", default=None, help="query bank for hubness correction (RELAY): npz of query embeddings (embed_queries.py --bank)")
    ap.add_argument("--bank-k", type=int, default=20)
    ap.add_argument("--bank-alpha", type=float, default=0.75)
    ap.add_argument("--fuse-config", nargs="*", default=None, help="further indexes (their configs) whose video scores are added")
    ap.add_argument("--fuse-qemb", nargs="*", default=None, help="query embeddings for those indexes, same order")
    ap.add_argument("--fuse-weight", type=float, nargs="*", default=None, help="weights of those indexes in the z-scored sum (default 1.0 each)")
    ap.add_argument("--fuse-bank-qemb", nargs="*", default=None, help="query banks for those indexes, same order; - for no correction")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds = cfg["dataset"]
    queries = select_fold(load_queries(cfg["paths"]["anno_root"], ds["name"], ds["split"], ds.get("query_field", "fig_desc")), ds)
    z = np.load(args.qemb)
    assert [str(x) for x in z["qids"]] == [q.qid for q in queries], "query embeddings do not match the config's queries"
    Q = z["emb"]
    wi = WindowIndex.from_clips(EmbeddingStore.load(index_dir(cfg)))
    S = wi.video_scores(Q)

    def bank_offset(index: WindowIndex, path: str) -> np.ndarray:  # s~(q, v) = s(q, v) - alpha * mean of the top-k bank similarities of video v
        return args.bank_alpha * np.sort(index.video_scores(np.load(path)["emb"]), axis=0)[-args.bank_k:].mean(0)

    if args.bank_qemb:
        S = S - bank_offset(wi, args.bank_qemb)
    if args.fuse_config:  # z-score each query's video scores per index, then add; windows still come from the first index
        zs = lambda M: (M - M.mean(1, keepdims=True)) / M.std(1, keepdims=True)
        S = zs(S)
        weights = args.fuse_weight or [1.0] * len(args.fuse_config)
        banks = args.fuse_bank_qemb or ["-"] * len(args.fuse_config)
        assert len(args.fuse_config) == len(args.fuse_qemb) == len(weights) == len(banks), "one entry per fused index"
        for c2, q2, w2, b2 in zip(args.fuse_config, args.fuse_qemb, weights, banks):
            z2 = np.load(q2)
            assert [str(x) for x in z2["qids"]] == [q.qid for q in queries], "fused query embeddings do not match"
            wi2 = WindowIndex.from_clips(EmbeddingStore.load(index_dir(load_config(c2))))
            S2 = wi2.video_scores(z2["emb"])
            if b2 != "-":
                S2 = S2 - bank_offset(wi2, b2)
            col = {v: i for i, v in enumerate(wi2.video_ids)}
            S = S + w2 * zs(S2[:, [col[v] for v in wi.video_ids]])
    order = np.argsort(-S, axis=1)[:, :args.top_videos]
    run = Path(cfg["paths"]["experiments_root"]) / f'{cfg["run_name"]}-videocands{"-" + args.tag if args.tag else ""}-{time.strftime("%Y%m%d-%H%M%S")}'
    run.mkdir(parents=True)
    hits = {k: 0 for k in (1, 3, 5, 10, 20)}
    with open(run / "predictions-videocands.jsonl", "w") as f:
        for qi, q in enumerate(queries):
            pred = []
            for v in order[qi]:
                vid = wi.video_ids[v]
                ms = wi.search_in_video(Q[qi], vid, args.windows_per_video)
                if args.fuse_config:  # carry the fused video score; the window similarity only orders windows inside the video
                    pred += [[m.video_id, m.start_s, m.end_s, round(float(S[qi, v]) + 1e-3 * m.score, 5)] for m in ms]
                else:
                    pred += [[m.video_id, m.start_s, m.end_s, round(m.score, 5)] for m in ms]
            vids = [wi.video_ids[v] for v in order[qi]]
            for k in hits:
                hits[k] += q.video_id in vids[:k]
            f.write(json.dumps({"qid": q.qid, "video_id": q.video_id, "gt": [q.start_s, q.end_s], "pred": pred}) + "\n")
    res = {"n_queries": len(queries), "top_videos": args.top_videos, "bank": args.bank_qemb, "bank_k": args.bank_k, "bank_alpha": args.bank_alpha,
           "fused": [{"config": c, "weight": w, "bank": b} for c, w, b in zip(args.fuse_config, weights, banks)] if args.fuse_config else [], "video_recall": {f"r{k}": 100 * h / len(queries) for k, h in hits.items()}}
    (run / "metrics.json").write_text(json.dumps(res, indent=2))
    print(res, "\nwrote", run)


if __name__ == "__main__":
    main()
