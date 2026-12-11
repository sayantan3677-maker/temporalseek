"""Evaluate corpus moment retrieval on a VERIFIED split from a built index.

Usage: python scripts/run_eval.py configs/<exp>.yaml [--index-suffix=-debugN]
Writes experiments/<run>-<timestamp>/{metrics.json, config.yaml, predictions-<variant>.jsonl}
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

from temporalseek.config import index_dir, load_config  # noqa: E402
from temporalseek.evaluation.metrics import KS, moment_metrics, recall_table, top1_miou  # noqa: E402
from temporalseek.evaluation.verified import load_queries, select_fold  # noqa: E402
from temporalseek.indexing.store import EmbeddingStore  # noqa: E402
from temporalseek.models import build_encoder  # noqa: E402
from temporalseek.retrieval.search import WindowIndex  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--index-suffix", default="", help="e.g. -debug50 to evaluate a debug index")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds, sc = cfg["dataset"], cfg["search"]

    idx_dir = index_dir(cfg)
    idx_dir = idx_dir.with_name(idx_dir.name + args.index_suffix)
    store = EmbeddingStore.load(idx_dir)
    queries = select_fold(load_queries(cfg["paths"]["anno_root"], ds["name"], ds["split"], ds.get("query_field", "fig_desc")), ds)
    indexed = {r["video_id"] for r in store.videos}
    debug = bool(args.index_suffix)
    if debug:  # debug indexes cover a subset: restrict queries, and never report this as a benchmark number
        queries = [q for q in queries if q.video_id in indexed]
    n_unindexed = sum(q.video_id not in indexed for q in queries)
    gts = [(q.video_id, q.start_s, q.end_s) for q in queries]
    print(f"{len(queries)} queries, {len(store.videos)} videos, {len(store.emb)} rows; "
          f"{n_unindexed} queries target unindexed videos (counted as misses)")

    encoder = build_encoder(cfg["model"])
    t0 = time.time()
    Q = encoder.encode_text([q.text for q in queries])
    t_text = time.time() - t0

    run_dir = Path(cfg["paths"]["experiments_root"]) / f'{cfg["run_name"]}{args.index_suffix}-{time.strftime("%Y%m%d-%H%M%S")}'
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg["_config_path"], run_dir / "config.yaml")
    results = {"run_name": cfg["run_name"], "debug_subset": debug, "index_dir": str(idx_dir),
               "index_manifest": {k: store.manifest.get(k) for k in
                                  ("model_revision", "preprocessing_hash", "n_videos", "n_rows", "dim",
                                   "emb_bytes", "corpus_videos", "last_build")},
               "n_missing_media": len(store.manifest.get("missing_media", [])),
               "n_failed_media": len(store.manifest.get("failed", [])),
               "n_queries": len(queries), "n_queries_unindexed_video": n_unindexed,
               "query_field": ds.get("query_field", "fig_desc"),
               "text_encode_s_per_query": t_text / max(1, len(queries)), "variants": {}}

    for var in sc["variants"]:
        if store.manifest["granularity"] == "frame":
            widx = WindowIndex.from_frames(store, var["window_lengths"], var.get("stride_ratio", 0.5))
        else:
            widx = WindowIndex.from_clips(store, var.get("window_lengths"))
        t0 = time.time()
        preds = widx.search(Q, sc["topk_windows"], sc["topk_moments"], sc["nms_thr"])
        t_search = time.time() - t0
        vcmr, ranks = moment_metrics(preds, gts)

        # VR: rank videos by their best window
        vs = widx.video_scores(Q)
        gt_v = np.array([widx.vid_to_idx.get(q.video_id, -1) for q in queries])
        gt_score = np.where(gt_v >= 0, vs[np.arange(len(queries)), np.maximum(gt_v, 0)], -np.inf)
        vr_rank = np.where(gt_v >= 0, 1 + (vs > gt_score[:, None]).sum(1), 0)

        # SVMR: ground-truth video given
        sv_preds = [widx.search_in_video(Q[i], q.video_id, sc["topk_moments"], sc["nms_thr"])
                    for i, q in enumerate(queries)]
        svmr, _ = moment_metrics(sv_preds, gts)

        # Latency: one query at a time, text encoding + exact search + NMS (warm model, CPU search)
        lat = []
        for q in queries[: sc.get("latency_queries", 200)]:
            t0 = time.perf_counter()
            widx.search(encoder.encode_text([q.text]), sc["topk_windows"], sc["topk_moments"], sc["nms_thr"])
            lat.append(time.perf_counter() - t0)

        results["variants"][var["name"]] = {
            "window_lengths": var.get("window_lengths"), "stride_ratio": var.get("stride_ratio", 0.5),
            "n_windows": int(len(widx.emb)),
            "VCMR": vcmr, "VR": recall_table(vr_rank, KS), "SVMR": svmr,
            "SVMR_top1_mIoU": top1_miou(sv_preds, gts),
            "batch_search_s_per_query": t_search / max(1, len(queries)),
            "latency_ms": {"p50": float(np.percentile(lat, 50) * 1e3), "p95": float(np.percentile(lat, 95) * 1e3),
                           "n": len(lat)},
        }
        with open(run_dir / f'predictions-{var["name"]}.jsonl', "w", encoding="utf-8") as f:
            for q, p, r5, r7 in zip(queries, preds, ranks["0.5"], ranks["0.7"]):
                f.write(json.dumps({"qid": q.qid, "video_id": q.video_id, "gt": [q.start_s, q.end_s],
                                    "rank_iou0.5": int(r5), "rank_iou0.7": int(r7),
                                    "pred": [[m.video_id, m.start_s, m.end_s, round(m.score, 5)] for m in p[:20]]}) + "\n")
        v = results["variants"][var["name"]]
        print(f'[{var["name"]}] VCMR 0.5: {fmt(v["VCMR"]["0.5"])} | 0.7: {fmt(v["VCMR"]["0.7"])} | '
              f'VR: {fmt(v["VR"])} | SVMR 0.5/r1 {v["SVMR"]["0.5"]["r1"]:.2f} 0.7/r1 {v["SVMR"]["0.7"]["r1"]:.2f} '
              f'| p50 {v["latency_ms"]["p50"]:.1f} ms p95 {v["latency_ms"]["p95"]:.1f} ms')

    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {run_dir}/metrics.json")


def fmt(tab: dict) -> str:
    return " ".join(f"{tab[f'r{k}']:.2f}" for k in KS)


if __name__ == "__main__":
    main()
