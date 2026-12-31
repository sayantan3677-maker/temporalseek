"""Encode the text queries of a config's split with its embedding model and save them.

Usage: python scripts/embed_queries.py <config.yaml> [--fold-index I] [--out-root DIR] [--batch-size B] [--bank N]
Text-only, so it runs on CPU; the saved vectors make any later search over the stored index free
(deeper candidate lists, video-level scores, query-bank corrections). With --bank N, up to N training sentences of the
same dataset are embedded instead, for the hubness correction in make_video_candidates.py: only sentences of videos
outside the config's queries, and none whose text equals one of those queries. Labels are not used.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from temporalseek.config import load_config  # noqa: E402
from temporalseek.evaluation.verified import load_queries, select_fold  # noqa: E402
from temporalseek.models import build_encoder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--fold-index", type=int, default=None, help="override dataset.fold.index")
    ap.add_argument("--out-root", default="/root/cache/qemb")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--query-instruction", default=None, help="override model.args.query_instruction")
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    ap.add_argument("--bank", type=int, default=0, help="embed up to N training sentences instead of the config's queries")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds = cfg["dataset"]
    if args.fold_index is not None:
        ds["fold"] = {**ds["fold"], "index": args.fold_index}
    queries = select_fold(load_queries(cfg["paths"]["anno_root"], ds["name"], ds["split"], ds.get("query_field", "fig_desc")), ds)
    if args.bank:
        vids, texts = {q.video_id for q in queries}, {q.text for q in queries}
        pool = [q for q in load_queries(cfg["paths"]["anno_root"], ds["name"], "train", ds.get("query_field", "fig_desc")) if q.video_id not in vids and q.text not in texts]
        pick = np.random.default_rng(0).permutation(len(pool))[:args.bank]
        queries = [pool[i] for i in sorted(pick)]
        args.tag = "-".join(x for x in (args.tag, "bank") if x)
    fold = f'-fold{ds["fold"]["index"]}' if ds.get("fold") else ""
    out = Path(args.out_root) / f'{cfg["model"]["name"]}-{ds["name"]}-{ds["split"]}{fold}{"-" + args.tag if args.tag else ""}.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg["model"]["args"]["batch_size"] = args.batch_size
    if args.query_instruction:
        cfg["model"]["args"]["query_instruction"] = args.query_instruction
    enc = build_encoder(cfg["model"])
    embs, t0 = [], time.time()
    texts = [q.text for q in queries]
    for i in range(0, len(texts), 64):
        embs.append(enc.encode_text(texts[i:i + 64]))
        done = i + len(embs[-1])
        print(f"{done}/{len(texts)} {(time.time() - t0) / done:.2f} s/query", flush=True)
    np.savez(out, qids=np.array([q.qid for q in queries]), emb=np.concatenate(embs).astype(np.float32),
             model_revision=cfg["model"]["args"].get("revision", ""), instruction=cfg["model"]["args"].get("query_instruction", ""))
    print(f"wrote {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
