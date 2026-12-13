"""E2: machine-written per-video notes as a text retrieval channel, fused with the visual channel by weighted RRF.

Usage: python scripts/run_notes_retrieval.py <config.yaml> --qemb <npz> --notes-model M [--embed-model qwen3-embedding-4b]
        [--weights-from <metrics.json of the train-fold run>] [--top-videos 20]
Notes are generated from frames only (never from annotations), one call per corpus video, cached.
Text documents: one per timeline event (event text with the people / place / objects context) plus one per video.
Video text score = best document. Fusion weight and RRF are tuned on the training fold and passed frozen to test.
Writes predictions-videocands.jsonl (fused order) in the same format as make_video_candidates.py.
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
from temporalseek.ingestion.frame_cache import ensure_frames  # noqa: E402
from temporalseek.models.hosted import HostedClient  # noqa: E402
from temporalseek.retrieval.notes import notes_text, video_notes  # noqa: E402
from temporalseek.retrieval.search import WindowIndex  # noqa: E402

CACHE = "/root/cache/frames"


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--qemb", required=True)
    ap.add_argument("--notes-model", default="qwen3.8-27b"); ap.add_argument("--embed-model", default="qwen3-embedding-4b")
    ap.add_argument("--weights-from", default=None); ap.add_argument("--top-videos", type=int, default=20)
    ap.add_argument("--windows-per-video", type=int, default=3)
    args = ap.parse_args()
    cfg = load_config(args.config); ds = cfg["dataset"]
    queries = select_fold(load_queries(cfg["paths"]["anno_root"], ds["name"], ds["split"], ds.get("query_field", "fig_desc")), ds)
    z = np.load(args.qemb); assert [str(x) for x in z["qids"]] == [q.qid for q in queries]
    QV = z["emb"]  # read once: indexing the npz re-reads the whole array from disk
    wi = WindowIndex.from_clips(EmbeddingStore.load(index_dir(cfg)))
    vids = wi.video_ids
    ensure_frames(cfg["paths"]["video_root"], vids, 2.0, 448, CACHE)
    name = f'{cfg["run_name"]}-e2-notes-retrieval'
    client = HostedClient(tag=name)
    notes = client.map(lambda v: video_notes(client, args.notes_model, v, 2.0, 448, CACHE), vids, desc="notes")
    print("notes:", len(vids), "videos,", sum(n is None for n in notes), "unparseable,", client.summary(), flush=True)

    docs, doc_vid = [], []
    for vi, n in enumerate(notes):
        if not n:
            continue
        ctx = f'People: {n["people"]} Place: {n["place"]} Objects: {n["objects"]} Camera: {n["camera"]}'
        docs.append(notes_text(n)[:6000]); doc_vid.append(vi)
        for e in n.get("timeline", []):
            docs.append(f'{e["event"]} {ctx}'[:3000]); doc_vid.append(vi)
    doc_vid = np.array(doc_vid)
    batches = [docs[i:i + 32] for i in range(0, len(docs), 32)]
    D = l2(np.concatenate(client.map(lambda b: client.embed(args.embed_model, b, "document"), batches, desc="embed docs")))
    qb = [[q.text for q in queries[i:i + 32]] for i in range(0, len(queries), 32)]
    QT = l2(np.concatenate(client.map(lambda b: client.embed(args.embed_model, b, "query"), qb, desc="embed queries")))
    print("docs", len(docs), "dim", D.shape[1], client.summary(), flush=True)

    S_text_doc = QT @ D.T
    S_text = np.full((len(queries), len(vids)), -1.0, np.float32)
    order = np.argsort(doc_vid, kind="stable"); dv = doc_vid[order]; starts = np.searchsorted(dv, np.unique(dv))
    S_text[:, np.unique(dv)] = np.maximum.reduceat(S_text_doc[:, order], starts, axis=1)
    S_vis = wi.video_scores(QV)
    y = np.array([wi.vid_to_idx[q.video_id] for q in queries])

    def ranks(S):
        return np.argsort(np.argsort(-S, axis=1), axis=1)

    def recall(R):
        pos = R[np.arange(len(y)), y]
        return {f"r{k}": float(100 * (pos < k).mean()) for k in (1, 3, 5, 10, 20, 50)}

    Rv, Rt = ranks(S_vis), ranks(S_text)
    fuse = lambda w, k: ranks(1 / (k + 1 + Rv) + w / (k + 1 + Rt))
    res = {"run_name": name, "n_queries": len(queries), "n_videos": len(vids), "n_docs": len(docs), "split": ds["split"], "fold": ds.get("fold"),
           "notes_model": args.notes_model, "embed_model": args.embed_model, "api": client.summary(),
           "VR_visual": recall(Rv), "VR_text": recall(Rt), "sweep": {}}
    if args.weights_from:
        w, k = (json.load(open(args.weights_from))["chosen"][x] for x in ("w", "k"))
        res["chosen"] = {"w": w, "k": k, "from": args.weights_from}
    else:
        best = None
        for k in (10, 60):
            for w in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
                r = recall(fuse(w, k)); res["sweep"][f"w{w}_k{k}"] = r
                sc = r["r5"] + r["r10"] + r["r20"]
                if best is None or sc > best[0]:
                    best = (sc, w, k)
        w, k = best[1], best[2]; res["chosen"] = {"w": w, "k": k, "from": "this run (training fold)"}
    Rf = fuse(w, k); res["VR_fused"] = recall(Rf)
    for nme in ("VR_visual", "VR_text", "VR_fused"):
        print(nme, " ".join(f"{a} {b:.2f}" for a, b in res[nme].items()))
    print("chosen", res["chosen"], client.summary())
    run = Path(cfg["paths"]["experiments_root"]) / f'{name}-{time.strftime("%Y%m%d-%H%M%S")}'
    run.mkdir(parents=True); (run / "metrics.json").write_text(json.dumps(res, indent=2))
    top = np.argsort(Rf, axis=1)[:, :args.top_videos]
    with open(run / "predictions-videocands.jsonl", "w") as f:
        for qi, q in enumerate(queries):
            pred = []
            for v in top[qi]:
                pred += [[m.video_id, m.start_s, m.end_s, round(m.score, 5)] for m in wi.search_in_video(QV[qi], vids[v], args.windows_per_video)]
            f.write(json.dumps({"qid": q.qid, "video_id": q.video_id, "gt": [q.start_s, q.end_s], "pred": pred,
                                "text_rank": [int(Rt[qi, v]) for v in top[qi]], "visual_rank": [int(Rv[qi, v]) for v in top[qi]]}) + "\n")
    print("wrote", run)


if __name__ == "__main__":
    main()
