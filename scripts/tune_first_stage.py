"""Training-free first-stage scoring, tuned on train-split videos and applied frozen to test.

Dense multi-scale windows are scored as
    z(q, w) + b[length(w)] + alpha * max_w' in video(w) z(q, w')
where z is the per-query standardised cosine similarity. The per-length offsets b correct the scale
bias of mean-pooled windows (short windows score higher) and alpha adds video-level evidence.
b and alpha are fitted by coordinate ascent on a test-sized fold of TRAIN videos (objective: mean of
VCMR r1 at IoU 0.5 and 0.7), checked on a second disjoint train fold, then evaluated once on test.

Usage: python scripts/tune_first_stage.py --train-config <yaml> --test-config <yaml>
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
from temporalseek.evaluation.metrics import KS, moment_metrics, recall_table  # noqa: E402
from temporalseek.evaluation.verified import load_queries  # noqa: E402
from temporalseek.indexing.store import EmbeddingStore  # noqa: E402
from temporalseek.models import build_encoder  # noqa: E402
from temporalseek.retrieval.search import Moment, WindowIndex, temporal_nms  # noqa: E402


class Problem:
    """Standardised query-window scores for one corpus + query set."""

    def __init__(self, store, queries, encoder, lengths, stride_ratio):
        self.widx = WindowIndex.from_frames(store, lengths, stride_ratio)
        w = self.widx
        self.queries = queries
        Q = encoder.encode_text([q.text for q in queries]).astype(np.float32)
        S = Q @ w.emb.T
        self.Z = (S - S.mean(1, keepdims=True)) / np.maximum(S.std(1, keepdims=True), 1e-6)
        del S
        self.G = np.maximum.reduceat(self.Z, w.offsets, axis=1)[:, w.video_idx]  # video evidence per window
        self.len_id = np.abs((w.end - w.start)[:, None] - np.asarray(lengths, np.float32)[None]).argmin(1)
        self.gt_v = np.array([w.vid_to_idx[q.video_id] for q in queries])
        self.gs = np.array([q.start_s for q in queries], np.float32)
        self.ge = np.array([q.end_s for q in queries], np.float32)

    def adjusted(self, b, alpha):
        A = self.Z + b[self.len_id][None, :]
        if alpha:
            A += alpha * self.G
        return A

    def r1(self, b, alpha):
        """(r1@0.5, r1@0.7) in % using the arg-max window only (NMS cannot change rank 1)."""
        w = self.widx
        j = self.adjusted(b, alpha).argmax(1)
        s, e = w.start[j], w.end[j]
        inter = np.maximum(0.0, np.minimum(e, self.ge) - np.maximum(s, self.gs))
        union = np.maximum(e, self.ge) - np.minimum(s, self.gs)
        iou = np.where(w.video_idx[j] == self.gt_v, inter / np.maximum(union, 1e-9), 0.0)
        return 100.0 * float((iou >= 0.5).mean()), 100.0 * float((iou >= 0.7).mean())

    def full(self, b, alpha, topk_windows, topk_moments, nms_thr):
        w = self.widx
        A = self.adjusted(b, alpha)
        k = min(topk_windows, A.shape[1])
        part = np.argpartition(-A, k - 1, axis=1)[:, :k]
        preds = []
        for i in range(len(A)):
            idx = part[i][np.argsort(-A[i, part[i]])]
            cands = [(int(w.video_idx[j]), float(w.start[j]), float(w.end[j]), float(A[i, j])) for j in idx]
            preds.append([Moment(w.video_ids[v], s, e, sc)
                          for v, s, e, sc in temporal_nms(cands, nms_thr, topk_moments)])
        gts = [(q.video_id, q.start_s, q.end_s) for q in self.queries]
        vcmr, _ = moment_metrics(preds, gts)
        vs = np.maximum.reduceat(A, w.offsets, axis=1)
        gsc = vs[np.arange(len(A)), self.gt_v]
        vr = recall_table(1 + (vs > gsc[:, None]).sum(1), KS)
        return {"VCMR": vcmr, "VR": vr}


def fit(p: Problem, n_len: int, b_grid, a_grid, passes=3, log=print):
    b, alpha = np.zeros(n_len, np.float32), 0.0
    obj = lambda bb, aa: float(np.mean(p.r1(bb, aa)))
    best = obj(b, alpha)
    log(f"start objective {best:.3f}")
    for it in range(passes):
        improved = False
        for i in range(n_len):
            for v in b_grid:
                c = b.copy(); c[i] = v
                o = obj(c, alpha)
                if o > best + 1e-9:
                    best, b, improved = o, c, True
        for a in a_grid:
            o = obj(b, a)
            if o > best + 1e-9:
                best, alpha, improved = o, float(a), True
        log(f"pass {it + 1}: objective {best:.3f} b={np.round(b, 2).tolist()} alpha={alpha}")
        if not improved:
            break
    return b, alpha, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-config", required=True)
    ap.add_argument("--test-config", required=True)
    ap.add_argument("--lengths", default="4,6,8,10,12,16,20,30")
    ap.add_argument("--stride-ratio", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    lengths = [float(x) for x in args.lengths.split(",")]
    tr, te = load_config(args.train_config), load_config(args.test_config)
    sc = te["search"]
    encoder = build_encoder(te["model"])

    def queries_of(cfg):
        d = cfg["dataset"]
        return load_queries(cfg["paths"]["anno_root"], d["name"], d["split"], d.get("query_field", "fig_desc"))

    test_store = EmbeddingStore.load(index_dir(te))
    train_store = EmbeddingStore.load(index_dir(tr))
    n_test = len(test_store.videos)
    perm = np.random.default_rng(args.seed).permutation(len(train_store.videos))
    folds = [sorted(perm[i * n_test:(i + 1) * n_test].tolist()) for i in range(2)]  # test-sized corpora
    tq = queries_of(tr)

    def problem(store, queries):
        ids = {r["video_id"] for r in store.videos}
        return Problem(store, [q for q in queries if q.video_id in ids], encoder, lengths, args.stride_ratio)

    t0 = time.time()
    fit_p = problem(train_store.subset(folds[0]), tq)
    print(f"fit fold: {len(fit_p.queries)} queries, {len(fit_p.widx.emb)} windows ({time.time() - t0:.0f}s)", flush=True)
    b_grid = np.round(np.arange(-2.0, 2.01, 0.25), 2)
    a_grid = np.round(np.arange(0.0, 2.01, 0.25), 2)
    b, alpha, best = fit(fit_p, len(lengths), b_grid, a_grid, log=lambda s: print(s, flush=True))
    zero = np.zeros(len(lengths), np.float32)
    res = {"lengths": lengths, "stride_ratio": args.stride_ratio, "b": b.tolist(), "alpha": alpha,
           "fit_fold": {"n_queries": len(fit_p.queries), "r1_untuned": fit_p.r1(zero, 0.0), "r1_tuned": fit_p.r1(b, alpha)}}
    del fit_p
    val_p = problem(train_store.subset(folds[1]), tq)
    res["val_fold"] = {"n_queries": len(val_p.queries), "r1_untuned": val_p.r1(zero, 0.0), "r1_tuned": val_p.r1(b, alpha)}
    print("val fold r1 (0.5, 0.7): untuned", res["val_fold"]["r1_untuned"], "tuned", res["val_fold"]["r1_tuned"], flush=True)
    del val_p
    test_p = problem(test_store, queries_of(te))
    res["n_test_queries"], res["n_test_windows"] = len(test_p.queries), int(len(test_p.widx.emb))
    for name, (bb, aa) in {"untuned": (zero, 0.0), "length_offsets_only": (b, 0.0), "tuned": (b, alpha)}.items():
        res[f"test_{name}"] = m = test_p.full(bb, aa, sc["topk_windows"], sc["topk_moments"], sc["nms_thr"])
        f = lambda t: " ".join(f"{t[f'r{k}']:.2f}" for k in KS)
        print(f'[test {name}] VCMR 0.5: {f(m["VCMR"]["0.5"])} | 0.7: {f(m["VCMR"]["0.7"])} | VR: {f(m["VR"])}', flush=True)
    run_dir = Path(te["paths"]["experiments_root"]) / f'e0b-firststage-tuned-{te["model"]["name"]}-{time.strftime("%Y%m%d-%H%M%S")}'
    run_dir.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(run_dir / "metrics.json", "w"), indent=2)
    print(f"wrote {run_dir}/metrics.json")


if __name__ == "__main__":
    main()
