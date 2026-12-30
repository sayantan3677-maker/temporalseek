"""Video chooser on fused first-stage candidates that also uses the reranker's scores where it has them.

Usage:
  python scripts/fit_video_choice_combined.py --name NAME --train-rerank J --train-verify J --test-rerank J --test-verify J
        --train-rr J --test-rr J [--train-verify2 J --test-verify2 J [--train-verify2-list J --test-verify2-list J]] [--top 10]
--*-rerank / --*-verify: fused candidates and their verification (as in fit_video_choice.py).
--*-rr: reranked windows of the other first stage (a candidate video the reranker never saw gets a missing flag).
--*-verify2: a second verification pass (other frame rate) covering some of the candidates.
--*-verify2-list: the reranked windows that second pass was run on, if they are not the --*-rr file. Its scores count only for the
  first --top2 videos of that list: the file also holds the ground-truth video, and a score for any other video gives it away.
Fitted on the training fold with 5-fold cross-fitting by ground-truth video, frozen for test.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_video_choice as F  # noqa: E402

EXTRA = ["rr_score", "rr_missing", "rr_rank", "p_yes2", "p_yes2_missing"]


def read(path):
    return {r["qid"]: r for r in map(json.loads, open(path))}


def rank_videos(rec):
    """Best window score of every video, and the videos in that order."""
    best = {}
    for p in rec["pred"]:
        best[p[0]] = max(best.get(p[0], -1e9), p[3])
    return best, sorted(best, key=lambda v: -best[v])


def add(Q, rr, verify2, top2, verify2_list=None):
    R = read(rr)
    V = read(verify2) if verify2 else {}
    L = read(verify2_list) if verify2 and verify2_list else R
    for q in Q:
        best, order = rank_videos(R[q["qid"]])
        lo = min(best.values()) if best else 0.0
        sp = (V.get(q["qid"]) or {}).get("spans") or {}
        # only these were real candidates of the second pass; its file also holds the ground-truth video (for SVMR)
        checked = rank_videos(L[q["qid"]])[1][:top2] if sp else []
        F.check_verified(checked, sp, q["qid"], verify2)
        E = []
        for j, c in enumerate(q["vids"]):
            p2 = (sp.get(c) or {}).get("p_yes") if c in checked else None
            E.append([best.get(c, lo), float(c not in best), order.index(c) if c in best else len(order),
                      q["X"][j, 4] if p2 is None else p2, float(p2 is None)])
        q["X"] = np.hstack([q["X"], np.array(E, float).reshape(-1, len(EXTRA))])
    return Q


def main():
    ap = argparse.ArgumentParser()
    for a in ("name", "train-rerank", "train-verify", "test-rerank", "test-verify", "train-rr", "test-rr"):
        ap.add_argument(f"--{a}", required=True)
    ap.add_argument("--train-verify2", default=None)
    ap.add_argument("--test-verify2", default=None)
    ap.add_argument("--train-verify2-list", default=None)
    ap.add_argument("--test-verify2-list", default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--top2", type=int, default=5, help="videos per query covered by the second verification pass")
    ap.add_argument("--experiments-root", default="experiments")
    args = ap.parse_args()
    tr = add(F.load(args.train_rerank, args.train_verify, args.top), args.train_rr, args.train_verify2, args.top2, args.train_verify2_list)
    te = add(F.load(args.test_rerank, args.test_verify, args.top), args.test_rr, args.test_verify2, args.top2, args.test_verify2_list)
    vids = sorted({q["gt_video"] for q in tr})
    fold_of = dict(zip(vids, np.random.default_rng(0).permutation(len(vids)) % 5))
    feats = F.FEATS + EXTRA
    res = {"name": args.name, "top": args.top, "features": feats, "inputs": vars(args)}
    out = {}
    for label, cols in (("fused_only", list(range(len(F.FEATS)))), ("combined", list(range(len(feats))))):
        sub = lambda Q: [{**q, "X": q["X"][:, cols]} for q in Q]
        a, b = sub(tr), sub(te)
        P_tr = [None] * len(a)
        for k in range(5):
            m = F.fit([q for q in a if fold_of[q["gt_video"]] != k])
            for i, q in enumerate(a):
                if fold_of[q["gt_video"]] == k:
                    P_tr[i] = m.predict_proba(q["X"])[:, 1]
        model = F.fit(a)
        P_te = [model.predict_proba(q["X"])[:, 1] for q in b]
        res[label] = {"train_crossfit": F.summarize(a, P_tr), "test_frozen": F.summarize(b, P_te),
                      "coef_standardised": dict(zip([feats[c] for c in cols], map(float, model.named_steps["logisticregression"].coef_[0])))}
        out[label] = (P_tr, P_te)
        for k in ("train_crossfit", "test_frozen"):
            print(label, k, json.dumps({x: (round(y, 2) if isinstance(y, float) else y) for x, y in res[label][k].items()}))
    c_tr, c_te = out["combined"]; f_te = out["fused_only"][1]
    hit = lambda Q, P: np.array([q["y"][int(np.argmax(p))] for q, p in zip(Q, P)], float)
    d = hit(te, c_te) - hit(te, f_te); rng = np.random.default_rng(0); n = len(d)
    bs = [100 * d[rng.integers(0, n, n)].mean() for _ in range(2000)]
    res["test_combined_minus_fused"] = {"diff": float(100 * d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    print("combined - fused (test top-1 video)", res["test_combined_minus_fused"])
    run = Path(args.experiments_root) / f'e5-videochoice-{args.name}-{time.strftime("%Y%m%d-%H%M%S")}'
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps(res, indent=2))
    F.write(run / "predictions-chosen-train.jsonl", tr, c_tr); F.write(run / "predictions-chosen-test.jsonl", te, c_te)
    print("wrote", run)


if __name__ == "__main__":
    main()
