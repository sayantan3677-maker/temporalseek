"""E5 for the hosted pipeline: how many verification calls are worth making, fixed vs adaptive (CPU only).

Usage: python scripts/fit_hosted_policy.py --name NAME --train-rerank J --train-verify J --test-rerank J --test-verify J
Uses the saved top-5 verification outputs (P(yes) and a span per candidate video).
  fixed k   : verify the first k videos of the reranker order, choose with a logistic model fitted for that k.
  adaptive  : verify in reranker order and stop at the first video with P(yes) >= tau (answer = that video);
              if none of the 5 passes, choose with the k=5 model. tau is picked on the training fold per call budget.
The answer span is the verification call's own span widened by a margin fitted on the training fold, so every row
costs exactly its verification calls (no second grounding call). Train numbers are cross-fitted by video.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fit_video_choice import fit, load  # noqa: E402
from temporalseek.retrieval.search import tiou  # noqa: E402


def attach(Q, verify):
    V = {r["qid"]: r for r in map(json.loads, open(verify))}
    for q in Q:
        sp = V[q["qid"]]["spans"]
        q["spans"] = [(sp.get(v) or {}).get("span") for v in q["vids"]]
        q["span_gt"] = (sp.get(q["gt_video"]) or {}).get("span")
        q["win"] = [next(((m[1], m[2]) for m in q["pred"] if m[0] == v), None) for v in q["vids"]]
    return Q


def hit(q, j, m, thr):
    if not q["y"][j]:
        return False
    s = q["spans"][j]
    s = (max(0.0, s[0] - m), s[1] + m) if s else q["win"][j]
    return tiou(*s, *q["gt"]) >= thr


def crossfit(tr, k):
    vids = sorted({q["gt_video"] for q in tr})
    fold = dict(zip(vids, np.random.default_rng(0).permutation(len(vids)) % 5))
    P = [None] * len(tr)
    for f in range(5):
        m = fit([{**q, "X": q["X"][:k], "y": q["y"][:k]} for q in tr if fold[q["gt_video"]] != f])
        for i, q in enumerate(tr):
            if fold[q["gt_video"]] == f:
                P[i] = m.predict_proba(q["X"][:k])[:, 1]
    return P


def refeat(Q, k):
    """Features recomputed as if only the first k videos had been verified (unverified ones get no P(yes))."""
    out = []
    for q in Q:
        X = q["X"].copy()
        n = len(X)
        py = np.where(np.arange(n) < k, X[:, 4], 0.5); miss = np.where(np.arange(n) < k, X[:, 5], 1.0)
        X[:, 4], X[:, 5] = py, miss
        for j in range(n):
            others = [py[i] for i in range(n) if i != j] or [0.0]
            X[j, 6] = py[j] - max(others)
        out.append({**q, "X": X})
    return out


def evaluate(Q, choice, calls, m):
    v = np.array([q["y"][c] for q, c in zip(Q, choice)]); h5 = np.array([hit(q, c, m, 0.5) for q, c in zip(Q, choice)])
    h7 = np.array([hit(q, c, m, 0.7) for q, c in zip(Q, choice)])
    rng = np.random.default_rng(0); n = len(Q)
    ci = lambda x: [float(np.percentile(b, p)) for b in [[100 * x[rng.integers(0, n, n)].mean() for _ in range(1000)]] for p in (2.5, 97.5)]
    return {"mean_calls": float(np.mean(calls)), "top1_video": float(100 * v.mean()), "vcmr_r1@0.5": float(100 * h5.mean()),
            "vcmr_r1@0.7": float(100 * h7.mean()), "vcmr_r1@0.5_ci95": ci(h5), "vcmr_r1@0.7_ci95": ci(h7)}


def main():
    ap = argparse.ArgumentParser()
    for a in ("name", "train-rerank", "train-verify", "test-rerank", "test-verify"):
        ap.add_argument(f"--{a}", required=True)
    args = ap.parse_args()
    tr = attach(load(args.train_rerank, args.train_verify, 5), args.train_verify)
    te = attach(load(args.test_rerank, args.test_verify, 5), args.test_verify)
    grid = np.arange(0, 3.01, 0.25)
    sv = lambda m: np.mean([(tiou(max(0.0, q["span_gt"][0] - m), q["span_gt"][1] + m, *q["gt"]) >= 0.5) + (tiou(max(0.0, q["span_gt"][0] - m), q["span_gt"][1] + m, *q["gt"]) >= 0.7)
                            if q["span_gt"] else 0 for q in tr])
    m = float(grid[int(np.argmax([sv(x) for x in grid]))])
    res = {"name": args.name, "margin_s": m, "fixed": {}, "adaptive": {}, "inputs": vars(args)}

    Ptr5 = Pte5 = None
    for k in (0, 1, 2, 3, 4, 5):
        trk, tek = refeat(tr, k), refeat(te, k)
        Ptr = crossfit(trk, 5); model = fit(trk); Pte = [model.predict_proba(q["X"])[:, 1] for q in tek]
        if k == 5:
            Ptr5, Pte5 = Ptr, Pte
        res["fixed"][k] = {"train": evaluate(tr, [int(np.argmax(p)) for p in Ptr], [k] * len(tr), m),
                           "test": evaluate(te, [int(np.argmax(p)) for p in Pte], [k] * len(te), m)}

    def adaptive(Q, P5, tau):
        choice, calls = [], []
        for q, p in zip(Q, P5):
            py = q["X"][:, 4]
            j = next((i for i in range(len(py)) if q["X"][i, 5] == 0 and py[i] >= tau), None)
            choice.append(j if j is not None else int(np.argmax(p))); calls.append(j + 1 if j is not None else len(py))
        return choice, calls

    taus = np.round(np.concatenate([np.arange(0.5, 0.95, 0.05), [0.95, 0.97, 0.98, 0.99, 0.995, 0.999]]), 3)
    sweep = {float(t): evaluate(tr, *adaptive(tr, Ptr5, t), m) for t in taus}
    for budget in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        ok = [t for t, r in sweep.items() if r["mean_calls"] <= budget]
        if not ok:
            continue
        tau = max(ok, key=lambda t: sweep[t]["vcmr_r1@0.5"])
        r = evaluate(te, *adaptive(te, Pte5, tau), m)
        c = r["mean_calls"]; lo, hi = int(np.floor(c)), int(np.ceil(c))
        interp = {x: (res["fixed"][lo]["test"][x] * (hi - c) + res["fixed"][hi]["test"][x] * (c - lo)) if hi > lo else res["fixed"][lo]["test"][x]
                  for x in ("top1_video", "vcmr_r1@0.5", "vcmr_r1@0.7")}
        res["adaptive"][budget] = {"tau": tau, "train": sweep[tau], "test": r, "fixed_interpolated_at_same_calls_test": interp}

    run = Path("experiments") / f'e5-hosted-policy-{args.name}-{time.strftime("%Y%m%d-%H%M%S")}'
    run.mkdir(parents=True); (run / "metrics.json").write_text(json.dumps(res, indent=2))
    print("margin for verification spans:", m)
    for k, r in res["fixed"].items():
        t = r["test"]; print(f'fixed k={k}: top1 video {t["top1_video"]:.2f} VCMR {t["vcmr_r1@0.5"]:.2f} / {t["vcmr_r1@0.7"]:.2f}   (train {r["train"]["vcmr_r1@0.5"]:.2f} / {r["train"]["vcmr_r1@0.7"]:.2f})')
    for b, r in res["adaptive"].items():
        t, f = r["test"], r["fixed_interpolated_at_same_calls_test"]
        print(f'adaptive budget {b} tau {r["tau"]}: calls {t["mean_calls"]:.2f} top1 {t["top1_video"]:.2f} VCMR {t["vcmr_r1@0.5"]:.2f} {t["vcmr_r1@0.5_ci95"]} / {t["vcmr_r1@0.7"]:.2f} | fixed at same calls: {f["top1_video"]:.2f} {f["vcmr_r1@0.5"]:.2f} / {f["vcmr_r1@0.7"]:.2f}')
    print("wrote", run)


if __name__ == "__main__":
    main()
