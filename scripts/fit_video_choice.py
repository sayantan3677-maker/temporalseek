"""Choose the answer video among the top candidates from reranker scores and hosted verification.

Usage:
  python scripts/fit_video_choice.py --name NAME --train-rerank J --train-verify J --test-rerank J --test-verify J [--top 5]
Fits a logistic model P(candidate video is the right one) on the training fold (5-fold cross-fitting by
ground-truth video gives the honest training-fold numbers), freezes it, applies it to the test split.
Writes metrics.json and predictions-chosen-{train,test}.jsonl (input moments regrouped by the new video
order, with the cross-fitted / frozen probability of the chosen video as `p_video`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporalseek.evaluation.metrics import bootstrap_ci  # noqa: E402

FEATS = ["rank", "rr_max", "rr_gap_to_best", "n_windows", "p_yes", "p_yes_missing", "p_yes_minus_best_other"]


def check_verified(cands, spans, qid, path):
    """Refuse a verification file that was made for another candidate list.

    The file also holds the ground-truth video (for SVMR). If some candidates have no entry, having one marks the right video."""
    lost = [c for c in cands if c not in spans]
    if lost:
        raise ValueError(f"{path}: query {qid} has no entry for candidate(s) {', '.join(lost)}. The file was made for another "
                         "candidate list, and it always holds the ground-truth video, so reading it here would leak the label.")


def load(rerank, verify, top):
    R = {r["qid"]: r for r in map(json.loads, open(rerank))}
    V = [json.loads(l) for l in open(verify)]
    Q = []
    for v in V:
        r = R[v["qid"]]
        vids = list(dict.fromkeys(p[0] for p in r["pred"]))[:top]
        check_verified(vids, v["spans"], v["qid"], verify)
        best = max((p[3] for p in r["pred"]), default=0.0)
        py = [v["spans"].get(c, {}).get("p_yes") for c in vids]
        pyf = [0.5 if p is None else p for p in py]
        X = []
        for j, c in enumerate(vids):
            sc = [p[3] for p in r["pred"] if p[0] == c]
            others = [pyf[i] for i in range(len(vids)) if i != j] or [0.0]
            X.append([j, max(sc), best - max(sc), len(sc), pyf[j], float(py[j] is None), pyf[j] - max(others)])
        Q.append({"qid": v["qid"], "gt_video": v["video_id"], "gt": v["gt"], "vids": vids, "X": np.array(X, float).reshape(-1, len(FEATS)),
                  "y": np.array([c == v["video_id"] for c in vids]), "pred": r["pred"]})
    return Q


def fit(Q):
    X = np.concatenate([q["X"] for q in Q]); y = np.concatenate([q["y"] for q in Q])
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(X, y)


def summarize(Q, P):
    """P: per-query candidate probabilities."""
    base = np.array([q["y"][0] for q in Q]); ch = np.array([q["y"][int(np.argmax(p))] for q, p in zip(Q, P)])
    rng = np.random.default_rng(0); n = len(Q)
    d = [(ch[i].mean() - base[i].mean()) * 100 for i in (rng.integers(0, n, n) for _ in range(2000))]
    order_hit = lambda k: float(100 * np.mean([q["y"][np.argsort(-p)[:k]].any() for q, p in zip(Q, P)]))
    return {"n": n, "top1_video_search": float(100 * base.mean()), "top1_video_chosen": float(100 * ch.mean()),
            "top1_video_chosen_ci95": list(bootstrap_ci(ch)), "diff_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "chosen_r2": order_hit(2), "chosen_r3": order_hit(3), "oracle_in_candidates": float(100 * np.mean([q["y"].any() for q in Q])),
            "auroc_candidate": float(roc_auc_score(np.concatenate([q["y"] for q in Q]), np.concatenate(P))),
            "auroc_chosen_is_correct": float(roc_auc_score(ch, [p.max() for p in P])) if 0 < ch.mean() < 1 else None}


def write(path, Q, P):
    with open(path, "w") as f:
        for q, p in zip(Q, P):
            order = [q["vids"][i] for i in np.argsort(-p, kind="stable")]
            rank = {v: i for i, v in enumerate(order)}
            pred = sorted(q["pred"], key=lambda m: rank.get(m[0], len(order)))
            f.write(json.dumps({"qid": q["qid"], "video_id": q["gt_video"], "gt": q["gt"], "p_video": float(p.max()),
                                "cand_videos": q["vids"], "cand_p": [float(x) for x in p], "pred": pred}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    for a in ("name", "train-rerank", "train-verify", "test-rerank", "test-verify"):
        ap.add_argument(f"--{a}", required=True)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--experiments-root", default="experiments")
    args = ap.parse_args()
    tr, te = load(args.train_rerank, args.train_verify, args.top), load(args.test_rerank, args.test_verify, args.top)
    vids = sorted({q["gt_video"] for q in tr})
    fold_of = dict(zip(vids, np.random.default_rng(0).permutation(len(vids)) % 5))
    P_tr = [None] * len(tr)
    for k in range(5):
        m = fit([q for q in tr if fold_of[q["gt_video"]] != k])
        for i, q in enumerate(tr):
            if fold_of[q["gt_video"]] == k:
                P_tr[i] = m.predict_proba(q["X"])[:, 1]
    model = fit(tr)
    P_te = [model.predict_proba(q["X"])[:, 1] for q in te]
    lr = model.named_steps["logisticregression"]
    res = {"name": args.name, "top": args.top, "features": FEATS, "coef_standardised": dict(zip(FEATS, map(float, lr.coef_[0]))),
           "train_crossfit": summarize(tr, P_tr), "test_frozen": summarize(te, P_te),
           "ablation_test_p_yes_only": summarize(te, [q["X"][:, 4] - 1e-6 * q["X"][:, 0] for q in te]),
           "inputs": vars(args)}
    run = Path(args.experiments_root) / f'e5-videochoice-{args.name}-{time.strftime("%Y%m%d-%H%M%S")}'
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps(res, indent=2))
    import joblib
    joblib.dump({"model": model, "features": FEATS, "top": args.top}, run / "chooser.joblib")
    write(run / "predictions-chosen-train.jsonl", tr, P_tr); write(run / "predictions-chosen-test.jsonl", te, P_te)
    for k in ("train_crossfit", "test_frozen", "ablation_test_p_yes_only"):
        print(k, json.dumps({a: (round(b, 2) if isinstance(b, float) else b) for a, b in res[k].items()}))
    print("coef", {a: round(b, 2) for a, b in res["coef_standardised"].items()})
    print("wrote", run)


if __name__ == "__main__":
    main()
