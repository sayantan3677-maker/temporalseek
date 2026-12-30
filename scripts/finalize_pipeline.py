"""Assemble the final answer: chosen video + grounded span + boundary margin, with a calibrated confidence.

Usage:
  python scripts/finalize_pipeline.py --name NAME --train-chosen J --train-ground J [J ...] --test-chosen J --test-ground J [J ...]
        --train-index DIR --test-index DIR
--*-ground: locator answers. Several runs of the same model and prompt can be given; the first one that looked at a video counts.
Everything is fitted on the training fold and frozen: the margin (seconds added before the start and after the
end of the grounded span, chosen on the ground-truth-video spans) and the confidence model
P(final answer correct at tIoU >= t). Test numbers are computed once with those frozen values.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporalseek.evaluation.metrics import bootstrap_ci, moment_metrics  # noqa: E402
from temporalseek.retrieval.search import Moment, tiou  # noqa: E402


def read_spans(paths):
    G = {}
    for r in (json.loads(line) for p in paths for line in open(p)):
        g = G.setdefault(r["qid"], {})
        for v, s in r["spans"].items():
            g.setdefault(v, s)
    return G


def load(chosen, ground, index, verify=None):
    dur = {r["video_id"]: r["duration_s"] for r in map(json.loads, open(Path(index) / "videos.jsonl"))}
    G = read_spans(ground)
    V = {r["qid"]: r for r in map(json.loads, open(verify))} if verify else {}
    out = []
    for c in map(json.loads, open(chosen)):
        g = G[c["qid"]]
        top = c["pred"][0][0]
        vspan = {v: (x or {}).get("span") for v, x in (V.get(c["qid"], {}).get("spans") or {}).items()}
        # a chosen video that the locator never looked at keeps its first place, with its verification span or its best window
        span_top = (g[top] or {}).get("span") if top in g else vspan.get(top) or c["pred"][0][1:3]
        out.append({"qid": c["qid"], "gt_video": c["video_id"], "gt": c["gt"], "pred": c["pred"], "top": top, "p_video": c["p_video"],
                    "cand_p": c["cand_p"], "span_top": span_top, "located": top in g,
                    "span_gt": (g.get(c["video_id"]) or {}).get("span"), "dur_top": dur[top], "dur_gt": dur[c["video_id"]],
                    "order": [c["cand_videos"][i] for i in np.argsort(-np.array(c["cand_p"]), kind="stable")],
                    "vspan": vspan, "dur": dur})
    return out


def widen(span, ms, me, dur):
    return (max(0.0, span[0] - ms), min(dur, span[1] + me)) if span else None


def svmr(Q, ms, me):
    return np.array([tiou(*widen(q["span_gt"], ms, me, q["dur_gt"]), *q["gt"]) if q["span_gt"] else 0.0 for q in Q])


def final_preds(Q, ms, me, mv=None, alt_top=False):
    """mv: margin for verification-call spans of the other candidate videos (None = do not use them)."""
    out = []
    for q in Q:
        p = [Moment(*m) for m in q["pred"]]
        s = widen(q["span_top"], ms, me, q["dur_top"])
        head = [Moment(q["top"], s[0], s[1], p[0].score + 2.0)] if s else []
        if mv is not None:
            vids = q["order"] if alt_top else q["order"][1:]
            for v in vids:
                sv = widen(q["vspan"].get(v), mv, mv, q["dur"][v])
                if sv and not (v == q["top"] and s and tiou(*sv, *s) >= 0.7):
                    head.append(Moment(v, sv[0], sv[1], p[0].score + 1.0))
        out.append(head + p)
    return out


def feats(Q, ms, me):
    X = []
    for q in Q:
        s = widen(q["span_top"], ms, me, q["dur_top"])
        cp = sorted(q["cand_p"], reverse=True) + [0.0]
        X.append([q["p_video"], cp[0] - cp[1], float(s is None), (s[1] - s[0]) / q["dur_top"] if s else 0.0, len(q["cand_p"])])
    return np.array(X)


def reliability(p, y, targets, thr=None):
    order = np.argsort(-p); ys = y[order]; n = len(y)
    risk = 1 - np.cumsum(ys) / np.arange(1, n + 1)
    ece = 0.0
    for lo in np.linspace(0, 0.9, 10):
        m = (p >= lo) & (p < lo + 0.1 + 1e-9)
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    r = {"base_rate": float(y.mean()), "auroc": float(roc_auc_score(y, p)), "aurc": float(risk.mean()), "ece": float(ece),
         "brier": float(brier_score_loss(y, p)), "acc@cov20": float(ys[:max(1, n // 5)].mean()), "acc@cov50": float(ys[:n // 2].mean())}
    if thr is None:  # choose thresholds here (training fold): largest coverage whose risk meets the target
        thr = {}
        ps = p[order]
        for t in targets:
            ok = np.where(risk <= t)[0]
            thr[str(t)] = float(ps[ok[-1]]) if len(ok) else 1.1
    r["operating_points"] = {t: {"threshold": th, "coverage": float((p >= th).mean()),
                                 "risk": float(1 - y[p >= th].mean()) if (p >= th).any() else None} for t, th in thr.items()}
    return r, thr


def main():
    ap = argparse.ArgumentParser()
    for a in ("name", "train-chosen", "test-chosen", "train-index", "test-index"):
        ap.add_argument(f"--{a}", required=True)
    ap.add_argument("--train-ground", required=True, nargs="+")
    ap.add_argument("--test-ground", required=True, nargs="+")
    ap.add_argument("--train-verify", default=None)
    ap.add_argument("--test-verify", default=None)
    ap.add_argument("--experiments-root", default="experiments")
    args = ap.parse_args()
    tr = load(args.train_chosen, args.train_ground, args.train_index, args.train_verify)
    te = load(args.test_chosen, args.test_ground, args.test_index, args.test_verify)

    grid = np.arange(0, 4.01, 0.25)
    best, table = None, {}
    for ms in grid:
        for me in grid:
            i = svmr(tr, ms, me)
            sc = (i >= 0.5).mean() + (i >= 0.7).mean()
            if ms == me:
                table[f"{ms:g}"] = [float(100 * (i >= 0.5).mean()), float(100 * (i >= 0.7).mean()), float(100 * i.mean())]
            if best is None or sc > best[0]:
                best = (sc, float(ms), float(me))
    _, ms, me = best
    res = {"name": args.name, "margin_s": {"before_start": ms, "after_end": me, "fitted_on": "training fold, ground-truth-video spans"},
           "train_symmetric_margin_table_r1@0.5_r1@0.7_mIoU": table, "inputs": vars(args)}

    # list variant (how the other candidates' verification spans are added) chosen on the training fold by R@5
    variant = {"mv": None, "alt_top": False}
    if args.train_verify:
        gtr = [(q["gt_video"], *q["gt"]) for q in tr]
        best_v = None
        for mv in (1.0, 1.5, 2.0, 2.5):
            for alt in (False, True):
                t, _ = moment_metrics(final_preds(tr, ms, me, mv, alt), gtr)
                sc = t["0.5"]["r5"] + t["0.7"]["r5"]
                if best_v is None or sc > best_v[0]:
                    best_v = (sc, mv, alt)
        variant = {"mv": best_v[1], "alt_top": best_v[2]}
    res["list_variant"] = {**variant, "fitted_on": "training fold, R@5"}

    def block(Q, m0, m1, use_variant=True):
        gts = [(q["gt_video"], *q["gt"]) for q in Q]
        tab, ranks = moment_metrics(final_preds(Q, m0, m1, **(variant if use_variant else {})), gts)
        i = svmr(Q, m0, m1)
        hit5 = np.array([q["top"] == q["gt_video"] and q["span_top"] is not None and tiou(*widen(q["span_top"], m0, m1, q["dur_top"]), *q["gt"]) >= 0.5 for q in Q])
        hit7 = np.array([q["top"] == q["gt_video"] and q["span_top"] is not None and tiou(*widen(q["span_top"], m0, m1, q["dur_top"]), *q["gt"]) >= 0.7 for q in Q])
        hit5, hit7 = ranks["0.5"] == 1, ranks["0.7"] == 1  # same definition as the reported R@1
        return {"n": len(Q), "VCMR": tab, "VCMR_r1@0.5_ci95": list(bootstrap_ci(hit5)), "VCMR_r1@0.7_ci95": list(bootstrap_ci(hit7)),
                "top1_video_correct": float(100 * np.mean([q["top"] == q["gt_video"] for q in Q])),
                "SVMR": {"r1@0.5": float(100 * (i >= 0.5).mean()), "r1@0.7": float(100 * (i >= 0.7).mean()), "mIoU": float(100 * i.mean()),
                         "r1@0.5_ci95": list(bootstrap_ci(i >= 0.5)), "r1@0.7_ci95": list(bootstrap_ci(i >= 0.7))},
                "span_missing_frac_top": float(np.mean([q["span_top"] is None for q in Q])),
                "never_located_frac_top": float(np.mean([not q["located"] for q in Q]))}, hit5, hit7

    res["train"], htr5, htr7 = block(tr, ms, me)
    res["test"], hte5, hte7 = block(te, ms, me)
    res["test_no_margin"], _, _ = block(te, 0.0, 0.0, use_variant=False)
    res["test_single_span"], _, _ = block(te, ms, me, use_variant=False)

    # E6: confidence of the final answer, fitted on the training fold (logistic then isotonic), frozen for test.
    Xtr, Xte = feats(tr, ms, me), feats(te, ms, me)
    res["calibration"] = {}
    for name, ytr, yte in (("0.5", htr5, hte5), ("0.7", htr7, hte7)):
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
        iso = IsotonicRegression(out_of_bounds="clip").fit(lr.predict_proba(Xtr)[:, 1], ytr)
        ptr, pte = iso.predict(lr.predict_proba(Xtr)[:, 1]), iso.predict(lr.predict_proba(Xte)[:, 1])
        rtr, thr = reliability(ptr, ytr.astype(float), (0.5, 0.4, 0.3, 0.2))
        rte, _ = reliability(pte, yte.astype(float), (), thr)
        res["calibration"][name] = {"train": rtr, "test": rte}

    run = Path(args.experiments_root) / f'e4e6-final-{args.name}-{time.strftime("%Y%m%d-%H%M%S")}'
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps(res, indent=2))
    with open(run / "predictions-final-test.jsonl", "w") as f:
        for q, p in zip(te, final_preds(te, ms, me, **variant)):
            f.write(json.dumps({"qid": q["qid"], "video_id": q["gt_video"], "gt": q["gt"],
                                "pred": [[m.video_id, m.start_s, m.end_s, round(m.score, 5)] for m in p[:20]]}) + "\n")
    print("margin", ms, me)
    print("list variant", variant)
    for k in ("train", "test", "test_single_span", "test_no_margin"):
        b = res[k]
        print(f'[{k}] VCMR 0.5: ' + " ".join(f"{b['VCMR']['0.5'][f'r{x}']:.2f}" for x in (1, 5, 10)) + " | 0.7: " + " ".join(f"{b['VCMR']['0.7'][f'r{x}']:.2f}" for x in (1, 5, 10))
              + f' | CI r1 {[round(x, 1) for x in b["VCMR_r1@0.5_ci95"]]} {[round(x, 1) for x in b["VCMR_r1@0.7_ci95"]]} | top1 video {b["top1_video_correct"]:.2f}'
              + f' | SVMR {b["SVMR"]["r1@0.5"]:.2f}/{b["SVMR"]["r1@0.7"]:.2f} mIoU {b["SVMR"]["mIoU"]:.2f}')
    for t in ("0.5", "0.7"):
        c = res["calibration"][t]["test"]
        print(f"[calibration IoU {t}] " + " ".join(f"{k} {v:.3f}" for k, v in c.items() if k != "operating_points"),
              {k: (round(v["coverage"], 3), round(v["risk"], 3) if v["risk"] is not None else None) for k, v in c["operating_points"].items()})
    print("wrote", run)


if __name__ == "__main__":
    main()
