"""E6 (first-stage only): fit a correctness calibrator on TRAIN-split trajectories, freeze it,
and measure reliability on the TEST split.

Usage: python scripts/fit_calibration.py --train-config <yaml> --test-config <yaml> [--variant w10_s5]

Train videos are partitioned into disjoint pseudo-corpora of about the test corpus size, so the
score statistics seen at fit time resemble a test-sized search. The last fold is held out for
validation and threshold selection. Nothing is fitted or tuned on test queries.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from temporalseek.config import index_dir, load_config  # noqa: E402
from temporalseek.controller.calibration import (Calibrator, auroc, brier, ece, risk_coverage,  # noqa: E402
                                                 threshold_for_risk)
from temporalseek.controller.features import FEATURE_NAMES, query_features  # noqa: E402
from temporalseek.evaluation.metrics import first_hit_rank  # noqa: E402
from temporalseek.evaluation.verified import load_queries  # noqa: E402
from temporalseek.indexing.store import EmbeddingStore  # noqa: E402
from temporalseek.models import build_encoder  # noqa: E402
from temporalseek.retrieval.search import WindowIndex  # noqa: E402

IOUS = (0.5, 0.7)


def trajectories(store, queries, Q, var, sc):
    """Features and top-1 correctness labels for queries searched against `store`."""
    widx = (WindowIndex.from_frames(store, var["window_lengths"], var.get("stride_ratio", 0.5))
            if store.manifest["granularity"] == "frame" else WindowIndex.from_clips(store, var.get("window_lengths")))
    preds = widx.search(Q, sc["topk_windows"], sc["topk_moments"], sc["nms_thr"])
    X = np.stack([query_features(p, q.text) for p, q in zip(preds, queries)])
    y = {m: np.array([first_hit_rank(p[:1], q.video_id, q.start_s, q.end_s, m) == 1 for p, q in zip(preds, queries)], float)
         for m in IOUS}
    return X, y


def reliability(conf, y):
    cov, risk, aurc = risk_coverage(conf, y)
    at = lambda c: float(1 - risk[max(0, int(round(c * len(y))) - 1)])  # noqa: E731
    return {"auroc": auroc(conf, y), "aurc": aurc, "acc@cov20": at(0.2), "acc@cov50": at(0.5), "acc@cov100": at(1.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-config", required=True)
    ap.add_argument("--test-config", required=True)
    ap.add_argument("--variant", default="w10_s5")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ctr, cte = load_config(args.train_config), load_config(args.test_config)
    sc = cte["search"]
    var = next(v for v in sc["variants"] if v["name"] == args.variant)
    enc = build_encoder(cte["model"])

    te_store = EmbeddingStore.load(index_dir(cte))
    te_q = load_queries(cte["paths"]["anno_root"], cte["dataset"]["name"], cte["dataset"]["split"], cte["dataset"].get("query_field", "fig_desc"))
    Xte, yte = trajectories(te_store, te_q, enc.encode_text([q.text for q in te_q]), var, sc)

    tr_store = EmbeddingStore.load(index_dir(ctr))
    tr_q = load_queries(ctr["paths"]["anno_root"], ctr["dataset"]["name"], ctr["dataset"]["split"], ctr["dataset"].get("query_field", "fig_desc"))
    te_ids = {r["video_id"] for r in te_store.videos}
    assert not te_ids & {r["video_id"] for r in tr_store.videos}, "train and test corpora share videos"
    n_folds = max(2, round(len(tr_store.videos) / len(te_store.videos)))
    perm = np.random.default_rng(args.seed).permutation(len(tr_store.videos))
    Xs, ys, fold_of = [], {m: [] for m in IOUS}, []
    for f, vid_idx in enumerate(np.array_split(perm, n_folds)):
        sub = tr_store.subset(sorted(vid_idx.tolist()))
        ids = {r["video_id"] for r in sub.videos}
        qs = [q for q in tr_q if q.video_id in ids]
        X, y = trajectories(sub, qs, enc.encode_text([q.text for q in qs]), var, sc)
        Xs.append(X); fold_of.append(np.full(len(qs), f))
        for m in IOUS:
            ys[m].append(y[m])
    X, fold_of = np.concatenate(Xs), np.concatenate(fold_of)
    fit, val = fold_of < n_folds - 1, fold_of == n_folds - 1

    res = {"variant": args.variant, "features": FEATURE_NAMES, "n_folds": n_folds,
           "n_fit": int(fit.sum()), "n_val": int(val.sum()), "n_test": len(te_q),
           "train_index": str(index_dir(ctr)), "test_index": str(index_dir(cte)), "iou": {}}
    run_dir = Path(cte["paths"]["experiments_root"]) / f'e6-calib-firststage-{cte["model"]["name"]}-{time.strftime("%Y%m%d-%H%M%S")}'
    run_dir.mkdir(parents=True, exist_ok=True)
    for m in IOUS:
        y = np.concatenate(ys[m])
        out = {"base_rate": {"fit": float(y[fit].mean()), "val": float(y[val].mean()), "test": float(yte[m].mean())},
               "uncalibrated_test": {"top1_score": reliability(Xte[:, 0], yte[m]),
                                     "margin_1_2": reliability(Xte[:, 1], yte[m])}}
        for name, iso in (("logistic", False), ("logistic+isotonic", True)):
            cal = Calibrator(isotonic=iso).fit(X[fit], y[fit])
            pv, pt = cal.predict(X[val]), cal.predict(Xte)
            entry = {"val": {"ece": ece(pv, y[val]), "brier": brier(pv, y[val]), **reliability(pv, y[val])},
                     "test": {"ece": ece(pt, yte[m]), "brier": brier(pt, yte[m]), **reliability(pt, yte[m])},
                     "operating_points": {}}
            for target in (0.5, 0.3, 0.2):  # thresholds chosen on validation, applied frozen to test
                thr, cov_v = threshold_for_risk(pv, y[val], target)
                ans = pt >= thr
                entry["operating_points"][f"risk<={target}"] = {
                    "threshold": thr, "val_coverage": cov_v, "test_coverage": float(ans.mean()),
                    "test_risk": float(1 - yte[m][ans].mean()) if ans.any() else None}
            if not iso:
                lr = cal.lr.named_steps["logisticregression"]
                entry["coef_standardised"] = dict(zip(FEATURE_NAMES, np.round(lr.coef_[0], 3).tolist()))
            out[name] = entry
            with open(run_dir / f"calibrator-iou{m}-{name}.pkl", "wb") as fh:
                pickle.dump(cal, fh)
        res["iou"][str(m)] = out
        t = out["logistic"]["test"]; u = out["uncalibrated_test"]["top1_score"]
        print(f'IoU {m}: base rate test {out["base_rate"]["test"]:.3f} | raw top1 AUROC {u["auroc"]:.3f} AURC {u["aurc"]:.3f} | '
              f'calibrated AUROC {t["auroc"]:.3f} AURC {t["aurc"]:.3f} ECE {t["ece"]:.3f} Brier {t["brier"]:.3f} '
              f'acc@cov20 {t["acc@cov20"]:.3f} | ops {json.dumps(out["logistic"]["operating_points"])}')
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    print(f"wrote {run_dir}/metrics.json")


if __name__ == "__main__":
    main()
