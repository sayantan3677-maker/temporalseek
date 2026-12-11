"""E5 adaptive reranking policy and E6 calibrated stopping, fitted offline from saved predictions.

Usage:
  python scripts/fit_policy.py --name <tag> \
      --train-first <first-stage jsonl> --train-rerank <reranked jsonl> \
      --test-first <first-stage jsonl> --test-rerank <reranked jsonl>

Each pair of files lists the same top-20 moments per query: first-stage order and scores in the first
file, reranker scores in the second. Everything (calibrators, thresholds) is fitted on the TRAIN pair,
whose videos are disjoint from test, and applied frozen to the TEST pair. No model is called here.

Policies (cost = reranker calls per query; candidates are always scored in first-stage order):
  fixed-k      rescore the first k candidates for every query (non-adaptive reference).
  gate         a calibrator on first-stage features predicts P(first-stage top-1 is correct); queries above
               a threshold skip the reranker, the others get the full depth.
  early-exit   score candidates one by one and stop as soon as the best reranker score so far reaches a
               threshold.
  learned-stop like early-exit, but stops when a calibrator on (reranker scores so far + first-stage
               features) says the current best is likely correct, or that scoring more is unlikely to help.
Thresholds are picked on train to meet a mean-call budget, then measured on test.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from temporalseek.controller.calibration import (Calibrator, auroc, brier, ece, risk_coverage,  # noqa: E402
                                                 threshold_for_risk)

IOUS = (0.5, 0.7)
N = 20
BUDGETS = (2, 3, 5, 8, 10, 15)
FS_FEATURES = ["top1_score", "margin_1_2", "margin_1_5", "margin_1_10", "top10_std", "top10_n_videos",
               "top10_frac_top1_video", "top1_len_s"]


def tiou(s1, e1, s2, e2):
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    return inter / union if union > 0 else 0.0


class Split:
    """Per-query arrays over the first-stage top-N: first-stage score f, reranker score r, correctness c[iou]."""

    def __init__(self, first_path, rerank_path):
        first = [json.loads(l) for l in open(first_path)]
        rer = {r["qid"]: r for r in map(json.loads, open(rerank_path))}
        n = len(first)
        self.f = np.zeros((n, N)); self.r = np.zeros((n, N))
        self.c = {m: np.zeros((n, N), bool) for m in IOUS}
        self.same_video_as_top = np.zeros((n, N), bool)
        self.length = np.zeros((n, N))
        self.vid_code = np.zeros((n, N), int)
        for i, q in enumerate(first):
            rs = {(v, round(s, 2), round(e, 2)): sc for v, s, e, sc in rer[q["qid"]]["pred"]}
            cand = q["pred"][:N]
            if len(cand) != N:
                raise SystemExit(f"{q['qid']}: {len(cand)} candidates, expected {N}")
            codes = {}
            for j, (v, s, e, sc) in enumerate(cand):
                key = (v, round(s, 2), round(e, 2))
                if key not in rs:
                    raise SystemExit(f"candidate mismatch for {q['qid']}")
                self.f[i, j], self.r[i, j] = sc, rs[key]
                iou = tiou(s, e, *q["gt"]) if v == q["video_id"] else 0.0
                for m in IOUS:
                    self.c[m][i, j] = iou >= m
                self.same_video_as_top[i, j] = v == cand[0][0]
                self.length[i, j] = e - s
                self.vid_code[i, j] = codes.setdefault(v, len(codes))
        self.n = n

    def fs_features(self):
        f = self.f
        nvid = np.array([len(set(row[:10])) for row in self.vid_code])
        return np.column_stack([f[:, 0], f[:, 0] - f[:, 1], f[:, 0] - f[:, 4], f[:, 0] - f[:, 9], f[:, :10].std(1),
                                nvid, self.same_video_as_top[:, :10].mean(1), self.length[:, 0]])

    def top_after(self, k):
        """Index (in first-stage order) of the rank-1 moment after rescoring the first k candidates (per query).
        k may be a scalar or an array of per-query depths."""
        k = np.broadcast_to(np.asarray(k), (self.n,))
        masked = np.where(np.arange(N)[None, :] < k[:, None], self.r, -np.inf)
        return np.where(k > 0, masked.argmax(1), 0)

    def acc(self, top, m):
        return self.c[m][np.arange(self.n), top]

    def state_features(self, k):
        """Features available after scoring the first k candidates (k >= 1)."""
        r = self.r[:, :k]
        srt = np.sort(r, 1)[:, ::-1]
        best = r.argmax(1)
        second = srt[:, 1] if k > 1 else np.zeros(self.n)
        rows = np.arange(self.n)
        return np.column_stack([
            srt[:, 0], srt[:, 0] - second, r.mean(1), best == 0, best / N,
            self.f[rows, best], self.f[:, 0] - self.f[rows, best], self.length[rows, best],
            (self.vid_code[:, :k] == self.vid_code[rows, best][:, None]).mean(1),
            np.full(self.n, k / N), self.fs_features()[:, 1:],
        ])


def pct(x):
    return round(100 * float(np.mean(x)), 2)


def paired_ci(a, b, n_boot=2000, seed=0):
    """95% bootstrap CI (percentage points) of mean(a) - mean(b), queries resampled jointly."""
    rng = np.random.default_rng(seed)
    d = a.astype(float) - b.astype(float)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    m = d[idx].mean(1) * 100
    return [round(float(np.percentile(m, 2.5)), 2), round(float(np.percentile(m, 97.5)), 2)]


def depths_early_exit(S, score_fn, thr, min_k=1):
    """Per-query stopping depth: first k >= min_k at which score_fn(k) >= thr, else N."""
    depth = np.full(S.n, N)
    done = np.zeros(S.n, bool)
    for k in range(min_k, N):
        stop = (score_fn(k) >= thr) & ~done
        depth[stop] = k
        done |= stop
    return depth


def pick_threshold(depth_at, grid, budget):
    """Largest-cost setting whose mean train calls stay within budget. depth_at(thr) -> per-query depths.
    Returns the threshold with the highest mean calls <= budget (more calls = more accuracy on train)."""
    best = None
    for thr in grid:
        c = depth_at(thr).mean()
        if c <= budget and (best is None or c > best[1]):
            best = (float(thr), float(c))
    return best


def evaluate_policy(name, tr, te, depth_tr_at, depth_te_at, grid, fixed_te):
    """Sweep thresholds, choose per budget on train, report on test against fixed depth."""
    out = {"budgets": {}, "curve_test": []}
    for thr in grid:
        d = depth_te_at(thr)
        top = te.top_after(d)
        out["curve_test"].append({"thr": float(thr), "calls": round(float(d.mean()), 3),
                                  **{f"r1@{m}": pct(te.acc(top, m)) for m in IOUS}})
    for b in BUDGETS:
        sel = pick_threshold(depth_tr_at, grid, b)
        if sel is None:
            continue
        thr, train_calls = sel
        d = depth_te_at(thr)
        top = te.top_after(d)
        calls = float(d.mean())
        k_ref = int(np.ceil(calls - 1e-9))  # fixed depth that spends at least as many calls
        ref_top = te.top_after(k_ref)
        entry = {"threshold": thr, "train_calls": round(train_calls, 2), "test_calls": round(calls, 2),
                 "frac_zero_calls": round(float((d == 0).mean()), 3), "frac_full_depth": round(float((d == N).mean()), 3),
                 "fixed_depth_compared": k_ref}
        for m in IOUS:
            a, r = te.acc(top, m), te.acc(ref_top, m)
            entry[f"r1@{m}"] = pct(a)
            entry[f"fixed_r1@{m}"] = pct(r)
            entry[f"diff_ci95@{m}"] = paired_ci(a, r)
            entry[f"fixed_same_budget_r1@{m}"] = fixed_te[b][m]
        out["budgets"][str(b)] = entry
    print(f"\n[{name}] budget: test calls | r1@0.5 policy vs fixed-k (k) diff CI | r1@0.7 policy vs fixed")
    for b, e in out["budgets"].items():
        print(f"  {b:>2}: {e['test_calls']:5.2f} | {e['r1@0.5']:5.2f} vs {e['fixed_r1@0.5']:5.2f} (k={e['fixed_depth_compared']}) "
              f"{e['diff_ci95@0.5']} | {e['r1@0.7']:5.2f} vs {e['fixed_r1@0.7']:5.2f} {e['diff_ci95@0.7']}")
    return out


def reliability(conf, y):
    cov, risk, aurc = risk_coverage(conf, y)
    at = lambda c: float(1 - risk[max(0, int(round(c * len(y))) - 1)])  # noqa: E731
    return {"auroc": auroc(conf, y), "aurc": aurc, "acc@cov20": at(0.2), "acc@cov50": at(0.5), "acc@cov100": at(1.0)}


def video_folds(S, first_path, n_folds=5, seed=0):
    """Assign each query a fold by its ground-truth video, so calibrators are validated on unseen videos."""
    vids = [json.loads(l)["video_id"] for l in open(first_path)]
    uniq = sorted(set(vids))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    fold = {uniq[j]: i % n_folds for i, j in enumerate(perm)}
    return np.array([fold[v] for v in vids])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    for a in ("train-first", "train-rerank", "test-first", "test-rerank"):
        ap.add_argument(f"--{a}", required=True)
    ap.add_argument("--experiments-root", default="experiments")
    ap.add_argument("--debug", action="store_true", help="smoke test only: results are not a benchmark")
    args = ap.parse_args()

    tr, te = Split(args.train_first, args.train_rerank), Split(args.test_first, args.test_rerank)
    tr_vid = {json.loads(l)["video_id"] for l in open(args.train_first)}
    te_vid = {json.loads(l)["video_id"] for l in open(args.test_first)}
    if tr_vid & te_vid and not args.debug:
        raise SystemExit("train and test share videos")
    res = {"name": args.name, "debug": args.debug, "n_train": tr.n, "n_test": te.n, "top_n": N,
           "inputs": {k: getattr(args, k) for k in ("train_first", "train_rerank", "test_first", "test_rerank")}}

    # ---- fixed-depth reference -------------------------------------------------------------------------
    fixed_te = {k: {m: pct(te.acc(te.top_after(k), m)) for m in IOUS} for k in range(N + 1)}
    fixed_tr = {k: {m: pct(tr.acc(tr.top_after(k), m)) for m in IOUS} for k in range(N + 1)}
    res["fixed_depth"] = {"test": fixed_te, "train": fixed_tr}
    print("fixed depth  k: test r1@0.5 / r1@0.7   (train)")
    for k in (0, 2, 3, 5, 8, 10, 15, 20):
        print(f"  {k:>2}: {fixed_te[k][0.5]:5.2f} / {fixed_te[k][0.7]:5.2f}   ({fixed_tr[k][0.5]:5.2f} / {fixed_tr[k][0.7]:5.2f})")
    # oracle: stop at the first depth where the rank-1 moment is correct at IoU 0.5 (lower bound on calls)
    res["policies"] = {}

    # ---- gate: skip the reranker when the first stage is already confident ---------------------------------
    y0 = tr.acc(tr.top_after(0), 0.5).astype(float)
    gate = Calibrator().fit(tr.fs_features(), y0)
    p_tr, p_te = gate.predict(tr.fs_features()), gate.predict(te.fs_features())
    res["gate_first_stage_auroc_test"] = auroc(p_te, te.acc(te.top_after(0), 0.5).astype(float))
    grid = np.unique(np.quantile(p_tr, np.linspace(0, 1, 201)))
    grid = np.concatenate([grid, [np.inf]])
    for full in (N, 10):
        res["policies"][f"gate_full{full}"] = evaluate_policy(
            f"gate -> depth {full}", tr, te,
            lambda t, p=p_tr, f=full: np.where(p >= t, 0, f), lambda t, p=p_te, f=full: np.where(p >= t, 0, f), grid, fixed_te)

    # ---- early exit on the raw reranker score ----------------------------------------------------------
    run_tr, run_te = np.maximum.accumulate(tr.r, 1), np.maximum.accumulate(te.r, 1)
    grid = np.concatenate([np.unique(np.quantile(tr.r, np.linspace(0, 1, 201))), [np.inf]])
    for min_k in (1, 3):
        res["policies"][f"early_exit_min{min_k}"] = evaluate_policy(
            f"early exit on reranker score (min depth {min_k})", tr, te,
            lambda t, mk=min_k: depths_early_exit(tr, lambda k: run_tr[:, k - 1], t, mk),
            lambda t, mk=min_k: depths_early_exit(te, lambda k: run_te[:, k - 1], t, mk), grid, fixed_te)

    # ---- learned stop: P(current best is the answer the full-depth cascade would give or better) ------------
    # Target at depth k: scoring the remaining candidates would NOT improve rank-1 correctness at IoU 0.5.
    final_tr = tr.acc(tr.top_after(N), 0.5)
    Xs, ys = [], []
    for k in range(1, N):
        cur = tr.acc(tr.top_after(k), 0.5)
        Xs.append(tr.state_features(k)); ys.append((cur | ~final_tr).astype(float))
    stopper = Calibrator().fit(np.concatenate(Xs), np.concatenate(ys))
    s_tr = {k: stopper.predict(tr.state_features(k)) for k in range(1, N)}
    s_te = {k: stopper.predict(te.state_features(k)) for k in range(1, N)}
    grid = np.concatenate([np.unique(np.quantile(np.concatenate(list(s_tr.values())), np.linspace(0, 1, 201))), [np.inf]])
    res["policies"]["learned_stop_no_gain"] = evaluate_policy(
        "learned stop (no further gain expected)", tr, te,
        lambda t: depths_early_exit(tr, lambda k: s_tr[k], t), lambda t: depths_early_exit(te, lambda k: s_te[k], t), grid, fixed_te)

    # Same idea with the first-stage gate in front: confident queries cost zero calls.
    gate_thr = {b: pick_threshold(lambda t: np.where(p_tr >= t, 0, N), np.unique(np.quantile(p_tr, np.linspace(0, 1, 201))), 18) for b in (0,)}[0]
    if gate_thr is not None:
        gt = gate_thr[0]
        res["policies"]["gate_then_learned_stop"] = evaluate_policy(
            "gate (skip top 10% most confident) then learned stop", tr, te,
            lambda t: np.where(p_tr >= gt, 0, depths_early_exit(tr, lambda k: s_tr[k], t)),
            lambda t: np.where(p_te >= gt, 0, depths_early_exit(te, lambda k: s_te[k], t)), grid, fixed_te)

    # ---- E6: calibrated confidence for the full-depth answer, with abstention ---------------------------
    folds = video_folds(tr, args.train_first)
    fit, val = folds < 4, folds == 4
    Xtr, Xte = tr.state_features(N), te.state_features(N)
    res["calibration_full_depth"] = {}
    print("\n[E6] confidence of the full-depth cascade answer (fit on train videos, frozen on test)")
    for m in IOUS:
        ytr, yte = tr.acc(tr.top_after(N), m).astype(float), te.acc(te.top_after(N), m).astype(float)
        out = {"base_rate": {"train": float(ytr.mean()), "test": float(yte.mean())},
               "raw_reranker_score_test": reliability(Xte[:, 0], yte),
               "raw_first_stage_score_test": reliability(te.f[:, 0], yte)}
        for nm, iso in (("logistic", False), ("logistic+isotonic", True)):
            cal = Calibrator(isotonic=iso).fit(Xtr[fit], ytr[fit])
            pv, pt = cal.predict(Xtr[val]), cal.predict(Xte)
            e = {"val": {"ece": ece(pv, ytr[val]), "brier": brier(pv, ytr[val]), **reliability(pv, ytr[val])},
                 "test": {"ece": ece(pt, yte), "brier": brier(pt, yte), **reliability(pt, yte)}, "operating_points": {}}
            for target in (0.5, 0.4, 0.3, 0.2):
                thr, cov_v = threshold_for_risk(pv, ytr[val], target)
                ans = pt >= thr
                e["operating_points"][f"risk<={target}"] = {
                    "threshold": thr, "val_coverage": cov_v, "test_coverage": float(ans.mean()),
                    "test_risk": float(1 - yte[ans].mean()) if ans.any() else None}
            out[nm] = e
        res["calibration_full_depth"][str(m)] = out
        t, u = out["logistic"]["test"], out["raw_reranker_score_test"]
        print(f'  IoU {m}: base rate {out["base_rate"]["test"]:.3f} | raw reranker score AUROC {u["auroc"]:.3f} AURC {u["aurc"]:.3f} | '
              f'calibrated AUROC {t["auroc"]:.3f} AURC {t["aurc"]:.3f} ECE {t["ece"]:.3f} Brier {t["brier"]:.3f} '
              f'acc@cov20 {t["acc@cov20"]:.3f} acc@cov50 {t["acc@cov50"]:.3f}')
        for k, v in out["logistic"]["operating_points"].items():
            print(f"    {k}: val coverage {v['val_coverage']:.3f} -> test coverage {v['test_coverage']:.3f}, test risk {v['test_risk']}")

    run_dir = Path(args.experiments_root) / f'e5e6-policy-{args.name}{"-debug" if args.debug else ""}-{time.strftime("%Y%m%d-%H%M%S")}'
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"\nwrote {run_dir}/metrics.json")


if __name__ == "__main__":
    main()
