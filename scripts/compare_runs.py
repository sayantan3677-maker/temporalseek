"""Paired comparison of two evaluation runs on the same queries, from the predictions saved by run_eval.py.

Usage: python scripts/compare_runs.py <run A> <run B> [--variant w10_s5]
A run is a folder in experiments/. Prints A, B and B - A in percentage points with a 95% CI (bootstrap over queries,
drawn for both runs together). Without --variant, every variant that both runs have. If the two indexes do not hold
the same windows, that difference is part of the result. "top-1 video" is the video of the first moment. DiDeMo has
duplicate videos with exactly equal scores; VR r1 in metrics.json counts such a tie as found and is slightly higher.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from temporalseek.evaluation.metrics import bootstrap_ci  # noqa: E402


def read_hits(path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    """Query ids in sorted order, and one 0/1 vector per metric."""
    rows = sorted(map(json.loads, open(path)), key=lambda r: r["qid"])
    hits = {f"VCMR {iou} r{k}": [0 < r[f"rank_iou{iou}"] <= k for r in rows] for iou in ("0.5", "0.7") for k in (1, 5, 10)}
    hits["top-1 video"] = [bool(r["pred"]) and r["pred"][0][0] == r["video_id"] for r in rows]
    return [r["qid"] for r in rows], {m: np.array(h, float) for m, h in hits.items()}


def compare(a: Path, b: Path, n_boot: int = 4000) -> list[dict]:
    qa, A = read_hits(a)
    qb, B = read_hits(b)
    if qa != qb:
        raise SystemExit(f"{a} and {b} do not hold the same queries")
    return [{"metric": m, "a": 100 * A[m].mean(), "b": 100 * B[m].mean(), "diff": 100 * (B[m] - A[m]).mean(),
             "ci95": bootstrap_ci(B[m] - A[m], n_boot), "gained": int((B[m] > A[m]).sum()), "lost": int((B[m] < A[m]).sum())} for m in A]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path)
    ap.add_argument("--variant", default=None)
    args = ap.parse_args()
    names = [{p.name for p in run.glob("predictions-*.jsonl")} for run in (args.run_a, args.run_b)]
    both = sorted(names[0] & names[1])
    if args.variant:
        both = [n for n in both if n == f"predictions-{args.variant}.jsonl"]
    if not both:
        raise SystemExit("no variant with saved predictions in both runs")
    for name in both:
        print(f"{name[len('predictions-'):-len('.jsonl')]}")
        for r in compare(args.run_a / name, args.run_b / name):
            print(f"  {r['metric']:12} {r['a']:6.2f} -> {r['b']:6.2f}   {r['diff']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
                  f"   gained {r['gained']}, lost {r['lost']}")


if __name__ == "__main__":
    main()
