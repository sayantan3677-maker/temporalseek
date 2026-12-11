"""Accuracy vs reranker calls for fixed rerank depths, computed offline from saved predictions.

Usage: python scripts/analyze_rerank_depth.py <first-stage predictions jsonl> <reranked predictions jsonl>
Both files must list the same top-20 moments per query (first-stage order / reranker scores).
Depth k means: rescore only the first k first-stage moments, keep the rest in first-stage order.
No fitting is involved, so this is a valid test-set curve (the non-adaptive reference for E5).
"""
from __future__ import annotations

import json
import sys

import numpy as np


def tiou(s1, e1, s2, e2):
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    return inter / union if union > 0 else 0.0


def main():
    first = [json.loads(l) for l in open(sys.argv[1])]
    rer = {r["qid"]: r for r in map(json.loads, open(sys.argv[2]))}
    depths = [0, 1, 2, 3, 5, 8, 10, 15, 20]
    hits = {k: {0.5: [], 0.7: []} for k in depths}
    for q in first:
        rs = {(v, round(s, 2), round(e, 2)): sc for v, s, e, sc in rer[q["qid"]]["pred"]}
        cand = q["pred"][:20]
        if any((v, round(s, 2), round(e, 2)) not in rs for v, s, e, _ in cand):
            raise SystemExit(f"candidate mismatch for {q['qid']}")
        gs, ge = q["gt"]
        for k in depths:
            head = sorted(cand[:k], key=lambda m: -rs[(m[0], round(m[1], 2), round(m[2], 2))])
            top = (head + cand[k:])[0]
            iou = tiou(top[1], top[2], gs, ge) if top[0] == q["video_id"] else 0.0
            for thr in (0.5, 0.7):
                hits[k][thr].append(iou >= thr)
    print("| Rerank depth (calls per query) | VCMR 0.5 r1 | VCMR 0.7 r1 |\n|---|---|---|")
    for k in depths:
        print(f"| {k} | {100 * np.mean(hits[k][0.5]):.2f} | {100 * np.mean(hits[k][0.7]):.2f} |")


if __name__ == "__main__":
    main()
