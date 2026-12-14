"""Scoring for the rerun of the RELAY recipe (arXiv 2611.29877) with our harness (CPU only).

  accept: python scripts/score_relay.py accept --ranked <predictions-notesrank.jsonl> --verify <predictions-grounding.jsonl> --out <jsonl>
          Verification fallback: check the top 3 videos in order, move the first one that is not rejected to the front
          (keep the original top-1 if all three are rejected).
  score:  python scripts/score_relay.py score --ranked R --ground-top1 G1 --accepted A --ground-accepted G2 --index DIR [--margin 2.0]
          Writes experiments/relay-rerun-<ts>/metrics.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from temporalseek.evaluation.metrics import bootstrap_ci  # noqa: E402
from temporalseek.retrieval.search import tiou  # noqa: E402


def rows(path):
    return [json.loads(l) for l in open(path)]


def order(r):
    return list(dict.fromkeys(m[0] for m in r["pred"]))


def rejected(s: dict | None) -> bool:
    if not s:
        return False
    try:
        return str(json.loads(s["raw"]).get("present", "")).lower().startswith("n")
    except (json.JSONDecodeError, TypeError, AttributeError, KeyError):
        p = s.get("p_yes")
        return p is not None and p < 0.5


def accept(args):
    ver = {r["qid"]: r for r in rows(args.verify)}
    n_moved = n_allrej = 0
    with open(args.out, "w") as f:
        for r in rows(args.ranked):
            vids = order(r)
            spans = ver[r["qid"]]["spans"]
            ok = [v for v in vids[:3] if not rejected(spans.get(v))]
            first = ok[0] if ok else vids[0]
            n_allrej += not ok
            n_moved += first != vids[0]
            rank = {v: i + 1 for i, v in enumerate(vids)}
            rank[first] = 0
            r["pred"] = sorted(r["pred"], key=lambda m: rank[m[0]])
            f.write(json.dumps(r) + "\n")
    print(f"moved {n_moved}, all three rejected {n_allrej}")


def score(args):
    dur = {r["video_id"]: r["duration_s"] for r in rows(Path(args.index) / "videos.jsonl")}
    ranked = rows(args.ranked)

    def vcmr(vid_lists, ground, margin):
        g = {r["qid"]: r["spans"] for r in rows(ground)}
        out = {}
        hit = {0.5: [], 0.7: []}
        for r, vids in zip(ranked, vid_lists):
            s = (g[r["qid"]].get(vids[0]) or {}).get("span")
            iou = 0.0
            if s and vids[0] == r["video_id"]:
                iou = tiou(max(0.0, s[0] - margin), min(dur[vids[0]], s[1] + margin), *r["gt"])
            for t in hit:
                hit[t].append(iou >= t)
        for t, h in hit.items():
            h = np.array(h)
            out[str(t)] = {"r1": float(100 * h.mean()), "r1_ci95": [x for x in bootstrap_ci(h)]}
        return out

    def vr(vid_lists):
        return {f"r{k}": float(100 * np.mean([r["video_id"] in v[:k] for r, v in zip(ranked, vid_lists)])) for k in (1, 3, 5, 10)}

    search = [r["cands"] for r in ranked]
    notes = [[r["cands"][i] for i in r["notes_order"]] for r in ranked]
    fused = [order(r) for r in ranked]
    acc = [order(r) for r in rows(args.accepted)]
    res = {"n_queries": len(ranked), "margin_s": args.margin,
           "VR": {"search_with_query_bank": vr(search), "notes_order": vr(notes), "fused": vr(fused), "fused_plus_verification": vr(acc)},
           "VR_r1_ci95": {"fused": [x for x in bootstrap_ci(np.array([f[0] == r["video_id"] for f, r in zip(fused, ranked)]))],
                          "fused_plus_verification": [x for x in bootstrap_ci(np.array([f[0] == r["video_id"] for f, r in zip(acc, ranked)]))]},
           "VCMR": {"fused_no_margin": vcmr(fused, args.ground_top1, 0.0), "fused_margin": vcmr(fused, args.ground_top1, args.margin),
                    "verification_no_margin": vcmr(acc, args.ground_accepted, 0.0),
                    "verification_margin": vcmr(acc, args.ground_accepted, args.margin)},
           "inputs": vars(args)}
    res["inputs"].pop("fn", None)
    run = Path("experiments") / f'relay-rerun-{time.strftime("%Y%m%d-%H%M%S")}'
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("VR", "VR_r1_ci95", "VCMR")}, indent=1))
    print("wrote", run)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    a = sub.add_parser("accept"); a.add_argument("--ranked", required=True); a.add_argument("--verify", required=True)
    a.add_argument("--out", required=True); a.set_defaults(fn=accept)
    s = sub.add_parser("score"); s.add_argument("--ranked", required=True); s.add_argument("--ground-top1", required=True)
    s.add_argument("--accepted", required=True); s.add_argument("--ground-accepted", required=True)
    s.add_argument("--index", required=True); s.add_argument("--margin", type=float, default=2.0); s.set_defaults(fn=score)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
