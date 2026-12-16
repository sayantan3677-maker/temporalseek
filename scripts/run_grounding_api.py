"""E4 with a hosted model: temporal grounding from timestamped frames sent to a chat endpoint.

Usage:
  python scripts/run_grounding_api.py <config.yaml> --model NAME [--fps 2] [--max-side 448]
        [--rerank-preds jsonl] [--top-videos V] [--max-queries N] [--tag NAME]
Same tasks, metrics and output files as scripts/run_grounding.py, so results are directly comparable.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from temporalseek.config import load_config  # noqa: E402
from temporalseek.evaluation.metrics import bootstrap_ci, moment_metrics  # noqa: E402
from temporalseek.evaluation.verified import load_queries, select_fold  # noqa: E402
from temporalseek.ingestion.frame_cache import ensure_frames, frames  # noqa: E402
from temporalseek.models.hosted import HostedClient, image_part, text_part  # noqa: E402
from temporalseek.models.qwen3vl_grounder import parse_span  # noqa: E402
from temporalseek.retrieval.search import Moment, tiou  # noqa: E402

CACHE = "/root/cache/frames"
PROMPT = ('The frames above were sampled from one video; the time of each frame in seconds is written before it. '
          'Find the moment in the video that matches this description: "{query}"\n'
          'Answer with the start and end time in seconds, in JSON: {{"start": <seconds>, "end": <seconds>}}.')

SPAN_SCHEMA = {"type": "json_schema", "json_schema": {"name": "span", "strict": True, "schema": {
    "type": "object", "properties": {"start": {"type": "number"}, "end": {"type": "number"}},
    "required": ["start", "end"], "additionalProperties": False}}}

VERIFY_PROMPT = ('The frames above were sampled from one video; the time of each frame in seconds is written before it. '
                 'Description of a moment: "{query}"\n'
                 'First decide whether this video contains that moment. Answer "no" only if the frames show that the description '
                 'does not fit this video (a different action, object, person, clothing, place or camera focus). '
                 'Then give the start and end time in seconds of the best matching moment in this video.\n'
                 'Answer in JSON: {{"present": "yes" or "no", "start": <seconds>, "end": <seconds>}}.')
VERIFY_SCHEMA = {"type": "json_schema", "json_schema": {"name": "verified_span", "strict": True, "schema": {
    "type": "object", "properties": {"present": {"type": "string", "enum": ["yes", "no"]}, "start": {"type": "number"}, "end": {"type": "number"}},
    "required": ["present", "start", "end"], "additionalProperties": False}}}


def p_yes(out: dict) -> float | None:
    """P(yes) / (P(yes) + P(no)) at the first yes/no token of the answer, from the returned log-probabilities."""
    import math
    lp = (out.get("logprobs") or {}).get("content") or []
    for tok in lp:
        if tok["token"].strip().strip('"').lower() in ("yes", "no"):
            d = {}
            for alt in tok.get("top_logprobs") or [tok]:
                k = alt["token"].strip().strip('"').lower()
                if k in ("yes", "no"):
                    d[k] = max(d.get(k, -1e9), alt["logprob"])
            y, n = math.exp(d.get("yes", -30.0)), math.exp(d.get("no", -30.0))
            return y / (y + n)
    t = out["text"].lower()
    return 1.0 if '"yes"' in t else 0.0 if '"no"' in t else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--model", required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--rerank-preds", default=None)
    ap.add_argument("--top-videos", type=int, default=1)
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--verify", action="store_true", help="also ask whether the video contains the moment; keep P(yes)")
    ap.add_argument("--free-text", action="store_true", help="do not force the JSON schema")
    ap.add_argument("--reasoning", default="none")
    ap.add_argument("--rpm", type=int, default=110)
    ap.add_argument("--concurrency", type=int, default=14)
    ap.add_argument("--max-tokens", type=int, default=40)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds = cfg["dataset"]
    queries = select_fold(load_queries(cfg["paths"]["anno_root"], ds["name"], ds["split"], ds.get("query_field", "fig_desc")), ds)
    if args.max_queries:
        queries = queries[:args.max_queries]

    rer = None
    if args.rerank_preds:
        by_qid = {r["qid"]: r for r in map(json.loads, open(args.rerank_preds))}
        rer = [[Moment(v, s, e, sc) for v, s, e, sc in by_qid[q.qid]["pred"]] for q in queries]
    tasks = []
    for qi, q in enumerate(queries):
        vids = [q.video_id]
        if rer is not None:
            vids += list(dict.fromkeys(m.video_id for m in rer[qi]))[:args.top_videos]
        tasks += [(qi, v) for v in dict.fromkeys(vids)]
    ensure_frames(cfg["paths"]["video_root"], [v for _, v in tasks], args.fps, args.max_side, CACHE)
    print(f"{len(queries)} queries, {len(tasks)} calls ({len(tasks) / len(queries):.2f} per query)", flush=True)

    name = f'{cfg["run_name"]}-{"verify" if args.verify else "api"}-{args.model.replace(":", "_")}' + (f"-{args.tag}" if args.tag else "")
    client = HostedClient(tag=name, rpm=args.rpm, concurrency=args.concurrency)
    extra = {} if args.free_text else {"response_format": SPAN_SCHEMA}
    if args.verify:
        extra = {"response_format": VERIFY_SCHEMA, "logprobs": True, "top_logprobs": 5}
    prompt = VERIFY_PROMPT if args.verify else PROMPT

    def ground(task):
        qi, v = task
        content = []
        for t, p in frames(CACHE, v, args.fps, args.max_side):
            content += [text_part(f"{t:.1f}s"), image_part(p)]
        content.append(text_part(prompt.format(query=queries[qi].text)))
        try:
            return client.chat(args.model, content, temperature=0, max_completion_tokens=args.max_tokens, reasoning_effort=args.reasoning, **extra)
        except RuntimeError as e:  # the provider refuses the frames of some videos; count the call as unanswered
            if "media rejected" not in str(e):
                raise
            with open("/root/logs/media_rejected.log", "a") as f:
                f.write(f"{name}\t{queries[qi].qid}\t{v}\t{str(e)[:160]}\n")
            return {"text": "", "usage": {"prompt_tokens": 0}, "failed": True}

    t0 = time.time()
    outs = client.map(ground, tasks, desc="ground")
    wall = time.time() - t0
    spans = {k: parse_span(o["text"]) for k, o in zip(tasks, outs)}
    raw = {k: o["text"] for k, o in zip(tasks, outs)}
    pyes = {k: (None if o.get("failed") else p_yes(o)) for k, o in zip(tasks, outs)} if args.verify else {}
    ptok = np.array([o["usage"]["prompt_tokens"] for o in outs])

    ious = np.array([tiou(*spans[(qi, q.video_id)], q.start_s, q.end_s) if spans[(qi, q.video_id)] else 0.0 for qi, q in enumerate(queries)])
    res = {"run_name": name, "grounder": {"hosted_model": args.model}, "fps": args.fps, "max_side": args.max_side,
           "n_queries": len(queries), "debug_subset": bool(args.max_queries), "split": ds["split"], "fold": ds.get("fold"),
           "calls_per_query": len(tasks) / len(queries), "prompt_tokens_per_call": float(ptok.mean()),
           "wall_s_per_query": wall / len(queries), "api": client.summary(),
           "unparseable_frac": float(np.mean([s is None for s in spans.values()])),
           "SVMR_grounder": {"r1@0.5": float(100 * (ious >= 0.5).mean()), "r1@0.7": float(100 * (ious >= 0.7).mean()),
                             "mIoU": float(100 * ious.mean()),
                             "r1@0.5_ci95": list(bootstrap_ci(ious >= 0.5)), "r1@0.7_ci95": list(bootstrap_ci(ious >= 0.7))}}
    print(f'[SVMR {args.model}] r1@0.5 {res["SVMR_grounder"]["r1@0.5"]:.2f} r1@0.7 {res["SVMR_grounder"]["r1@0.7"]:.2f} '
          f'mIoU {res["SVMR_grounder"]["mIoU"]:.2f} | unparseable {res["unparseable_frac"]:.3f} | {res["api"]} | tok/call {ptok.mean():.0f}')

    grounded = None
    if rer is not None:
        gts = [(q.video_id, q.start_s, q.end_s) for q in queries]
        grounded = []
        for qi, p in enumerate(rer):
            top_vids = list(dict.fromkeys(m.video_id for m in p))[:args.top_videos]
            out, done = [], set()
            for m in p:
                if m.video_id in top_vids and m.video_id not in done:
                    done.add(m.video_id)
                    s = spans.get((qi, m.video_id))
                    if s:
                        out.append(Moment(m.video_id, s[0], s[1], m.score))
                out.append(m)
            grounded.append(out)
        res["VCMR_reranked"], _ = moment_metrics(rer, gts)
        res["VCMR_grounded"], _ = moment_metrics(grounded, gts)
        res["top_videos"] = args.top_videos
        res["top1_video_correct"] = float(100 * np.mean([p[0].video_id == q.video_id for p, q in zip(rer, queries)]))
        for nm, t in (("reranked windows", res["VCMR_reranked"]), ("+ grounder", res["VCMR_grounded"])):
            print(f"[{nm}] VCMR 0.5: " + " ".join(f"{t['0.5'][f'r{k}']:.2f}" for k in (1, 5, 10)) + " | 0.7: " + " ".join(f"{t['0.7'][f'r{k}']:.2f}" for k in (1, 5, 10)))

    run_dir = Path(cfg["paths"]["experiments_root"]) / f'{name}-{time.strftime("%Y%m%d-%H%M%S")}'
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg["_config_path"], run_dir / "config.yaml")
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    per_q = [dict() for _ in queries]
    for (qi, v), s in spans.items():
        per_q[qi][v] = {"span": s, "raw": raw[(qi, v)]}
        if args.verify:
            per_q[qi][v]["p_yes"] = pyes[(qi, v)]
    with open(run_dir / "predictions-grounding.jsonl", "w") as f:
        for qi, q in enumerate(queries):
            rec = {"qid": q.qid, "video_id": q.video_id, "gt": [q.start_s, q.end_s], "spans": per_q[qi]}
            if grounded is not None:
                rec["pred"] = [[m.video_id, m.start_s, m.end_s, round(m.score, 5)] for m in grounded[qi][:20]]
            f.write(json.dumps(rec) + "\n")
    print(f"wrote {run_dir}/metrics.json")


if __name__ == "__main__":
    main()
