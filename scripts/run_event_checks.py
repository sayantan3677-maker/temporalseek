"""E7: split the query into atomic, ordered checks (planner) and test each check on every candidate video.

Usage: python scripts/run_event_checks.py <config.yaml> --rerank-preds J [--model qwen3.8-27b] [--top-videos 5]
        [--max-queries N] [--fps 2] [--tag NAME]
Step 1 (text call per query): the planner lists up to 6 atomic statements that must all hold for the described moment
        (action and its direction, each object with its attributes, the person's appearance, the place, camera focus),
        in temporal order when the query has several events.
Step 2 (one call per query-video pair): the model answers yes / no / unclear for every statement from the frames;
        P(yes) per statement is read from the token log-probabilities.
Writes predictions-checks.jsonl; scripts/fit_video_choice.py --checks uses it as extra evidence.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from temporalseek.config import load_config  # noqa: E402
from temporalseek.evaluation.verified import load_queries, select_fold  # noqa: E402
from temporalseek.ingestion.frame_cache import ensure_frames, frames  # noqa: E402
from temporalseek.models.hosted import HostedClient, image_part, text_part  # noqa: E402

CACHE = "/root/cache/frames"
PLAN_PROMPT = ('A sentence describes one moment in a video: "{query}"\n'
               "Split it into at most 6 short atomic statements that must ALL be visibly true for a video to contain this moment. "
               "Each statement checks one thing: the action and its direction (e.g. opening vs closing, entering vs leaving), "
               "one object with its colour or material, the person's appearance or clothing, the place, or the camera focus. "
               "Do not add anything that is not in the sentence. If the sentence has several events, keep them in temporal order.\n"
               'Answer in JSON: {{"checks": ["...", "..."]}}.')
PLAN_SCHEMA = {"type": "json_schema", "json_schema": {"name": "plan", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["checks"],
    "properties": {"checks": {"type": "array", "items": {"type": "string"}}}}}}
CHECK_PROMPT = ("The frames above were sampled from one video; the time of each frame in seconds is written before it.\n"
                "For each numbered statement, answer whether it is visibly true somewhere in this video: "
                '"yes", "no" (the frames show otherwise) or "unclear" (cannot be seen).\n{checks}\n'
                'Answer in JSON: {{"answers": ["yes" | "no" | "unclear", one per statement, in order]}}.')
CHECK_SCHEMA = {"type": "json_schema", "json_schema": {"name": "answers", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["answers"],
    "properties": {"answers": {"type": "array", "items": {"type": "string", "enum": ["yes", "no", "unclear"]}}}}}}
WORDS = ("yes", "no", "unclear")


def item_probs(out: dict, n: int) -> list[float | None]:
    """P(yes) for each answer, in order; 'unclear' mass counts as half."""
    ps = []
    for tok in (out.get("logprobs") or {}).get("content") or []:
        if tok["token"].strip().strip('",[] ').lower() in WORDS:
            d = {}
            for alt in tok.get("top_logprobs") or [tok]:
                k = alt["token"].strip().strip('",[] ').lower()
                if k in WORDS:
                    d[k] = max(d.get(k, -1e9), alt["logprob"])
            e = {k: math.exp(d.get(k, -30.0)) for k in WORDS}
            ps.append((e["yes"] + 0.5 * e["unclear"]) / sum(e.values()))
    if len(ps) != n:  # fall back to the decoded answers
        try:
            a = json.loads(out["text"])["answers"]
            ps = [{"yes": 1.0, "no": 0.0}.get(x, 0.5) for x in a]
        except (json.JSONDecodeError, KeyError, TypeError):
            ps = []
    return (ps + [None] * n)[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--rerank-preds", required=True)
    ap.add_argument("--model", default="qwen3.8-27b"); ap.add_argument("--top-videos", type=int, default=5)
    ap.add_argument("--max-queries", type=int, default=None); ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max-side", type=int, default=448); ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config(args.config); ds = cfg["dataset"]
    queries = select_fold(load_queries(cfg["paths"]["anno_root"], ds["name"], ds["split"], ds.get("query_field", "fig_desc")), ds)
    if args.max_queries:
        queries = queries[:args.max_queries]
    R = {r["qid"]: r for r in map(json.loads, open(args.rerank_preds))}
    cands = [list(dict.fromkeys(p[0] for p in R[q.qid]["pred"]))[:args.top_videos] for q in queries]
    ensure_frames(cfg["paths"]["video_root"], [v for c in cands for v in c], args.fps, args.max_side, CACHE)
    name = f'{cfg["run_name"]}-e7-checks-{args.model}'.replace(":", "_") + (f"-{args.tag}" if args.tag else "")
    client = HostedClient(tag=name)

    def plan(q):
        out = client.chat(args.model, PLAN_PROMPT.format(query=q.text), temperature=0, max_completion_tokens=300, reasoning_effort="none", response_format=PLAN_SCHEMA)
        try:
            c = [str(x).strip() for x in json.loads(out["text"])["checks"] if str(x).strip()][:6]
        except (json.JSONDecodeError, KeyError, TypeError):
            c = []
        return c or [q.text]

    plans = client.map(plan, queries, desc="plan")
    print("plans:", client.summary(), "mean checks", np.mean([len(p) for p in plans]), flush=True)
    tasks = [(qi, v) for qi, c in enumerate(cands) for v in c]

    def check(task):
        qi, v = task
        content = []
        for t, p in frames(CACHE, v, args.fps, args.max_side):
            content += [text_part(f"{t:.1f}s"), image_part(p)]
        content.append(text_part(CHECK_PROMPT.format(checks="\n".join(f"{i + 1}. {c}" for i, c in enumerate(plans[qi])))))
        out = client.chat(args.model, content, temperature=0, max_completion_tokens=80, reasoning_effort="none",
                          response_format=CHECK_SCHEMA, logprobs=True, top_logprobs=5)
        return item_probs(out, len(plans[qi]))

    probs = dict(zip(tasks, client.map(check, tasks, desc="check")))
    run = Path(cfg["paths"]["experiments_root"]) / f'{name}-{time.strftime("%Y%m%d-%H%M%S")}'
    run.mkdir(parents=True); shutil.copy(cfg["_config_path"], run / "config.yaml")
    with open(run / "predictions-checks.jsonl", "w") as f:
        for qi, q in enumerate(queries):
            f.write(json.dumps({"qid": q.qid, "video_id": q.video_id, "query": q.text, "checks": plans[qi],
                                "videos": {v: probs[(qi, v)] for v in cands[qi]}}) + "\n")
    res = {"run_name": name, "n_queries": len(queries), "debug_subset": bool(args.max_queries), "top_videos": args.top_videos,
           "mean_checks": float(np.mean([len(p) for p in plans])), "calls": len(tasks) + len(queries), "api": client.summary()}
    (run / "metrics.json").write_text(json.dumps(res, indent=2))
    print(res, "\nwrote", run)


if __name__ == "__main__":
    main()
