"""Search service: text query in, ranked moments with timestamps, confidence and a playable reference out.

No GPU at query time: the query is embedded on CPU, candidate videos come from the stored window index, and a
hosted vision-language model verifies the candidates and grounds the moment.

Run:  TS_CONFIG=configs/e1_charades_fig_qwen3vl_8b.yaml TS_ARTIFACTS=<dir with chooser.joblib [final.joblib]> \
      uvicorn temporalseek.api.app:app --host 127.0.0.1 --port 8000
Environment: TS_MODEL (hosted model, default qwen3.8-27b), TS_TOP_VIDEOS (default 10), TS_ACCEPT (confidence threshold).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from run_grounding_api import PROMPT, SPAN_SCHEMA, VERIFY_PROMPT, VERIFY_SCHEMA, p_yes  # noqa: E402

from temporalseek.config import index_dir, load_config  # noqa: E402
from temporalseek.indexing.store import EmbeddingStore  # noqa: E402
from temporalseek.ingestion.frame_cache import ensure_frames, frames  # noqa: E402
from temporalseek.models import build_encoder  # noqa: E402
from temporalseek.models.hosted import HostedClient, image_part, text_part  # noqa: E402
from temporalseek.models.qwen3vl_grounder import parse_span  # noqa: E402
from temporalseek.retrieval.search import WindowIndex  # noqa: E402

CACHE = "/root/cache/frames"
app = FastAPI(title="TemporalSeek", version="0.1")
S: dict = {}


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    max_results: int = Field(default=3, ge=1, le=10)


@app.on_event("startup")
def startup():
    cfg = load_config(os.environ.get("TS_CONFIG", str(ROOT / "configs/e1_charades_fig_qwen3vl_8b.yaml")))
    store = EmbeddingStore.load(index_dir(cfg))
    art = Path(os.environ["TS_ARTIFACTS"])
    final = joblib.load(art / "final.joblib") if (art / "final.joblib").exists() else {}
    S.update(cfg=cfg, wi=WindowIndex.from_clips(store), encoder=build_encoder(cfg["model"]),
             dur={r["video_id"]: r["duration_s"] for r in store.videos},
             chooser=joblib.load(art / "chooser.joblib"), final=final,
             index_version=f'{index_dir(cfg).name}', model=os.environ.get("TS_MODEL", "qwen3.8-27b"),
             top=int(os.environ.get("TS_TOP_VIDEOS", "10")),
             accept=float(os.environ.get("TS_ACCEPT", final.get("accept_threshold", 0.4))),
             client=HostedClient(tag="api-service", concurrency=12))


def frame_content(video_id: str, fps: float):
    content = []
    for t, p in frames(CACHE, video_id, fps, 448):
        content += [text_part(f"{t:.1f}s"), image_part(p)]
    return content


@app.get("/health")
def health():
    return {"status": "ok", "index_version": S["index_version"], "videos": len(S["wi"].video_ids), "hosted_model": S["model"]}


@app.get("/media/{name}")
def media(name: str):
    vid = name.removesuffix(".mp4")
    if vid not in S["dur"]:
        raise HTTPException(404, "unknown video")
    return FileResponse(Path(S["cfg"]["paths"]["video_root"]) / f"{vid}.mp4", media_type="video/mp4")


@app.post("/search")
def search(req: SearchRequest):
    t0 = time.time(); cl = S["client"]; spent0, calls0 = cl.spent, cl.calls + cl.cache_hits
    q = S["encoder"].encode_text([req.query])[0]
    t_embed = time.time() - t0
    wi, top = S["wi"], S["top"]
    vs = wi.video_scores(q)[0]
    order = np.argsort(-vs)[:top]
    vids = [wi.video_ids[i] for i in order]
    ensure_frames(S["cfg"]["paths"]["video_root"], vids, 1.0, 448, CACHE)

    def verify(v):
        out = cl.chat(S["model"], frame_content(v, 1.0) + [text_part(VERIFY_PROMPT.format(query=req.query))], temperature=0,
                      max_completion_tokens=60, reasoning_effort="none", response_format=VERIFY_SCHEMA, logprobs=True, top_logprobs=5)
        return p_yes(out), parse_span(out["text"])

    ver = cl.map(verify, vids, desc="verify")
    py = [0.5 if p is None else p for p, _ in ver]
    best = float(vs[order[0]])
    X = np.array([[j, float(vs[i]), best - float(vs[i]), min(3, int(wi.counts[i])), py[j], float(ver[j][0] is None),
                   py[j] - max(py[:j] + py[j + 1:] or [0.0])] for j, i in enumerate(order)])
    pv = S["chooser"]["model"].predict_proba(X)[:, 1]
    rank = np.argsort(-pv, kind="stable")
    t_verify = time.time() - t0 - t_embed

    v0 = vids[rank[0]]
    ensure_frames(S["cfg"]["paths"]["video_root"], [v0], 2.0, 448, CACHE)
    out = cl.chat(S["model"], frame_content(v0, 2.0) + [text_part(PROMPT.format(query=req.query))], temperature=0,
                  max_completion_tokens=3000, reasoning_effort="low", response_format=SPAN_SCHEMA)
    span = parse_span(out["text"])
    m0, m1 = S["final"].get("margin", (2.0, 2.25))
    mv = S["final"].get("margin_verify", 1.5)

    def widen(sp, a, b, v):
        return (round(max(0.0, sp[0] - a), 2), round(min(S["dur"][v], sp[1] + b), 2)) if sp else None

    results = []
    for n, j in enumerate(rank[:req.max_results]):
        v = vids[j]
        sp = widen(span, m0, m1, v) if n == 0 and span else widen(ver[j][1], mv, mv, v)
        if sp is None:  # no grounded span: fall back to the best stored window of that video
            w = wi.search_in_video(q, v, 1)[0]; sp = (round(w.start_s, 2), round(w.end_s, 2))
        conf = float(pv[j])
        if n == 0 and "calibrator" in S["final"]:
            conf = float(S["final"]["calibrator"](X, rank, sp, S["dur"][v]))
        results.append({"rank": n + 1, "video_id": v, "title": v, "start_s": sp[0], "end_s": sp[1], "confidence": round(conf, 3),
                        "status": "match" if conf >= S["accept"] else "low_confidence",
                        "evidence": [{"start_s": sp[0], "end_s": sp[1], "description": req.query,
                                      "verifier_p_yes": round(py[j], 3), "first_stage_rank": int(j) + 1}],
                        "playback_uri": f"/media/{v}.mp4#t={sp[0]},{sp[1]}"})
    status = "match" if results[0]["status"] == "match" else "no_reliable_match"
    return {"query": req.query, "status": status, "results": results, "index_version": S["index_version"],
            "cost": {"hosted_calls": cl.calls + cl.cache_hits - calls0, "usd": round(cl.spent - spent0, 5)},
            "timing_s": {"embed_query_cpu": round(t_embed, 2), "verify": round(t_verify, 2), "total": round(time.time() - t0, 2)},
            "note": "no_reliable_match means the evidence was not strong enough, not that the moment is absent."}
