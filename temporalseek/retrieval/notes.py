"""Per-video notes written once by a hosted vision model, and a text-only listwise ranking over them.

The notes are query-independent (generated from frames only), so they are reusable evidence:
one call per video, cached. The idea follows RELAY (arXiv 2611.29877); prompts are our own.
"""
from __future__ import annotations

import json

from temporalseek.ingestion.frame_cache import frames
from temporalseek.models.hosted import HostedClient, image_part, text_part

NOTES_PROMPT = (
    "The frames above were sampled from one video; the time of each frame in seconds is written before it.\n"
    "Write notes for a reader who cannot see the video and must later decide whether a one-sentence description "
    "matches this video, and at what time. Write only what is visible; do not guess.\n"
    "- place: the room or setting, furniture, colours, lighting, what is in the background.\n"
    "- people: each person's apparent gender, clothing with colours and patterns, hair, accessories.\n"
    "- objects: every item a person touches or that stands out, with colour and material.\n"
    "- camera: viewpoint, what the camera focuses on, and any change of focus.\n"
    "- timeline: every event in order with start and end seconds: who does what, with which object, where and in which "
    "direction. Include small actions (looking, smiling, laughing, drinking, picking up, putting down, opening, closing, "
    "sitting down, standing up, walking in or out).")
NOTES_SCHEMA = {"type": "json_schema", "json_schema": {"name": "notes", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["place", "people", "objects", "camera", "timeline"],
    "properties": {"place": {"type": "string"}, "people": {"type": "string"}, "objects": {"type": "string"},
                   "camera": {"type": "string"},
                   "timeline": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                           "required": ["start", "end", "event"],
                                                           "properties": {"start": {"type": "number"}, "end": {"type": "number"},
                                                                          "event": {"type": "string"}}}}}}}}

RANK_PROMPT = (
    'Description of a moment: "{query}"\n\n'
    "Below are notes on {n} candidate videos. Exactly one video is expected to contain the described moment. "
    "Rank the candidates from most to least likely to contain it.\n"
    "Check the action and its direction, the objects with their colours, the person's appearance and clothing, the place, "
    "and the camera focus. A detail that the notes contradict counts strongly against a video; a detail the notes simply "
    "do not mention counts only weakly against it.\n\n{notes}\n\n"
    'Answer in JSON: {{"ranking": [candidate numbers, best first, each number once]}}.')
RANK_SCHEMA = {"type": "json_schema", "json_schema": {"name": "ranking", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["ranking"],
    "properties": {"ranking": {"type": "array", "items": {"type": "integer"}}}}}}


def video_notes(client: HostedClient, model: str, video_id: str, fps: float, max_side: int, cache_root: str,
                max_frames: int = 64) -> dict | None:
    fr = frames(cache_root, video_id, fps, max_side)
    if len(fr) > max_frames:  # uniform subsample, keeping true timestamps
        step = len(fr) / max_frames
        fr = [fr[int(i * step)] for i in range(max_frames)]
    content = []
    for t, p in fr:
        content += [text_part(f"{t:.1f}s"), image_part(p)]
    content.append(text_part(NOTES_PROMPT))
    out = client.chat(model, content, temperature=0, max_completion_tokens=1500, reasoning_effort="none", response_format=NOTES_SCHEMA)
    try:
        return json.loads(out["text"])
    except json.JSONDecodeError:
        return None


def notes_text(n: dict | None) -> str:
    if not n:
        return "(no notes available)"
    tl = "\n".join(f'  {e["start"]:.0f}-{e["end"]:.0f}s: {e["event"]}' for e in n.get("timeline", []))
    return f'place: {n["place"]}\npeople: {n["people"]}\nobjects: {n["objects"]}\ncamera: {n["camera"]}\ntimeline:\n{tl}'


def rank_by_notes(client: HostedClient, model: str, query: str, notes: list[dict | None], reasoning: str = "none") -> list[int]:
    """Order of candidate indices (0-based), best first. Candidates the model omits keep their input order at the end."""
    body = "\n\n".join(f"[Candidate {i + 1}]\n{notes_text(n)}" for i, n in enumerate(notes))
    out = client.chat(model, RANK_PROMPT.format(query=query, n=len(notes), notes=body), temperature=0,
                      max_completion_tokens=200 if reasoning == "none" else 4000, reasoning_effort=reasoning, response_format=RANK_SCHEMA)
    try:
        r = [int(x) - 1 for x in json.loads(out["text"])["ranking"]]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        r = []
    order = list(dict.fromkeys(i for i in r if 0 <= i < len(notes)))
    return order + [i for i in range(len(notes)) if i not in order]
