"""VERIFIED (*-FIG) dataset adapter: https://github.com/hlchen23/VERIFIED

Annotation line: {"video", "time": [s, e], "desc_id", "duration", "cog_desc", "fig_desc", "fig_desc_score"}
The corpus for a split is the set of videos referenced by that split's annotation file.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

_FILES = {
    "charades-fig": {"train": "charades-fig/charades_fig_train.jsonl", "test": "charades-fig/charades_fig_test.jsonl"},
    "didemo-fig": {"train": "didemo-fig/didemo_fig_train.jsonl", "val": "didemo-fig/didemo_fig_val.jsonl",
                   "test": "didemo-fig/didemo_fig_test.jsonl"},
    "activitynet-fig": {"train": "activitynet-fig/activitynet_fig_train.jsonl",
                        "val_1": "activitynet-fig/activitynet_fig_val_1.jsonl",
                        "val_2": "activitynet-fig/activitynet_fig_val_2.jsonl"},
}


@dataclass(frozen=True)
class Query:
    qid: str
    text: str
    video_id: str
    start_s: float
    end_s: float
    duration_s: float


def load_queries(anno_root: str | Path, name: str, split: str, query_field: str = "fig_desc"
                 ) -> list[Query]:
    path = Path(anno_root) / _FILES[name][split]
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            out.append(Query(f'{r["desc_id"]}#{i}', r[query_field].strip(), r["video"],
                             float(r["time"][0]), float(r["time"][1]), float(r["duration"])))
    return out


def select_fold(queries: list[Query], dataset_cfg: dict) -> list[Query]:
    """Optional `dataset.fold: {n_videos, seed, index}`: a fixed, video-disjoint sub-corpus of the split.

    Videos are the sorted unique ids, permuted with `seed`; fold `index` takes the next `n_videos` of that
    permutation. Queries are kept only when their target video is in the fold, so corpus and queries stay
    consistent. Used to build test-sized corpora from train videos for fitting routing and calibration."""
    fold = dataset_cfg.get("fold")
    if not fold:
        return queries
    import numpy as np
    vids = corpus_video_ids(queries)
    perm = np.random.default_rng(int(fold.get("seed", 0))).permutation(len(vids))
    n, i = int(fold["n_videos"]), int(fold.get("index", 0))
    keep = {vids[j] for j in perm[i * n:(i + 1) * n]}
    if len(keep) < n:
        raise ValueError(f"fold {i} needs {n} videos, split has only {len(vids)}")
    return [q for q in queries if q.video_id in keep]


def corpus_video_ids(queries: list[Query]) -> list[str]:
    """Sorted unique video ids: the official candidate pool for the split."""
    return sorted({q.video_id for q in queries})


def resolve_videos(video_ids: list[str], video_root: str | Path, pattern: str = "{id}.mp4"
                   ) -> tuple[dict[str, Path], list[str]]:
    """Map ids to media files. Returns (found, missing) so coverage is always reported."""
    root = Path(video_root)
    found, missing = {}, []
    for v in video_ids:
        p = root / pattern.format(id=v)
        if p.exists() and p.stat().st_size > 0:
            found[v] = p
        else:
            missing.append(v)
    return found, missing
