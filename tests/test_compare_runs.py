"""Paired comparison of two runs: hits are matched by query id, not by line."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_runs import compare  # noqa: E402


def write(path, ranks):
    """ranks: query id -> (rank at IoU 0.5, first video)"""
    path.write_text("".join(json.dumps({"qid": q, "video_id": "v", "rank_iou0.5": r, "rank_iou0.7": 0, "pred": [[v, 0, 10, 1.0]]}) + "\n"
                            for q, (r, v) in ranks.items()))
    return path


def test_paired_by_query_id(tmp_path):
    a = write(tmp_path / "a.jsonl", {"1": (1, "v"), "2": (0, "x"), "3": (7, "x"), "4": (1, "v")})
    b = write(tmp_path / "b.jsonl", {"4": (0, "x"), "3": (1, "v"), "2": (1, "v"), "1": (1, "v")})  # other line order
    r = {x["metric"]: x for x in compare(a, b)}["VCMR 0.5 r1"]
    assert (r["a"], r["b"], r["diff"], r["gained"], r["lost"]) == (50, 75, 25, 2, 1)
    assert r["ci95"][0] <= 25 <= r["ci95"][1]
    r = {x["metric"]: x for x in compare(a, b)}["VCMR 0.5 r10"]
    assert (r["a"], r["b"], r["gained"], r["lost"]) == (75, 75, 1, 1)  # rank 0 means no hit


def test_different_queries_are_refused(tmp_path):
    a, b = write(tmp_path / "a.jsonl", {"1": (1, "v")}), write(tmp_path / "b.jsonl", {"2": (1, "v")})
    with pytest.raises(SystemExit):
        compare(a, b)
