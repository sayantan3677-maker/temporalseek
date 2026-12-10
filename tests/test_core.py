import shutil
import subprocess

import numpy as np
import pytest

from temporalseek.evaluation.metrics import first_hit_rank, moment_metrics, recall_table
from temporalseek.ingestion.windows import make_windows, multiscale_windows
from temporalseek.retrieval.fusion import weighted_rrf
from temporalseek.retrieval.search import Moment, temporal_nms, tiou


def test_tiou():
    assert tiou(0, 10, 0, 10) == 1.0
    assert tiou(0, 10, 5, 15) == pytest.approx(5 / 15)
    assert tiou(0, 5, 5, 10) == 0.0
    assert tiou(0, 5, 20, 30) == 0.0


def test_windows_cover_video_and_stay_in_bounds():
    for dur in (3.0, 10.0, 28.0, 32.39, 61.7):
        w = make_windows(dur, 10, 5)
        assert w[0][0] == 0.0 and w[-1][1] == pytest.approx(dur, abs=1e-3)
        assert all(0 <= s < e <= dur + 1e-3 for s, e in w)
        # consecutive windows overlap or touch: no uncovered gap
        assert all(b[0] <= a[1] for a, b in zip(w, w[1:]))
    assert make_windows(3.0, 10, 5) == [(0.0, 3.0)]
    assert make_windows(0, 10, 5) == []


def test_multiscale_dedupes_short_video():
    assert multiscale_windows(4.0, [5, 10, 20]) == [(0.0, 4.0)]


def test_nms_is_per_video_and_keeps_best():
    c = [(0, 0, 10, .9), (0, 2, 12, .8), (1, 0, 10, .7), (0, 20, 30, .6)]
    assert temporal_nms(c, 0.5, 10) == [c[0], c[2], c[3]]
    assert temporal_nms(c, 0.5, 2) == [c[0], c[2]]


def test_rrf_formula_and_absent_candidates():
    out = dict(weighted_rrf({"a": ["x", "y"], "b": ["y"]}, {"a": 1.0, "b": 2.0}))
    assert out["x"] == pytest.approx(1 / 61)
    assert out["y"] == pytest.approx(1 / 62 + 2 / 61)
    assert weighted_rrf({"a": ["x", "y"], "b": ["y"]})[0][0] == "y"


def test_metrics_require_video_and_iou():
    preds = [Moment("v2", 0, 10, .9), Moment("v1", 0, 10, .8), Moment("v1", 4, 11, .7)]
    assert first_hit_rank(preds, "v1", 5, 10, 0.5) == 2      # wrong video at rank 1 is not a hit
    assert first_hit_rank(preds, "v1", 5, 10, 0.7) == 3
    assert first_hit_rank(preds, "v3", 5, 10, 0.5) == 0
    m, ranks = moment_metrics([preds, []], [("v1", 5, 10), ("v1", 5, 10)])
    assert m["0.5"]["r1"] == 0.0 and m["0.5"]["r5"] == 50.0
    assert recall_table(np.array([1, 0, 7, 100]))== {"r1": 25.0, "r5": 25.0, "r10": 50.0, "r100": 75.0}


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_decode_timestamps_and_probe(tmp_path):
    from temporalseek.ingestion.decode import sample_frames
    from temporalseek.ingestion.probe import probe

    p = tmp_path / "t.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=7.5:size=320x240:rate=24",
                    "-pix_fmt", "yuv420p", str(p)], check=True)
    meta = probe(p)
    assert meta["duration_s"] == pytest.approx(7.5, abs=0.1) and not meta["vfr_suspect"]
    pts, frames = sample_frames(p, fps=1.0, max_side=160)
    assert len(pts) == len(frames) == 7                      # targets 0.5, 1.5, ..., 6.5
    assert all(abs(t - (i + 0.5)) < 1 / 24 + 1e-6 for i, t in enumerate(pts))
    assert max(frames[0].size) == 160


def test_window_index_end_to_end_no_annotation_leak(tmp_path):
    """Synthetic store: the query vector equals one video's late frames; the right moment must win,
    and the index manifest must carry media-derived fields only."""
    pytest.importorskip("faiss")
    from temporalseek.indexing.store import EmbeddingStore, consolidate, write_shard
    from temporalseek.retrieval.search import WindowIndex

    rng = np.random.default_rng(0)
    target = rng.normal(size=16).astype(np.float32); target /= np.linalg.norm(target)
    for vid in ("a", "b", "c"):
        pts = np.arange(30, dtype=np.float32) + 0.5
        emb = rng.normal(size=(30, 16)).astype(np.float32)
        if vid == "b":
            emb[20:30] = target + 0.05 * rng.normal(size=(10, 16))
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        write_shard(tmp_path, vid, emb, pts, pts, {"video_id": vid, "media_uri": f"{vid}.mp4", "duration_s": 30.0})
    consolidate(tmp_path, ["a", "b", "c"], {"granularity": "frame"})
    store = EmbeddingStore.load(tmp_path)
    forbidden = {"caption", "fig_desc", "cog_desc", "time", "desc_id", "query"}
    assert not forbidden & set().union(*(r.keys() for r in store.videos))

    widx = WindowIndex.from_frames(store, [10], 0.5)
    top = widx.search(target, 100, 10, 0.5)[0][0]
    assert (top.video_id, top.start_s, top.end_s) == ("b", 20.0, 30.0)
    assert int(np.argmax(widx.video_scores(target)[0])) == 1
    assert widx.search_in_video(target, "b")[0].start_s == 20.0
