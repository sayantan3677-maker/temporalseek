"""Set-up check: DiDeMo text-video retrieval as in the Clipstral paper (arXiv 2611.40240, Tables 4 and 23).

Usage: python scripts/check_clipstral_didemo.py <didemo config.yaml> [--dtype float32] [--sizes 224 336] [--first-s 30] [--out FILE]
One paragraph per video (all its captions joined), 16 evenly spaced frames, one embedding per video, R@1 in both
directions; the paper reports the best of three input transforms per size. The captions are the original DiDeMo ones,
which VERIFIED keeps as `cog_desc`. This measures the model and our loading code, not moment retrieval.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from temporalseek.config import load_config  # noqa: E402
from temporalseek.evaluation.verified import load_queries  # noqa: E402
from temporalseek.models import build_encoder  # noqa: E402

TRANSFORMS = ("keep_ratio", "squash", "center_crop")
# Clipstral, DiDeMo, best of three transforms: size -> (text to video, video to text), Table 23
PAPER = {224: (49.4, 51.8), 336: (50.2, 51.4), 672: (49.4, 51.7), 1036: (48.5, 51.1)}


class Frames(Dataset):
    """16 evenly spaced frames of each video, already in the model's input format."""

    def __init__(self, paths: list[Path], processors: dict, first_s: float | None):
        self.paths, self.processors, self.first_s = paths, processors, first_s

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with av.open(str(self.paths[i])) as c:
            s = c.streams.video[0]
            start, end = s.start_time or 0, self.first_s or float("inf")
            inside = lambda x: x.pts is not None and float((x.pts - start) * s.time_base) < end
            n = sum(inside(p) for p in c.demux(s))  # one packet per frame, counted without decoding
        want, got = np.linspace(0, n - 1, 16).round().astype(int).tolist(), {}
        with av.open(str(self.paths[i])) as c:
            s = c.streams.video[0]
            s.codec_context.thread_type = "AUTO"
            for j, f in enumerate(c.decode(s)):
                if j in want:
                    got[j] = f.to_image()
                if j >= want[-1]:
                    break
        last = max(got)  # a few files decode to fewer frames than they have packets
        imgs = [got.get(j, got[last]) for j in want]
        return i, {k: torch.stack(list(p(imgs)["pixel_values"])) for k, p in self.processors.items()}


def one_thread(_):
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def r1(S: np.ndarray) -> float:
    return 100 * float((S.argmax(1) == np.arange(len(S))).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--sizes", type=int, nargs="+", default=[224]); ap.add_argument("--first-s", type=float, default=None)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None); ap.add_argument("--save-emb", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    cfg["model"]["args"]["dtype"] = args.dtype
    text: dict[str, list[str]] = {}
    for q in load_queries(cfg["paths"]["anno_root"], "didemo-fig", "test", "cog_desc"):
        text.setdefault(q.video_id, []).append(q.text)
    ids = sorted(text)[:args.limit]
    enc = build_encoder(cfg["model"])
    from transformers import AutoImageProcessor
    procs = {(t, s): AutoImageProcessor.from_pretrained(enc.model_id, revision=enc.revision, trust_remote_code=True, size=s, transform=t)
             for s in args.sizes for t in TRANSFORMS}
    T = enc.encode_text([" ".join(text[v]) for v in ids])
    V = {k: np.zeros((len(ids), T.shape[1]), np.float32) for k in procs}
    loader = DataLoader(Frames([Path(cfg["paths"]["video_root"]) / f"{v}.mp4" for v in ids], procs, args.first_s), batch_size=None,
                        num_workers=args.workers, prefetch_factor=2, worker_init_fn=one_thread)
    t0 = time.time()
    with torch.inference_mode():
        for i, clips in loader:
            for k, x in clips.items():
                V[k][i] = enc.model.get_video_features([x.to(enc.device, enc.dtype)]).cpu().numpy()[0]
    res = {"protocol": "DiDeMo paragraph retrieval, 16 evenly spaced frames, R@1", "n_videos": len(ids), "n_captions": sum(len(text[v]) for v in ids),
           "dtype": args.dtype, "first_s": args.first_s, "model_revision": enc.revision, "seconds": round(time.time() - t0, 1), "sizes": {}}
    for s in args.sizes:
        row = {t: {"t2v": r1(T @ V[t, s].T), "v2t": r1(V[t, s] @ T.T)} for t in TRANSFORMS}
        best = {d: max(row[t][d] for t in TRANSFORMS) for d in ("t2v", "v2t")}
        res["sizes"][s] = {**row, "best": best, "paper": dict(zip(("t2v", "v2t"), PAPER.get(s, (None, None))))}
        print(f"{args.dtype} {s} px  best t2v {best['t2v']:.1f} v2t {best['v2t']:.1f} | paper {PAPER.get(s)} | "
              + "  ".join(f"{t} {row[t]['t2v']:.2f}/{row[t]['v2t']:.2f}" for t in TRANSFORMS), flush=True)
    print(f"{len(ids)} videos in {res['seconds']} s")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))
    if args.save_emb:
        np.savez(args.save_emb, ids=np.array(ids), text=T, **{f"{t}_{s}": v for (t, s), v in V.items()})


if __name__ == "__main__":
    main()
