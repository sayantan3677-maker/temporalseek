"""Frame sampling with PyAV using presentation timestamps (robust to variable frame rate)."""
from __future__ import annotations

from pathlib import Path

import av
from PIL import Image


def _resize(img: Image.Image, max_side: int | None) -> Image.Image:
    if not max_side:
        return img
    w, h = img.size
    m = max(w, h)
    if m <= max_side:
        return img
    s = max_side / m
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)


def sample_frames(path: str | Path, fps: float, max_side: int | None = None
                  ) -> tuple[list[float], list[Image.Image]]:
    """Sample ~`fps` frames per second at the centre of each 1/fps interval.

    Returns (pts_seconds, images). pts are the *actual* presentation timestamps of the frames
    taken, relative to the stream start, so downstream intervals map back to the original video.
    For each target time the first decoded frame with pts >= target is used.
    """
    pts: list[float] = []
    imgs: list[Image.Image] = []
    step = 1.0 / fps
    next_t = 0.5 * step
    first = None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb = stream.time_base
        start = stream.start_time or 0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float((frame.pts - start) * tb)
            if first is None:
                first = (t, frame)
            if t + 1e-6 >= next_t:
                pts.append(t)
                imgs.append(_resize(frame.to_image(), max_side))
                while next_t <= t + 1e-6:
                    next_t += step
    if not imgs and first is not None:  # clip shorter than half a sampling interval
        pts.append(first[0])
        imgs.append(_resize(first[1].to_image(), max_side))
    return pts, imgs
