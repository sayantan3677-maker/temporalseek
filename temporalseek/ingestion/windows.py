"""Temporal window generation. All times are seconds from the start of the video stream."""
from __future__ import annotations


def make_windows(duration: float, length: float, stride: float) -> list[tuple[float, float]]:
    """Overlapping [start, end) windows covering [0, duration].

    Videos shorter than `length` yield a single window spanning the whole video. The last
    window is right-aligned to the video end so the tail is always covered.
    """
    if duration <= 0:
        return []
    if length <= 0 or stride <= 0:
        raise ValueError("length and stride must be positive")
    if duration <= length:
        return [(0.0, float(duration))]
    out: list[tuple[float, float]] = []
    s = 0.0
    while s + length <= duration + 1e-9:
        out.append((round(s, 3), round(s + length, 3)))
        s += stride
    if out[-1][1] < duration - 1e-3:
        out.append((round(duration - length, 3), round(float(duration), 3)))
    return out


def multiscale_windows(duration: float, lengths: list[float], stride_ratio: float = 0.5
                       ) -> list[tuple[float, float]]:
    seen: set[tuple[float, float]] = set()
    out: list[tuple[float, float]] = []
    for L in lengths:
        for w in make_windows(duration, L, L * stride_ratio):
            if w not in seen:
                seen.add(w)
                out.append(w)
    return out
