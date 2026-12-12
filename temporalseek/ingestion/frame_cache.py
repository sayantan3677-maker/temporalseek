"""JPEG frames on disk, extracted once per (video, fps, max_side) with ffmpeg; frame i is at time i / fps."""
from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def frame_dir(cache_root: str | Path, video_id: str, fps: float, max_side: int) -> Path:
    return Path(cache_root) / f"fps{fps:g}_s{max_side}" / video_id


def extract(video_path: str | Path, out: Path, fps: float, max_side: int) -> None:
    if (out / "DONE").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video_path), "-vf",
                    f"fps={fps:g},scale={max_side}:{max_side}:force_original_aspect_ratio=decrease:force_divisible_by=2",
                    "-q:v", "3", str(out / "%04d.jpg")], check=True)
    (out / "DONE").touch()


def ensure_frames(video_root: str | Path, video_ids, fps: float, max_side: int, cache_root: str | Path = "/root/cache/frames", workers: int = 8):
    def one(v):
        extract(Path(video_root) / f"{v}.mp4", frame_dir(cache_root, v, fps, max_side), fps, max_side)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, sorted(set(video_ids))))


def frames(cache_root: str | Path, video_id: str, fps: float, max_side: int) -> list[tuple[float, Path]]:
    d = frame_dir(cache_root, video_id, fps, max_side)
    return [(i / fps, p) for i, p in enumerate(sorted(d.glob("*.jpg")))]
