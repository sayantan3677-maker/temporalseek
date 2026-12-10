"""FFprobe metadata and content hashing for stable video identity."""
from __future__ import annotations

import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def probe(path: str | Path) -> dict:
    """Return duration/fps/size for the first video stream. Raises on unreadable media."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    info = json.loads(out)
    if not info.get("streams"):
        raise ValueError(f"no video stream in {path}")
    st = info["streams"][0]

    def _rate(s: str | None) -> float | None:
        try:
            v = float(Fraction(s))
            return v if v > 0 else None
        except (TypeError, ValueError, ZeroDivisionError):
            return None

    duration = st.get("duration") or info.get("format", {}).get("duration")
    avg, r = _rate(st.get("avg_frame_rate")), _rate(st.get("r_frame_rate"))
    return {
        "duration_s": float(duration) if duration is not None else None,
        "avg_fps": avg,
        "r_fps": r,
        # avg and nominal rate disagreeing is the usual sign of variable-frame-rate input
        "vfr_suspect": bool(avg and r and abs(avg - r) / r > 0.01),
        "width": st.get("width"),
        "height": st.get("height"),
        "codec": st.get("codec_name"),
    }
