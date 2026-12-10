from __future__ import annotations

from typing import Protocol

import numpy as np
from PIL import Image


class Encoder(Protocol):
    """Text/visual encoder into ONE shared embedding space. Outputs are L2-normalised float32.

    `granularity` says what the visual side embeds:
      - "frame": independent frames (encode_frames); windows are pooled later.
      - "clip":  ordered frame sequences (encode_clips); one vector per temporal window.
    """

    granularity: str
    model_id: str
    revision: str | None

    def encode_text(self, texts: list[str]) -> np.ndarray: ...

    def encode_frames(self, frames: list[Image.Image]) -> np.ndarray: ...

    def encode_clips(self, clips: list[list[Image.Image]]) -> np.ndarray: ...
