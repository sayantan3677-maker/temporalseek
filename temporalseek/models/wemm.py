"""WeMM-Embedding encoder (text, single frames, ordered-frame clips) through Sentence Transformers.

The model repo ships its own Sentence Transformers module, so loading needs `trust_remote_code`;
pin `revision` in the config. Requires sentence-transformers>=5.7 and qwen-vl-utils.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


class WeMMEncoder:
    granularity = "clip"

    def __init__(self, model_id: str = "tencent/WeMM-Embedding-2B", revision: str | None = None,
                 batch_size: int = 1, dtype: str | None = None, frame_max_pixels: int | None = None,
                 granularity: str = "clip", query_instruction: str | None = None):
        from sentence_transformers import SentenceTransformer

        cuda = torch.cuda.is_available()
        if dtype is None:
            dtype = "bfloat16" if cuda else "float32"
        self.model = SentenceTransformer(model_id, revision=revision, trust_remote_code=True,
                                         device="cuda" if cuda else "cpu",
                                         model_kwargs={"dtype": getattr(torch, dtype)})
        self.model_id, self.revision = model_id, revision or ""
        self.batch_size = batch_size
        self.frame_max_pixels = frame_max_pixels
        self.granularity = granularity
        self.query_instruction = query_instruction  # the model card defines no query prompt; kept for config parity

    def _np(self, x) -> np.ndarray:
        return np.asarray(x, dtype=np.float32)

    def encode_text(self, texts: list[str]) -> np.ndarray:
        if self.query_instruction:
            texts = [f"{self.query_instruction} {t}" for t in texts]
        return self._np(self.model.encode_query(texts, batch_size=self.batch_size))

    def _shrink(self, img: Image.Image) -> Image.Image:
        if not self.frame_max_pixels:
            return img
        w, h = img.size
        if w * h <= self.frame_max_pixels:
            return img
        s = (self.frame_max_pixels / (w * h)) ** 0.5
        return img.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BICUBIC)

    def encode_clips(self, clips: list[list[Image.Image]]) -> np.ndarray:
        items = []
        for frames in clips:
            frames = [self._shrink(f) for f in frames]
            if len(frames) == 1:  # the video path needs >= 2 frames (temporal patch size 2)
                frames = frames * 2
            items.append({"video": frames})
        return self._np(self.model.encode_document(items, batch_size=self.batch_size))

    def encode_frames(self, frames: list[Image.Image]) -> np.ndarray:
        return self._np(self.model.encode_document([{"image": self._shrink(f)} for f in frames],
                                                   batch_size=self.batch_size))
