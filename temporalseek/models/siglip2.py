"""SigLIP2 independent-frame encoder (E0 baseline)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _tensor(out) -> torch.Tensor:
    # get_*_features returns a tensor in older transformers and a ModelOutput in newer ones
    return out if isinstance(out, torch.Tensor) else out.pooler_output


class SigLIP2Encoder:
    granularity = "frame"

    def __init__(self, model_id: str = "google/siglip2-base-patch16-224", revision: str | None = None,
                 batch_size: int = 64, device: str | None = None, dtype: str | None = None,
                 max_text_len: int = 64):
        from transformers import AutoModel, AutoProcessor

        self.model_id, self.revision = model_id, revision
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype is None:
            dtype = "bfloat16" if self.device.startswith("cuda") else "float32"
        self.dtype = getattr(torch, dtype)
        self.model = AutoModel.from_pretrained(model_id, revision=revision, torch_dtype=self.dtype)
        self.model.to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.revision = revision or getattr(self.model.config, "_commit_hash", None)
        self.batch_size = batch_size
        self.max_text_len = max_text_len

    @torch.inference_mode()
    def encode_text(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch_size):
            # SigLIP was trained on lower-cased text padded to 64 tokens
            batch = [t.lower() for t in texts[i:i + self.batch_size]]
            inp = self.processor(text=batch, padding="max_length", max_length=self.max_text_len,
                                 truncation=True, return_tensors="pt").to(self.device)
            e = _tensor(self.model.get_text_features(**inp))
            out.append(F.normalize(e.float(), dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    @torch.inference_mode()
    def encode_frames(self, frames: list[Image.Image]) -> np.ndarray:
        out = []
        for i in range(0, len(frames), self.batch_size):
            inp = self.processor(images=frames[i:i + self.batch_size], return_tensors="pt")
            px = inp["pixel_values"].to(self.device, self.dtype)
            e = _tensor(self.model.get_image_features(pixel_values=px))
            out.append(F.normalize(e.float(), dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def encode_clips(self, clips):
        raise NotImplementedError("SigLIP2 is a frame encoder; pool frame vectors into windows instead")
