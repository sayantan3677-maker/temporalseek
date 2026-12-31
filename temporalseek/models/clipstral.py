"""Clipstral (Mistral-Multimodal-Embed-1B) dual encoder: text, single frames, ordered-frame clips.

The model repo ships its own modelling code, so loading needs `trust_remote_code`; pin `revision` in the
config. Requires opencv-python-headless (the resize used in training).

Video path of the model: per-frame ViT -> temporal encoder over all frame tokens of the clip -> max pool.
The ViT sees one frame at a time, so a frame shared by overlapping windows is encoded once and its tokens are
reused; only the temporal encoder runs per window. This is the same computation as `get_video_features`.
"""
from __future__ import annotations

from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _to_pixels(processor, frames: list) -> list[torch.Tensor]:
    return processor(frames)["pixel_values"]


class ClipstralEncoder:
    def __init__(self, model_id: str = "mistralai/Mistral-Multimodal-Embed-1B", revision: str | None = None,
                 batch_size: int = 16, text_batch_size: int = 64, dtype: str | None = None,
                 frame_size: int = 448, granularity: str = "clip", query_instruction: str | None = None,
                 adapter: str | None = None):
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype is None:
            dtype = "bfloat16" if self.device == "cuda" else "float32"
        self.dtype = getattr(torch, dtype)
        if self.dtype == torch.float32:         # cuDNN convolutions use TF32 (10-bit mantissa) unless told not to
            torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
        kw = {"revision": revision, "trust_remote_code": True}
        self.model = AutoModel.from_pretrained(model_id, dtype=self.dtype, **kw).to(self.device).eval()
        if adapter:                             # LoRA directory written by scripts/finetune_clipstral.py
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload().eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, **kw)
        # keep_ratio: longest side -> frame_size, both sides rounded up to a multiple of 28
        self.processor = AutoImageProcessor.from_pretrained(model_id, size=frame_size, **kw)
        self.preprocess = partial(_to_pixels, self.processor)  # frames -> model inputs; build_index.py runs it in its workers
        self.model_id = model_id
        self.revision = revision or getattr(self.model.config, "_commit_hash", None)
        self.batch_size = batch_size            # frames per ViT batch
        self.text_batch_size = text_batch_size
        self.granularity = granularity
        self.query_instruction = query_instruction  # the model card defines no query prompt; kept for config parity

    @torch.inference_mode()
    def encode_text(self, texts: list[str]) -> np.ndarray:
        if self.query_instruction:
            texts = [f"{self.query_instruction} {t}" for t in texts]
        out = []
        for i in range(0, len(texts), self.text_batch_size):
            tok = self.tokenizer(texts[i:i + self.text_batch_size], padding=True, return_tensors="pt").to(self.device)
            out.append(self.model.get_text_features(tok.input_ids, tok.attention_mask).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def _pixels(self, frames: list[Image.Image] | list[torch.Tensor]) -> list[torch.Tensor]:
        return frames if torch.is_tensor(frames[0]) else self.preprocess(frames)

    def _frame_tokens(self, frames: list[Image.Image]) -> list[tuple[torch.Tensor, int, int]]:
        """ViT tokens of each frame, in input order: (tokens, grid_h, grid_w)."""
        px = self._pixels(frames)
        groups: dict[tuple[int, int], list[int]] = {}
        for i, p in enumerate(px):
            groups.setdefault(tuple(p.shape[-2:]), []).append(i)
        out: list = [None] * len(px)
        for idx in groups.values():
            for b in range(0, len(idx), self.batch_size):
                part = idx[b:b + self.batch_size]
                x = torch.stack([px[i] for i in part]).to(self.device, self.dtype)
                tok, gh, gw = self.model.vision_model.encode_patches(x)
                for i, t in zip(part, tok):
                    out[i] = (t, gh, gw)
        return out

    @torch.inference_mode()
    def encode_clips(self, clips: list[list[Image.Image]]) -> np.ndarray:
        pos: dict[int, int] = {}
        uniq: list[Image.Image] = []
        for f in (f for c in clips for f in c):
            if id(f) not in pos:
                pos[id(f)] = len(uniq)
                uniq.append(f)
        toks = self._frame_tokens(uniq)
        vm, embs = self.model.vision_model, []
        for c in clips:
            t = [toks[pos[id(f)]] for f in c]
            gh, gw = t[0][1:]
            if any(x[1:] != (gh, gw) for x in t):
                raise ValueError("frames of one clip must share one size")
            x = self.model.temporal_encoder(torch.stack([x[0] for x in t]), gh, gw)
            embs.append(vm.visual_projection(vm.contrastive_pre_norm(x).amax(dim=0)))
        return F.normalize(torch.stack(embs).float(), p=2, dim=-1).cpu().numpy()

    @torch.inference_mode()
    def encode_frames(self, frames: list[Image.Image]) -> np.ndarray:
        out = []
        for i in range(0, len(frames), self.batch_size):
            px = [p.to(self.device, self.dtype) for p in self._pixels(frames[i:i + self.batch_size])]
            out.append(self.model.get_image_features(px).cpu().numpy())
        return np.concatenate(out).astype(np.float32)
