"""Qwen3-VL-Embedding direct video (ordered-frame) encoder (E1).

Wraps the official `scripts/qwen3_vl_embedding.py` shipped in the model repo, fetched at a
pinned revision. Requires: transformers>=4.57, qwen-vl-utils>=0.0.14.
"""
from __future__ import annotations

import importlib.util

import numpy as np
import torch
from PIL import Image


class Qwen3VLEncoder:
    granularity = "clip"

    def __init__(self, model_id: str = "Qwen/Qwen3-VL-Embedding-2B", revision: str | None = None,
                 batch_size: int = 1, dtype: str | None = None, attn_implementation: str | None = None,
                 query_instruction: str | None = "Retrieve the video moment that matches the description.",
                 doc_instruction: str | None = None,
                 frame_max_pixels: int | None = None, total_pixels: int | None = None,
                 granularity: str = "clip"):
        from huggingface_hub import hf_hub_download, snapshot_download

        local = snapshot_download(model_id, revision=revision)
        script = hf_hub_download(model_id, "scripts/qwen3_vl_embedding.py", revision=revision)
        spec = importlib.util.spec_from_file_location("qwen3_vl_embedding", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        cuda = torch.cuda.is_available()
        if dtype is None:
            dtype = "bfloat16" if cuda else "float32"
        kwargs = {"torch_dtype": getattr(torch, dtype)}
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        if total_pixels:
            kwargs_embedder = {"total_pixels": total_pixels}
        else:
            kwargs_embedder = {}
        self.embedder = mod.Qwen3VLEmbedder(model_name_or_path=local, **kwargs_embedder, **kwargs)
        # We pass exactly the frames we want embedded; disable the script's resampling, which
        # would otherwise stretch every clip to 64 (duplicated) frames.
        self.embedder.num_frames = None
        self.embedder.max_frames = None
        self.frame_max_pixels = frame_max_pixels
        self.granularity = granularity  # "frame": one embedding per sampled frame
        self.model_id = model_id
        self.revision = revision or local.rstrip("/\\").replace("\\", "/").split("/")[-1]
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        self.doc_instruction = doc_instruction

    def _run(self, items: list[dict], lengths: list[int] | None = None) -> np.ndarray:
        """Embed items in batches. With `lengths`, items are bucketed by length so each batch
        holds similarly sized clips (little padding); output order always matches input order."""
        order = np.argsort(lengths, kind="stable") if lengths is not None else np.arange(len(items))
        out = [None] * len(items)
        for i in range(0, len(items), self.batch_size):
            idx = order[i:i + self.batch_size]
            e = self.embedder.process([items[j] for j in idx]).float().cpu().numpy()
            for j, v in zip(idx, e):
                out[j] = v
        return np.stack(out).astype(np.float32)

    def encode_text(self, texts: list[str]) -> np.ndarray:
        return self._run([{"text": t, "instruction": self.query_instruction} for t in texts])

    def _shrink(self, img: Image.Image) -> Image.Image:
        if not self.frame_max_pixels:
            return img
        w, h = img.size
        if w * h <= self.frame_max_pixels:
            return img
        s = (self.frame_max_pixels / (w * h)) ** 0.5
        return img.resize((max(28, int(w * s)), max(28, int(h * s))), Image.BICUBIC)

    def encode_clips(self, clips: list[list[Image.Image]]) -> np.ndarray:
        items = []
        for frames in clips:
            frames = [self._shrink(f) for f in frames]
            if len(frames) == 1:  # the video path needs >= 2 frames (temporal patch size 2)
                frames = frames * 2
            items.append({"video": frames, "instruction": self.doc_instruction})
        return self._run(items, [len(it["video"]) for it in items])

    def encode_frames(self, frames: list[Image.Image]) -> np.ndarray:
        return self._run([{"image": self._shrink(f), "instruction": self.doc_instruction} for f in frames])
