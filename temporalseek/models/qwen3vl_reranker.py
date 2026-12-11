"""Qwen3-VL-Reranker: scores (text query, video clip) pairs with a yes/no relevance head (E3).

Wraps the official `scripts/qwen3_vl_reranker.py` from the model repo at a pinned revision.
Scores are sigmoid outputs in [0, 1]; they are relevance scores, NOT calibrated probabilities.
"""
from __future__ import annotations

import importlib.util

import torch
from PIL import Image


class Qwen3VLReranker:
    def __init__(self, model_id: str = "Qwen/Qwen3-VL-Reranker-2B", revision: str | None = None,
                 batch_size: int = 8, dtype: str | None = None, attn_implementation: str | None = None,
                 instruction: str = "Given a text description, judge whether the video clip shows the described moment.",
                 frame_max_pixels: int | None = None, total_pixels: int | None = None):
        from huggingface_hub import hf_hub_download, snapshot_download

        local = snapshot_download(model_id, revision=revision)
        script = hf_hub_download(model_id, "scripts/qwen3_vl_reranker.py", revision=revision)
        spec = importlib.util.spec_from_file_location("qwen3_vl_reranker", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        if dtype is None:
            dtype = "bfloat16" if torch.cuda.is_available() else "float32"
        kwargs = {"torch_dtype": getattr(torch, dtype)}
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        if total_pixels:
            kwargs["total_pixels"] = total_pixels
        self.rr = mod.Qwen3VLReranker(model_name_or_path=local, **kwargs)
        # Pass exactly the frames given. (The upstream list-of-frames path also calls a
        # non-existent self._sample_frames unless both of these are None.)
        self.rr.num_frames = None
        self.rr.max_frames = None
        self.model_id = model_id
        self.revision = revision or local.rstrip("/").split("/")[-1]
        self.batch_size = batch_size
        self.instruction = instruction
        self.frame_max_pixels = frame_max_pixels
        self.calls = 0  # number of (query, clip) pairs scored: the unit of reranking cost

    def _shrink(self, img: Image.Image) -> Image.Image:
        if not self.frame_max_pixels:
            return img
        w, h = img.size
        if w * h <= self.frame_max_pixels:
            return img
        s = (self.frame_max_pixels / (w * h)) ** 0.5
        return img.resize((max(28, int(w * s)), max(28, int(h * s))), Image.BICUBIC)

    def _tokenize(self, pairs: list):
        """Batched preprocessing. Replaces the upstream `tokenize`, which pads only input_ids and
        therefore breaks on newer transformers versions that return extra per-token fields.
        The processor pads on the left, so the last position is always the scoring position."""
        from qwen_vl_utils import process_vision_info

        proc = self.rr.processor
        text = proc.apply_chat_template(pairs, tokenize=False, add_generation_prompt=True)
        images, videos, video_kwargs = process_vision_info(
            pairs, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
        videos, metas = zip(*videos)
        assert proc.tokenizer.padding_side == "left"
        return proc(text=text, images=images, videos=list(videos), video_metadata=list(metas),
                    padding=True, do_resize=False, return_tensors="pt", **video_kwargs)

    def prepare(self, query: str, clips: list[list[Image.Image]]) -> list[dict]:
        """CPU-only preprocessing of (query, clip) pairs into model-ready batches.
        Safe to call from DataLoader worker processes (does not touch the GPU)."""
        pairs = []
        for frames in clips:
            frames = [self._shrink(f) for f in frames]
            if len(frames) == 1:
                frames = frames * 2
            pairs.append(self.rr.format_mm_instruction(query, None, None, None, None, frames,
                                                       instruction=self.instruction))
        return [dict(self._tokenize(pairs[i:i + self.batch_size])) for i in range(0, len(pairs), self.batch_size)]

    def score_prepared(self, batches: list[dict]) -> list[float]:
        from transformers import BatchFeature

        out: list[float] = []
        for b in batches:
            s = self.rr.compute_scores(BatchFeature(b).to(self.rr.model.device))
            out.extend(s if isinstance(s, list) else [s])
        self.calls += len(out)
        return out

    def score(self, query: str, clips: list[list[Image.Image]]) -> list[float]:
        return self.score_prepared(self.prepare(query, clips))
