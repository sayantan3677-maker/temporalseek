"""Qwen3-VL (Instruct) as a temporal grounder (E4): given a video and a text query, generate the
start and end time of the described moment.

The model reads timestamps the processor writes in front of every frame group, so `fps` must be the
real sampling rate of the frames passed in. Output is parsed from generated text; an unparseable
answer is returned as None so the caller can fall back to the retrieved window.
"""
from __future__ import annotations

import re

import torch
from PIL import Image

PROMPT = ('Find the moment in the video that matches this description: "{query}"\n'
          'Answer with the start and end time in seconds, in JSON: {{"start": <seconds>, "end": <seconds>}}.')

_NUM = re.compile(r"(\d+(?:\.\d+)?)")
_CLOCK = re.compile(r"(\d+):(\d{1,2}(?:\.\d+)?)")


def parse_span(text: str) -> tuple[float, float] | None:
    """First two time values in the answer, as (start, end) seconds with start < end."""
    clock = _CLOCK.findall(text)
    if len(clock) >= 2:
        vals = [int(m) * 60 + float(s) for m, s in clock[:2]]
    else:
        vals = [float(x) for x in _NUM.findall(text)[:2]]
    if len(vals) < 2:
        return None
    s, e = sorted(vals)
    return (s, e) if e > s else None


class Qwen3VLGrounder:
    def __init__(self, model_id: str = "Qwen/Qwen3-VL-8B-Instruct", revision: str | None = None,
                 batch_size: int = 8, dtype: str | None = None, frame_max_pixels: int | None = 200704,
                 prompt: str = PROMPT, max_new_tokens: int = 32):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        if dtype is None:
            dtype = "bfloat16" if torch.cuda.is_available() else "float32"
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, revision=revision, dtype=getattr(torch, dtype),
            use_kernels=False,  # hub kernels need a Triton build step that fails on this ROCm machine
            device_map="cuda" if torch.cuda.is_available() else "cpu").eval()
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.processor.tokenizer.padding_side = "left"
        self.model_id, self.revision = model_id, revision
        self.batch_size, self.frame_max_pixels = batch_size, frame_max_pixels
        self.prompt, self.max_new_tokens = prompt, max_new_tokens
        self.calls = 0

    def _shrink(self, img: Image.Image) -> Image.Image:
        if not self.frame_max_pixels:
            return img
        w, h = img.size
        if w * h <= self.frame_max_pixels:
            return img
        s = (self.frame_max_pixels / (w * h)) ** 0.5
        return img.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BICUBIC)

    def prepare(self, items: list[tuple[str, list[Image.Image], float]]) -> dict:
        """CPU-only: (query, frames, fps) triples -> one padded model batch. Safe in worker processes."""
        from qwen_vl_utils import process_vision_info

        msgs = []
        for query, frames, fps in items:
            frames = [self._shrink(f) for f in frames]
            if len(frames) % 2:  # temporal patch size 2
                frames = frames + frames[-1:]
            msgs.append([{"role": "user", "content": [
                {"type": "video", "video": frames, "sample_fps": fps},
                {"type": "text", "text": self.prompt.format(query=query)}]}])
        proc = self.processor
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        images, videos, video_kwargs = process_vision_info(
            msgs, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
        videos, metas = zip(*videos)
        return dict(proc(text=text, images=images, videos=list(videos), video_metadata=list(metas),
                         padding=True, do_resize=False, return_tensors="pt", **video_kwargs))

    @torch.no_grad()
    def generate_prepared(self, batch: dict) -> list[str]:
        from transformers import BatchFeature

        inputs = BatchFeature(batch).to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        self.calls += out.shape[0]
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def ground(self, items: list[tuple[str, list[Image.Image], float]]) -> list[tuple[tuple[float, float] | None, str]]:
        res = []
        for i in range(0, len(items), self.batch_size):
            for t in self.generate_prepared(self.prepare(items[i:i + self.batch_size])):
                res.append((parse_span(t), t))
        return res
