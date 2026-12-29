from __future__ import annotations

from .base import Encoder


def build_encoder(model_cfg: dict) -> Encoder:
    kind = model_cfg["type"]
    if kind == "siglip2":
        from .siglip2 import SigLIP2Encoder
        return SigLIP2Encoder(**model_cfg.get("args", {}))
    if kind == "qwen3vl":
        from .qwen3vl import Qwen3VLEncoder
        return Qwen3VLEncoder(**model_cfg.get("args", {}))
    if kind == "wemm":
        from .wemm import WeMMEncoder
        return WeMMEncoder(**model_cfg.get("args", {}))
    if kind == "clipstral":
        from .clipstral import ClipstralEncoder
        return ClipstralEncoder(**model_cfg.get("args", {}))
    raise ValueError(f"unknown model type: {kind}")
