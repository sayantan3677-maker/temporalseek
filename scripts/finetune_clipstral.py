"""Contrastive LoRA fine-tuning of Clipstral on the training split, for a small GPU.

Usage: python scripts/finetune_clipstral.py <train-fold config.yaml> --out DIR [--max-steps N] [--towers text,temporal,vision]
Same recipe as finetune_embedder.py (pairs, negatives, loss, LoRA rank, learning rate, schedule); the fold named in
the config is held out and test videos are never read. Two differences:
- The batch is encoded clip by clip with a gradient cache: embeddings first without a graph, then the loss gradient
  at the embeddings, then one clip at a time with a graph. The gradient is that of the full batch, the memory that of
  one clip.
- Only the adapter is saved (a few MB). Use it with `adapter: DIR` in the model args of an index config.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune_embedder import Pairs  # noqa: E402
from temporalseek.config import load_config  # noqa: E402
from temporalseek.evaluation.verified import load_queries, select_fold  # noqa: E402

TOWERS = {"text": r"text_model\.layers\.\d+\.self_attn\.[qkvo]_proj",
          "vision": r"vision_model\.layers\.\d+\.self_attn\.[qkvo]_proj",
          "temporal": r"temporal_encoder\.blocks\.\d+\.(q|k|v|out)_proj"}


class PixelPairs(Dataset):
    """Pairs with the frame preprocessing done in the worker; clips are returned as (T, 3, H, W) bf16 tensors."""

    def __init__(self, pairs: Pairs, processor):
        self.pairs, self.processor = pairs, processor

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        x = self.pairs[i]
        if x is None:
            return None
        px = lambda c: None if c is None else torch.stack(self.processor(c)["pixel_values"]).to(torch.bfloat16)
        return x[0], px(x[1]), px(x[2]), x[3]


def seed_worker(_):
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    s = torch.initial_seed() % 2**32
    random.seed(s); np.random.seed(s)


def checkpoint_blocks(blocks):
    for b in blocks:
        fwd = b.forward
        b.forward = lambda *a, _f=fwd, **k: checkpoint(_f, *a, use_reentrant=False, **k) if torch.is_grad_enabled() else _f(*a, **k)


class ClipTower:
    """Video side of the model, split so that a frozen ViT runs once per batch."""

    def __init__(self, model, tune_vit: bool):
        self.vis, self.tmp, self.tune_vit = model.vision_model, model.temporal_encoder, tune_vit
        checkpoint_blocks([*self.vis.layers, *self.tmp.blocks])

    def tokens(self, px):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.vis.encode_patches(px.to("cuda", non_blocking=True))

    def pool(self, tok, gh, gw):  # the rest of get_video_features
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.vis.contrastive_pre_norm(self.tmp(tok, gh, gw)).amax(dim=0)
            return Fn.normalize(self.vis.visual_projection(x).float(), dim=-1)

    def cached_backward(self, clips, loss_fn):
        """Backward of loss_fn(all clip embeddings) with the memory of one clip. Returns loss_fn's outputs."""
        embs, states, toks = [], [], []
        with torch.no_grad():  # pass 1: embeddings only; the dropout state of each clip is kept for pass 2
            for c in clips:
                states.append(torch.cuda.get_rng_state())
                t = self.tokens(c)
                embs.append(self.pool(*t))
                toks.append(None if self.tune_vit else t)
        end_state = torch.cuda.get_rng_state()
        de = torch.stack(embs).requires_grad_()
        loss, logits = loss_fn(de)
        loss.backward()
        for j, c in enumerate(clips):  # pass 2: one clip at a time, with a graph
            torch.cuda.set_rng_state(states[j])
            t = self.tokens(c) if self.tune_vit else toks[j]
            (self.pool(*t) * de.grad[j]).sum().backward()
        torch.cuda.set_rng_state(end_state)
        return loss.detach(), logits.detach()


def info_nce(qe, de, vids, dvid, temp):
    n = len(vids)
    # a second query of the same video in the batch has its own positive window: mask those columns
    same = torch.tensor([[vids[i] == dvid[j] and j != i and j < n for j in range(len(dvid))] for i in range(n)], device=de.device)
    logits = (qe @ de.T / temp).masked_fill(same, -1e4)
    return Fn.cross_entropy(logits, torch.arange(n, device=de.device)), logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.5); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.03); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=None); ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--towers", default="text,temporal,vision"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-missing", action="store_true", help="train on the videos that are on disk")
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    cfg = load_config(args.config); ds = cfg["dataset"]; ma = cfg["model"]["args"]
    allq = load_queries(cfg["paths"]["anno_root"], ds["name"], "train", ds.get("query_field", "fig_desc"))
    held = {q.video_id for q in select_fold(allq, ds)}
    test = {q.video_id for q in load_queries(cfg["paths"]["anno_root"], ds["name"], "test", ds.get("query_field", "fig_desc"))}
    train = [q for q in allq if q.video_id not in held]
    assert not {q.video_id for q in train} & (held | test)
    root = Path(cfg["paths"]["video_root"])
    there = {v for v in {q.video_id for q in train} if (root / f"{v}.mp4").exists()}
    n_all = len({q.video_id for q in train})
    if len(there) < n_all and not args.allow_missing:
        raise SystemExit(f"{n_all - len(there)} of {n_all} training videos are missing; pass --allow-missing for a partial run")
    train = [q for q in train if q.video_id in there]
    print(f"train queries {len(train)} on {len(there)} of {n_all} videos; held-out fold videos {len(held)}", flush=True)

    from peft import LoraConfig, get_peft_model
    from temporalseek.models.clipstral import ClipstralEncoder
    enc = ClipstralEncoder(**{**ma, "dtype": "bfloat16"})
    model = enc.model
    for p in model.parameters():
        p.requires_grad_(False)
    towers = args.towers.split(",")
    peft_model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                                  target_modules="|".join(f"(?:{TOWERS[t]})" for t in towers)))
    params = [p for p in peft_model.parameters() if p.requires_grad]
    tower = ClipTower(model, "vision" in towers)
    print("LoRA on", towers, "trainable", sum(p.numel() for p in params), {str(p.dtype) for p in params}, flush=True)

    idx = cfg["index"]
    pairs = Pairs(train, root, idx["fps"], idx.get("max_side", 448), 10.0, 200704)
    loader = DataLoader(PixelPairs(pairs, enc.processor), batch_size=None, shuffle=True, num_workers=args.workers,
                        worker_init_fn=seed_worker, persistent_workers=True, prefetch_factor=4)
    steps = args.max_steps or int(math.ceil(len(train) // args.batch * args.epochs))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / steps))))

    def batches():
        b = []
        while True:
            for x in loader:
                if x is None:
                    continue
                b.append(x)
                if len(b) == args.batch:
                    yield b
                    b = []

    peft_model.train(); log, t0, t_wait, it = [], time.time(), 0.0, batches()
    for step in range(1, steps + 1):
        tw = time.time(); b = next(it); t_wait += time.time() - tw
        n, vids = len(b), [x[3] for x in b]
        clips = [x[1] for x in b] + [x[2] for x in b if x[2] is not None]
        dvid = vids + [x[3] for x in b if x[2] is not None]
        tok = enc.tokenizer([x[0] for x in b], padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qe = model.get_text_features(tok.input_ids, tok.attention_mask)
        loss, logits = tower.cached_backward(clips, lambda de: info_nce(qe, de, vids, dvid, args.temp))
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not math.isfinite(gn) or not math.isfinite(float(loss)):
            raise SystemExit(f"step {step}: loss {float(loss)}, gradient norm {gn}")
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        acc = float((logits.argmax(1) == torch.arange(n, device="cuda")).float().mean())
        log.append({"step": step, "loss": float(loss), "acc": acc, "grad_norm": gn})
        if step % 5 == 0 or step <= 2:
            print(f"step {step}/{steps} loss {np.mean([x['loss'] for x in log[-10:]]):.4f} acc {np.mean([x['acc'] for x in log[-10:]]):.3f} "
                  f"grad {gn:.2f} {(time.time() - t0) / step:.1f} s/step (waiting for data {t_wait / step:.1f}) "
                  f"vram {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
    if args.no_save:
        return
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(out))
    (out / "finetune.json").write_text(json.dumps({"base": ma["model_id"], "base_revision": ma.get("revision"), "args": vars(args),
                                                   "train_queries": len(train), "train_videos": len(there),
                                                   "held_out_fold_videos": len(held), "log": log}, indent=1))
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
