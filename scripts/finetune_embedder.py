"""Contrastive LoRA fine-tuning of a WeMM embedder on the training split (videos outside the fitting fold).

Usage: python scripts/finetune_embedder.py <train-fold config.yaml> --out DIR [--epochs 2] [--batch 24]
The config names the dataset, the fold that must stay untouched (it is used later to fit the video chooser and
the calibration) and the base model. Training pairs: (query, the 10 s grid window that overlaps the annotated
moment most). Negatives: every other window in the batch, plus one window of the same video that does not overlap
the moment. Test videos are never read. The merged model is saved to DIR for `model_id` in an index config.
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
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporalseek.config import load_config  # noqa: E402
from temporalseek.evaluation.verified import load_queries, select_fold  # noqa: E402
from temporalseek.ingestion.decode import sample_frames  # noqa: E402


def iou(a, b, c, d):
    inter = max(0.0, min(b, d) - max(a, c)); union = max(b, d) - min(a, c)
    return inter / union if union > 0 else 0.0


class Pairs(Dataset):
    def __init__(self, queries, video_root, fps, max_side, win, max_pixels):
        self.q, self.root, self.fps, self.max_side, self.win, self.max_pixels = queries, Path(video_root), fps, max_side, win, max_pixels

    def __len__(self):
        return len(self.q)

    def _shrink(self, img):
        w, h = img.size
        if w * h <= self.max_pixels:
            return img
        s = (self.max_pixels / (w * h)) ** 0.5
        return img.resize((max(32, int(w * s)), max(32, int(h * s))))

    def __getitem__(self, i):
        q = self.q[i]
        try:
            pts, frames = sample_frames(self.root / f"{q.video_id}.mp4", self.fps, self.max_side)
        except Exception:
            return None
        if len(frames) < 2:
            return None
        pts = np.asarray(pts); dur = float(pts[-1]) + 1.0 / self.fps
        starts = np.arange(0.0, max(dur - self.win / 2, 0.1), self.win / 2)
        ious = np.array([iou(s, s + self.win, q.start_s, q.end_s) for s in starts])
        best = np.flatnonzero(ious >= ious.max() - 0.1)
        ps = float(starts[random.choice(list(best))])
        far = np.flatnonzero(ious <= 0.05)
        clip = lambda s: [self._shrink(f) for t, f in zip(pts, frames) if s <= t < s + self.win]
        pos = clip(ps)
        neg = clip(float(starts[random.choice(list(far))])) if len(far) else None
        fix = lambda c: (c * 2 if c is not None and len(c) == 1 else c) or None
        pos, neg = fix(pos), fix(neg)
        if pos is None:
            return None
        return q.text, pos, neg, q.video_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0); ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.03); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=None); ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config); ds = cfg["dataset"]; ma = cfg["model"]["args"]
    allq = load_queries(cfg["paths"]["anno_root"], ds["name"], "train", ds.get("query_field", "fig_desc"))
    held = {q.video_id for q in select_fold(allq, ds)}
    train = [q for q in allq if q.video_id not in held]
    print(f"train queries {len(train)} on {len({q.video_id for q in train})} videos; held-out fold videos {len(held)}", flush=True)

    from peft import LoraConfig, get_peft_model
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(ma["model_id"], revision=ma.get("revision"), trust_remote_code=True, device="cuda",
                             model_kwargs={"dtype": torch.bfloat16})
    tr = st[0]
    inner = tr.model
    for p in inner.parameters():
        p.requires_grad_(False)
    names = {n.split(".")[-1] for n, m in inner.named_modules() if isinstance(m, torch.nn.Linear)}
    targets = [t for t in ("q_proj", "k_proj", "v_proj", "o_proj") if t in names]
    peft_model = get_peft_model(inner, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, target_modules=targets))
    tr.model = peft_model
    if hasattr(peft_model, "gradient_checkpointing_enable"):
        try:
            peft_model.gradient_checkpointing_enable()
        except Exception as e:
            print("no gradient checkpointing:", e)
    params = [p for p in peft_model.parameters() if p.requires_grad]
    print("LoRA targets", targets, "trainable", sum(p.numel() for p in params), flush=True)

    idx = cfg["index"]
    data = Pairs(train, cfg["paths"]["video_root"], idx["fps"], idx.get("max_side", 448), float(idx["window_lengths"][0]),
                 ma.get("frame_max_pixels") or 200704)
    def collate(b):
        # runs in the loader workers, so the frame preprocessing does not hold up the training loop
        b = [x for x in b if x is not None]
        if len(b) < 4:
            return None
        docs = [{"video": x[1]} for x in b] + [{"video": x[2]} for x in b if x[2] is not None]
        return {"n": len(b), "vids": [x[3] for x in b], "dvid": [x[3] for x in b] + [x[3] for x in b if x[2] is not None],
                "q": st.tokenize([x[0] for x in b]), "d": [st.tokenize(docs[i:i + 16]) for i in range(0, len(docs), 16)]}

    loader = DataLoader(data, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True,
                        collate_fn=collate, persistent_workers=True, prefetch_factor=1)
    steps = args.max_steps or int(math.ceil(len(loader) * args.epochs))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / steps))))

    def emb(f):
        f = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in f.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return Fn.normalize(st(f)["sentence_embedding"].float(), dim=-1)

    st.train(); step, t0, log = 0, time.time(), []
    while step < steps:
        for batch in loader:
            if batch is None:
                continue
            n, vids, dvid = batch["n"], batch["vids"], batch["dvid"]
            qe = emb(batch["q"])
            de = torch.cat([emb(f) for f in batch["d"]])
            logits = qe @ de.T / args.temp
            # a second query of the same video in the batch has its own positive window: mask those columns
            same = torch.tensor([[vids[i] == dvid[j] and j != i and j < n for j in range(len(dvid))] for i in range(n)], device="cuda")
            logits = logits.masked_fill(same, -1e4)
            loss = Fn.cross_entropy(logits, torch.arange(n, device="cuda"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            acc = float((logits.argmax(1) == torch.arange(n, device="cuda")).float().mean())
            log.append({"step": step, "loss": float(loss), "acc": acc})
            if step % 10 == 0 or step == 1:
                print(f"step {step}/{steps} loss {np.mean([x['loss'] for x in log[-10:]]):.4f} acc {np.mean([x['acc'] for x in log[-10:]]):.3f} "
                      f"{(time.time() - t0) / step:.2f} s/step vram {torch.cuda.max_memory_allocated() / 2**30:.0f} GB", flush=True)
            if step >= steps:
                break
    if args.no_save:
        return
    st.eval()
    tr.model = peft_model.merge_and_unload()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    st.save(str(out))
    (out / "finetune.json").write_text(json.dumps({"base": ma["model_id"], "base_revision": ma.get("revision"), "args": vars(args),
                                                   "train_queries": len(train), "held_out_fold_videos": len(held), "log": log[::10]}, indent=1))
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
