"""Client for a hosted OpenAI-compatible chat endpoint (Vultr Serverless Inference).

Every response is cached on disk by request hash, and every paid request is appended to a ledger
(tokens and dollars computed from the catalogue prices below), so reruns are free and cost is auditable.
"""
from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from tqdm import tqdm

BASE_URL = "https://api.vultrinference.com/v1"
# USD per token: (input, cached input, output). Read from GET /v1/models on 2026-12-12.
PRICES = {
    "qwen3.8-27b": (0.15e-6, 0.10e-6, 1.00e-6),
    "qwen4-35b-a3b": (0.06e-6, 0.03e-6, 0.36e-6),
    "qwen3.8-flash-next": (0.10e-6, 0.07e-6, 0.20e-6),
    "qwen3.8-flash-next:free": (0.0, 0.0, 0.0),
    "mimo-v2.6-pro": (0.40e-6, 0.25e-6, 0.80e-6),
    "glm-5.3": (0.75e-6, 0.52e-6, 3.00e-6),
    "kimi-k3.1-pro": (0.90e-6, 0.25e-6, 5.00e-6),
    "deepseek-v4.1-flash-1017": (0.15e-6, 0.06e-6, 0.60e-6),
    "mimo-v2.6-flash": (0.10e-6, 0.05e-6, 0.25e-6),
    "minimax-m3.1-flash": (0.15e-6, 0.10e-6, 0.60e-6),
    "glm-5.3-flash": (0.10e-6, 0.07e-6, 0.35e-6),
    "nemotron-3-nano-omni": (0.10e-6, 0.07e-6, 0.25e-6),
    "raon-1-mini": (0.10e-6, 0.05e-6, 0.30e-6),
}


def image_part(path: str | Path) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode()}}


def text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def usd(model: str, usage: dict) -> float:
    pi, pc, po = PRICES[model]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    return (usage["prompt_tokens"] - cached) * pi + cached * pc + usage["completion_tokens"] * po


class HostedClient:
    def __init__(self, tag: str, key_path: str = "/root/.config/ts/vultr_inference_key", cache_dir: str = "/root/cache/api",
                 ledger: str = "/root/logs/api_usage.jsonl", rpm: int = 110, concurrency: int = 14):
        self.key = Path(key_path).read_text().strip()
        self.cache_dir, self.ledger, self.tag = Path(cache_dir), Path(ledger), tag
        self.concurrency, self.interval = concurrency, 60.0 / rpm
        self._lock, self._next = threading.Lock(), 0.0
        self._http = httpx.Client(timeout=400, limits=httpx.Limits(max_connections=concurrency + 2))
        self.spent, self.calls, self.cache_hits = 0.0, 0, 0

    def _throttle(self):
        with self._lock:
            now = time.time()
            wait = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval
        if wait:
            time.sleep(wait)

    def chat(self, model: str, content, **params) -> dict:
        """content: a string or a list of content parts for one user message, or a full messages list."""
        messages = content if (isinstance(content, list) and content and "role" in content[0]) else [{"role": "user", "content": content}]
        body = {"model": model, "messages": messages, **params}
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        cpath = self.cache_dir / key[:2] / f"{key}.json"
        if cpath.exists():
            with self._lock:
                self.cache_hits += 1
            return json.loads(cpath.read_text())
        err = None
        for attempt in range(8):
            self._throttle()
            try:
                t0 = time.time()
                r = self._http.post(f"{BASE_URL}/chat/completions", headers={"Authorization": f"Bearer {self.key}"}, json=body)
                dt = time.time() - t0
            except httpx.HTTPError as e:
                err = repr(e)
                with self._lock, open(self.ledger.with_name("api_errors.log"), "a") as f:
                    f.write(f"{time.time():.0f} {self.tag} {model} {err}\n")
                time.sleep(2 * (attempt + 1)); continue
            if r.status_code == 429 or r.status_code >= 500:
                err = f"{r.status_code} {r.text[:200]}"
                time.sleep(float(r.headers.get("Retry-After", 2 * (attempt + 1)))); continue
            j = r.json()
            if r.status_code == 400 and ("media_processing_failed" in r.text or "Failed to fetch media" in r.text):  # transient errors of the provider's media gateway
                err = f"{r.status_code} {r.text[:200]}"
                if attempt >= 2:
                    raise RuntimeError(f"{model}: media rejected: {err}")
                time.sleep(15 * (attempt + 1)); continue
            if r.status_code != 200 or "error" in j:
                raise RuntimeError(f"{model}: {r.status_code} {json.dumps(j)[:500]}")
            out = {"text": j["choices"][0]["message"].get("content") or "", "finish": j["choices"][0].get("finish_reason"),
                   "logprobs": j["choices"][0].get("logprobs"), "usage": j["usage"], "model": model}
            cost = usd(model, j["usage"])
            with self._lock:
                self.spent += cost; self.calls += 1
                self.ledger.parent.mkdir(parents=True, exist_ok=True)
                with open(self.ledger, "a") as f:
                    f.write(json.dumps({"ts": round(time.time(), 1), "tag": self.tag, "model": model, "latency_s": round(dt, 2),
                                        **{k: j["usage"].get(k) for k in ("prompt_tokens", "completion_tokens")},
                                        "cached_tokens": (j["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                                        "usd": round(cost, 8)}) + "\n")
            cpath.parent.mkdir(parents=True, exist_ok=True)
            tmp = cpath.with_suffix(".tmp%d" % threading.get_ident()); tmp.write_text(json.dumps(out)); tmp.rename(cpath)
            return out
        raise RuntimeError(f"{model}: giving up after retries: {err}")

    def embed(self, model: str, texts: list[str], input_type: str = "document", price_per_token: float = 0.05e-6):
        """Text embeddings (float32 array, one row per text), cached per batch."""
        import numpy as np
        body = {"model": model, "input": texts, "input_type": input_type}
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        cpath = self.cache_dir / "emb" / key[:2] / f"{key}.npy"
        if cpath.exists():
            return np.load(cpath)
        err = None
        for attempt in range(8):
            self._throttle()
            try:
                r = self._http.post(f"{BASE_URL}/embeddings", headers={"Authorization": f"Bearer {self.key}"}, json=body)
            except httpx.HTTPError as e:
                err = repr(e); time.sleep(2 * (attempt + 1)); continue
            if r.status_code == 429 or r.status_code >= 500:
                err = f"{r.status_code} {r.text[:200]}"; time.sleep(float(r.headers.get("Retry-After", 2 * (attempt + 1)))); continue
            j = r.json()
            if r.status_code == 400 and ("media_processing_failed" in r.text or "Failed to fetch media" in r.text):  # transient errors of the provider's media gateway
                err = f"{r.status_code} {r.text[:200]}"
                if attempt >= 2:
                    raise RuntimeError(f"{model}: media rejected: {err}")
                time.sleep(15 * (attempt + 1)); continue
            if r.status_code != 200 or "error" in j:
                raise RuntimeError(f"{model}: {r.status_code} {json.dumps(j)[:500]}")
            emb = np.array([d["embedding"] for d in sorted(j["data"], key=lambda d: d["index"])], dtype=np.float32)
            cost = j["usage"]["prompt_tokens"] * price_per_token
            with self._lock:
                self.spent += cost; self.calls += 1
                with open(self.ledger, "a") as f:
                    f.write(json.dumps({"ts": round(time.time(), 1), "tag": self.tag, "model": model, "prompt_tokens": j["usage"]["prompt_tokens"],
                                        "completion_tokens": 0, "cached_tokens": 0, "usd": round(cost, 8)}) + "\n")
            cpath.parent.mkdir(parents=True, exist_ok=True)
            np.save(cpath, emb)
            return emb
        raise RuntimeError(f"{model}: giving up after retries: {err}")

    def map(self, fn, items, desc: str = "api"):
        with ThreadPoolExecutor(self.concurrency) as ex:
            return list(tqdm(ex.map(fn, items), total=len(items), desc=desc, mininterval=10))

    def summary(self) -> dict:
        return {"paid_calls": self.calls, "cache_hits": self.cache_hits, "usd": round(self.spent, 4)}
