"""YAML experiment configs and stable hashing of the parts that define an index."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    return cfg


def stable_hash(obj: Any, n: int = 10) -> str:
    """Order-independent hash of a JSON-serialisable object."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:n]


def index_dir(cfg: dict[str, Any]) -> Path:
    """Index location is a function of dataset split + model + preprocessing only,
    so that different search/eval settings reuse the same embeddings."""
    key = {"dataset": cfg["dataset"], "model": cfg["model"], "index": cfg["index"]}
    name = f'{cfg["dataset"]["name"]}-{cfg["dataset"]["split"]}-{cfg["model"]["name"]}-{stable_hash(key)}'
    return Path(cfg["paths"]["index_root"]) / name
