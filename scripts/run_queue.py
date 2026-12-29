"""Run index build + evaluation for a list of configs, unattended and resumable.

Usage: python scripts/run_queue.py <config.yaml> [...] [--log-dir DIR] [--retries 5] [--stall-min 10]

Each config: build_index.py (one shard per video, so a retry continues where it stopped) -> run_eval.py.
A step that fails, or whose index stops growing for --stall-min minutes, is killed and retried. Configs that
already have a metrics.json are skipped, so the same command can be started again after a crash or reboot.
Progress: <log-dir>/status.json and <log-dir>/<run_name>.log.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from temporalseek.config import index_dir, load_config  # noqa: E402


def finished(cfg: dict) -> Path | None:
    runs = sorted(Path(cfg["paths"]["experiments_root"]).glob(f'{cfg["run_name"]}-20*/metrics.json'))
    return runs[-1] if runs else None


def n_shards(cfg: dict) -> int:
    d = index_dir(cfg) / "shards"
    return sum(1 for p in d.glob("*.npz") if not p.name.endswith(".tmp.npz")) if d.exists() else 0


def run_step(cmd: list[str], log: Path, stall_s: float, progress) -> int:
    """Run one step in its own process group; kill that group if neither the log nor `progress` moves."""
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n===== {time.strftime('%F %T')} {' '.join(cmd)}\n")
        f.flush()
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            last, seen = time.time(), None
            while p.poll() is None:
                time.sleep(5)
                now = (progress(), log.stat().st_size)
                if now != seen:
                    last, seen = time.time(), now
                elif time.time() - last > stall_s:
                    f.write(f"===== no progress for {stall_s:.0f} s, killing\n")
                    break
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
    return p.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--stall-min", type=float, default=10)
    args = ap.parse_args()
    os.chdir(ROOT)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so a stop request also ends the running step
    logs = Path(args.log_dir)
    logs.mkdir(parents=True, exist_ok=True)
    lock = open(logs / "queue.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another queue is already running with this log dir")

    state = {c: {"state": "waiting"} for c in args.configs}

    def note(c: str, **kw):
        state[c].update(kw, updated=time.strftime("%F %T"))
        tmp = logs / "status.json.tmp"
        tmp.write_text(json.dumps(state, indent=2))
        os.replace(tmp, logs / "status.json")
        print(time.strftime("%F %T"), Path(c).stem, kw, flush=True)

    for c in args.configs:
        cfg = load_config(c)
        log = logs / f'{cfg["run_name"]}.log'
        for step, script in (("index", "build_index.py"), ("eval", "run_eval.py")):
            if finished(cfg):
                break
            for attempt in range(1, args.retries + 1):
                note(c, state=f"{step} running", attempt=attempt, shards=n_shards(cfg))
                rc = run_step([sys.executable, f"scripts/{script}", c], log, args.stall_min * 60, lambda: n_shards(cfg))
                if rc == 0 and step == "index":  # undecodable videos are reported by the build, not raised: retry them once
                    bad = json.loads((index_dir(cfg) / "manifest.json").read_text())["failed"]
                    if bad and attempt == 1:
                        note(c, state="retrying failed videos", failed=len(bad))
                        continue
                if rc == 0:
                    break
                note(c, state=f"{step} failed", returncode=rc, attempt=attempt)
                time.sleep(min(300, 20 * attempt))
            else:
                note(c, state=f"{step} gave up after {args.retries} attempts")
                break
        m = finished(cfg)
        if m:
            note(c, state="done", metrics=str(m), shards=n_shards(cfg))
    left = [c for c in args.configs if not finished(load_config(c))]
    print("QUEUE DONE" if not left else f"QUEUE INCOMPLETE: {left}", flush=True)
    sys.exit(1 if left else 0)


if __name__ == "__main__":
    main()
