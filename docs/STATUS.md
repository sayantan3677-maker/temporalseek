# TemporalSeek — build status

Living document. Design reference: `docs/TemporalSeek_Research_Blueprint.docx` (text copy: `.txt`).
Last updated: 2026-12-10 19:12 UTC

## Where things are

| What | Location |
|---|---|
| Code (git repo, not yet committed/pushed) | head node `/root/temporalseek` |
| VERIFIED annotations (commit a22cc63) | `/root/ext/VERIFIED/fine-grained-anno` |
| Charades 480p videos (9,848 files, 16 GB) | `/root/data/charades/Charades_v1_480` |
| Indexes (embeddings + manifests) | `/root/indexes/<dataset>-<split>-<model>-<hash>` |
| Run outputs | `/root/temporalseek/experiments/<run>-<timestamp>/metrics.json` |
| Logs | `/root/logs` |
| Python env (CPU head node) | `/root/venvs/ts-cpu` |

Compute: head node 16 vCPU / 64 GB, no GPU (45.63.16.103, private 10.20.0.3). A100 80 GB node: provisioning.

## Roadmap state (blueprint section 10)

| Milestone | State |
|---|---|
| M0 environment | CPU head node ready. GPU node pending; `scripts/setup_gpu_env.sh` prepared. No backup outside the cluster yet. |
| M1 baseline | Code done. First official-metric run (E0, SigLIP2-base, Charades-FIG test) in progress. |
| M2 reproduction | Not started. |
| M3 localization | Not started. |
| M4 controller | Not started. |
| M5 calibration | Not started. |
| M6 research | Not started. |

## What is built

- **Ingestion**: ffprobe metadata, SHA-256 content hash, PyAV frame sampling by presentation timestamp, multi-scale overlapping windows.
- **Indexing**: one atomic shard per video (resumable), consolidated store, manifest with model revision, preprocessing hash, media coverage and build cost.
- **Encoders**: SigLIP2 frames (E0, tested); Qwen3-VL-Embedding clips (E1, smoke-tested on CPU; full run needs GPU).
- **Retrieval**: FAISS exact window search, per-video temporal NMS, video-level and in-video scoring, weighted RRF.
- **Reranking (E3)**: Qwen3-VL-Reranker wrapper (smoke-tested on CPU, batched = unbatched scores) and `scripts/run_rerank.py` (full run needs GPU).
- **Evaluation**: VERIFIED adapter; VCMR / SVMR `{0.5,0.7}/r{1,5,10,100}`, VR `r{1,5,10,100}`, bootstrap CI on r1, latency p50/p95.
- **Controller (E5/E6 groundwork)**: cheap uncertainty features from first-stage rankings; logistic/isotonic calibrator; ECE, Brier, risk-coverage, AUROC.
- **Tests**: 11 passing (timestamps, windows, NMS, RRF, metrics, annotation-leak check, calibration).

## Results

Benchmark: Charades-FIG test, 1,334 videos, 3,720 fine-grained queries. Percentages.

| Method | VCMR 0.5/r1 | 0.5/r10 | 0.5/r100 | 0.7/r1 | VR r1 | VR r10 | Source |
|---|---|---|---|---|---|---|---|
| XML | 1.05 | 4.33 | 9.87 | 0.43 | 2.80 | 14.11 | VERIFIED paper, Table 4 (trained) |
| CONQUER | 1.21 | 5.46 | 14.22 | 0.65 | 2.80 | 14.11 | VERIFIED paper, Table 4 (trained) |
| SQuiDNet | 2.61 | 11.59 | 18.12 | 0.94 | 11.67 | 44.01 | VERIFIED paper, Table 4 (trained) |
| E0 SigLIP2-base frames (ours, zero-shot) | running | | | | | | |

## Next (in order)

1. Finish E0 on CPU; record numbers here.
2. GPU node up: run `scripts/setup_gpu_env.sh`, share data from the head node, then run in parallel on the A100:
   E0 with SigLIP2-so400m, E1 with Qwen3-VL-Embedding-2B and 8B (profile VRAM/throughput, then raise batch size).
3. E3 reranker on the best first stage (2B, then 8B as an upper bound).
4. Index the Charades-FIG train split (needed to fit routing/calibration without touching test).
5. E4 grounding (VideoMind-2B), then E5 adaptive policy and E6 calibrated abstention.

## Open items

- Git: no author identity set and no remote; nothing committed or pushed.
- Charades licence is non-commercial: evaluation only, no redistribution, not for product training.
- Novelty gate (blueprint section 2) not started.
