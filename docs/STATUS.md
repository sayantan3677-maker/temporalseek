# TemporalSeek — build status

Living document. Design reference: `docs/TemporalSeek_Research_Blueprint.docx` (text copy: `.txt`).
Last updated: 2026-12-10 20:00 UTC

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
| M1 baseline | **Done.** E0 (SigLIP2-base frames) evaluated on the full Charades-FIG test protocol. |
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
| **E0 SigLIP2-base frames, 10 s windows (ours, zero-shot)** | **6.75** | **22.47** | **48.28** | **3.25** | **15.67** | **42.69** | our run `e0-charades-fig-siglip2-base-20261210-195717` |

### E0 detail: window-length ablation (SigLIP2-base, 1 fps, mean-pooled frame vectors)

All 1,334 videos indexed (0 missing, 0 failed); 3,720 queries. r1 shown with 95% bootstrap CI.

| Windows | VCMR 0.5/r1 | 0.5/r5 | 0.5/r10 | 0.5/r100 | 0.7/r1 | 0.7/r10 | 0.7/r100 | VR r1 | VR r10 | VR r100 | SVMR 0.5/r1 | SVMR 0.7/r1 | latency p50 / p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w10_s5 | 6.75 [6.0, 7.6] | 16.45 | 22.47 | 48.28 | 3.25 | 10.43 | 21.88 | 15.67 | 42.69 | 78.60 | 43.36 | 18.41 | 65 / 73 |
| w5_s2.5 | 4.81 [4.1, 5.5] | 11.13 | 15.46 | 36.72 | 1.94 | 6.69 | 17.39 | 17.37 | 45.56 | 80.32 | 31.59 | 12.10 | 63 / 78 |
| w20_s10 | 2.77 [2.2, 3.3] | 6.42 | 8.84 | 15.54 | 0.67 | 1.96 | 3.36 | 14.17 | 39.44 | 75.30 | 14.97 | 3.20 | 57 / 69 |
| ms_5_10_20 | 4.95 [4.3, 5.7] | 13.63 | 18.58 | 44.95 | 1.96 | 11.21 | 31.13 | 17.34 | 45.56 | 80.30 | 32.28 | 12.39 | 61 / 75 |

Cost: index build 68 min on 16 CPU cores (39339 frames, 58 MB of float16 vectors); query latency is CPU text encoding plus exact search.

Reading the numbers:
- Zero-shot E0 is already above the trained baselines reported in the VERIFIED paper. Those are 2020-2022 models with older features, so this says the benchmark has a lot of headroom, not that E0 is strong.
- Video retrieval is the bottleneck: the right video is top-1 for only ~16% of queries, while localisation given the right video (SVMR 0.5/r1) is ~43%.
- 10 s windows are best at rank 1. Mixing 5/10/20 s windows helps deep recall (0.7/r100) but hurts rank 1, because mean-pooled short windows get systematically higher scores than long ones. Scores are not comparable across window lengths without normalisation.
- Fixed windows cap boundary precision (0.7 IoU is roughly half of 0.5 IoU), which is what the grounding stage (E4) is for.

## Next (in order)

1. (done) E0 on CPU. Head node is now indexing the train split for controller fitting.
2. GPU node up: run `scripts/setup_gpu_env.sh`, share data from the head node, then run in parallel on the A100:
   E0 with SigLIP2-so400m, E1 with Qwen3-VL-Embedding-2B and 8B (profile VRAM/throughput, then raise batch size).
3. E3 reranker on the best first stage (2B, then 8B as an upper bound).
4. Index the Charades-FIG train split (needed to fit routing/calibration without touching test).
5. E4 grounding (VideoMind-2B), then E5 adaptive policy and E6 calibrated abstention.

## Open items

- Git: no author identity set and no remote; nothing committed or pushed.
- Charades licence is non-commercial: evaluation only, no redistribution, not for product training.
- Novelty gate (blueprint section 2) not started.
