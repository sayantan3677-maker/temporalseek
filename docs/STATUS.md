# TemporalSeek — build status

Living document. Design reference: `docs/TemporalSeek_Research_Blueprint.docx` (text copy: `.txt`).
Last updated: 2026-12-31 15:56 UTC

## Where things are

- **Running on the AMD MI300X machine again (192 GB GPU, 20 cores) since 2026-12-18 12:45 UTC, for a 15-hour window.**
  Everything from the Vultr CPU server (API response cache, indexes, query embeddings, predictions, logs) was copied
  here and the CPU server was deleted (a snapshot is kept). Generation steps still call the hosted model
  (Vultr Serverless Inference, `qwen3.8-flash-next`); embedding, reranking and fine-tuning run locally.
- **Current best, Charades-FIG test: VCMR R@1 35.40 / 24.65 (IoU 0.5 / 0.7), top-1 video 51.48%**, with WeMM-9B and
  WeMM-2B embedders fine-tuned on the training split (see "GPU phase" below). Before fine-tuning: 32.85 / 22.82.
  With fine-tuned Clipstral instead of Qwen3-VL-8B in the search score, the saved answers give 36.13 / 25.00 (2026-12-31); not to be quoted
  before the new candidates are verified (section "Clipstral, second round").
  Corrected on 2026-12-30: the 36.37 / 25.43 reported on 2026-12-19 contained a label leak (see "Correction" there).
  Best published numbers found: RELAY with 2 s margin 21.37 / 14.84 (24.46 at IoU 0.5 when it also checks the next videos), VideoSearch-R1 13.4 / 8.2 (RELAY paper, Table 1).
- Repo: public GitHub `sayantan3677-maker/temporalseek` (branch `main`; Clipstral runs and later corrections on branch `Sat`):
  all code, configs, metrics and this file.
- Artifacts not in git are attached to the public releases `artifacts-2026-12-11`, `artifacts-2026-12-13` and `artifacts-2026-12-19`
  (the last one holds the fine-tuned weights, their indexes and the predictions of 2026-12-18 and 19).
- Hosted-model spend so far: about 256 USD at list prices (upper bound; cached input is billed lower; the provider usage
  endpoint is the source of truth). Budget cap: 300 USD. Reruns on changed candidate lists are cheap because every
  response is cached per (query, video, frame rate): the full rerun below cost about 1.1 USD.
- Server layout: repo `/root/temporalseek`, env `/root/venvs/ts-gpu` (Python 3.12, torch 2.15 ROCm), videos
  `/root/data/charades/Charades_v1_480` and `/root/data/didemo/videos`, annotations `/root/ext/VERIFIED`, indexes
  `/root/indexes`, fine-tuned models `/root/models/ft`, API response cache `/root/cache/api`, query embeddings `/root/cache/qemb`.

## Roadmap state (blueprint section 10)

| Milestone | State |
|---|---|
| M0 environment | **Done** on the AMD MI300X machine (ROCm). A second, smaller GPU server (2 x 16 GB A16) is planned for the stages that do not need the 8B models. |
| M1 baseline | **Done.** E0 (SigLIP2 base and so400m frames) and E1 (Qwen3-VL-Embedding-2B clips) evaluated on the full Charades-FIG test protocol. |
| M2 reproduction | RELAY recipe rebuilt from the paper and rerun on the test set; matches the published numbers within about 1 point. Other baselines not rerun. |
| M3 localization | **Done.** E3 fixed-budget reranker (2B and 8B) and E4 grounder evaluated on the full test protocol; hosted verification + grounding + boundary margin is the current best (VCMR R@1 31.61 / 21.45 with `qwen3.8-flash-next`, 31.10 / 20.62 with `qwen3.8-27b`). |
| M4 controller | Adaptive vs fixed compared for reranking depth (GPU) and verification calls (hosted). No gain beyond noise in either. |
| M5 calibration | Calibrated confidence for the final answer of the hosted pipeline (AUROC 0.755-0.763, ECE 0.017-0.024). Risk targets still missed slightly on test. |
| M6 research | Not started. |

## What is built

- **Ingestion**: ffprobe metadata, SHA-256 content hash, PyAV frame sampling by presentation timestamp, multi-scale overlapping windows.
- **Indexing**: one atomic shard per video (resumable), consolidated store, manifest with model revision, preprocessing hash, media coverage and build cost.
- **Encoders**: SigLIP2 frames (E0, tested); Qwen3-VL-Embedding clips (E1, smoke-tested on CPU; full run needs GPU).
- **Retrieval**: FAISS exact window search, per-video temporal NMS, video-level and in-video scoring, weighted RRF.
- **Reranking (E3)**: Qwen3-VL-Reranker wrapper (smoke-tested on CPU, batched = unbatched scores) and `scripts/run_rerank.py` (full run needs GPU).
- **Evaluation**: VERIFIED adapter; VCMR / SVMR `{0.5,0.7}/r{1,5,10,100}`, VR `r{1,5,10,100}`, bootstrap CI on r1, latency p50/p95.
- **Controller (E5/E6 groundwork)**: cheap uncertainty features from first-stage rankings; logistic/isotonic calibrator; ECE, Brier, risk-coverage, AUROC.
- **Tests**: 20 passing (timestamps, windows, NMS, RRF, metrics, annotation-leak check, calibration, folds, label-leak checks of the
  video chooser, Clipstral frame handling, paired comparison of runs).

## Results

Benchmark: Charades-FIG test, 1,334 videos, 3,720 fine-grained queries. Percentages.

| Method | VCMR 0.5/r1 | 0.5/r10 | 0.5/r100 | 0.7/r1 | VR r1 | VR r10 | Source |
|---|---|---|---|---|---|---|---|
| XML | 1.05 | 4.33 | 9.87 | 0.43 | 2.80 | 14.11 | VERIFIED paper, Table 4 (trained) |
| CONQUER | 1.21 | 5.46 | 14.22 | 0.65 | 2.80 | 14.11 | VERIFIED paper, Table 4 (trained) |
| SQuiDNet | 2.61 | 11.59 | 18.12 | 0.94 | 11.67 | 44.01 | VERIFIED paper, Table 4 (trained) |
| **E0 SigLIP2-base frames, 10 s windows (ours, zero-shot)** | **6.75** | **22.47** | **48.28** | **3.25** | **15.67** | **42.69** | our run `e0-charades-fig-siglip2-base-20261210-195717` |

### GPU phase (2026-12-18): larger embedder, fine-tuned embedder, three-index fusion

All fitting is on Charades-FIG train; test is touched once per frozen recipe. 10 s windows, 5 s stride, as before.

**First stage alone**

| Embedder | test VCMR R@1 0.5 / 0.7 | test VR r1 / r10 | train-fold VR r1 |
|---|---|---|---|
| WeMM-Embedding-2B | 21.83 / 9.60 | 35.97 / 69.62 | 39.43 |
| WeMM-Embedding-4B | 22.88 / 10.48 | 37.31 / 71.94 | 40.20 |
| WeMM-Embedding-9B | 23.95 / 10.86 | 38.74 / 73.44 | 42.16 |
| **WeMM-Embedding-2B, fine-tuned** | **26.24 / 10.97** | **42.50 / 76.24** | **44.66** |

Fine-tuning (`scripts/finetune_embedder.py`): LoRA rank 16 on the attention projections (1.47 M trainable weights),
InfoNCE at temperature 0.03, 9,291 training queries on 4,004 videos, batch 32, 435 steps (1.5 epochs), about 2.5 hours.
Positive: the grid window that overlaps the annotated moment most. Negatives: the other windows in the batch plus one
window of the same video that does not overlap the moment. The 1,334 videos of train fold 0 are held out of
fine-tuning, because the video chooser, the boundary margin and the calibration are fitted on them; test videos are never read.
A 2B model tuned on the target domain beats the untuned 9B model by 3.8 points of VR r1.
The tuned weights are derived from Charades (non-commercial licence): research evaluation only, not for release.

**Fused candidates** (z-scored sum of video scores; weights picked on the train fold)

| Indexes | train-fold r1 / r10 | test r1 / r10 |
|---|---|---|
| WeMM-2B + Qwen 8B (previous recipe) | 41.80 / 74.88 | 38.74 / 73.74 |
| tuned 2B only | 44.82 / 78.86 | 42.45 / 76.37 |
| tuned 2B + Qwen 8B | 46.10 / 78.79 | 42.58 / 77.37 |
| tuned 2B + WeMM-9B | 48.22 / 80.21 | 43.74 / 78.39 |
| tuned 2B + Qwen 8B + WeMM-9B, equal weights | 47.71 / 79.60 | 43.68 / 78.15 |
| **tuned 2B (1.0) + Qwen 8B (0.5) + WeMM-9B (0.5)** | **48.28 / 80.59** | **44.54 / 78.63** |

**Full pipeline on the last row** (verification of 10 candidates at 1 fps, combined chooser, reasoning grounder at 2 fps,
margin 2.0 / 2.0, all fitted on the train fold; run `e4e6-final-ft2b-8b-9b-rerank8b-flash-groundthink-20261218-170440`)

| | top-1 video | VCMR R@1 0.5 | 0.7 | R@5 0.5 / 0.7 | R@10 0.5 / 0.7 |
|---|---|---|---|---|---|
| previous best (untuned 2B + 8B) | 47.85 | 32.85 | 22.82 | 50.83 / 34.70 | 60.24 / 41.80 |
| **tuned 2B + 8B + 9B, test** | **50.73** [49.1, 52.5] | **34.70** [33.2, 36.2] | **23.87** [22.5, 25.2] | 53.63 / 36.51 | 63.84 / 44.06 |
| same, train fold (cross-fit, 1,200 queries) | 51.67 | 34.17 | 24.33 | 54.08 / 38.50 | 63.50 / 44.92 |

- The chooser lifts top-1 video from 44.54 (search) to 50.73; with the reranker and second-pass features it is +1.72
  over the fused-score chooser (CI +1.08 .. +2.39). The reranker scores used here are the ones saved for the 8B
  embedder's top 20, so they cover only part of the new candidates; a reranker pass over the new candidates is running.
- Calibration of the final answer (IoU 0.5): AUROC 0.762, ECE 0.027.
- In-video localisation is unchanged (SVMR 70.03 / 48.76 with the margin): the gain is all from finding the right video.
- Cost of this rerun: about 1.1 USD of hosted calls (2,562 paid calls, 53,000 served from the cache).

**Fine-tuned WeMM-9B (same recipe, 435 steps, batch 32)**

| Embedder | test VCMR R@1 0.5 / 0.7 | test VR r1 / r10 | train-fold VR r1 |
|---|---|---|---|
| WeMM-9B | 23.95 / 10.86 | 38.74 / 73.44 | 42.16 |
| WeMM-2B, fine-tuned | 26.24 / 10.97 | 42.50 / 76.24 | 44.66 |
| **WeMM-9B, fine-tuned** | **29.25 / 11.85** | **45.43 / 79.95** | **49.34** |

Fusion picked on the train fold: tuned 9B (1.0) + tuned 2B (0.5) + Qwen 8B (0.5): train-fold r1 / r10 50.34 / 82.26,
test 46.59 / 80.59. Variants with or without the 8B index and the untuned 9B are within 0.5 point of each other.

8B reranker over the fused candidates (30 windows per query, the three best of each of 10 videos): on its own it does
not beat the fused order at rank 1 (test VCMR R@1 26.94 against 27.85 for the fused order; R@5 51.13 against 45.94),
so it is used only as a feature of the chooser, where it helps: with the second-pass scores +1.21 top-1 video over the fused-score
chooser (CI +0.46 .. +1.94).

**Full pipeline, tuned 9B + tuned 2B + 8B candidates** (run `e4e6-final-ft9b-ft2b-8b-rerank8b-flash-groundthink-fixed-20261230-200324`)

| | top-1 video | VCMR R@1 0.5 | 0.7 | R@5 0.5 / 0.7 | R@10 0.5 / 0.7 |
|---|---|---|---|---|---|
| untuned (2B + 8B) | 47.85 | 32.85 | 22.82 | 50.83 / 34.70 | 60.24 / 41.80 |
| tuned 2B + 8B + 9B | 50.73 | 34.70 | 23.87 | 53.63 / 36.51 | 63.84 / 44.06 |
| **tuned 9B + tuned 2B + 8B, test** | **51.48** [49.9, 53.2] | **35.40** [34.0, 36.9] | **24.65** [23.3, 26.0] | 55.19 / 37.39 | 65.51 / 45.03 |
| same, train fold (cross-fit, 1,200 queries) | 53.83 | 35.75 | 25.25 | 55.42 / 39.00 | 64.92 / 44.92 |

- Search alone puts the right video first for 46.59% of test queries; the chooser raises that to 51.48%. The right video
  is among the 10 candidates for 80.59%, so about 19% of queries are lost before any later stage can help.
- Calibration (IoU 0.5): AUROC 0.771, ECE 0.020. Without the boundary margin the same run gives 20.86 / 8.33.
- Hosted cost of this rerun: under 1 USD (cache).

**Correction (2026-12-30): label leak in the chooser of 2026-12-19.** The run above was first reported with top-1 video
53.04, VCMR R@1 36.37 / 25.43, R@5 56.48 / 38.49 and R@10 65.89 / 45.40
(`e4e6-final-ft9b-ft2b-8b-rerank8b-flash-groundthink-20261219-002039`). Those numbers are too high; do not use them.

- Cause: the chooser read the second-pass (2 fps) P(yes) for the top 5 of the `--*-rr` list. In this run that was the new
  reranker list, but the second pass had been run on the top 5 of the old one. Its files also hold the ground-truth video
  (kept for SVMR). So for 378 of 3,720 test queries and 121 of 1,200 training queries, a video that was never a candidate of
  that pass had a score, and it was the right video every time. The chooser learned this (weight of `p_yes2_missing` -0.75,
  now +0.10).
- Size: the leak added 1.56 points to top-1 video (CI 0.91 .. 2.20) and 0.97 (0.43 .. 1.53) / 0.78 (0.32 .. 1.24) to VCMR
  R@1. Over the previous run (50.73, 34.70 / 23.87) the corrected one keeps +0.75 top-1 video (-0.08 .. +1.56) and
  +0.70 (0.00 .. +1.40) / +0.78 (+0.22 .. +1.37) R@1.
- Fix: `--train-verify2-list` and `--test-verify2-list` name the list the second pass was run on. Both chooser scripts now stop
  if a candidate has no entry in the verification file it is read from (`tests/test_video_choice.py`). Of the 12 chooser runs
  so far, only this one breaks that rule. The other four runs with second-pass scores and the DiDeMo run below were repeated
  with the fixed script and give the same numbers.
- No hosted calls were made. 477 of the chosen test videos had no locator answer in the original file; 274 of them were found in
  earlier runs of the same model and prompt (`finalize_pipeline.py` now accepts several `--*-ground` files), and the other
  203 keep their verification span. All 477 are wrong videos, so R@1 is exact. R@5 / R@10 could be up to 0.11 lower.

**DiDeMo-FIG first stage with the Charades-tuned models** (transfer, nothing fitted on DiDeMo; 10 s windows)

| Embedder | VCMR R@1 0.5 / 0.7 | VR r1 / r10 |
|---|---|---|
| WeMM-2B | 39.07 / 6.30 | 68.78 / 93.82 |
| WeMM-2B, tuned on Charades | 40.72 / 7.38 | 69.18 / 94.37 |
| Qwen 8B (5/10/20 s windows) | 24.37 / 10.96 | 67.46 / 93.20 |
| WeMM-9B | 42.79 / 6.88 | 72.29 / 94.74 |
| WeMM-9B, tuned on Charades | 44.56 / 7.58 | 72.41 / 95.07 |
| fused: tuned 9B + tuned 2B (0.5) + 8B (0.5) | - | 73.01 / 95.54 |

Tuning on Charades does not hurt on DiDeMo and helps a little.

**DiDeMo-FIG full pipeline** (4,013 test queries; chooser, margin and calibration fitted on the Charades train fold and
applied frozen; reranker feature from the 8B reranker on the 8B index's top 20; run `e4e6-final-didemo-ft9b-ft2b-8b-rerank8b-flash-groundthink-20261219-020805`)

| | top-1 video | VCMR R@1 0.5 | 0.7 | R@5 0.5 / 0.7 | R@10 0.5 / 0.7 |
|---|---|---|---|---|---|
| untuned WeMM-2B candidates (2026-12-16) | 72.96 | 40.74 | 21.60 | 66.31 / 37.85 | 76.92 / 40.22 |
| **tuned 9B + tuned 2B + 8B candidates** | **76.38** [75.0, 77.7] | **42.81** [41.3, 44.4] | **22.60** [21.3, 23.9] | 68.45 / 32.64 | 79.32 / 34.99 |

- Search alone: 73.01 top-1 video; the right video is in the 10 candidates for 95.54% of queries.
- In-video localisation is the limit here, not retrieval: SVMR R@1 54.85 / 28.98 with the margin (27.98 / 10.67 without).
- Calibration does not transfer well: IoU 0.5 AUROC 0.703 but ECE 0.140, so the Charades-fitted confidence is over-confident on DiDeMo.
- Hosted cost of this rerun: about 10 USD.

Published DiDeMo-FIG numbers (RELAY paper, Table 1): RELAY with margin 32.44 / 16.37, VideoSearch-R1 30.2 / 19.7; our
earlier run with untuned WeMM-2B candidates: 40.74 / 21.60.

### Clipstral (Mistral-Multimodal-Embed-1B) as first stage (2026-12-29)

1.24B dual encoder, 1024-d, Apache 2.0, bf16, revision `bfdaf7bd`. Zero-shot, first stage only: no reranker, hosted
verification or grounding was run. Code: `temporalseek/models/clipstral.py`; run on a laptop RTX 5060 (8 GB, peak VRAM
2.8 GB) with `scripts/run_queue.py`. Same protocol as the other embedders (1 fps, 448 px, 10 s windows, 5 s stride).

| 10 s windows | VCMR 0.5 r1 / r5 / r10 | VCMR 0.7 r1 / r5 / r10 | VR r1 / r10 | SVMR 0.5 / 0.7 |
|---|---|---|---|---|
| Charades-FIG test (3,720 queries) | 16.69 [15.5, 17.9] / 34.81 / 43.74 | 6.85 / 15.70 / 19.76 | 30.65 / 64.92 | 52.53 / 21.67 |
| Charades-FIG train fold 0 (3,117) | 19.22 [17.9, 20.6] / 37.99 / 46.36 | 8.31 / 17.48 / 21.62 | 34.94 / 67.08 | 51.17 / 21.72 |
| DiDeMo-FIG test (4,013) | 29.98 [28.5, 31.3] / 57.61 / 68.68 | 4.24 / 10.57 / 12.78 | 59.16 / 88.21 | 48.92 / 6.58 |

Clipstral minus the other untuned embedders, same queries and windows (paired bootstrap, 95% CI). The Clipstral and Qwen
indexes also hold one whole-video window for each of 156 Charades test videos of 10 to 20 s, the WeMM indexes do not. Against
WeMM, Clipstral is therefore scored without them: 16.96 / 6.91, top-1 video 30.73. (Corrected on 2026-12-30: the two WeMM rows
for Charades had compared different window sets, 0.05 to 0.27 points too low for Clipstral.)

| Test set | Against | VCMR r1 0.5 | VCMR r1 0.7 | top-1 video |
|---|---|---|---|---|
| Charades-FIG | Qwen3-VL-2B | +2.47 [+1.16, +3.71] | +0.99 [+0.13, +1.88] | +4.38 [+2.88, +5.81] |
| Charades-FIG | Qwen3-VL-8B | -0.65 [-1.91, +0.56] | -0.91 [-1.77, -0.05] | +0.03 [-1.42, +1.45] |
| Charades-FIG | WeMM-2B | -4.87 [-6.24, -3.60] | -2.69 [-3.55, -1.85] | -5.24 [-6.69, -3.79] |
| Charades-FIG | WeMM-9B | -6.99 [-8.36, -5.65] | -3.95 [-4.89, -3.04] | -8.01 [-9.54, -6.59] |
| DiDeMo-FIG | Qwen3-VL-8B | -4.56 [-6.18, -2.97] | -1.15 [-1.84, -0.50] | -6.88 [-8.30, -5.48] |
| DiDeMo-FIG | WeMM-2B | -9.10 [-10.67, -7.50] | -2.07 [-2.77, -1.37] | -9.62 [-11.06, -8.20] |
| DiDeMo-FIG | WeMM-9B | -12.81 [-14.43, -11.19] | -2.64 [-3.36, -1.94] | -13.08 [-14.48, -11.66] |

- On Charades-FIG it beats Qwen3-VL-2B and is level with Qwen3-VL-8B except at IoU 0.7; on DiDeMo-FIG it is the weakest
  embedder tested. WeMM-2B is ahead on both. What Clipstral adds to the fused search: second round below.
- Other windows, VCMR r1 0.5 / 0.7: Charades test 5 s 13.41 / 5.30, 20 s 5.59 / 1.24, 5+10+20 s 14.81 / 5.62;
  DiDeMo 5 s 20.21 / 12.76, 20 s 8.27 / 1.52, 5+10+20 s 21.13 / 10.17.
- Input ablation, the model card's video setting (16 frames per window, 224 px; frame count and size change together),
  VCMR r1 0.5 / 0.7, VR r1: Charades test 16.34 / 6.91, 29.01; train fold 18.45 / 7.80, 33.69; DiDeMo 29.98 / 4.88, 58.76.
  On equal windows top-1 video drops on Charades (test -1.72 [-2.82, -0.59], train fold -1.25 [-2.44, -0.06]); the one
  gain is DiDeMo at IoU 0.7 (+0.65 [+0.12, +1.17]).
- bf16 against fp32: full runs on 2026-12-31 in the second round below, no meaningful effect. The wrapper equals the official video
  path in fp32 (cosine 1.0000).
- Media: SHA-256 equal to the earlier indexes for all 2,668 Charades videos and 1,001 of 1,002 DiDeMo videos. The other
  (`61633889@N00_4627328527_812ddede5f`, 5 queries) decodes fully here; the earlier copy gave 77 frames for 88 s.
- Index build 41 / 42 / 48 min (Charades test / train fold / DiDeMo, three window lengths); query latency p50 6-7 ms, not comparable
  with the rows measured on other machines.

**Fine-tuning, first short test (2026-12-30).** `scripts/finetune_clipstral.py` uses the recipe of `finetune_embedder.py` (LoRA
rank 16, learning rate 1e-4, temperature 0.03, batch 32, one hard negative from the same video) with a gradient cache, so that
the full batch fits on 8 GB. The test ran 80 steps instead of 435 on the 1,200 of 4,004 training videos that are on the laptop
(2,795 queries), text and temporal towers only. Measured on train fold 0, which is held out; no test query was used. Run
`pilot-ft-trainfold0-clipstral-1b-20261230-045248`.

| Train fold 0 (3,117 queries), same 7,656 windows | zero-shot | after 80 steps | difference (95% CI) |
|---|---|---|---|
| VCMR r1, IoU 0.5 | 19.44 | 21.62 | +2.18 [+1.12, +3.21] |
| VCMR r1, IoU 0.7 | 8.44 | 9.18 | +0.74 [+0.03, +1.44] |
| top-1 video | 34.94 | 38.63 | +3.69 [+2.44, +4.88] |
| right video in the top 10 | 67.02 | 72.47 | +5.45 [+4.33, +6.54] |

- Tuning works for this model, but this is one run with one seed. WeMM-2B stays ahead on the same fold: top-1 video 39.43
  untuned, 44.66 tuned.
- The gain is mostly in finding the video. With the right video given, r1 at IoU 0.5 goes from 51.81 to 53.22 (+1.41 [+0.32, +2.50])
  and at IoU 0.7 it does not change measurably (21.91 to 21.50).
- 17.6 s per step, 24 min in total, peak VRAM 4.6 GB. A full run of 435 steps would take about 2.1 h, after downloading the other
  2,804 training videos (about 5 GB); done on 2026-12-31, see the second round below. The adapter (15 MB) is kept on the laptop because it is derived from Charades.

### Clipstral, second round (2026-12-31): fp32, hub correction, 16 frames, full fine-tuning, fusion

Question: Clipstral was expected to do better; is bf16 the reason? Answer: no. Fine-tuning and a correction for hub videos help;
16 instead of 10 frames per window help a little.
In the fused search, Qwen3-VL-8B no longer adds anything to the two tuned WeMM models; fine-tuned Clipstral does, on
Charades-FIG but not on DiDeMo-FIG. Everything ran on the laptop, without paid calls.
All differences are paired over the same queries and windows (bootstrap, 95% CI). For two evaluated runs, `scripts/compare_runs.py <run A> <run B>`
prints them; the last digit of an interval can move by about 0.05 with the random draw.

**fp32 against bf16**, 10 s windows. The published weights are stored in bf16, so fp32 only makes the arithmetic finer
(TF32 was switched off). Six pairs of full runs: three sets, each with 10 frames per window at 448 px and with 16 frames at 224 px.

| Set | VCMR r1 0.5, bf16 / fp32 | difference | VCMR r1 0.7, difference | top-1 video, difference |
|---|---|---|---|---|
| Charades-FIG test | 16.69 / 16.83 | +0.13 [-0.22, +0.48] | +0.22 [+0.03, +0.43] | +0.16 [-0.13, +0.46] |
| DiDeMo-FIG test | 29.98 / 30.18 | +0.20 [-0.15, +0.55] | +0.20 [+0.05, +0.35] | +0.17 [-0.12, +0.47] |
| Charades-FIG train fold 0 | 19.22 / 19.09 | -0.13 [-0.42, +0.16] | +0.00 [-0.22, +0.22] | -0.13 [-0.42, +0.19] |
| Charades-FIG test, 16 frames at 224 px | 16.34 / 16.26 | -0.08 [-0.46, +0.27] | -0.03 [-0.30, +0.24] | -0.27 [-0.62, +0.08] |
| DiDeMo-FIG test, 16 frames at 224 px | 29.98 / 29.78 | -0.20 [-0.62, +0.25] | -0.12 [-0.32, +0.07] | -0.25 [-0.60, +0.10] |
| Charades-FIG train fold 0, 16 frames at 224 px | 18.45 / 18.38 | -0.06 [-0.42, +0.29] | +0.10 [-0.16, +0.35] | -0.10 [-0.48, +0.29] |
| **All six pairs, 21,700 query results** | | **-0.02 [-0.17, +0.13]** | **+0.06 [-0.03, +0.15]** | **-0.06 [-0.20, +0.07]** |

- fp32 has no measurable effect: over all six pairs an effect of more than about 0.2 points on VCMR r1 can be ruled out in both directions.
- With 10 frames, both test sets show +0.2 at IoU 0.7 (12 queries gained and 4 lost on Charades-FIG, 9 and 1 on DiDeMo-FIG). It does not repeat on the train fold or with 16
  frames, and the right video in the top 10 moves the other way (-0.12 [-0.24, -0.01] over all pairs).
- Clip vectors: cosine 0.9994 mean, 0.9904 min over the 25,874 windows of Charades-FIG test; text 0.99996 mean. fp32 takes 3.2 times
  as long (3.47 against 1.08 s per video) and 5.4 GB of VRAM.
- Set-up check on the paragraph-to-video test of the Clipstral paper (DiDeMo, 1,002 videos, 16 frames, 224 px,
  `scripts/check_clipstral_didemo.py`): text to video 49.4 in bf16 and in fp32, paper 49.4; video to text 51.4 and 51.1, paper 51.8.
- Storing the vectors as fp16, as every index here does, leaves the first video unchanged for at least 99.9% of the captions.

**Why it lags.** The paper averages text-to-video and video-to-text; this project needs only the first. On Charades-FIG test Clipstral
and Qwen3-VL-8B are level from text to video (30.65 and 30.59), but from video to text Clipstral is at 37.48 against 29.01. Part of the gap is
hubness: on DiDeMo-FIG one video is ranked first for 42 queries (17 with Qwen3-VL-8B, 18 with WeMM-9B).

**Hub correction**, no training: s'(q, v) = s(q, v) - 0.75 * mean of the 50 largest similarities of video v to 9,000 training sentences of the
same dataset (no labels, no sentence or video of the evaluation set). Both settings were chosen on train fold 0.

| 10 s windows | VCMR r1 0.5 | VCMR r1 0.7 | top-1 video | right video in top 10 |
|---|---|---|---|---|
| Charades-FIG test | 16.69 -> 18.15, +1.45 [+0.78, +2.15] | 6.85 -> 7.55 | 30.65 -> 33.44, +2.80 [+1.85, +3.79] | 64.92 -> 68.47 |
| DiDeMo-FIG test | 29.98 -> 31.47, +1.50 [+0.87, +2.14] | 4.24 -> 4.44 | 59.16 -> 62.62, +3.46 [+2.47, +4.46] | 88.21 -> 90.11 |
| Charades-FIG train fold 0 | 19.22 -> 19.89, +0.67 [-0.06, +1.44] | 8.31 -> 8.92 | 34.94 -> 37.05, +2.12 [+1.03, +3.24] | 67.08 -> 70.32 |

- With a bank of 3,103 Charades sentences for both models, Qwen3-VL-8B gains nothing measurable on Charades (top-1 video +0.78 [-0.24, +1.83]
  on test, +0.03 [-1.03, +1.09] on the train fold).
- A bank from the wrong dataset helps much less: DiDeMo with Charades sentences, top-1 video +0.77 [-0.42, +1.89].
- Choosing the video with all windows (5, 10, 20 s) and the moment with 10 s windows adds to it. Without any training this gives
  VCMR r1 19.70 / 8.49 on Charades-FIG test and 32.30 / 4.49 on DiDeMo-FIG test.

**16 frames per 10 s window at 448 px** (as many as in the model's training; 10 otherwise, like the other embedders), bf16, no training, the same windows in both runs:

| Set | VCMR r1 0.5, 10 / 16 frames | difference | VCMR r1 0.7, difference | top-1 video, difference |
|---|---|---|---|---|
| Charades-FIG test | 16.96 / 17.69 | +0.73 [-0.08, +1.56] | +0.75 [+0.22, +1.29] | +0.86 [-0.05, +1.77] |
| DiDeMo-FIG test | 29.98 / 31.15 | +1.17 [+0.20, +2.17] | +0.55 [+0.10, +1.02] | +0.60 [-0.12, +1.37] |
| Charades-FIG train fold 0 | 19.44 / 20.02 | +0.58 [-0.35, +1.51] | +0.26 [-0.42, +0.90] | +0.13 [-0.83, +1.06] |
| **All three sets, 10,850 queries** | | **+0.85 [+0.32, +1.38]** | **+0.53 [+0.21, +0.84]** | **+0.55 [+0.06, +1.06]** |

- The image size matters, too: 448 px instead of 224 px (the model card's default), both with 16 frames, all three sets: VCMR r1 0.5 +1.35 [+0.73, +1.96],
  top-1 video +1.65 [+1.07, +2.28].
- With the hub correction as well (k 200, alpha 0.75, chosen on fold 0): VCMR r1 19.30 / 8.28, top-1 video 34.60 on Charades-FIG test and 33.07 / 4.83, 63.74 on DiDeMo-FIG test.
  Against Qwen3-VL-8B zero-shot (10 frames, no correction), VCMR r1 0.5 / top-1 video: +1.80 [+0.48, +3.12] / +4.06 [+2.55, +5.59] on Charades-FIG, -1.47 [-3.09, +0.15] / -2.14 [-3.56, -0.82] on DiDeMo-FIG.
- As the third model of the fused search it does not replace the version with all window lengths. Top-1 video on Charades-FIG test, zero-shot, no correction: 47.12 with 10 frames and
  47.50 with 16 frames when only 10 s windows are used, 47.93 with 10 frames and all windows (two WeMM models alone 46.99).
- An index takes 29 to 41 min for this one window length. Not tested: the fine-tuned model with 16 frames (it was trained on 10 frames per window).

**Full fine-tuning**: `scripts/finetune_clipstral.py`, 435 steps, 9,291 queries on all 4,004 training videos outside fold 0, text and temporal towers,
batch 32, seed 0; 2 h 5 min, peak VRAM 4.7 GB. One run, one seed. DiDeMo was not used for training.

| 10 s windows | VCMR r1 0.5 | VCMR r1 0.7 | top-1 video | right video in top 10 |
|---|---|---|---|---|
| Charades-FIG test | 16.69 -> 21.75, +5.05 [+3.98, +6.16] | 6.85 -> 9.41, +2.55 [+1.80, +3.33] | 30.65 -> 37.55, +6.91 [+5.70, +8.17] | 64.92 -> 72.66 |
| DiDeMo-FIG test | 29.98 -> 33.64, +3.66 [+2.62, +4.71] | 4.24 -> 4.98, +0.75 [+0.30, +1.22] | 59.16 -> 63.07, +3.91 [+2.87, +4.93] | 88.21 -> 90.63 |
| Charades-FIG train fold 0 | 19.22 -> 23.32, +4.11 [+2.86, +5.33] | 8.31 -> 10.14, +1.83 [+0.96, +2.66] | 34.94 -> 41.67, +6.74 [+5.36, +8.09] | 67.08 -> 76.23 |

- After tuning, the hub correction (now k 1000, alpha 0.25, chosen on fold 0) adds nothing on Charades-FIG test (top-1 video -0.03 [-0.56, +0.51]), but still
  helps on DiDeMo-FIG (+1.25 [+0.75, +1.77]).
- Against the others on equal windows, Charades-FIG test, VCMR r1 0.5 / top-1 video: Qwen3-VL-8B zero-shot +4.62 [+3.25, +5.99] / +7.07 [+5.51, +8.49];
  WeMM-2B zero-shot +0.30 [-1.08, +1.61] / +1.64 [+0.13, +3.09]; WeMM-9B zero-shot -1.83 [-3.23, -0.43] / -1.18 [-2.74, +0.32];
  WeMM-2B with the same tuning -4.09 [-5.48, -2.66] / -4.84 [-6.34, -3.36].
- The same on DiDeMo-FIG test: Qwen3-VL-8B zero-shot -0.90 [-2.52, +0.72] / -2.82 [-4.16, -1.40]; WeMM-2B zero-shot -5.43 [-7.05, -3.86] / -5.38 [-6.78, -4.06];
  WeMM-9B zero-shot -9.20 [-10.77, -7.60] / -9.29 [-10.62, -7.97]; WeMM-2B with the same tuning -7.05 [-8.62, -5.46] / -6.15 [-7.45, -4.81].
- Overlap check: no training video is in the test set or in fold 0 by name. By SHA-256 no test video, but 8 of the 1,334 fold-0 videos are identical to a training video.
  Without these 8 the gains on fold 0 are +4.10 and +6.68 instead of +4.11 and +6.74. 10 of the 3,720 test sentences also occur word for word in training.
- The adapter (15 MB) stays on the laptop because it is derived from Charades.

**Fused search** (z-scored sum as before, Clipstral with weight 0.5 and all windows), top-1 video / right video in top 10:

| Search models | Weights | Train fold 0 | Charades-FIG test | DiDeMo-FIG test |
|---|---|---|---|---|
| WeMM-9B-ft + WeMM-2B-ft + Qwen3-VL-8B (current) | 20.3B | 50.34 / 82.26 | 46.59 / 80.59 | 73.29 / 95.54 |
| WeMM-9B-ft + WeMM-2B-ft only | 12.1B | 50.63, +0.29 [-0.51, +1.12] / 82.23 | 46.99, +0.40 [-0.40, +1.16] / 80.43 | 73.26, -0.02 [-0.60, +0.55] / 95.41 |
| Clipstral zero-shot instead of Qwen3-VL-8B | 13.4B | 51.40, +1.06 [+0.13, +1.99] / 83.19 | 47.93, +1.34 [+0.51, +2.12] / 81.16 | 73.06, -0.22 [-0.92, +0.47] / 95.37 |
| same, with hub correction | 13.4B | 51.43, +1.09 [+0.16, +2.05] / 83.09 | 48.20, +1.61 [+0.78, +2.42] / 81.29 | 73.81, +0.52 [-0.20, +1.25] / 95.49 |
| **Clipstral-ft instead of Qwen3-VL-8B** | 13.4B | 52.33, +1.99 [+1.03, +2.92] / 83.67 | 48.15, +1.56 [+0.73, +2.37] / 81.67 | 73.21, -0.07 [-0.72, +0.60] / 95.49 |
| WeMM-2B-ft + Clipstral-ft | 4.0B | 50.11, -0.22 [-1.44, +1.06] / 81.91 | 45.16, -1.42 [-2.55, -0.32] / 78.76 | 70.57, -2.72 [-3.69, -1.77] / 94.67 |

- What a third model adds to the two tuned WeMM models, top-1 video on train fold 0 / Charades-FIG test / DiDeMo-FIG test: Qwen3-VL-8B -0.29 [-1.12, +0.51] / -0.40 [-1.16, +0.40] /
  +0.02 [-0.55, +0.60]; Clipstral-ft +1.70 [+0.87, +2.53] / +1.16 [+0.38, +1.88] / -0.05 [-0.67, +0.60]. Qwen3-VL-8B can be left out of the fused search.
- Differences in the table are against the current recipe. The weight of the two-model team (0.5) was chosen on train fold 0. There it was level with the recipe,
  on the test sets it is not. Against WeMM-9B-ft alone it is level on Charades-FIG (-0.30 [-1.61, +0.94]) and behind on DiDeMo-FIG (-1.82 [-2.97, -0.70]).
- Search only (no reranker, verifier or locator; best 10 s window of the first index in the chosen video), VCMR r1 on Charades-FIG test: current recipe 29.68 / 12.31,
  with Clipstral-ft 30.35 / 12.37, WeMM-2B-ft + Clipstral-ft 28.01 / 11.59.
- DiDeMo-FIG: the current recipe has 73.29 here and 73.01 in the recorded run. The queries that differ all have exactly equal scores of duplicate videos; here a tie counts as found, for every row.
- The gain needs the 5 and 20 s windows: with 10 s windows only, zero-shot Clipstral instead of Qwen3-VL-8B gives +0.54 [-0.32, +1.34] on Charades-FIG test.
- Reproduce with `embed_queries.py` (with `--bank 9000` for the correction) and `make_video_candidates.py` (`--fuse-bank-qemb`, `--bank-k 50 --bank-alpha 0.75`); runs `*-videocands-f9f2hclipft-*`,
  `*-f9f2hclipbank-*`, `*-f2clipft-*`.

**End to end on saved answers**, Charades-FIG test. The ten candidates per query are those of the current recipe, so no new hosted call was needed; the fused score in the video
chooser is new, and chooser, margin and confidence are fitted again on the train fold.

| Search score in the chooser | VCMR R@1 0.5 | VCMR R@1 0.7 | top-1 video |
|---|---|---|---|
| current recipe (reproduces the recorded run) | 35.40 | 24.65 | 51.48 |
| WeMM-9B-ft + WeMM-2B-ft only | 35.65, +0.24 [-0.24, +0.70] | 24.76, +0.11 [-0.30, +0.51] | 51.69, +0.22 [-0.32, +0.75] |
| Clipstral zero-shot instead of Qwen3-VL-8B | 35.73, +0.32 [-0.24, +0.89] | 24.76, +0.11 [-0.38, +0.56] | 52.04, +0.56 [-0.08, +1.21] |
| same, with hub correction | 35.91, +0.51 [-0.05, +1.08] | 24.92, +0.27 [-0.22, +0.73] | 52.39, +0.91 [+0.24, +1.56] |
| **Clipstral-ft instead of Qwen3-VL-8B** | 36.13, +0.73 [+0.16, +1.29] | 25.00, +0.35 [-0.13, +0.83] | 52.66, +1.18 [+0.51, +1.83] |
| Clipstral-ft added to the recipe | 35.70, +0.30 [-0.19, +0.81] | 24.68, +0.03 [-0.40, +0.43] | 52.12, +0.65 [+0.05, +1.21] |

- Part of the gain comes from leaving out Qwen3-VL-8B. Clipstral-ft against the two WeMM models alone: VCMR R@1 0.5 +0.48 [-0.03, +0.97], 0.7 +0.24 [-0.19, +0.67], top-1 video +0.97 [+0.35, +1.56].
- On the train fold (cross-fitted chooser, 1,200 queries), top-1 video is 53.83 now, 54.17 with the two WeMM models only, and 54.58 with Clipstral-ft, instead of or in addition to Qwen3-VL-8B. The variant without the 8B model is preferred because it is simpler.
- **35.40 / 24.65 stays the number to quote** until the new candidate lists are verified. Missing answers for the Clipstral-ft team: 5,646 of 37,200 test candidates and
  1,865 of 12,000 on the train fold. At the recorded 0.00035 to 0.0004 USD per call this is about 2.70 USD, plus new locator calls, at most 4 USD in total. The reranker is not needed again: it has
  no score for 23.5% of the new candidates, against 17.2% of the current ones, and the chooser already handles missing scores.
- The spans are slightly pessimistic for the new variants: with Clipstral-ft, 312 of the first videos have no saved locator answer (218 now) and use the verification span or the best window. For 40 of them (14 now)
  the video is right.

### Hosted pipeline (2026-12-13): verification, video choice, reasoning grounder, boundary margin

No training. Everything below is fitted on train fold 0 (3,117 queries, 1,334 videos, disjoint from test) and applied
frozen to the Charades-FIG test set (3,720 queries). Hosted model: `qwen3.8-27b` via Vultr Serverless Inference, frames
at 2 fps, max side 448, each frame preceded by its timestamp, JSON-schema output.

Pipeline: 8B embedder top 20 windows -> 8B reranker -> **verify** the top 5 videos (one call per video, P(yes) from
token log-probabilities, no reasoning) -> **choose** the video with a logistic model over reranker and verification
features -> **ground** in the chosen video (one call, reasoning effort low) -> widen the span by a fixed **margin**.

| Test, 3,720 queries | top-1 video | VCMR R@1 0.5 | VCMR R@1 0.7 | R@5 0.5 / 0.7 | R@10 0.5 / 0.7 |
|---|---|---|---|---|---|
| GPU pipeline 2026-12-11 (8B rerank + local 8B grounder) | 43.84 | 24.22 | 12.28 | 44.19 / 29.49 | 52.37 / 35.94 |
| Hosted, without margin | 46.18 | 16.91 | 6.80 | 41.45 / 26.67 | 49.68 / 33.79 |
| Hosted, margin 2.0 s before / 2.25 s after, single grounded span | 46.18 | 31.10 (CI 29.7-32.6) | 20.62 (CI 19.4-21.9) | 43.06 / 31.91 | 51.10 / 38.60 |
| **Hosted, margin, grounded spans for all 5 candidates** | **46.18** | **31.10** (CI 29.7-32.5) | **20.59** (CI 19.3-21.8) | **48.49 / 32.88** | **54.81 / 41.42** |

- Train fold (cross-fitted video choice): VCMR R@1 31.76 / 21.94, so no sign of overfitting to the train fold.
- SVMR (right video given), test: 69.57 / 47.66, mIoU 61.37 with the margin; 33.66 / 13.58 without. The reasoning
  grounder marks the core of the action; the annotations are longer. The margin was fitted on the train fold only.
  RELAY reports the same effect and notes that such a margin fits the annotation convention rather than improving
  grounding, so both rows are reported.
- Video choice: top-1 video 43.84 -> 46.18 on test (paired bootstrap CI of the gain +1.5 to +3.1). Candidate AUROC 0.90.
  P(yes) alone is worse than the reranker order (42.15); it only helps combined with the reranker scores.
- Author-reported numbers on the same benchmark, not rerun here: RELAY 21.37 / 14.84 with margin (24.46 at 0.5 with
  verification), VideoSearch-R1 (trained) 13.4 / 8.2, SQuiDNet (trained) 2.61 / 0.94.
- E6 on the final answer (logistic + isotonic on train fold, frozen): tIoU 0.5 base rate 31.1%, AUROC 0.755, ECE 0.024,
  Brier 0.177, accuracy at 20% coverage 61.8%, at 50% coverage 46.9%. Risk targets -> test coverage, test risk:
  0.5 -> 49.4%, 0.53; 0.4 -> 28.4%, 0.42; 0.3 -> 13.3%, 0.34; 0.2 -> 4.7%, 0.26. tIoU 0.7: AUROC 0.741, ECE 0.023.
- Cost per query on test: 5.1 verification calls + 1.5 grounding calls (the ground-truth-video call is only for SVMR),
  about 8,000 input tokens per call; about 0.008 USD per query in total.
- Run dirs: `e1-charades-fig-qwen3vl-emb-8b-verify-qwen3.8-27b-top5-*`, `e5-videochoice-emb8b-rerank8b-verify27b-*`,
  `e1-charades-fig-qwen3vl-emb-8b-api-qwen3.8-27b-chosen-think-*`, `e4e6-final-emb8b-rerank8b-verify27b-groundthink-*`
  (train-fold equivalents start with `e5-charades-fig-trainfold0-`).

Development findings on the train fold (small samples, used only to choose the recipe):

- Hosted grounders, 100 queries, right video given, JSON forced: `qwen3.8-27b` 52.0 / 26.0, `qwen4-35b-a3b` 40.0 / 22.0,
  `mimo-v2.6-pro` 40.0 / 18.0; `glm-5.3-flash` and `minimax-m3.1-flash` returned nothing parseable. Without the JSON
  schema `qwen3.8-27b` answers in prose (17% unparseable). Sending the video file instead of frames gave unusable answers.
- Per-video notes + text-only listwise ranking (RELAY's ranking step), 200 queries: no gain over the 8B reranker order
  (47.5% top-1 video; notes order 42.5-47.5%, RRF fusion 46.5-47.5% across four ranker models). Dropped.
- Reasoning makes the yes/no verification all-or-nothing (AUROC 0.652 vs 0.706 without), so verification runs without
  reasoning and grounding with it.
- Hubness correction with a query bank (RELAY): at most +0.7 top-1 video on the train fold for the 8B embedder. Dropped.
  For zero-shot Clipstral it helps (+2.8 to +3.5 on the test sets, 2026-12-31, see the second round of Clipstral).
- Video-level search on the saved index (queries embedded on CPU): the right video is in the top 20 videos for 78.3% of
  test queries, against 64.3% in the 5 videos verified now. Screening test in progress.

### Hosted pipeline follow-ups (2026-12-13)

**Ranked list.** The verification calls already return a span for each of the 5 candidate videos. Adding those spans
(margin 1.5 s, recipe chosen on the train fold by R@5) to the list lifts test R@5 from 43.06 / 31.91 to 48.49 / 32.88
and R@10 from 51.10 / 38.60 to 54.81 / 41.42 at no extra cost (`e4e6-final-...-multispan-*`).

**E5, call budget for verification (CPU analysis of saved outputs, `e5-hosted-policy-*`).** Spans are the verification
call's own (margin 2.0 s), so every row costs exactly its verification calls.

| Test | calls / query | top-1 video | VCMR R@1 0.5 / 0.7 |
|---|---|---|---|
| fixed, verify 1 video | 1 | 44.54 | 27.77 / 14.33 |
| fixed, verify 2 | 2 | 45.73 | 28.55 / 14.73 |
| fixed, verify 3 | 3 | 45.91 | 28.60 / 14.62 |
| fixed, verify 5 | 5 | 46.18 | 28.74 / 14.78 |
| adaptive: stop at first P(yes) >= 0.7 | 1.47 | 45.27 | 28.28 / 14.49 |
| adaptive: stop at first P(yes) >= 0.8 | 1.74 | 45.81 | 28.63 / 14.65 |

Early stopping reaches the 5-call accuracy with 1.74 calls, but a fixed budget interpolated to the same number of
calls gives 28.35, so the adaptive gain is +0.3 and inside the CI (27.2-30.0). Same conclusion as the GPU cascade:
no measurable benefit from the adaptive policy over a fixed budget.

**E6, constructed no-match test (`e6-nomatch-*`).** Negative = same query with its ground-truth video removed from the
candidates (not human-validated). Test: AUROC present vs absent 0.667, AUPRC 0.665; correctly answerable vs absent
0.803. Thresholds from the train fold: target false-accept 5% -> test 5.7% (accepts 36.1% of answerable queries),
10% -> 13.1% (54.5%), 20% -> 23.7% (70.0%).

**E2, notes as a text retrieval channel (`*-e2-notes-retrieval-*`).** One hosted call per video writes structured
notes from frames only (2,668 videos, about 3.3 USD); events are embedded with `qwen3-embedding-4b` and fused with the
visual video ranking by weighted RRF (weight 0.5, k 10, fitted on the train fold).

| Test, video recall | r1 | r5 | r10 | r20 | r50 |
|---|---|---|---|---|---|
| visual (8B embedder, best window) | 34.76 | 60.16 | 69.76 | 78.33 | 88.95 |
| notes text only | 17.53 | 36.53 | 46.75 | 57.37 | 72.28 |
| fused | 32.31 | 61.40 | 71.61 | 80.03 | 89.65 |

Helps recall at depth 5-20 by 1.2-1.9 points, costs 2.5 at rank 1. Useful only for candidate generation.

**Deeper candidates / no reranker (dev, 300 train-fold queries, cross-validated).** Verification at 1 fps on the top 20
first-stage videos: without any reranker, top-1 video goes 34.7 -> 43.3 (top 10 screened), against 46.3 for the 8B
reranker; with the reranker plus 20 screened videos 47.0 (top-3 63.3). The hosted model can nearly replace the GPU
reranker, but deeper candidates do not raise rank 1. Full run below.

**E7, event checks (dev, 400 train-fold queries, `*-e7-checks-*`).** A planner call splits the query into 4.8 atomic
statements on average; one call per candidate video answers each with a probability. As extra evidence for the video
chooser: 47.25 top-1 with the checks against 47.5 without (reranker alone 45.5); AUROC of the mean check score 0.686
against 0.714 for the single yes/no verification. No gain, so no full run. Hard-negative subsets were not built.

**No-GPU pipeline, full test run (`e4e6-final-nogpu-screen10-groundthink-*`).** Same recipe without the visual
reranker: 8B embedder top 10 videos -> hosted verification of all 10 at 1 fps -> video choice (logistic model over
first-stage and verification features, fitted on 1,200 train-fold queries) -> reasoning grounding at 2 fps -> margin
(2.25 s before / 2.5 s after, fitted on the train fold). At query time this needs only a CPU (query embedding, about
2.6 s) and the hosted model.

| Test, 3,720 queries | top-1 video | VCMR R@1 0.5 | VCMR R@1 0.7 | R@5 0.5 / 0.7 | R@10 0.5 / 0.7 |
|---|---|---|---|---|---|
| First stage only (8B embedder, best window) | 34.76 | | | | |
| With 8B reranker (main hosted pipeline) | 46.18 | 31.10 (CI 29.7-32.5) | 20.59 (CI 19.3-21.8) | 48.49 / 32.88 | 54.81 / 41.42 |
| **No reranker, 10 videos screened** | **42.55** | **28.92** (CI 27.5-30.4) | **19.33** (CI 18.1-20.6) | **44.92 / 30.08** | **52.72 / 36.88** |
| No reranker, without margin | 42.55 | 15.67 | 6.45 | 39.84 / 23.33 | 47.66 / 29.09 |

- Screening lifts top-1 video from 34.76 to 42.55 (paired CI of the gain +6.6 to +8.9); the right video is among the
  10 candidates for 69.8% of queries. Verification P(yes) alone gives 38.82, so the first-stage scores still matter.
- Dropping the GPU reranker costs 3.6 points of top-1 video and about 2.2 / 1.3 points of VCMR R@1. With the right
  video given, grounding is unchanged (SVMR 70.00 / 47.31).
- Train fold (cross-fitted, 1,200 queries): 28.17 / 18.75, top-1 video 43.5.
- Calibration is weaker than in the main pipeline: tIoU 0.5 AUROC 0.724, ECE 0.046; risk target 0.5 -> 41.2% coverage
  at 0.54 risk, 0.4 -> 23.9% at 0.47.
- Cost: 10 verification calls at 1 fps plus 1.3 grounding calls, about 0.008 USD per query.

**Rerun of the RELAY recipe (`relay-rerun-*`, `scripts/score_relay.py`).** RELAY (arXiv 2611.29877) has no public
code, so the recipe was rebuilt from the paper with our prompts and the same hosted model (`qwen3.8-27b`) for notes,
ranking, verification and grounding: Qwen3-VL-Embedding-2B frame embeddings, best frame per video, query-bank
correction (top 20, weight 0.75, test queries as the bank), top 10 videos -> one listwise call over per-video notes ->
RRF (k 60) with the search order -> one grounding call on the top video -> fixed 2 s margin; optional verification of
the top 3 in order. Differences from the paper: frames indexed at 1 fps instead of 2 fps (CPU build, 20.7 h), no
second refinement call, grounding at 2 fps with low reasoning effort (the same grounding call as our pipeline).

| Test, 3,720 queries | top-1 video | VCMR R@1 0.5 | VCMR R@1 0.7 | Paper (top-1 / 0.5 / 0.7) |
|---|---|---|---|---|
| Search only (2B frames) | 23.58 | | | |
| + query bank | 25.67 | | | |
| Notes order only | 36.24 | | | 32.04 / 20.22 with margin / - |
| RELAY (fused), no margin | 31.99 (CI 30.5-33.4) | 12.20 (CI 11.1-13.2) | 4.97 (CI 4.2-5.7) | 32.77 / 11.75 / 5.38 |
| RELAY + 2 s margin | 31.99 | 21.59 (CI 20.3-22.9) | 15.08 (CI 14.0-16.2) | 32.77 / 21.37 / 14.84 |
| RELAY + verification, no margin | 35.54 (CI 34.0-37.0) | 13.68 (CI 12.5-14.8) | 5.67 (CI 4.9-6.4) | |
| RELAY + verification + margin | 35.54 | 24.14 (CI 22.7-25.5) | 16.67 (CI 15.4-17.8) | 36.83 / 24.46 / - |
| **TemporalSeek hosted pipeline (margin fitted on train)** | **46.18** | **31.10** (CI 29.7-32.6) | **20.62** (CI 19.4-21.9) | |
| TemporalSeek, no GPU at query time | 42.55 | 28.92 (CI 27.5-30.4) | 19.33 (CI 18.1-20.6) | |

- The rerun lands within about 1 point of every published RELAY number, so the published figures hold under our
  harness and the comparison is like for like in the hosted model, the test set and the metric code.
- Against the strongest RELAY variant (verification + margin) the hosted pipeline is ahead by 10.64 points of top-1
  video and 6.96 / 3.95 points of VCMR R@1, with non-overlapping intervals. The gap is in
  video choice: first stage (8B window embeddings 34.76 vs 2B frames 25.67), the visual reranker and the fused
  verification score.
- Unlike in the paper, the notes order alone (36.24) beats the RRF fusion (31.99) here; the fused order was
  kept because it is the published recipe.
- The right video is in RELAY's 10 candidates for 60.00% of queries (paper 62.42).
- Cost of the rerun: about 12 USD of hosted calls (notes were reused from E2).

**Cheaper hosted model, full run (`e4e6-final-emb8b-rerank8b-verifyflash-groundthink-*`).** The whole hosted pipeline
rerun with `qwen3.8-flash-next` (0.10 / 0.20 USD per million input / output tokens, against 0.15 / 1.00 for
`qwen3.8-27b`) for verification and grounding. Same recipe, same candidates, everything refitted on the train fold
(video choice, margin 2.0 s before / 2.0 s after, calibration) and applied frozen to test.

| Test, 3,720 queries | top-1 video | VCMR R@1 0.5 | VCMR R@1 0.7 | R@5 0.5 / 0.7 | R@10 0.5 / 0.7 | USD per query |
|---|---|---|---|---|---|---|
| `qwen3.8-27b` | 46.18 | 31.10 (CI 29.7-32.5) | 20.59 (CI 19.3-21.8) | 48.49 / 32.88 | 54.81 / 41.42 | about 0.008 |
| **`qwen3.8-flash-next`** | **46.56** (CI 44.9-48.2) | **31.61** (CI 30.2-33.0) | **21.45** (CI 20.1-22.8) | **50.35 / 36.99** | **55.56 / 43.76** | about 0.004 |
| `qwen3.8-flash-next`, without margin | 46.56 | 18.76 (CI 17.6-20.1) | 7.53 (CI 6.7-8.4) | 42.07 / 27.23 | 49.97 / 34.09 | |

- The two models are level at rank 1 (differences inside the intervals); the cheaper model costs about half per query.
  Rank 5 and 10 at tIoU 0.7 are 2-4 points higher with the cheaper model.
- Video choice: 43.84 -> 46.56 (paired CI of the gain +1.9 to +3.5). P(yes) alone gives 44.76, against 42.15 for
  `qwen3.8-27b`: the cheaper model's yes/no score separates videos better (candidate AUROC 0.80 vs about 0.72 alone).
- SVMR (right video given): 70.03 / 48.76 with the margin, 37.45 / 15.03 without. Train fold: VCMR 33.30 / 23.29.
- Calibration: tIoU 0.5 AUROC 0.763, ECE 0.017, accuracy at 20% coverage 65.1%, at 50% 48.7%. Risk targets -> test
  coverage, test risk: 0.5 -> 54.7%, 0.535; 0.4 -> 38.3%, 0.46; 0.3 -> 19.4%, 0.35; 0.2 -> 6.2%, 0.26.
  tIoU 0.7: AUROC 0.737, ECE 0.022. Coverage at each target is higher than with `qwen3.8-27b`; the targets are still
  missed by 3-6 points.
- Model choice was made on 300 train-fold queries before the full run: verification AUROC 0.761 vs 0.718, top-1 video
  49.7 vs 48.0, span correct with the right video given 70.0 / 52.7 vs 67.3 / 47.0 (with margin).
- Cost of the full run (train fold + test): about 37 USD.

**Small tests that did not change the recipe (2026-12-14).**

- Head-to-head comparison of the two best candidate videos in one call (400 train-fold queries): 47.4% top-1 video
  with or without it at 2 fps, worse at 1 fps (45.1). Dropped.
- Two first-stage embedders together (8B windows + 2B frames, z-scored sum, weight 0.25, not fitted): test video
  recall r1 / r10 / r20 34.76 / 69.76 / 78.33 -> 36.56 / 71.05 / 80.05. Small gain; a fitted version needs a 2B frame
  index of the train videos.
- Query instruction for the 8B embedder (train fold, video recall r1 / r10): default 36.77 / 70.71; RELAY's
  instruction 37.34 / 71.41; a longer instruction naming actions, appearance and objects 37.57 / 71.99. Inside the
  noise, so the default stays.
- Verification scores of both hosted models together in the video chooser: 46.72 top-1 video against 46.56 with
  `qwen3.8-flash-next` alone (paired CI of the difference -0.3 to +0.6). Dropped.

**WeMM-Embedding-2B as first stage (`e1-charades-fig-wemm-emb-2b-*`, `temporalseek/models/wemm.py`).** The blueprint's
alternative embedder, 10 s ordered-frame clips at 1 fps, same protocol as E1. The index was built on the CPU server
(1,334 videos, 7,315 clips, 7.6 h, bfloat16; 0.1 s per query).

| First stage, 10 s windows (test) | VCMR 0.5 r1 / r5 / r10 / r100 | VCMR 0.7 r1 / r5 / r10 / r100 | VR r1 / r5 / r10 / r100 | SVMR 0.5 r1 / 0.7 r1 |
|---|---|---|---|---|
| Qwen3-VL-Embedding-2B | 14.22 / 31.72 / 39.03 / 64.62 | 5.86 / 14.87 / 18.01 / 29.01 | 26.26 / 49.44 / 59.81 / 89.30 | 51.02 / 20.65 |
| Qwen3-VL-Embedding-8B | 17.34 / 37.07 / 45.67 / 68.52 | 7.77 / 16.51 / 20.27 / 30.08 | 30.62 / 56.75 / 67.31 / 92.61 | 52.61 / 21.64 |
| **WeMM-Embedding-2B** | **21.83 / 42.23 / 50.73 / 73.09** | **9.60 / 18.60 / 22.50 / 31.61** | **35.97 / 60.67 / 69.62 / 94.41** | **56.80 / 22.66** |
| (reference) 8B embedder multi-scale + 8B reranker on top 20 | 21.85 / 43.87 / 51.75 / 74.97 | 8.23 / 26.37 / 32.74 / 52.15 | 43.84 (top-1 video) | |

- The 2B WeMM embedder alone, with no reranker, equals the 8B embedder plus 8B reranker at rank 1 (21.83 / 9.60 vs
  21.85 / 8.23) and is 4.5 / 1.8 points above the 8B embedder on the same windows. It needs no GPU.
- Video recall, 8B multi-scale windows and WeMM-2B together (z-scored sum, equal weight, not fitted), test
  r1 / r5 / r10 / r20: 8B 34.76 / 60.16 / 69.76 / 78.33; WeMM-2B 35.97 / 60.70 / 69.62 / 78.58; both
  38.74 / 63.95 / 73.74 / 82.39. The two embedders make different mistakes, so the right video is in the top 10 four
  points more often.
- Train fold 0 (3,117 queries, 1,334 videos), same index settings: WeMM-2B VCMR r1 23.71 / 10.56, VR r1 39.43,
  r10 71.74. Fusion weight for WeMM in the z-scored sum, video r1 / r10 on the train fold: 0.5 41.77 / 74.11,
  1.0 41.80 / 74.88, 2.0 40.71 / 74.69. Equal weight is kept.

**Hosted pipeline on WeMM-2B + 8B embedder candidates, no reranker
(`e4e6-final-wemm2b-emb8b-screen10-flash-groundthink-*`).** Top 10 videos of the fused first stage, each verified by
`qwen3.8-flash-next` at 1 fps, video chooser fitted on 1,200 train-fold queries (5-fold cross-fit), reasoning grounder
at 2 fps in the chosen video, margin 2.0 / 2.0 fitted on train. Test, 3,720 queries:

| Pipeline (test) | top-1 video | VCMR 0.5 r1 / r5 / r10 | VCMR 0.7 r1 / r5 / r10 |
|---|---|---|---|
| 8B embedder top 10, no reranker | 42.55 | 28.92 / - / - | 19.33 / - / - |
| WeMM-2B top 10, no reranker, no other index | 43.12 [41.5, 44.7] | 29.70 [28.2, 31.2] / 47.58 / 56.24 | 20.48 [19.2, 21.7] / 32.85 / 39.14 |
| **WeMM-2B + 8B embedder top 10, no reranker** | **44.97** [43.4, 46.6] | **30.78** [29.3, 32.3] / 50.08 / 59.52 | **21.37** [20.0, 22.6] / 34.14 / 40.91 |
| 8B embedder top 20 + 8B reranker (main recipe) | 46.56 | 31.61 / 50.35 / 55.56 | 21.45 / 36.99 / 43.76 |

- The chooser lifts top-1 video from 38.74 to 44.97 (gain CI +5.2..+7.3); the right video is among the 10 candidates
  for 73.74% of queries. Train cross-fit: 42.42 to 48.75, VCMR 31.83 / 23.00.
- Adding the 2B WeMM index to the first stage replaces most of what the 8B reranker gives: within 0.8 / 0.1 points of
  the main recipe at rank 1, and ahead at r10 for IoU 0.5 (59.52 vs 55.56) because ten videos are screened instead of five.
- Single span 30.81 / 21.37; without the margin 18.15 / 7.31; SVMR in the chosen video 70.03 / 48.76.
- Calibration (test, IoU 0.5): AUROC 0.755, ECE 0.028, accuracy at 20% / 50% coverage 64.5 / 46.5.
- The provider's media gateway refused 17 of 38,177 test verification calls (400, "Failed to fetch media" /
  `media_processing_failed`) after three attempts each, spread over 15 videos. Those candidates are scored as
  unverified (`p_yes_missing`); the list is in `/root/logs/media_rejected.log` on the server. `hosted.py` retries
  these errors and `run_grounding_api.py` records and skips a call that keeps failing.
- Hosted cost of this run: about 8 USD (4.3 train verification, 2.4 new test verification on top of cached calls,
  1.1 grounding).

**Where the main pipeline fails, by query (flash main recipe, test).** By the dataset's `fig_desc_score` quintile
(low to high), top-1 video / right video in the reranker's top 5: 35.3 / 48.8, 33.3 / 51.3, 40.5 / 59.6, 51.4 / 74.9,
72.2 / 86.8. By query length in words: 5-12 31.0 / 50.8, 12-15 40.1 / 57.5, 15-18 47.7 / 67.3, 18-46 64.3 / 79.2.
Short, generic queries are the ones the first stage loses; I have not hand-checked the score itself.

**WeMM-2B candidates alone (`e4e6-final-wemm2b-screen10-flash-groundthink-*`).** Same pipeline with the 2B index as
the only local model: top-1 video 35.97 to 43.12 with the chooser (gain CI +6.2..+8.1), VCMR r1 29.70 / 20.48 on
test (train cross-fit 30.83 / 22.25, top-1 46.33); single span r5 45.48 / 30.56; calibration AUROC 0.750, ECE 0.021
at IoU 0.5. This is 1.9 / 1.0 points under the main recipe with no GPU anywhere in the pipeline (2B embedder on CPU
plus the hosted model), about 0.004 USD per query. Hosted cost of the run: about 5 USD.

**DiDeMo-FIG, first stage (`e1-didemo-fig-wemm-emb-2b-*`).** WeMM-2B index of the 1,002 test videos (10 s windows,
1 fps), 4,013 queries, nothing fitted on DiDeMo: VCMR 0.5 r1 / r5 / r10 / r100 39.07 / 69.62 / 79.04 / 93.07;
0.7 6.30 / 12.88 / 14.40 / 16.90; VR 68.78 / 90.41 / 93.82 / 99.15; SVMR 55.79 / 8.50. Video retrieval is far easier
here than on Charades-FIG (r1 68.8 vs 36.0); the fixed 10 s window is what holds IoU 0.7 down.

**DiDeMo-FIG, full hosted pipeline, transfer (`e4e6-final-didemo-wemm2b-screen10-flash-groundthink-*`).** WeMM-2B
top 10 videos, `qwen3.8-flash-next` verification at 1 fps, then the video chooser, the 2.0 / 2.0 s margin and the
confidence model exactly as fitted on the Charades-FIG train fold. Nothing was fitted or tuned on DiDeMo. Test,
4,013 queries, 1,002 videos:

| DiDeMo-FIG test | top-1 video | VCMR 0.5 r1 / r5 / r10 | VCMR 0.7 r1 / r5 / r10 | SVMR 0.5 / 0.7 |
|---|---|---|---|---|
| WeMM-2B first stage, 10 s windows | 68.78 | 39.07 / 69.62 / 79.04 | 6.30 / 12.88 / 14.40 | 55.79 / 8.50 |
| **Full pipeline, Charades-fitted, frozen** | **72.96** [71.6, 74.3] | **40.74** [39.3, 42.3] / 66.31 / 76.92 | **21.60** [20.3, 22.9] / 37.85 / 40.22 | 54.82 / 28.98 |

- The Charades-fitted chooser transfers: top-1 video 68.50 to 72.96 (gain CI +3.5..+5.5), candidate AUROC 0.97.
  P(yes) alone would lower it to 65.99, so the fitted combination with the first-stage score is what carries over.
- The gain over the first stage is at IoU 0.7 (6.30 to 21.60). At IoU 0.5 it is small (39.07 to 40.74): the grounder
  is weaker here than on Charades (SVMR 54.82 / 28.98 against 70.03 / 48.76; without the margin 27.93 / 10.67).
  DiDeMo moments are annotated on a 5 s grid in longer clips (about 14,000 prompt tokens per grounding call against
  7,700), and the margin was fitted for Charades boundaries.
- The confidence model does not transfer as well as the chooser: IoU 0.5 AUROC 0.707, ECE 0.072 (Charades test
  0.750 / 0.021). The risk thresholds frozen from Charades give risk 0.53 / 0.49 / 0.46 / 0.34 at targets
  0.5 / 0.4 / 0.3 / 0.2, so the lower-risk operating points are not met on the new dataset. Calibration needs a small
  in-domain set; I did not fit one.
- Single span r5 70.62 / 28.43; the multi-span list variant chosen on Charades trades r5 at 0.5 for r5 at 0.7.
- Hosted cost about 27 USD (21.3 verification of 40,378 calls, 6.0 grounding), about 0.007 USD per query: DiDeMo
  videos take roughly twice the tokens per call. One restart was needed after a provider 500 error; hosted steps are
  now retried at the job level.

**Combined chooser: fused candidates plus the reranker scores already computed
(`scripts/fit_video_choice_combined.py`, `e4e6-final-wemm2b-emb8b-rerank8b-flash-groundthink-*`).** Candidates are the
top 10 videos of the WeMM-2B + 8B first stage; the chooser gets the fused-stage features, the 8B reranker's score
and rank for a candidate where the reranker saw it (missing flag otherwise), and the 2 fps verification P(yes) for
the reranker's top 5. Fitted on 1,200 train-fold queries, 5-fold cross-fit, frozen for test. No new index and almost
no new hosted calls (under 0.2 USD).

| Charades-FIG test | top-1 video | VCMR 0.5 r1 / r5 / r10 | VCMR 0.7 r1 / r5 / r10 |
|---|---|---|---|
| Main recipe (8B embedder + 8B reranker, top 5 verified) | 46.56 | 31.61 / 50.35 / 55.56 | 21.45 / 36.99 / 43.76 |
| Fused candidates, no reranker | 44.97 | 30.78 / 50.08 / 59.52 | 21.37 / 34.14 / 40.91 |
| **Fused candidates + reranker features (current best)** | **47.85** [46.3, 49.4] | **32.85** [31.3, 34.4] / 50.83 / 60.24 | **22.82** [21.5, 24.1] / 34.70 / 41.80 |

- Over the fused-only chooser on the same candidates: top-1 video +2.88 (CI +2.07..+3.66). Train cross-fit 49.50,
  VCMR 32.83 / 23.67.
- Calibration (test, IoU 0.5): AUROC 0.770, ECE 0.018, accuracy at 20% / 50% coverage 68.8 / 49.4.
- A first version of this script scored 55.0 top-1: the verification files also hold the ground-truth video's span
  (kept for SVMR), and a "second verification present" feature leaked the label for videos outside the reranker's
  top 5. The second-pass P(yes) is now read only for the reranker's top videos (`--top2`). The earlier choosers
  never read outside their own candidate list, so they are not affected. This guard was not enough for the run of
  2026-12-19, see "Correction" in the GPU phase section.
- Screening 20 fused candidates instead of 10 (`e4e6-final-wemm2b-emb8b-rerank8b-flash-screen20-groundthink-*`)
  does not help: the right video is among the candidates for 82.39% of test queries instead of 73.74%, but the
  chooser ends at top-1 47.77 and VCMR 32.82 / 22.77 (10 candidates: 47.85, 32.85 / 22.82). The extra videos sit at
  ranks 11-20 where the verifier cannot separate them from the nine or more look-alikes ahead of them. Cost 13 USD;
  the 10-candidate recipe stays.
**WeMM-Embedding-4B first stage (`e1-charades-fig-wemm-emb-4b-*`).** Same windows and frames as the 2B index, built
on the CPU server in 14.7 h (about 7 s per clip, 0.35 s per query). Test: VCMR 0.5 r1 / r5 / r10 / r100
22.88 / 44.30 / 52.88 / 74.92; 0.7 10.48 / 19.78 / 23.76 / 32.39; VR 37.31 / 62.47 / 71.94 / 95.08; SVMR 57.82 / 23.36.
Against the 2B: +1.1 / +0.9 VCMR r1 and +1.3 video r1 for twice the model. Fused with the 8B multi-scale index
(z-scored sum, equal weight), video r1 / r10 / r20: 39.68 / 74.92 / 82.69 (2B + 8B: 38.74 / 73.74 / 82.39);
4B + 2B: 38.36 / 72.31 / 81.42, so two WeMM sizes add less than WeMM plus the Qwen embedder.

- Train fold 0 with the 4B: VCMR r1 24.54 / 10.52, VR r1 40.20, r10 73.05 (2B: 23.71 / 10.56, 39.43, 71.74).
- Full pipeline on 4B + 8B candidates with the combined chooser
  (`e4e6-final-wemm4b-emb8b-rerank8b-flash-groundthink-*`): test top-1 video 48.09 [46.5, 49.8], VCMR r1
  32.82 [31.4, 34.3] / 22.50 [21.2, 23.8], r5 51.53 / 34.60, r10 60.91 / 41.59. That is the same as the 2B + 8B
  version (47.85, 32.85 / 22.82) inside the intervals: the 4B's extra point of first-stage recall does not reach
  the final answer. The 2B stays in the recipe; hosted cost of this check under 1 USD.
- Reading: candidate depth (top 20) and a larger embedder of the same family both leave the result where it is.
  What limits it now is choosing among look-alike videos and the queries whose video is not retrieved at all
  (about 25%), which points at training on the target domain rather than at larger off-the-shelf models.

**Novelty check:** `docs/NOVELTY.md`.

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

### E0 detail: frame-rate ablation (SigLIP2-base, 2 fps vs 1 fps)

Run dir: `experiments/e0-charades-fig-siglip2-base-fps2-20261211-020120`. Same protocol as E0, frames sampled at 2 fps.

| Variant | fps | VCMR 0.5 r1 / r5 / r10 / r100 | VCMR 0.7 r1 / r5 / r10 / r100 | VR r1 | SVMR 0.5 r1 / 0.7 r1 |
|---|---|---|---|---|---|
| w10_s5 | 1 | 6.75 / 16.45 / 22.47 / 48.28 | 3.25 / 7.61 / 10.43 / 21.88 | 15.67 | 43.36 / 18.41 |
| w10_s5 | 2 | 6.88 / 16.61 / 22.85 / 48.23 | 3.44 / 7.61 / 10.24 / 21.72 | 15.99 | 43.52 / 18.63 |
| ms_5_10_20 | 1 | 4.95 / 13.63 / 18.58 / 44.95 | 1.96 / 7.69 / 11.21 / 31.13 | 17.34 | 32.28 / 12.39 |
| ms_5_10_20 | 2 | 5.43 / 13.49 / 18.71 / 44.73 | 2.12 / 7.93 / 11.77 / 31.13 | 17.58 | 33.15 / 13.25 |

Cost: 78,655 frame rows (2x), index build 6,787 s on CPU vs 4,085 s, index 121 MB vs 58 MB.
Reading: doubling the frame rate changes every metric by well under the r1 confidence interval.
For independent frame embeddings 1 fps is enough; extra frames only pay off for models that read
motion (E1 clip embeddings).

### E0 on GPU: SigLIP2-so400m frames (AMD MI300X)

Run dir: `experiments/e0-charades-fig-siglip2-so400m-20261211-035848`. Same protocol as E0 (1 fps, mean-pooled
frame vectors), larger image encoder (so400m, patch 14, 384 px). Index build 1,539 s on the MI300X while
sharing the machine with another training job; peak VRAM 3.5 GB.

| Variant | VCMR 0.5 r1 / r5 / r10 / r100 | VCMR 0.7 r1 / r5 / r10 / r100 | VR r1 / r5 / r10 / r100 | SVMR 0.5 r1 / 0.7 r1 |
|---|---|---|---|---|
| base, w10_s5 (E0 reference) | 6.75 / 16.45 / 22.47 / 48.28 | 3.25 / 7.61 / 10.43 / 21.88 | 15.67 / 32.96 / 42.69 / 78.60 | 43.36 / 18.41 |
| so400m, w10_s5 | 10.11 / 21.88 / 28.66 / 54.57 | 5.03 / 10.27 / 13.25 / 24.78 | 19.95 / 39.65 / 49.65 / 82.28 | 49.60 / 21.24 |
| so400m, w5_s2.5 | 7.31 / 15.59 / 20.89 / 43.84 | 2.74 / 7.12 / 9.70 / 21.10 | 21.96 / 42.66 / 52.55 / 84.81 | 36.80 / 14.19 |
| so400m, w20_s10 | 3.55 / 7.90 / 9.65 / 15.94 | 0.83 / 1.91 / 2.28 / 3.55 | 17.18 / 35.43 / 43.58 / 77.88 | 16.51 / 3.31 |
| so400m, ms_5_10_20 | 7.50 / 19.01 / 25.46 / 53.41 | 2.85 / 10.89 / 16.29 / 37.88 | 21.99 / 42.66 / 52.58 / 84.81 | 37.26 / 14.44 |

Reading: the larger encoder lifts every metric by roughly half (r1 at IoU 0.5: 6.75 -> 10.11, at 0.7: 3.25 -> 5.03).
The same patterns hold: 10 s windows are best for rank 1, multi-scale gives the best deep recall at IoU 0.7 (37.9 in
the top 100). The train-split so400m index, tuned scoring and calibration are running next.

### E1: direct clip embeddings, Qwen3-VL-Embedding-2B (AMD MI300X)

Run dir: `experiments/e1-charades-fig-qwen3vl-emb-2b-20261211-070740`. Each 5/10/20 s window is embedded as an
ordered-frame clip (1 fps, 448 px frames), 2048-d. Index build about 2,700 s for the last 780 videos (about
3.5 s/video while sharing the GPU), peak VRAM 12.8 GB at batch 32.

| Variant | VCMR 0.5 r1 / r5 / r10 / r100 | VCMR 0.7 r1 / r5 / r10 / r100 | VR r1 / r5 / r10 / r100 | SVMR 0.5 r1 / 0.7 r1 | Latency p50 |
|---|---|---|---|---|---|
| SigLIP2-so400m frames, w10_s5 (best E0) | 10.11 / 21.88 / 28.66 / 54.57 | 5.03 / 10.27 / 13.25 / 24.78 | 19.95 / 39.65 / 49.65 / 82.28 | 49.60 / 21.24 | 17.8 ms |
| Qwen3-VL-2B, w10_s5 | 14.22 / 31.72 / 39.03 / 64.62 | 5.86 / 14.87 / 18.01 / 29.01 | 26.26 / 49.44 / 59.81 / 89.30 | 51.02 / 20.65 | 30.8 ms |
| Qwen3-VL-2B, w5_s2.5 | 10.91 / 23.25 / 29.22 / 52.90 | 3.82 / 10.03 / 12.77 / 24.62 | 29.17 / 51.88 / 62.15 / 90.89 | 39.68 / 14.76 | 37.6 ms |
| Qwen3-VL-2B, w20_s10 | 5.08 / 10.03 / 12.26 / 18.20 | 0.78 / 1.88 / 2.45 / 3.76 | 23.09 / 44.89 / 55.89 / 87.02 | 16.13 / 3.09 | 31.2 ms |
| Qwen3-VL-2B, ms_5_10_20 | 12.80 / 29.17 / 36.88 / 66.96 | 4.65 / 15.83 / 22.61 / 45.75 | 29.44 / 52.88 / 62.85 / 90.91 | 43.74 / 16.67 | 42.0 ms |

Reading:
- Clip embeddings beat the best frame baseline clearly on retrieval: r1 at IoU 0.5 goes 10.11 -> 14.22 and video
  r1 goes 19.95 -> 26.26. This is 5x the best trained baseline in the VERIFIED paper (2.61).
- The gain is in finding the right video, not in localising inside it: with the video given (SVMR) the two models
  are level (51.0 vs 49.6 at IoU 0.5, 20.7 vs 21.2 at 0.7). Boundary precision is still limited by fixed windows.
- Multi-scale again trades rank 1 for depth: 45.8% of queries have a correct IoU-0.7 moment in the top 100.
  That pool is what the E3 reranker works on (running next).

Incident: at 04:21 UTC the MI300X hung with three processes on it (two TemporalSeek jobs and the unrelated training
job that shares the machine); all three froze for about two hours until the TemporalSeek jobs were stopped. GPU jobs
now run one at a time under a watchdog (`/root/logs/watchdog.sh`) that kills a TemporalSeek job whose log stalls for 5 minutes.

### E1 upper bound: Qwen3-VL-Embedding-8B clips (AMD MI300X)

Run dir: `experiments/e1-charades-fig-qwen3vl-emb-8b-20261211-105255`. Same setup as the 2B run. Index build 6,010 s
(4.5 s/video while sharing the GPU), peak VRAM 22.1 GB at batch 16.

| Variant | VCMR 0.5 r1 / r5 / r10 / r100 | VCMR 0.7 r1 / r5 / r10 / r100 | VR r1 / r5 / r10 / r100 | SVMR 0.5 r1 / 0.7 r1 | Latency p50 |
|---|---|---|---|---|---|
| 2B, w10_s5 | 14.22 / 31.72 / 39.03 / 64.62 | 5.86 / 14.87 / 18.01 / 29.01 | 26.26 / 49.44 / 59.81 / 89.30 | 51.02 / 20.65 | 30.8 ms |
| 8B, w10_s5 | 17.34 / 37.07 / 45.67 / 68.52 | 7.77 / 16.51 / 20.27 / 30.08 | 30.62 / 56.75 / 67.31 / 92.61 | 52.61 / 21.64 | 32.4 ms |
| 8B, w5_s2.5 | 13.12 / 28.76 / 36.72 / 58.82 | 4.92 / 12.66 / 16.37 / 28.04 | 33.79 / 58.87 / 69.11 / 93.95 | 41.08 / 16.37 | 39.5 ms |
| 8B, w20_s10 | 5.73 / 11.32 / 14.06 / 19.01 | 0.99 / 2.31 / 2.80 / 4.01 | 27.55 / 51.88 / 63.01 / 90.08 | 16.32 / 3.36 | 32.5 ms |
| 2B, ms_5_10_20 | 12.80 / 29.17 / 36.88 / 66.96 | 4.65 / 15.83 / 22.61 / 45.75 | 29.44 / 52.88 / 62.85 / 90.91 | 43.74 / 16.67 | 42.0 ms |
| 8B, ms_5_10_20 | 15.40 / 35.35 / 44.97 / 74.97 | 5.78 / 19.73 / 27.88 / 52.15 | 34.68 / 59.97 / 69.81 / 94.57 | 44.78 / 17.82 | 48.0 ms |

Reading:
- The 8B embedder alone (17.34 / 7.77 with 10 s windows) matches the 2B embedder plus 2B reranker (17.39 / 6.75) at
  IoU 0.5 and beats it at IoU 0.7, with no reranker calls. Index cost is about 1.7x in time and VRAM.
- As with 2B, the gain is in video retrieval (VR r1 26.3 -> 30.6); localisation with the video given barely moves
  (SVMR 51.0 -> 52.6). Window boundaries remain the limit at IoU 0.7.
- Multi-scale 8B puts a correct IoU-0.7 moment in the top 100 for 52% of queries: the pool for the 8B reranker (running).

### E3: fixed-budget reranking, Qwen3-VL-Reranker-2B on the top 20 (AMD MI300X)

Run dir: `experiments/e1-charades-fig-qwen3vl-emb-2b-20261211-091159`. First stage = Qwen3-VL-Embedding-2B,
multi-scale 5/10/20 s windows. The reranker rescores the top 20 moments per query (clips at 2 fps, up to 16 frames,
448 px); ranks 21-100 keep their first-stage order, so r100 cannot change.

| Stage (test, 3,720 queries) | VCMR 0.5 r1 / r5 / r10 / r100 | VCMR 0.7 r1 / r5 / r10 / r100 | r1 95% CI at 0.5 | r1 95% CI at 0.7 |
|---|---|---|---|---|
| First stage, 10 s windows (best single-stage r1) | 14.22 / 31.72 / 39.03 / 64.62 | 5.86 / 14.87 / 18.01 / 29.01 | | |
| First stage, multi-scale (reranker input) | 12.80 / 29.17 / 36.88 / 66.96 | 4.65 / 15.83 / 22.61 / 45.75 | 11.7 - 13.8 | 4.0 - 5.3 |
| + reranker on top 20 | 17.39 / 36.21 / 42.72 / 66.96 | 6.75 / 21.10 / 26.61 / 45.75 | 16.2 - 18.6 | 6.0 - 7.5 |

Cost: 20 reranker calls per query, 1.27 s GPU time per query (p50 1.17, p95 1.85) while sharing the GPU, peak VRAM 6.1 GB.
Preprocessing runs in 12 CPU workers (it was 5.7 s per query single-process).

Reading:
- The reranker adds 4.6 points of r1 at IoU 0.5 and 2.1 at IoU 0.7 over its input, with non-overlapping confidence
  intervals, and beats the best single-stage setting (14.22 / 5.86).
- Headroom is large: only 26.6% of queries have a correct IoU-0.7 moment in the reranked top 10, but 45.8% have one
  in the top 100. Reranking deeper than 20 and better boundaries (E4 grounder) are the obvious next gains.
- This is the fixed-budget reference for E5: every query pays 20 reranker calls. The adaptive policy has to match
  this accuracy with fewer calls.

Rerank depth curve (offline, `scripts/analyze_rerank_depth.py`; depth k = rescore only the first k first-stage moments):

| Reranker calls per query | 0 | 2 | 3 | 5 | 8 | 10 | 15 | 20 |
|---|---|---|---|---|---|---|---|---|
| VCMR 0.5 r1 | 12.80 | 14.17 | 15.11 | 15.86 | 16.99 | 17.12 | 17.61 | 17.39 |
| VCMR 0.7 r1 | 4.65 | 5.08 | 5.32 | 5.94 | 6.42 | 6.64 | 6.77 | 6.75 |

The curve is flat from about 10 calls: 10 calls give 98% of the top-20 result at half the cost, and going deeper
than 15 does not help rank 1. More depth alone will not raise r1; a stronger reranker or better boundaries will.
This curve is the non-adaptive reference the E5 policy has to beat.

### E3 upper bound: Qwen3-VL-Reranker-8B on the 8B embedder's top 20 (AMD MI300X)

Run dir: `experiments/e1-charades-fig-qwen3vl-emb-8b-20261211-131024`. First stage = Qwen3-VL-Embedding-8B,
multi-scale 5/10/20 s windows; same reranking protocol as the 2B run (top 20, 2 fps clips, up to 16 frames).

| Stage (test, 3,720 queries) | VCMR 0.5 r1 / r5 / r10 / r100 | VCMR 0.7 r1 / r5 / r10 / r100 | r1 95% CI at 0.5 | r1 95% CI at 0.7 |
|---|---|---|---|---|
| 8B first stage, 10 s windows (best single-stage r1) | 17.34 / 37.07 / 45.67 / 68.52 | 7.77 / 16.51 / 20.27 / 30.08 | | |
| 8B first stage, multi-scale (reranker input) | 15.40 / 35.35 / 44.97 / 74.97 | 5.78 / 19.73 / 27.88 / 52.15 | 14.3 - 16.6 | 5.1 - 6.6 |
| + 8B reranker on top 20 | **21.85** / 43.87 / 51.75 / 74.97 | **8.23** / 26.37 / 32.74 / 52.15 | 20.6 - 23.2 | 7.4 - 9.1 |
| (reference) 2B embedder + 2B reranker | 17.39 / 36.21 / 42.72 / 66.96 | 6.75 / 21.10 / 26.61 / 45.75 | 16.2 - 18.6 | 6.0 - 7.5 |

Cost: 20 reranker calls per query, 2.13 s GPU time per query (p50 1.61, p95 3.62), peak VRAM 17.7 GB. The mean is
inflated because another job shared the GPU for the first half of the run; alone it ran at about 1.6 s per query,
against 1.27 s for the 2B reranker (measured while sharing).

Depth curve (offline; depth k = rescore only the first k first-stage moments):

| Reranker calls per query | 0 | 2 | 3 | 5 | 8 | 10 | 15 | 20 |
|---|---|---|---|---|---|---|---|---|
| VCMR 0.5 r1 | 15.40 | 17.28 | 18.20 | 19.68 | 20.81 | 21.10 | 21.37 | 21.85 |
| VCMR 0.7 r1 | 5.78 | 6.61 | 7.04 | 7.66 | 7.98 | 8.39 | 8.39 | 8.23 |

Reading:
- Best result so far: 21.85 / 8.23, which is 8.4x SQuiDNet at IoU 0.5 and 8.8x at IoU 0.7, with no training.
- The 8B pair beats the 2B pair by 4.5 points at IoU 0.5 with non-overlapping intervals; at IoU 0.7 the gain is
  1.5 points and the intervals touch (7.4 - 9.1 vs 6.0 - 7.5).
- At IoU 0.7 the reranker only just beats the plain 10 s first stage (8.23 vs 7.77). Strict localisation is limited
  by window boundaries, not by ranking: a grounder (E4) is where the IoU 0.7 gain has to come from.
- The curve is still rising at 20 calls for IoU 0.5 (unlike the 2B curve, flat from 10), but flat from 10 at IoU 0.7.
  10 calls give 97% of the top-20 result at IoU 0.5.

### E3 mixed cascade: 8B embedder first stage + 2B reranker (AMD MI300X)

Run dir: `experiments/e3-charades-fig-emb8b-rerank2b-20261211-135535`. Same first stage and protocol as the 8B run
above, with Qwen3-VL-Reranker-2B instead of the 8B reranker.

| Reranker on the 8B first stage (top 20) | VCMR 0.5 r1 / r5 / r10 | VCMR 0.7 r1 / r5 / r10 | r1 95% CI at 0.5 | r1 95% CI at 0.7 | GPU s per query | Peak VRAM |
|---|---|---|---|---|---|---|
| none (multi-scale first stage) | 15.40 / 35.35 / 44.97 | 5.78 / 19.73 / 27.88 | 14.3 - 16.6 | 5.1 - 6.6 | 0 | |
| 2B reranker | 19.62 / 41.94 / 50.30 | 7.39 / 24.81 / 31.56 | 18.4 - 20.9 | 6.6 - 8.2 | 0.65 | 6.1 GB |
| 8B reranker | 21.85 / 43.87 / 51.75 | 8.23 / 26.37 / 32.74 | 20.6 - 23.2 | 7.4 - 9.1 | about 1.6 | 17.7 GB |

Both timings are with the GPU to itself (the 8B figure is the second half of its run).

| Reranker calls per query (2B reranker) | 0 | 2 | 3 | 5 | 8 | 10 | 15 | 20 |
|---|---|---|---|---|---|---|---|---|
| VCMR 0.5 r1 | 15.40 | 17.07 | 17.82 | 18.58 | 19.06 | 19.54 | 19.73 | 19.62 |
| VCMR 0.7 r1 | 5.78 | 6.24 | 6.59 | 7.15 | 7.47 | 7.47 | 7.74 | 7.39 |

Reading:
- The 2B reranker recovers about two thirds of the 8B reranker's gain (4.2 of 6.5 points at IoU 0.5) at about 40% of
  the GPU time and a third of the VRAM. The 8B reranker is still better; its interval at IoU 0.5 barely overlaps.
- The first stage matters more than the reranker: swapping the 2B embedder for the 8B one under the same 2B reranker
  moves r1 from 17.39 to 19.62, and the embedder cost is paid once at indexing time, not per query.
- This gives E5 three price points per query (no reranker, 2B, 8B), so the policy can choose a reranker as well as a depth.

### E4: generative grounder on the cascade's top video (AMD MI300X)

Run dir: `experiments/e4-charades-fig-ground-qwen3vl-8b-20261211-172026`. Grounder = Qwen3-VL-8B-Instruct, zero-shot:
it reads the whole video (2 fps, 448 px) with the query and generates a start and end time. Code:
`temporalseek/models/qwen3vl_grounder.py`, `scripts/run_grounding.py`. The blueprint names VideoMind-2B for this role;
Qwen3-VL-Instruct was used instead because it runs in the existing environment and is a newer, larger model. VideoMind
was not measured.

Model choice was made on train fold 0 (first 400 queries, correct video given), not on test:

| Grounder (train fold, 400 queries) | SVMR r1@0.5 | r1@0.7 | mIoU | GPU s per call | Peak VRAM |
|---|---|---|---|---|---|
| Qwen3-VL-8B-Instruct | 54.00 | 28.25 | 48.00 | 0.88 | 40.9 GB |
| Qwen3-VL-32B-Instruct | 52.00 | 25.75 | 48.28 | 2.24 | 103.3 GB |

The 32B model is not better (difference within noise at n=400) and costs 2.5x, so the 8B model was used on test.

Test result. The cascade is 8B embedder -> 8B reranker on the top 20 -> grounder on the single top-ranked video; the
grounded span is placed in front of that video's window moments.

| Stage (test, 3,720 queries) | VCMR 0.5 r1 / r5 / r10 | VCMR 0.7 r1 / r5 / r10 | r1 95% CI at 0.5 | r1 95% CI at 0.7 |
|---|---|---|---|---|
| 8B embedder + 8B reranker (windows) | 21.85 / 43.87 / 51.75 | 8.23 / 26.37 / 32.74 | 20.6 - 23.2 | 7.4 - 9.1 |
| + grounder on the top video | **24.22** / 44.19 / 52.37 | **12.28** / 29.49 / 35.94 | 22.9 - 25.6 | 11.3 - 13.3 |

| Single-video retrieval (correct video given, test) | r1@0.5 | r1@0.7 |
|---|---|---|
| Best fixed windows (8B embedder, 10 s) | 52.61 | 21.64 |
| Grounder | 53.66 | 25.70 |

Cost: one grounder call per query for the cascade (0.74 s GPU per call while sharing the GPU, peak VRAM 41.7 GB at
batch 8); 0.05% of answers could not be parsed and fall back to the window.

Reading:
- The grounder adds 4.1 points of r1 at IoU 0.7 (8.23 -> 12.28, a 49% relative gain, intervals far apart) and 2.4 points
  at IoU 0.5. This is the gain the reranker could not deliver: boundaries, not ranking.
- Current best: 24.22 / 12.28, against 2.61 / 0.94 for SQuiDNet (trained) in the VERIFIED paper.
- The remaining ceiling is video retrieval: the cascade's top video is correct for only 43.8% of queries, and with the
  correct video the grounder reaches 53.7 / 25.7. Grounding more than one video and choosing between them is the next lever.
- The grounder is only modestly better than fixed windows at IoU 0.5 when the video is given (53.7 vs 52.6); its
  advantage is at IoU 0.7.

### E5 / E6: adaptive reranking depth and calibrated confidence (8B embedder + 8B reranker)

Run dir: `experiments/e5e6-policy-emb8b-rerank8b-20261211-172509`, script `scripts/fit_policy.py` (CPU only, works from
saved scores). Everything is fitted on train fold 0 (1,334 train videos, 3,117 queries, no video shared with test) and
applied frozen to test. Train fold and test behave alike: first stage 15.43 / 5.68 vs 15.40 / 5.78, reranked
21.46 / 9.18 vs 21.85 / 8.23.

E5, test r1 at IoU 0.5 at matched reranker calls (policy threshold chosen on train for each call budget):

| Mean calls per query (budget) | Fixed depth | Gate, then depth 20 | Early exit on reranker score (min 3) | Learned stop |
|---|---|---|---|---|
| 2 | 17.28 | 16.32 | - | 16.64 |
| 3 | 18.20 | 16.64 | 18.20 | 17.77 |
| 5 | 19.68 | 17.42 | 20.05 | 19.76 |
| 8 | 20.81 | 18.58 | 20.81 | 20.91 |
| 10 | 21.10 | 18.92 | 21.02 | 21.32 |
| 15 | 21.37 | 20.83 | 21.48 | 21.59 |
| 20 | 21.85 | | | |

(Policies land within 0.2 calls of the budget; the fixed-depth column is the depth equal to the budget.)

- **No adaptive policy beats fixed depth.** For early exit and learned stop every paired 95% interval of the difference
  contains zero (largest gain +0.4 points at 5 calls, interval -0.4 to +1.1).
- **Gating on first-stage confidence is worse than fixed depth** by 1 to 3 points (intervals exclude zero at budgets
  3 to 10): skipping the reranker for "confident" queries loses more than spending those calls shallowly on everyone.
  First-stage confidence is too weak a signal (AUROC about 0.76) to decide who needs the reranker.
- Why: the gain from reranking is spread thinly over many queries and is front-loaded for all of them (the first 5
  calls give 66% of the gain), so a uniform shallow depth is already close to the best allocation.
- For the blueprint hypothesis this is a negative result so far: on this benchmark, with this cascade, query-adaptive
  depth does not improve the accuracy-compute trade-off over a fixed budget.

E6, confidence that the full-depth answer is correct (logistic calibrator on reranker and first-stage features):

| Target (test) | Base rate | Raw reranker score AUROC | Calibrated AUROC | ECE | Brier | Accuracy of the most confident 20% | 50% |
|---|---|---|---|---|---|---|---|
| IoU 0.5 | 21.9% | 0.693 | 0.744 | 0.018 | 0.148 | 46.9% | 33.9% |
| IoU 0.7 | 8.2% | 0.677 | 0.707 | 0.019 | 0.072 | 19.1% | 12.4% |

Abstention at IoU 0.5 (threshold chosen on held-out train videos, applied to test):

| Target error rate | Coverage on test | Error rate on test |
|---|---|---|
| 0.5 | 25.5% | 0.56 |
| 0.4 | 13.7% | 0.49 |
| 0.3 | 6.0% | 0.41 |
| 0.2 | 2.9% | 0.36 |

- Probabilities are well calibrated on average (ECE 0.018), and coverage transfers from train to test almost exactly.
- The error targets are missed by 6 to 16 points: the system cannot yet answer a useful share of queries at a
  guaranteed error rate. Even the most confident 20% of answers are right less than half the time.
- These numbers are for the window answer, before the grounder. The grounded answer needs its own calibrator.

### E0 on GPU: tuned scoring and calibration for SigLIP2-so400m

Run dirs: `experiments/e0b-firststage-tuned-siglip2-so400m-p14-384-20261211-081428`,
`experiments/e6-calib-firststage-siglip2-so400m-p14-384-20261211-083109`. Same procedure as for SigLIP2-base
(fitted on train-split videos only, frozen on test).

| so400m scoring (test) | VCMR 0.5 r1 / r5 / r10 / r100 | VCMR 0.7 r1 / r5 / r10 / r100 | VR r1 |
|---|---|---|---|
| 10 s windows | 10.11 / 21.88 / 28.66 / 54.57 | 5.03 / 10.27 / 13.25 / 24.78 | 19.95 |
| Dense multi-scale, raw | 6.02 / 18.12 / 24.60 / 52.69 | 1.34 / 8.06 / 13.04 / 32.98 | 22.28 |
| Dense multi-scale, tuned | 11.59 / 19.46 / 25.24 / 52.20 | 5.78 / 11.08 / 15.05 / 34.01 | 22.20 |

Calibration (top-1 correct at IoU 0.5 / 0.7): base rate 10.0% / 5.0%, raw-score AUROC 0.585 / 0.588, calibrated AUROC
0.764 / 0.772, ECE 0.015 / 0.011. Risk targets are again missed on test (target 0.5 -> 0.63 at 6.1% coverage).
Same conclusion as for the base model: first-stage confidence is a routing signal, not a stopping signal.

### E0b: first-stage scoring tuned on train videos (no model training)

Run dir: `experiments/e0b-firststage-tuned-siglip2-base-p16-224-20261211-022510`, script `scripts/tune_first_stage.py`.
Dense windows of 4/6/8/10/12/16/20/30 s (stride = length/4, 117k windows on test) scored as
`z(q,w) + b[length] + alpha * best z in the same video`. The 8 length offsets and alpha were fitted
on a test-sized fold of train videos (1,334 videos, 3,117 queries), checked on a second disjoint train
fold, and applied frozen to test.

| Scoring (test, 3,720 queries) | VCMR 0.5 r1 / r5 / r10 / r100 | VCMR 0.7 r1 / r5 / r10 / r100 | VR r1 / r5 / r10 / r100 |
|---|---|---|---|
| E0 reference: 10 s windows only | 6.75 / 16.45 / 22.47 / 48.28 | 3.25 / 7.61 / 10.43 / 21.88 | 15.67 / 32.96 / 42.69 / 78.60 |
| Dense multi-scale, raw scores | 4.09 / 12.47 / 17.61 / 43.98 | 1.10 / 5.54 / 8.60 / 26.37 | 17.90 / 35.99 / 45.75 / 80.51 |
| + length offsets | 7.63 / 15.73 / 21.99 / 48.23 | 2.85 / 6.67 / 10.30 / 25.54 | 16.53 / 34.09 / 44.11 / 79.19 |
| + length offsets + video evidence | 8.33 / 16.13 / 21.88 / 48.44 | 3.09 / 7.72 / 11.32 / 29.46 | 17.31 / 35.86 / 45.54 / 80.32 |

Fitted values: b = [-2.0, -0.75, 0, -2.0, 0, -2.0, 0, 0] for the eight lengths, alpha = 2.0.
Held-out train fold r1 (IoU 0.5 / 0.7): 3.74 / 1.00 untuned -> 9.02 / 4.09 tuned.

Reading:
- Correcting the length bias turns multi-scale from a loss into a gain: r1 at IoU 0.5 goes 6.75 -> 8.33,
  and recall at IoU 0.7 in the top 100 goes 21.9 -> 29.5, which is what the reranker will draw from.
- r1 at IoU 0.7 does not improve (3.09 vs 3.25): picking the exact boundary is still beyond pooled
  frame vectors. That is the job of the reranker/grounder.
- Wider grid check (`experiments/e0b-firststage-tuned-siglip2-base-p16-224-20261211-024540`, offsets down
  to -4, alpha up to 8): test VCMR 0.5: 8.41 / 16.08 / 21.99 / 48.25, 0.7: 3.17 / 7.34 / 10.73 / 26.48.
  Same result within noise, so the first fit was already on the plateau. The wide fit switches off the
  4, 6, 10 and 16 s windows entirely (keeps 8, 12, 20, 30 s) with alpha = 2.5; that costs top-100 recall
  at IoU 0.7 (26.5 vs 29.5), so the first fit is the better candidate generator for the reranker.

### E6 (first piece): confidence calibration on the first stage alone

Run dir: `experiments/e6-calib-firststage-siglip2-base-p16-224-20261211-000532`.
Question: can we predict, from first-stage score features only, whether the top-1 moment is correct?
Estimator fitted on train-split videos only (5,338 videos, disjoint from test), threshold chosen on a
held-out train fold, then applied frozen to the 3,720 test queries (variant `w10_s5`).

| Target | Test base rate | Raw top-1 score AUROC | Calibrated AUROC | AURC raw -> calibrated | ECE | Brier | Accuracy at 20% coverage |
|---|---|---|---|---|---|---|---|
| top-1 correct at IoU 0.5 | 6.7% | 0.601 | 0.762 | 0.898 -> 0.863 | 0.018 | 0.059 | 17.9% |
| top-1 correct at IoU 0.7 | 3.3% | 0.583 | 0.793 | 0.955 -> 0.929 | 0.011 | 0.030 | 9.7% |

Risk-targeted operating points (threshold frozen from validation):

| Target risk | Validation coverage | Test coverage | Test risk |
|---|---|---|---|
| <= 0.5 (IoU 0.5) | 3.2% | 2.9% | 0.64 |
| <= 0.3 (IoU 0.5) | 0.36% | 0.30% | 0.55 |
| <= 0.2 (IoU 0.5) | 0.20% | 0.11% | 0.75 |
| <= 0.5 (IoU 0.7) | 0.20% | 0.24% | 0.78 |
| <= 0.3 / 0.2 (IoU 0.7) | 0 | 0 | n/a (no threshold reaches the target) |

Reading:
- The learned estimator ranks correct vs wrong answers much better than the raw similarity score
  (AUROC 0.76 vs 0.60) and its probabilities are well calibrated (ECE under 0.02).
- It is not usable for abstention yet. With a 6.7% base rate the confident set is tiny, and the
  validation thresholds do not hold on test: every risk target was missed (e.g. target 0.5, actual 0.64).
  Those test sets are a handful of queries (4 to 107), so the test risks are noisy too.
- Consequence for the design: first-stage confidence is a routing signal (which queries to escalate to
  the reranker/grounder), not a stopping signal. Calibrated stopping has to be fitted on the cascade
  output (after reranking), where the base rate is higher. That is the E6 run to do once E3 exists.

## Next (in order)

1. Done: DiDeMo-FIG full pipeline on the fused tuned candidates (42.81 / 22.60).
2. Done: tuned weights (split tar parts), indexes, query embeddings and predictions are in the public release `artifacts-2026-12-19`.
3. Retrieval is still the limit: 19% of queries have no correct video in the 10 candidates. More fine-tuning (longer, hard negatives from the index, reranker tuning) is the obvious next lever.
4. Not started: ActivityNet-FIG (large download, more GPU hours, more than 100 USD of hosted calls). Best published there: RELAY with margin 24.91 / 13.92.
5. Done: the 24.46 for RELAY on Charades-FIG is in Table 20 of the paper (appendix E.2): the variant that falls back to the next videos after verification, with the 2 s margin, reported at IoU 0.5 only.
   Table 1 has 21.37 / 14.84 for RELAY with the margin.

## Open items

- Backup: code and metrics are in git; saved scores, logs and indexes are in the public release `artifacts-2026-12-11`. Videos and model weights are not backed up (both can be downloaded again).
- Charades licence is non-commercial: evaluation only, no redistribution, not for product training.
- Novelty gate (blueprint section 2): first pass in `docs/NOVELTY.md`; the negative-aware and adaptive-inference literature is still to be searched.
