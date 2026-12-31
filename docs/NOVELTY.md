# Novelty check (blueprint section 2 gate)

Written 2026-12-13. Purpose: state, claim by claim, what TemporalSeek does that the closest published systems do
not, and which blueprint claims the experiments do **not** support. Numbers from other papers are author-reported;
only RELAY was rerun here (see the table below). Sources read: RELAY (arXiv 2611.29877, full paper), VideoSearch-R1 (arXiv 2607.00446, paper
and README), SCAC (released code only; the paper is behind a paywall and was not read), VERIFIED (arXiv 2410.08593),
EventFormer (arXiv 2402.13566), VideoRAG (arXiv 2502.01549, indexing and retrieval sections), Video-GAR and RefCap
(README only). Not yet searched: negative-aware / open-set moment retrieval and the wider adaptive-inference
literature; that search comes before any manuscript.

**Corrected on 2026-12-31: TemporalSeek is not training-free.** Since 2026-12-18 two of its three search models (WeMM-9B and
WeMM-2B) are fine-tuned on the Charades-FIG training split. The version of 2026-12-13, which the comparison below describes, used
no tuned model, but its video choice, boundary margin and calibration were already fitted on training data. A second dataset
(DiDeMo-FIG) has also been run since; current numbers for both are in `STATUS.md`.

## What each system does at query time

| Step | RELAY (training-free) | VideoSearch-R1 (trained) | SCAC (training-free) | TemporalSeek, version of 2026-12-13 (no tuned model; small models fitted on train) |
|---|---|---|---|---|
| First stage | Frame embeddings (Qwen3-VL-Embedding-2B), best frame per video, query-bank hubness correction | Video embeddings at 1 fps, top-1 video per turn | BLIP caption/keyframe features per event | Multi-scale window embeddings (Qwen3-VL-Embedding-8B), top 20 windows |
| Re-ordering | Per-video notes + one text listwise call, RRF with search | Soft query refinement (learned tokens), up to 2 turns | Mean minus variance of sub-event scores | Visual reranker (Qwen3-VL-Reranker-8B) on windows |
| Verification | Optional: check top 3 in order, accept the first not contradicted | Trained match / no-match decision | None | One call per top-5 video; P(yes) from log-probabilities, fused with reranker scores by a logistic model fitted on train |
| Grounding | One call on the top video, optional refinement | Same model emits start / end | Similarity-curve proposals + two-branch boundary calibration | One reasoning call on the chosen video |
| Boundary fix | Fixed margin (2 s) | None | "Profit-setback" calibration | Fixed asymmetric margin fitted on train (2.0 s / 2.25 s) |
| Confidence / abstain | None reported | None reported | None | Calibrated P(answer correct), risk-coverage, constructed no-match test |
| Compute policy | Fixed | Fixed turns | Fixed | Fixed and adaptive compared at matched call budgets |

## Charades-FIG test (VERIFIED), R@1

| System | Trained | top-1 video | VCMR 0.5 | VCMR 0.7 |
|---|---|---|---|---|
| SQuiDNet | yes | 11.67 | 2.61 | 0.94 |
| VideoSearch-R1 | yes | 24.6 | 13.4 | 8.2 |
| RELAY | no | 32.77 | 11.75 | 5.38 |
| RELAY + 2 s margin | no | 32.77 | 21.37 | 14.84 |
| RELAY + margin + verification | no | 36.83 | 24.46 | not reported |
| RELAY, our rerun (hosted `qwen3.8-27b`) | no | 31.99 | 12.20 | 4.97 |
| RELAY + 2 s margin, our rerun | no | 31.99 | 21.59 | 15.08 |
| RELAY + margin + verification, our rerun | no | 35.54 | 24.14 | 16.67 |
| TemporalSeek 2026-12-13, no margin | small models only | 46.18 | 16.91 | 6.80 |
| TemporalSeek 2026-12-13, margin fitted on train | small models only | 46.18 | 31.10 | 20.62 |
| TemporalSeek 2026-12-16, best run without tuned search models | small models only | 47.85 | 32.85 | 22.82 |
| TemporalSeek 2026-12-19 (corrected 2026-12-30), two tuned search models | yes | 51.48 | 35.40 | 24.65 |

Caveats on this table: (1) our stack uses 8B embedding and reranking models and a hosted 27B model, RELAY uses a 2B
embedder plus a proprietary VLM, VideoSearch-R1 a 2B model: this is not a like-for-like compute comparison;
(2) the other rows are author-reported, except the RELAY rerun, which was rebuilt from the paper (no public code)
with our prompts, 1 fps frames and the same hosted model, and lands within about 1 point of the published numbers; (3) the margin fits the annotation convention of the benchmark (RELAY's own
analysis says so), so the no-margin row is the fairer measure of grounding quality.

## Claims the experiments support

1. **A visual reranker plus log-probability verification, fused by a small model fitted on train data, picks the
   right video more often than either alone.** Reranker order 43.84 -> 46.18 (paired CI of the gain +1.5 to +3.1);
   verification P(yes) alone is worse than the reranker (42.15). RELAY's verification is a hard accept / reject in rank
   order; ours is a soft score fused with ranking evidence. This is an incremental difference, not a new idea.
2. **Splitting verification (no reasoning, soft score) from grounding (with reasoning) is better than one call for
   both.** Reasoning makes P(yes) all-or-nothing (AUROC 0.652 vs 0.706 on dev) but gives tighter spans (with margin:
   SVMR 69.57 / 47.66 on test vs 55.5 / 26.5 raw for the non-reasoning call).
3. **Calibrated confidence for the final answer** (AUROC 0.755, ECE 0.024 at tIoU 0.5 on test, thresholds fitted on
   train only). None of the compared systems reports calibration or abstention on this benchmark. This, with the
   explicit cost accounting, is the part of the blueprint's candidate contribution that holds up.
4. **Negative results that are worth reporting:** RELAY's notes-based ranking and query-bank correction give no gain
   on top of a strong visual reranker (they were designed for a weaker first stage); a notes text channel fused by RRF
   helps recall at depth 5-20 by about 1 point and hurts rank 1. (2026-12-31: the query-bank correction does help Clipstral
   as downloaded, +2.8 to +3.5 points top-1 video on the two test sets. It is RELAY's method, not a contribution of ours.)

## Claims the experiments do not support

1. **"A query-adaptive policy improves the accuracy-compute trade-off."** This is the blueprint's central hypothesis
   and it failed twice: adaptive reranking depth (GPU cascade) and adaptive verification calls (hosted pipeline) both
   match a fixed budget within noise. Early stopping saves about two thirds of verification calls relative to always
   verifying 5 videos, but a fixed budget of 2 calls does about as well. By the blueprint's failure criterion,
   the policy is not claimed as an improvement.
2. **"Compact models."** The best numbers use 8B and 27B models. The 2B cascade is far behind (17.39 / 6.75).
3. **State of the art.** Protocols match (same benchmark files, same metrics) and the RELAY rerun confirms its published
   numbers, but the other systems were not rerun and model sizes differ. "Higher than the published results on Charades-FIG" is the
   strongest statement the evidence allows. It must not be combined with "training-free": the current numbers come from tuned search
   models. The best run without them (32.85 / 22.82) is also above the published results, but uses small models fitted on train data.
4. **Generalisation (RQ4).** No second dataset has been run.
5. **Event constraints (RQ3)** are untested at the time of writing; SCAC already does event decomposition, so the
   idea itself is not new.

## What would make a defensible paper

- The reliability angle (calibrated abstention, no-match behaviour, cost per query) across at least two datasets,
  with the adaptive-policy result reported as negative.
- A matched-compute comparison: our pipeline restricted to 2B models against VideoSearch-R1 and RELAY.
