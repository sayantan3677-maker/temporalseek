# TemporalSeek

Budget-constrained, uncertainty-aware video corpus moment retrieval (VCMR) with compact
multimodal models. Given a text query, find the video *and* the time interval in a corpus of
untrimmed videos.

Status: E0 (frame embeddings + exact search) implemented; E1 (direct video embeddings) wired,
pending the GPU node. See `experiments/` for run outputs.

## Layout

```
configs/                  versioned experiment configs (one YAML per run)
temporalseek/ingestion/   ffprobe metadata, PTS-accurate frame sampling, temporal windows
temporalseek/models/      encoders: SigLIP2 (frames), Qwen3-VL-Embedding (clips)
temporalseek/indexing/    resumable per-video shards -> consolidated embedding store + manifests
temporalseek/retrieval/   exact window search (FAISS flat), temporal NMS, weighted RRF
temporalseek/evaluation/  VERIFIED adapter; VCMR / VR / SVMR metrics with bootstrap CIs
scripts/                  build_index.py, run_eval.py
tests/                    timestamp, window, metric and leakage checks
experiments/              run outputs (metrics.json + the config that produced them)
```

## Run

```bash
source /root/venvs/ts-cpu/bin/activate          # CPU head node env
pytest -q
python scripts/build_index.py configs/e0_charades_fig_siglip2_base.yaml
python scripts/run_eval.py   configs/e0_charades_fig_siglip2_base.yaml
```

Indexing is idempotent and resumable: one atomic shard per video, re-running skips finished videos.
`--limit N` builds a debug index (`--index-suffix=-debugN` to evaluate it); debug numbers are
never benchmark numbers.

## Protocol notes

- Benchmark: VERIFIED (Charades-FIG first). Queries are the fine-grained captions (`fig_desc`);
  the corpus is every video referenced by the evaluated split. Metrics follow the paper:
  VCMR and SVMR `{0.5,0.7}/r{1,5,10,100}`, VR `r{1,5,10,100}`.
- Queries whose video is missing from the index count as misses; coverage is in `metrics.json`.
- The index is built from media only. Annotations are read for video ids at indexing time and
  for query text / ground truth at evaluation time.

## Data and licences

- VERIFIED annotations: https://github.com/hlchen23/VERIFIED
- Charades videos (AI2): non-commercial licence. Evaluation use is permitted; the data must not
  be redistributed or used in a for-profit product. Videos and indexes stay outside this repo.
