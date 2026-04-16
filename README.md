# Final Year Project: Scalable Retrieval and RAG Benchmarking

This repository benchmarks sparse, dense, and hybrid retrieval over increasing corpus sizes, then measures how those retrieval choices affect end-to-end OpenAI-backed RAG latency and response rate.

The current implementation supports:
- BM25 retrieval (Pyserini/Lucene)
- Dense retrieval (SBERT + FAISS IndexFlatIP)
- Hybrid retrieval (Reciprocal Rank Fusion of BM25 + dense)
- Retrieval-only latency benchmarking
- End-to-end RAG latency and response-rate benchmarking
- Automatic graph generation from JSONL results

## 1) Project Goals

The evaluation pipeline is designed to answer:
1. How retrieval latency/throughput scale from 10k to 100k passages.
2. How sparse vs dense vs hybrid compare under a shared query workload.
3. How retriever choice affects end-to-end RAG latency split (retrieval, generation, total).
4. How often each RAG configuration returns a non-fallback answer (`response_rate_pct`).

## 2) Repository Layout

```text
configs/                  # Experiment config placeholders
data/                     # Raw/processed corpora and IR collections (gitignored)
embeddings/               # Dense embedding artifacts (gitignored)
evaluation/               # Query sets (e.g., queries_200.jsonl)
indexes/                  # BM25 + FAISS indexes (gitignored)
rag/                      # RAG module placeholders
retrievers/               # BM25 / dense / hybrid retriever implementations
results/                  # Benchmark outputs (*.jsonl) and generated plots
scripts/                  # Build, smoke-test, benchmark, plotting scripts
finalReport/              # Dissertation/report files (gitignored)
```

## 3) Prerequisites

- Python 3.9+ (3.10+ recommended)
- `pip`
- Java (required by Pyserini/Lucene)
- OpenAI API key (for RAG smoke test and RAG benchmark)

Install Python dependencies:

```bash
pip install -r requirements.txt
```

## 4) Environment Variables

Create a `.env` in the repository root:

```bash
OPENAI_API_KEY=your_key_here
```

Used by:
- `scripts/smoke_test_rag_openai.py`
- `scripts/benchmark_rag_latency_openai.py`

## 5) Data Preparation

### 5.1 Raw corpus input

`scripts/build_corpus.py` expects this file:

```text
data/raw/psgs_w100.tsv.gz
```

### 5.2 Build 10k/25k/50k/100k subsets

```bash
python3 scripts/build_corpus.py
```

Outputs:
- `data/processed/passages_10k.jsonl`
- `data/processed/passages_25k.jsonl`
- `data/processed/passages_50k.jsonl`
- `data/processed/passages_100k.jsonl`
- `data/processed/corpus_manifest.json`

## 6) Build Retrieval Artifacts

### 6.1 BM25 collection files (`docs.jsonl`)

```bash
for s in 10k 25k 50k 100k; do
  python3 scripts/build_bm25_collection.py \
    --input data/processed/passages_${s}.jsonl \
    --output_dir data/ir_collections/${s}
done
```

### 6.2 BM25 Lucene indexes (Pyserini)

```bash
for s in 10k 25k 50k 100k; do
  python3 -m pyserini.index.lucene \
    --collection JsonCollection \
    --input data/ir_collections/${s} \
    --index indexes/bm25/${s} \
    --generator DefaultLuceneDocumentGenerator \
    --threads 1 \
    --storePositions --storeDocvectors --storeRaw
done
```

### 6.3 Dense embeddings + FAISS indexes

```bash
for s in 10k 25k 50k 100k; do
  python3 scripts/build_dense_embeddings.py \
    --input data/processed/passages_${s}.jsonl \
    --output_dir embeddings/${s} \
    --model sentence-transformers/all-MiniLM-L6-v2 \
    --batch_size 64

  python3 scripts/build_faiss_index.py \
    --embeddings_path embeddings/${s}/embeddings.npy \
    --output_index_path indexes/faiss/${s}/index.faiss
done
```

## 7) Quick Smoke Tests

These validate retrieval correctness and basic latency on `10k` artifacts.

```bash
python3 scripts/smoke_test_bm25.py
python3 scripts/smoke_test_dense.py
python3 scripts/smoke_test_hybrid.py
```

End-to-end RAG smoke test:

```bash
python3 scripts/smoke_test_rag_openai.py \
  --retriever hybrid \
  --size 100k \
  --retrieve_k 50 \
  --k 5 \
  --question "What are the Cotswolds?"
```

## 8) Benchmarking

### 8.1 Retrieval-only latency benchmarks

```bash
python3 scripts/benchmark_bm25_latency.py --sizes 10k,25k,50k,100k --k 10 --runs 1
python3 scripts/benchmark_dense_latency.py --sizes 10k,25k,50k,100k --k 10
python3 scripts/benchmark_hybrid_latency.py --sizes 10k,25k,50k,100k --k 10 --candidate_k 100 --rrf_k 60
```

Outputs:
- `results/bm25_latency.jsonl`
- `results/dense_latency.jsonl`
- `results/hybrid_latency.jsonl`

### 8.2 End-to-end RAG benchmark (OpenAI)

```bash
python3 scripts/benchmark_rag_latency_openai.py \
  --retriever all \
  --sizes 10k,25k,50k,100k \
  --queries evaluation/queries_200.jsonl \
  --retrieve_k 50 \
  --k 20 \
  --output results/rag_latency_openai.jsonl
```

Outputs:
- `results/rag_latency_openai.jsonl` (summary rows)
- `results/rag_latency_openai_detailed.jsonl` (per-query detailed rows)

## 9) Plot Generation

Generate all graphs from result files:

```bash
python3 scripts/plot_results.py
```

Default output directory:

```text
results/plots/
```

Current charts include:
- `bm25_scalability.png`
- `dense_sbert_faiss_flatip_scalability.png`
- `hybrid_rrf_scalability.png`
- `methods_comparison.png`
- `rag_response_rate_vs_size.png` (response rate bars + mean total latency line)

## 10) Result File Schemas

### Retrieval-only JSONL (`bm25_latency`, `dense_latency`, `hybrid_latency`)

Each row includes:
- `method`, `size`, `k`, `n_queries`
- `mean_ms`, `median_ms`, `p95_ms`, `p99_ms`
- `qps`
- Plus method-specific params (for hybrid: `candidate_k`, `rrf_k`)

### RAG summary JSONL (`rag_latency_openai.jsonl`)

Each row includes:
- `method`, `size`, `n_queries`
- `response_count`, `response_rate_pct`
- `mean/median/p95` for retrieval, generation, and total latency
- `qps`

### RAG detailed JSONL (`rag_latency_openai_detailed.jsonl`)

Per query:
- query metadata (`qid`, `query`, `method`, `size`)
- timing (`retrieval_time_s`, `generation_time_s`, `total_time_s`)
- answer text and response flag
- retrieved passage IDs/titles/snippets
- token usage fields

## 11) Reproducibility Notes

- `benchmark_bm25_latency.py` overwrites `results/bm25_latency.jsonl`.
- `benchmark_dense_latency.py` and `benchmark_hybrid_latency.py` append to their output files.
- `benchmark_rag_latency_openai.py` overwrites summary and detailed outputs per run.

To avoid duplicate rows before fresh experiments:

```bash
rm -f results/dense_latency.jsonl results/hybrid_latency.jsonl
```

## 12) Known Limitations

- Response rate is an answerability proxy, not an answer-correctness metric.
- End-to-end latency is heavily generation-bound and affected by external API/network variability.
- `rag/rag_pipeline.py` and `configs/experiment_config.py` are placeholders.

## 13) Suggested Workflow (End-to-End)

1. Install dependencies and set `.env`.
2. Build corpus subsets.
3. Build BM25 collections/indexes and dense embeddings/FAISS indexes.
4. Run smoke tests.
5. Run retrieval benchmarks.
6. Run RAG benchmark.
7. Generate plots.
8. Use `results/*.jsonl` and `results/plots/*.png` in analysis/reporting.

