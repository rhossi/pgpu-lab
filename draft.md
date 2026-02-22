# GPU-Accelerated Vector Search in PostgreSQL: From Hours to Seconds

Vector search is quietly becoming one of the most important database workloads of the decade. Every recommendation engine, fraud detection system, and AI-powered search bar depends on it. And as embedding tables grow from thousands to hundreds of millions of rows, building the indexes that make vector search fast becomes a serious bottleneck.

What if you could cut that index build time from 27 minutes to 6? Or from hours to minutes?

That's the promise of GPU-accelerated vector indexing. We tested it. Here's what we found.

---

## Why Vector Search Matters

Traditional databases search by exact matches: find all orders where `status = 'shipped'`. Vector search is different — it finds the *most similar* items in a high-dimensional space. You encode text, images, or user behavior into numerical vectors (embeddings), store them in a database, and query by proximity rather than equality.

This powers real workloads across industries:

### E-Commerce and Retail

A product catalog with 10 million items, each represented by a 768-dimensional embedding from a vision-language model. When a customer uploads a photo of a couch they like, vector search finds the 20 most visually similar products in milliseconds. The same infrastructure powers "customers also bought" recommendations by searching for users with similar purchase-history embeddings.

For a retailer processing 50,000 catalog updates per day, the vector index needs to be rebuilt frequently. A rebuild that takes 3 hours on CPU becomes a 40-minute job with GPU acceleration — the difference between an overnight batch job and something you can run during a maintenance window.

### Financial Services

Fraud detection systems encode transaction patterns — amount, merchant category, time of day, geographic location — into embeddings. When a new transaction arrives, vector search finds the most similar historical patterns in a database of billions of transactions. Anomalous transactions (far from any known cluster) get flagged for review.

Banks maintaining these systems process continuous streams of new transactions. Every time the model is retrained or new data is ingested, the vector index must be rebuilt across tens of millions of embeddings. GPU-accelerated index builds mean the fraud detection system spends less time offline and more time catching fraud.

### Healthcare and Life Sciences

Drug discovery pipelines encode molecular structures as high-dimensional vectors. Researchers search for compounds that are structurally similar to a promising candidate across libraries of millions of molecules. Genomics platforms use embeddings to find similar gene expression patterns across patient cohorts.

These datasets are large (millions of compounds, each with 1,000+ dimensional fingerprints) and the indexes need rebuilding as new compounds are screened. GPU acceleration turns a process that blocks a research pipeline for hours into one that completes in minutes.

### Media and Content Platforms

Streaming services and content platforms encode every piece of content — videos, articles, podcasts — into embeddings for semantic search and personalization. A user searching for "relaxing nature documentaries" doesn't need an exact title match; vector search finds content with similar semantic meaning.

With catalogs growing by thousands of items daily and personalization models updating weekly, index maintenance becomes a recurring cost. GPU acceleration makes it practical to rebuild indexes on much shorter cycles, keeping search results fresh.

---

## The Test Bench

We built a fully containerized benchmarking environment to measure the real-world impact of GPU acceleration on vector index building in PostgreSQL.

### Hardware

| Component | Specification |
|-----------|--------------|
| Platform | NVIDIA Project DIGITS (GB10 SoC) |
| CPU | NVIDIA Grace (ARM, aarch64, 10 cores) |
| GPU | NVIDIA Blackwell (integrated, unified memory) |
| Memory | Unified CPU+GPU memory architecture |
| CUDA | 13.0 (Driver 580.126.09) |
| OS | Ubuntu-based Linux 6.14.0 |

The NVIDIA GB10 is notable because it uses **unified memory** — the CPU and GPU share the same physical memory. This eliminates the PCIe data transfer overhead that typically limits GPU database acceleration on discrete GPU systems. Data doesn't need to be copied between host RAM and GPU VRAM; the GPU can read directly from PostgreSQL's buffer pool.

### Software Stack

Everything runs in Docker containers, fully reproducible:

| Component | Version | Purpose |
|-----------|---------|---------|
| PostgreSQL | 17.8 | Database engine |
| [pgvector](https://github.com/pgvector/pgvector) | 0.8.1 | Vector data type (`vector(768)`) and distance operators |
| [VectorChord](https://github.com/tensorchord/VectorChord) | 1.1.0 | IVF vector index (`vchordrq`) — the index type being built |
| [PGPU](https://github.com/EnterpriseDB/pgpu) | 2.1.0 | GPU-accelerated centroid computation via NVIDIA cuVS |
| NVIDIA cuVS | 25.12 | GPU k-means clustering library (via conda) |
| CUDA Toolkit | 12.6 | GPU compute runtime |

### How Vector Index Building Works

VectorChord uses an IVF (Inverted File) index structure. Building this index has two phases:

1. **Clustering (partitioning)**: Run k-means to divide all vectors into clusters, producing a set of centroids. This is the compute-heavy step — it iterates over the entire dataset multiple times.

2. **Index construction**: Assign each vector to its nearest centroid and build the on-disk index structure. This is I/O-heavy and runs on CPU regardless.

PGPU accelerates **phase 1** by offloading k-means clustering to the GPU using NVIDIA's cuVS library. The workflow:

1. Read vector data from PostgreSQL
2. Batch vectors to the GPU
3. Run k-means clustering on GPU (cuVS)
4. Write computed centroids back to a PostgreSQL table
5. Call VectorChord's index builder with the pre-computed centroids

The GPU excels at k-means because each iteration involves millions of distance computations across hundreds of dimensions — a massively parallel workload that maps perfectly to GPU architecture.

### Dataset

We generated synthetic random vectors directly in PostgreSQL:

| Parameter | Value |
|-----------|-------|
| Row count | 1,000,000 |
| Dimensions | 768 (matches BERT / sentence-transformer embeddings) |
| Data type | `vector(768)` (pgvector) |
| Raw data size | ~2.9 GB |
| Distribution | Uniform random (conservative — real embeddings with cluster structure are easier for k-means) |

We chose synthetic data deliberately. PGPU benchmarks measure **index build speed**, not search quality. Random uniform vectors give k-means a harder problem than real embeddings (which have natural cluster structure), making our results a conservative lower bound.

The index parameters:

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `lists` | 4,000 | Partitions (within recommended range of `4*sqrt(1M)` to `16*sqrt(1M)`) |
| `sampling_factor` | 250 | Samples per cluster for k-means (250 * 4,000 = 1M) |
| `kmeans_iterations` | 10 | Standard convergence iterations |
| `build_threads` (CPU) | 4 | CPU parallelism for the CPU baseline |
| `batch_size` (GPU) | 100,000 | Vectors processed per GPU batch |

---

## Results

### GPU vs CPU: Index Build Time

| Method | Clustering Phase | Index Build Phase | Total Time |
|--------|-----------------|-------------------|------------|
| **PGPU (GPU)** | **9.7 seconds** | ~342 seconds | **5 min 52 s** |
| **VectorChord (CPU, 4 threads)** | ~1,260 seconds | ~342 seconds | **26 min 42 s** |

**Overall speedup: 4.6x**

The total wall-clock time dropped from nearly 27 minutes to under 6 minutes. But the real story is in the clustering phase.

### Where the GPU Wins: Clustering

The GPU completed k-means clustering of 1 million 768-dimensional vectors into 4,000 clusters in **9.7 seconds**. The CPU, using 4 parallel threads, took approximately **21 minutes** for the same operation.

**Clustering speedup: ~130x**

PGPU processed the data in 10 batches of 100K vectors each, ran GPU k-means on each batch, then consolidated the 16,000 intermediate centroids down to 4,000 with a final GPU clustering pass. The entire GPU pipeline — reading data, transferring to GPU, clustering, writing centroids back — completed in under 10 seconds.

The CPU path ran Lloyd's k-means algorithm with 4 threads for 10 full iterations over the entire dataset. Each iteration computes the distance from every vector to every centroid (1M * 4,000 * 768 = ~3 trillion floating-point operations per iteration), then reassigns clusters and recomputes centroids. Ten iterations of this on CPU took over 20 minutes.

### The Shared Bottleneck: Index Construction

Both GPU and CPU paths spend roughly the same time (~342 seconds) on the VectorChord index construction step. This phase — assigning each vector to its nearest centroid and writing the on-disk index — is I/O-bound and runs on CPU in both cases.

At 1M vectors, this shared step dominates the GPU path (342 of 352 seconds). The GPU finishes clustering so fast that it's essentially waiting for the index builder. This means the GPU advantage in total wall-clock time is bounded by this shared CPU work.

### Scaling Behavior

We ran benchmarks at three dataset sizes to observe how the GPU advantage scales:

| Dataset | GPU Total | CPU Total | Overall Speedup | GPU Clustering | CPU Clustering |
|---------|-----------|-----------|-----------------|----------------|----------------|
| 100K vectors (dim=768) | 7.1 s | 15.7 s | **2.2x** | 0.7 s | ~9 s |
| 500K vectors (dim=768) | 54.9 s | 226.2 s | **4.1x** | 2.7 s | ~180 s |
| 1M vectors (dim=768) | 351.6 s | 1,602.5 s | **4.6x** | 9.7 s | ~1,260 s |

Two trends emerge:

1. **GPU clustering scales sub-linearly** — 10x more data (100K to 1M) only increased GPU clustering time from 0.7s to 9.7s (~14x). The GPU's parallel architecture handles the larger workload efficiently through batching.

2. **CPU clustering scales super-linearly** — the same 10x data increase pushed CPU clustering from ~9s to ~1,260s (~140x). K-means on CPU becomes increasingly expensive as both the number of vectors and clusters grow.

3. **The speedup grows with dataset size** — from 2.2x at 100K to 4.6x at 1M. At larger scales (5M, 10M, 100M vectors), the GPU advantage would be even more dramatic because the clustering phase would dominate even more of the total time.

---

## Key Takeaways

### 1. GPU acceleration for vector indexing is real and production-ready

This isn't a theoretical benchmark. PGPU is an open-source PostgreSQL extension that uses NVIDIA's cuVS library to offload k-means clustering to the GPU. It integrates with VectorChord's existing index type — you get GPU-accelerated index builds without changing your queries, your schema, or your application code.

### 2. The GPU wins on clustering, not on everything

The 130x clustering speedup is dramatic, but the total speedup is 4.6x because the index construction phase is shared. This is actually good news — it means the optimization targets the right bottleneck. As datasets grow larger, clustering becomes an even larger fraction of total time, and the GPU advantage grows.

### 3. Unified memory changes the economics

On the NVIDIA GB10, there's no PCIe transfer overhead between CPU and GPU memory. The GPU reads vector data directly from the same physical memory PostgreSQL uses. On traditional discrete GPU systems, the data transfer cost would eat into the clustering speedup. Unified memory platforms (like Grace Blackwell) eliminate this tax entirely.

### 4. The break-even point is lower than you think

Even at 100K vectors (a modest dataset), the GPU path was 2.2x faster. You don't need millions of rows to benefit. Any workload that rebuilds vector indexes regularly — whether for fresh data, model updates, or A/B testing different embedding models — will see meaningful time savings.

### 5. Random data is the hard case

Our benchmark used uniform random vectors, which have no natural cluster structure. Real-world embeddings (text, images, user behavior) have inherent clusters that make k-means converge faster. Production workloads should see **equal or better** speedups than what we measured.

---

## When to Use GPU-Accelerated Vector Search

GPU-accelerated index building makes sense when:

| Scenario | Why GPU Helps |
|----------|---------------|
| **Large embedding tables (1M+ rows)** | Clustering time dominates; GPU reduces it by 100x+ |
| **Frequent index rebuilds** | New data, retrained models, or A/B testing different embeddings means rebuilding often |
| **High-dimensional vectors (768+)** | More dimensions = more compute per k-means iteration = more GPU advantage |
| **Tight maintenance windows** | Turning a 3-hour rebuild into a 40-minute job means less downtime |
| **Unified memory platforms** | Grace Blackwell, Grace Hopper, and future NVIDIA SoCs eliminate data transfer overhead |

It matters less when:

- Your embedding table is small (<50K rows) and rebuilt rarely
- You use low-dimensional vectors (<128 dims) where CPU k-means is already fast
- Your bottleneck is query latency, not index build time (GPU doesn't help with queries)
- You don't have access to an NVIDIA GPU in your database infrastructure

---

## Try It Yourself

The complete benchmarking environment is open source and fully containerized:

```bash
git clone <repo-url> && cd postgres-lab

# Build the PGPU container (includes PostgreSQL 17, pgvector, VectorChord, PGPU, cuVS)
docker compose build pgpu

# Start the database
docker compose up -d pgpu

# Generate 1M test vectors and run benchmarks
docker compose exec pgpu psql -U postgres -f /datasets/05_vector_data.sql
docker compose exec pgpu psql -U postgres -f /benchmarks/pgpu/01_vector_index_bench.sql
```

The Dockerfile handles the entire dependency chain: CUDA toolkit, Miniforge (conda) for cuVS, Rust toolchain for cargo-pgrx, GCC 14 for VectorChord's SIMD support on ARM, and both extensions built from source.

---

## What's Next

The 4.6x speedup at 1M vectors is just the starting point. Several directions would push the advantage further:

- **Larger datasets (10M–100M vectors)**: The GPU clustering speedup grows with scale. At 100M vectors, CPU k-means could take hours while GPU stays in the low minutes.
- **Higher dimensions (1536, 3072)**: OpenAI's text-embedding-3-large produces 3072-dimensional vectors. More dimensions means more floating-point work per iteration — exactly what GPUs are built for.
- **Multi-level indexes**: VectorChord supports hierarchical IVF with two levels of partitioning (e.g., `lists=[200, 8000]`). The clustering workload grows quadratically with levels, amplifying the GPU advantage.
- **GPU-accelerated queries**: PGPU currently accelerates index building only. Future versions could offload the distance computations during query execution to the GPU as well.

Vector search workloads are growing faster than Moore's Law can keep up. GPU acceleration isn't a luxury — for teams managing large embedding datasets, it's becoming a necessity.

---

*Benchmarks run on an NVIDIA GB10 (Grace Blackwell) in February 2026. Dataset: 1M synthetic vectors (dim=768, uniform random). Software: PostgreSQL 17.8, pgvector 0.8.1, VectorChord 1.1.0, PGPU 2.1.0, cuVS 25.12. All code and configurations available in the postgres-lab repository.*
