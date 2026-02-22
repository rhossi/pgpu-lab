-- ============================================================
-- Benchmark: PGPU GPU-accelerated vector index build
-- Compares GPU (pgpu.create_vector_index_on_gpu) vs
-- CPU (standard vectorchord CREATE INDEX)
--
-- Dataset: 1M vectors, dim=768
-- lists=4000, sampling_factor=250 → 1,000,000 samples = 1M rows
-- ============================================================
\timing on

-- ================================================================
-- B28: GPU vector index build — 1M vectors (dim=768)
-- ================================================================
\echo '--- B28: PGPU GPU index build (1M vectors, dim=768, lists=4000) ---'
SELECT pgpu.create_vector_index_on_gpu(
    table_name       => 'public.vectors_1m',
    column_name      => 'embedding',
    lists            => ARRAY[4000],
    sampling_factor  => 250,
    batch_size       => 100000,
    kmeans_iterations => 10,
    kmeans_nredo     => 1,
    distance_operator => 'l2',
    spherical_centroids => false
);

-- Drop the GPU-built index for CPU comparison
\echo '--- Dropping GPU-built index for CPU comparison ---'
DROP INDEX IF EXISTS vectors_1m_pgpu_ext;

-- ================================================================
-- B29: CPU vector index build — 1M vectors (dim=768)
-- Standard VectorChord vchordrq (CPU-only)
-- ================================================================
\echo '--- B29: CPU index build (1M vectors, dim=768, lists=4000) ---'
CREATE INDEX vectors_1m_cpu_idx ON vectors_1m
    USING vchordrq (embedding vector_l2_ops)
    WITH (options = $$
[build.internal]
lists = [4000]
build_threads = 4
$$);

-- ================================================================
-- B30: Query performance with CPU-built index
-- ================================================================
\echo '--- B30: Nearest-neighbor query (top-10, 1M table, CPU index) ---'
SET vchordrq.probes = '10';
EXPLAIN (ANALYZE, TIMING)
SELECT id, embedding <-> (
    SELECT embedding FROM vectors_1m TABLESAMPLE SYSTEM(0.001) LIMIT 1
) AS distance
  FROM vectors_1m
 ORDER BY distance
 LIMIT 10;
