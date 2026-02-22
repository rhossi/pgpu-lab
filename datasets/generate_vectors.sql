-- ============================================================
-- Vector dataset for PGPU benchmarks
-- Generates 1M vectors at dimension 768
-- (matches BERT/sentence-transformer / LAION embedding size)
-- ============================================================

DROP TABLE IF EXISTS vectors_1m CASCADE;

\echo '>>> Generating 1M vectors (dim=768) — this will take several minutes …'
CREATE TABLE vectors_1m (
    id        bigserial PRIMARY KEY,
    embedding vector(768)
);

DO $$
DECLARE
    batch_size INT := 50000;
    total      INT := 1000000;
    i          INT := 0;
BEGIN
    WHILE i < total LOOP
        INSERT INTO vectors_1m (embedding)
        SELECT array_agg(random()::real)::vector(768)
          FROM generate_series(1, LEAST(batch_size, total - i)) AS g(idx)
         CROSS JOIN LATERAL generate_series(1, 768) AS d(j)
         GROUP BY g.idx;

        i := i + batch_size;
        RAISE NOTICE 'Inserted % / % vectors', LEAST(i, total), total;
    END LOOP;
END $$;

ANALYZE vectors_1m;

\echo '>>> Vector data generation complete: 1M vectors (dim=768).'
