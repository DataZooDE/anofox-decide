-- examples/07_inline_decide_expressions.sql
-- Inline DECIDE expressions in DuckDB 2.0's native PEG dialect:
--   1. Structured WHERE DECIDE '...' compiled against live catalog (ENUMs, DATEs, NUMERICs) -> 0 per-row model calls
--   2. Semantic WHERE DECIDE '...' > 0.75 + DECIDE SCORE + DECIDE CHOICE on the support inbox
--   3. DECIDE SQL (...) to inspect the exact concrete compiled SQL before executing
--   4. Catalog & observability: decide_catalog(), EXPLAIN (0 model calls), EXPLAIN ANALYZE, decide_stats()
--   5. (Commented at bottom) DuckDB 1.5.x portable function surface (decide_compile_sql / decide_compile_query)
--
--   run it:  duckdb -unsigned -c ".read examples/07_inline_decide_expressions.sql"
-- offline: no (the first CALL decide_download fetches ~0.7 GB once into ~/.cache/anofox-decide)

LOAD anofox_decide;
SET current_dialect = 'decide';

CALL decide_download('laya-multilingual');
SET anofox_decide_model = 'laya-multilingual';

-- ---------------------------------------------------------------------------
-- Setup: ACME Orders (ENUMs + comments) and Support Inbox (multilingual)
-- ---------------------------------------------------------------------------
CREATE TYPE order_region AS ENUM ('North', 'South', 'East', 'West');

CREATE OR REPLACE TABLE acme_orders (
    order_id   INTEGER PRIMARY KEY,
    order_date DATE NOT NULL,
    region     order_region NOT NULL,
    revenue    DOUBLE NOT NULL,
    account    VARCHAR NOT NULL
);
COMMENT ON TABLE acme_orders IS 'ACME regional sales orders';
COMMENT ON COLUMN acme_orders.region IS 'Sales region (North, South, East, West)';
COMMENT ON COLUMN acme_orders.revenue IS 'Order revenue in USD';

INSERT INTO acme_orders VALUES
    (101, DATE '2025-01-15', 'North', 1450.00, 'Nordic Retail GmbH'),
    (102, DATE '2025-02-20', 'North',  820.00, 'Baltic Logistics'),
    (103, DATE '2025-03-10', 'North', 2300.00, 'Hanseatic Freight'),
    (104, DATE '2025-02-05', 'South', 1900.00, 'Alpine Tech AG'),
    (105, DATE '2025-04-12', 'North', 1750.00, 'Fjord Marine');

CREATE OR REPLACE TABLE support_tickets AS
SELECT * FROM read_csv('examples/data/support_tickets.csv')
LIMIT 15;
COMMENT ON COLUMN support_tickets.text IS 'Raw customer support ticket body in English, German, or French';

-- Inspect the live catalog metadata feeding inline DECIDE compilation:
SELECT relation_name, column_name, column_type, enum_values, column_comment
FROM decide_catalog(tables := ['acme_orders', 'support_tickets'])
ORDER BY relation_name, column_name;

-- ---------------------------------------------------------------------------
-- 1. Structured WHERE DECIDE: inspect compiled pure SQL (0 per-row model calls!)
-- ---------------------------------------------------------------------------
DECIDE SQL (
    SELECT order_id, account, revenue
    FROM acme_orders
    WHERE DECIDE 'orders in North in Q1 2025 with revenue over 1000'
      WITH (local_only = true)
    ORDER BY order_id
);

-- Execute directly (drop the outer DECIDE SQL (...) wrapper):
SELECT order_id, account, revenue
FROM acme_orders
WHERE DECIDE 'orders in North in Q1 2025 with revenue over 1000'
  WITH (local_only = true)
ORDER BY order_id;

-- ---------------------------------------------------------------------------
-- 2. Semantic WHERE / ORDER BY / CHOICE on the Support Inbox
-- ---------------------------------------------------------------------------
DECIDE SQL (
    SELECT id,
           DECIDE CHOICE 'which team owns this ticket' ['billing', 'defect', 'other'] AS team,
           left(text, 60) AS preview
    FROM support_tickets
    WHERE DECIDE 'customer requests a refund' > 0.70
    ORDER BY DECIDE SCORE 'how frustrated is the writer' ['calm', 'frustrated', 'angry'] DESC
    LIMIT 5
);

-- Execute directly:
SELECT id,
       DECIDE CHOICE 'which team owns this ticket' ['billing', 'defect', 'other'] AS team,
       left(text, 60) AS preview
FROM support_tickets
WHERE DECIDE 'customer requests a refund' > 0.70
ORDER BY DECIDE SCORE 'how frustrated is the writer' ['calm', 'frustrated', 'angry'] DESC
LIMIT 5;

-- ---------------------------------------------------------------------------
-- 3. Observability: EXPLAIN DECIDE SQL (...) (0 model calls; note direct
--    SELECT ... WHERE DECIDE '...' uses bind_replace and compiles at bind time)
-- ---------------------------------------------------------------------------
EXPLAIN DECIDE SQL (
    SELECT order_id FROM acme_orders WHERE DECIDE 'orders in North'
);

SELECT scope, model, provider, device, batches, questions, dedup_hits,
       round(inference_ms, 2) AS inference_ms, input_tokens, cost_usd
FROM decide_stats()
ORDER BY scope, model;

-- ---------------------------------------------------------------------------
-- DuckDB 1.5.x portable function surface (works identically without PEG):
--   SELECT sql, status, bind_ok FROM decide_compile_sql(
--       $$SELECT id, text FROM support_tickets WHERE DECIDE 'customer requests a refund' > 0.70$$
--   );
--   SELECT * FROM decide_compile_query(
--       $$SELECT id, DECIDE CHOICE 'team' ON text ['billing', 'defect', 'other'] AS team FROM support_tickets LIMIT 5$$
--   );
-- ---------------------------------------------------------------------------
