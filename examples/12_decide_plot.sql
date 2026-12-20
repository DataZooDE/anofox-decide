-- examples/12_decide_plot.sql
-- Text -> SQL -> Verified anofox-visualization ::ROLE Chart SQL with DECIDE PLOT:
--   1. Generate ::ROLE SQL from a natural-language prompt over ACME Sales (`DECIDE PLOT SQL`)
--   2. Generate ::ROLE SQL from an existing scored Support Inbox table (`DECIDE PLOT SQL ... FROM ...`)
--   3. Observe smart ::YFORMAT ('percent'::YFORMAT) from COMMENT ON COLUMN and ::TITLE escaping
--   4. Observe EXPLAIN (0 model calls) and session telemetry via decide_stats()
--   5. (Commented at bottom) DuckDB 1.5.x portable function surface (decide_plot / decide_plot_query)
--
--   run it:  duckdb -unsigned -c ".read examples/12_decide_plot.sql"
-- offline: no (the first CALL decide_download fetches ~0.7 GB once into ~/.cache/anofox-decide)

LOAD anofox_decide;
SET current_dialect = 'decide';

CALL decide_download('laya-multilingual');
SET anofox_decide_model = 'laya-multilingual';

-- ---------------------------------------------------------------------------
-- Setup: ACME Orders & Support Inbox tables with rich catalog comments
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE acme_orders (
    order_id   INTEGER PRIMARY KEY,
    order_date DATE NOT NULL,
    channel    VARCHAR NOT NULL,
    region     VARCHAR NOT NULL,
    revenue    DOUBLE NOT NULL
);
COMMENT ON TABLE acme_orders IS 'ACME daily orders by sales channel and region';
COMMENT ON COLUMN acme_orders.revenue IS 'Net order revenue in EUR';

INSERT INTO acme_orders VALUES
    (1, DATE '2025-01-10', 'web',     'DACH',  4200.0),
    (2, DATE '2025-01-18', 'partner', 'EMEA',  3100.0),
    (3, DATE '2025-02-05', 'web',     'DACH',  5400.0),
    (4, DATE '2025-02-22', 'direct',  'NA',    6800.0),
    (5, DATE '2025-03-09', 'web',     'EMEA',  6100.0),
    (6, DATE '2025-03-19', 'partner', 'DACH',  3900.0);

CREATE OR REPLACE TABLE scored_tickets AS
SELECT
    id AS ticket_id,
    team,
    CASE WHEN id IN (1, 6, 8) THEN 'de' WHEN id IN (2, 5) THEN 'fr' ELSE 'en' END AS language,
    decide_probability(text, 'Customer requests a refund', local_only := true) AS p_refund,
    decide_score(text, 'How frustrated is the writer?', ['calm', 'annoyed', 'angry'], local_only := true) AS frustration_score
FROM read_csv('examples/data/support_tickets.csv');

CREATE OR REPLACE TABLE ticket_summary AS
SELECT
    team,
    language,
    round(avg(p_refund), 3) AS refund_rate,
    round(avg(frustration_score), 3) AS avg_frustration
FROM scored_tickets
GROUP BY ALL;
COMMENT ON TABLE ticket_summary IS 'Support Inbox refund rate and frustration by team and language';
COMMENT ON COLUMN ticket_summary.refund_rate IS 'Share of tickets requesting a refund (percentage)';

-- ---------------------------------------------------------------------------
-- 1. End-to-end Text -> SQL -> ::ROLE Chart SQL (ACME Orders)
-- ---------------------------------------------------------------------------
SELECT chart_type, encodings, title, status, round(confidence, 3) AS confidence, bind_ok, plot_sql
FROM (
    DECIDE PLOT SQL 'Monthly revenue by channel in 2025'
    WITH (tables = ['acme_orders'], local_only = true, min_confidence = 0.50)
);

-- ---------------------------------------------------------------------------
-- 2. Source-backed ::ROLE Chart SQL (Support Inbox with ::YFORMAT from comment)
-- ---------------------------------------------------------------------------
SELECT chart_type, encodings, title, status, round(confidence, 3) AS confidence, bind_ok, plot_sql
FROM (
    DECIDE PLOT SQL 'Compare refund rate by team and language'
    FROM ticket_summary
    WITH (local_only = true, min_confidence = 0.50)
);

-- ---------------------------------------------------------------------------
-- 3. Direct Execution (when anofox_visualization is loaded):
--    DECIDE PLOT 'Compare refund rate by team and language' FROM ticket_summary;
-- ---------------------------------------------------------------------------

-- ---------------------------------------------------------------------------
-- 4. Observability: EXPLAIN (0 model calls) and session telemetry
-- ---------------------------------------------------------------------------
EXPLAIN DECIDE PLOT SQL 'Compare refund rate by team and language' FROM ticket_summary;

SELECT scope, model, provider, device, batches, questions, dedup_hits,
       round(inference_ms, 2) AS inference_ms, input_tokens, cost_usd
FROM decide_stats()
ORDER BY scope, model;

-- ---------------------------------------------------------------------------
-- 5. Portable DuckDB 1.5.x & 2.0 function surface (works in any SQL dialect):
-- SELECT chart_type, encodings, bind_ok, plot_sql
-- FROM decide_plot('Compare refund rate by team and language', source := 'ticket_summary', local_only := true);
-- SELECT * FROM decide_plot_query('Compare refund rate by team and language', source := 'ticket_summary', local_only := true);
-- ---------------------------------------------------------------------------
