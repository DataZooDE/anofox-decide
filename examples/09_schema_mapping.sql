-- examples/09_schema_mapping.sql
-- Semantic schema mapping & messy file ingestion with DECIDE MAP (DuckDB 2.0 PEG dialect):
--   1. Inspect proposed 1-to-1 Hungarian bipartite mapping & projected_sql via DECIDE MAP SQL
--   2. Execute verified TRY_CAST projection directly into canonical `invoices` table via INSERT INTO ... DECIDE MAP
--   3. Observe EXPLAIN (0 model calls) and session telemetry via decide_stats()
--   4. (Commented at bottom) DuckDB 1.5.x portable function surface (decide_map_columns / decide_map)
--
--   run it:  duckdb -unsigned -c ".read examples/09_schema_mapping.sql"
-- offline: no (the first CALL decide_download fetches ~0.7 GB once into ~/.cache/anofox-decide)

LOAD anofox_decide;
SET current_dialect = 'decide';

CALL decide_download('laya-multilingual');
SET anofox_decide_model = 'laya-multilingual';

-- ---------------------------------------------------------------------------
-- Setup: Canonical invoices table (with PK, ENUM, NOT NULL, DEFAULT, COMMENTs)
-- ---------------------------------------------------------------------------
CREATE TYPE curr_enum AS ENUM ('EUR', 'USD', 'GBP');

CREATE OR REPLACE TABLE invoices (
    invoice_id    VARCHAR PRIMARY KEY,
    ship_date     DATE NOT NULL,
    customer_name VARCHAR NOT NULL,
    total_amount  DOUBLE NOT NULL,
    currency      curr_enum NOT NULL,
    imported_at   TIMESTAMP DEFAULT current_timestamp
);
COMMENT ON TABLE invoices IS 'Canonical customer invoices table';
COMMENT ON COLUMN invoices.invoice_id IS 'Unique invoice number (RechnungsNr)';
COMMENT ON COLUMN invoices.ship_date IS 'Delivery or shipment date (Lieferdatum)';
COMMENT ON COLUMN invoices.customer_name IS 'Customer or company name (Kundenname)';
COMMENT ON COLUMN invoices.total_amount IS 'Gross invoice amount (Brutto_EUR)';
COMMENT ON COLUMN invoices.currency IS 'ISO 4217 currency code (Waehrung)';

-- ---------------------------------------------------------------------------
-- 1. Audit the proposed 1-to-1 mapping (German/English supplier export -> invoices)
-- ---------------------------------------------------------------------------
SELECT source_col, source_type, target_col, target_type, round(confidence, 3) AS p, status, cast_sql
FROM (
    DECIDE MAP SQL FROM 'examples/data/vendor_export_de.csv' INTO invoices
    WITH (local_only = true, min_confidence = 0.55)
)
ORDER BY status, source_col;

-- ---------------------------------------------------------------------------
-- 2. Ingest directly into canonical table via verified DECIDE MAP projection
-- ---------------------------------------------------------------------------
INSERT INTO invoices
DECIDE MAP FROM 'examples/data/vendor_export_de.csv' INTO invoices
WITH (local_only = true, min_confidence = 0.55);

SELECT invoice_id, ship_date, customer_name, total_amount, currency
FROM invoices
ORDER BY invoice_id;

-- ---------------------------------------------------------------------------
-- 3. Observability: EXPLAIN (0 model calls) and session telemetry
-- ---------------------------------------------------------------------------
EXPLAIN DECIDE MAP SQL FROM 'examples/data/vendor_export_de.csv' INTO invoices;

SELECT scope, model, provider, device, batches, questions, dedup_hits,
       round(inference_ms, 2) AS inference_ms, input_tokens, cost_usd
FROM decide_stats()
ORDER BY scope, model;

-- ---------------------------------------------------------------------------
-- 4. Portable DuckDB 1.5.x & 2.0 function surface (works in any SQL dialect):
-- SELECT source_col, target_col, round(confidence, 3) AS p, status, projected_sql
-- FROM decide_map_columns('examples/data/vendor_export_de.csv', 'invoices', local_only := true, min_confidence := 0.55);
-- INSERT INTO invoices
-- SELECT * FROM decide_map('examples/data/vendor_export_de.csv', 'invoices', local_only := true, min_confidence := 0.55);
-- ---------------------------------------------------------------------------
