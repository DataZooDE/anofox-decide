-- examples/10_semantic_join.sql
-- Two-stage semantic joins & entity resolution with DECIDE JOIN (DuckDB 2.0 PEG dialect):
--   1. Blocking on country + accent-folded 3-gram/token shortlist (Stage 1)
--   2. Calibrated batched pairwise reranking + 1:1 Hungarian assignment (Stage 2)
--   3. DECIDE SQL (SELECT ... FROM a DECIDE JOIN b ON '...') to inspect auto-discovered IDs & columns
--   4. Observability: EXPLAIN (0 model calls) and decide_stats()
--   5. (Commented at bottom) DuckDB 1.5.x portable function surface (decide_join)
--
--   run it:  duckdb -unsigned -c ".read examples/10_semantic_join.sql"
-- offline: no (the first CALL decide_download fetches ~0.7 GB once into ~/.cache/anofox-decide)

LOAD anofox_decide;
SET current_dialect = 'decide';

CALL decide_download('laya-multilingual');
SET anofox_decide_model = 'laya-multilingual';

-- ---------------------------------------------------------------------------
-- Setup: CRM Accounts & ERP Vendors (no shared key; umlauts & legal suffixes)
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE crm_accounts (
    account_id   VARCHAR PRIMARY KEY,
    account_name VARCHAR NOT NULL,
    city         VARCHAR,
    country      VARCHAR,
    industry     VARCHAR
);

CREATE OR REPLACE TABLE erp_vendors (
    vendor_id   VARCHAR PRIMARY KEY,
    vendor_name VARCHAR NOT NULL,
    city        VARCHAR,
    country     VARCHAR,
    category    VARCHAR
);

INSERT INTO crm_accounts SELECT * FROM read_csv('examples/data/crm_accounts.csv');
INSERT INTO erp_vendors  SELECT * FROM read_csv('examples/data/erp_vendors.csv');

-- ---------------------------------------------------------------------------
-- 1. Inspect the auto-discovered concrete SQL (0 model calls)
-- ---------------------------------------------------------------------------
DECIDE SQL (
    SELECT left_id, right_id, match_p, match_status
    FROM crm_accounts DECIDE JOIN erp_vendors
      ON 'Same company or legal entity'
      WITH (block_on = ['country'], top_k = 5, threshold = 0.75)
    WHERE match_status = 'match'
);

-- ---------------------------------------------------------------------------
-- 2. Execute 2-stage semantic join with 1:1 Hungarian matching
-- ---------------------------------------------------------------------------
SELECT left_id,
       right_id,
       round(match_p, 3) AS match_p,
       match_status,
       round(lexical_score, 3) AS lexical_score,
       candidate_rank
FROM crm_accounts DECIDE JOIN erp_vendors
  ON 'Same company or legal entity'
  WITH (
      block_on = ['country'],
      top_k = 3,
      threshold = 0.70,
      review_threshold = 0.50,
      one_to_one = true,
      include_unmatched = true,
      local_only = true
  )
ORDER BY left_id;

-- ---------------------------------------------------------------------------
-- 3. Observability: EXPLAIN (0 model calls) and session telemetry
-- ---------------------------------------------------------------------------
EXPLAIN
SELECT left_id, right_id, match_p
FROM crm_accounts DECIDE JOIN erp_vendors
  ON 'Same company or legal entity'
  WITH (block_on = ['country'], top_k = 3);

SELECT scope, model, provider, device, batches, questions, dedup_hits,
       round(inference_ms, 2) AS inference_ms, input_tokens, cost_usd
FROM decide_stats()
ORDER BY scope, model;

-- ---------------------------------------------------------------------------
-- 4. Portable DuckDB 1.5.x & 2.0 function surface (works in any SQL dialect):
-- SELECT left_id, right_id, round(match_p, 3) AS match_p, match_status
-- FROM decide_join(
--     'crm_accounts',
--     'erp_vendors',
--     'Same company or legal entity',
--     block_on := ['country'],
--     top_k := 3,
--     threshold := 0.70,
--     review_threshold := 0.50,
--     one_to_one := true,
--     local_only := true
-- )
-- WHERE match_status IN ('match', 'review')
-- ORDER BY left_id;
-- ---------------------------------------------------------------------------
