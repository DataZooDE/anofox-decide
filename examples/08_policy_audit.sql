-- examples/08_policy_audit.sql
-- Semantic data-quality & policy audits with DECIDE CHECK (DuckDB 2.0 PEG dialect):
--   1. Inline multi-rule policy audit (min_p / max_p / review_margin) over corporate expenses
--   2. Aggregate DECIDE CHECK SUMMARY (tagged as an anofox summary producer)
--   3. Zero-boilerplate catalog-comment mode using DuckDB's native COMMENT ON COLUMN
--   4. DECIDE CHECK SQL to inspect the compiled portable SQL without executing rows
--   5. (Commented at bottom) DuckDB 1.5.x portable function surface (decide_check / decide_check_summary)
--
--   run it:  duckdb -unsigned -c ".read examples/08_policy_audit.sql"
-- offline: no (the first CALL decide_download fetches ~0.7 GB once into ~/.cache/anofox-decide)

LOAD anofox_decide;
SET current_dialect = 'decide';

CALL decide_download('laya-multilingual');
SET anofox_decide_model = 'laya-multilingual';

-- ---------------------------------------------------------------------------
-- Setup: ACME Corporate Expense Claims (with PK, ENUM, CHECK, and COMMENTs)
-- ---------------------------------------------------------------------------
CREATE TYPE expense_cat AS ENUM (
    'Travel', 'Software', 'Meals', 'Office Supplies', 'Personal', 'Training', 'Hardware', 'Cloud'
);

CREATE OR REPLACE TABLE expenses (
    expense_id  VARCHAR PRIMARY KEY,
    employee    VARCHAR NOT NULL,
    category    expense_cat NOT NULL,
    amount_eur  DOUBLE CHECK (amount_eur > 0),
    merchant    VARCHAR,
    description VARCHAR,
    notes       VARCHAR
);
COMMENT ON TABLE expenses IS 'ACME corporate expense claims for semantic policy audit';
COMMENT ON COLUMN expenses.description IS 'Legitimate business expense matching the claimed category';
COMMENT ON COLUMN expenses.notes IS 'Operational notes free of personal IBAN, phone, or private email PII';

INSERT INTO expenses
SELECT expense_id, employee, category::expense_cat, amount_eur, merchant, description, notes
FROM read_csv('examples/data/expenses_audit.csv');

-- ---------------------------------------------------------------------------
-- 1. Inline multi-rule policy audit (pass / review / fail)
-- ---------------------------------------------------------------------------
SELECT row_id, rule_name, verdict, round(probability, 3) AS p, threshold, direction, state_preview
FROM (
    DECIDE CHECK ON expenses WITH (local_only = true, review_margin = 0.10) (
        category_match 'The description matches the claimed expense category' (min_p = 0.70),
        no_pii         'Contains personal email, phone number, IBAN, or SSN'  (max_p = 0.25, column = 'notes'),
        business_only  'Expense is a legitimate business expense (no personal/alcohol)' (min_p = 0.70)
    )
)
WHERE verdict <> 'pass'
ORDER BY row_id, rule_name;

-- ---------------------------------------------------------------------------
-- 2. Aggregate summary per rule (auto-discoverable by anofox-visualization)
-- ---------------------------------------------------------------------------
DECIDE CHECK SUMMARY ON expenses WITH (local_only = true) (
    category_match 'The description matches the claimed expense category' (min_p = 0.70),
    no_pii         'Contains personal email, phone number, IBAN, or SSN'  (max_p = 0.25, column = 'notes'),
    business_only  'Expense is a legitimate business expense (no personal/alcohol)' (min_p = 0.70)
);

-- ---------------------------------------------------------------------------
-- 3. Zero-boilerplate catalog-comment mode (rules derived from COMMENT ON COLUMN)
-- ---------------------------------------------------------------------------
DECIDE CHECK SQL ON expenses;

DECIDE CHECK SUMMARY ON expenses WITH (local_only = true);

-- ---------------------------------------------------------------------------
-- 4. Observability: EXPLAIN (0 model calls) and session telemetry
-- ---------------------------------------------------------------------------
EXPLAIN DECIDE CHECK ON expenses;

SELECT scope, model, provider, device, batches, questions, dedup_hits,
       round(inference_ms, 2) AS inference_ms, input_tokens, cost_usd
FROM decide_stats()
ORDER BY scope, model;

-- ---------------------------------------------------------------------------
-- 5. Portable DuckDB 1.5.x & 2.0 function surface (works in any SQL dialect):
-- SELECT * FROM decide_check(
--     'expenses',
--     [
--         {'name': 'category_match', 'rule': 'The description matches the claimed expense category', 'min_p': 0.70},
--         {'name': 'no_pii',         'rule': 'Contains personal email, phone number, IBAN, or SSN',  'max_p': 0.25, 'column': 'notes'}
--     ],
--     id_col := 'expense_id',
--     review_margin := 0.10,
--     local_only := true
-- );
-- SELECT * FROM decide_check_summary('expenses', local_only := true);
-- ---------------------------------------------------------------------------
