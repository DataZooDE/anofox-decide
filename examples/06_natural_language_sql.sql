-- examples/06_natural_language_sql.sql
-- Natural language to SQL using DuckDB 2.0's native DECIDE PEG dialect and the local
-- in-process 'laya-multilingual' decision model (no API key, 100% local after the one-time
-- model download, enforced with local_only = true).
--
-- Covers:
--   1. Activating the DuckDB 2.0 PEG dialect (SET current_dialect = 'decide';)
--   2. Scaffolding an editable PEG template from the live catalog (decide_sql_template)
--   3. Zero-template DECIDE SQL inspection (compile & bind-verify without executing)
--   4. Inline PEG SQL template ("SQL with decision holes": ?dim, ?agg, JOIN?, WHERE?, AND?, LIMIT?)
--   5. Live subquery-backed options (?country(SELECT DISTINCT ...)) & CTE composition
--   6. Querying an ATTACHed secondary catalog with DECIDE
--   7. (Commented at bottom) DuckDB 1.5.x portable function surface (decide_query / decide_sql)
--
--   run it:  duckdb -unsigned < examples/06_natural_language_sql.sql
-- (use `duckdb < ...` once the extension is installed from the community repository)
-- offline: no (the first CALL decide_download fetches ~0.7 GB once into ~/.cache/anofox-decide)

LOAD anofox_decide;
SET current_dialect = 'decide';

-- Download once (cached in ~/.cache/anofox-decide) and select the local in-process model:
CALL decide_download('laya-multilingual');
SET anofox_decide_model = 'laya-multilingual';

-- Optional hosted alternatives instead of the local model above:
--   -- Free hosted via OpenRouter (export OPENROUTER_API_KEY=...):
--   --   SET anofox_decide_allow_remote = true;
--   --   SELECT decide_register_model('perplexity/pplx-decider-v1.3:free', 'openrouter');
--   --   SET anofox_decide_model = 'perplexity/pplx-decider-v1.3:free';
--   -- Liquid AI D1 (export LIQUID_API_KEY=...):
--   --   SET anofox_decide_allow_remote = true;
--   --   SELECT decide_register_model('d1.2', 'liquid');
--   --   SET anofox_decide_model = 'd1.2';

-- ---------------------------------------------------------------------------
-- Setup: a small Northwind-style relational schema with FKs, comments,
-- and an ATTACHed archive database.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE customers (
    customer_id  VARCHAR PRIMARY KEY,
    company_name VARCHAR NOT NULL,
    country      VARCHAR NOT NULL
);
COMMENT ON TABLE customers IS 'Customer accounts with company name and country';

CREATE OR REPLACE TABLE orders (
    order_id     INTEGER PRIMARY KEY,
    customer_id  VARCHAR REFERENCES customers(customer_id),
    order_date   DATE NOT NULL,
    freight      DOUBLE NOT NULL,
    ship_country VARCHAR NOT NULL
);
COMMENT ON TABLE orders IS 'Sales orders with order_date, freight cost, and ship_country';

INSERT INTO customers VALUES
    ('ALFKI', 'Alfreds Futterkiste', 'Germany'),
    ('ERNSH', 'Ernst Handel',        'Austria'),
    ('QUICK', 'QUICK-Stop',          'Germany');

INSERT INTO orders VALUES
    (10248, 'ALFKI', DATE '1997-03-14',  32.38, 'Germany'),
    (10258, 'ERNSH', DATE '1997-04-17', 140.51, 'Austria'),
    (10263, 'ERNSH', DATE '1997-05-23', 146.06, 'Austria'),
    (10285, 'QUICK', DATE '1997-08-20',  76.83, 'Germany'),
    (10301, 'ALFKI', DATE '1998-01-12',  45.08, 'Germany');

ATTACH ':memory:' AS nw_archive;
CREATE TABLE nw_archive.legacy_orders (
    order_id     INTEGER PRIMARY KEY,
    order_date   DATE NOT NULL,
    freight      DOUBLE NOT NULL,
    ship_country VARCHAR NOT NULL
);
INSERT INTO nw_archive.legacy_orders VALUES
    (9001, DATE '1996-11-05', 120.00, 'Germany'),
    (9002, DATE '1996-12-18', 250.00, 'Austria');

-- ---------------------------------------------------------------------------
-- 1. Scaffold an editable PEG template directly from DuckDB's live catalog
-- ---------------------------------------------------------------------------
SELECT decide_sql_template('orders') AS orders_template;

-- ---------------------------------------------------------------------------
-- 2. Zero-template DECIDE SQL: inspect compiled SQL & confidence without executing
-- ---------------------------------------------------------------------------
DECIDE SQL 'Total freight by ship_country in 1997' WITH (tables = ['orders'], local_only = true);

-- ---------------------------------------------------------------------------
-- 3. Inline PEG SQL template: date-span extraction ('March to May 1997')
--    and multi-number disambiguation ('top 2 ... over 50')
-- ---------------------------------------------------------------------------
DECIDE SQL 'Top 2 customers by total freight from March to May 1997 over 50' WITH (local_only = true)
FROM orders o
JOIN? customers c USING (customer_id)
SELECT
    ?dim[c.company_name, o.ship_country, NONE] AS breakdown,
    ?agg[SUM, AVG, COUNT](o.freight) AS total_freight
WHERE? o.order_date BETWEEN ?from:DATE AND ?to:DATE
  AND? o.freight >= ?min_freight:NUMBER
GROUP BY ALL
ORDER BY total_freight ?dir[DESC, ASC]
LIMIT? ?top_n:NUMBER;

-- ---------------------------------------------------------------------------
-- 4. Execute read-only with live subquery-backed options (?country(SELECT ...))
-- ---------------------------------------------------------------------------
DECIDE 'Total freight by ship_country for Austria in 1997' WITH (local_only = true)
SELECT o.ship_country, round(?agg[SUM, AVG, COUNT](o.freight), 2) AS total_freight
FROM orders o
WHERE o.ship_country = ?country(SELECT DISTINCT country FROM customers ORDER BY country)
  AND? o.order_date BETWEEN ?from:DATE AND ?to:DATE
GROUP BY ALL;

-- ---------------------------------------------------------------------------
-- 5. Compose DECIDE inside a standard CTE over an ATTACHed secondary catalog
-- ---------------------------------------------------------------------------
WITH archived AS (
    DECIDE 'Total archived freight by ship_country in 1996'
    WITH (catalog = 'nw_archive', tables = ['legacy_orders'], local_only = true)
    SELECT ship_country, ?agg[SUM, COUNT](freight) AS archived_freight
    FROM nw_archive.main.legacy_orders
    WHERE? order_date BETWEEN ?from:DATE AND ?to:DATE
    GROUP BY ALL
    ORDER BY archived_freight ?dir[DESC, ASC]
)
SELECT * FROM archived;

-- ---------------------------------------------------------------------------
-- 6. Zero-template Support Inbox Triage analytics (multi-column & boolean filters)
--    Inspired by anofox-visualization's 'can-a-model-triage-the-support-inbox'
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE support_tickets (
    ticket_id         INTEGER PRIMARY KEY,
    created_at        DATE NOT NULL,
    language          VARCHAR NOT NULL,
    team              VARCHAR NOT NULL,
    refund            BOOLEAN NOT NULL,
    frustration_score DOUBLE NOT NULL
);

INSERT INTO support_tickets VALUES
    (1, DATE '2025-03-05', 'English', 'billing', true,  0.88),
    (2, DATE '2025-03-18', 'German',  'billing', true,  0.64),
    (3, DATE '2025-04-02', 'French',  'billing', false, 0.45),
    (4, DATE '2025-04-15', 'German',  'defect',  true,  0.90),
    (5, DATE '2025-05-12', 'French',  'defect',  true,  0.76);

DECIDE 'Average frustration score by language for billing'
WITH (tables = ['support_tickets'], local_only = true);

DECIDE 'Count of tickets by refund flag'
WITH (tables = ['support_tickets'], local_only = true);

-- ---------------------------------------------------------------------------
-- Using DuckDB prior to 2.0 (e.g. DuckDB 1.5.6)?
-- The PEG dialect requires DuckDB 2.0+, so use the portable table functions
-- decide_sql(...) and decide_query(...) with template := $$...$$ instead —
-- they support the exact same '?' decision holes via the built-in desugarer:
--
--   SELECT sql, status, confidence, bind_ok
--   FROM decide_sql('Total freight by ship_country in 1997',
--                   tables := ['orders'], local_only := true);
--
--   SELECT *
--   FROM decide_query(
--       'Total freight by ship_country for Austria in 1997',
--       template := $$
--           SELECT o.ship_country, round(?agg[SUM, AVG, COUNT](o.freight), 2) AS total_freight
--           FROM orders o
--           WHERE o.ship_country = ?country(SELECT DISTINCT country FROM customers ORDER BY country)
--             AND? o.order_date BETWEEN ?from:DATE AND ?to:DATE
--           GROUP BY ALL
--       $$,
--       local_only := true
--   );
-- ---------------------------------------------------------------------------
