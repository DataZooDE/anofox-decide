-- examples/06_natural_language_sql.sql
-- Natural language to SQL with anofox_decide using a real local in-process decision model
-- (laya-multilingual on the built-in ggml engine — no API key, 100% local after the one-time
-- model download, enforced with local_only := true).
--
-- Covers:
--   1. Catalog-driven PEG template scaffolding (decide_sql_template)
--   2. Zero-template SQL compilation & bind verification (decide_sql)
--   3. Templated SQL with inline '?' decision holes, date spans & multi-number disambiguation
--   4. Read-only execution via decide_query + live subquery-backed options (?country(SELECT ...))
--   5. Querying an ATTACHed secondary catalog
--   6. DuckDB 2.0 native DECIDE PEG dialect (commented so this file also parses on DuckDB 1.5.6)
--
--   run it:  duckdb -unsigned < examples/06_natural_language_sql.sql
-- (use `duckdb < ...` once the extension is installed from the community repository)
-- offline: no (the first CALL decide_download fetches ~0.7 GB once into ~/.cache/anofox-decide)

LOAD anofox_decide;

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
-- 1. Scaffold an editable PEG SQL template directly from DuckDB's live catalog
-- ---------------------------------------------------------------------------
SELECT decide_sql_template('orders') AS orders_template;

-- Positional 5-arg overload: (catalog, schema, tables, sample_values, sample_limit)
SELECT decide_sql_template(NULL, NULL, ['orders', 'customers'], true, 25) AS sampled_template;

-- ---------------------------------------------------------------------------
-- 2. Zero-template inspection: compile & bind-verify without executing
-- ---------------------------------------------------------------------------
SELECT sql, status, round(confidence, 3) AS confidence, bind_ok, tables, slots
FROM decide_sql(
    'Total freight by ship_country in 1997',
    tables     := ['orders'],
    local_only := true
);

-- ---------------------------------------------------------------------------
-- 3. Templated SQL with inline '?' decision holes, optional clauses,
--    date-span extraction ('March to May 1997'), and multi-number
--    disambiguation ('top 2 ... over 50').
-- ---------------------------------------------------------------------------
SELECT sql, status, round(confidence, 3) AS confidence, bind_ok, slots
FROM decide_sql(
    'Top 2 customers by total freight from March to May 1997 over 50',
    template := $$
        FROM orders o
        JOIN? customers c USING (customer_id)
        SELECT
            ?dim[c.company_name, o.ship_country, NONE] AS breakdown,
            ?agg[SUM, AVG, COUNT](o.freight) AS total_freight
        WHERE? o.order_date BETWEEN ?from:DATE AND ?to:DATE
          AND? o.freight >= ?min_freight:NUMBER
        GROUP BY ALL
        ORDER BY total_freight ?dir[DESC, ASC]
        LIMIT? ?top_n:NUMBER
    $$,
    local_only := true
);

-- ---------------------------------------------------------------------------
-- 4. Execute read-only via decide_query (TableFunction::bind_replace)
--    with live subquery-backed option values: ?country(SELECT DISTINCT ...)
-- ---------------------------------------------------------------------------
SELECT *
FROM decide_query(
    'Total freight by ship_country for Austria in 1997',
    template := $$
        SELECT o.ship_country, round(?agg[SUM, AVG, COUNT](o.freight), 2) AS total_freight
        FROM orders o
        WHERE o.ship_country = ?country(SELECT DISTINCT country FROM customers ORDER BY country)
          AND? o.order_date BETWEEN ?from:DATE AND ?to:DATE
        GROUP BY ALL
    $$,
    local_only := true
);

-- ---------------------------------------------------------------------------
-- 5. Query across an ATTACHed secondary catalog (SQLite, Postgres, Iceberg, ...)
-- ---------------------------------------------------------------------------
SELECT *
FROM decide_query(
    'Total archived freight by ship_country in 1996',
    catalog  := 'nw_archive',
    tables   := ['legacy_orders'],
    template := $$
        SELECT ship_country, ?agg[SUM, COUNT](freight) AS archived_freight
        FROM nw_archive.main.legacy_orders
        WHERE? order_date BETWEEN ?from:DATE AND ?to:DATE
        GROUP BY ALL
        ORDER BY archived_freight ?dir[DESC, ASC]
    $$,
    local_only := true
);

-- ---------------------------------------------------------------------------
-- 6. DuckDB 2.0 native PEG dialect (uncomment on DuckDB 2.0+):
--
--   SET current_dialect = 'decide';
--
--   -- Zero-template drop-in execution:
--   DECIDE 'Top 2 ship countries by total freight in 1997' WITH (local_only = true);
--
--   -- Inspect compiled SQL & decision trace without executing:
--   DECIDE SQL 'Top 2 ship countries by total freight in 1997' WITH (local_only = true);
--
--   -- Inline PEG template inside a CTE:
--   WITH q AS (
--       DECIDE 'Order count by ship_country in 1997' WITH (local_only = true)
--       SELECT o.ship_country, ?agg[COUNT, SUM](o.order_id) AS total_orders
--       FROM orders o
--       WHERE? o.order_date BETWEEN ?from:DATE AND ?to:DATE
--       GROUP BY ALL
--       ORDER BY total_orders ?dir[DESC, ASC]
--   )
--   SELECT * FROM q;
-- ---------------------------------------------------------------------------
