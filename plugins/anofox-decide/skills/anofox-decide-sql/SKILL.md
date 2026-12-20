---
name: anofox-decide-sql
description: >
  Natural-language-to-SQL generation and DuckDB 2.0 PEG dialect with the anofox_decide DuckDB
  extension. Covers SET current_dialect = 'decide', DECIDE and DECIDE SQL statements, WITH (...)
  options, CTE composition, and inline PEG template holes (?name[...], ?agg[SUM, AVG] (x),
  ?dept(SELECT ...), ?d:DATE, ?n:NUMBER, ?s:TEXT, ?b:BOOL, FROM ?tbl[...], JOIN?, WHERE?, AND?,
  ORDER BY ... ?dir[DESC, ASC], LIMIT?). Covers the portable function surface (DuckDB 1.5.6 and
  2.0.1) decide_query (read-only execution via bind_replace across native and attached
  SQLite/Postgres/MySQL/Iceberg/DuckLake catalogs), decide_sql (8-column inspection and bind
  verification), and decide_sql_template (catalog-driven PEG template scaffolding). Also covers
  local_only := true offline SQL generation, sample_values := true, reference_date, verify, and
  troubleshooting needs_clarification, low_confidence, bind_error, and fallback_recommended. Use
  when translating plain-English analytical questions into DuckDB SQL, building templated SQL with
  decision holes, or debugging decide_query / decide_sql results.
version: 2026.12.21
user-invocable: false
---

# Anofox Decide — Natural Language to SQL (`DECIDE` & `decide_query`)

**Extension:** `anofox_decide` v2026.12.21 | **DuckDB:** v2.0 (`DECIDE` PEG dialect + functions) & v1.5.6 (functions) | **Dual naming:** `decide_*` and `anofox_decide_*`

Instead of letting an LLM hallucinate free-form SQL strings, `anofox_decide` decomposes natural-language
analytical questions into bounded decision-model calls over DuckDB's live catalog, specializes a DuckDB
`SelectStatement` AST, and bind-verifies it against the catalog before execution.

## Critical gotchas

1. **Inspect before executing when unsure: use `decide_sql` or `DECIDE SQL`.** `decide_sql` compiles and
   bind-verifies the SQL without executing it, returning `sql`, `status`, `confidence`, `clarification`,
   `slots`, `tables`, `bind_ok`, and `decisions`. `decide_query` executes read-only via `bind_replace` and
   throws an `InvalidInputException` if `status != 'ok'` or `!bind_ok`.
2. **Use `decide_query` / `decide_sql` for DuckDB 1.5.6 + 2.0.1 portability.** `SET current_dialect = 'decide';`
   and `DECIDE '...'` require DuckDB 2.0's Packrat PEG parser. `decide_query`, `decide_sql`, and
   `decide_sql_template` work identically on both DuckDB 1.5.6 and 2.0.1 (including `template := $$...$$`).
3. **Read-only is enforced.** `decide_query` rewrites itself via `TableFunction::bind_replace` into a
   single `SELECT_STATEMENT` `SubqueryRef`. DDL/DML is never generated or executed.
4. **Offline SQL generation uses `local_only := true`.** Download a local model once (e.g.
   `CALL decide_download('laya-multilingual')`) and pass `local_only := true` so no prompt or schema
   metadata ever leaves the machine.
5. **Categorical value probing (`sample_values`) defaults to `true` in `decide_sql`/`decide_query` (`false` in `decide_sql_template`).** It runs a bounded 4096-row prefix scan (`sample_limit := 25`) on the selected table and its FK neighbors so string filter columns see example values. Pass `sample_values := false` (or `local_only := true`) when using a remote provider if you want to keep cell values strictly local.
6. **Anchor relative dates with `reference_date`.** Phrases like `'last quarter'` or `'last 30 days'`
   resolve against `current_date` unless you pass `reference_date := DATE '2025-05-01'`.

## DuckDB 2.0 PEG dialect (`SET current_dialect = 'decide';`)

```text
SET current_dialect = 'decide';

-- A. Zero-template drop-in query (executes read-only):
DECIDE 'Top 5 departments by total card spend from March to May 2025';

-- B. Inspect compiled SQL, status, confidence, and decision trace (never executes):
DECIDE SQL 'Top 5 departments by total card spend from March to May 2025';

-- C. Compose inside CTEs, subqueries, CREATE TABLE AS, or anofox_plot(...):
WITH q AS (
    DECIDE 'Monthly revenue by channel in 2025' WITH (catalog = 'pg_prod')
)
SELECT anofox_plot(q) FROM q;

-- D. Inline PEG SQL template ("SQL with decision holes"):
DECIDE 'Average card spend by vendor per quarter for Engineering over 500'
FROM card_spend s
JOIN? vendors v USING (vendor_id)
JOIN? departments d USING (department_id)
SELECT
    date_trunc(?grain['day', 'week', 'month', 'quarter'], s.spend_date) AS period,
    ?dim[v.name, d.name, s.category, NONE] AS breakdown,
    ?agg[SUM, AVG, MAX, COUNT](s.amount) AS spend
WHERE? d.name = ?dept(SELECT DISTINCT name FROM departments)
  AND? s.spend_date BETWEEN ?from:DATE AND ?to:DATE
  AND? s.amount >= ?min_amt:NUMBER
GROUP BY ALL
ORDER BY spend ?dir[DESC, ASC]
LIMIT? ?top_n:NUMBER;
```

| PEG Construct | Purpose |
|---|---|
| `?name[opt1, opt2, ...]` | Expression or literal choice (`NONE` omits a `SELECT` item) |
| `?agg[SUM, AVG, ...](expr)` | Aggregate / function identifier choice |
| `?dept(SELECT ...)` | Live read-only subquery populating candidate options |
| `FROM ?tbl[t1, t2]` | Table choice in `FROM` / `JOIN` |
| `?d:DATE`, `?n:NUMBER`, `?s:TEXT`, `?b:BOOL` | Typed literal slot filled from prompt extraction |
| `JOIN? <table> <cond>` | Optional join (pruned when `false`) |
| `WHERE? <expr>` / `AND? <expr>` | Optional filter predicates (pruned when `false`) |
| `ORDER BY <expr> ?dir[DESC, ASC]` | Sort direction choice |
| `LIMIT? <n \| ?slot:NUMBER>` | Optional limit clause (pruned when `false`) |
| `CHOOSE (name 'desc': (...), ...)` | 1-of-N routing across complete templates (use when reports have incompatible shapes) |
| `PARTS (name 'desc' [ON (...)]: (...), ...)` | Composable SQL-first parts with automatic FK/Steiner bridging and N:1 rooting (use `ON (...)` for views/parquet without FKs) |
| `COMBINE (SELECT ?dim[*], ?metric[*], ?period[*])` | Optional outer `SELECT` over selected `PARTS`, expanding wildcards to selected parts only |

## Portable SQL functions (`decide_sql`, `decide_query`, `decide_sql_template`)

```sql
-- Scaffold an editable PEG template from the live catalog (works offline):
SELECT decide_sql_template();

-- Inspect & bind-verify without executing (uses stub here; pass a real model for real answers):
SELECT sql, status, confidence, clarification, bind_ok
FROM decide_sql(
    'Count tickets by body',
    template       := $$
        FROM tickets t
        SELECT t.body, ?agg[COUNT, SUM] (t.id) AS total
        GROUP BY ALL
    $$,
    model          := 'stub',
    local_only     := true,
    min_confidence := 0.5,
    verify         := false
);
```

```sql
-- needs: a registered decision model and your target tables (native or attached catalog)
SELECT *
FROM decide_query(
    'Top 5 departments by total card spend from March to May 2025',
    catalog        := 'pg_prod',
    sample_values  := true,
    sample_limit   := 25,
    reference_date := DATE '2025-06-01',
    local_only     := true
);
```

### Named parameters (`decide_sql` and `decide_query`)

`question` (required `VARCHAR`), `template` (`VARCHAR`, default `NULL`), `templates` (`MAP(VARCHAR, VARCHAR)` or `STRUCT(name, [description,] sql)[]`), `parts` (`MAP(VARCHAR, VARCHAR)` or `STRUCT(name, [description,] [on,] sql)[]`), `combine` (`VARCHAR`, requires `parts`), `part_threshold` (`DOUBLE`, default `0.55`), `model` (`VARCHAR`, default `NULL` → `anofox_decide_model`), `local_only` (`BOOLEAN`, default `false`), `catalog` (`VARCHAR`, default `NULL`), `schema` (`VARCHAR`, default `NULL`), `tables` (`VARCHAR[]`, default `NULL`), `min_confidence` (`DOUBLE`, default `0.65`), `sample_values` (`BOOLEAN`, default `true` in `decide_sql`/`decide_query`, `false` in `decide_sql_template`), `sample_limit` (`BIGINT`, default `25`), `reference_date` (`DATE`, default `NULL` → `current_date`), `verify` (`BOOLEAN`, default `true`).

### `decide_sql` output columns (1 row)

`sql` (`VARCHAR`), `status` (`VARCHAR`: `'ok'`, `'needs_clarification'`, `'low_confidence'`, `'bind_error'`, `'fallback_recommended'`), `confidence` (`DOUBLE`), `clarification` (`VARCHAR`), `slots` (`MAP(VARCHAR, VARCHAR)`), `tables` (`VARCHAR[]`), `bind_ok` (`BOOLEAN`), `decisions` (`VARCHAR` JSON audit trace, including `"metrics"`).

### Inline `DECIDE` expressions (`DECIDE SQL (...)`, `decide_compile_sql`, `decide_compile_query`)

Under `SET current_dialect = 'decide';`, `DECIDE '...'`, `DECIDE CHOICE '...' ['a', 'b']`, and `DECIDE SCORE '...' ['low', 'high']` can be embedded directly in `SELECT`, `WHERE`, `GROUP BY`, or `ORDER BY`:
- Standalone `WHERE DECIDE '...'` resolves structured predicates (`ENUM`, `DATE`, numeric, sampled strings) to pure SQL with 0 per-row model calls, or falls back to `anofox_decide_probability(<chosen_col>, ...) >= 0.5`.
- Wrap in `DECIDE SQL (<SELECT ...>)` (or `decide_compile_sql(...)`) to inspect the concrete compiled SQL without executing; run directly (or `decide_compile_query(...)`) to execute.
- `decide_catalog()` exposes live catalog metadata; `EXPLAIN` performs 0 model calls; `EXPLAIN ANALYZE` and `decide_stats()` surface runtime batches, tokens, latency, device, and cost.

### Semantic Policy Audits (`DECIDE CHECK`, `decide_check`, `decide_check_summary`)

- Use `DECIDE CHECK [SUMMARY] [SQL] ON <table> [WITH (...)] [(rule_name 'rule' [(min_p = ..., max_p = ..., column = ...)], ...)]` or portable `decide_check` / `decide_check_summary`.
- Omit `rules` to automatically derive semantic audit rules from `COMMENT ON COLUMN` metadata and auto-detect `PRIMARY KEY` as `id_col`.
- `decide_check_summary` is tagged `anofox.contract = '1'`, `anofox.output = 'summary'` for `anofox-visualization` auto-discovery.

### Semantic Schema Mapping (`DECIDE MAP`, `decide_map_columns`, `decide_map`)

- Use `DECIDE MAP [SQL] FROM <source> INTO <target> [WITH (min_confidence = 0.70, allow_partial = false, sample_rows = 10)]` or portable `decide_map_columns` / `decide_map`.
- Uses 1-to-1 Kuhn-Munkres (Hungarian) bipartite matching with type + `ENUM` overlap priors; emits `missing_required` for `NOT NULL` target columns without `DEFAULT`.

### Semantic Joins & Entity Resolution (`DECIDE JOIN`, `decide_join`)

- Use `FROM a DECIDE JOIN b ON '<criterion>' [WITH (block_on = ['...'], top_k = 5, threshold = 0.80, one_to_one = true)]` under `SET current_dialect = 'decide';`, or portable `decide_join('a', 'b', '<criterion>', ...)`.
- `DECIDE SQL (SELECT ... FROM a DECIDE JOIN b ON '...')` resolves auto-detected `PRIMARY KEY`s (`left_id_col`, `right_id_col`) and descriptive columns (`left_cols`, `right_cols`) into concrete SQL with 0 model calls.

### Text to Visualization (`DECIDE PLOT`, `decide_plot`, `decide_plot_query`)

- Use `DECIDE PLOT [SQL] '<prompt>' [FROM <source>] [WITH (...)]` or portable `decide_plot` / `decide_plot_query`.
- `decide_plot` synthesizes and verifies `anofox-visualization` `::ROLE` SQL (`::XAXIS`, `::YAXIS`, `::CATEGORY`, `::BARCHART`, `::BARCHART_STACKED`, `::LINECHART`, `::SCATTER`, `::HEATMAP`, `::BOXPLOT`, `::KPI`, `::TABLE`, `::YFORMAT`, `::TITLE`) and is tagged `anofox.family = 'decide'` with category `viz`.
- `decide_plot_query` executes the generated `::ROLE` SQL directly via `bind_replace` when `anofox_visualization` is loaded, or throws `Fix: LOAD anofox_visualization; or use DECIDE PLOT SQL '...' / decide_plot(...)`.

## Troubleshooting `needs_clarification` and status codes

| `status` | Meaning | What to do |
|---|---|---|
| `needs_clarification` | Two or more candidate tables or slot choices are near-ties | Read `clarification` from `decide_sql(...)`, narrow `tables := ['...']` or `catalog := '...'`, or rephrase the prompt |
| `low_confidence` | Overall calibrated confidence is below `min_confidence` | Inspect `decisions` JSON in `decide_sql(...)`, supply an explicit `template := $$...$$`, or lower `min_confidence` |
| `bind_error` | Specialized SQL failed DuckDB's binder | Inspect `sql` from `decide_sql(...)` and check column/table names or attached catalog visibility |
| `fallback_recommended` | Final `verify := true` intent check flagged a mismatch | Inspect `sql` and `decisions`, refine the template or prompt, or re-run with `verify := false` after review |

Reference pages: [Functions](https://github.com/DataZooDE/anofox-decide/blob/main/docs/api/01-functions.md#natural-language-to-sql),
[Local models](https://github.com/DataZooDE/anofox-decide/blob/main/docs/api/03-local-models.md).
