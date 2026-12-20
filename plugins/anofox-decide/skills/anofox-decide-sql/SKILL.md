---
name: anofox-decide-sql
description: >
  Full Decision-Model SQL Primitives Suite and DuckDB 2.0 PEG dialect for the anofox_decide DuckDB
  extension. Covers SET current_dialect = 'decide', DECIDE, DECIDE SQL (...), CHOOSE, PARTS/COMBINE
  with FK Steiner bridging, inline DECIDE/DECIDE CHOICE/DECIDE SCORE expressions, DECIDE CHECK
  [SUMMARY] [SQL] (policy & data-quality audits from rules or COMMENT ON COLUMN), DECIDE MAP [SQL]
  (Hungarian 1:1 schema mapping ETL), DECIDE JOIN (2-stage lexical blocking + batched pairwise
  reranking), decide_classify_tree (PK/self-FK hierarchical beam search), DECIDE PLOT [SQL]
  (verified anofox-visualization ::ROLE chart SQL), decide_catalog(), decide_row_state(),
  decide_stats(), and EXPLAIN / EXPLAIN ANALYZE telemetry. Also covers full DuckDB 1.5.6 function
  parity (decide_query, decide_sql, decide_sql_template, decide_compile_sql, decide_compile_query,
  decide_check, decide_check_summary, decide_map_columns, decide_map, decide_join,
  decide_classify_tree, decide_plot, decide_plot_query), local_only := true, sample_values,
  reference_date, verify, and troubleshooting (TEMP tables, LOAD anofox_visualization,
  max_rows/max_pairs, needs_clarification, low_confidence, bind_error). Use when writing
  natural-language SQL, inline DECIDE expressions, policy audits, schema mapping, semantic joins,
  hierarchical taxonomy classification, or chart SQL synthesis in DuckDB.
version: 2026.12.22
user-invocable: false
---

# Anofox Decide — Decision-Model SQL Primitives Suite

**Extension:** `anofox_decide` v2026.12.22 | **DuckDB:** v2.0 (`DECIDE` PEG dialect + functions) & v1.5.6 (functions) | **Dual naming:** `decide_*` and `anofox_decide_*`

Instead of letting an LLM hallucinate free-form SQL strings, `anofox_decide` decomposes every operation into **calibrated, bounded-choice decision-model calls** grounded in DuckDB's live catalog (`decide_catalog()`), bind-verified before execution.

## Decision Tree: Which Primitive Should You Use?

| Goal | DuckDB 2.0 PEG (`SET current_dialect = 'decide';`) | DuckDB 1.5.6+ Portable Function | Compile-Only / Audit Mode |
|---|---|---|---|
| **Text → SQL (single / templated / `CHOOSE` / `PARTS`)** | `DECIDE '<q>' [WITH (...)] [CHOOSE \| PARTS ...]` | `decide_query('<q>', ...)` | `DECIDE SQL '<q>'` / `decide_sql('<q>', ...)` |
| **Scaffold PEG template from catalog** | — | `decide_sql_template([catalog, schema, tables, ...])` | Returns editable `VARCHAR` template |
| **Inline `DECIDE` in `SELECT`/`WHERE`/`ORDER BY`** | `SELECT ... WHERE DECIDE '<pred>' [ON col]` | `decide_compile_query('<sql>')` / `decide_row_state(...)` | `DECIDE SQL (<SELECT ...>)` / `decide_compile_sql('<sql>')` |
| **Policy & data-quality audit (`pass`/`review`/`fail`)** | `DECIDE CHECK [SUMMARY] ON <src> [WITH (...)] [(rules)]` | `decide_check(...)` / `decide_check_summary(...)` | `DECIDE CHECK [SUMMARY] SQL ON <src>` |
| **1:1 semantic schema mapping & ETL** | `DECIDE MAP FROM <src> INTO <tgt> [WITH (...)]` | `decide_map(...)` | `DECIDE MAP SQL FROM ...` / `decide_map_columns(...)` |
| **2-stage semantic join & entity resolution** | `FROM a DECIDE JOIN b ON '<criterion>' [WITH (...)]` | `decide_join(left, right, criterion, ...)` | `DECIDE SQL (SELECT ... FROM a DECIDE JOIN b ...)` |
| **Hierarchical taxonomy classification** | — | `decide_classify_tree(src, text_col, tax_tbl, ...)` | Returns `confidence`, `level_probs`, `abstained`, `runner_up_path` |
| **Verified `anofox-visualization` `::ROLE` chart SQL** | `DECIDE PLOT '<q>' [FROM <src>] [WITH (...)]` | `decide_plot_query('<q>', ...)` | `DECIDE PLOT SQL '<q>'` / `decide_plot('<q>', ...)` |
| **Catalog & telemetry inspection** | `EXPLAIN` / `EXPLAIN ANALYZE` | `decide_catalog()` / `decide_stats()` | `EXPLAIN` runs **0** model calls (`Plan Calls: 0`) |

## Sharp Agent Pitfalls Checklist

1. **No `TEMP` tables**: `DecideIntrospectCatalog` and read-only verification open a secondary `Connection`. `TEMP` tables are invisible across connections and fail with `Fix: COMMIT or materialize into a non-TEMP table first`. Always use permanent tables or pass a `SELECT` query string.
2. **DuckDB 2.0 PEG vs. 1.5.6**: `SET current_dialect = 'decide';` and `DECIDE ...` require DuckDB 2.0+. For DuckDB 1.5.6 compatibility, always use `decide_query`, `decide_sql`, `decide_compile_sql`, `decide_check`, `decide_map`, `decide_join`, `decide_classify_tree`, `decide_plot`.
3. **Inspect before executing**: `DECIDE SQL ...` / `decide_sql` / `decide_compile_sql` / `decide_map_columns` / `decide_plot` compile and bind-verify (`bind_ok`) **without running the data query**.
4. **`decide_plot_query` requires `LOAD anofox_visualization;`**: `decide_plot_query` checks DuckDB's `TypeCatalogEntry` for `anofox_visualization` role types **before** making any model calls (0 wasted calls). If not loaded, use `decide_plot(...)` or `DECIDE PLOT SQL '...'`.
5. **Parameter bounds**:
   - `decide_check`: `review_margin` in `[0.0, 0.45]`; `min_p` and `max_p` are **mutually exclusive** on each rule; `max_rows > 0`.
   - `decide_map` / `decide_map_columns`: `sample_rows` in `[1, 100]`, `min_confidence` in `[0.40, 1.0]`.
   - `decide_join`: `top_k` in `[1, 50]`, `0 < review_threshold <= threshold < 1`, `max_pairs >= 1` (guarded before model calls).
   - `decide_classify_tree`: `beam_width` in `[1, 10]`, `min_confidence` in `[0.0, 1.0)`, `max_depth` in `[1, 32]`.
6. **`local_only := true` & `reference_date`**: Pass `local_only := true` to enforce offline-only execution atomically. Anchor relative dates (`'last quarter'`) with `reference_date := DATE '2025-05-01'`.

## DuckDB 2.0 PEG Dialect (`SET current_dialect = 'decide';`)

```text
SET current_dialect = 'decide';

-- 1. Text -> SQL (execute vs compile-only)
DECIDE 'Top 5 departments by total card spend from March to May 2025';
DECIDE SQL 'Top 5 departments by total card spend from March to May 2025';

-- 2. Multi-template routing (CHOOSE) and composable CTEs (PARTS / COMBINE)
DECIDE 'Monthly revenue and refund count'
PARTS (
    rev 'Monthly revenue': (SELECT date_trunc('month', created_at) AS m, SUM(amount) AS revenue FROM invoices GROUP BY 1),
    ref 'Monthly refunds': (SELECT date_trunc('month', created_at) AS m, COUNT(*) AS refunds FROM tickets WHERE category = 'refund' GROUP BY 1)
)
COMBINE (SELECT rev.m, rev.revenue, COALESCE(ref.refunds, 0) AS refunds FROM rev LEFT JOIN ref USING (m));

-- 3. Inline DECIDE compiler
DECIDE SQL (
    SELECT id, body FROM tickets
    WHERE DECIDE 'customer requests a refund' ON body
    ORDER BY DECIDE SCORE 'frustration' ON body ['calm', 'frustrated', 'angry'] DESC
);

-- 4. Policy audits (omit rules to auto-derive from COMMENT ON COLUMN)
DECIDE CHECK ON expenses WITH (id_col := 'expense_id', review_margin := 0.10);
DECIDE CHECK SUMMARY ON expenses WITH (id_col := 'expense_id');
DECIDE CHECK SQL ON expenses (
    valid_biz 'Clear business purpose and vendor' (min_p := 0.65),
    personal  'Personal entertainment or alcohol'   (max_p := 0.35)
);

-- 5. Schema mapping ETL & Semantic Join
DECIDE MAP SQL FROM 'vendor_export_de.csv' INTO invoices WITH (sample_rows := 10);
INSERT INTO invoices DECIDE MAP FROM 'vendor_export_de.csv' INTO invoices WITH (min_confidence := 0.65);

SELECT l.id, r.id FROM crm_accounts AS l
DECIDE JOIN erp_vendors AS r ON 'Same legal company' WITH (block_on := ['country'], top_k := 5, one_to_one := true);

-- 6. Verified chart SQL (anofox-visualization ::ROLE)
DECIDE PLOT SQL 'Monthly revenue by channel' FROM invoices;
DECIDE PLOT 'Monthly revenue by channel' FROM invoices;
```

## Portable SQL Functions (DuckDB 1.5.6 & 2.0.1)

```sql
-- Catalog & template scaffolding
SELECT * FROM decide_catalog();
SELECT decide_sql_template();

-- Compile-only SQL inspection (returns sql, status, confidence, clarification, slots, tables, bind_ok, decisions)
SELECT sql, status, confidence, bind_ok
FROM decide_sql(
    'Count tickets by body',
    template       := $$FROM tickets t SELECT t.body, ?agg[COUNT, SUM] (t.id) AS total GROUP BY ALL$$,
    model          := 'stub',
    local_only     := true,
    min_confidence := 0.5,
    verify         := false
);

-- Inline DECIDE compiler & row state helper
SELECT sql, status, bind_ok
FROM decide_compile_sql(
    $$SELECT id, body FROM tickets WHERE DECIDE 'customer requests a refund' > 0.75$$,
    model := 'stub'
);
SELECT decide_row_state(1, 'refund request') AS state;
```

### Exact Named Parameters by Primitive

- **`decide_sql` / `decide_query`**: `template`, `templates`, `parts`, `combine`, `part_threshold` (`0.55`), `model`, `local_only` (`false`), `catalog`, `schema`, `tables`, `min_confidence` (`0.65`), `sample_values` (`true`), `sample_limit` (`25`), `reference_date`, `verify` (`true`).
- **`decide_compile_sql` / `decide_compile_query`**: `model`, `local_only`, `catalog`, `schema`, `tables`, `min_confidence`, `sample_values`, `sample_limit`, `reference_date`.
- **`decide_check` / `decide_check_summary`**: `id_col` (auto-detects PK), `review_margin` (`[0.0, 0.45]`), `model`, `local_only`, `max_rows`. Omit `rules` to derive from `COMMENT ON COLUMN` / `COMMENT ON TABLE`.
- **`decide_map_columns` / `decide_map`**: `sample_rows` (`[1, 100]`), `min_confidence` (`[0.40, 1.0]`), `allow_partial` (`false`), `model`, `local_only`.
- **`decide_join`**: `left_cols`, `right_cols`, `left_id_col`, `right_id_col`, `block_on`, `top_k` (`[1, 50]`), `threshold`, `review_threshold`, `max_pairs`, `one_to_one`, `include_unmatched`, `model`, `local_only`.
- **`decide_classify_tree`**: `id_col`, `parent_col`, `label_col`, `desc_col`, `row_id_col`, `beam_width` (`[1, 10]`), `min_confidence` (`[0.0, 1.0)`), `max_depth` (`[1, 32]`), `max_rows`, `model`, `local_only`.
- **`decide_plot` / `decide_plot_query`**: `source` plus all `decide_sql` named parameters.

## `COMMENT ON` Metadata & Observability (`EXPLAIN` / `decide_stats()`)

- **Metadata**: Annotate persistent tables with `COMMENT ON TABLE`, `COMMENT ON COLUMN`, `PRIMARY KEY`, `FOREIGN KEY`, `ENUM`, and `DEFAULT`—`decide_catalog()` surfaces all of them to `decide_sql`, `decide_check`, `decide_map`, `decide_join`, `decide_classify_tree`, and `decide_plot`.
- **Observability**: `EXPLAIN` performs **0 model calls** (`Plan Calls: 0 (deferred to scan)`). `EXPLAIN ANALYZE` and `SELECT * FROM decide_stats();` report `Model`, `Device`, `batches`, `questions`, `dedup_hits`, `http_retries`, `inference_ms`, `input_tokens`, `output_tokens`, and `cost_usd`.

```sql
SELECT * FROM decide_stats();
```

## Troubleshooting `needs_clarification` and Status Codes

| `status` | Meaning | What to do |
|---|---|---|
| `needs_clarification` | Candidate tables or slot choices are near-ties | Read `clarification` from `decide_sql(...)`, narrow `tables := ['...']` or `catalog := '...'`, or rephrase |
| `low_confidence` | Overall calibrated confidence is below `min_confidence` | Inspect `decisions` JSON in `decide_sql(...)`, supply `template := $$...$$`, or lower `min_confidence` |
| `bind_error` | Specialized SQL failed DuckDB's binder | Inspect `sql` from `decide_sql(...)`, check column/table names or non-`TEMP` visibility |
| `fallback_recommended` | Final `verify := true` intent check flagged a mismatch | Inspect `sql` and `decisions`, refine prompt/template, or pass `verify := false` |

Reference pages: [Architecture](https://github.com/DataZooDE/anofox-decide/blob/main/docs/ARCHITECTURE.md), [DECIDE SQL Suite Guide](https://github.com/DataZooDE/anofox-decide/blob/main/docs/guides/04-decide-sql-suite.md), [Functions](https://github.com/DataZooDE/anofox-decide/blob/main/docs/api/01-functions.md#natural-language-to-sql).
