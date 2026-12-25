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
  max_rows/max_pairs, needs_clarification, low_confidence, bind_error). Use when the user asks for
  text-to-SQL, natural language to SQL, inline DECIDE filters, compliance audits, policy or
  data-quality checks, column mapping, messy or multilingual CSV/Parquet ingestion, entity
  resolution, fuzzy join, record linkage, deduplication, multi-level taxonomy or category tree
  classification, or generating a chart / visualization in DuckDB.
version: 2026.12.24
user-invocable: false
---

# Anofox Decide — Decision-Model SQL Primitives Suite

**Extension:** `anofox_decide` v2026.12.24 | **DuckDB:** v2.0 (`DECIDE` PEG dialect + functions) & v1.5.6 (functions) | **Dual naming:** `decide_*` and `anofox_decide_*`

Instead of letting an LLM hallucinate free-form SQL strings, `anofox_decide` decomposes every operation into **calibrated, bounded-choice decision-model calls** grounded in DuckDB's live catalog (`decide_catalog()`), bind-verified before execution.

## Decision Tree: Which Primitive Should You Use?

| Goal | DuckDB 2.0 PEG (`SET current_dialect = 'decide';`) | DuckDB 1.5.6+ Portable Function | Compile-Only / Audit Mode |
|---|---|---|---|
| **Text → SQL (single / templated / `CHOOSE` / `PARTS`)** | `DECIDE '<q>' [WITH (...)] [CHOOSE \| PARTS ...]` | `decide_query('<q>', ...)` | `DECIDE SQL '<q>'` / `decide_sql('<q>', ...)` |
| **Scaffold PEG template from catalog** | — | `decide_sql_template()`, `decide_sql_template('tbl')`, or `(catalog, schema, tables, sample_values, sample_limit)` | Returns editable `VARCHAR` template |
| **Inline `DECIDE` in `SELECT`/`WHERE`/`ORDER BY`** | `SELECT ... WHERE DECIDE '<pred>' [ON col]` | `decide_compile_query('<sql>')` / `decide_row_state(...)` | `DECIDE SQL (<SELECT ...>)` / `decide_compile_sql('<sql>')` |
| **Policy & data-quality audit (`pass`/`review`/`fail`)** | `DECIDE CHECK [SUMMARY] ON <src> [WITH (...)] [(rules)]` | `decide_check(src[, rules], ...)` / `decide_check_summary(...)` | `DECIDE CHECK [SUMMARY] SQL ON <src>` / `decide_compile_sql('SELECT * FROM decide_check(...)')` |
| **1:1 semantic schema mapping & ETL** | `DECIDE MAP FROM <src> INTO <tgt> [WITH (...)]` | `decide_map(src, tgt, ...)` | `DECIDE MAP SQL FROM ...` / `decide_map_columns(src, tgt, ...)` |
| **2-stage semantic join & entity resolution** | `FROM a DECIDE JOIN b ON '<criterion>' [WITH (...)]` | `decide_join(left, right, criterion, ...)` | `DECIDE SQL (SELECT ... FROM a DECIDE JOIN b ...)` / `decide_compile_sql('SELECT * FROM decide_join(...)')` |
| **Hierarchical taxonomy classification** | — | `decide_classify_tree(src, text_col, tax_tbl, ...)` | — (executes level-synchronous beam search) |
| **Verified `anofox-visualization` `::ROLE` chart SQL** | `DECIDE PLOT '<q>' [FROM <src>] [WITH (...)]` | `decide_plot_query('<q>', ...)` | `DECIDE PLOT SQL '<q>'` / `decide_plot('<q>', ...)` |
| **Catalog & telemetry inspection** | `EXPLAIN` / `EXPLAIN ANALYZE` | `decide_catalog()` / `decide_stats()` | `EXPLAIN` runs **0** model calls on scan/audit functions |

## Sharp Agent Pitfalls Checklist

1. **No `TEMP` tables or uncommitted writes in scan/profile inputs**: `DecideIntrospectCatalog` and `VerifyDecideSqlBind` run on the caller's `ClientContext` (so `decide_catalog()` sees `TEMP` tables), but runtime sampling, profiling, and scanning (`decide_check`, `decide_map` source, `decide_join`, `decide_classify_tree`, `decide_plot`) open a secondary read-only `Connection(*context.db)`. `TEMP` tables and `SELECT` queries referencing `TEMP` or uncommitted `BEGIN` writes fail with `Fix: COMMIT or materialize into a non-TEMP table first`. Always use committed permanent (non-`TEMP`) tables or `SELECT` over committed tables / inline `VALUES`.
2. **DuckDB 2.0 PEG vs. 1.5.6**: `SET current_dialect = 'decide';` and `DECIDE ...` require DuckDB 2.0+. For DuckDB 1.5.6 compatibility, always use `decide_query`, `decide_sql`, `decide_compile_sql`, `decide_check`, `decide_map`, `decide_join`, `decide_classify_tree`, `decide_plot`. Note: PEG `WITH (...)` accepts both `=` and `:=`, whereas SQL table functions require `:=`.
3. **Never ship `model := 'stub'` or `verify := false` in real queries**: `stub` returns deterministic constants and `verify := false` disables final intent verification. Omit `model` (to use `anofox_decide_model`) or pass a real model like `'laya-multilingual'`.
4. **`decide_plot_query` requires `LOAD anofox_visualization;`**: `decide_plot_query` checks DuckDB's `TypeCatalogEntry` for `anofox_visualization` role types **before** making any model calls (0 wasted calls). If not loaded, use `decide_plot(...)` or `DECIDE PLOT SQL '...'`. Also, `DECIDE PLOT ... FROM tbl` / `source := 'tbl'` plots raw `SELECT * FROM tbl` without aggregation—use `WITH (tables := ['tbl'])` for end-to-end Text→SQL→Chart aggregation, or `FROM <pre_aggregated_table>`.
5. **`COMMENT ON` authoring contract**: `ExtractCatalogCommentRules` turns each `COMMENT ON COLUMN` directly into a `min_p := 0.70` claim (`"Value satisfies column policy: <comment>"`), falling back to `COMMENT ON TABLE` only when no column comments exist (and erroring if neither exists and `rules` is omitted). Always write clean, positive, declarative policy phrasing (never `'TODO'` or `'legacy'`).
6. **Parameter bounds & defaults**:
   - `decide_check`: `review_margin` (`0.10`, `[0.0, 0.45]`); `min_p` and `max_p` are **mutually exclusive** per rule; `max_rows` (`10000`, `> 0`).
   - `decide_map` / `decide_map_columns`: `sample_rows` (`10`, `[0, 100]`; `0` = column names and types only, no source values), `min_confidence` (`0.70`, `[0.40, 1.0]`), `allow_partial` (`false`; when `true`, accepts and projects `needs_review` mappings with `0.40 <= p < min_confidence`).
   - `decide_join`: `top_k` (`5`, `[1, 50]`), `threshold` (`0.80`), `review_threshold` (`0.55`, `0 < review_threshold <= threshold < 1`), `max_pairs` (`5000`, `>= 1`), `max_rows` (`100000` per side, `>= 1`), `one_to_one` (`false`). A NULL `block_on` key matches nothing.
   - `decide_classify_tree`: `beam_width` (`2`, `[1, 10]`), `min_confidence` (`0.50`, `[0.0, 1.0)`), `max_depth` (`8`, `[1, 32]`), `max_rows` (`10000`).
7. **`local_only := true` & `reference_date`**: Pass `local_only := true` to enforce offline-only execution atomically. Anchor relative dates (`'last quarter'`) with `reference_date := DATE '2025-05-01'`.

## DuckDB 2.0 PEG Dialect (`SET current_dialect = 'decide';`)

```text
SET current_dialect = 'decide';

-- 1. Text -> SQL (execute vs compile-only)
DECIDE 'Top 5 departments by total card spend from March to May 2025';
DECIDE SQL 'Top 5 departments by total card spend from March to May 2025';

-- 2. Multi-template routing (CHOOSE) and composable CTEs (PARTS / COMBINE)
DECIDE 'Monthly revenue and refund count'
PARTS (
    rev 'Monthly revenue': (SELECT date_trunc('month', invoices.created_at) AS m, SUM(invoices.amount) AS revenue FROM invoices GROUP BY 1),
    ref 'Monthly refunds' ON (ref.m = rev.m): (SELECT date_trunc('month', tickets.created_at) AS m, COUNT(*) AS refunds FROM tickets WHERE tickets.category = 'refund' GROUP BY 1)
)
COMBINE (SELECT part_rev.m, part_rev.revenue, COALESCE(part_ref.refunds, 0) AS refunds FROM part_rev LEFT JOIN part_ref USING (m));

-- 3. Inline DECIDE compiler (standalone WHERE DECIDE resolves structured predicates to pure SQL)
DECIDE SQL (
    SELECT id, body FROM tickets
    WHERE DECIDE 'customer requests a refund'
    ORDER BY DECIDE SCORE 'frustration' ON body ['calm', 'frustrated', 'angry'] DESC
);

-- 4. Policy audits (omit rules to auto-derive from COMMENT ON COLUMN)
DECIDE CHECK ON expenses WITH (id_col := 'expense_id', review_margin := 0.10);
DECIDE CHECK SUMMARY ON expenses WITH (id_col := 'expense_id');
DECIDE CHECK SQL ON expenses (
    valid_biz 'Clear business purpose and vendor' (min_p := 0.65),
    personal  'Personal entertainment or alcohol'   (max_p := 0.35)
);

-- 5. Schema mapping ETL (<src> accepts table, view, .csv/.parquet/.json, or SELECT e.g. read_csv(..., delim=';'))
DECIDE MAP SQL FROM 'examples/data/vendor_export_de.csv' INTO invoices WITH (sample_rows := 10);
INSERT INTO invoices DECIDE MAP FROM 'examples/data/vendor_export_de.csv' INTO invoices WITH (min_confidence := 0.65);

-- 6. Semantic Join (outputs left_id, right_id, left_row, right_row, match_p, match_status, lexical_score, candidate_rank)
SELECT left_id, right_id, match_p, match_status FROM crm_accounts
DECIDE JOIN erp_vendors ON 'Same legal company' WITH (block_on := ['country'], top_k := 5, one_to_one := true);

-- 7. Verified chart SQL (use WITH (tables := [...]) for Text->SQL->Chart, or FROM <pre_aggregated_tbl>)
DECIDE PLOT SQL 'Monthly revenue by channel' WITH (tables := ['invoices']);
DECIDE PLOT 'Monthly revenue by channel' WITH (tables := ['invoices']);
```

### PEG Template-Hole & Composition Reference

| PEG Construct | Purpose |
|---|---|
| `?name[opt1, opt2, ...]` | Expression or literal choice (`NONE` omits a `SELECT` item) |
| `?agg[SUM, AVG, ...](expr)` | Aggregate / function identifier choice |
| `?dept(SELECT ...)` | Live read-only subquery populating candidate options |
| `FROM ?tbl[t1, t2]` | Table choice in `FROM` / `JOIN` |
| `?d:DATE`, `?n:NUMBER`, `?s:TEXT`, `?b:BOOL` | Typed literal slot filled from prompt extraction |
| `JOIN? <table> <cond>` / `WHERE? <expr>` / `AND? <expr>` / `LIMIT? <n \| ?slot:NUMBER>` | Optional clauses pruned when `false` |
| `ORDER BY <expr> ?dir[DESC, ASC]` | Sort direction choice |
| `CHOOSE (name 'desc': (...), ...)` | 1-of-N routing across complete templates |
| `PARTS (name 'desc' [ON (a.k = b.k)]: (...), ...)` / `COMBINE (...)` | Composable SQL-first parts (`part_<name>` CTEs) with automatic FK/Steiner bridging; omit `FROM` in `COMBINE` with `?dim[*]`/`?metric[*]` wildcards or reference `part_<name>` |

## Portable SQL Functions (DuckDB 1.5.6 & 2.0.1)

```sql
-- Catalog & template scaffolding (0/1/5-arg positional overloads)
SELECT * FROM decide_catalog();
SELECT decide_sql_template();

-- DEMO ONLY: model := 'stub' returns deterministic constants & verify := false skips intent verification.
-- Omit model or pass a real model (e.g. 'laya-multilingual') and keep verify := true in production.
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

```sql
-- needs: a registered model (e.g. laya-multilingual) and your target tables
-- Portable 1.5.6+ signatures for all 7 primitives:
SELECT row_id, rule_name, verdict, probability
FROM decide_check('expenses', [{'name': 'valid_biz', 'rule': 'Clear business purpose', 'min_p': 0.65}], id_col := 'expense_id');

SELECT rule_name, total_rows, pass_count, review_count, fail_count, pass_rate, worst_row_id
FROM decide_check_summary('expenses', MAP {'valid_biz': 'Clear business purpose'});

SELECT source_col, target_col, confidence, status, cast_sql
FROM decide_map_columns('examples/data/vendor_export_de.csv', 'invoices', sample_rows := 10);

INSERT INTO invoices SELECT * FROM decide_map('examples/data/vendor_export_de.csv', 'invoices', min_confidence := 0.70);

SELECT left_id, right_id, match_p, match_status
FROM decide_join('crm_accounts', 'erp_vendors', 'Same legal company', block_on := ['country'], top_k := 5, one_to_one := true);

SELECT row_id, leaf_id, path, confidence, abstained, runner_up_path
FROM decide_classify_tree('support_inbox', 'message_text', 'support_taxonomy', beam_width := 2, min_confidence := 0.50);

SELECT chart_type, encodings, bind_ok, plot_sql
FROM decide_plot('Monthly revenue by channel', tables := ['invoices']);
```

### Named Parameters & Return Schemas

- **`decide_sql` / `decide_query`**: `template`, `templates`, `parts`, `combine`, `part_threshold` (`0.55`), `model`, `local_only` (`false`), `catalog`, `schema`, `tables`, `min_confidence` (`0.65`), `sample_values` (`true`), `sample_limit` (`25`), `reference_date`, `verify` (`true`). `decide_sql` returns `(sql, status, confidence, clarification, slots, tables, bind_ok, decisions)`.
- **`decide_compile_sql` / `decide_compile_query`**: `model`, `local_only`, `catalog`, `schema`, `tables`, `min_confidence` (`0.65`), `sample_values` (`true`), `sample_limit` (`25`), `reference_date`.
- **`decide_row_state(col1, ...)`**: variadic row-to-compact-JSON serializer skipping `NULL`s, deduplicating JOIN column names (`col_2`, ...), and truncating strings >1024 bytes with `'...'`.
- **`decide_check(source[, rules], ...)` / `decide_check_summary`**: `rules` is the **2nd positional argument** (`MAP {'name': 'rule'}` or `[{'name', 'rule', 'min_p'|'max_p', 'column'}]`; omit to derive from `COMMENT ON`). Params: `id_col`, `review_margin` (`0.10`), `model`, `local_only`, `max_rows` (`10000`). Returns `(row_id, rule_name, verdict, probability, threshold, direction, state_preview)` / summary `(rule_name, total_rows, pass_count, review_count, fail_count, pass_rate, mean_probability, worst_row_id, worst_probability)`.
- **`decide_map_columns(source, target, ...)` / `decide_map`**: `sample_rows` (`10`; `0` = names and types only), `min_confidence` (`0.70`), `allow_partial` (`false`), `model`, `local_only`. `decide_map_columns` returns `(source_col, source_type, target_col, target_type, confidence, status, cast_sql, sample_preview, projected_sql)` with statuses `mapped`, `needs_review`, `unmapped`, `missing_required` (`NOT NULL` without `DEFAULT`).
- **`decide_join(left_source, right_source, criterion, ...)`**: `left_cols`, `right_cols`, `left_id_col`, `right_id_col`, `block_on`, `top_k` (`5`), `threshold` (`0.80`), `review_threshold` (`0.55`), `max_pairs` (`5000`), `max_rows` (`100000`), `one_to_one` (`false`), `include_unmatched` (`false`), `model`, `local_only`. Returns `(left_id, right_id, left_row, right_row, match_p, match_status, lexical_score, candidate_rank)`.
- **`decide_classify_tree(source, text_col, taxonomy_table, ...)`**: `id_col`, `parent_col`, `label_col`, `desc_col`, `row_id_col`, `beam_width` (`2`), `min_confidence` (`0.50`), `max_depth` (`8`), `max_rows` (`10000`), `model`, `local_only`. Returns `(row_id, text, leaf_id, leaf_label, path, path_ids, confidence, level_probs, abstained, runner_up_path, runner_up_confidence)`.
- **`decide_plot(prompt[, template], ...)` / `decide_plot_query`**: `source` plus `decide_sql` params. `decide_plot` returns `(plot_sql, data_sql, chart_type, encodings, title, status, confidence, bind_ok, decisions)`.
- **`decide_catalog([catalog, schema, tables])`**: returns 18 columns `(catalog_name, schema_name, relation_name, relation_type, relation_comment, schema_comment, column_name, column_type, category, column_comment, is_pk, is_not_null, is_unique, has_default, default_sql, enum_values, foreign_keys, check_constraints)`.

## Observability (`EXPLAIN` / `EXPLAIN ANALYZE` / `decide_stats()`)

- On scan/audit functions (`decide_sql`, `decide_compile_sql`, `decide_check`, `decide_map_columns`, `decide_join`, `decide_classify_tree`, `decide_plot`), `EXPLAIN` performs **0 model calls** (`Plan Calls: 0 (deferred to scan)`). (`bind_replace` execute forms compile at bind time.)
- `EXPLAIN ANALYZE` *executes* the query and surfaces `Model`, `Device`, `Model Calls`, `Inference Time`, `HTTP Retries`, `Tokens`, and `Estimated Cost` on DuckDB 2.0+. `SELECT * FROM decide_stats();` reports `'last_query'` and `'session'` scopes on both DuckDB 1.5.6 and 2.0.1.

```sql
SELECT * FROM decide_stats();
```

## Troubleshooting `needs_clarification` and Status Codes

| `status` | Meaning | What to do |
|---|---|---|
| `needs_clarification` | Candidate tables or slot choices are near-ties | Read `clarification` from `decide_sql(...)`, narrow `tables := ['...']` or `catalog := '...'`, or rephrase |
| `low_confidence` | Overall calibrated confidence is below `min_confidence` | Inspect `decisions` JSON in `decide_sql(...)`, supply `template := $$...$$`, or lower `min_confidence` |
| `bind_error` | Specialized SQL failed DuckDB's binder | Inspect `sql` from `decide_sql(...)` and check column/table names or non-`TEMP` visibility |
| `fallback_recommended` | Final `verify := true` intent check flagged a mismatch | Inspect `sql` and `decisions`, refine prompt/template, or pass `verify := false` |

Reference pages: [Architecture](https://github.com/DataZooDE/anofox-decide/blob/main/docs/ARCHITECTURE.md), [DECIDE SQL Suite Guide](https://github.com/DataZooDE/anofox-decide/blob/main/docs/guides/04-decide-sql-suite.md), [Functions](https://github.com/DataZooDE/anofox-decide/blob/main/docs/api/01-functions.md#natural-language-to-sql).
