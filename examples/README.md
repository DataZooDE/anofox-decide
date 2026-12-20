# Examples

Runnable SQL for `anofox_decide` using real decision models (local in-process `laya-multilingual` by default — no API key required after the one-time download). Run any example from the repository root (the data paths are relative to it):

```bash
duckdb -unsigned < examples/01_quickstart.sql
```

(`-unsigned` loads the extension from a local build; with the extension installed from the
community repository, plain `duckdb` works.)

| File | What it shows | Model |
|---|---|---|
| [`01_quickstart.sql`](01_quickstart.sql) | The whole SQL surface (binary, choice, score, decision, table, many) | local `laya-multilingual` |
| [`02_support_triage.sql`](02_support_triage.sql) | Refund, routing and frustration for tickets, then accuracy / Brier / ECE against labels | local `laya-multilingual` |
| [`03_scoring_many_rows.sql`](03_scoring_many_rows.sql) | Scoring a table: concurrency, retries, timeouts, and which SQL shape is fast | local `laya-multilingual` |
| [`04_compare_models.sql`](04_compare_models.sql) | Several hosted models on the same labelled tickets, side by side | hosted (keys) |
| [`05_local_model.sql`](05_local_model.sql) | Downloading and running local in-process models (`laya-*` / `julia-*` via built-in ggml) | local `laya-multilingual` |
| [`06_natural_language_sql.sql`](06_natural_language_sql.sql) | DuckDB 2.0 `DECIDE` PEG dialect (`SET current_dialect = 'decide'`, `DECIDE`, `DECIDE SQL`, inline `?` holes, CTEs, `ATTACH`ed catalogs; pre-2.0 hint at bottom) | local `laya-multilingual` |
| [`07_inline_decide_expressions.sql`](07_inline_decide_expressions.sql) | Inline `WHERE DECIDE '...'`, `DECIDE CHOICE`, `DECIDE SCORE`, `DECIDE SQL (...)` compilation, `decide_catalog()`, `EXPLAIN`, and `decide_stats()` | local `laya-multilingual` |
| [`08_policy_audit.sql`](08_policy_audit.sql) | Semantic data-quality & policy audits with `DECIDE CHECK [SUMMARY] [SQL]` and `COMMENT ON COLUMN` catalog-driven rules | local `laya-multilingual` |
| [`09_schema_mapping.sql`](09_schema_mapping.sql) | Semantic 1-to-1 schema mapping & messy German/English CSV ingestion with `DECIDE MAP [SQL]` | local `laya-multilingual` |
| [`10_semantic_join.sql`](10_semantic_join.sql) | Two-stage semantic joins & entity resolution with `DECIDE JOIN` (blocking, trigram shortlist, batched reranking, 1:1 Hungarian assignment) | local `laya-multilingual` |
| [`11_taxonomy_classification.sql`](11_taxonomy_classification.sql) | Hierarchical 3-level support taxonomy classification with `decide_classify_tree` (PK/self-FK auto-discovery, beam search, early abstention) | local `laya-multilingual` |
| [`12_decide_plot.sql`](12_decide_plot.sql) | Text → SQL → Verified `anofox-visualization` `::ROLE` chart SQL with `DECIDE PLOT [SQL]` | local `laya-multilingual` |

Examples `01`–`06` are parse-checked under `test/cpp/test_decide_docs.cpp` on every build, and `06`–`12` are verified live on `laya-multilingual`. Swap in any hosted provider (OpenRouter, Liquid AI, TypeSafe, Cloudflare, Google, OpenAI) as shown in `01`–`06` and [`docs/guides/02-choosing-a-model.md`](../docs/guides/02-choosing-a-model.md).

`data/support_tickets.csv` is a small hand-written set of eight labelled tickets (refund yes/no, owning
team). For a real comparison use a few hundred of your own; the 200-ticket evaluation in
[`docs/EVALUATION.md`](../docs/EVALUATION.md) shows how.
