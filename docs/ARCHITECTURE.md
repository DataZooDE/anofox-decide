# Architecture & Design

**anofox-decide** brings calibrated, bounded-choice decision-model primitives directly into DuckDB SQL—combining a zero-reserved-keyword DuckDB 2.0 contextual PEG dialect (`SET current_dialect = 'decide'`) with full DuckDB 1.5.6 table- and scalar-function parity.

---

## 1. Background & Motivation: Why Decision Models Instead of Free-Form LLMs?

Traditional "Text-to-SQL" and "LLM-in-SQL" integrations ask a generative language model to emit arbitrary SQL strings or unconstrained JSON. In production analytics, that design has three structural failure modes:

1. **Schema hallucination & invalid syntax**: Free-form generators invent non-existent tables, columns, joins, or dialect-specific functions.
2. **Uncalibrated confidence & silent errors**: A generative LLM produces plausible-looking SQL or labels even when the user's question is ambiguous or out-of-distribution—offering no principled way to abstain or ask for clarification.
3. **High latency & non-reproducibility**: Autoregressive decoding token-by-token is slow, sensitive to prompt phrasing, and hard to batch across thousands of table rows.

**anofox-decide** adopts a **bounded-choice decision-model architecture** (inspired by Ramp's decision-model reporting pattern and grounded in NLI / cross-encoder scoring models such as `laya-multilingual`, Liquid `d1.2`, and `clef-2`):

- Instead of generating unconstrained SQL from scratch, **anofox-decide** introspects DuckDB's live catalog (`DecideIntrospectCatalog`) to construct a **finite, schema-grounded candidate space** (tables, columns, join paths, aggregations, filter values, chart roles, or taxonomy siblings).
- The decision model scores each candidate hypothesis with **calibrated probabilities** (`[0.0, 1.0]`).
- When the top candidate is below `min_confidence` or locked in a near-tie, the engine **abstains cleanly** (`status = 'needs_clarification'`, returning a `clarification` prompt) rather than silently running a wrong query.
- Every synthesized query is **bound-checked against DuckDB** (`bind_ok`) before execution or inspection.

---

## 2. High-Level System Architecture

```mermaid
flowchart LR
    SQL["User SQL Query"] --> Surface{"SQL Surface"}
    Surface -->|"DuckDB 2.0 PEG Dialect<br/>(SET current_dialect = 'decide')"| PEG["DecideDialectExtension<br/>(DecideTokenizer + PEG Rules)"]
    Surface -->|"DuckDB 1.5.6+ Standard SQL"| Fn["decide_* / anofox_decide_*<br/>Table & Scalar Functions"]
    PEG -->|"Desugars to standard AST"| Fn
    Fn --> Mode{"Execution Mode"}
    Mode -->|"DECIDE <OP> ... / decide_query / decide_map"| Exec["Execute Verified SQL<br/>(bind_replace -> SubqueryRef)"]
    Mode -->|"DECIDE SQL (...) / DECIDE <OP> SQL / decide_sql"| Audit["Compile-Only Audit<br/>(SQL + bind_ok + decisions JSON)"]
    Fn --> Cat["DecideIntrospectCatalog<br/>(Read-only secondary Connection)"]
    Fn --> Model["Calibrated Decision Model<br/>(laya-multilingual / d1.2 / clef-2 / remote)"]
    Model --> Stats["DecideScopedStats & DecideSessionStats<br/>(EXPLAIN / EXPLAIN ANALYZE / decide_stats())"]
```

### Dual-Surface Design (Zero Reserved Keywords)

1. **DuckDB 2.0 Contextual PEG Dialect (`SET current_dialect = 'decide'`)**:
   - Implemented in `src/decide_peg_dialect.cpp` via `DecideDialectExtension` (registered through `DialectExtension::Register`) and `DecideTokenizer`.
   - Adds contextual PEG grammar rules (`DecideSelectAtom`, `DecideChooseAtom`, `DecidePartsAtom`, `DecideCompileSelectAtom`, `DecideCheckSelectAtom*`, `DecideMapSelectAtom*`, `DecidePlotSelectAtom*`, `DecideSemanticJoin`, `DecideExprBinary`, `DecideExprChoice`, `DecideExprScore`, and `?slot[...]` / `?WHERE` / `?AND` / `?LIMIT` rules) **without reserving any global SQL keywords**.
   - Every PEG construct lowers cleanly at parse/transform time to standard DuckDB `TableFunctionRef` or `FunctionExpression` AST nodes (`anofox_decide_*`).
2. **DuckDB 1.5.6 Parity (`decide_*` & `anofox_decide_*`)**:
   - Every capability is exposed as a standard DuckDB table or scalar function (`decide_sql`, `decide_query`, `decide_compile_sql`, `decide_compile_query`, `decide_check`, `decide_check_summary`, `decide_map_columns`, `decide_map`, `decide_join`, `decide_classify_tree`, `decide_plot`, `decide_plot_query`, `decide_catalog`, `decide_row_state`, `decide_stats`, plus `anofox_decide_*` aliases).

### Universal Execution vs. Compiled-SQL Symmetry

Every SQL-synthesizing primitive supports two symmetric modes:

| Mode | PEG Dialect | Table Function | Output |
| :--- | :--- | :--- | :--- |
| **Execute** | `DECIDE '...'` / `DECIDE MAP ...` / `DECIDE PLOT ...` | `decide_query` / `decide_map` / `decide_plot_query` / `decide_compile_query` | Streams the actual result rows via `bind_replace` → `SubqueryRef` (pushes projections/filters into native & attached tables). |
| **Compile & Audit** | `DECIDE SQL (...)` / `DECIDE MAP SQL ...` / `DECIDE CHECK SQL ...` / `DECIDE PLOT SQL ...` | `decide_sql` / `decide_compile_sql` / `decide_sql(..., verify := true)` / `decide_plot` | Compiles and verifies (`bind_ok`) the generated SQL **without executing the data query**, returning the specialized SQL, `status`, `confidence`, and `decisions` JSON. |

---

## 3. Deep DuckDB Catalog & Metadata Integration

`DecideIntrospectCatalog` (in `src/decide_sql_catalog.cpp`, exposed to users via `decide_catalog()`) inspects live DuckDB metadata across native catalogs and attached catalogs (Parquet, Postgres, DuckLake, etc.):

- **Relations & Comments**: `COMMENT ON SCHEMA`, `COMMENT ON TABLE`, `COMMENT ON VIEW`, and `COMMENT ON COLUMN`.
- **Constraints & Types**: `PRIMARY KEY` (`is_pk`), `NOT NULL` (`is_not_null`), `UNIQUE` (`is_unique`), `DEFAULT` expressions (`has_default`, `default_sql`), `FOREIGN KEY` edges (`foreign_keys`), `CHECK` constraints (`check_constraints`), and `ENUM` value lists (`enum_values`).
- **Bounded Sample Profiling**: When `sample_values := true` (up to `sample_limit`), bounded distinct samples are profiled to help disambiguate categorical columns and filter literals.

> [!IMPORTANT]
> **Why `TEMP` Tables Are Rejected**: `DecideIntrospectCatalog` and the read-only verification/profiling engines open a separate read-only secondary `Connection` against the `DatabaseInstance` so they never mutate or deadlock the caller's transaction. Because DuckDB `TEMP` tables live exclusively in the caller's session-local `temp` catalog, they are invisible to secondary connections. Any `TEMP` table passed to `decide_check`, `decide_map`, `decide_join`, `decide_classify_tree`, `decide_plot`, or `decide_sql` is rejected early with an actionable `Fix:` hint to materialize a permanent table or pass a `SELECT` query.

---

## 4. Observability: `EXPLAIN`, `EXPLAIN ANALYZE`, and `decide_stats()`

```mermaid
flowchart TD
    Bind["Bind Phase (EXPLAIN)"] -->|"0 Model Calls"| Meta["Resolve Provider & Device<br/>Emit Plan Calls: 0 (deferred to scan)"]
    Scan["InitGlobal / Scan Phase (EXPLAIN ANALYZE)"] --> Scope["DecideScopedStats"]
    Scope --> Exec["Batched Model Inference"]
    Exec -->|"Records batches, questions, dedup_hits,<br/>http_requests, http_retries, refusals,<br/>inference_ms, tokens, cost_usd"| SStats["DecideSessionStats<br/>(last_query & session_total)"]
    Scope -->|"PopulateDecideExplainMetrics"| Explain["EXPLAIN ANALYZE extra_info<br/>(DuckDB 2.0) & decisions JSON"]
    SStats --> TableFn["SELECT * FROM decide_stats()"]
```

- **Zero Bind-Time Model Calls**: `EXPLAIN` resolves the model `Provider` and `Device` without invoking any inference or HTTP request, reporting `Plan Calls: 0 (deferred to scan)` in `ToString` hooks (`DecideSqlToString`, `DecideCheckToString`, `DecideMapToString`, `DecideJoinToString`, `DecideTaxonomyToString`, `DecidePlotToString`).
- **Runtime Telemetry**: `DecideScopedStats` wraps execution and feeds `PopulateDecideExplainMetrics` (in `src/include/decide_stats.hpp`), surfacing `Model`, `Device`, `Model Calls` (`batches / questions / dedup hits`), `Inference Time`, `HTTP Retries`, `Tokens`, and `Estimated Cost` in `EXPLAIN ANALYZE` (`extra_info` on DuckDB 2.0), in the `decisions` JSON `metrics` object, and in `decide_stats()` (`last_query` and `session_total` scopes).

---

## 5. Under the Hood: The Six Primitives & Composable SQL

### 5.1 Composable Text→SQL (`CHOOSE`, `PARTS`/`COMBINE`, FK Steiner Bridging)
- **Single-template & Catalog-driven**: `DECIDE '<question>'` and `?slot[...]` holes in PEG templates (`decide_sql_template()`) score schema-valid candidates.
- **Multi-template Routing (`CHOOSE`)**: `DECIDE '<question>' CHOOSE (label 'hint': (SELECT ...), ...)` routes a question to the highest-scoring SQL branch before filling its slots.
- **Composable `PARTS` / `COMBINE`**: `PARTS (p1 'hint' ON (expr): (SELECT ...), ...)` selects relevant CTE parts above `part_threshold` and merges them via `COMBINE (SELECT ...)` with **FK Steiner graph bridging** and **anti-fan-out CTEs** to prevent unintended row multiplication across multi-hop joins.

### 5.2 Inline `DECIDE` Compiler (`DECIDE SQL (<SELECT ...>)`)
- **Compile-Time Schema Resolution** (`src/decide_inline_compile.cpp`): Rewrites `DECIDE '<predicate>' [ON <expr>]`, `DECIDE CHOICE '<prompt>' [...]`, and `DECIDE SCORE '<prompt>' [...]` inside a `SELECT` into concrete catalog column references and pure-SQL `WHERE` predicates—zero row-by-row model calls at runtime when the predicate resolves statically against schema/ENUM/FK metadata.
- **Runtime Row State (`decide_row_state`)**: When row-level semantic evaluation is required at execution time, `decide_row_state(col1, col2, ...)` serializes deduplicated column-name/value pairs (capped at 1024 bytes per field) for scalar `decide_probability` / `decide_choice` / `decide_score` evaluation.

### 5.3 `DECIDE CHECK` / `decide_check` / `decide_check_summary`
- **Catalog-Comment Policy Rules**: When explicit rules are omitted, `ExtractCatalogCommentRules` automatically derives audit rules from `COMMENT ON COLUMN` and `COMMENT ON TABLE` metadata.
- **Clean-State NLI Scoring**: Evaluates each `(row, rule)` pair against a clean row state without policy-prose contamination, supporting both `min_p` (must satisfy) and `max_p` (must not violate) directions.
- **Verdict Banding**: Classifies each pair into `pass`, `review`, or `fail` using the rule threshold and `review_margin` (in `[0.0, 0.45]`). `decide_check_summary` aggregates per-rule `total_rows`, `pass_count`, `review_count`, `fail_count`, `pass_rate`, `mean_probability`, `worst_row_id`, and `worst_probability`.

### 5.4 `DECIDE MAP` / `decide_map_columns` / `decide_map`
- **Kuhn-Munkres Hungarian 1:1 Matching**: Solves optimal bipartite assignment between source columns (from CSV/Parquet/JSON/table/view/`SELECT`) and target table columns, padded with unmatched dummy columns so low-confidence or extra source columns stay unmapped rather than forced into bad matches.
- **Type & `ENUM` Priors + `DEFAULT` Preservation**: Combines semantic header/sample similarity with type compatibility and `ENUM` value overlap, while respecting target `DEFAULT` expressions (`has_default`) and `NOT NULL` constraints.
- **Non-ISO Date Parsing**: Automatically synthesizes `COALESCE(..., CAST(TRY_STRPTIME(CAST(src AS VARCHAR), fmt) AS DATE/TIMESTAMP))` expressions in `cast_sql` and `projected_sql` for `decide_map` (`bind_replace` → `SubqueryRef`).

### 5.5 `DECIDE JOIN` / `decide_join`
- **Two-Stage Blocking & Shortlisting**:
  - **Stage 1 (Lexical Blocking)**: Normalizes text (ASCII-folding), builds sorted unique padded 3-grams (`trigrams`) and tokens, optionally partitions on `block_on` columns, and computes token + 3-gram Jaccard (`SortedJaccard`) to shortlist the `top_k` (`[1, 50]`) candidates per left row. Enforces `max_pairs` before any model call.
  - **Stage 2 (Batched Pairwise Reranking)**: Scores shortlisted pairs in batched `DecideEvaluate` calls against `criterion`, banding into `match` (`>= threshold`), `review` (`>= review_threshold`), and `no_match`. Optional `one_to_one := true` applies Hungarian 1:1 assignment; `include_unmatched := true` preserves unmatched left rows.

### 5.6 `decide_classify_tree`
- **Auto-Discovery & Cycle Guard**: Auto-discovers `id_col` (`PRIMARY KEY` or `id`/`node_id`), `parent_col` (self-referencing `FOREIGN KEY` or `parent_id`), `label_col` (`label`/`name`/`title`), and `desc_col` (`description`/`desc`). Runs a **3-color DFS cycle check** (`0=unvisited, 1=visiting, 2=visited`) and orphan check before scanning any source rows.
- **Level-Synchronous Batched Beam Search**: Traverses arbitrarily deep taxonomies level-by-level in batched model calls with configurable `beam_width` (`[1, 10]`) and `max_depth` (`[1, 32]`), computing exact conditional path probabilities (`level_probs`, `confidence`), `runner_up_path`, and early abstention (`abstained` when below `min_confidence`) with non-abstained leaf recovery.

### 5.7 `DECIDE PLOT` / `decide_plot` / `decide_plot_query`
- **Schema-Constrained Chart Synthesis**: Combines Text→SQL (`data_sql`) with a bounded chart-type whitelist (`BARCHART`, `BARCHART_STACKED`, `LINECHART`, `SCATTER`, `HEATMAP`, `BOXPLOT`, `KPI`, `TABLE`) and `anofox-visualization` `::ROLE` casts (`::XAXIS`, `::YAXIS`, `::CATEGORY`, `::YFORMAT`, `::TITLE`, etc.) to emit standalone verified `plot_sql`.
- **Early `TypeCatalogEntry` Check**: `decide_plot_query` checks DuckDB's live `TypeCatalogEntry` for `anofox_visualization` role types **before** making any model calls—failing fast with an actionable `Fix:` pointing to `LOAD anofox_visualization` or `decide_plot(...)` with **0 wasted model calls**.
