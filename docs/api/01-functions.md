# Functions

Every function is available as `anofox_decide_<name>` and as the short alias `decide_<name>`.
`duckdb_functions()` carries a description, parameter names and a runnable example for each.

- [What you can ask](#what-you-can-ask)
- [Function reference](#function-reference)
- [Natural Language to SQL](#natural-language-to-sql)
- [Several questions at once](#several-questions-at-once)
- [NULLs](#nulls)
- [Scoring many rows](#scoring-many-rows)

## What you can ask

Every question has a **kind**. You write the question and, for the kinds that need them, the answers —
at query time, per row if you like.

| Kind | You provide | You get | Function |
|---|---|---|---|
| `binary` | a statement | the probability (0 to 1) that it holds for the text | `decide_probability`, and `decide_decision` with a threshold |
| `choice` | a question and a list of options | the best option, plus the probability of each | `decide_choice` |
| `score` | a question and an ordered rubric of 2 to 10 levels, lowest first | the expected level (0-based, e.g. `1.4` between `frustrated` and `angry`), plus the probability of each level | `decide_score` |

## Function reference

### Decisions

| Function | Returns | Purpose |
|---|---|---|
| `decide_probability(state, question[, model][, local_only])` | `DOUBLE` | P(`question` holds for `state`) |
| `decide_decision(state, question, threshold[, model][, local_only])` | `BOOLEAN` | `true` when that probability reaches an explicit `threshold` (0 to 1); never guessed |
| `decide_choice(state, question, options[, model][, local_only])` | `VARCHAR` | the best of a list of options |
| `decide_choice_distribution(state, question, options[, model][, local_only])` | `MAP(VARCHAR, DOUBLE)` | the probability of every option (sums to 1), so you can threshold or abstain in SQL ([Abstaining](../guides/03-evaluate-and-calibrate.md#abstaining-on-choice-questions)) |
| `decide_score(state, question, levels[, model][, local_only])` | `DOUBLE` | the expected 0-based level on an ordered rubric |
| `decide_many(state, questions[, model][, local_only])` | `VARCHAR` (JSON) | several questions about one text in one request |
| `decide_table(state, questions[, model][, local_only])` | table | the same, one row per question |
| `decide_answers(state, questions[, model][, local_only])` | `LIST(STRUCT(...))` | the rows of `decide_table` as a value: `unnest(decide_answers(...), recursive := true)` gives its columns for every row of a table, scored concurrently |

Every scoring function accepts an optional `local_only := true` argument (default `false`). When set, the extension atomically checks that the exact resolved registry entry is non-remote (`local` or `stub`) before any provider setup or network activity, even if `anofox_decide_allow_remote = true`. Every scoring query also pins the resolved model entry (provider, configuration and monotonic registration revision) on first resolution so concurrent `decide_unregister_model` / `decide_register_model` calls on another connection cannot silently mix revisions between batches or redirect an in-flight query to a remote provider. Prepared statements re-resolve fresh on each `EXECUTE`.

### Natural-language SQL functions

| Function | Returns | Purpose |
|---|---|---|
| `decide_query(question[, template][, ...])` | table | compile and execute a read-only `SELECT` from natural language (zero-template or PEG template) via `bind_replace` |
| `decide_sql(question[, template][, ...])` | table (1 row) | compile, AST-specialize, and bind-verify SQL without executing it; returns `sql`, `status`, `confidence`, `clarification`, `slots`, `tables`, `bind_ok`, `decisions` |
| `decide_sql_template([catalog, schema, tables, sample_values, sample_limit])` | `VARCHAR` | scaffold an editable PEG SQL template from DuckDB's live catalog (tables, views, comments, 2-table FKs, attached catalogs) |
| `decide_compile_sql(sql[, ...])` | table (1 row) | compile inline `DECIDE '...'`, `DECIDE CHOICE`, and `DECIDE SCORE` holes against the live catalog into concrete columns and `WHERE` predicates without executing |
| `decide_compile_query(sql[, ...])` | table | compile and execute a `SELECT` containing inline `DECIDE` expressions via `bind_replace` |
| `decide_catalog([catalog, schema, tables])` | table | inspect live catalog metadata (`catalog_name`, `schema_name`, `relation_name`, `relation_type`, `relation_comment`, `schema_comment`, `column_name`, `column_type`, `category`, `column_comment`, `is_pk`, `is_not_null`, `is_unique`, `has_default`, `default_sql`, `enum_values`, `foreign_keys`, `check_constraints`) |
| `decide_row_state(col1, ...)` | `VARCHAR` | format non-NULL row columns into compact JSON (`{"col": val, ...}`) |
| `decide_stats()` | table | inspect last-query and cumulative session telemetry (batches, questions, dedup hits, tokens, latency, device, cost) |
| `decide_check(source[, rules][, ...])` | table | audit a table, view, or `SELECT` query against semantic policy rules (`pass`/`review`/`fail`) in batched calls; omits `rules` to derive them from `COMMENT ON COLUMN` |
| `decide_check_summary(source[, rules][, ...])` | table | aggregate `decide_check` results per rule (`total_rows`, `pass_count`, `review_count`, `fail_count`, `pass_rate`, `worst_row_id`); tagged `anofox.family = 'decide'` |
| `decide_map_columns(source, target[, ...])` | table | audit & generate verified 1-to-1 Hungarian schema mapping (`source_col`, `target_col`, `confidence`, `status`, `cast_sql`, `projected_sql`) |
| `decide_map(source, target[, ...])` | table | execute verified 1-to-1 `TRY_CAST` schema mapping projection via `bind_replace` (`INSERT INTO target SELECT * FROM decide_map(...)`) |
| `decide_join(left_source, right_source, criterion[, ...])` | table | two-stage semantic join & entity resolution: Stage 1 blocks & shortlists `top_k` lexical candidates; Stage 2 reranks pairs in batched calls with `match`/`review`/`no_match` bands and optional 1:1 Hungarian assignment |
| `decide_classify_tree(source, text_col, taxonomy_table[, ...])` | table | classify text down a hierarchical taxonomy via level-synchronous batched beam search with exact conditional path probabilities and early abstention |
| `decide_plot(prompt[, template][, ...])` | table (1 row) | synthesize and verify an `anofox-visualization` `::ROLE` chart SQL query (`plot_sql`, `data_sql`, `chart_type`, `encodings`, `title`, `status`, `confidence`, `bind_ok`, `decisions`) |
| `decide_plot_query(prompt[, template][, ...])` | table | synthesize and execute an `anofox-visualization` `::ROLE` chart query via `bind_replace` when `anofox_visualization` role types are loaded |

See [Natural Language to SQL](#natural-language-to-sql) for the DuckDB 2.0 `decide` PEG dialect, all named parameters, and template syntax.

### Evaluation and calibration

See [Evaluate and calibrate](../guides/03-evaluate-and-calibrate.md) for how to use them.

| Function | Returns | Purpose |
|---|---|---|
| `decide_accuracy(p, outcome[, threshold])` | `DOUBLE` | share of rows where thresholding `p` reproduces the label (aggregate) |
| `decide_brier_score(p, outcome)` | `DOUBLE` | mean squared error of the probabilities; 0 is perfect, 0.25 a constant 0.5 (aggregate) |
| `decide_ece(p, outcome)` | `DOUBLE` | expected calibration error over ten equal-width bins (aggregate) |
| `decide_log_loss(p, outcome)` | `DOUBLE` | mean binary cross-entropy, `p` clipped to [1e-15, 1 - 1e-15] (aggregate) |
| `decide_auc(p, outcome)` | `DOUBLE` | area under the ROC curve, ties count one half; NULL with one outcome only (aggregate) |
| `decide_roc_curve_by(source, group, p, outcome)` | table | the ROC curve per group, ready for `anofox_plot` ([Plot](../guides/03-evaluate-and-calibrate.md#plot-with-anofox-visualization)) |
| `decide_calibration_curve_by(source, group, p, outcome[, n_bins := 10])` | table | the calibration curve per group, with Wilson intervals ([Plot](../guides/03-evaluate-and-calibrate.md#plot-with-anofox-visualization)) |
| `decide_metrics_by(source, group, p, outcome)` | table | accuracy, auc, brier, ece and log loss per group, one row each ([Plot](../guides/03-evaluate-and-calibrate.md#plot-with-anofox-visualization)) |
| `decide_fit_calibration(p, outcome)` | `VARCHAR` | fits Platt scaling to a model's raw probabilities and returns the `'platt:a,b'` spec for `decide_register_model` ([Calibration](../guides/03-evaluate-and-calibrate.md#calibration)) (aggregate) |

### Models, local runtime and setup

| Function | Returns | Purpose |
|---|---|---|
| `decide_register_model(id[, provider[, ...]])` | `BOOLEAN` | register a model for this database instance ([Providers](02-providers.md)) |
| `decide_unregister_model(id)` | `BOOLEAN` | remove a registered model so it can be registered again |
| `decide_models()` | table | the registered models, whether each can be called now, what to do if not, the `device` a local model is scored on, and the `key_source` of a remote model |
| `decide_doctor()` | table | `item`, `status` (`ok` / `warn` / `fail`), `detail`, `fix` for the whole setup |
| `decide_services()` | table | every online service that takes a key (`service`, `display`, `default_host`, `env_var`, `secret_fields`, `key_found`, `key_source`; never the key): [API keys and secrets](02-providers.md#api-keys-and-secrets) |
| `decide_download(model)` | table | download verified, resumable weights; Julia-1 and both Laya models use the pinned mirror with pinned upstream fallback, or a configured `file://` staging directory ([Mirror downloads](03-local-models.md#mirror-downloads)) |
| `decide_token_count(text[, model])` | `BIGINT` | tokens `text` has for a local model, to find rows that do not fit its window ([Long text](03-local-models.md#long-text)) |
| `decide_devices()` | table | the devices this machine can score local models on (cpu, and any NVIDIA, AMD or Apple GPU found), with `usable` and why not ([GPU](04-gpu.md)) |
| `decide_backends()` | table | which device can serve which local model, and why not: the same check `anofox_decide_device = 'auto'` uses ([GPU](04-gpu.md)) |
| `decide_accelerate()` | table | finds the GPU, downloads and verifies its plugin, activates it for this session ([GPU](04-gpu.md)) |
| `decide_download_runtime(backend)` | table | download and verify the plugin of `'cuda'`, `'rocm'` or `'mlx'` ([GPU](04-gpu.md)) |
| `decide_gpu_precompile(model[, seq := N])` | table | compiled a local model's shape buckets ahead of time for the former MIGraphX plugin; deprecated: still accepted on ROCm, where the ggml plugin has nothing to compile and it only loads the model onto the GPU ([ROCm](../GPU_ROCM.md)) |

## Natural Language to SQL

Turn natural-language questions into bind-verified, read-only DuckDB SQL using decomposed decision-model calls — either through the **DuckDB 2.0 `decide` PEG dialect** or the **portable `decide_query` / `decide_sql` / `decide_sql_template` functions** (identical behavior on DuckDB 1.5.6 and 2.0.1, across native tables, views, and attached catalogs such as SQLite, Postgres, MySQL, Iceberg, or DuckLake).

### DuckDB 2.0 PEG dialect (`SET current_dialect = 'decide';`)

On DuckDB 2.0, `anofox_decide` registers a native `DialectExtension` named `'decide'` that extends DuckDB's Packrat PEG grammar (`SelectAtom`, `InnerTableRef`, `JoinClause`, `SingleExpression`, `WhereClause`, `OrderByExpression`, and `LimitClause`). Standard DuckSQL and `?` prepared-statement parameters remain intact.

```text
SET current_dialect = 'decide';

-- 1. Zero-template drop-in query (executes read-only):
DECIDE 'Top 5 departments by total card spend from March to May 2025';

-- 2. Inspect compiled SQL, status, confidence, slots, and decision trace (never executes):
DECIDE SQL 'Top 5 departments by total card spend from March to May 2025';

-- 3. Compose inside CTEs, subqueries, CREATE TABLE AS, or anofox_plot(...):
WITH q AS (
    DECIDE 'Monthly revenue by channel in 2025' WITH (catalog = 'pg_prod')
)
SELECT anofox_plot(q) FROM q;

-- 4. Inline PEG SQL template ("SQL with decision holes"):
DECIDE 'Average card spend by vendor per quarter for Engineering over 500'
FROM card_spend s
JOIN? vendors v USING (vendor_id)                              -- Optional JOIN (binary decision)
JOIN? departments d USING (department_id)
SELECT
    date_trunc(?grain['day', 'week', 'month', 'quarter'], s.spend_date) AS period,
    ?dim[v.name, d.name, s.category, NONE] AS breakdown,       -- Choice expression (NONE omits item)
    ?agg[SUM, AVG, MAX, COUNT](s.amount) AS spend              -- Function choice
WHERE? d.name = ?dept(SELECT DISTINCT name FROM departments)   -- Optional WHERE + live SQL option query
  AND? s.spend_date BETWEEN ?from:DATE AND ?to:DATE            -- Optional date-range slot
  AND? s.amount >= ?min_amt:NUMBER                             -- Optional numeric literal slot
GROUP BY ALL
ORDER BY spend ?dir[DESC, ASC]                                 -- Sort direction choice
LIMIT? ?top_n:NUMBER;                                          -- Optional LIMIT clause
```

`WITH (...)` accepts the same options as `decide_sql` except `template` (such as `model`, `local_only`, `catalog`, `schema`, `tables`, `min_confidence`, `sample_values`, `sample_limit`, `reference_date`, `verify`).

#### Inline PEG template holes and optional clauses

| Syntax | Role | Notes |
|---|---|---|
| `?name[opt1, opt2, ...]` | Expression or literal choice | `NONE` omits the SELECT item or expression |
| `?agg[SUM, AVG, ...](expr)` | Aggregate / function choice | Replaces the function identifier in the AST |
| `?dept(SELECT ...)` | Live subquery option list | Executes the read-only `SELECT` to populate candidate values |
| `FROM ?tbl[t1, t2]` | Table choice | Picks the target relation in `FROM` / `JOIN` |
| `?d:DATE`, `?n:NUMBER`, `?s:TEXT`, `?b:BOOL` | Typed literal slot | Filled from extracted prompt dates, numbers, strings, or booleans |
| `JOIN? <table> <cond>` | Optional join | Binary decision; pruned from AST when `false` |
| `WHERE? <expr>` / `AND? <expr>` | Optional filter predicates | Pruned when `false`; `WHERE` dropped if all predicates prune |
| `ORDER BY <expr> ?dir[DESC, ASC]` | Sort direction choice | Chooses `DESC` or `ASC` |
| `LIMIT? <n \| ?slot:NUMBER>` | Optional limit clause | Pruned when `false` |

### `decide_sql` — inspect and bind-verify without executing

`decide_sql(question[, template][, ...])` (alias `anofox_decide_sql`) resolves all slots via batched decision-model calls, specializes the DuckDB `SelectStatement` AST, bind-checks the resulting SQL against the live catalog without executing it, and (when `verify := true`) runs a final yes/no intent verification pass.

```sql
SELECT sql, status, confidence, clarification, slots, tables, bind_ok
FROM decide_sql(
    'Total card spend by department from March to May 2025 over 500',
    template       := NULL,
    model          := 'stub',
    local_only     := true,
    catalog        := NULL,
    schema         := NULL,
    tables         := NULL,
    min_confidence := 0.65,
    sample_values  := true,
    sample_limit   := 25,
    reference_date := NULL,
    verify         := true
);
```

#### Named parameters (`decide_sql` & `decide_query`)

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `question` | `VARCHAR` | (required) | Natural-language question or analytical request |
| `template` | `VARCHAR` | `NULL` | Optional PEG SQL template; `NULL` triggers catalog introspection and Stage 1 table selection (mutually exclusive with `templates` and `parts`) |
| `templates` | `MAP(VARCHAR, VARCHAR)` or `STRUCT(name, [description,] sql)[]` | `NULL` | Candidate named templates for 1-of-N `CHOOSE` routing (up to 32 templates) |
| `parts` | `MAP(VARCHAR, VARCHAR)` or `STRUCT(name, [description,] [on,] sql)[]` | `NULL` | Modular SQL-first parts for multi-part `PARTS` composition with automatic FK/Steiner bridging (up to 16 parts) |
| `combine` | `VARCHAR` | `NULL` | Optional outer `SELECT` template for `PARTS` supporting `?dim[*]`, `?metric[*]`, `?period[*]` wildcards (requires `parts`) |
| `part_threshold` | `DOUBLE` | `0.55` | Minimum binary relevance probability in `(0.0, 1.0)` to include a part |
| `model` | `VARCHAR` | `NULL` | Model id; `NULL` uses `anofox_decide_model` |
| `local_only` | `BOOLEAN` | `false` | Atomically reject remote/hosted models before any network activity |
| `catalog` | `VARCHAR` | `NULL` | Restrict auto-catalog introspection to one attached database |
| `schema` | `VARCHAR` | `NULL` | Restrict auto-catalog introspection to one schema |
| `tables` | `VARCHAR[]` | `NULL` | Explicit allow-list of table or view names |
| `min_confidence` | `DOUBLE` | `0.65` | Minimum calibrated confidence for `status = 'ok'` |
| `sample_values` | `BOOLEAN` | `true` (`decide_sql` / `decide_query`); `false` (`decide_sql_template`) | Bounded `SELECT DISTINCT ... LIMIT N` probing (4096-row prefix scan) on the selected table and its FK neighbors for categorical string/enum filters. Note: when using a remote decision provider, sampled distinct values may be included in model requests; pass `sample_values := false` (or `local_only := true`) to keep cell values strictly local |
| `sample_limit` | `BIGINT` | `25` | Maximum distinct values sampled per string/enum column when `sample_values := true` |
| `reference_date` | `DATE` | `NULL` | Anchor date for relative windows (`'last quarter'`, `'last 30 days'`); defaults to `current_date` |
| `verify` | `BOOLEAN` | `true` | Run final yes/no intent check against the compiled SQL |

#### Output columns of `decide_sql` (1 row)

| Column | Type | Meaning |
|---|---|---|
| `sql` | `VARCHAR` | Clean, AST-specialized standalone DuckDB `SELECT` statement (`NULL` if `needs_clarification` before table selection) |
| `status` | `VARCHAR` | `'ok'`, `'needs_clarification'`, `'low_confidence'`, `'bind_error'`, or `'fallback_recommended'` |
| `confidence` | `DOUBLE` | Calibrated overall confidence (0 to 1) |
| `clarification` | `VARCHAR` | Follow-up prompt naming near-tie candidates when `status = 'needs_clarification'`, else `NULL` |
| `slots` | `MAP(VARCHAR, VARCHAR)` | Resolved slot bindings (e.g. `{'grain': '''month''', 'agg': 'SUM'}`) |
| `tables` | `VARCHAR[]` | Fully qualified relation(s) referenced in `sql` |
| `bind_ok` | `BOOLEAN` | `true` when DuckDB's parser and binder verified `sql` against the live catalog without executing it |
| `decisions` | `VARCHAR` | JSON audit trace of every decision question, candidate options, calibrated probabilities, and extracted literals |

### `decide_query` — execute read-only (`bind_replace`)

`decide_query(question[, template][, ...])` (alias `anofox_decide_query`) accepts the exact same positional and named parameters as `decide_sql`. At bind time, `TableFunction::bind_replace` rewrites the call into a verified read-only `SubqueryRef` (`SELECT_STATEMENT` enforced), pushing filters and projections into native tables, views, and any attached storage-extension catalog (`sqlite`, `postgres`, `mysql`, `iceberg`, `ducklake`).

On DuckDB 2.0, `template := $$...$$` is parsed by the compiled `decide` PEG grammar even when `current_dialect` is unset; on DuckDB 1.5.6, a built-in token desugarer lowers the exact same template syntax into identical AST nodes.

If `status != 'ok'` or `!bind_ok`, `decide_query` throws an actionable `InvalidInputException` containing any `clarification` prompt and the exact `decide_sql(...)` inspection command.

```sql
SELECT *
FROM decide_query(
    'Top 5 departments by total card spend',
    template := $$
        FROM card_spend s
        JOIN? departments d USING (department_id)
        SELECT d.name AS department, ?agg[SUM, AVG](s.amount) AS spend
        GROUP BY ALL
        ORDER BY spend ?dir[DESC, ASC]
        LIMIT? ?top_n:NUMBER
    $$,
    local_only := true
);
```

### Multi-template routing (`CHOOSE`) & composable parts (`PARTS` / `COMBINE`)

When a question may target one of several distinct reports, pass `CHOOSE (...)` (DuckDB 2.0 PEG) or `templates := ...` (DuckDB 1.5.6+):

```text
SET current_dialect = 'decide';

DECIDE 'Top 2 carriers by average delivery delay'
CHOOSE (
    products 'Product catalog and unit prices': (
        FROM products SELECT ?dim[category, product_name] AS breakdown, ?agg[AVG, MAX](unit_price) AS val GROUP BY ALL
    ),
    shipments 'Deliveries, carriers, transit delay days': (
        FROM shipments SELECT ?dim[carrier] AS breakdown, ?agg[AVG, SUM](delay_days) AS val GROUP BY ALL ORDER BY val ?dir[DESC, ASC] LIMIT? ?top_n:NUMBER
    )
);
```

When a question spans 1 or more modular tables/CTEs, pass `PARTS (...) [COMBINE (...)]` (or `parts := ..., combine := ...`). Only relevant parts are selected, intermediate tables are auto-bridged via DuckDB's live FK graph (or explicit `ON (...)` edges) with unasked filters pruned, joins are rooted at the finest-grain `N:1` part, and `?dim[*]` / `?metric[*]` / `?period[*]` wildcards expand strictly over selected parts:

```text
DECIDE 'Top 2 product categories by average delivery delay'
PARTS (
    products 'Product catalog, categories, prices': (FROM products p SELECT p.product_id, p.category, p.unit_price),
    orders 'Customer orders': (FROM orders o SELECT o.order_id, o.product_id, o.order_date, o.amount),
    shipments 'Deliveries, carriers, delay days': (FROM shipments s SELECT s.shipment_id, s.order_id, s.carrier, s.delay_days)
)
COMBINE (
    SELECT ?dim[*] AS breakdown, ?agg[AVG, SUM, COUNT](?metric[*]) AS metric_value
    GROUP BY ALL
    ORDER BY metric_value ?dir[DESC, ASC]
    LIMIT? ?top_n:NUMBER
);
```

### `decide_sql_template` — catalog-driven PEG scaffolding

`decide_sql_template()` / `decide_sql_template(table)` / `decide_sql_template(catalog, schema, tables, sample_values, sample_limit)` (alias `anofox_decide_sql_template`) introspects DuckDB's live catalog (`Catalog::GetAllSchemas`, `COMMENT ON TABLE / COLUMN`, and 2-table `ForeignKeyConstraint` joins) and returns an editable `FROM ... JOIN? ... SELECT ... WHERE? ... AND? ... LIMIT? ...` PEG template string.

```sql
SELECT decide_sql_template();
SELECT decide_sql_template('orders');
SELECT decide_sql_template(NULL, NULL, ['orders', 'customers'], false, 25);
```

### Inline `DECIDE` expressions (`DECIDE SQL (...)`, `decide_compile_sql`, `decide_compile_query`)

Under `SET current_dialect = 'decide';`, `DECIDE '...'`, `DECIDE CHOICE '...' ['a', 'b']`, and `DECIDE SCORE '...' ['low', 'high']` can be embedded directly inside any `SELECT`, `WHERE`, `GROUP BY`, or `ORDER BY` clause:

- **Structured `WHERE DECIDE '...'`**: resolves against `FROM` columns, `ENUM`s, `DATE` spans, and sampled values into a pure-SQL `WHERE` predicate (zero per-row model calls at execution time).
- **Semantic `WHERE DECIDE '...' > 0.75`, `DECIDE CHOICE`, `DECIDE SCORE`**: honors explicit `ON <expr>`, or resolves the concrete target column (e.g. `tickets.text`) via a compile-time `choice` over `FROM` columns.
- **Inspect vs execute**: wrap in `DECIDE SQL (<SELECT ...>)` (or call `decide_compile_sql(...)`) to inspect the concrete compiled SQL without executing; run the `SELECT` directly (or call `decide_compile_query(...)`) to execute it.
- **Catalog & observability**: `decide_catalog()` exposes the live metadata feeding compilation; `EXPLAIN DECIDE SQL (...)` and `EXPLAIN SELECT * FROM decide_compile_sql(...)` perform 0 model calls (whereas direct `SELECT ... WHERE DECIDE '...'` uses `bind_replace` and compiles at bind time because DuckDB requires the output schema during bind); `EXPLAIN ANALYZE` and `decide_stats()` surface runtime batches, tokens, latency, device, and cost.

### Semantic Policy Audits (`DECIDE CHECK`, `decide_check`, `decide_check_summary`)

Run multi-rule semantic data-quality and policy assertions in one batched `DecideEvaluateBatch` call per chunk:

```sql
SELECT row_id, rule_name, verdict, probability, threshold, direction
FROM decide_check(
    'tickets',
    [
        {'name': 'refund_req', 'rule': 'Customer requests a refund', 'min_p': 0.70, 'column': 'body'},
        {'name': 'no_pii',     'rule': 'Contains IBAN or private email', 'max_p': 0.25}
    ],
    id_col := 'id',
    review_margin := 0.10,
    model := 'stub'
);

SELECT rule_name, total_rows, pass_count, review_count, fail_count, pass_rate
FROM decide_check_summary('tickets', MAP {'refund_req': 'Customer requests a refund'}, model := 'stub');
```

- **Catalog-comment mode**: omit `rules` (`DECIDE CHECK ON expenses;` or `decide_check('expenses')`) to automatically derive rules from `COMMENT ON COLUMN` metadata and auto-detect `PRIMARY KEY` as `id_col`.
- **Refusals and guardrails**: model refusals (or non-finite probabilities) classify as `verdict = 'review'` with `probability = NULL` and are excluded from `mean_probability` and `worst_row_id`. `max_rows` (default `10000`) enforces a strict upper bound rather than silently truncating: sources exceeding `max_rows` raise an error with a `Fix:` hint.
- **PEG dialect (DuckDB 2.0+)**: `DECIDE CHECK [SUMMARY] [SQL] ON <source> [WITH (...)] [(rule_name 'rule' [(min_p = ..., max_p = ..., column = ...)], ...)]` requires DuckDB 2.0+ (`SET current_dialect = 'decide'`); DuckDB 1.5.x uses `decide_check(...)` / `decide_check_summary(...)`. `EXPLAIN` performs 0 model calls and reports `Model`, `Provider/Device`, `Local Only`, `Source`, and `Rules`.

### Semantic Schema Mapping (`DECIDE MAP`, `decide_map_columns`, `decide_map`)

Map messy multilingual CSV/Parquet/JSON files, tables, or `SELECT` queries onto any canonical DuckDB target table using calibrated column-level choices + type/ENUM log-priors + exact Kuhn-Munkres (Hungarian) 1-to-1 bipartite matching:

```sql
-- Inspect the proposed 1-to-1 mapping & projected_sql:
SELECT source_col, target_col, confidence, status, projected_sql
FROM decide_map_columns('examples/data/vendor_export_de.csv', 'invoices', min_confidence := 0.70);

-- Execute verified TRY_CAST projection directly into target:
INSERT INTO invoices
SELECT * FROM decide_map('examples/data/vendor_export_de.csv', 'invoices', min_confidence := 0.70);
```

- **Named parameters**: `sample_rows` (default `10`, bounded `0..100`; `0` maps on column names and types only: no source value is read or sent to the model), `min_confidence` (default `0.70`, bounded `[0.40, 1.0]`), `allow_partial` (default `false`; when `true`, accepts and projects `needs_review` mappings with `0.40 <= p < min_confidence` instead of throwing, and allows them to satisfy `NOT NULL`; unfilled optional target columns always use `DEFAULT` or `CAST(NULL AS <type>)`), `model`, `local_only`.
- **Statuses & guardrails**: `mapped` (`p >= min_confidence`), `needs_review` (`0.40 <= p < min_confidence`), `unmapped` (`NONE` or `p < 0.40`), and `missing_required` (`NOT NULL` target column without `DEFAULT` that received no `mapped` source column). `decide_map` raises an actionable `Fix:` error on `missing_required`, `needs_review` (unless `allow_partial := true`), or zero mapped columns.
- **PEG dialect (DuckDB 2.0+)**: `DECIDE MAP [SQL] FROM <source> INTO <target> [WITH (...)]`. `EXPLAIN DECIDE MAP SQL ...` performs 0 model calls.

### Semantic Joins & Entity Resolution (`DECIDE JOIN`, `decide_join`)

Join two tables, views, or read-only `SELECT` queries without a shared key using a fast blocking + 3-gram/token shortlist (any script; case and Latin accents are ignored) followed by batched pairwise `DecideEvaluateBatch` reranking:

```sql
SELECT left_id, right_id, match_p, match_status, lexical_score, candidate_rank
FROM decide_join(
    'crm_accounts',
    'erp_vendors',
    'Same company or legal entity',
    block_on := ['country'],
    top_k := 5,
    threshold := 0.80,
    review_threshold := 0.55,
    one_to_one := true,
    model := 'stub'
)
WHERE match_status IN ('match', 'review');
```

- **Catalog auto-discovery**: omits `left_id_col` / `right_id_col` to auto-detect `PRIMARY KEY` constraints, and omits `left_cols` / `right_cols` to auto-select descriptive string/`ENUM`/commented columns (excluding surrogate numeric PKs).
- **Blocking**: `block_on` compares keys trimmed and case-insensitively, but otherwise exactly: `'München'` and `'Muenchen'` are different blocks. A row with a NULL in any `block_on` column matches nothing.
- **Guardrails**: `max_rows` (default `100000`) limits the rows of each side; `max_pairs` (default `5000`) limits the candidate pairs. Both are checked before any pair is scored.
- **1:1 matching**: `one_to_one := true` runs exact Kuhn-Munkres (Hungarian) maximum-weight bipartite assignment for each group of rows linked by candidate pairs. A group of `L` left and `R` right rows with `L * (L + R)` above 4,000,000 (e.g. 2,000 left rows that all fit one right row) raises an error after its pairs were scored; use `block_on` or a lower `top_k`.
- **Unmatched rows**: `include_unmatched := true` keeps unmatched left rows, showing their best candidate if they have one. With `one_to_one := true`, they come back as `no_match` with NULL right columns, because that candidate may belong to another left row.
- **PEG dialect (DuckDB 2.0+)**: `FROM a DECIDE JOIN b ON '<criterion>' [WITH (...)]` lowers to `anofox_decide_join(...)`, and `DECIDE SQL (SELECT ... FROM a DECIDE JOIN b ON '...')` resolves concrete IDs and columns with 0 model calls. `EXPLAIN` performs 0 model calls and reports `Model`, `Left`, `Right`, `Block On`, `Top K`, `Max Pairs`, and `Max Rows`.

### Hierarchical Taxonomy Classification (`decide_classify_tree`)

Walk arbitrarily deep hierarchical taxonomies (support routing, GL accounts, UNSPSC, eCl@ss) via **level-synchronous batched beam search** with exact conditional path probabilities ($p_{\text{path}} = \prod_d p_d$), single-child deterministic advance (0 model calls), and early abstention:

```sql
SELECT row_id, leaf_id, leaf_label, path, round(confidence, 3) AS p, abstained, runner_up_path
FROM decide_classify_tree(
    'support_tickets', 'text', 'support_taxonomy',
    beam_width := 2,
    min_confidence := 0.30,
    local_only := true
);
```

- **Catalog auto-discovery**: auto-discovers `id_col` from `taxonomy_table`'s `PRIMARY KEY` (falling back to `id` / `node_id`), `parent_col` from a self-referencing `FOREIGN KEY` (falling back to `parent_id`), `label_col` (`label`/`name`/`title`), `desc_col` (`description`/`desc`), `row_id_col` from `source`'s `PRIMARY KEY` (falling back to 1-based row index), and `COMMENT ON TABLE` as domain framing in the `choice` instruction.
- **Named parameters**: `id_col`, `parent_col`, `label_col`, `desc_col`, `row_id_col`, `beam_width` (default `2`, bounded `1..10`), `min_confidence` (default `0.50`, in `[0.0, 1.0)`), `max_depth` (default `8`, bounded `1..32`), `max_rows` (default `10000`), `model`, `local_only`.
- **Graph validation & guardrails**: rejects cycles (3-color DFS naming the cycle node), orphan `parent_id`s, duplicate IDs, missing roots, `TEMP` tables, and `source` exceeding `max_rows` with actionable `Fix:` errors. `EXPLAIN` performs 0 model calls.

### Text to Visualization (`DECIDE PLOT`, `decide_plot`, `decide_plot_query`)

Synthesize verified [`anofox-visualization`](https://github.com/DataZooDE/anofox-visualization) `::ROLE` SQL (`::XAXIS`, `::YAXIS`, `::CATEGORY`, `::BARCHART`, `::BARCHART_STACKED`, `::LINECHART`, `::SCATTER`, `::HEATMAP`, `::BOXPLOT`, `::KPI`, `::TABLE`, `::DATALABELS`, `::YFORMAT`, `::TITLE`) from a natural-language prompt — either end-to-end via `decide_sql` or from an existing `source` relation / `SELECT` query:

```sql
-- Inspect generated ::ROLE SQL (works standalone without anofox_visualization loaded):
SELECT chart_type, encodings, bind_ok, plot_sql
FROM decide_plot('Compare refund rate by team and language', source := 'ticket_summary');

-- Execute directly when anofox_visualization is loaded (bind_replace):
SELECT * FROM decide_plot_query('Compare refund rate by team and language', source := 'ticket_summary');
```

- **Schema-constrained chart selection**: profiles `data_sql` (`LIMIT 200`) on a read-only connection and restricts the single batched `DecideEvaluateBatch` call to structurally valid chart roles (`LINECHART` only with a temporal column, `HEATMAP` only with `>= 2` categorical columns + numeric measure, `SCATTER` only with `>= 2` numeric measures, `KPI` on 1-row numeric results, `BARCHART`/`BARCHART_STACKED`/`BOXPLOT` on categorical + numeric, `TABLE` always available).
- **Named parameters**: `source` (table, view, or read-only `SELECT` query; plots raw `source` directly without Text→SQL aggregation, whereas `tables := [...]` runs end-to-end Text→SQL→Chart), `template`, `tables`, `catalog`, `schema`, `model`, `local_only`, `min_confidence` (default `0.65`), `verify` (default `true`).
- **Catalog enrichment & verification**: reads `COMMENT ON TABLE` / `COMMENT ON COLUMN` to build escaped `::TITLE` and smart `'percent'::YFORMAT` hints. `bind_ok` verifies AST parsing, uncasted bind, and (when `anofox_visualization` role types exist in DuckDB's `TypeCatalogEntry`) full `::ROLE` bind.
- **Contract discovery**: `anofox_decide_plot` / `decide_plot` is tagged `anofox.family = 'decide'` in `duckdb_functions().tags` with category `viz`.
- **PEG dialect (DuckDB 2.0+)**: `DECIDE PLOT [SQL] '<prompt>' [FROM <source>] [WITH (...)] [template]`. `EXPLAIN DECIDE PLOT SQL ...` performs 0 model calls.

## Several questions at once

Several questions about the same text go in one call, as a JSON array of
`{id, kind, instruction[, options | levels]}`:

```sql
SELECT question_id, kind, probability, choice, score, distribution
FROM decide_table('The bill is wrong and I want my money back.',
  '[{"id": "refund", "kind": "binary", "instruction": "A refund is requested."},
    {"id": "team",   "kind": "choice", "instruction": "Which team owns this?", "options": ["billing", "defect", "other"]},
    {"id": "mood",   "kind": "score",  "instruction": "How frustrated is the writer?", "levels": ["calm", "frustrated", "angry"]}]',
  model := 'd1.2');
```

At most `anofox_decide_max_questions` questions (default 100) go in one `decide_many` / `decide_table` call.

### Output columns of `decide_table`

| Column | Type | Meaning |
|---|---|---|
| `question_id` | `VARCHAR` | the `id` you gave the question |
| `kind` | `VARCHAR` | `binary`, `choice` or `score`; `refusal` when the model declined to answer (then every answer column is `NULL`) |
| `probability` | `DOUBLE` | `binary`: P(yes). `choice`: probability of the chosen option. `score`: probability of the most likely level |
| `choice` | `VARCHAR` | the chosen option (`choice` only) |
| `confidence` | `DOUBLE` | the model's own confidence when the service reports one, otherwise `NULL` |
| `model` | `VARCHAR` | the model that answered |
| `score` | `DOUBLE` | the expected 0-based level (`score` only) |
| `distribution` | `MAP(VARCHAR, DOUBLE)` | probability per option or level (`choice`, `score`) |

`decide_many` returns the same answers as one JSON document per text:
`{"model": "...", "results": [{"id", "kind", "probability", ...}]}`.

`decide_answers` returns the same rows as a list of structs, one list per text. To score every row of a
table and get `decide_table`'s columns, unnest it (this runs concurrently, unlike a lateral join):

```sql
SELECT id, question_id, probability, choice
FROM (SELECT id, unnest(decide_answers(text, '[{"id": "refund", "kind": "binary", "instruction": "A refund is requested."}]',
                                        model := 'd1.2'), recursive := true)
      FROM tickets);
```

## NULLs

A NULL text, question, option list or threshold gives a NULL result: no model is resolved and nothing is
sent. A NULL `model` argument falls back to the session default.

A model can also decline to answer (OpenAI Decisions has a `refusal` answer; Gemini Decisions blocks a whole
request for safety reasons, which refuses every question of that row). The scalar functions then return
NULL for that row, and `decide_table` / `decide_answers` return the row with `kind = 'refusal'`. The query goes
on. Metrics such as `decide_accuracy` skip NULLs, so to count refusals as wrong answers, say so:

```sql
SELECT decide_accuracy(coalesce(p, CASE WHEN refund THEN 0.0 ELSE 1.0 END), refund, 0.5) AS accuracy,
       count(*) FILTER (WHERE p IS NULL) AS refusals
FROM (SELECT refund, decide_probability(text, 'A refund is requested.', model := 'gpt-6-luna') AS p FROM tickets);
```

## Scoring many rows

A remote request takes one text plus any number of questions, and each `decide_*` call in a query sends its
own: the cost is **one request per row for each call**. Three scalar calls in one `SELECT` send three requests
per row; `decide_answers` (or `decide_many`) with the three questions sends one. What you also control is how
many run at the same time.

| You write | Requests | Notes |
|---|---|---|
| `decide_probability` / `decide_choice` / `decide_score` / `decide_decision` / `decide_many` over a table | one per distinct row for each such call, **up to 8 at a time** | The fast path. A chunk of rows is evaluated together: identical rows are sent once, connections are reused, and a `429` makes the query back off |
| `decide_table(text, questions)` with constant arguments | one request for all questions | One document, many questions |
| `unnest(decide_answers(t.text, questions), recursive := true)` over a table | one per distinct row, **up to 8 at a time** | The fast way to get `decide_table`'s rows (one per question) for every row of a table: same columns, same answers, scalar speed |
| `decide_table(unnest((SELECT list(text) FROM t)), questions)` | one per distinct row, **up to 8 at a time** | Not lateral, so DuckDB hands over whole chunks and each chunk is one batch. No column says which row an answer belongs to; use `decide_answers` when you need that |
| `LATERAL decide_table(t.text, ...)` over a table | one per row, **one after another** | Gives the same rows, but DuckDB gives the function one row per call in a lateral join, so it cannot be concurrent (measured: with 8 DuckDB threads the peak is still 1 request in flight). Fine for a few rows; use `decide_answers` for many |

Measured on the real Liquid D1 service (8 tickets, three questions each): 176.7 s with
`SET anofox_decide_max_concurrency = 1` against 23.1 s with the default, same answers (D1 itself varies
slightly from call to call). The [triage example](../guides/01-getting-started.md#3-decide) takes about 11 s.

```sql
SET anofox_decide_max_concurrency = 4;   -- requests in flight; 1 = one at a time (default: automatic, see Settings)
SET anofox_decide_timeout_ms = 60000;    -- slow models: wait longer for each part of an answer
SET anofox_decide_max_retries = 5;       -- retries after a 429, a 5xx or when no connection came about
```

Lower the limit if your provider rate limits you. After a `429` the limit is halved and `Retry-After` is honoured, for every
query of the process that uses the same endpoint and key. If they set different limits, the smallest holds for all. A query ends with
Ctrl-C, sends nothing more and stops starting new requests after the first error (the error of the first
failing row is the one reported). Two identical `(text, question)` pairs in one chunk cost one request;
nothing is shared across chunks or queries, because a service need not answer the same question the same
way twice. A call whose arguments are all constants costs one request per query, and `EXPLAIN` sends nothing (except for
[`decide_query`, `decide_compile_query`, `decide_plot_query` and `decide_map`](06-troubleshooting.md), which ask the model while planning).

**Requests that may be billed twice.** A timeout is not repeated. An answer that was lost on the way is asked for at most once more.
The column `http_unanswered` of `decide_stats()` counts the requests that went out and got no answer: the provider may have billed them.
The defaults and ranges of these settings: [Settings](05-settings.md). Local models run one after another (or in batches with
[`anofox_decide_batch_tokens`](03-local-models.md#batching-rows)). See
[`examples/03_scoring_many_rows.sql`](../../examples/03_scoring_many_rows.sql).
