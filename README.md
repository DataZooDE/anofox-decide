<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg">
    <img alt="anofox-decide — Calibrated natural-language decisions for DuckDB" src="docs/assets/logo-light.svg" width="450" height="90">
  </picture>
</p>

<h3 align="center">Natural-Language Decisions on Your Data, Inside DuckDB</h3>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://duckdb.org"><img src="https://img.shields.io/badge/DuckDB-2.0%20%7C%201.5.6-brightgreen.svg" alt="DuckDB 2.0 | 1.5.6"></a>
  <a href="https://github.com/DataZooDE/anofox-decide/actions/workflows/MainDistributionPipeline.yml"><img src="https://github.com/DataZooDE/anofox-decide/actions/workflows/MainDistributionPipeline.yml/badge.svg?branch=main" alt="Build"></a>
  <a href="https://github.com/DataZooDE/anofox-decide/releases"><img src="https://img.shields.io/badge/release-v2026.12.24-0b5d5e.svg" alt="Release v2026.12.24"></a>
  <a href="#claude-code-skills"><img src="https://img.shields.io/badge/Claude_Code-plugin_%C2%B7_5_skills-8A2BE2.svg" alt="Claude Code plugin · 5 skills"></a>
</p>

<p align="center">
  <img src="docs/assets/architecture-overview.svg" alt="anofox-decide architecture: text, tables, catalog metadata, external files, and local or hosted decision models flow through the optional DuckDB 2.0 Decide SQL dialect or standard decide_* SQL functions into five core engine subsystems producing calibrated decisions, verified SQL and plots, policy audits and semantic joins, and calibration metrics and telemetry" width="880">
</p>

Ask a yes/no question, pick one of the options *you* define, or rate a text on an ordered scale — as a
SQL function, over any text or structured row. Purpose-built **decision models** answer with **calibrated
probabilities**, not just labels, so you choose the threshold and measure how good the answers are. No
training, no prompt engineering, no glue code: the questions and the answer sets are written in the query.

> **Built for AI pair programming.** `anofox-decide` ships an installable [Claude Code plugin](#claude-code-skills) —
> five skills with CI-verified knowledge of every function, provider, setting, and error. Describe the decision in
> plain English, and Claude writes correct `decide_*` SQL.
>
> Install with `/plugin marketplace add DataZooDE/anofox-decide` → `/plugin install anofox-decide@anofox-decide`.

```sql
SELECT id,
       round(decide_probability(text, 'A refund is requested.'), 3)                                   AS p_refund,
       decide_choice(text, 'Which team owns this?', ['billing', 'defect', 'other'])                   AS team,
       round(decide_score(text, 'How frustrated is the writer?', ['calm', 'frustrated', 'angry']), 2) AS frustration
FROM tickets;
```

| `id` | `p_refund` | `team` | `frustration` |
|---:|---:|---|---:|
| 1 | `0.992` | `billing` | `1.38` |
| 2 | `0.008` | `defect` | `1.74` |
| 3 | `0.981` | `billing` | `0.85` |

## Key Features

### Three kinds of question
- **Binary**: the probability (0 to 1) that a statement holds (`decide_probability`, `decide_decision` with an explicit threshold)
- **Choice**: the winning option from a runtime list, or the full probability distribution (`decide_choice`, `decide_choice_distribution`)
- **Score**: the expected 0-based level on an ordered rubric of 2–10 levels (`decide_score`)
- **Many at once**: evaluate several questions about one text in a single request (`decide_answers` + `unnest` for whole tables, `decide_table`, `decide_many`)

### Hosted, local server, or 100% offline
- **Hosted APIs**: **OpenRouter** (Perplexity Decider v1.3 `:free`, Guardian 1, NVIDIA Nemotron 3.5, Liquid D1.3, Clef 2, Gemini Decision 2 through one key), **Liquid AI** (`d1.3`, `d1.3-ultra`, `d1.2`), **TypeSafe** (`jev-latest`), **Cloudflare** (`clef-2`, `clef`, `clef-flash`, `clef-omni`), **Google** (`gemini-decision-2`, `gemini-decision-1`), **OpenAI** (`gpt-6-luna`), and **Microsoft Foundry**
- **Local servers**: **strands-decider** (`strands`, keyless on loopback), **Kev**, or any System One compatible server (`systemone`)
- **In-process, fully offline**: **Laya** (`laya-multilingual`, `laya-typed-decisions`) and **Julia** (`julia-1`, `julia-1.5`, `julia-2`) on a built-in ggml engine, with optional GPU acceleration (CUDA, ROCm, Apple MLX)
- **One SQL surface**: swap models without changing the query, or compare models side-by-side in one `SELECT`

### Measure and calibrate in SQL
- **Metrics**: `decide_accuracy`, `decide_brier_score`, `decide_ece`, `decide_log_loss`, and `decide_auc` as native DuckDB aggregates
- **Curves**: `decide_roc_curve_by`, `decide_calibration_curve_by`, and `decide_metrics_by` plot directly with [anofox-visualization](https://github.com/DataZooDE/anofox-visualization) (`anofox_plot`)
- **Calibration**: fit per-model Platt scaling with `decide_fit_calibration` and attach it at registration

### DECIDE SQL Primitives Suite (`SET current_dialect = 'decide'` & `decide_*` functions)
- **Zero free-form SQL hallucination**: Ramp-style decomposed decision-model slots (`?agg[...]`, `?dim[...]`, `JOIN?`, `WHERE?`, `?d:DATE`, `?n:NUMBER`) specialize a DuckDB AST and bind-verify it against the live catalog before execution ([`06_natural_language_sql.sql`](examples/06_natural_language_sql.sql)).
- **Dual-surface & Execute vs. Compile symmetry**: DuckDB 2.0 contextual PEG dialect (`DECIDE ...` / `DECIDE SQL ...`) lowers cleanly to `decide_*` / `anofox_decide_*` functions with full DuckDB 1.5.6 parity. See [Architecture](docs/ARCHITECTURE.md) and [DECIDE SQL Suite Guide](docs/guides/04-decide-sql-suite.md).

| Primitive | DuckDB 2.0 PEG | DuckDB 1.5.6+ SQL | What it does | Example |
|---|---|---|---|---|
| **Text → SQL & Compose** | `DECIDE '...'` / `CHOOSE` / `PARTS` / `COMBINE` | `decide_query` / `decide_sql` / `decide_sql_template` | Catalog-grounded Text→SQL with FK Steiner bridging | [`06`](examples/06_natural_language_sql.sql) |
| **Inline `DECIDE`** | `DECIDE '...'`, `DECIDE CHOICE`, `DECIDE SCORE` | `decide_compile_sql` / `decide_compile_query` / `decide_row_state` | Compile-time schema & pure-SQL `WHERE` resolution | [`07`](examples/07_inline_decide_expressions.sql) |
| **Policy & DQ Audit** | `DECIDE CHECK [SUMMARY] [SQL] ON ...` | `decide_check` / `decide_check_summary` | `pass`/`review`/`fail` audits from rules or `COMMENT ON COLUMN` | [`08`](examples/08_policy_audit.sql) |
| **Schema Mapping ETL** | `DECIDE MAP [SQL] FROM ... INTO ...` | `decide_map_columns` / `decide_map` | Hungarian 1:1 mapping, `ENUM`/`DEFAULT` priors, `TRY_STRPTIME` | [`09`](examples/09_schema_mapping.sql) |
| **Semantic Join** | `FROM a DECIDE JOIN b ON '...'` | `decide_join` | 2-stage lexical blocking + batched pairwise reranking | [`10`](examples/10_semantic_join.sql) |
| **Taxonomy Tree** | — | `decide_classify_tree` | PK/self-FK auto-discovery, 3-color DFS, batched beam search | [`11`](examples/11_taxonomy_classification.sql) |
| **Verified Chart SQL** | `DECIDE PLOT [SQL] '...' [FROM ...]` | `decide_plot` / `decide_plot_query` | Synthesizes verified `anofox-visualization` `::ROLE` SQL | [`12`](examples/12_decide_plot.sql) |
| **Catalog & Telemetry** | `EXPLAIN` / `EXPLAIN ANALYZE` | `decide_catalog()` / `decide_stats()` | Zero bind-time model calls; runtime call/token/cost tracking | [Guide](docs/guides/04-decide-sql-suite.md) |

### Safe by default
- **Zero hidden calls**: no weights shipped and nothing called until you register or download a model
- **Explicit remote opt-in**: remote providers stay blocked until `SET anofox_decide_allow_remote = true`; keys live in DuckDB secrets (`CREATE SECRET (TYPE anofox_decide, ...)`) and are scoped per service/host
- **Atomic `local_only := true` & revision pinning**: enforce non-remote execution atomically against the resolved registry entry and pin one model revision across all batches of a query
- **Actionable diagnostics**: every error names the fix, and `SELECT * FROM decide_doctor()` checks the full setup

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Natural Language to SQL](#natural-language-to-sql)
- [Model Benchmark Snapshot](#model-benchmark-snapshot)
- [Models & Providers](#models--providers)
- [Multi-Language Support](#multi-language-support)
- [Documentation](#documentation)
- [Claude Code Skills](#claude-code-skills)
- [Status](#status)
- [Development](#development)
- [License](#license)
- [Telemetry](#telemetry)
- [Feedback & Citation](#feedback--citation)

## Installation

| You want | Run | Notes |
|---|---|---|
| **Standard install** (recommended) | `INSTALL anofox_decide FROM community; LOAD anofox_decide;` | Signed DuckDB community build; use `FORCE INSTALL` to upgrade |
| **Latest release immediately** | `duckdb -unsigned` → `INSTALL httpfs; LOAD httpfs; SET custom_extension_repository = 'https://get.anofox.com'; INSTALL anofox_decide; LOAD anofox_decide;` | Unsigned DataZoo repository ([why `httpfs` first](docs/guides/01-getting-started.md#1-install-and-load)) |
| **Build from source** | `GEN=ninja make release` | See [Development](#development) and [docs/BUILDING.md](docs/BUILDING.md) |

Verify your installed version:

```sql
SELECT extension_version FROM duckdb_extensions() WHERE extension_name = 'anofox_decide';
```

## Quick Start

Pick the path that fits your setup — the SQL query in Step 2 is identical for every path.

### Step 1: Choose a model (30 seconds)

**Path A — Free hosted model via OpenRouter** (`export OPENROUTER_API_KEY=...`, `$0/token`, 97% benchmark accuracy):

```sql
LOAD anofox_decide;
SET anofox_decide_allow_remote = true;
SELECT decide_register_model('perplexity/pplx-decider-v1.3:free', 'openrouter');
SET anofox_decide_model = 'perplexity/pplx-decider-v1.3:free';
```

**Path B — 100% offline, no API key** (one-time ~0.7 GB download, runs inside DuckDB):

```sql
LOAD anofox_decide;
CALL decide_download('laya-multilingual');
SET anofox_decide_model = 'laya-multilingual';
-- Tip: pass local_only := true on any call to guarantee no text ever leaves the machine.
```

**Path C — Direct hosted provider** (e.g. Liquid AI with `export LIQUID_API_KEY=...`):

```sql
LOAD anofox_decide;
SET anofox_decide_allow_remote = true;
SELECT decide_register_model('d1.3', 'liquid');
SET anofox_decide_model = 'd1.3';
```

> **Just want to test the SQL without a key or download?** Use `model := 'stub'` — it returns deterministic constants (`0.5` / first option / midpoint) so it can never pass for a real answer. Run `SELECT * FROM decide_doctor();` anytime to inspect keys, models, and fixes.

### Step 2: Score a table

```sql
CREATE OR REPLACE TABLE tickets AS SELECT * FROM (VALUES
  (1, 'I was charged twice for my March invoice, please refund the extra 49 EUR.', true,  'billing'),
  (2, 'The app crashes every time I open the export dialog on version 3.2.',       false, 'defect'),
  (3, 'Cancel my subscription and reimburse the unused months.',                   true,  'billing')
) t(id, text, refund, team);

SELECT id,
       round(decide_probability(text, 'A refund is requested.'), 3)                                   AS p_refund,
       decide_choice(text, 'Which team owns this?', ['billing', 'defect', 'other'])                   AS team,
       round(decide_score(text, 'How frustrated is the writer?', ['calm', 'frustrated', 'angry']), 2) AS frustration
FROM tickets ORDER BY id;
```

Scalar functions score rows concurrently. To evaluate several questions per text in **one** request, use
[`decide_answers`](docs/api/01-functions.md#several-questions-at-once) with `unnest(..., recursive := true)`.
For a full walk-through with metrics and calibration, see [Getting Started](docs/guides/01-getting-started.md)
and runnable scripts in [`examples/`](examples/README.md).

## Natural Language to SQL

**`DECIDE` Dialect & `decide_query` — decomposed decision-model SQL generation with zero free-form SQL hallucination.** Instead of asking an LLM to invent arbitrary SQL strings, `anofox_decide` decomposes every query into bounded table, join, aggregate, filter, and literal decisions over DuckDB's live catalog — working seamlessly across native tables, views, and attached **SQLite**, **Postgres**, **MySQL**, **Iceberg**, or **DuckLake** catalogs.

On **DuckDB 2.0**, activate the native Packrat PEG dialect:

```text
SET current_dialect = 'decide';

-- Zero-template drop-in query (executes read-only):
DECIDE 'Top 5 departments by total card spend from March to May 2025';

-- Inspect compiled SQL, calibrated confidence, and decision trace without executing:
DECIDE SQL 'Top 5 departments by total card spend from March to May 2025';

-- Or constrain the AST with inline PEG decision holes:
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

On **both DuckDB 1.5.6 and 2.0.1**, use `decide_query`, `decide_sql`, and `decide_sql_template`:

```sql
-- Execute read-only via bind_replace (zero-template or templated):
SELECT * FROM decide_query('Top 5 departments by total card spend', local_only := true);

-- Inspect compiled SQL, status, confidence, clarification, and bind verification:
SELECT sql, status, confidence, clarification, bind_ok
FROM decide_sql('Total card spend by department from March to May 2025 over 500');

-- Scaffold an editable PEG template directly from DuckDB's live catalog:
SELECT decide_sql_template();

-- Inline DECIDE expressions (structured WHERE compiles to pure SQL; semantic resolves exact column):
SELECT * FROM decide_compile_sql(
    $$SELECT id, text FROM tickets WHERE DECIDE 'customer requests a refund' > 0.75 ORDER BY DECIDE SCORE 'frustration' ['calm', 'frustrated', 'angry'] DESC$$
);
-- Or inspect catalog metadata & session telemetry:
SELECT * FROM decide_catalog();
SELECT * FROM decide_stats();

-- Semantic policy & data-quality audits (pass / review / fail + summary):
SELECT row_id, rule_name, verdict, probability FROM decide_check(
    'tickets',
    [{'name': 'refund_req', 'rule': 'Customer requests a refund', 'min_p': 0.70}],
    review_margin := 0.10
);

-- Semantic 1-to-1 schema mapping & messy CSV/Parquet ingestion:
SELECT source_col, target_col, confidence, status FROM decide_map_columns('examples/data/vendor_export_de.csv', 'invoices');
INSERT INTO invoices SELECT * FROM decide_map('examples/data/vendor_export_de.csv', 'invoices');

-- Two-stage semantic joins & entity resolution (blocking + shortlist + batched rerank):
SELECT left_id, right_id, match_p, match_status FROM decide_join(
    'crm_accounts',
    'erp_vendors',
    'Same company or legal entity',
    block_on := ['country'],
    top_k := 5,
    one_to_one := true
);

-- Hierarchical taxonomy classification (level-batched beam search + early abstention):
SELECT row_id, leaf_id, path, round(confidence, 3) AS p, abstained, runner_up_path
FROM decide_classify_tree('support_tickets', 'text', 'support_taxonomy', beam_width := 2, local_only := true);

-- Text -> SQL -> Verified anofox-visualization ::ROLE Chart SQL:
SELECT chart_type, encodings, bind_ok, plot_sql FROM decide_plot('Monthly revenue by channel in 2025');
```

Or compose modular SQL-first parts with automatic FK/Steiner bridging (`DECIDE ... PARTS (...) [COMBINE (...)]` or `CHOOSE (...)`):

```text
DECIDE 'Average delivery delay for Electronics products in Q1 2025'
PARTS (
    products  'Product catalog, categories, unit prices': (FROM products p SELECT p.product_id, p.category, p.unit_price WHERE? p.category = ?cat:TEXT),
    orders    'Customer orders and dates': (FROM orders o SELECT o.order_id, o.product_id, o.order_date, o.amount WHERE? o.order_date BETWEEN ?from:DATE AND ?to:DATE),
    shipments 'Deliveries, carriers, transit delay days': (FROM shipments s SELECT s.shipment_id, s.order_id, s.carrier, s.shipped_at, s.delay_days WHERE? s.shipped_at BETWEEN ?sfrom:DATE AND ?sto:DATE)
);
```

Full syntax, named parameters, and output columns: [Natural Language to SQL](docs/api/01-functions.md#natural-language-to-sql) and runnable walkthroughs [`examples/`](examples/README.md) (`06`–`12`, starting with [`06_natural_language_sql.sql`](examples/06_natural_language_sql.sql)).

## Model Benchmark Snapshot

200 labelled customer-support tickets (Bitext, seed `20260930`; two questions per ticket: refund yes/no at 0.5 and 4-way team routing). Full methodology, confidence intervals, and all models in [docs/EVALUATION.md](docs/EVALUATION.md).

| Model | Provider | Runs | Refund Acc | Refund AUROC | Routing Acc | 200-ticket Time |
|---|---|---|---:|---:|---:|---:|
| **Perplexity Decider v1.3 (`:free`)** | `openrouter` | hosted ($0) | **97.0%** | **0.999** | 92.0% | 9 s |
| **Perplexity Guardian 1 Decider** | `openrouter` | hosted | 96.5% | **0.999** | 87.5% | 11 s |
| **TypeSafe Jev (`jev-1.14.0`)** | `typesafe` | hosted | 95.5% | 0.991 | 90.5% | 4 s |
| **NVIDIA Nemotron 3.5 Decision 8B** | `openrouter` | hosted (open weights) | 95.5% | 0.991 | 85.0% | 33 s |
| **Liquid D1.3 Ultra** | `liquid` | hosted | 94.5% | 0.990 | **92.5%** | 6 s |
| **Google `gemini-decision-2`** | `gemini` / `openrouter` | hosted | 82.0%* | 0.961 | 91.0% | 5 s |
| **Laya multilingual** | `local` | in-process, offline | 92.0% | 0.970 | 87.5%** | CPU / GPU |
| **Julia-2** | `local` | in-process, offline | 84.5% | — | 90.0%** | CPU / GPU |

<sub>*`gemini-decision-2` has 98% recall and 0.961 AUROC but over-predicts "yes" at 0.5 — fit Platt calibration with `decide_fit_calibration` before thresholding. **In-process routing accuracy with described options. Always compare models on your own labelled data.</sub>

## Models & Providers

| Model | Provider | Runs | Needs |
|---|---|---|---|
| OpenRouter (Perplexity Decider & Guardian, Nemotron 3.5, Jev, D1.3, Clef 2, Gemini 2, ...) | `openrouter` | hosted aggregator (`openrouter.ai`) | `OPENROUTER_API_KEY` |
| Liquid AI D1 (`d1.3`, `d1.3-ultra`, `d1.2`, `d1.2-ultra`) | `liquid` | hosted API | `LIQUID_API_KEY` |
| TypeSafe Jev (`jev-latest`) | `typesafe` | hosted API | `TYPESAFE_API_KEY` |
| Cloudflare Clef 2, Clef, Clef-flash, Clef-omni | `cloudflare` | hosted API (Workers AI) | `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` |
| Google `gemini-decision-2`, `gemini-decision-1` | `gemini` | hosted API (Gemini Decisions) | `GEMINI_API_KEY` |
| OpenAI `gpt-6-luna` | `openai` | hosted API (OpenAI Decisions) | `OPENAI_API_KEY` |
| Microsoft Decision | `microsoft` | your Foundry deployment (not verified live yet) | endpoint + secret with `SCOPE` |
| strands-decider 2B | `strands` | local server (`127.0.0.1:8000`) | no key |
| Kev, or any System One server | `systemone` | your server | endpoint + key (any value for keyless servers) |
| Laya multilingual, Laya typed-decisions, Julia-2, Julia-1.5, Julia-1 | `local` | in-process, offline (CPU or GPU) | `CALL decide_download(...)` once |
| built-in test model | `stub` | in-process (constants) | nothing |

Guidance on picking a model: [Choosing a model](docs/guides/02-choosing-a-model.md).

## Multi-Language Support

**Write SQL once, use everywhere.** Because `anofox_decide` is a native DuckDB extension, it runs identically from **Python**, **R**, **Julia**, **Node.js**, **Go**, **Rust**, **C++**, **Java (JDBC)**, and the DuckDB CLI.

```python
import duckdb

con = duckdb.connect()
con.execute("INSTALL anofox_decide FROM community; LOAD anofox_decide;")
con.execute("CALL decide_download('laya-multilingual');")
df = con.execute("""
    SELECT id,
           decide_probability(text, 'A refund is requested.', model := 'laya-multilingual', local_only := true) AS p_refund
    FROM tickets
""").df()
```

## Documentation

### Guides

| Guide | Description |
|---|---|
| [Getting Started](docs/guides/01-getting-started.md) | Install, `decide_doctor()`, a first real decision, thresholds, and metrics |
| [Choosing a model](docs/guides/02-choosing-a-model.md) | Hosted vs local server vs in-process, evaluation results, comparing models on your data |
| [Evaluate and calibrate](docs/guides/03-evaluate-and-calibrate.md) | Metrics, ROC & calibration curves, plotting with `anofox_plot`, Platt scaling, abstaining |
| [DECIDE SQL Primitives Suite](docs/guides/04-decide-sql-suite.md) | Hands-on walkthrough of all 7 primitives + `PARTS`/`COMBINE`, `EXPLAIN`/`EXPLAIN ANALYZE`, `decide_catalog()`, and `decide_stats()` |

### API Reference

| Topic | Description |
|---|---|
| [Functions](docs/api/01-functions.md) | Every function, `DECIDE` PEG dialect & `decide_query` / `decide_sql`, question kinds, `local_only := true`, `decide_table` columns, NULLs, concurrency |
| [Providers](docs/api/02-providers.md) | Registering models, per-model options, each hosted provider, API keys & secrets, local servers |
| [Local models](docs/api/03-local-models.md) | Laya & Julia in-process, your own exported ONNX model, long text, batching |
| [GPU acceleration](docs/api/04-gpu.md) | CUDA, ROCm, and Apple MLX plugins (`anofox-ggml-adapter`), devices, verification |
| [Settings](docs/api/05-settings.md) | Every `anofox_decide_*` setting with its default |
| [Troubleshooting](docs/api/06-troubleshooting.md) | Every error message, what it means, and what to run |

### Background & Reports

| Document | What it is |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Dual-surface PEG + function architecture, catalog integration, `EXPLAIN` telemetry, and internals of all 7 primitives |
| [docs/EVALUATION.md](docs/EVALUATION.md) | 200-ticket benchmark results, methodology, and reproduction commands |
| [docs/GPU_BACKENDS.md](docs/GPU_BACKENDS.md), [docs/GPU_ROCM.md](docs/GPU_ROCM.md) | GPU requirements, measurements, limits, and the ROCm plugin |
| [docs/BUILDING.md](docs/BUILDING.md) | Building and testing from source |
| [docs/CALIBRATION_PERF.md](docs/CALIBRATION_PERF.md) | Calibration and local performance measurements |
| [docs/SPIKE_RESULTS.md](docs/SPIKE_RESULTS.md) | Provider wire-contract spikes |
| [docs/REVIEW_FOLLOWUP.md](docs/REVIEW_FOLLOWUP.md) | Design decisions and model investigations |
| [CHANGELOG.md](CHANGELOG.md) | Release history |

## Claude Code Skills

**Your AI assistant writes better decision SQL when it knows the exact API.** `anofox-decide` ships a
[Claude Code](https://claude.com/claude-code) plugin with five skills covering every function, the `DECIDE`
PEG dialect, question format, provider option, `local_only` policy, setting, and error message.

Install in any Claude Code session:

```
/plugin marketplace add DataZooDE/anofox-decide
/plugin install anofox-decide@anofox-decide
```

| Skill | Covers |
|---|---|
| `anofox-decide-questions` | binary, choice, and score questions; `decide_probability`, `decide_choice`, `decide_choice_distribution`, `decide_score`, `decide_table`, `decide_answers`; `local_only := true`, NULLs, refusals, concurrency |
| `anofox-decide-sql` | full DECIDE SQL Primitives Suite: `DECIDE`, `DECIDE SQL`, `CHOOSE`/`PARTS`/`COMBINE`, `DECIDE CHECK`, `DECIDE MAP`, `DECIDE JOIN`, `decide_classify_tree`, `DECIDE PLOT`, `decide_catalog`, `decide_stats`, `EXPLAIN` telemetry |
| `anofox-decide-models` | every provider (OpenRouter, Liquid, TypeSafe, Cloudflare, Google, OpenAI, Microsoft, strands, systemone), options MAP, remote opt-in, secrets, settings, errors & fixes |
| `anofox-decide-local` | Laya & Julia (1 / 1.5 / 2) in-process, `decide_download`, `local_only := true`, custom ONNX exports, long text, batching, CUDA/ROCm/MLX GPU plugins |
| `anofox-decide-evaluate` | metrics, ROC & calibration curves (`anofox_plot`), comparing models, Platt scaling, thresholds, abstaining |

The skills live in [`plugins/anofox-decide/`](plugins/anofox-decide/README.md) and are verified by the test suite
on every build (every SQL block parses, offline blocks execute, every function name exists, and every public
function is covered). For local plugin development: `claude --plugin-dir ./plugins/anofox-decide`.

## Status

Calendar-versioned (this is `2026.12.24`), built and tested in CI on Linux (`amd64`, `arm64`), macOS (`arm64`),
and Windows (`amd64`) against **DuckDB 2.0.1** and **DuckDB 1.5.6**. Provider status:
[Providers](docs/api/02-providers.md#overview).

## Development

```bash
git clone --recurse-submodules https://github.com/DataZooDE/anofox-decide.git
cd anofox-decide
GEN=ninja make release      # needs vcpkg: see docs/BUILDING.md
make test_release           # offline suite: SQL tests + Catch2 (no network, no weights)
```

Prerequisites, faster local builds, live tests, and weight-backed tests: [docs/BUILDING.md](docs/BUILDING.md).

## License

- **Extension code:** MIT, see [LICENSE](LICENSE).
- **Models:** the extension binary contains only weight-free graphs. On request, `decide_download` fetches
  Julia-1 and both Laya variants from the pinned [DataZoo mirror](https://huggingface.co/datazoo/anofox-decide-models),
  with pinned upstream fallback on 404 or connection failure. Their Apache-2.0 weights, tokenizers, and configs
  are unchanged. Julia 1.5 and Julia 2 keep their upstream sources. Existing caches are reused; a SHA-256
  mismatch is terminal. See [download configuration](docs/api/03-local-models.md#mirror-downloads) and the
  [reproducible staging tool](tools/mirror_models/README.md). Check each model's license before building on it:

| Model | Provider | License / terms | Where it runs |
|---|---|---|---|
| OpenRouter decision models | OpenRouter | OpenRouter's and each upstream provider's terms | hosted aggregator (`openrouter.ai`); receives the text you score |
| D1 (`d1.3`, `d1.3-ultra`, `d1.2`) | Liquid AI | the provider's API terms | hosted; receives the text you score |
| Jev | TypeSafe | the provider's API terms | hosted; receives the text you score |
| Clef 2, Clef, Clef-flash, Clef-omni | Cloudflare | Apache 2.0 weights; hosted service under Cloudflare's terms | hosted on Workers AI; receives the text you score |
| `gemini-decision-2`, `gemini-decision-1` | Google | the provider's API terms | hosted; receives the text you score |
| `gpt-6-luna` | OpenAI | the provider's API terms | hosted; receives the text you score |
| Microsoft Decision | Microsoft | the provider's terms | your Foundry deployment; receives the text you score |
| strands-decider | Strands Labs | Apache 2.0 | your machine, as a local server |
| Kev | Jared Palmer | Apache 2.0 | your machine, as a local server |
| Julia-1, Julia-1.5, Julia-2 | SupersonicLabs ([Julia-1](https://huggingface.co/SupersonicLabs/Julia-1), [Julia-1.5](https://huggingface.co/SupersonicLabs/Julia-1.5), [Julia-2](https://huggingface.co/SupersonicLabs/Julia-2)) | Apache 2.0 | your machine, in-process; downloaded on request |
| Laya multilingual, Laya typed-decisions | ConvAI Innovations ([convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya)) | Apache 2.0 | your machine, in-process; downloaded on request |

Licenses are as published by each project at the time of writing.

## Telemetry

Sends **anonymous** usage telemetry (extension load and per-function call counts: no state, questions,
answers, model ids, endpoints, keys, or SQL) to PostHog EU through the shared
[`posthog-telemetry`](https://github.com/DataZooDE/posthog-telemetry) library, matching the other anofox
extensions. CI environments are auto-detected and telemetry is disabled there. Opt out any time with
`export DATAZOO_DISABLE_TELEMETRY=1` or `SET anofox_telemetry_enabled = false;`. Nothing is sent while
`enable_external_access` is `false`. Details in [TELEMETRY.md](TELEMETRY.md).

## Feedback & Citation

If `anofox_decide` misbehaves — a model that will not answer, a probability that looks wrong, or an error
that does not tell you what to do — please [open an issue](https://github.com/DataZooDE/anofox-decide/issues)
with the output of `SELECT * FROM decide_doctor();` and the failing call (without your key).

If it saved you time, a star on the repo helps others find it. A small daily banner in interactive terminals
says the same (never printed when piped, in notebooks, or in CI); silence it with `SET datazoo_banner = false;`
or `DATAZOO_NO_BANNER=1`.

```bibtex
@software{anofox_decide,
  title  = {Anofox Decide: Natural-Language Decisions for DuckDB from SQL},
  author = {DataZoo GmbH},
  year   = {2026},
  url    = {https://github.com/DataZooDE/anofox-decide}
}
```
