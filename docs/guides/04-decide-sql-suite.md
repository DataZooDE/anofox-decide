# Guide: The DECIDE SQL Primitives Suite

This hands-on guide walks through the full **DECIDE SQL Primitives Suite** in `anofox-decide`, covering both:
- **DuckDB 2.0 PEG Dialect** (`SET current_dialect = 'decide';`)
- **DuckDB 1.5.6+ Standard SQL Functions** (`decide_*` / `anofox_decide_*`)

And showing the universal **Execute vs. Compile (`SQL`)** symmetry at every step.

---

## Prerequisites & Setup

```sql
LOAD anofox_decide;

-- Register or select a calibrated local or remote decision model
SET anofox_decide_model = 'laya-multilingual';

-- Optional on DuckDB 2.0+: enable the contextual PEG dialect
SET current_dialect = 'decide';

-- Inspect what the extension can see in your live catalog
SELECT catalog_name, relation_name, column_name, column_type, is_pk, column_comment
FROM decide_catalog();
```

> [!TIP]
> Add `COMMENT ON TABLE`, `COMMENT ON COLUMN`, `PRIMARY KEY`, `FOREIGN KEY`, and `ENUM` types to your persistent tables—`anofox-decide` reads them automatically to ground SQL synthesis, policy checks, schema mapping, and taxonomy traversal. Avoid `TEMP` tables, which are invisible to the secondary read-only verification connection.

---

## 1. Natural-Language SQL, `CHOOSE`, and `PARTS` / `COMBINE`

**Story**: A DataZoo support lead wants to query `tickets` and `customers` in plain English, or route/compose queries across predefined SQL building blocks.

### Single-Prompt Execution vs. Compile-Only Audit

| Execute (`DECIDE` / `decide_query`) | Compile & Audit (`DECIDE SQL` / `decide_sql`) |
| :--- | :--- |
| ```text<br>-- DuckDB 2.0 PEG<br>DECIDE 'Open urgent tickets by tier';<br>```<br><br>```sql<br>-- DuckDB 1.5.6<br>SELECT * FROM decide_query(<br>  'Open urgent tickets by tier'<br>);<br>``` | ```text<br>-- DuckDB 2.0 PEG<br>DECIDE SQL 'Open urgent tickets by tier';<br>```<br><br>```sql<br>-- DuckDB 1.5.6<br>SELECT sql, status, confidence, bind_ok<br>FROM decide_sql('Open urgent tickets by tier');<br>``` |

### Multi-Template Routing with `CHOOSE`

```text
-- DuckDB 2.0 PEG
DECIDE 'Top customers by open ticket volume'
WITH (min_confidence := 0.55)
CHOOSE (
  by_tier 'Count tickets grouped by customer tier': (
    FROM tickets JOIN customers ON (customer_id)
    SELECT customers.tier, COUNT(*) AS n
    GROUP BY ALL ORDER BY n ?dir[DESC, ASC]
  ),
  by_customer 'Rank individual customers by open tickets': (
    FROM tickets JOIN customers ON (customer_id)
    WHERE tickets.status = 'open'
    SELECT customers.name, COUNT(*) AS open_tickets
    GROUP BY ALL ORDER BY open_tickets DESC LIMIT 10
  )
);
```

On DuckDB 1.5.6, pass `templates := MAP {'by_tier': '...', 'by_customer': '...'}` (or `STRUCT` list) to `decide_query` / `decide_sql`.

### Composable CTEs with `PARTS` / `COMBINE`

```text
-- DuckDB 2.0 PEG
DECIDE 'Monthly revenue and refund rate for enterprise customers'
PARTS (
  rev 'Monthly billed revenue' ON (customers.tier = 'enterprise'): (
    SELECT DATE_TRUNC('month', created_at) AS m, SUM(amount_usd) AS revenue
    FROM invoices JOIN customers USING (customer_id)
    GROUP BY 1
  ),
  ref 'Monthly refund count': (
    SELECT DATE_TRUNC('month', created_at) AS m, COUNT(*) AS refunds
    FROM tickets WHERE category = 'refund'
    GROUP BY 1
  )
)
COMBINE (
  SELECT rev.m, rev.revenue, COALESCE(ref.refunds, 0) AS refunds
  FROM rev LEFT JOIN ref USING (m) ORDER BY rev.m
);
```

On DuckDB 1.5.6, pass `parts := [...]`, `combine := '...'`, and optional `part_threshold := 0.5` to `decide_query` / `decide_sql`.

---

## 2. Inline `DECIDE` Compiler (`DECIDE SQL (<SELECT ...>)`)

**Story**: Filter or score rows inside a standard `SELECT` using inline `DECIDE '...'`, `DECIDE CHOICE`, or `DECIDE SCORE` expressions—and inspect the compiled pure-SQL rewrite before running it.

```text
-- Compile-only audit (DuckDB 2.0 PEG)
DECIDE SQL (
  SELECT ticket_id, subject
  FROM tickets
  WHERE DECIDE 'customer is asking for a refund' ON subject
);
```

```sql
-- DuckDB 1.5.6 equivalent
SELECT sql, status, bind_ok, decisions
FROM decide_compile_sql(
  'SELECT ticket_id, subject FROM tickets WHERE DECIDE ''customer is asking for a refund'' ON subject'
);
```

To execute directly on DuckDB 1.5.6, use `decide_compile_query('SELECT ...')`. When you need row-by-row runtime state serialization inside a scalar `decide_probability` / `decide_choice` call, use `decide_row_state(col1, col2, ...)`:

```sql
SELECT ticket_id,
       decide_probability(decide_row_state(subject, body, tier), 'Urgent outage') AS p_outage
FROM tickets;
```

---

## 3. Semantic Policy & Data-Quality Audits (`DECIDE CHECK`)

**Story**: Audit `expenses` against company reimbursement policies—either explicitly or automatically from `COMMENT ON COLUMN`.

```sql
COMMENT ON COLUMN expenses.description IS 'Business expense with clear vendor and purpose; not personal entertainment';
```

```text
-- DuckDB 2.0 PEG: row-level audit + summary + SQL audit
DECIDE CHECK ON expenses WITH (id_col := 'expense_id', review_margin := 0.10);
DECIDE CHECK SUMMARY ON expenses WITH (id_col := 'expense_id');
DECIDE CHECK SQL ON expenses (
  valid_business 'Clear business purpose and vendor' (min_p := 0.65),
  personal_risk  'Personal entertainment or alcohol'   (max_p := 0.35)
);
```

```sql
-- DuckDB 1.5.6 equivalents
SELECT row_id, rule_name, verdict, probability, threshold, direction
FROM decide_check('expenses', id_col := 'expense_id', review_margin := 0.10);

SELECT rule_name, total_rows, pass_count, review_count, fail_count, pass_rate, worst_row_id
FROM decide_check_summary('expenses', [
  {'name': 'valid_business', 'rule': 'Clear business purpose and vendor', 'min_p': 0.65},
  {'name': 'personal_risk',  'rule': 'Personal entertainment or alcohol', 'max_p': 0.35}
], id_col := 'expense_id');
```

---

## 4. Semantic Schema Mapping & ETL (`DECIDE MAP`)

**Story**: Ingest a German vendor export (`lieferanten_export.csv`) with columns like `Rechnungsdatum` (DD.MM.YYYY), `Betrag_EUR`, and `Kundenname` into a canonical English `invoices` table.

```text
-- 1. Inspect the Hungarian 1:1 column mapping & cast_sql (DuckDB 2.0 PEG)
DECIDE MAP SQL FROM 'lieferanten_export.csv' INTO invoices WITH (sample_rows := 10);

-- 2. Execute the mapped projection & load into target (DuckDB 2.0 PEG)
INSERT INTO invoices
DECIDE MAP FROM 'lieferanten_export.csv' INTO invoices WITH (min_confidence := 0.65);
```

```sql
-- DuckDB 1.5.6 equivalents
SELECT source_col, target_col, confidence, status, cast_sql
FROM decide_map_columns('lieferanten_export.csv', 'invoices', sample_rows := 10);

INSERT INTO invoices
SELECT * FROM decide_map('lieferanten_export.csv', 'invoices', min_confidence := 0.65);
```

`decide_map` automatically handles `TRY_CAST`, `TRY_STRPTIME` for non-ISO dates, `ENUM` priors, and `DEFAULT` preservation for unmapped target columns with defaults.

---

## 5. Two-Stage Semantic Entity Resolution (`DECIDE JOIN`)

**Story**: Link CRM accounts (`crm_accounts`) with ERP billing entities (`erp_vendors`) despite abbreviations, legal suffixes (`GmbH`, `Inc.`), and formatting differences.

```text
-- DuckDB 2.0 PEG
SELECT l.account_id, r.vendor_id, l.name, r.legal_name
FROM crm_accounts AS l
DECIDE JOIN erp_vendors AS r
  ON 'Same legal company or organization'
  WITH (block_on := ['country'], top_k := 5, threshold := 0.80, review_threshold := 0.55, one_to_one := true);
```

```sql
-- DuckDB 1.5.6 equivalent
SELECT left_id, right_id, left_row, right_row, match_p, match_status, lexical_score, candidate_rank
FROM decide_join(
  'crm_accounts', 'erp_vendors', 'Same legal company or organization',
  left_id_col := 'account_id', right_id_col := 'vendor_id',
  block_on := ['country'], top_k := 5,
  threshold := 0.80, review_threshold := 0.55,
  max_pairs := 5000, one_to_one := true
);
```

---

## 6. Hierarchical Taxonomy Classification (`decide_classify_tree`)

**Story**: Route incoming support messages down a 3-level product taxonomy (`support_taxonomy` with `node_id` PK and `parent_id` self-FK).

```sql
SELECT row_id, leaf_id, leaf_label, path, confidence, level_probs, abstained, runner_up_path
FROM decide_classify_tree(
  'support_inbox',
  'message_text',
  'support_taxonomy',
  beam_width := 2,
  min_confidence := 0.50,
  max_depth := 8
);
```

`decide_classify_tree` auto-discovers `id_col` (`PRIMARY KEY`), `parent_col` (self-referencing `FOREIGN KEY`), `label_col`, and `desc_col`, checks for cycles via 3-color DFS, and runs level-synchronous batched beam search.

---

## 7. Verified Chart Synthesis (`DECIDE PLOT`)

**Story**: Generate a verified `anofox-visualization` `::ROLE` SQL query from natural language, inspect it, or execute it directly when `anofox_visualization` is loaded.

```text
-- Inspect generated plot_sql, data_sql, chart_type, and encodings (DuckDB 2.0 PEG)
DECIDE PLOT SQL 'Monthly ticket volume by priority as a stacked bar chart' FROM tickets;

-- Or execute directly when LOAD anofox_visualization is active
DECIDE PLOT 'Monthly ticket volume by priority as a stacked bar chart' FROM tickets;
```

```sql
-- DuckDB 1.5.6 equivalents
SELECT plot_sql, data_sql, chart_type, encodings, title, status, confidence, bind_ok
FROM decide_plot('Monthly ticket volume by priority as a stacked bar chart', source := 'tickets');

SELECT * FROM decide_plot_query('Monthly ticket volume by priority as a stacked bar chart', source := 'tickets');
```

---

## 8. Observability: `EXPLAIN`, `EXPLAIN ANALYZE`, and `decide_stats()`

```sql
-- 1. EXPLAIN runs 0 model calls (Plan Calls: 0 (deferred to scan))
EXPLAIN SELECT * FROM decide_check('expenses', id_col := 'expense_id');

-- 2. EXPLAIN ANALYZE surfaces Model, Device, Model Calls, Inference Time, Tokens, Estimated Cost
EXPLAIN ANALYZE SELECT * FROM decide_check('expenses', id_col := 'expense_id');

-- 3. Query- and session-level breakdown
SELECT scope, model, provider, device, batches, questions, dedup_hits, inference_ms, input_tokens, output_tokens, cost_usd
FROM decide_stats();
```
