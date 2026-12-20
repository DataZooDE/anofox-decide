-- examples/11_taxonomy_classification.sql
-- Hierarchical taxonomy classification with decide_classify_tree:
--   1. Auto-discovers id_col (PRIMARY KEY), parent_col (self-referencing FOREIGN KEY),
--      row_id_col (source PRIMARY KEY), and COMMENT ON TABLE domain framing
--   2. Runs level-synchronous batched beam search across a 3-level, 25-node SaaS support taxonomy
--   3. Emits exact conditional path probabilities, level_probs, early abstention, and runner-up paths
--   4. Inspects EXPLAIN (0 model calls) and session telemetry via decide_stats()
--
--   run it:  duckdb -unsigned -c ".read examples/11_taxonomy_classification.sql"
-- offline: no (the first CALL decide_download fetches ~0.7 GB once into ~/.cache/anofox-decide)

LOAD anofox_decide;

CALL decide_download('laya-multilingual');
SET anofox_decide_model = 'laya-multilingual';

-- ---------------------------------------------------------------------------
-- Setup: 3-level SaaS Support Taxonomy with PK + self-referencing FK
-- ---------------------------------------------------------------------------
CREATE OR REPLACE TABLE support_taxonomy (
    node_id     VARCHAR PRIMARY KEY,
    parent_id   VARCHAR REFERENCES support_taxonomy(node_id),
    label       VARCHAR NOT NULL,
    description VARCHAR
);
COMMENT ON TABLE support_taxonomy IS 'SaaS customer support ticket routing taxonomy';

INSERT INTO support_taxonomy
SELECT node_id, NULLIF(parent_id, ''), label, description
FROM read_csv('examples/data/support_taxonomy.csv')
WHERE parent_id IS NULL OR parent_id = '';

INSERT INTO support_taxonomy
SELECT node_id, parent_id, label, description
FROM read_csv('examples/data/support_taxonomy.csv')
WHERE parent_id IN (SELECT node_id FROM support_taxonomy);

INSERT INTO support_taxonomy
SELECT node_id, parent_id, label, description
FROM read_csv('examples/data/support_taxonomy.csv')
WHERE parent_id IS NOT NULL AND parent_id <> ''
  AND node_id NOT IN (SELECT node_id FROM support_taxonomy);

CREATE OR REPLACE TABLE support_tickets (
    id     INTEGER PRIMARY KEY,
    text   VARCHAR NOT NULL,
    refund BOOLEAN,
    team   VARCHAR
);

INSERT INTO support_tickets
SELECT id, text, refund, team
FROM read_csv('examples/data/support_tickets.csv');

-- ---------------------------------------------------------------------------
-- 1. Hierarchical classification with beam_width := 2 and early abstention
-- ---------------------------------------------------------------------------
SELECT row_id,
       leaf_id,
       leaf_label,
       path,
       round(confidence, 3) AS confidence,
       abstained,
       runner_up_path,
       round(runner_up_confidence, 3) AS runner_up_p
FROM decide_classify_tree(
    'support_tickets',
    'text',
    'support_taxonomy',
    beam_width := 2,
    min_confidence := 0.30,
    max_depth := 8,
    local_only := true
)
ORDER BY CAST(row_id AS INTEGER);

-- ---------------------------------------------------------------------------
-- 2. Observability: EXPLAIN (0 model calls) and session telemetry
-- ---------------------------------------------------------------------------
EXPLAIN
SELECT *
FROM decide_classify_tree(
    'support_tickets',
    'text',
    'support_taxonomy',
    local_only := true
);

SELECT scope, model, provider, device, batches, questions, dedup_hits,
       round(inference_ms, 2) AS inference_ms, input_tokens, cost_usd
FROM decide_stats()
ORDER BY scope, model;
