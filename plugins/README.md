# plugins/

The GPU plugins are not here: they are [anofox-ggml-adapter](https://github.com/DataZooDE/anofox-ggml-adapter)'s (plugin ABI v3,
shared with anofox-tabfm), and `decide_accelerate()` downloads them from the adapter's release
([GPU acceleration](../docs/api/04-gpu.md)).

| Folder | What it is |
|---|---|
| [`anofox-decide/`](anofox-decide/README.md) | The **Claude Code plugin**: five skills teaching the SQL API and Decision-Model SQL Primitives Suite (`DECIDE`, `DECIDE SQL`, `DECIDE CHECK`, `DECIDE MAP`, `DECIDE JOIN`, `decide_classify_tree`, `DECIDE PLOT`). Install with `/plugin marketplace add DataZooDE/anofox-decide`, then `/plugin install anofox-decide@anofox-decide` ([README](../README.md#claude-code-skills)) |
