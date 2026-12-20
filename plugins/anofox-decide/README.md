# anofox-decide — Claude Code plugin

Five skills that teach [Claude Code](https://claude.com/claude-code) the SQL API and `DECIDE` PEG dialect of the
[anofox_decide](https://github.com/DataZooDE/anofox-decide) DuckDB extension.

```
/plugin marketplace add DataZooDE/anofox-decide
/plugin install anofox-decide@anofox-decide
```

| Skill | Covers |
|---|---|
| [`anofox-decide-questions`](skills/anofox-decide-questions/SKILL.md) | binary, choice and score questions; one or several per text; `local_only := true`, NULLs, refusals, scoring many rows |
| [`anofox-decide-sql`](skills/anofox-decide-sql/SKILL.md) | full Decision-Model SQL Primitives Suite: DuckDB 2.0 `DECIDE` PEG dialect & DuckDB 1.5.6 functions (`DECIDE`, `DECIDE SQL (...)`, `CHOOSE`/`PARTS`/`COMBINE`, `DECIDE CHECK`, `DECIDE MAP`, `DECIDE JOIN`, `decide_classify_tree`, `DECIDE PLOT`, `decide_catalog`, `decide_row_state`, `decide_stats`, `EXPLAIN` telemetry) |
| [`anofox-decide-models`](skills/anofox-decide-models/SKILL.md) | providers (OpenRouter, Liquid, TypeSafe, Cloudflare, Google, OpenAI, Microsoft, strands, systemone), options MAP, remote opt-in, secrets, settings, errors |
| [`anofox-decide-local`](skills/anofox-decide-local/SKILL.md) | Laya & Julia (1 / 1.5 / 2) in-process, `decide_download`, `local_only := true`, custom ONNX export, long text, batching, GPU |
| [`anofox-decide-evaluate`](skills/anofox-decide-evaluate/SKILL.md) | metrics, curves, comparing models, calibration, thresholds, abstaining |

Claude loads a skill on its own when a request matches its description. The skills are not slash commands.
To develop the skills in this repository, run `claude --plugin-dir ./plugins/anofox-decide`. How they are
tested is described in [docs/BUILDING.md](https://github.com/DataZooDE/anofox-decide/blob/main/docs/BUILDING.md#the-claude-code-skills).
