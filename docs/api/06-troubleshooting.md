# Troubleshooting

Every error follows one shape, `<function>: <what went wrong>. Fix: <what to run>`, and echoes the value
that caused it. Run `SELECT * FROM decide_doctor();` first when something does not work. If an error does
not tell you what to do, please [open an issue](https://github.com/DataZooDE/anofox-decide/issues) with the
output of `decide_doctor()` and the failing call (without your key).

- [Choosing and calling a model](#choosing-and-calling-a-model)
- [Providers, keys and endpoints](#providers-keys-and-endpoints)
- [Local models](#local-models)
- [GPU](#gpu)
- [Natural language to SQL](#natural-language-to-sql)
- [Values and types](#values-and-types)

## Choosing and calling a model

| You see | It means | Do this |
|---|---|---|
| `no model selected` | the call names no model and no default is set | `decide_probability(..., model := '<id>')` or `SET anofox_decide_model = '<id>'`; register one first with `decide_register_model` |
| `model '<id>' is not registered (given by ...)` | the id is a typo, or never registered, or removed | the message lists the registered ids and a close match; `SELECT * FROM decide_models()` |
| `model '<id>' is a ... model: calling it sends your text to ..., and remote calls are off` | remote models send your text to an endpoint and are off by default | `SET anofox_decide_allow_remote = true;` |

## Providers, keys and endpoints

| You see | It means | Do this |
|---|---|---|
| `no API key for ... at <host>` | no secret, `key_env` or env var supplies a key | the message names both fixes: `CREATE SECRET (TYPE anofox_decide, SERVICE '<provider>', API_KEY '...')` or the provider's variable (`LIQUID_API_KEY`, `GEMINI_API_KEY`, ...); `SELECT * FROM decide_services()` lists them all. A keyless local server uses provider `strands` |
| `... rejected the request (HTTP 401): "Authentication error (code 10000)"` (Cloudflare) | Cloudflare gives this answer for a wrong token and for a token that belongs to another account | check the token has Workers AI - Read and Edit and that `CLOUDFLARE_ACCOUNT_ID` is the account the token belongs to |
| `no Cloudflare account id for model '...'` | a `cloudflare` model needs the account id for its URL | `export CLOUDFLARE_ACCOUNT_ID=<id>`, `ACCOUNT_ID '<id>'` in the `SERVICE 'cloudflare'` secret, or `MAP {'account_id': '<id>'}` |
| `... accepts at most 64 questions per request` | Cloudflare Clef takes at most 64 questions in one request | split the questions across several calls |
| `... rejected the API key (HTTP 401)` (Gemini: HTTP 400) | the service refused the key; the message says where the key came from | replace it: `CREATE OR REPLACE SECRET (TYPE anofox_decide, SERVICE '<provider>', API_KEY '<key>')` (a secret overrides env vars) |
| `... does not know the model '<x>' ... (HTTP 400 / 404)` | the model name sent to the service is wrong (it is the registered id unless you set one; OpenRouter requires `<author>/<model>`) | `decide_register_model('<id>', '<provider>', MAP {'model': '<provider model name>'})` |
| `... refused the request for insufficient credits (HTTP 402)` | the account balance is too low for a paid model (e.g. OpenRouter) | add credits with the provider, or use a free model such as `'perplexity/pplx-decider-v1.3:free'` on `openrouter` |
| `... rejected the request (HTTP 422)` | the service refused the question or options; its own reason is quoted | for a `criteria` complaint register the model with `MAP {'criteria': 'name'}` |
| `... is rate limiting requests (HTTP 429)` | too many calls; retried with the service's Retry-After | `SET anofox_decide_max_retries = 8;` or `SET anofox_decide_max_concurrency = 2;` |
| `... had a server error (HTTP 5xx)` | the service failed; not caused by your query | retry later or use another model |
| `... is not reachable: nothing is listening on 127.0.0.1:<port>` | a local server (strands-decider, Kev) is not running | start it; connection refused on loopback is not retried |
| `... did not answer within N ms` | a slow model or server | `SET anofox_decide_timeout_ms = 60000;`. A timeout is not retried: the provider may already have billed the request (`http_unanswered` in `decide_stats()` counts these) |
| `calling model '<id>' is not allowed because enable_external_access is off` | DuckDB's own setting forbids requests, also to servers on this machine | open the database without `enable_external_access = false` (it cannot be switched on again), or use a local model |
| `... sent too much (...)` | the endpoint sends something other than decisions; answers are a few KB, the limit is 100 MB | check the endpoint in `decide_models()` |
| `... names a proxy that cannot be used` | a SOCKS proxy, or an address that is none, in the variable that the message names | use an `http://host:port` proxy, or put the host in `NO_PROXY` |
| `... answered HTTP 200 but not with JSON (an HTML page)` | the endpoint or path is not a System One server (a login or error page) | check the endpoint and path in `decide_models()` |
| `endpoint '<x>' contains a path` / `has an invalid port` | an endpoint is only `scheme://host[:port]` | `MAP {'endpoint': 'https://host', 'path': '/v1/...'}` |

## Local models

| You see | It means | Do this |
|---|---|---|
| `the graph file '...' does not exist` | the path is wrong; relative paths resolve against the DuckDB working directory | pass the full path of the exported `.onnx`; see [Local models](03-local-models.md) |
| `the text is N tokens but the local model reads at most M ...` | the text does not fit the local model's window, and the end would be ignored | shorten the text (the window cannot grow: 8192 tokens is the maximum, 1024 for `julia-1.5`), lower `anofox_decide_head_length` for a short question (`julia-1`), or `SET anofox_decide_on_truncate = 'ignore';`; `decide_token_count(text)` measures it |
| `... the question is N tokens but only M fit in the head budget` / `option N (...) of question '...' is N tokens but ...` | the question or an option is too long for the part of the window they share | shorten it, raise `anofox_decide_head_length`, or `SET anofox_decide_on_truncate = 'ignore';` |
| `the graph file '...' is a safetensors weights file, not an ONNX graph` (also: text, JSON, HTML, zip, pickle) | the graph argument is not the exported `.onnx` | pass the `.onnx` file that `tools/export_julia` wrote; see [Local models](03-local-models.md) |
| `the graph '...' is not a readable ONNX model` / `the graph '...' cannot run on the ggml engine (...)` | the file passed the registration checks but the engine cannot use it (damaged, incomplete, or an op the engine lacks, named in the message) | export the model again with `tools/export_julia` and register that file, or report the model |
| `the graph '...' has the inputs ..., but a local model is fed ...` | the graph is not a scores graph from `tools/export_julia`; the message names the missing and unused inputs | export it again with `tools/export_julia` |
| `the tokenizer file '...' is a Unigram tokenizer, but local models need a BPE tokenizer` | the tokenizer belongs to another model family | pass the `tokenizer.json` of a Julia-1 or Laya checkpoint |
| `the Laya config file '...' lacks the keys ...` | `rl_agent_config.json` is not the one of a Laya checkpoint | copy it from the checkpoint folder next to the graph |
| `'.../rl_agent_config.json' sits next to the graph ..., so it comes from a Laya checkpoint` | a Laya graph registered without the profile would be scored as `julia-1` | add the 5th argument: `decide_register_model('<id>', 'local', '<graph>', '<tokenizer>', 'laya')` |
| `the local models cannot run on this machine: ...` | the CPU lacks an instruction set the engine needs (the reason names it) | use a hosted model, or a GPU plugin (`CALL decide_accelerate();`) |
| `not enough memory to load the graph '...'` / `ran out of memory scoring with the graph '...'` | the model, or a batch of long texts, does not fit in memory | close other programs; score fewer questions per call, shorten the text (`decide_token_count`) or lower `anofox_decide_max_length` |
| `scoring with the graph '...' failed in the ggml engine (...)` | the engine failed on this graph (the reason is in parentheses) | your own graph: export it again with `tools/export_julia`; a catalog model: report it at https://github.com/DataZooDE/anofox-decide/issues |
| `provider '<x>' takes no file paths` | a remote provider was given a path argument | remote providers take an options `MAP`: `decide_register_model('m', 'typesafe', MAP {'endpoint': 'https://host'})` |
| `model '<id>' is already registered` | ids are unique per database instance | `decide_unregister_model('<id>')`, then register again |

## GPU

| You see | It means | Do this |
|---|---|---|
| `anofox_decide_device is 'cuda' but no 'cuda' device was found on this machine` (also `rocm`, `mlx`) | an explicit GPU device on a machine where none was discovered | `CALL decide_accelerate();` shows what this machine can use, or `SET anofox_decide_device = 'auto';` |
| `anofox_decide_device is 'cuda' but model '<id>' cannot run on cuda:0: ... its plugin is not installed in <dir>` (also `rocm`, `mlx`) | an explicit GPU device whose plugin is missing, unusable, or cannot serve that model; the reason follows the colon | `CALL decide_accelerate();` (see `decide_backends()` for the reason), or `SET anofox_decide_device = 'auto';` |
| `anofox_decide_device is 'cuda' but loading a GPU plugin is not allowed because enable_external_access is off` | DuckDB's own setting forbids loading plugins | `SET enable_external_access = true;` or `SET anofox_decide_device = 'cpu';` |
| `decide_download_runtime: the '<backend>' plugin does not match its published checksum (expected ..., got ...)` and `... was not loaded: it does not match its published checksum` | a damaged download, or the file was replaced after it was installed; the plugin **and** its `.sha256` file have been deleted | retry `CALL decide_download_runtime('<backend>');` (or `CALL decide_accelerate();`), which fetches a verified copy; report it if it recurs |
| `could not fetch the published checksum for the '<backend>' plugin` / `the published checksum file ... does not mention '<file>'` | the release has no usable `.sha256` asset, or the network failed; the plugin was deleted rather than used unverified | retry the call; if it persists the release is incomplete: update the extension (`FORCE INSTALL anofox_decide FROM community;`) |
| `the 'cuda' backend ... a runtime library it needs is missing` / `ran out of device memory` | the NVIDIA driver (`libcuda.so.1`), the ROCm HIP, hipBLAS and rocBLAS libraries or Apple MLX (`brew install mlx mlx-c`) is not installed; or the batch does not fit the card | install it, then `CALL decide_accelerate();`; for memory `SET anofox_decide_batch_tokens = 4096;` or `SET anofox_decide_device = 'cpu';`. More in [docs/GPU_BACKENDS.md](../GPU_BACKENDS.md#troubleshooting) |
| `cannot load the GPU plugin '...': a runtime library it needs is missing (...)` | the plugin is installed, but the driver, ROCm or MLX it links is not | the Fix names what to install (the NVIDIA driver; ROCm's HIP, hipBLAS and rocBLAS; `brew install mlx mlx-c`), then `CALL decide_accelerate();` |
| `cannot load the GPU plugin '...'` / `'...' is not an anofox GPU plugin` / `the GPU plugin '...' was built against plugin ABI version ...` | the plugin file is missing, damaged or for another version of the extension | `CALL decide_accelerate();` installs the verified plugin |

## Natural language to SQL

| You see | It means | Do this |
|---|---|---|
| `decide_query failed with status 'needs_clarification'` | two or more candidate tables or required slot choices are near-ties | run the suggested `SELECT * FROM decide_sql(...)` to read `clarification`, narrow `tables := ['...']` or `catalog := '...'`, or rephrase the prompt |
| `decide_query failed with status 'low_confidence'` | overall calibrated confidence is below `min_confidence` (default `0.65`) | inspect `decisions` JSON via `decide_sql(...)`, supply an explicit `template := $$...$$`, or lower `min_confidence` |
| `decide_query failed with status 'bind_error'` | the specialized SQL did not pass DuckDB's binder (or no tables matched the catalog scope) | inspect `sql` from `decide_sql(...)`, verify `catalog` / `schema` / `tables`, or check attached database visibility |
| `decide_query failed with status 'fallback_recommended': final intent verification failed (verify := true)` | the final binary verification check flagged a mismatch between the compiled SQL and the prompt | inspect `sql` and `slots` via `decide_sql(...)`, refine the prompt or template, or pass `verify := false` after reviewing |
| `decide_sql_template: no tables or views found` | no user tables or views exist in the requested catalog/schema/tables scope | create or `ATTACH` a database first, or widen `catalog` / `schema` / `tables` |
| `TEMP table '...' is not visible to the separate read-only scan connection` | `TEMP` tables are session-local (and uncommitted `BEGIN` writes are isolated) from the secondary read-only connection used for scanning/profiling | materialize a committed permanent (non-`TEMP`) table (`CREATE TABLE ...`) or pass a `SELECT` over committed non-`TEMP` tables / inline `VALUES` |
| `anofox_visualization role types ... not registered in the catalog` (from `decide_plot_query`) | `decide_plot_query` checked DuckDB's `TypeCatalogEntry` before calling any model and found `anofox_visualization` unloaded | run `LOAD anofox_visualization;` first, or call `decide_plot(...)` to inspect `plot_sql` and `data_sql` |
| `candidate pairs exceed max_pairs` / `max_rows` exceeded | safety guardrail hit on `decide_join`, `decide_check`, or `decide_classify_tree` | add `block_on := [...]`, lower `top_k`, filter inputs, or raise `max_pairs := ...` / `max_rows := ...` |
| `Parser Error: syntax error at or near "DECIDE"` | `DECIDE` PEG syntax used without enabling the DuckDB 2.0 dialect (or running on DuckDB 1.5.6) | on DuckDB 2.0+, run `SET current_dialect = 'decide';`; on DuckDB 1.5.6, use `decide_query(...)`, `decide_sql(...)`, `decide_check(...)`, `decide_map(...)`, `decide_join(...)`, `decide_plot(...)` |
| `EXPLAIN` shows `Plan Calls: 0 (deferred to scan)` | expected behavior on scan/audit functions (`decide_sql`, `decide_compile_sql`, `decide_check`, `decide_map_columns`, `decide_join`, `decide_classify_tree`, `decide_plot`): `EXPLAIN` performs 0 model calls | run `EXPLAIN ANALYZE` (DuckDB 2.0+) or `SELECT * FROM decide_stats();` to inspect runtime calls, tokens, latency, and cost |
| `EXPLAIN`, `DESCRIBE` or `PREPARE` of `decide_query`, `decide_compile_query`, `decide_plot_query` or `decide_map` costs money | these functions ask the model while the query is planned, because its answer decides the columns | explain `decide_sql`, `decide_compile_sql`, `decide_plot` or `decide_map_columns` instead |

## Values and types

| You see | It means | Do this |
|---|---|---|
| `<setting>: must be between A and B, got X` | a setting is out of range | the message shows the default and an example `SET` |
| `threshold must be between 0 and 1, got 70` | thresholds are fractions, not percents | use `0.7` for 70% |
| `probability must be between 0 and 1` (metrics) | the first argument is not a probability | pass probabilities, not percents or logits (`p / 100.0`); NaN: `NULLIF(p, 'NaN'::DOUBLE)` |
| `No function matches ... explicit type casts` | DuckDB's own message for argument types | cast the arguments (`x::VARCHAR`, `y = 1`); `decide_choice` options must be a list of strings `['a','b']` |

Related: [Providers](02-providers.md), [Local models](03-local-models.md), [GPU acceleration](04-gpu.md), [Settings](05-settings.md).
