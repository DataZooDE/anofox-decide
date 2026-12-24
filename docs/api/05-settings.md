# Settings

Settings apply to the whole database instance (`SET name = value;` affects every connection to it, and is
gone when the process ends) and are validated: a bad value fails with the allowed range, the default and an
example.

| Setting | Default | Meaning |
|---|---|---|
| `anofox_decide_model` | *(unset)* | Model id used when a call names none. Unset: name one per call or set it |
| `anofox_decide_allow_remote` | `false` | Opt-in for hosted and server models; the text you score goes to their endpoint ([Providers](02-providers.md)) |
| `anofox_decide_max_concurrency` | `0` | Remote requests in flight at once per endpoint and key, shared by every thread and query of the process, 0 to 64. `0` = automatic: 8 hosted, 1 for the local strands server ([Scoring many rows](01-functions.md#scoring-many-rows)) |
| `anofox_decide_timeout_ms` | `30000` | How long a remote call waits, for the connection and then for each part of the answer, up to one day. Not a limit for the whole request. A timeout is not retried, because the provider may already have billed the request |
| `anofox_decide_max_retries` | `3` | Retries after a `429`, `500`, `502`, `503`, `504`, `529`, or when no connection came about, 0 to 10. A request whose answer was lost on the way is sent at most once more |
| `anofox_decide_max_questions` | `100` | Most questions in one `decide_many` / `decide_table` call, up to 1000 |
| `anofox_decide_cache_dir` | *(unset: `~/.cache/anofox-decide`)* | Where `decide_download` keeps the local models' weights |
| `anofox_decide_mirror_base_url` | `https://huggingface.co/datazoo/anofox-decide-models/resolve/5a864c8837692ae6662a5afaad8bb67408897845` | Repository root for Julia-1 and both Laya models; replace the placeholder with the uploaded commit before release. Accepts `file:///absolute/staging/root`; empty means upstream only. [Fallback and cache behavior](03-local-models.md#mirror-downloads) |
| `anofox_decide_max_length` | `8192` | Tokens a `julia-1` or `julia-2` local model reads per question (`julia-1.5` never reads more than 1024; Laya uses its own config) ([Long text](03-local-models.md#long-text)) |
| `anofox_decide_head_length` | `512` | Tokens reserved for the question and its options in local models |
| `anofox_decide_batch_tokens` | `0` | Local models: score the rows of a whole chunk together, in batches of at most this many padded tokens (batch size times padded length; `1024` to `131072`). `0` scores one text at a time. Answers are the same either way (identical to the last bit on the 200-ticket evaluation); on CPU the effect on speed is small and inconsistent, it exists to feed GPUs ([Batching rows](03-local-models.md#batching-rows)) |
| `anofox_decide_device` | `auto` | Where local models run: `auto` (a GPU only when its plugin is installed, the device is usable and the plugin serves the model; else the CPU), `cpu`, or `cuda` / `rocm` / `mlx`, which fail with the fix when that device cannot serve the model ([GPU](04-gpu.md#choosing-the-device)) |
| `anofox_decide_gpu_precision` | `fp32` | Numeric precision of the GPU backends. Only `fp32`; other values are rejected, never silently run in fp32 |
| `anofox_decide_ep_path` | *(unset: `plugins` inside the cache directory)* | Where the GPU plugins are installed and loaded from; `decide_accelerate()` fills it. The same name as in anofox-tabfm |
| `anofox_decide_plugin_dir` | *(unset)* | Deprecated: the old name of `anofox_decide_ep_path`, read when `anofox_decide_ep_path` is empty; removed in the next release |
| `anofox_decide_on_truncate` | `error` | `error`: a local model refuses text, question or options that do not fit its window; `ignore`: score the shortened input |
| `anofox_decide_api_key` | *(unset)* | Deprecated key for the `typesafe` provider, kept in plain text and used last (after a secret, `key_env` and `TYPESAFE_API_KEY`); use `CREATE SECRET (TYPE anofox_decide, SERVICE 'typesafe', ...)` ([API keys](02-providers.md#api-keys-and-secrets)) |
| `anofox_decide_endpoint` | `https://api.typesafe.ai` | Legacy endpoint for `typesafe`; other providers take a per-model `endpoint` |
| `anofox_telemetry_enabled` | `true` | Anonymous usage telemetry, see [TELEMETRY.md](../../TELEMETRY.md) |
| `anofox_telemetry_key` | *(the project's PostHog key)* | PostHog API key the telemetry is sent with; there is no need to change it |
| `datazoo_banner` | `true` | The once-a-day feedback banner in interactive terminals |

DuckDB's own `threads` setting also sets the local models' CPU threads: they run on `min(threads, physical cores)` (a second
thread per core adds no arithmetic and slows every step), so `SET threads = 1` makes them slower; the default needs no change.

## DuckDB's own settings

| Setting | Effect |
|---|---|
| `enable_external_access = false` | no request leaves the process: remote models, servers on this machine (`strands`, or an endpoint on `localhost`), `decide_download` and `decide_accelerate` give an error. Local models that are already downloaded work |

## Environment variables

| Variable | Used for |
|---|---|
| `TYPESAFE_API_KEY`, `LIQUID_API_KEY`, `CLOUDFLARE_API_TOKEN`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY` | the hosted providers' keys, on their default hosts only; a stored secret wins over them ([API keys](02-providers.md#api-keys-and-secrets)) |
| `HF_TOKEN` | a Hugging Face access token for `decide_download` from gated repositories, sent to `huggingface.co` only ([Gated repositories](03-local-models.md#gated-repositories)) |
| `CLOUDFLARE_ACCOUNT_ID` | the Cloudflare account in the Workers AI URL, unless a model sets `account_id` or the secret has `ACCOUNT_ID` |
| `HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY`, `NO_PROXY` | a proxy for remote models (`HTTPS_PROXY` for `https://` endpoints, `HTTP_PROXY` for `http://`, `ALL_PROXY` as the fallback) and for `decide_download`; `NO_PROXY` lists hosts to reach directly. The lowercase forms are also read. An address without a scheme is taken as `http://`; a login can be part of it (`http://user:password@host:port`). A SOCKS proxy is an error, not ignored. `localhost`, `127.*` and `::1` are never proxied |
| `DATAZOO_DISABLE_TELEMETRY=1` | turns telemetry off, like `SET anofox_telemetry_enabled = false` |
| `DATAZOO_NO_BANNER=1` | silences the feedback banner, like `SET datazoo_banner = false` |

## DuckDB 2.0 PEG Dialect

On DuckDB 2.0+, enable the contextual `decide` PEG dialect (`SET current_dialect = 'decide';`) to use `DECIDE '...'`, `DECIDE SQL (...)`, `DECIDE CHECK`, `DECIDE MAP`, `DECIDE JOIN`, and `DECIDE PLOT` syntax directly in SQL. Reset with `SET current_dialect = 'duckdb';`. On DuckDB 1.5.6, use the `decide_*` / `anofox_decide_*` functions. See [DECIDE SQL Suite](../guides/04-decide-sql-suite.md) and [Architecture](../ARCHITECTURE.md).
