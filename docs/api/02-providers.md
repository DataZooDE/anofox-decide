# Providers

Hosted and local models answer the same three question kinds (`binary`, `choice` and `score`, probabilities
back). Most speak one wire format (System One); OpenAI Decisions has its own, and Gemini Decisions a variant
of System One, which the extension maps onto the same functions. A model is just a registered id, and several can be used side by side
in one session with no `SET` in between. Which one to pick: [Choosing a model](../guides/02-choosing-a-model.md).

- [Overview](#overview)
- [Registering a model](#registering-a-model)
- [Hosted providers](#hosted-providers): [TypeSafe Jev](#typesafe-jev), [Liquid AI D1](#liquid-ai-d1), [Cloudflare Clef](#cloudflare-clef), [OpenAI Decisions](#openai-decisions), [Gemini Decisions](#gemini-decisions), [Microsoft Decision](#microsoft-decision), [OpenRouter](#openrouter)
- [API keys and secrets](#api-keys-and-secrets)
- [Local servers](#local-servers)

## Overview

Every provider answers all three question kinds (`binary`, `choice`, `score`).

| Provider | Service and model ids | Runs | Default endpoint | Key |
|---|---|---|---|---|
| `typesafe` | TypeSafe Jev (`jev-latest`) | hosted API; opt-in via `anofox_decide_allow_remote` | `https://api.typesafe.ai` | `TYPESAFE_API_KEY` |
| `liquid` | Liquid AI D1 (`d1.3`, `d1.3-ultra`, `d1.2`, `d1.2-ultra`) | hosted API; same opt-in | `https://api.liquid.ai` | `LIQUID_API_KEY` |
| `cloudflare` | Cloudflare Clef 2 (`clef-2`), Clef (`clef`), Clef-flash (`clef-flash`), Clef-omni (`clef-omni`) | hosted API (Workers AI); same opt-in | `https://api.cloudflare.com` | `CLOUDFLARE_API_TOKEN` |
| `openai` | OpenAI Decisions (`gpt-6-luna`) | hosted API; same opt-in | `https://api.openai.com` | `OPENAI_API_KEY` |
| `gemini` | Gemini Decisions (`gemini-decision-2`, `gemini-decision-1`) | hosted API; same opt-in | `https://generativelanguage.googleapis.com` | `GEMINI_API_KEY` |
| `microsoft` | Microsoft Decision (your deployment's name) | your Foundry deployment; same opt-in | you set it | a secret or `key_env` |
| `openrouter` | any decision model on [OpenRouter](https://openrouter.ai/rankings/decisions) (`<author>/<model>`, e.g. `perplexity/pplx-decider-v1.3:free`, `cloudflare/clef-2`) | hosted aggregator; same opt-in | `https://openrouter.ai` | `OPENROUTER_API_KEY` |
| `strands` | [strands-decider](https://github.com/strands-labs/strands-decider) 2B | local server on loopback; same opt-in | `http://127.0.0.1:8000` | none |
| `systemone` | any System One compatible server, e.g. [Kev](https://github.com/jaredpalmer/kev) | your endpoint (`https://`, or `http://` on loopback); same opt-in | you set it | required (any value for keyless servers such as Kev; or use provider `strands`): [Local servers](#local-servers) |
| `local` | Julia-1, Julia-1.5, Julia-2, Laya multilingual, Laya typed-decisions | in-process on CPU (or a [GPU](04-gpu.md)), offline after setup | — | none ([Local models](03-local-models.md)) |
| `stub` | deterministic placeholder (0.5 / first option / middle level) | in-process, for tests and demos | — | none |

`score` is verified for parity with each model's upstream implementation and against the live services;
unlike refund and routing it has not been scored for accuracy on labelled data.

**Not yet:** images (Cloudflare Clef accepts them, our functions take text only); half-precision GPU
execution (the GPU backends are fp32; see [GPU acceleration](04-gpu.md)); the Von model (it needs
order-invariant attention in the export); on macOS only Apple silicon is built, and WebAssembly, musl and MinGW are not built.

## Registering a model

A hosted or server model sends the text you score to its endpoint, so it sits behind an explicit opt-in that
is off by default. Register it once per database instance (registrations and settings are not stored: repeat
them in each new process), then name it per call or make it the default with `SET anofox_decide_model`:

```sql
SET anofox_decide_allow_remote = true;                       -- hosted and server models need the opt-in
SELECT decide_register_model('jev-latest', 'typesafe');
SELECT decide_register_model('d1.2', 'liquid');
SELECT decide_register_model('clef', 'cloudflare');             -- Cloudflare Clef; 'clef-flash' is the smaller one
SELECT decide_probability('...', '...', model := 'jev-latest');
SELECT decide_probability('...', '...', model := 'd1.2');
```

Per-model options go in a `MAP` (keys `endpoint`, `path`, `model`, `key_env`, `criteria`, `calibration`, `account_id`,
`max_options`, and for OpenAI `input` and `prompt_cache_key`): a self-hosted
server, a different model name on the wire, an explicit key variable for a custom endpoint, or
`criteria: 'name'` for servers whose schema wants a string description per choice option instead of `null`, or a fitted `calibration` ([Calibration](../guides/03-evaluate-and-calibrate.md#calibration)):

```sql
SELECT decide_register_model('kev-latest', 'systemone', MAP {'endpoint': 'http://127.0.0.1:8009'});
SELECT decide_register_model('liquid-d1', 'liquid', MAP {'model': 'd1.2-ultra'});   -- another model name on the wire
SELECT decide_register_model('mine', 'systemone', MAP {'endpoint': 'https://llm.internal', 'key_env': 'MY_KEY_VAR'});
```

`max_options` (2 to 255) says how many options the server takes in one choice question. The default is 255, and 24 for
`strands`; local models know theirs (20, `julia-2` 255). When `decide_sql`, inline `DECIDE`, `decide_plot`, `decide_map` or
`decide_classify_tree` has more tables, columns, templates or labels to choose from, it asks in rounds: equal groups in
one concurrent batch, then the winners against each other. The probabilities you see are those of the last round. The
options you pass to `decide_choice` yourself are not split.

An endpoint is only `scheme://host[:port]`; a path goes in `path`. Cleartext `http://` works for loopback
hosts only. `decide_unregister_model('<id>')` removes a model so the id can be registered again, and
`SELECT * FROM decide_models();` lists what is registered and whether each can be called now.

## Hosted providers

Each hosted provider receives the text you score. How they compare on a 200-ticket evaluation:
[Choosing a model](../guides/02-choosing-a-model.md#how-the-models-compare).

### TypeSafe Jev

| | |
|---|---|
| Provider | `typesafe` |
| Model id | `jev-latest` |
| Default endpoint | `https://api.typesafe.ai` |
| Key | `TYPESAFE_API_KEY`, or `CREATE SECRET (TYPE anofox_decide, SERVICE 'typesafe', API_KEY '...')` |

```bash
export TYPESAFE_API_KEY=...          # before starting DuckDB
```
```sql
SET anofox_decide_allow_remote = true;
SELECT decide_register_model('jev-latest', 'typesafe');
SELECT decide_probability('I want my money back.', 'A refund is requested.', model := 'jev-latest');
```

Two legacy settings apply to this provider
only: `anofox_decide_api_key` (deprecated: used only when no secret, `key_env` or `TYPESAFE_API_KEY` gives a
key; it is kept in plain text and visible through `current_setting`, so use a secret) and `anofox_decide_endpoint`;
other providers take a per-model `endpoint`.

### Liquid AI D1

| | |
|---|---|
| Provider | `liquid` |
| Model ids | `d1.3`, `d1.3-ultra`, `d1.2`, `d1.2-ultra` ([D1](https://docs.liquid.ai/lfm/models/decision-models)) |
| Default endpoint | `https://api.liquid.ai` |
| Key | `LIQUID_API_KEY`, or a secret scoped to `api.liquid.ai` |

```bash
export LIQUID_API_KEY=...            # before starting DuckDB
```
```sql
SET anofox_decide_allow_remote = true;
SELECT decide_register_model('d1.3', 'liquid');               -- or 'd1.3-ultra', 'd1.2', 'd1.2-ultra'
SELECT decide_register_model('liquid-d1', 'liquid', MAP {'model': 'd1.3-ultra'});   -- or another id
```

`d1.3` and `d1.3-ultra` are the current models (`d1.2` and `d1.2-ultra` also still answer). The retired ids
`d1` and `d1:free` answer HTTP 404, and the message names the current ones. On our 200 tickets `d1.3-ultra`
leads routing (92.5%) and finds every refund (100% recall, Brier 0.045), and `d1.3` improves routing over `d1.2`
([How the models compare](../guides/02-choosing-a-model.md#how-the-models-compare)).

### Cloudflare Clef

[Clef](https://blog.cloudflare.com/clef-decision-models/) is Cloudflare's open-weight family of decision models
(Apache 2.0 weights on Hugging Face), served on Workers AI: [`clef-2`](https://huggingface.co/Cloudflare/clef-2)
(57B MoE built on Qwen4-35B-A3B), `clef` (27B), the smaller `clef-flash` (9B) and `clef-omni` (a 30B
mixture of experts with 3B active). It
speaks the same questions as the other hosted models, so the call is the same:

```bash
export CLOUDFLARE_API_TOKEN=...      # before starting DuckDB: a token with "Workers AI - Read" and "Workers AI - Edit"
export CLOUDFLARE_ACCOUNT_ID=...     # the 32-character account id from your Cloudflare dashboard
```
```sql
SET anofox_decide_allow_remote = true;
SELECT decide_register_model('clef-2', 'cloudflare');        -- or 'clef', 'clef-flash', 'clef-omni'; the id is the model name in the URL
SELECT decide_choice('Checkout has been failing for every customer.', 'Which team should handle this?',
                     ['billing', 'technical', 'sales'], model := 'clef-2');
-- the account id can also be given per model: decide_register_model('clef-2', 'cloudflare', MAP {'account_id': '<id>'})
```

Things worth knowing:

- **Cost and speed:** $0.24 per million input tokens for `clef-2` and `clef`, $0.15 for `clef-omni` and $0.038 for `clef-flash`
  (output tokens are $0); one call took about 0.2 to 1 s in our runs. A request takes at most **64 questions** (a call with
  more is refused before anything is sent) and a 64k-token text.
- **Quality:** see [How the models compare](../guides/02-choosing-a-model.md#how-the-models-compare). `clef`
  errs towards "no" at the 0.5 cut-off (specificity 95%); [Calibration](../guides/03-evaluate-and-calibrate.md#calibration)
  shows how to fit the cut-off to your own data.
- **Errors:** Cloudflare answers a wrong token and a valid token of a different account with the same
  "Authentication error", so the message names both causes. A wrong model name is an HTTP 400 "No route for
  that URI"; the message says the models are `clef-2`, `clef`, `clef-flash` and `clef-omni`.
- **Self-hosting (`Cloudflare/clef-2`):** The 57B MoE (`clef-2`), 30B, 27B and 9B weights are too large to run in-process
  like Julia-1 or Laya. To run `Cloudflare/clef-2` on your own GPUs (for example via vLLM or another System One compatible
  server; see the [Hugging Face model card](https://huggingface.co/Cloudflare/clef-2)), expose a System One endpoint and
  register it with provider `systemone`:
  ```sql
  CREATE SECRET (TYPE anofox_decide, SERVICE 'systemone', API_KEY 'local', SCOPE '127.0.0.1');
  SELECT decide_register_model('clef-2-local', 'systemone',
                               MAP {'endpoint': 'http://127.0.0.1:8000', 'model': 'clef-2'});
  ```
- **Not supported:** Clef 2 accepts up to 32 images per request (Clef up to 4, Clef-omni audio and video); the functions
  here take text (including JSON strings such as `to_json(row)::VARCHAR`) only.

### OpenAI Decisions

[OpenAI Decisions](https://developers.openai.com/api/docs/guides/decisions) (`POST /v1/decisions`, model
`gpt-6-luna`) answers the same three question kinds, so the call is the same:

```bash
export OPENAI_API_KEY=...            # before starting DuckDB
```
```sql
SET anofox_decide_allow_remote = true;
SELECT decide_register_model('gpt-6-luna', 'openai');       -- the id is the model name on the wire
SELECT decide_choice('I was charged twice.', 'Which team should handle this?',
                     ['billing', 'technical', 'sales'], model := 'gpt-6-luna');
```

Things worth knowing:

- **Structured state:** a text that is a JSON object or array, such as `to_json(row)` or a JSON column, is sent
  as structured data (an `input_json` part), which OpenAI reads as data rather than prose. Any other text is
  sent as text. The model option `input` overrides this: `'auto'` (the default), `'text'` (always text) or
  `'json'` (the state must be an object or an array, otherwise the call fails).
  ```sql
  SELECT decide_probability(to_json({ticket: text, team: team})::VARCHAR,
                            'The customer reports a damaged product.', model := 'gpt-6-luna')
  FROM tickets;
  ```
- **Prompt cache:** every request carries a `prompt_cache_key`, by default the model id, so the rows of one
  query share OpenAI's prompt cache (it applies from 1,024 shared input tokens). Set your own with
  `MAP {'prompt_cache_key': 'tickets-v1'}`, or send none with `MAP {'prompt_cache_key': ''}`.
  `decide_models()` shows both options.
- **Refusals:** the model can decline to answer a question. Its answer is then NULL in the scalar functions
  and a row with `kind = 'refusal'` and NULL answer fields in `decide_table` / `decide_answers`; the other
  questions of the same request are still answered. In our 200-ticket evaluation this happened once, on a
  harmless refund request. Metrics such as `decide_accuracy` skip NULLs; to count a refusal as wrong, coalesce
  it ([Output columns](01-functions.md#output-columns-of-decide_table)).
- **Limits and cost:** up to **400 questions** per request (raise
  [`anofox_decide_max_questions`](05-settings.md), default 100, to send more than 100); a call with more is
  refused before anything is sent. Input tokens are billed ($0.10 per million uncached); output tokens are
  not.
- **Quality:** see [How the models compare](../guides/02-choosing-a-model.md#how-the-models-compare). At the
  0.5 cut-off it is conservative on refund requests (specificity 96%, recall 73%) and the best calibrated of
  the hosted models we measured.
- **Errors:** a wrong key is an HTTP 401 naming where the key came from; a model name OpenAI does not know (or
  your project may not use) is an HTTP 404, and the message names `gpt-6-luna`. The key never appears in a
  message, even when the service echoes it.
- **Not supported:** images (OpenAI Decisions accepts them; the functions here take text only).

### Gemini Decisions

[Gemini Decisions](https://ai.google.dev/gemini-api/docs) (`POST /v1beta/decisions`, models `gemini-decision-2` and `gemini-decision-1`)
answers the same three question kinds, so the call is the same:

| | |
|---|---|
| Provider | `gemini` |
| Model ids | `gemini-decision-2`, `gemini-decision-1` |
| Default endpoint | `https://generativelanguage.googleapis.com` (path `/v1beta/decisions`) |
| Key | `GEMINI_API_KEY`, or `CREATE SECRET (TYPE anofox_decide, SERVICE 'gemini', API_KEY '...')` |

```bash
export GEMINI_API_KEY=...            # before starting DuckDB (a key from aistudio.google.com/apikey)
```
```sql
SET anofox_decide_allow_remote = true;
SELECT decide_register_model('gemini-decision-2', 'gemini');   -- or 'gemini-decision-1'; the id is the model name on the wire
SELECT decide_choice('I was charged twice.', 'Which team should handle this?',
                     ['billing', 'technical', 'sales'], model := 'gemini-decision-2');
```

Things worth knowing:

- **Question ids:** Gemini only takes ids of 1 to 64 letters, digits, `_` and `-`. The extension always sends
  neutral ids (`q0`, `q1`, ...) and maps the answers back, so any id works in `decide_table` and `decide_many`
  (`'is urgent?'`, `'team.v2'`, `'Ärger'`) and every message names your id.
- **Safety blocks:** Gemini can block a whole request for safety reasons (an HTTP 400 with `safety`,
  `prohibited_content`, `blocklist`, `image_safety` or `content_blocked`). Every question of that row is then a
  refusal: NULL in the scalar functions and `kind = 'refusal'` in `decide_table` / `decide_answers`, as for
  [OpenAI refusals](#openai-decisions). The request is not retried and the query does not fail.
- **The key** travels in the `x-goog-api-key` header, never in the URL. A wrong key is an HTTP 400
  (`API_KEY_INVALID`) that the message reports as a key error naming where the key came from.
- **Limits and cost:** up to **1000 questions** per request (raise [`anofox_decide_max_questions`](05-settings.md),
  default 100, to send more than 100), 2 to 255 options per choice; an empty text is refused before anything is
  sent. Input tokens are billed ($0.10 per million); output tokens are not. There is no context caching and no
  batch API.
- **Answers:** the response names no model, so the `model` column shows the registered id. A structured state
  (`to_json(row)`) is sent as text.
- **Errors:** a model name Gemini does not know is an HTTP 404, and the message names `gemini-decision-2` and `gemini-decision-1`.
- **Options:** `endpoint`, `path`, `model`, `key_env` and `calibration`; `criteria` does not apply (choice
  options are always sent without descriptions).
- **Not supported:** images, audio and PDFs (multimodal input), media `resolution`, and the Vertex AI endpoint.

### Microsoft Decision

[Microsoft Decision](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision)
(`Microsoft-Decision-1.1`) runs as a deployment in your own Foundry resource and speaks System One.

> **Not verified live yet.** This provider is written from Microsoft's documentation and tested against a local
> stand-in, not against a real deployment. Please [report](https://github.com/DataZooDE/anofox-decide/issues) what you see.

| | |
|---|---|
| Provider | `microsoft` |
| Model id | the **name of your deployment**, not `Microsoft-Decision-1.1` |
| Endpoint | the host of your Foundry resource (`https://...`, without the path); there is no default |
| Key | `CREATE SECRET (TYPE anofox_decide, SERVICE 'microsoft', API_KEY '...', SCOPE '<resource host>')`, or the option `key_env` |

```sql
SET anofox_decide_allow_remote = true;
CREATE SECRET (TYPE anofox_decide, SERVICE 'microsoft', API_KEY '<key>', SCOPE 'contoso.example');
SELECT decide_register_model('triage-prod', 'microsoft', MAP {'endpoint': 'https://contoso.example'});  -- the deployment's name
```

- **Key:** sent in the `api-key` header. No environment variable is read by default, because every customer has another
  host and a key is never sent to a host it was not configured for. Entra ID tokens are not supported.
- **Choice options** are sent with their own text as the description.
- **Errors:** a wrong deployment name or address is an HTTP 404 or 422, and the message says what to check.
- **Not supported:** images (Microsoft Decision accepts them; the functions here take text only).

### OpenRouter

[OpenRouter](https://openrouter.ai/rankings/decisions) exposes a System One endpoint (`POST /api/v1/systemone`)
that routes any hosted decision model (`<author>/<model>`, including Perplexity Decider, TypeSafe Jev, Liquid D1,
Cloudflare Clef 2, Gemini, OpenAI, Microsoft, Respan, Parallel, and more) through a single API key:

| | |
|---|---|
| Provider | `openrouter` |
| Model ids | `<author>/<model>`, e.g. `perplexity/pplx-decider-v1.3:free`, `perplexity/guardian-1-decider`, `nvidia/nemotron-3.5-decision-8b`, `liquid/d1.3-ultra`, `cloudflare/clef-2`, `google/gemini-decision-2` |
| Default endpoint | `https://openrouter.ai` (path `/api/v1/systemone`) |
| Key | `OPENROUTER_API_KEY`, or `CREATE SECRET (TYPE anofox_decide, SERVICE 'openrouter', API_KEY '...')` |

```bash
export OPENROUTER_API_KEY=...        # before starting DuckDB
```
```sql
SET anofox_decide_allow_remote = true;
SELECT decide_register_model('perplexity/pplx-decider-v1.3:free', 'openrouter');
SELECT decide_choice('I was charged twice.', 'Which team should handle this?',
                     ['billing', 'technical', 'sales'], model := 'perplexity/pplx-decider-v1.3:free');
-- Give a model a shorter local id:
SELECT decide_register_model('pplx-free', 'openrouter', MAP {'model': 'perplexity/pplx-decider-v1.3:free'});
```

Things worth knowing:

- **One key, many models:** compare models from different authors side by side in one query without configuring
  separate provider accounts. `perplexity/pplx-decider-v1.3:free` is free to call ($0/token).
- **Liquid D1 on OpenRouter:** `liquid/d1.3-ultra` and `liquid/d1.2` are live on OpenRouter (`liquid/d1.2-ultra`
  returns HTTP 404 on OpenRouter; on Liquid's direct API use `d1.2` / `d1.2-ultra`).
- **Model ids:** always include the `<author>/` prefix (e.g. `cloudflare/clef-2`, `liquid/d1.3-ultra` — missing
  the prefix is rejected at registration). An unknown model returns HTTP 400 or 404 and the error message links
  to the rankings page.
- **Returned `model` column & limits:** `decide_table` / `decide_many` report OpenRouter's versioned id (e.g.
  `perplexity/pplx-decider-v1.3-20261112`, `liquid/d1.3-ultra-20261130`). Structured JSON state
  (`to_json(row)::VARCHAR`) is supported as text. Upstream provider limits (such as Clef's 64-question cap) still
  apply.
- **Errors:** a wrong key returns HTTP 401 (`"User not found."`), naming where the key came from; insufficient
  credits on paid models return HTTP 402 pointing to OpenRouter billing or `:free` models.

<!--
  ADD MORE HOSTED PROVIDERS HERE.
  One "### <Service name>" section per provider, in the same shape as the ones above:
  a short table (provider, model ids, default endpoint, key), the export + register + call snippet,
  and "things worth knowing". Then add a row to the Overview table at the top of this page, a link to
  the "Hosted providers" list, and a row to the Models table in README.md.
-->

## API keys and secrets

Every online service gets its key the same way. Environment variables work out of the box
(`export GEMINI_API_KEY=...`), and a DuckDB secret always overrides them. One secret type, `anofox_decide`,
holds the key of any service; `SERVICE` names which one:

```sql
CREATE SECRET (TYPE anofox_decide, SERVICE 'gemini', API_KEY 'AIza...');
CREATE SECRET (TYPE anofox_decide, SERVICE 'liquid', API_KEY getenv('LIQUID_API_KEY'));      -- copy from the env
CREATE SECRET (TYPE anofox_decide, SERVICE 'cloudflare', API_KEY '...', ACCOUNT_ID '<32-character id>');
CREATE SECRET (TYPE anofox_decide, SERVICE 'systemone', API_KEY '...', SCOPE 'llm.internal'); -- your own server
CREATE SECRET (TYPE anofox_decide, SERVICE 'huggingface', API_KEY 'hf_...');                 -- gated downloads
```

| Service (`SERVICE`) | Default host | Env var | Secret fields |
|---|---|---|---|
| `typesafe` | `api.typesafe.ai` | `TYPESAFE_API_KEY` | `API_KEY`, `SCOPE` (optional) |
| `liquid` | `api.liquid.ai` | `LIQUID_API_KEY` | `API_KEY`, `SCOPE` (optional) |
| `cloudflare` | `api.cloudflare.com` | `CLOUDFLARE_API_TOKEN` (and `CLOUDFLARE_ACCOUNT_ID`) | `API_KEY`, `ACCOUNT_ID`, `SCOPE` (optional) |
| `openai` | `api.openai.com` | `OPENAI_API_KEY` | `API_KEY`, `SCOPE` (optional) |
| `gemini` | `generativelanguage.googleapis.com` | `GEMINI_API_KEY` | `API_KEY`, `SCOPE` (optional) |
| `microsoft` | none: your Foundry resource | none (use `key_env`) | `API_KEY`, `SCOPE` (required) |
| `openrouter` | `openrouter.ai` | `OPENROUTER_API_KEY` | `API_KEY`, `SCOPE` (optional) |
| `systemone` | none: your endpoint | none (use `key_env`) | `API_KEY`, `SCOPE` (required) |
| `huggingface` | `huggingface.co` | `HF_TOKEN` | `API_KEY` (the access token), `SCOPE` (optional) |
| `strands` | `127.0.0.1` | none | none: keyless |

`SELECT * FROM decide_services();` shows the same table for this build, and whether a key is found for each
service right now (where it comes from, never the key). `decide_models()` has a `key_source` column per remote
model, and `decide_doctor()` reports both.

Precedence, the same for every service, highest first:

1. A stored secret (write-only, redacted in `duckdb_secrets()`) for the endpoint host. A secret with `SERVICE`
   belongs to that service only, and to its default host only (or exactly the host given as `SCOPE`, for a
   self-hosted endpoint): it never follows an endpoint that a model redirected elsewhere, and never reaches
   another provider registered at the same host. A secret without `SERVICE` (the older form,
   `CREATE SECRET (TYPE anofox_decide, API_KEY '...', SCOPE 'api.liquid.ai')`) still works for the remote
   providers: it matches by its `SCOPE` (a host prefix), or every host when it has none; it is never sent to
   Hugging Face.
2. The model's own `key_env` variable (named at registration; any host).
3. The service's env var, only on the service's default host.
4. Deprecated, `typesafe` only: the `anofox_decide_api_key` setting (plain text, visible through
   `current_setting`). Use a secret instead.

The Cloudflare account id follows the same order: the model's `account_id` option, then the secret's
`ACCOUNT_ID`, then `CLOUDFLARE_ACCOUNT_ID`.

Secrets are bound to a host, not a port: a secret with `SCOPE '127.0.0.1'` is sent to every server on that
machine that a model of its service points at, as DuckDB's own secret scopes and the env vars are. When several
secrets match, the longest scope wins, then a `SERVICE` secret over an older-form one, then a temporary secret
over a persistent one, then the lower secret name, so `CREATE OR REPLACE SECRET <name>` replaces the one in use.
`key_source` and every key error name the secret that was used. `decide_doctor()` warns about the deprecated
setting and about older-form secrets without `SCOPE`, which reach every remote host, including providers added
later (such as `gemini`).

Without a key, every service answers with the same message, for example:

```text
decide_probability: no API key for Gemini at generativelanguage.googleapis.com. Fix: provide one: (1) CREATE
SECRET (TYPE anofox_decide, SERVICE 'gemini', API_KEY '<key>'); (2) export GEMINI_API_KEY=<key> before
starting DuckDB
```

**What `key_env` can reach.** `key_env` is not restricted to API keys: the name goes to `getenv` as it is, and the
value is sent as the key to the endpoint registered with it. Anyone who can run SQL can therefore send any
environment variable of the DuckDB process to a host of their choice. That fits the deployment this extension is
built for, a trusted team without untrusted SQL authors
([threat model](../REVIEW_FOLLOWUP.md#q1--deployment-threat-model-settled)). Where SQL authors are not trusted, turn
remote calls off and lock the configuration:

```sql
-- no external access for all of DuckDB (files, extensions, HTTP) and no remote model calls
SET enable_external_access = false;
SET lock_configuration = true;

-- or only this extension's remote model calls
SET anofox_decide_allow_remote = false;
SET lock_configuration = true;
```

`enable_external_access = false` blocks every remote model call before a key is looked up, whatever
`anofox_decide_allow_remote` says. Servers on this machine (`strands`, `127.0.0.1`) are blocked too. DuckDB cannot
turn the setting on again while the database is running.

A key is never sent to a host it was not configured for. Cleartext `http://` works for loopback hosts only.
Behind a proxy, see [Environment variables](05-settings.md#environment-variables). Hugging Face tokens are only
needed for gated repositories: [Local models](03-local-models.md#gated-repositories).

## Local servers

[strands-decider](https://github.com/strands-labs/strands-decider) (Apache 2.0; 2B Qwen3.5 and Gemma 4
decision checkpoints) needs no key. A choice question may have at most 24 options on the 2B model. It listens on
loopback without authentication, so keep it local:

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu   # or a CUDA/MPS build
pip install strands-decider
strands-decider serve StrandsAgents/strands-decider-2B-hobson-v19 --device cpu --port 8000   # first run downloads ~4.5 GB
```
```sql
SET anofox_decide_allow_remote = true;
SELECT decide_register_model('strands-decider', 'strands');   -- default endpoint http://127.0.0.1:8000
SELECT decide_choice('Help! My payouts have been failing.', 'Which team?', ['billing', 'sales', 'retail'],
                     model := 'strands-decider');
```

Kev (Qwen3.5 + LoRA, Apache 2.0) is run the same way: `python -m kev.serve --run jaredpalmer/kev-0.8b
--port 8009`, register it as `systemone` ([Registering a model](#registering-a-model)) and give it any key,
since it ignores the value but the provider requires one:
`CREATE SECRET (TYPE anofox_decide, SERVICE 'systemone', API_KEY 'local', SCOPE '127.0.0.1')`. Kev-4B, 9B and 27B are more
accurate than 0.8B and need a GPU or a large Mac.

**Self-hosting open-weight GPU decision models (NVIDIA Nemotron 3.5 Decision 8B, Perplexity Decider):**
[`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)
(8.49B, OpenMDW v1.1; also `-NVFP4` for Blackwell GPUs) and Perplexity's open-weight Decider checkpoints can be
served behind SGLang or vLLM with a System One endpoint (`/v1/systemone`) and registered with provider `systemone`:

```sql
SET anofox_decide_allow_remote = true;
CREATE SECRET (TYPE anofox_decide, SERVICE 'systemone', API_KEY 'local', SCOPE '127.0.0.1');
SELECT decide_register_model('nemotron-local', 'systemone',
                             MAP {'endpoint': 'http://127.0.0.1:8000',
                                  'model': 'nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16'});
```

How many requests run at once, per provider: [`anofox_decide_max_concurrency`](05-settings.md).
