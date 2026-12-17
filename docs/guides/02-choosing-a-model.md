# Choosing a model

Hosted and local models are profiles over one wire format (System One: `binary`, `choice` and `score`
questions, probabilities back), so a model is just a registered id, and several can be used side by side
in one session with no `SET` in between. All of them answer the same questions through the same
functions, so you can swap the model without touching the query. What each provider supports, and what
does not work yet: [Providers](../api/02-providers.md#overview).

## You have, do this

`SELECT * FROM decide_doctor();` tells you what is ready and how to fix what is not. Then choose one:

| You have | Do this |
|---|---|
| Nothing yet | Use the built-in `stub` to try the SQL: `model := 'stub'` ([what it returns](01-getting-started.md#2-check-the-setup-and-pick-a-model)). |
| A Liquid AI key ([D1](https://docs.liquid.ai/lfm/models/decision-models)) | `export LIQUID_API_KEY=...`, then register `d1.2` ([Getting Started](01-getting-started.md#2-check-the-setup-and-pick-a-model)). |
| A Cloudflare account ([Clef](https://blog.cloudflare.com/clef-decision-models/) on Workers AI) | `export CLOUDFLARE_API_TOKEN=...` and `CLOUDFLARE_ACCOUNT_ID=...`, then `decide_register_model('clef-2', 'cloudflare')` ([Cloudflare Clef](../api/02-providers.md#cloudflare-clef)). |
| A TypeSafe key (Jev) | `export TYPESAFE_API_KEY=...`, then `decide_register_model('jev-latest', 'typesafe')`. |
| An OpenAI key ([Decisions](https://developers.openai.com/api/docs/guides/decisions)) | `export OPENAI_API_KEY=...`, then `decide_register_model('gpt-6-luna', 'openai')` ([OpenAI Decisions](../api/02-providers.md#openai-decisions)). |
| A Gemini API key | `export GEMINI_API_KEY=...`, then `decide_register_model('gemini-decision-2', 'gemini')` ([Gemini Decisions](../api/02-providers.md#gemini-decisions)). |
| A Microsoft Decision deployment in Foundry | `decide_register_model('<deployment>', 'microsoft', MAP {'endpoint': 'https://<resource host>'})` ([Microsoft Decision](../api/02-providers.md#microsoft-decision)). |
| An OpenRouter key (or want a free hosted model) | `export OPENROUTER_API_KEY=...`, then `decide_register_model('perplexity/pplx-decider-v1.3:free', 'openrouter')` or `MAP {'model': 'liquid/d1.3-ultra'}` ([OpenRouter](../api/02-providers.md#openrouter)). |
| A machine that can run a 2B model | Run [strands-decider](https://github.com/strands-labs/strands-decider) locally, no key: [Local servers](../api/02-providers.md#local-servers). |
| Nothing but a laptop and a download (about 0.7 GB) | `CALL decide_download('laya-multilingual');`, then `model := 'laya-multilingual'`. It runs inside DuckDB, offline after the download: [Local models](../api/03-local-models.md). |
| Your own exported ONNX model | Register the files yourself: [Your own exported model](../api/03-local-models.md#your-own-exported-model). |

## Hosted, local server or in-process

| | Hosted API | Local server | In-process |
|---|---|---|---|
| Models | TypeSafe Jev, Liquid AI D1, Cloudflare Clef 2 / Clef / Clef-flash / Clef-omni, OpenAI gpt-6-luna, Google gemini-decision-2 / gemini-decision-1, Microsoft Decision, OpenRouter (Perplexity Decider, Liquid D1.3 Ultra, etc.) | strands-decider, Kev, any System One server | Julia-1, Julia-1.5, Julia-2, Laya multilingual, Laya typed-decisions |
| Your text goes to | the provider | your own server (`https://`, or `http://` on loopback) | nowhere: DuckDB scores it |
| Setup | an API key and `SET anofox_decide_allow_remote = true` | start the server, register it, the same opt-in | `CALL decide_download('<model>')` once |
| Concurrency | several requests at once ([`anofox_decide_max_concurrency`](../api/05-settings.md)) | the same setting; strands gets one at a time by default | CPU, or a GPU with a plugin ([GPU](../api/04-gpu.md)) |
| Reference | [Providers](../api/02-providers.md) | [Local servers](../api/02-providers.md#local-servers) | [Local models](../api/03-local-models.md) |

## How the models compare

Measured on 200 labelled tickets from the public Bitext customer-support dataset (60 refund requests,
140 not; routing into billing / orders / account / other). Full method, caveats and per-class results:
[docs/EVALUATION.md](../EVALUATION.md).

| Model | Runs | Refund accuracy | Refund AUROC | Routing accuracy |
|---|---|---|---|---|
| Perplexity Decider v1.3 (`openrouter`, `:free`)⁴ | hosted API ($0) | 97.0% | 0.999 | 92.0% |
| Perplexity Guardian 1 Decider (`openrouter`)⁴ | hosted API | 96.5% | 0.999 | 87.5% |
| TypeSafe Jev (`typesafe`) | hosted API | 93.0% | 0.984 | 92.0% |
| NVIDIA Nemotron 3.5 Decision 8B (`openrouter`)⁴ | hosted / self-hosted | 95.5% | 0.991 | 85.0% |
| Liquid D1.3 Ultra (`liquid`)⁴ | hosted API | 94.5% | 0.990 | 92.5% |
| Liquid D1.3 (`liquid`)⁴ | hosted API | 93.5% | 0.988 | 92.0% |
| Cloudflare Clef 2 (`cloudflare`)⁴ | hosted API | 87.0% | 0.944 | 81.5% |
| Google gemini-decision-2 (`gemini` / `openrouter`)⁴ | hosted API | 82.0% | 0.961 | 91.0% |
| Laya multilingual | local, in-process | 92.0% | 0.970 | 62.0% |
| Laya typed-decisions | local, in-process | 88.5% | 0.978 | 76.0% |
| Cloudflare Clef (`cloudflare`) | hosted API | 85.0% | 0.951 | 88.0% |
| OpenAI gpt-6-luna (`openai`)¹ | hosted API | 89.0% | 0.952 | 89.0% |
| Google gemini-decision-1 (`gemini`)² | hosted API | 92.0% | 0.998 | 92.5% |
| Liquid D1.2 Ultra (`liquid`)³ | hosted API | 94.0% | 0.992 | 91.0% |
| Liquid D1.2 (`liquid`)³ | hosted API | 95.5% | 0.985 | 85.0% |
| Cloudflare Clef-omni (`cloudflare`)³ | hosted API | 80.5% | 0.860 | 78.5% |
| strands-decider 2B (`strands`) | local server | 81.0% | 0.918 | 65.0% |
| Liquid `d1:free`, since replaced by D1.2 | hosted API | 77.0% | 0.970 | 91.0% |
| Kev-0.8B (`systemone`) | local server | 70.5% | 0.850 | 44.0% |
| Cloudflare Clef-flash (`cloudflare`) | hosted API | 70.0% | 0.769 | 78.5% |
| Julia-1 | local, in-process | 29.5% | 0.407 | 37.5% |
| Julia-2 | local, in-process | 84.5% | 0.918 | 78.0% |
| Julia-1.5 | local, in-process | 80.0% | 0.850 | 25.5% |

¹ Measured on 31 Oct 2026 in a separate run of the same 200 tickets, where Jev scored 95.5% / 0.992 / 90.5%:
gpt-6-luna is significantly behind Jev on refund and level with it on routing; one of its 200 refund answers was
a refusal, scored as wrong ([details](../EVALUATION.md#openai-gpt-6-luna-31-oct-2026)).

² Measured on 12 Nov 2026 in a separate run of the same 200 tickets, where Jev scored 96.0% / 0.990 / 89.5%:
gemini-decision-1 is level with Jev on both questions (not significantly different), finds every refund request
but says "yes" too often at the 0.5 cut-off ([details](../EVALUATION.md#gemini-gemini-decision-1-12-nov-2026)).

³ Measured on 2 Dec 2026 in a separate run of the same 200 tickets, where Jev scored 96.5% / 0.992 / 91.0%: D1.2 Ultra is
level with Jev on both questions, D1.2 on refund only, and Clef-omni is behind both and behind Clef
([details](../EVALUATION.md#liquid-d12-and-cloudflare-clef-omni-2-dec-2026)).

⁴ Measured on 17 Dec 2026 on the same 200 tickets, where Jev (`jev-1.14.0`) scored 95.5% / 0.991 / 90.5%
([details](../EVALUATION.md#december-2026-refresh-perplexity-nemotron-35-liquid-d13-clef-2-and-gemini-decision-2-17-dec-2026)).

Always-no scores 70% on refund and always-billing 45% on routing. Jev is the most accurate overall;
Clef is the third-best router (not significantly different from Jev) and a solid, conservative refund detector
(recall 62% at the 0.5 cut-off), while the smaller Clef-flash is no better than always-no on refund;
strands-decider is conservative on refund (recall 48% at the 0.5 cut-off) and a mid-table router; the old
`d1:free` routed as well as Jev but over-predicted refunds, which D1.2 no longer does;
Laya multilingual matches Jev on refund and is the best in-process model there; Julia-2 (78.0%) and
typed-decisions (76.0%) route best in-process. This is English, template-generated data: a smoke test of relative strength, not a
benchmark of your tickets, so evaluate on your own (how to reproduce this run:
[docs/EVALUATION.md](../EVALUATION.md#reproduce)). Each local ONNX model reproduces its upstream Python
reference to within 5e-5 in probability on a small check set; the hosted models are called as-is.

**Describe the options.** With an option written as what it covers (`'Billing: payments, invoices, refunds and fees'`) instead
of one word (`'billing'`), Laya multilingual routes 87.5% of the same tickets correctly instead of 62.0%, and Laya typed-decisions
82.0% instead of 76.0%, and Julia-2 90.0% instead of 78.0%. That is more than any switch between the in-process models brings
([details](../EVALUATION.md#in-process-models-and-option-texts-2-dec-2026)).

**Which model?** Jev was the most accurate in the 200-ticket evaluation, with D1.2 Ultra level with it, and Clef close behind on
routing. Among models that run in-process, Laya multilingual matched it on refund detection, and
Julia-2 is the best all-rounder (first on three of the five tasks, at 2 to 4 times the run time and 4.6 GB of memory). Start with whichever you have a key
or the hardware for, then compare on your own labelled data.

## Comparing models on your own data

Several models can be registered side by side and named per call, and the metric aggregates work on any
`(probability, label)` pairs, so comparing models is one query over a table of runs:

```sql
SET anofox_decide_allow_remote = true;
SELECT decide_register_model('jev-latest', 'typesafe');
SELECT decide_register_model('d1.2', 'liquid');

CREATE OR REPLACE TABLE runs AS
SELECT 'jev-latest' AS model, id, refund,
       decide_probability(text, 'A refund is requested.', model := 'jev-latest') AS p FROM tickets
UNION ALL
SELECT 'd1.2', id, refund,
       decide_probability(text, 'A refund is requested.', model := 'd1.2') FROM tickets;

SELECT model,
       decide_accuracy(p, refund)    AS accuracy,
       decide_brier_score(p, refund) AS brier,
       decide_ece(p, refund)         AS ece
FROM runs GROUP BY model ORDER BY brier;     -- see examples/04_compare_models.sql
```

The complete version is [`examples/04_compare_models.sql`](../../examples/04_compare_models.sql). How to read
the metrics, plot ROC and calibration curves per model, and fix a model's cut-off:
[Evaluate and calibrate](03-evaluate-and-calibrate.md).
