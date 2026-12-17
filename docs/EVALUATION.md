# Model evaluation on 200 labelled tickets

Run on 1 Oct 2026 with `tools/eval` (commit that added this file); strands-decider was added on 2 Oct and
Cloudflare Clef and Clef-flash on 3 Oct 2026 (same tickets, same questions). Every model scores the
same 200 tickets through the extension, one `decide_table` call per ticket with two questions:

- **refund** (yes/no): "A refund is requested." Ground truth: the ticket's intent is `get_refund`.
- **routing** (choice): "Which team should handle this request?" with options
  `billing` / `orders` / `account` / `other`. Ground truth: the ticket's category mapped to a team.

## Data

Public [Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
(CDLA-Sharing-1.0; 27 intents, 11 categories). It is downloaded by `tools/eval/make_sample.py`, not
committed. The sample is deterministic (seed 20260930): 60 `get_refund` positives and 140 negatives
spread over routing classes so that routing is not dominated by `billing`. Negatives include
deliberately hard ones (`check_refund_policy`, `payment_issue`, `cancel_order`, complaints);
`track_refund` is excluded because "I expect a refund of X" has no clear label. Routing mix: billing 90
(60 refund requests + 30 other billing), orders 40, account 40, other 30.

## Results

Refund: 60 positive / 140 negative (always-no baseline 70%). Routing mix: billing 90, orders 40, account 40, other 30 (always-billing baseline 45%).

## Refund (yes/no, threshold 0.5)

| Model | Accuracy [95% CI] | Balanced acc | Recall | Specificity | AUROC | Brier | ECE |
|---|---|---|---|---|---|---|---|
| TypeSafe Jev | 93.0% [89-96] | 94.5% | 98% | 91% | 0.984 | 0.066 | 0.125 |
| Laya multilingual | 92.0% [87-95] | 93.8% | 98% | 89% | 0.970 | 0.066 | 0.074 |
| Liquid D1 | 77.0% [71-82] | 83.6% | 100% | 67% | 0.970 | 0.157 | 0.225 |
| Laya typed-decisions | 88.5% [83-92] | 82.3% | 67% | 98% | 0.978 | 0.090 | 0.169 |
| Cloudflare Clef | 85.0% [79-89] | 78.3% | 62% | 95% | 0.951 | 0.110 | 0.105 |
| Kev-0.8B (server) | 70.5% [64-76] | 76.1% | 90% | 62% | 0.850 | 0.206 | 0.245 |
| strands-decider 2B (server) | 81.0% [75-86] | 71.7% | 48% | 95% | 0.918 | 0.129 | 0.152 |
| Cloudflare Clef-flash | 70.0% [63-76] | 61.9% | 42% | 82% | 0.769 | 0.200 | 0.153 |
| Julia-1 | 29.5% [24-36] | 45.8% | 87% | 5% | 0.407 | 0.633 | 0.637 |

## Routing (billing / orders / account / other)

| Model | Accuracy [95% CI] | Macro recall | billing recall | orders recall | account recall | other recall |
|---|---|---|---|---|---|---|
| TypeSafe Jev | 92.0% [87-95] | 90.7% | 98% | 95% | 70% | 100% |
| Liquid D1 | 91.0% [86-94] | 89.5% | 96% | 85% | 88% | 90% |
| Cloudflare Clef | 88.0% [83-92] | 87.4% | 92% | 78% | 80% | 100% |
| Cloudflare Clef-flash | 78.5% [72-84] | 82.8% | 69% | 85% | 78% | 100% |
| Laya typed-decisions | 76.0% [70-81] | 77.4% | 71% | 88% | 78% | 73% |
| strands-decider 2B (server) | 65.0% [58-71] | 70.7% | 51% | 82% | 62% | 87% |
| Laya multilingual | 62.0% [55-68] | 64.6% | 57% | 55% | 70% | 77% |
| Kev-0.8B (server) | 44.0% [37-51] | 55.5% | 18% | 48% | 60% | 97% |
| Julia-1 | 37.5% [31-44] | 42.5% | 20% | 70% | 50% | 30% |

## Significance (exact McNemar, paired on the same tickets)

Refund vs TypeSafe Jev, routing vs TypeSafe Jev; p < 0.05 means the difference is unlikely to be chance on this sample.

| Model | Refund p | Routing p |
|---|---|---|
| Laya multilingual | 0.832 | 0.000 |
| Liquid D1 | 0.000 | 0.832 |
| Laya typed-decisions | 0.163 | 0.000 |
| Cloudflare Clef | 0.004 | 0.152 |
| Kev-0.8B (server) | 0.000 | 0.000 |
| strands-decider 2B (server) | 0.000 | 0.000 |
| Cloudflare Clef-flash | 0.000 | 0.000 |
| Julia-1 | 0.000 | 0.000 |

Wall time for the 200 tickets (not comparable across hardware and networks): Julia-1 21 s, Laya multilingual
48 s, Laya typed-decisions 87 s, Jev 72 s, Kev-0.8B 296 s (CPU), strands-decider 2B 396 s (CPU, no GPU on the
test machine), Cloudflare Clef 134 s and Clef-flash 86 s (one `decide_table` call per ticket, so one request at a
time), Liquid D1 1807 s. D1's free tier showed highly
variable latency (1 to 34 s per call in plain `curl` tests on the same payloads), so this is the API, not
the extension.

## Calibration

Raw cut-offs differ per model (D1 says "refund" for every complaint at 0.5), so each model's refund
probabilities were re-scaled with Platt scaling, the same maths as `decide_fit_calibration` and the
registration option `MAP {'calibration': 'platt:a,b'}`. To keep the estimate honest the tickets are split
into two stratified halves, the scaling is fitted on one half and applied to the other (both halves are
scored this way), averaged over 20 random splits. Each fit therefore uses 100 tickets (30 refund) and is
judged on tickets it never saw.

| Model | Accuracy @0.5 raw -> calibrated | Brier raw -> calibrated | ECE raw -> calibrated |
|---|---|---|---|
| Liquid D1 | 77.0% -> 91.0% | 0.157 -> 0.065 | 0.225 -> 0.049 |
| TypeSafe Jev | 93.0% -> 93.2% | 0.066 -> 0.050 | 0.125 -> 0.046 |
| Laya multilingual | 92.0% -> 93.7% | 0.066 -> 0.055 | 0.074 -> 0.052 |
| Laya typed-decisions | 88.5% -> 93.5% | 0.090 -> 0.054 | 0.169 -> 0.048 |
| Kev-0.8B | 70.5% -> 80.7% | 0.206 -> 0.143 | 0.245 -> 0.069 |

- **D1's weakness was calibration, not discrimination.** Scaling lifts it from 77% to 91% and its Brier score to
  Jev's level, so the model ranks refund requests well and only its cut-off was off.
- **Every model's probabilities get more honest** (Brier and ECE fall for all five), and the spread between
  the top four on refund shrinks from 16 points to under 3 (D1 91.0%, Jev 93.2%, Laya typed-decisions 93.5%,
  Laya multilingual 93.7%), which is inside the sampling interval of 200 tickets (about +/-5 points).
  Laya typed-decisions gains most among them (88.5% -> 93.5%), because its raw cut-off was too conservative.
- **Kev-0.8B improves but stays behind** (80.7%).
- **Julia-1 cannot be calibrated**: its probabilities rank refund requests worse than chance (AUROC 0.407), and
  the fit correctly refuses it.
- Routing is a choice question and is not calibrated; the routing table above is unchanged.
- This is in-distribution: the calibration is fitted and judged on the same kind of (template-generated,
  English) tickets. Expect a calibration fitted on one ticket stream to need a refit on another.

Reproduce from the results of `run_eval.py`: `python3 tools/eval/crossfit_calibration.py --tickets
/tmp/eval/tickets.csv --results /tmp/eval/out`.

## What it shows

- **Jev is the most accurate overall** (93% refund, 92% routing) and the best calibrated on refund (Brier 0.066).
- **Laya multilingual matches Jev on refund** (92%, p = 0.83) and is the best-calibrated model (ECE 0.074), but
  routes much worse (62% vs 92%, p < 0.001). Among models that run in-process it is the best refund detector.
- **Laya typed-decisions is the best in-process router** (76%), but at the 0.5 cut-off it misses a third of
  refund requests (recall 67%, specificity 98%).
- **Liquid D1 matches Jev on routing** (91% vs 92%, p = 0.83) and ranks refunds as well as Laya multilingual
  (AUROC 0.970), but is over-confident on "refund": at 0.5 it flags every complaint, human-agent request and
  refund-policy question (specificity 67%). A cut-off near 0.9 would give about 90% on this sample. That
  number is chosen after the fact on the same data, so it is an indication of a calibration issue, not a
  fair accuracy estimate.
- **strands-decider 2B** (added 2 Oct 2026; a Qwen3.5 torso with a pointer head, served locally) is mid-table:
  81% refund, 65% routing. It is conservative on refund (recall 48%, specificity 95%, AUROC 0.918): a cut-off
  near 0.27 would give about 86% on this sample, chosen after the fact on the same data. It routes better than
  Laya multilingual and Kev-0.8B but clearly worse than Jev and D1 (p < 0.001). It is the only model here that
  ran with a different choice-criteria mode (`criteria: 'name'`, required by its server schema); that is a wire
  detail, not a quality difference.
- **Cloudflare Clef** (added 3 Oct 2026; hosted on Workers AI) is the third-best router (88%, behind Jev 92% and
  D1 91%; not significantly different from Jev, p = 0.15) and a solid refund detector (85%, AUROC 0.951), but
  significantly behind Jev on refund (p = 0.004). Like strands-decider it errs towards "no" at the 0.5 cut-off
  (recall 62%, specificity 95%).
- **Cloudflare Clef-flash** (the 9B variant) is much weaker on this sample: 70% refund, no better than always-no
  (AUROC 0.769, recall 42%), and 78.5% routing; significantly behind Jev on both (p < 0.001). It took a third
  less time on the sample (86 s against 134 s) and costs about 2.7 times less per token ($0.09 against $0.24 per
  million input tokens), so there is a trade, but not for refund detection here. Sending the option names as choice descriptions (`criteria: 'name'`)
  instead of `null` made no difference for either model (routing 87.5% and 78.0% against 88.0% and 78.5%), so
  the `cloudflare` provider keeps the default.
- **Kev-0.8B and Julia-1 are not competitive** on this task. Julia-1 answers "refund" for almost everything
  (AUROC below 0.5); its local port reproduces the upstream Python implementation exactly (see
  REVIEW_FOLLOWUP.md), so this is the model, not the port.
- An earlier 8-ticket check ranked D1 first (8/8, 8/8). That sample was too small and
  too easy; on 200 tickets D1's refund result is clearly worse than Jev's and Laya multilingual's.

## Caveats

- **English only.** Bitext is English, so the multilingual claims of Laya multilingual and Julia-1 are not
  tested here.
- **Synthetic, template-generated text.** Bitext utterances are shorter and cleaner than real tickets, and
  intents map neatly to categories. Expect lower absolute numbers on your own data.
- **One sample, one seed.** Confidence intervals are Wilson 95% intervals on 200 tickets (about +/-5 points);
  the McNemar p-values compare models paired on the same tickets.
- **Label definitions are ours.** "Refund requested" is the `get_refund` intent and the routing classes are
  our grouping of Bitext categories; a different definition would move the numbers.
- **Hosted models change over time** (`jev-latest`, `d1:free`, `clef`, `clef-flash`); the run is a dated snapshot. Liquid has since renamed `d1:free` to `d1` (and added `d1.1` and `d1-ultra`); `d1:free` now answers 404.
  Ticket text was sent to Liquid AI, TypeSafe and Cloudflare for those runs.
- **Local models use the extension's own conversion.** Each local model was verified against its upstream
  Python reference on the original 8 tickets; the 200-ticket run did not re-verify that.

## Reproduce

```bash
python3 tools/eval/make_sample.py --out /tmp/eval            # downloads Bitext, writes /tmp/eval/tickets.csv
# local models need exported graphs (see tools/export_julia/README.md); hosted need LIQUID_API_KEY / TYPESAFE_API_KEY / CLOUDFLARE_API_TOKEN + CLOUDFLARE_ACCOUNT_ID / OPENAI_API_KEY / GEMINI_API_KEY
export JULIA_ONNX=... JULIA_WEIGHTS_DIR=... LAYA_ML_ONNX=... LAYA_ML_DIR=... LAYA_TD_ONNX=... LAYA_TD_DIR=...
python3 tools/eval/run_eval.py --tickets /tmp/eval/tickets.csv --out /tmp/eval/out --models d1.2,jev,clef,clef-flash,laya-ml,laya-td,julia
python3 tools/eval/run_eval.py --tickets /tmp/eval/tickets.csv --out /tmp/eval/out --models kev       # needs a running Kev server
python3 tools/eval/run_eval.py --tickets /tmp/eval/tickets.csv --out /tmp/eval/out --models strands   # needs a running strands-decider server
```

`run_eval.py --analyse-only` recomputes the report from existing `results_*.csv` files (copy results from
several runs into one directory first).

## Run time and concurrency (2 Oct 2026)

The remote latency noted above (1 to 34 s per call) made sequential runs slow. Scalar `decide_*` calls now send a
chunk's requests concurrently (`anofox_decide_max_concurrency`, default 8 for hosted providers): 8 real D1 calls took
176.7 s one after another and 23.1 s together. `tools/eval/run_eval.py` now scores through `decide_answers` (the rows of `decide_table` as a value, so the scalar
pipeline and its concurrency apply; a `LATERAL decide_table` join runs one row at a time). Measured on the 200-ticket
sample with Cloudflare Clef (two questions per ticket, 200 requests), 3 Oct 2026: 13 s with the default concurrency
(8), against 134 s for the earlier `LATERAL decide_table` run and 86 s with `--concurrency 1` through
`decide_answers` (hosted latency varies from run to run, so compare the 13 s with the 86 s of the same code path).
Accuracy is identical: 85.0% refund, 88.0% routing, refund AUROC 0.951, and the refund probabilities and routing
choices of all 200 tickets equal the earlier run's. Use `--concurrency N` to set `anofox_decide_max_concurrency`
for a run.


## OpenAI gpt-6-luna (31 Oct 2026)

The same 200 tickets and the same two questions, through provider `openai` (`gpt-6-luna`), scored in the same
run as TypeSafe Jev and Cloudflare Clef (`run_eval.py --models luna,jev,clef`). Jev's and Clef's numbers in this
run match the tables above within one ticket.

| Model | Refund accuracy [95% CI] | Balanced acc | Recall | Specificity | AUROC | Brier | ECE | Routing accuracy [95% CI] | Routing macro recall |
|---|---|---|---|---|---|---|---|---|---|
| TypeSafe Jev | 95.5% [92-98] | 95.4% | 95% | 96% | 0.992 | 0.054 | 0.131 | 90.5% [86-94] | 89.5% |
| OpenAI gpt-6-luna | 89.0% [84-93] | 84.5% | 73% | 96% | 0.952 | 0.088 | 0.079 | 89.0% [84-93] | 87.6% |
| Cloudflare Clef | 83.5% [78-88] | 76.8% | 60% | 94% | 0.949 | 0.117 | 0.116 | 87.0% [82-91] | 86.0% |

- Refund: gpt-6-luna is significantly behind Jev (exact McNemar p = 0.004) and ahead of Clef. It is
  conservative: specificity matches Jev's, but at the 0.5 cut-off it finds 73% of the refund requests. Its
  probabilities are the best calibrated of the three (ECE 0.079), so a lower threshold, or `decide_fit_calibration`,
  is the lever.
- Routing: not significantly different from Jev (p = 0.629). It routes account tickets better than Jev (85% vs 72%)
  and order tickets worse (70% vs 90%).
- **One refusal** in 200 tickets: for ticket 195 ("where do I get a reimbursement?") the model answered the
  routing question but refused the refund question, reproducibly. The extension returns NULL for it
  (`kind = 'refusal'` in `decide_table`); the evaluation scores a refusal as a wrong answer.
- Wall time for the 200 tickets with the default concurrency (8): 5 s, the same as Jev.

## Gemini gemini-decision-1 (12 Nov 2026)

The same 200 tickets and the same two questions, through provider `gemini` (`gemini-decision-1`), scored in the
same run as TypeSafe Jev (`run_eval.py --models gemini,jev`). Jev's numbers in this run match the tables above
within one ticket.

| Model | Refund accuracy [95% CI] | Balanced acc | Recall | Specificity | AUROC | Brier | ECE | Routing accuracy [95% CI] | Routing macro recall |
|---|---|---|---|---|---|---|---|---|---|
| TypeSafe Jev | 96.0% [92-98] | 95.7% | 95% | 96% | 0.990 | 0.054 | 0.129 | 89.5% [84-93] | 89.0% |
| Gemini gemini-decision-1 | 92.0% [87-95] | 94.3% | 100% | 89% | 0.998 | 0.068 | 0.166 | 92.5% [88-95] | 91.0% |

- Refund: not significantly different from Jev (exact McNemar p = 0.096). It finds every refund request (recall
  100%) and has the highest AUROC we measured (0.998), but at the 0.5 cut-off it says "yes" too often
  (specificity 89%): a higher threshold, or `decide_fit_calibration`, is the lever.
- Routing: the best routing accuracy among the hosted models in our runs, not significantly ahead of Jev
  (p = 0.180). It routes billing (99%) and account tickets (85%) better than Jev and order tickets worse (80% vs 88%).
- No refusals and no safety blocks on these tickets.
- Wall time for the 200 tickets with the default concurrency (8): 8 s (Jev: 5 s).

## Liquid D1.2 and Cloudflare Clef-omni (2 Dec 2026)

The same 200 tickets and the same two questions (`run_eval.py --models d1.2,d1.2-ultra,clef-omni,clef,jev`). Jev's and Clef's numbers
match the earlier runs within a few tickets.

| Model | Refund accuracy [95% CI] | Balanced acc | Recall | Specificity | AUROC | Brier | ECE | Routing accuracy [95% CI] | Routing macro recall |
|---|---|---|---|---|---|---|---|---|---|
| TypeSafe Jev | 96.5% [93-98] | 96.1% | 95% | 97% | 0.992 | 0.053 | 0.133 | 91.0% [86-94] | 90.1% |
| Liquid D1.2 Ultra | 94.0% [90-97] | 95.7% | 100% | 91% | 0.992 | 0.041 | 0.059 | 91.0% [86-94] | 89.6% |
| Liquid D1.2 | 95.5% [92-98] | 95.4% | 95% | 96% | 0.985 | 0.037 | 0.056 | 85.0% [79-89] | 88.2% |
| Cloudflare Clef-omni | 80.5% [74-85] | 83.7% | 92% | 76% | 0.860 | 0.155 | 0.133 | 78.5% [72-84] | 77.3% |
| Cloudflare Clef | 84.5% [79-89] | 78.5% | 63% | 94% | 0.951 | 0.113 | 0.109 | 86.0% [81-90] | 85.6% |

- **D1.2 fixes what we reported for `d1:free`** (77.0% refund accuracy, too many false refunds): it is not significantly different from Jev
  on refund (exact McNemar p = 0.774) and the best calibrated of the five. On routing it is behind Jev (p = 0.036).
- **D1.2 Ultra** is not significantly different from Jev on either question (p = 0.267 and 1.000) and finds every refund request.
- **Clef-omni** is significantly behind Jev on both. It takes images, audio and video, which the functions here do not use, so for text
  `clef` is the better choice.

## In-process models and option texts (2 Dec 2026)

200 rows per column: the two questions on the same tickets (routing once with the option names and once with a short description of each,
such as `'Orders: placing, changing, cancelling, tracking and delivery'`), AG News ("What is the topic of this news item?", four topics)
and Rotten Tomatoes ("The review is positive."). Accuracy; yes/no at the 0.5 cut-off.

| Model | Refund | Routing, names | Routing, descriptions | AG News | Rotten Tomatoes |
|---|---|---|---|---|---|
| Julia-2 | 84.5% | 78.0% | 90.0% | 84.5% | 89.0% |
| Laya typed-decisions | 88.5% | 76.0% | 82.0% | 90.5% | 80.0% |
| Laya multilingual | 92.0% | 62.0% | 87.5% | 89.5% | 55.5% |
| Julia-1 | 29.5% | 37.5% | 65.0% | 83.5% | 56.5% |
| Julia-1.5 | 80.0% | 25.5% | 28.5% | 69.5% | 75.0% |

- **Julia-2 has the best average** (85.2%, Laya typed-decisions 83.4%, Laya multilingual 77.3%) and no weak task. It is not significantly
  different from Laya typed-decisions on refund or routing (exact McNemar p = 0.229 and 0.716). The price: 55 s for the two questions on the
  200 tickets where typed-decisions needs 30 s (16-core Ryzen 9 3950X), and 4.6 GB peak memory. On an AMD RX 9070 XT one question takes 6.5 s,
  or 2 s with `anofox_decide_batch_tokens = 16384`.
- **Julia-1.5 is not a drop-in replacement for Julia-1**: much better at yes/no questions, worse at choosing (it sends most tickets to
  "account"). Both stay in the catalog.

## December 2026 refresh: Perplexity, Nemotron 3.5, Liquid D1.3, Clef 2 and Gemini Decision 2 (17 Dec 2026)

The same 200 Bitext tickets (seed `20260930`) and the same two questions, scored through `tools/eval/run_eval.py`:

| Model | Provider | Refund accuracy [95% CI] | Balanced acc | Recall | Specificity | AUROC | Brier | ECE | Routing accuracy [95% CI] | Routing macro recall | Wall time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Perplexity Decider v1.3 (`:free`) | `openrouter` | 97.0% [94-99] | 97.4% | 98% | 96% | 0.999 | 0.017 | 0.044 | 92.0% [87-95] | 90.0% | 9 s |
| Perplexity Guardian 1 Decider | `openrouter` | 96.5% [93-98] | 97.5% | 100% | 95% | 0.999 | 0.020 | 0.044 | 87.5% [82-91] | 88.2% | 11 s |
| TypeSafe Jev (`jev-1.14.0`) | `typesafe` | 95.5% [92-98] | 94.4% | 92% | 97% | 0.991 | 0.055 | 0.124 | 90.5% [86-94] | 89.9% | 4 s |
| NVIDIA Nemotron 3.5 Decision 8B | `openrouter` | 95.5% [92-98] | 95.8% | 97% | 95% | 0.991 | 0.037 | 0.038 | 85.0% [79-89] | 85.1% | 33 s |
| Liquid D1.3 Ultra | `liquid` | 94.5% [90-97] | 96.1% | 100% | 92% | 0.990 | 0.045 | 0.059 | 92.5% [88-95] | 91.8% | 6 s |
| Liquid D1.3 | `liquid` | 93.5% [89-96] | 93.9% | 95% | 93% | 0.988 | 0.049 | 0.074 | 92.0% [87-95] | 93.1% | 6 s |
| Cloudflare Clef 2 | `cloudflare` | 87.0% [82-91] | 86.0% | 83% | 89% | 0.944 | 0.105 | 0.116 | 81.5% [76-86] | 83.5% | 5 s |
| Google `gemini-decision-2` | `openrouter` | 82.0% [76-87] | 86.7% | 98% | 75% | 0.961 | 0.121 | 0.199 | 91.0% [86-94] | 89.1% | 5 s |

- **Perplexity Decider v1.3 (`perplexity/pplx-decider-v1.3:free`)** leads refund accuracy (97.0%, AUROC 0.999, Brier 0.017) and ties near the top on routing (92.0%) at $0/token. **Guardian 1 Decider** matches it on refund (96.5%, 100% recall) and adds strong safety/prompt-injection guardrails.
- **Liquid D1.3 Ultra** leads routing (92.5%) and finds every refund (100% recall, Brier 0.045); **D1.3** improves routing sharply over D1.2 (92.0% vs 85.0%).
- **NVIDIA Nemotron 3.5 Decision 8B** (open weights, OpenMDW v1.1) matches Jev on refund (95.5%) with the lowest ECE (0.038) of any model tested.
- **Cloudflare Clef 2** improves refund recall over Clef 1 (83% vs 63%, accuracy 87.0% vs 85.0%) in 5 s.
- **Google `gemini-decision-2`** (scored via OpenRouter because direct AI Studio hit its monthly spend cap) routes well (91.0%) and catches 98% of refunds, but over-predicts "yes" at 0.5 (specificity 75%) — fit Platt calibration before thresholding at 0.5.
- **Describing the options helps more than switching models** for routing with Laya multilingual (+25.5 points) and Julia-1.
- Laya multilingual's 55.5% on Rotten Tomatoes is a cut-off problem, not a ranking one (AUROC 0.902): calibrate it.
