# Moving Decide to datazoo-http

Status: done. Section 8 has the decisions, section 10 the measurements.

Decide has two HTTP clients of its own: one on httplib for models, one on raw OpenSSL for downloads. This document says what
depends on them, what replaces them, and what a user will notice.

**Why now.** A dropped TLS connection raised SIGPIPE and ended the DuckDB process. PR 96 guards against that in the old code. The
library sends on threads that block signals, so the move replaces the guards. The crash test of PR 96 (`scripts/broken_tls_test.py`)
stays.

**How facts are marked.** Nothing in this document was measured. Everything was read, in this repository (commit 93b560d), in
httplib 0.53.1 (bundled with DuckDB 2.0.1) and in `datazoo-http` (commit 30cbe9f). "Expected" marks a conclusion about behaviour
that a test still has to show. httplib 0.27 of DuckDB 1.5.6 was not read. Line numbers are those of 93b560d.

## 1. The parts afterwards

```text
 decide_* scalars   decide_table   decide_check/join/taxonomy/map/plot   decide_sql   decide_download   decide_accelerate
        |                |                        |                          |              |                  |
        +----------------+-----------+------------+--------------------------+              +--------+---------+
                                     |                                                               |
                       decide_remote.cpp                                             decide_catalog.cpp, decide_accelerate.cpp
        profiles, JSON, key resolution, error texts                         redirect rules, .part, size, sha256, install
                                     |                                                               |
                                     +-------------------  decide_http.cpp  ------------------------+
                                       Post(), Fetch(), proxy environment, access check, limits, log
                                                              |
                                  datazoo::http (Exchange, Governor, ConnectionPool, HttplibTransport)
```

`src/decide_http.cpp/.hpp` is the only new file and has no socket, timer or loop of its own over attempts. It holds, once per
process and renewed in a forked child: transports with their pools (one for each pair of time-out and proxy, a small number, dropped
after 5 minutes so that a changed trust store is noticed) and the governors.

| Today (`src/decide_remote.cpp`) | Afterwards |
|---|---|
| `DecideMakeHttplibTransport` (2231), `DecideConnections` | deleted: `HttplibTransport` and `ConnectionPool` |
| `DecideRawGet`, `RawConnect`, `RawWait` (2307-2720), `DecideHttpGet` (2721) | deleted: `Fetch()`; the library sends a target byte for byte |
| `HoldSigpipe`, `NoSigpipe`, `CloseConnection` (2122-2195) | deleted: signals are blocked on the library's threads |
| `DecideInflightGate`, `DecideSharedGate` (2062-2120) | deleted: `Governor` |
| the retry loop in `DecideRemoteEvaluateWithTransport` (2909) | deleted: `Exchange` with a `judge` and a `give_up` of ours |
| `DecideParseProxy`, `DecideProxyBypass`, `ApplyProxyEnv` (1113-1215) | reading the environment stays, the rest goes to the library's proxy configuration |
| `DecideHttpPost` (fake transport of the tests) | a fake `http::Transport`, so that the tests also cover the real repeat rules |
| profiles, builders, parsers, `DecideResolveConfig`, `DecideFormat*Error` | stay |

**Build.** `add_subdirectory(duckdb-compat)` before the library (it wants the target `duckdb_compat`; today only the include path
is used), `DATAZOO_HTTP_TRANSPORT=ON`, `DATAZOO_OAUTH2_OLD_CLIENT=OFF`, zlib in `vcpkg.json`. Linux links with
`--allow-multiple-definition`, which would merge two different httplib copies without a word: `nm` on the finished extension has to
show that the library's httplib has a namespace of its own next to the one of the telemetry.

## 2. Every place that sends a request

No place gets a token: all logins are static keys.

| Place | Request | Today | Afterwards |
|---|---|---|---|
| scalars (`decide_scalars.cpp` 215, 223), `decide_check` 903, `decide_join` 1079, `decide_taxonomy` 634, `decide_map` 613, `decide_plot` 663, `decide_inline_compile` 1404 | POST per distinct row, through `DecideEvaluateBatch` and `DecideRemoteRunJobs` | up to 64 threads per chunk, shared gate | `Post()`; the same workers per chunk, governor |
| `decide_table` 718, 809 (lateral); `decide_sql_engine` 2494, 2631, 2842, 3531, 3665, 3921 | POST, one after another, through `DecideRemoteEvaluate` | **no gate** | `Post()`, governor |
| `decide_download` (`decide_catalog.cpp` 425-620) | GET, up to 2.2 GB per model, `Range`, redirects | `DecideHttpGet` | `Fetch()` |
| `decide_download_runtime`, `decide_accelerate` (`decide_accelerate.cpp` 107-190) | GET of a plugin and its `.sha256`, redirects | `DecideHttpGet` | `Fetch()` |
| telemetry (`posthog-telemetry/src/telemetry.cpp` 331) | POST on a background thread | own httplib client, separate repository | not part of this move, see section 8 |

`decide_query`, `decide_compile_query`, `decide_plot_query` and `decide_map` ask the model **while they are bound**
(`decide_sql.cpp` 476 and 554, `decide_plot.cpp` 932, `decide_map.cpp` 885). `EXPLAIN`, `PREPARE` and `DESCRIBE` of such a query
are therefore billed. The generated SQL is the plan, so this cannot be avoided by the move; it has to be documented.

## 3. What the code relies on today, and afterwards

| Subject | Today | Afterwards |
|---|---|---|
| Redirects, POST | never followed; a 3xx is an HTTP error | the same, pinned |
| Redirects, downloads | up to 6, by the product. Token only on the origin it is for, over https or loopback; once dropped it stays dropped. Plugins: https and GitHub hosts only | the same rules, in the product. The token goes through an `Authenticator` bound to one origin, so the library enforces it a second time |
| API key | `Authorization`, `x-goog-api-key` or `api-key` header | Bearer through an `Authenticator`; the other two as headers of the request |
| Proxy | `HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY`; `NO_PROXY` exact, `*` or leading dot; no login; an address without `http://` is ignored | the same variables; login works; `NO_PROXY` also matches subdomains and CIDR; loopback never through a proxy |
| Repeats | see section 4 | see section 4 |
| Time-out | `anofox_decide_timeout_ms` per wait on the line, for connecting, reading and writing | the same meaning, exact below 1 s; needs one transport per value |
| Compression | an uncompressed answer is assumed | gzip for answers; `identity` for downloads, whose size and sha256 are those of the file |
| Body over 1 KB | httplib 0.53.1 sends `Expect: 100-continue` and holds the body back for up to 1 s if the server does not react | not sent. Expected: up to 1 s less per request with such servers |
| Answer size | 100 MB (httplib) | 100 MB, set explicitly: the library's default is 64 MiB |
| Size of a download | unlimited, compared with the catalog afterwards | the catalog's size as the limit. **Without setting it, every large model would fail at 64 MiB** |
| Connections | kept per worker and chunk | kept per process: fewer TLS handshakes for a long query |
| Threads | up to 63 extra per chunk | the same, plus one of the library's per request in flight; to be measured |
| Fork | nothing | pool and governors are renewed in the child |
| Ctrl-C | not noticed while requests run | ends requests, pauses and waits for a turn |
| `enable_external_access` | checked for downloads only | checked before every request |
| Log | none | DuckDB's HTTP log, without headers and query values |
| Redaction | the raw key is removed from answers and errors | also its percent-, JSON- and base64-encoded forms |
| TLS | httplib with the system's trust store | the library with the system's trust store; `SSL_CERT_FILE` keeps working (the crash test depends on it) |
| URL encoding | httplib encodes a model's `path` again; signed URLs go through the raw client | sent as given. A `path` with a space would be refused: encode it when the model is registered, and pin that |

## 4. Cost: what is sent more than once

Today a request is sent up to `1 + max_retries` times (4 by default, 11 at most) for **every** failure: an answer 429 or 5xx, a
connection that was never made, an answer that was cut off, and a time-out. Below that loop, a failure on a kept connection is sent
again at once (2284-2289), and `Read` includes a time-out. httplib repeats a request once more if the TLS connection closes while
it is being sent. `decide_stats()` counts only the outer loop. A model that needs longer than the time-out can thus be paid five
times for one row, with an error at the end.

Proposed:

| What happened | May the provider have billed it? | Repeats |
|---|---|---|
| never connected, or refused with 429, 503, 529 | no | up to `max_retries` |
| answered 500, 502, 504 | unlikely | up to `max_retries`, as today |
| sent, then the connection broke or the answer was cut off | **yes** | at most one |
| sent, then no answer within the time-out | **yes**, and the next one will probably be as slow | none; the error names `anofox_decide_timeout_ms` |
| a kept connection that turns out to be closed, without an answer, within 1 s | hardly | one at once, by the library; counted |
| 200 with an answer that cannot be parsed | yes | none, as today |

Not repeating at all would be the other extreme: one lost connection in a query over 100 000 rows would lose every answer already
paid. That is why one repeat stays.

In the library this is `Repeat::SAFE` (kept connections, stops at once on Ctrl-C) with a `judge` (429, 503, 529: `REFUSED` and
throttled; 500, 502, 504: `FAILED`) and a `give_up` for the attempts that were sent and not answered. `NOT_PROCESSED_ONLY` would fit
the meaning but opens a new TLS connection for every row. `observe` counts every attempt, so `http_requests` becomes true, and a new
counter says how many of them may have been billed twice.

## 5. Limits and memory

**Limits.** One governor per host, port and key (a hash of it). All paths use it. Each chunk announces `max_concurrency` while it
runs. Differences to today: a 429 pauses **all** requests of that key instead of only the one that got it; the reduced limit is
remembered after the chunk and grows back; dates in `Retry-After` are understood. `Retry-After` is still cut to 30 s. In the library
the largest announced limit wins, today the smallest; see section 7.

**Memory.** A chunk of 2048 rows holds each text about three times (row, key for de-duplication, request), for every DuckDB
thread. Request bodies exist only while they are sent. The library adds nothing per waiting row. This stays; it is to be measured
with long texts, and the key can become a hash if it matters.

**De-duplication.** The key contains the question's id (`decide_provider.cpp` 796). `decide_join` 1069 and `decide_taxonomy` 623
put the position of the row into that id, and so does `decide_check` 891. Identical rows of a chunk are therefore not recognised
there and are paid each time. Not a matter of transport, but cheap to fix: compare without the id and give the answers their ids
back.

## 6. Known bugs, and what a user will notice

### The fifteen known bugs of the family

| # | Bug | Here |
|---|---|---|
| 1 | bind data of CREATE INDEX | not applicable: no attached catalog |
| 2 | a context kept longer than its query | not found; to be watched, because the canceller needs the context and must not enter the process-wide parts |
| 3 | clean-up requests that are cancelled | not applicable: there are none |
| 4 | operations that end half way | in cost only: when one request fails, the paid answers of the statement are lost (`decide_provider.cpp` 929-933). Downloads and plugin installation are sound |
| 5 | sent twice | **there**: section 4 |
| 6 | 64 MiB limit | not there today; a trap of the move: section 3 |
| 7 | limits per login | right in principle, **bypassed** by `DecideRemoteEvaluate` (3095) and forgotten after each chunk (2103) |
| 8 | an interrupted write does not say what arrived | in cost only: nothing says how many requests were sent |
| 9 | secrets in errors, logs, redirects | redirects are sound; a **proxy password** can appear in an error (2438) |
| 10 | a refused key stays in use | not applicable: resolved again for every chunk |
| 11 | pauses without `Retry-After`, or with a date | **there** (3018-3029) |
| 12 | clean-up waits for the governor | not applicable |
| 13 | early answer to a large upload is lost | there through httplib, not tested here |
| 14 | a mutex held during a request | **there**: `download_lock` (`decide_catalog.cpp` 187, 628) for a whole download |
| 15 | encoded twice | not there: worked around by the raw client |

### Bugs that end

| Bug | Where | How sure |
|---|---|---|
| A time-out or lost answer is paid up to five times | 2284-2289, 2978-3030 | high |
| Ctrl-C does not stop model requests: the rest of the chunk, up to 2048 rows, is still sent and paid. Downloads cannot be stopped either | 3112-3155 | high |
| `decide_table` in a lateral join and `decide_sql` ignore `max_concurrency` and go on after a 429 of a neighbour | 3095-3101 | high |
| The reduced limit after a 429 is forgotten with the next chunk of a query on one thread | 2103-2117 | high |
| `enable_external_access = false` does not stop model requests | 3067 | high |
| The user and password of a proxy address appear in "cannot connect to the proxy ..." | 2438 | high |
| `http://[::1]` and `http://127.0.0.2` are allowed as local, but go through `HTTP_PROXY` with text and key in clear text | 1114 | high for the check, the way through httplib is expected |
| A proxy without `http://`, or a SOCKS proxy, is ignored: the request goes directly, past the proxy | 1141, 1197 | high |
| `select` with a descriptor over 1023 writes outside its set | 2371 | high; needs a process with many open files |
| A time-out below 1000 ms is at least 1 s; above 2^31 ms it overflows | 2241, 1385 | high |
| One download blocks `decide_download` of every other connection of the process | `decide_catalog.cpp` 628 | high |
| With `ALL_PROXY` only, a plain-http download is requested in the wrong form | 2550 | medium |
| A 200 that cannot be parsed is billed, but missing in `decide_stats()` | 2991-3002 | high |

### Different on purpose

- **Breaking:** `enable_external_access = false` blocks every model request, also to a server on this machine.
- A time-out is not repeated: the error comes after one time-out instead of four.
- Queries with `decide_table` may be slower, because they now respect the limit; they fail less with 429.
- Behind a proxy that was ignored so far, requests now use it.
- `http_requests` and `http_retries` can be higher, because they are now complete.
- The `User-Agent` names the extension instead of httplib.

### Stays, and is pinned by tests before the move

The error texts and their fixes; the source of the key and its precedence; the order of errors (first failing row); no repeat for a
refused connection to this machine or for other 4xx; no redirect for a POST; plain http only to this machine; exactly one
`Content-Type`; `.part` and resume, 206 with a wrong range, 416, the way from mirror to upstream (connection errors and 404, never
TLS errors or a wrong sha256); 6 redirects; a Gemini refusal as an answer. The library's failures are mapped to today's kinds: `RESOLVE` and `CONNECT` to
`connection` or `timeout`, `TLS` to `tls`, `SEND` and `RECEIVE` to `read`.

## 7. Library changes

1. **Status and headers before the first byte of a sink.** `Request::sink` gets only bytes. A download has to know 200 or 206 and
   the `Content-Range` first, to replace the file or to append. Needed. Without it: resume only through a buffered first block.
2. **`Attempt` says that it ended by a time-out.** A slow answer is `RECEIVE` like a broken one; only the English text differs
   ("no data from ... in time"). Needed for section 4. Until then `took` against the time-out is an approximation.
3. **A governor whose smallest announced limit wins**, as an option of `Governors`. Otherwise `max_concurrency = 1` in one query
   does not hold while another query of the same key announces 8.
4. Optional: time-outs per request instead of per transport. Otherwise one transport and pool per value of the setting.

## 8. Decisions

1. **Repeats that may be paid twice.** A time-out is not repeated, an answer that was lost on the way at most once. 429, 503 and 529,
   500, 502 and 504, and "never connected" are repeated up to `max_retries` (section 4).
2. **`enable_external_access = false` blocks servers on this machine too.** An exception for loopback would open every local service
   to a restricted session.
3. **Telemetry is not part of this move.** It has its own httplib client on a thread that does not block signals, so by reading it can
   still end the process, and it ignores `enable_external_access`. Both belong in its own repository. Until then the crash is not
   fully gone; users can switch telemetry off.
4. **A proxy address that cannot be used** (SOCKS) is an error that names the variable without its value. An address without a scheme
   is taken as http, as curl does.
5. **`anofox_decide_timeout_ms` stays a limit per wait**; the documentation is corrected. A limit for the whole request would break
   long answers that arrive steadily.
6. **Keeping paid answers when a statement fails** is a separate feature for later (a cache the user switches on).
7. **De-duplication in join, check and taxonomy** (section 5) is fixed in a commit of its own after the move. **Billed `EXPLAIN`**
   (section 2) is documented.

## 9. Order of work

Sizes are lines of code and tests, estimated.

| # | Package | Size |
|---|---|---|
| 1 | Library changes 1-3, with tests, in the library's repository | 250 |
| 2 | Pin today's behaviour: what stays (section 6), on both DuckDB lines | 400 |
| 3 | Submodule and build, `nm` check, no use yet | 80 |
| 4 | `decide_http` and the POST path; repeats, statistics, fake transport in the tests | 700 |
| 5 | Governor, Ctrl-C and access check on all paths, `decide_table` and `decide_sql` included | 400 |
| 6 | Downloads: `Fetch()`, resume, tokens, a lock per model that Ctrl-C can leave | 450 |
| 7 | Delete the old clients and guards | -900 |
| 8 | Proof: both lines, sanitizers, crash test, time and memory against the old build | 200 |
| 9 | Documentation and changelog, breaking change first | 100 |

Every bug of section 6 gets a red test first. Packages 4 to 6 each leave the suite green; only after 7 is there one client.

**To measure, old against new:** 2048 rows with 8 and 64 at a time over TLS on loopback; texts of 1 KB and 1 MB; peak memory with
8 DuckDB threads; a 2 GB download; requests per second with the extra thread.

**Risks.** Two copies of httplib in one binary (package 3). The pool shared by all threads instead of one per worker. Handing the
context to worker threads: it may only be asked whether the query was interrupted. DuckDB 1.5.6 has an older httplib, which the
tests' servers use. Windows and macOS are only seen in CI.

**Tests against real services**, to be run by the maintainers with their logins: TypeSafe, Liquid, Cloudflare, OpenAI, Gemini,
Microsoft and OpenRouter (`test/sql/*_live*.test`), a public and a gated Hugging Face download, a plugin from the GitHub release, a
proxy with a login. Most telling: a real 429, and whether a provider bills a request that the client gave up.

**Asynchronous requests on DuckDB 2.0**, a later step: a scalar function cannot give its thread back while it waits, so the
`decide_*` scalars gain nothing. `decide_table`, `decide_check`, `decide_join` and `decide_taxonomy` are table functions and could
wait without holding a thread; `Exchange::Advance` is made for that.

## 10. Measured, old against new

DuckDB 2.0.1, a TLS server on the same machine, nothing else building, medians of ten runs. Old is the build before the first package.

| | Old | New |
|---|---|---|
| 2048 texts of 1 KB, 8 at a time, answered after 5 ms | 1.57 s | 1.58 s |
| the same, 64 at a time | 0.33 s | 0.31 s |
| the same, one after another, answered at once | 0.39 s | 0.53 s |
| 256 texts of 1 MB, 8 at a time | 1.78 s, 934 MB | 0.77 s, 880 MB |
| 512 texts of 1 MB, 8 DuckDB threads, 64 at a time | 1.06 s, 2542 MB, 478 connections | 0.78 s, 2503 MB, 70 connections |
| download of 842 MB | 1.83 s, 140 MB | 1.85 s, 144 MB |

So a request costs about 70 microseconds more. Models take many milliseconds.

How many requests the server saw, one run each:

| | Old | New |
|---|---|---|
| Ctrl-C after 96 of 2048 rows | 2048 requests, 25 s until the end | 96 requests, 0.03 s |
| 8192 rows from 8 threads, a server that answers 429 above 4 at a time, default settings | failed after 1232 answers, 1972 times 429 | all answered, 24 times 429, 26 s |
| the same with `max_retries = 10` | 10336 requests, 2144 times 429, 12 s | 8248 requests, 56 times 429, 30 s |

The new limit recovers slowly after a 429 without `Retry-After`: this is the library's rule for all products. It takes longer than
storming the server, but does not fail.
