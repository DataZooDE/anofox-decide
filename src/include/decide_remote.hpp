#pragma once

// DecideRemote — remote providers: System One (TypeSafe Jev, Liquid AI D1,
// Cloudflare Clef, any compatible server) and OpenAI Decisions (gpt-6-luna).
//
// Uses DuckDB's bundled libraries only: cpp-httplib (third_party/httplib,
// namespace duckdb_httplib_openssl) for HTTPS and yyjson
// (third_party/yyjson, namespace duckdb_yyjson) for request/response JSON.
// No vcpkg dependency. httplib and yyjson are included ONLY by
// decide_remote.cpp so their implementations compile exactly once.
//
// Security rules: the API key travels in the Authorization header alone, is
// never logged, and never appears in error messages or results. Error bodies
// are truncated to 200 chars and carry status codes, never secrets.

#include "decide_stats.hpp"
#include "duckdb/common/common.hpp"
#include "duckdb/common/types/value.hpp"

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {

class ClientContext;

namespace anofox {

// One evaluated question. kind is "noul" (kind "binary" in decide_many JSON
// maps to noul), "choice" or "score"; options only for choice (the answer
// options) and score (the ordered rubric levels, ascending: index 0 is the low
// end; 2..DECIDE_MAX_SCORE_LEVELS unique non-empty strings).
constexpr size_t DECIDE_MIN_SCORE_LEVELS = 2;
constexpr size_t DECIDE_MAX_SCORE_LEVELS = 10;
// Most options of one choice question on any remote wire format.
constexpr size_t DECIDE_REMOTE_MAX_OPTIONS = 255;

struct DecideQuestion {
	string id;
	string kind;
	string instruction;
	vector<string> options;
};

// One parsed answer. probability is P(yes) for noul and the top-option
// (or, for score, the top-level) probability; for score `expected` is the
// expected level index sum(i * p_i) and `distribution` is keyed by the level
// descriptions in rubric order. confidence is NaN when the service omits it.
struct DecideAnswer {
	string id;
	string kind;
	double probability = 0.0;
	string choice;
	vector<std::pair<string, double>> distribution;
	double confidence = std::numeric_limits<double>::quiet_NaN();
	double expected = std::numeric_limits<double>::quiet_NaN(); // score only
	string model;
	// The service declined to answer (OpenAI Decisions: an answer of type "refusal"): probability and
	// expected are NaN, choice and distribution empty; every SQL surface returns NULL for it.
	bool refused = false;
};

// The answer row shared by decide_table and decide_answers (question_id, kind, probability, choice,
// confidence, model, score, distribution); `fallback_model` fills `model` when the answer carries none.
// Kinds use the public names (binary, choice, score).
LogicalType DecideAnswerStructType();
Value DecideAnswerStructValue(const DecideAnswer &answer, const string &fallback_model);

// Validates a score rubric (2..10 unique non-empty levels); throws an
// actionable error naming `func_name` and the question id.
void DecideValidateScoreLevels(const string &func_name, const string &id, const vector<string> &levels);

// The request/answer format a provider speaks. SYSTEM_ONE: {"state", "questions": {id: ...}} with answers
// keyed by id. OPENAI_DECISIONS: {"input", "questions": [{name, ...}]} with an answers array, predicate /
// choice / score / refusal answers. GEMINI_DECISIONS: System One with "input" instead of "state", question ids
// q0..qn on the wire (Gemini only takes [A-Za-z0-9_-]{1,64}), the key in x-goog-api-key, and a safety block as a
// whole-request HTTP 400 that becomes a refusal of every question.
enum class DecideWire { SYSTEM_ONE, OPENAI_DECISIONS, GEMINI_DECISIONS };

// A remote provider profile: everything that differs between the remote
// services. Single source of truth for the provider whitelist, default
// endpoints, env-var keys and wire formats.
struct DecideRemoteProfile {
	const char *name;             // provider id used by decide_register_model
	const char *display;          // human name for error messages
	const char *default_endpoint; // scheme://host[:port]; "" = the model must set endpoint
	const char *path;             // API path
	const char *env_key;          // env var holding the key; "" = none
	bool requires_key;            // false: a keyless server (e.g. a local strands-decider); send no Authorization header
	bool criteria_names;          // true: send each choice option as its own description (servers that require
	                              // string criteria values instead of null)
	int default_concurrency;      // requests in flight per chunk when anofox_decide_max_concurrency is 0 (auto)
	int max_questions;            // the provider's own cap on questions per request; 0 = none known
	int max_options;              // most options one choice question may carry
	DecideWire wire;              // the request/answer format
};
// nullptr when `provider` is not a remote profile.
const DecideRemoteProfile *DecideFindRemoteProfile(const string &provider);
// Comma-separated remote provider ids, for error messages.
string DecideRemoteProviderList();
// The remote provider ids (typesafe, liquid, cloudflare, openai, gemini, microsoft, openrouter, systemone, strands).
vector<string> DecideRemoteProviderNames();

// An online service that takes a credential: every remote provider, plus Hugging Face for decide_download.
// Built from the provider profiles, so a new provider is listed (and covered by the credential tests) on its own.
struct DecideServiceInfo {
	string id;           // service id: the provider name, or "huggingface"
	string display;      // human name for messages
	string default_host; // the host the env var and an unscoped SERVICE secret belong to; "" = none (systemone)
	string env_key;      // env var read for the default host; "" = none
	bool requires_key = true; // false: keyless (strands), takes no SERVICE secret
	vector<string> secret_fields; // CREATE SECRET fields this service reads (API_KEY, ACCOUNT_ID)
};
vector<DecideServiceInfo> DecideServices();
// nullptr when `id` is not a service.
const DecideServiceInfo *DecideFindService(const string &id);
// Comma-separated, quoted ids of the services a SERVICE secret may name.
string DecideSecretServiceList();

// Where a key was found. source is "a stored secret (service gemini)", "a stored secret (scope 'host')", "env var
// X" or "the anofox_decide_api_key setting (deprecated)"; empty key = none found. account_id is the ACCOUNT_ID of
// the matching secret (Cloudflare only), "" otherwise.
struct DecideResolvedKey {
	string key;
	string source;
	string account_id;
	string secret_name; // the matching secret's name, "" when the key did not come from a secret
};
// The single key resolver for every online service. Precedence, the same for all of them:
//   1. a stored anofox_decide secret for `host`: a secret that names a SERVICE matches only that service (and only
//      its own hosts: the default host, or exactly the SCOPE it was given); a secret without SERVICE matches by
//      its SCOPE prefix (or every host when unscoped) for the remote providers, never for huggingface;
//   2. `key_env`, the env var the model names at registration (any host);
//   3. the service's own env var, only when `host` is the service's default host;
//   4. typesafe only: the legacy anofox_decide_api_key setting (deprecated).
// Never throws for a missing key: the caller decides (DecideNoKeyMessage).
DecideResolvedKey DecideResolveServiceKey(ClientContext &context, const string &service, const string &host,
                                          const string &key_env = "");
// The one "no API key" message: "<function>: no API key for <Service> at <host>. Fix: provide one: (1) CREATE
// SECRET (TYPE anofox_decide, SERVICE '<id>', API_KEY '<key>'); (2) export <ENV>=<key> before starting DuckDB".
string DecideNoKeyMessage(const string &function, const string &service, const string &host,
                          const string &key_env = "");
// The CREATE SECRET recipe for a service at a host (SCOPE added when the host is not the default one).
// `secret_name` (when replacing a known secret) is put into the recipe so the bad secret is replaced, not joined.
string DecideSecretRecipe(const string &service, const string &host, bool replace = false,
                          const string &secret_name = "");

// Per-model remote target (from decide_register_model); empty fields fall
// back to the profile, then (typesafe only) to the legacy session settings.
struct DecideRemoteTarget {
	string provider = "typesafe";
	string endpoint;   // scheme://host[:port]
	string path;
	string wire_model; // model name on the wire (the registered id if empty)
	string key_env;    // explicit env var to read the key from (any host)
	int criteria_names = -1; // -1 follow the profile, 0 send null descriptions, 1 send the option names
	string registered_id; // the id the model is registered under (for messages)
	string account_id;    // cloudflare only: the Workers AI account id (else env CLOUDFLARE_ACCOUNT_ID)
	// openai only: how the state is sent ("auto", "text", "json"; "" = auto) and the prompt_cache_key
	// (the registered id unless set; set to "" to send none).
	string input_mode;
	string prompt_cache_key;
	bool prompt_cache_key_set = false;
};

// Limits how many HTTP requests are in flight at once and backs off when the service rate limits.
// Shared by the workers of one chunk; Throttle() halves the limit (never below 1) after a 429.
class DecideInflightGate {
public:
	explicit DecideInflightGate(int limit);
	// Waits for a free slot and takes it (true). `cancel` is polled about every 50 ms while waiting: once it
	// returns true the wait ends without a slot (false), and Release() must not be called.
	bool Acquire(const std::function<bool()> &cancel = {});
	void Release();
	// A request was rate limited: allow fewer in flight from now on. Bursts of 429s that arrive
	// within the same second shrink the window only once.
	void Throttle();
	int Limit();
	// Another caller sharing this gate allows at most `cap` in flight: never raises the limit.
	void Cap(int cap);

private:
	std::mutex lock;
	std::condition_variable cv;
	int limit;
	int inflight = 0;
	std::chrono::steady_clock::time_point last_throttle;
	bool throttled = false;
};

// The gate shared by every request in flight to the same endpoint with the same key, across DuckDB threads,
// chunks and connections of this process, so anofox_decide_max_concurrency (and a 429's halving) bounds what
// the provider sees, not what one chunk sends. It lives while a caller holds it: the next query starts with
// the configured limit again. A caller asking for a lower limit lowers it for everyone sharing it.
std::shared_ptr<DecideInflightGate> DecideSharedGate(const string &host, int port, const string &api_key, int limit);

// Largest response body read from a service (after decompression); a real answer is a few KB.
constexpr size_t DECIDE_MAX_RESPONSE_BYTES = 8 * 1024 * 1024;

struct DecideRemoteConfig {
	string host = "api.typesafe.ai";
	int port = 443;
	bool ssl = true;
	string path = "/v1/systemone";
	string api_key;
	string model = "jev-latest";
	int timeout_ms = 30000;
	int max_retries = 3;
	// No retry starts once a request has spent this long on attempts and backoff (waiting for the in-flight gate
	// does not count), so it ends after at most this plus one timeout_ms. Raised to 2 x timeout_ms when that is
	// more, so a slow model still gets a retry.
	int retry_budget_ms = 120000;
	bool allow_remote = false;
	// Choice criteria style and whether to send the Authorization header.
	bool criteria_names = false;
	bool send_auth = true;
	// Where the key came from ("a stored secret", "the anofox_decide_api_key setting", "env var X"), for
	// diagnostics and error messages; empty when no key was needed.
	string key_source;
	// The name of the stored secret the key came from ("" otherwise), so a fix can replace that very secret.
	string key_secret_name;
	// Only for error messages: the SQL function the user called, the provider profile and the
	// registered model id.
	string function = "decide";
	string provider = "typesafe";
	string registered_id;
	string display = "TypeSafe";
	string env_key = "TYPESAFE_API_KEY";
	// Requests this model may have in flight at once (resolved from the setting and the profile).
	int max_concurrency = 1;
	// The provider's own cap on questions per request (0 = none known) and, for providers whose URL carries
	// one, the account id that was put into the path (for messages).
	int max_questions = 0;
	string account_id;
	// The wire format, and for OPENAI_DECISIONS the input mode and the prompt_cache_key ("" = none).
	DecideWire wire = DecideWire::SYSTEM_ONE;
	string input_mode = "auto";
	string prompt_cache_key;
	// Set by DecideRemoteRunJobs for the workers of one chunk; null = no limiting.
	std::shared_ptr<DecideInflightGate> gate;
};

// Transport-agnostic HTTP plumbing (injectable for hermetic tests).
using DecideHeaderList = vector<std::pair<string, string>>;
struct DecideHttpResponse {
	bool transport_ok = false;
	int status = -1;
	string body;
	string transport_error; // human-readable reason when transport_ok is false
	// Retry-After header (seconds) of an HTTP response, "" when absent.
	string retry_after;
	// Why the transport failed: "connection" (refused, or the host name did not resolve), "timeout",
	// "read" (dropped or timed out mid-request), "tls", "proxy", "invalid_endpoint", "too_large" (body over
	// DECIDE_MAX_RESPONSE_BYTES), "cancelled" (the caller's cancel predicate stopped it), "other".
	string error_kind;
};

// Text and class of an error: user_error=true is a problem the user can fix (InvalidInput), false is
// a transient or remote one (IO).
struct DecideErrorInfo {
	string message;
	bool user_error = false;
};

// Human-readable message out of an error body. Understands {"error":{"message","type"}},
// {"error":"..."}, {"detail":"..."}, {"detail":[{"loc","msg"}]} and {"message"}; returns "" when it
// recognises nothing (or the body is HTML). Never throws; capped at ~240 chars; a message that
// contains `api_key` is replaced by "<redacted>".
string DecideExtractServerMessage(const string &body, const string &api_key = "");
bool DecideBodyLooksLikeHtml(const string &body);
// Message for an HTTP error status, with the next step. attempts is how many requests were
// actually sent, elapsed_s the total wall time.
DecideErrorInfo DecideFormatHttpError(const DecideRemoteConfig &cfg, int status, const string &body, int attempts,
                                      double elapsed_s);
// Message for a transport failure (connection refused, timeout, TLS, ...).
DecideErrorInfo DecideFormatTransportError(const DecideRemoteConfig &cfg, const DecideHttpResponse &response,
                                           int attempts, double elapsed_s);
using DecideHttpPost =
    std::function<DecideHttpResponse(const string &, int, bool, const string &, const DecideHeaderList &,
                                     const string &, int)>;

// Pure JSON mapping (no I/O; fully unit-tested).
// criteria_names: send each choice option as its own description ({"billing":"billing"}) instead of
// null; needed by servers whose schema requires string values (strands-decider).
string DecideBuildRequestJson(const string &state, const string &model, const vector<DecideQuestion> &questions,
                              bool criteria_names = false);
// `function`, `service` ("Liquid AI at https://api.liquid.ai") and `model_id` only shape the error text.
vector<DecideAnswer> DecideParseResponseJson(const string &body, const vector<DecideQuestion> &questions,
                                             const string &function = "decide",
                                             const string &service = "the remote service",
                                             const string &model_id = "");
// OpenAI Decisions mapping (pure). input_mode "text" sends the state as the input string, "json" as an
// input_json part (the state must be a JSON object or array), "auto" picks json when the state is one.
// prompt_cache_key is sent when non-empty.
struct DecideOpenAIRequestOptions {
	string input_mode = "auto";
	string prompt_cache_key;
};
string DecideBuildOpenAIRequestJson(const string &state, const string &model, const vector<DecideQuestion> &questions,
                                    const DecideOpenAIRequestOptions &options = DecideOpenAIRequestOptions());
// Answers in question order; a refusal is an answer with refused = true.
vector<DecideAnswer> DecideParseOpenAIResponseJson(const string &body, const vector<DecideQuestion> &questions,
                                                   const string &function = "decide",
                                                   const string &service = "the remote service",
                                                   const string &model_id = "");
// Gemini Decisions mapping (pure). The request carries "input" (the state; it must not be empty) and question
// i under the wire id "q<i>"; choice criteria are null. The parser maps "q<i>" back to questions[i] (every message
// names the user's id) and checks that a score legend, when sent, names the requested levels in order.
string DecideBuildGeminiRequestJson(const string &state, const string &model, const vector<DecideQuestion> &questions,
                                    const string &function = "decide");
vector<DecideAnswer> DecideParseGeminiResponseJson(const string &body, const vector<DecideQuestion> &questions,
                                                   const string &function = "decide",
                                                   const string &service = "the remote service",
                                                   const string &model_id = "");
// The error.code of a Gemini safety block (safety, prohibited_content, blocklist, image_safety, content_blocked)
// in an HTTP 400 body; "" when the body is not one.
string DecideGeminiSafetyCode(int status, const string &body);
// The authentication header(s) of a request: x-goog-api-key for Gemini, else "Authorization: Bearer <key>";
// none when cfg.send_auth is false.
// Throws when the key contains a control character (a line break would start another header).
DecideHeaderList DecideAuthHeaders(const DecideRemoteConfig &cfg);
// True when `value` contains an ASCII control character (CR, LF, NUL, ...).
bool DecideHasControlChar(const string &value);
// decide_many batch JSON (also pure): parse the questions argument, render results.
// func_name attributes validation errors (default "decide_many"; the table
// surface passes "decide_table").
vector<DecideQuestion> DecideParseManyQuestions(const string &json_arg, idx_t max_questions,
                                               const string &func_name = "decide_many");
string DecideBuildManyResultJson(const string &model, const vector<DecideQuestion> &questions,
                                 const vector<DecideAnswer> &answers);

// Retry policy: 429/529 per the API docs plus transient 5xx.
bool DecideStatusRetryable(int status);

// Proxy helpers (pure; tested): parse http(s)://host[:port] proxy URLs and
// NO_PROXY bypass matching. Loopback targets are never proxied.
bool DecideProxyBypass(const string &no_proxy_list, const string &target_host);
bool DecideParseProxy(const string &proxy_url, string &host_out, int &port_out);

// Trusted-deployment endpoint hardening (pure; tested): the TYPESAFE_API_KEY
// env key attaches only to the default host (an explicit session key works
// anywhere), and cleartext http:// only talks to loopback hosts.
bool DecideHostTakesEnvKey(const string &host);
// Generalized: the profile's env key attaches only on the profile's own
// default host (a redirected endpoint can never collect an operator's key).
bool DecideProfileTakesEnvKey(const DecideRemoteProfile &profile, const string &host);
bool DecideHostIsLoopback(const string &host);
// True for a Cloudflare account id: 32 letters and digits.
bool DecideIsCloudflareAccountId(const string &id);
// The URL path a model would call: {model} and {account_id} are filled in where known (the account id from
// `account_id`, else the CLOUDFLARE_ACCOUNT_ID environment variable) and kept as placeholders otherwise.
string DecideDisplayPath(const string &path_template, const string &model, const string &account_id);
// Validate a per-model endpoint (scheme://host[:port], https or loopback http).
// Throws an actionable error; used at registration and at resolve time.
void DecideValidateEndpoint(const string &endpoint, const char *what);

// Config for one model's target. Key precedence is DecideResolveServiceKey's: a stored anofox_decide secret for
// the host (and service), then the target's explicit key_env, then the profile's env var (default host only),
// then (typesafe only, deprecated) the anofox_decide_api_key setting. Throws DecideNoKeyMessage when no key is
// found, naming the provider's env var, never the key itself. Does NOT enforce the
// allow_remote gate — DecideRemoteEvaluate does, so the gate error and the
// key error stay distinguishable.
DecideRemoteConfig DecideResolveConfig(ClientContext &context, const DecideRemoteTarget &target,
                                       const string &function = "decide");
// Only the key of a target (its endpoint host, then DecideResolveServiceKey): unaffected by other configuration
// problems (a missing Cloudflare account id, a bad path), so diagnostics never report those as a missing key.
DecideResolvedKey DecideResolveTargetKey(ClientContext &context, const DecideRemoteTarget &target);

// Full round trip over an explicit transport (tests inject fakes). `cancel` is polled before each attempt, while
// waiting for the gate and during backoff (at most 50 ms apart); once it returns true the call throws
// InterruptException. A request already in flight ends with its next body bytes or its timeout.
vector<DecideAnswer> DecideRemoteEvaluateWithTransport(const DecideRemoteConfig &cfg, const string &state,
                                                       const vector<DecideQuestion> &questions,
                                                       const DecideHttpPost &transport,
                                                       DecideEvalStats *stats_out = nullptr,
                                                       const std::function<bool()> &cancel = {});
// The same round trip with an already resolved config over the real httplib transport (used by tests
// that talk to a server on loopback).
vector<DecideAnswer> DecideRemoteEvaluateOverHttp(const DecideRemoteConfig &cfg, const string &state,
                                                  const vector<DecideQuestion> &questions);
// The part of a remote call that needs the ClientContext: DuckDB's enable_external_access (checked first, loopback
// included; throws PermissionException), the allow_remote gate, then config resolution (key, endpoint,
// concurrency). Everything after it is context-free, so it can run on worker threads.
DecideRemoteConfig DecideRemotePrepare(ClientContext &context, const DecideRemoteTarget &target,
                                       const string &function);

// One remote request of a chunk. state and questions are borrowed and must outlive the run.
struct DecideRemoteJob {
	DecideRemoteConfig cfg;
	const string *state = nullptr;
	const vector<DecideQuestion> *questions = nullptr;
	vector<DecideAnswer> answers;
	std::exception_ptr error;
	DecideEvalStats stats;
};
// Runs the jobs with at most min(max_concurrency of the jobs, jobs.size()) requests in flight, each
// worker reusing its connections. A job's failure is stored in `error` and stops jobs that have not
// started yet (they keep neither answers nor error). Jobs start in order, so when job k fails every
// job before k has been started: the lowest index with an error is the first failing row. Jobs after k that are
// waiting (gate or backoff) are abandoned, also without an error; jobs before k finish, because their error would
// come first.
// `is_interrupted` is called from the worker threads. When it stops a job, every worker stops and
// InterruptException is thrown; jobs that finished before keep their answers and stats.
// `transport_factory` is called once per worker, on that worker's thread (default: the httplib transport).
void DecideRemoteRunJobs(vector<DecideRemoteJob> &jobs, const std::function<bool()> &is_interrupted = {},
                         const std::function<DecideHttpPost()> &transport_factory = {});

// Full round trip over DuckDB's bundled httplib (production path).
vector<DecideAnswer> DecideRemoteEvaluate(ClientContext &context, const string &state,
                                          const vector<DecideQuestion> &questions,
                                          const DecideRemoteTarget &target, const string &function = "decide");

// One streaming GET of a (large) file; no redirects are followed (the caller does). `on_headers` sees the
// status and Content-Range of a 200/206 answer before any body byte and returns false to stop;
// `on_data` receives the body and returns false to stop (e.g. disk full). Other statuses (redirects,
// errors) come back in the result with transport_ok = true. range_from > 0 sends "Range: bytes=N-".
struct DecideGetResult {
	bool transport_ok = false;
	int status = -1;
	string location;      // Location header of a redirect
	string content_range; // Content-Range header of a 206
	string error;         // reason when transport_ok is false
	string error_kind;    // as DecideHttpResponse::error_kind, plus "refused" (on_headers/on_data said stop)
};
using DecideGetHeaders = std::function<bool(int status, const string &content_range)>;
using DecideGetData = std::function<bool(const char *data, size_t size)>;
// bearer_token, when not empty, is sent as "Authorization: Bearer <token>" on this one request (the caller decides
// per hop whether the host may see it).
DecideGetResult DecideHttpGet(const string &url, int64_t range_from, int timeout_ms, const DecideGetHeaders &on_headers,
                              const DecideGetData &on_data, const string &bearer_token = "");

} // namespace anofox
} // namespace duckdb
