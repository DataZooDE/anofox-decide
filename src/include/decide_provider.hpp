#pragma once

#include "decide_calibration.hpp"
#include "decide_remote.hpp"
#include "duckdb/storage/object_cache.hpp"
#include "duckdb/common/mutex.hpp"
#include "duckdb/common/map.hpp"

#include <functional>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;
class Value;

namespace anofox {

// Provider contract (spike result: TypeSafe POST /v1/systemone for remote,
// HuggingFace open decision models for local — same scoring interface).
//
// The stub stage implements exactly one deterministic model ("stub") so the
// SQL surface, NULL/error contract, and E2E harness go green before any
// network or ONNX weight is involved.
struct DecideResult {
	double probability = 0.5;
	std::string model = "stub";
	std::string provider = "stub";
	std::string mode = "test";
	std::string semantics = "uncalibrated-stub";
};

struct DecideModelEntry {
	string id;
	string provider;
	string mode;
	// Local NLI only: graph + tokenizer paths (empty otherwise).
	string graph_path;
	string tokenizer_path;
	// Local model profile: "julia-1" (default), "laya", or "julia-2" (catalog only). Selects option
	// rendering, sequence limits and calibration (see decide_local_nli.cpp).
	string profile = "julia-1";
	// laya profile only: rl_agent_config.json (limits + temperatures).
	string config_path;
	// Catalog models (decide_download): the weight-free graph embedded in the extension, its tensor map and the
	// downloaded safetensors file. graph_path is empty for these. catalog_id is set for every catalog model,
	// including the ones listed by decide_models() that are not registered yet.
	string bundled_graph;
	string bundled_map;
	string weights_path;
	string catalog_id;
	double temperature[3] = {1.0, 1.0, 1.0}; // catalog models of the julia-1 profile: choice, score, yes/no
	int64_t max_tokens = 0; // catalog models: the checkpoint's own limit, whatever anofox_decide_max_length says (0: none)
	// Remote providers only (empty = the provider profile's default; see
	// DecideRemoteProfile): scheme://host[:port], API path, the model name on
	// the wire (the registered id when empty), and an explicit env var to
	// read this model's key from.
	string endpoint;
	string path;
	string wire_model;
	string key_env;
	string criteria; // "" follow the provider, "null" or "name": how choice options are described on the wire
	// Platt scaling applied to this model's yes/no probabilities (see decide_calibration.hpp);
	// `set` is false when the model is uncalibrated.
	DecidePlatt calibration;
	string account_id; // cloudflare only: the Workers AI account id ("" = the CLOUDFLARE_ACCOUNT_ID env var)
	// openai only: how the state is sent ("" = auto) and the prompt_cache_key (unset = the model id).
	string input_mode;
	string prompt_cache_key;
	bool prompt_cache_key_set = false;
	// Most options one choice question may carry, when the server takes fewer (or more) than its provider's
	// default (0: the default, see DecideMaxOptions).
	idx_t max_options = 0;
	// Monotonic per-registry revision assigned on every registration so a query can pin one exact
	// entry across chunks/batches and never silently mix revisions if the id is re-registered.
	uint64_t revision = 0;
};

// Per-model remote options from decide_register_model's options MAP
// (keys: endpoint, path, model, key_env, criteria, calibration, account_id, input, prompt_cache_key, max_options).
struct DecideRegisterOptions {
	string endpoint;
	string path;
	string wire_model;
	string key_env;
	string criteria;
	string calibration; // "platt:a,b" (any provider) or ""
	string account_id;
	string input_mode;       // openai only: auto, text or json
	string prompt_cache_key; // openai only; set with an empty value to send none
	bool prompt_cache_key_set = false;
	string max_options; // a whole number from 2 to 255, or "" for the provider's own limit
};

// DB-instance-level model registry (tabfm TabFMState pattern): lives in
// DuckDB's ObjectCache under one key, so every connection on the instance
// shares it. The builtin "stub" entry is ensured on first access, which keeps
// decide_models() non-empty straight after LOAD.
class DecideRegistry : public ObjectCacheEntry {
public:
	static constexpr const char *OBJECT_CACHE_KEY = "anofox_decide_registry";

	static string ObjectType() {
		return OBJECT_CACHE_KEY;
	}
	string GetObjectType() override {
		return ObjectType();
	}
	//! Not evictable by the LRU: model registrations are user-controlled,
	//! never dropped behind the user's back (tabfm TabFMState pattern).
	optional_idx GetEstimatedCacheMemory() const override {
		return optional_idx();
	}

	static shared_ptr<DecideRegistry> Get(ClientContext &context);

	//! Register a new model id. Throws on empty ids, unsupported providers,
	//! and duplicates — every message names the fixing call. Local models
	//! take a graph path (+ optional tokenizer path, defaulting to
	//! <graph_dir>/tokenizer/tokenizer.json); both files are opened through
	//! DuckDB's filesystem here (fail fast on missing/forbidden paths, F4).
	//! `profile` (local only) picks the model family: "julia-1" or "laya"
	//! (which also needs <graph_dir>/rl_agent_config.json).
	//! Remote providers (typesafe, liquid, systemone) take per-model options
	//! instead: endpoint / path / wire model / key env var.
	void RegisterModel(ClientContext &context, const string &id, const string &provider,
	                   const string &graph_path = "", const string &tokenizer_path = "",
	                   const string &profile = "", const DecideRegisterOptions &options = DecideRegisterOptions());
	//! Register a downloaded catalog model (see decide_catalog.hpp); a no-op when the id is already registered.
	void RegisterCatalogModel(const DecideModelEntry &entry);
	//! Ordered snapshot for decide_models().
	vector<DecideModelEntry> List();
	//! Validated lookup. Throws the unknown-model error (prefer DecideResolveModel, which
	//! names the calling function and where the id came from).
	DecideModelEntry Lookup(const string &id);
	//! Non-throwing lookup.
	bool TryLookup(const string &id, DecideModelEntry &out);
	//! Remove a registered model; false when the id is not registered. The built-in stub stays.
	bool Unregister(const string &id);
	//! Registered ids in registry order (for messages).
	vector<string> Ids();

private:
	void EnsureBuiltin();

	mutex lock;
	map<string, DecideModelEntry> models;
	uint64_t next_revision = 1;
};

// Deterministic placeholder score used only until the remote/local-NLI
// providers land (plan steps 4-5). Returns 0.5 for every non-NULL input.
DecideResult DecideStubScore(const std::string &state, const std::string &question,
                             const std::string &model);

// Shared evaluation helpers (F6: single home for provider dispatch, default
// model, per-call limit, and the provider whitelist — previously duplicated
// across decide_scalars.cpp and decide_table.cpp).
// The anofox_decide_model setting, or "" when it is unset. There is deliberately no fallback to
// the built-in stub: a silent 0.5 from a test model must never pass for a real answer.
string DecideDefaultModel(ClientContext &context);
// Readiness of one registered model, shared by decide_models() and decide_doctor() so they cannot
// disagree: ready=false carries what is wrong in `detail` and the exact next step in `fix`.
struct DecideModelStatus {
	bool ready = false;
	string detail;
	string fix;
};
DecideModelStatus DecideDescribeModel(ClientContext &context, const DecideModelEntry &entry);
// Endpoint a remote model would call ("https://api.liquid.ai/decisions/v1/systemone"), from the
// model's own options and its provider profile (not the legacy session setting); "" for non-remote.
string DecideRemoteEndpointOf(const DecideModelEntry &entry);
// Where a remote model's API key comes from (DecideRemoteConfig::key_source, "none needed" for a keyless server);
// "" when none is found or the model is not remote. Never the key.
string DecideRemoteKeySource(ClientContext &context, const DecideModelEntry &entry);

// Resolve a model id for `function`. An empty id from the setting raises the "no model selected"
// guidance (how to choose and register one); an unregistered id raises an error that names the
// source (the model argument or the setting), lists the registered ids and suggests a close match.
// When `local_only` is true, remote/hosted providers are rejected atomically against the exact
// resolved entry before any provider setup or network activity.
DecideModelEntry DecideResolveModel(ClientContext &context, const string &function, const string &model,
                                    bool from_setting, bool local_only = false);
// Rejects remote/hosted entries when local_only := true is requested (enforced at resolution and
// again as defense-in-depth before dispatch).
void RequireLocalOnlyModel(const DecideModelEntry &entry, const char *function);
// Validated per-call question limit: anofox_decide_max_questions, default 100.
idx_t DecideMaxQuestions(ClientContext &context);
// One request of a chunk of rows: a model, a text and the questions to ask about it.
struct DecideBatchRequest {
	DecideModelEntry entry;
	string state;
	vector<DecideQuestion> questions;
	bool local_only = false;
};
// Evaluates the requests of one chunk of rows and returns one answer list per request, in input order.
// Identical requests (same model, text and questions) are sent once and shared. Remote requests run
// concurrently (anofox_decide_max_concurrency, connections reused, backing off on a 429); local and
// stub requests run one after another (local requests of one model are scored together when
// anofox_decide_batch_tokens > 0, see DecideLocalScoreMany). If a request fails, the error of the first failing request in
// input order is thrown, and requests after it are not started. `describe` names request i for that error (e.g. "row
// 'E5'"): question ids carry no row, so that identical rows share one request.
vector<vector<DecideAnswer>> DecideEvaluateBatch(ClientContext &context, const vector<DecideBatchRequest> &requests,
                                                 const char *function,
                                                 const std::function<string(idx_t)> &describe = nullptr);

// Most options one choice question may carry for this model (at least 2).
idx_t DecideMaxOptions(const DecideModelEntry &entry);

//! One choice among any number of options, whatever the model's option limit.
struct DecideTournament {
	DecideModelEntry entry;
	bool local_only = false;
	string question_id = "choice";
	string instruction;
	string state;
	vector<string> options;
	//! Most options per question; 0 for DecideMaxOptions(entry).
	idx_t max_options = 0;
	//! Options that each group sends to the next round (at most half of max_options, so that every round shrinks).
	//! More than one keeps the runners-up of a group in play for callers that use the whole distribution.
	idx_t advance = 1;
	//! The text for a group, when it lists the options on offer (default: `state`). `group` holds indices into `options`.
	std::function<string(const vector<idx_t> &group)> state_of;
	//! Adjusts the answer for a group before it is ranked (lexical and type priors). Not called for a refused answer.
	std::function<void(DecideAnswer &answer, const vector<idx_t> &group)> adjust;
};

struct DecideTournamentResult {
	//! The answer of the last round. Its probabilities are conditional on `finalists`.
	DecideAnswer answer;
	//! Indices of the options offered in the last round, in the order of `options`.
	vector<idx_t> finalists;
	//! The model declined to answer in some round.
	bool refused = false;
	//! An earlier round was refused or named an option that was not on offer: `answer` is that answer, and there is no
	//! final one.
	bool failed = false;
	//! Index of the chosen option; INVALID_INDEX when refused, failed, or the answer names an option not on offer.
	idx_t winner = DConstants::INVALID_INDEX;
	string choice;
	double confidence = 0.0;
	idx_t runner_up = DConstants::INVALID_INDEX;
	//! confidence minus the probability of the runner-up
	double margin = 0.0;
	unordered_map<string, double> probabilities;
};

//! Sizes of the groups that `n` options are split into: as few groups as `max_options` allows, sizes differing by at
//! most one. No group has a single option for n >= 2 and max_options >= 2.
vector<idx_t> DecideTournamentGroupSizes(idx_t n, idx_t max_options);
//! Runs every tournament until at most max_options options are left, without asking the final question. All groups of a
//! round, over all tournaments, go out in one DecideEvaluateBatch call. Sets answer, finalists, refused and failed.
vector<DecideTournamentResult> DecideShortlistOptions(ClientContext &context, const vector<DecideTournament> &tournaments,
                                                      const char *function,
                                                      const std::function<string(idx_t)> &describe = nullptr);
//! DecideShortlistOptions plus the final question of every tournament (again one batch). A tournament with a single
//! option is decided without a model call.
vector<DecideTournamentResult> DecideRunTournaments(ClientContext &context, const vector<DecideTournament> &tournaments,
                                                    const char *function,
                                                    const std::function<string(idx_t)> &describe = nullptr);
//! One tournament over `options`.
DecideTournamentResult DecideChooseTournament(ClientContext &context, const DecideModelEntry &entry, const string &state,
                                              const string &instruction, const vector<string> &options, bool local_only,
                                              const char *function, idx_t max_options = 0);
// Rejects entries with an unknown provider (names decide_models() as the fix).
void RequireKnownProvider(const DecideModelEntry &entry);
// One entry point for scoring questions against state: remote providers go over HTTP,
// local goes to the in-process engine or a GPU plugin, stub answers deterministically (0.5 binary, first
// option with a one-hot distribution and top-option probability 1.0).
vector<DecideAnswer> DecideEvaluate(ClientContext &context, const DecideModelEntry &entry, const string &state,
                                    const vector<DecideQuestion> &questions, const char *function = "decide",
                                    bool local_only = false);
// Explicit-threshold gate shared by decide_decision and the 3-arg
// decide_accuracy (Q2): NaN and out-of-[0,1] thresholds are actionable
// errors naming the calling function, never silent clamps.
double RequireThresholdDouble(double threshold, const char *func);
double RequireThresholdValue(const Value &threshold, const char *func);

// Local-model file access (F4): every graph/tokenizer byte travels through
// DuckDB's filesystem with the calling session's opener, so
// enable_external_access / allowed_paths / allowed_directories apply
// exactly as for read_csv. Check opens and closes (fail fast at
// registration); Read returns the whole file. Policy denials propagate as
// PermissionException; anything else becomes an actionable decide error.
// `role` is "graph", "tokenizer" or "laya config"; `hint` (optional) is appended to the guidance.
void DecideCheckLocalFile(ClientContext &context, const string &path, const char *role, const string &hint = "");
string DecideReadLocalFile(ClientContext &context, const string &path, const char *role);

} // namespace anofox
} // namespace duckdb
