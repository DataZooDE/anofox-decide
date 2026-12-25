#include "anofox_decide_banner.hpp"
#include "decide_guard.hpp"
#include "anofox_function_alias.hpp"
#include "decide_errors.hpp"
#include "decide_function_docs.hpp"
#include "decide_registration.hpp"
#include "telemetry.hpp"
#include "decide_provider.hpp"
#include "decide_remote.hpp"
#include "decide_local_nli.hpp"

#include "duckdb/function/scalar_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/transaction/transaction_context.hpp"
#include "duckdb_compat.hpp"

#include <cmath>
#include <exception>
#include <mutex>
#include <unordered_map>

namespace duckdb {
namespace anofox {

namespace {

// Per-query model pins: the first resolution of a model id within a query atomically enforces
// `local_only` against the exact registry entry and pins a snapshot (including its monotonic
// revision) for the remainder of that query across all chunks and threads. Concurrent
// unregister/re-register on another connection cannot silently switch models mid-query or route
// an in-flight local_only query to a hosted provider. Each new query (including a new EXECUTE of
// a prepared statement) gets a new query id and resolves fresh.
struct QueryModelPins {
	std::mutex lock;
	optional_idx query;
	std::unordered_map<string, DecideModelEntry> pinned;

	DecideModelEntry Resolve(ClientContext &context, const char *function, const string &model, bool from_setting,
	                         bool local_only) {
		const idx_t q = context.transaction.GetActiveQuery();
		std::lock_guard<std::mutex> guard(lock);
		if (!query.IsValid() || query.GetIndex() != q) {
			pinned.clear();
			query = q;
		}
		auto it = pinned.find(model);
		if (it != pinned.end()) {
			if (local_only) {
				RequireLocalOnlyModel(it->second, function);
			}
			return it->second;
		}
		auto entry = DecideResolveModel(context, function, model, from_setting, local_only);
		pinned.emplace(model, entry);
		return entry;
	}
};

struct DecideOptionalArgs {
	bool has_model = false;
	idx_t model_idx = 0;
	bool has_local_only = false;
	idx_t local_only_idx = 0;
};

DecideOptionalArgs ParseOptionalArgs(DataChunk &args, idx_t base_args) {
	DecideOptionalArgs opt;
	if (args.ColumnCount() == base_args + 1) {
		if (args.data[base_args].GetType().id() == LogicalTypeId::BOOLEAN) {
			opt.has_local_only = true;
			opt.local_only_idx = base_args;
		} else {
			opt.has_model = true;
			opt.model_idx = base_args;
		}
	} else if (args.ColumnCount() >= base_args + 2) {
		opt.has_model = true;
		opt.model_idx = base_args;
		opt.has_local_only = true;
		opt.local_only_idx = base_args + 1;
	}
	return opt;
}

bool RowLocalOnly(const char *function, DataChunk &args, const DecideOptionalArgs &opt, idx_t row) {
	if (!opt.has_local_only) {
		return false;
	}
	auto v = args.data[opt.local_only_idx].GetValue(row);
	if (v.IsNull()) {
		throw InvalidInputException(DecideMsg(
		    function, "local_only cannot be NULL",
		    "pass local_only := true to require a local model, or local_only := false (the default) to allow any "
		    "registered model"));
	}
	return BooleanValue::Get(v);
}

// Per-row effective model entry: explicit argument wins, otherwise the
// default. Validated against the instance registry and pinned for the current
// query, so unknown models fail with an actionable error, local_only := true
// is enforced atomically against the resolved entry, and concurrent re-registration
// cannot mix revisions between chunks. Only called for non-NULL rows.
struct DecideModelCache {
	QueryModelPins &pins;
	string last_model;
	bool last_local_only = false;
	DecideModelEntry last_entry;
	bool have = false;
};

DecideModelEntry RowEntry(ClientContext &context, const char *function, DecideModelCache &cache, DataChunk &args,
                          const DecideOptionalArgs &opt, idx_t row, const string &def, bool local_only) {
	string model = def;
	bool from_setting = true;
	if (opt.has_model) {
		auto model_v = args.data[opt.model_idx].GetValue(row);
		if (!model_v.IsNull()) {
			model = model_v.ToString();
			from_setting = false;
		}
	}
	if (cache.have && model == cache.last_model && (!local_only || cache.last_local_only)) {
		return cache.last_entry;
	}
	auto entry = cache.pins.Resolve(context, function, model, from_setting, local_only);
	cache.last_model = model;
	cache.last_local_only = local_only;
	cache.last_entry = entry;
	cache.have = true;
	return entry;
}

// An empty question gives the model nothing to decide on.
static void RequireQuestion(const char *function, const Value &question) {
	if (question.ToString().empty()) {
		throw InvalidInputException(DecideMsg(function, "the question is an empty string",
		                                      string("pass the statement or question to decide, e.g. ") + function +
		                                          "(state, 'A refund is requested.', model := '<id>')"));
	}
}

// A single binary question: P(question holds | state).
DecideQuestion BinaryQuestion(const string &question) {
	DecideQuestion q;
	q.id = "q";
	q.kind = "noul";
	q.instruction = question;
	return q;
}

// A scoring call whose arguments are all constants runs when the query runs, not while it is planned. DuckDB evaluates such a call during planning,
// unless the function is VOLATILE: EXPLAIN sent the text to the provider, the DuckDB 2.0 shell's agent mode (which plans a statement before it runs
// it) paid twice, and a prepared statement kept the first answer. Marking the functions VOLATILE is no way out, because DuckDB then scores a column
// again for every repetition of the call in the query. So:
//   - a call that is constant when it is bound is marked on its own (ScoringBind);
//   - a call that turns constant later (the optimizer replaced its column by a constant) refuses to run during planning, which makes the optimizer
//     leave it alone (ConstantCall);
//   - both reach every chunk of every thread at run time and share one answer, or one failure, per query (ConstantCallAnswer).
struct ConstantCallAnswer {
	std::mutex lock;
	optional_idx query;
	vector<DecideAnswer> answers;
	std::exception_ptr error;
};

struct ScoringCallData : public FunctionData {
	explicit ScoringCallData(bool constant_at_bind_p) : constant_at_bind(constant_at_bind_p) {
	}
	unique_ptr<FunctionData> Copy() const override {
		return make_uniq<ScoringCallData>(constant_at_bind); // not the answer: the optimizer may put another constant into each copy
	}
	bool Equals(const FunctionData &) const override {
		return true; // the arguments tell two calls apart
	}
	const bool constant_at_bind;
	mutable ConstantCallAnswer answer;
	mutable QueryModelPins pins;
};

//! A call's bind data: BindInfo() on DuckDB 2.x, the bind_info member before.
template <class EXPRESSION>
auto BindDataOf(const EXPRESSION &expr, int) -> decltype(expr.BindInfo().get()) {
	return expr.BindInfo().get();
}
template <class EXPRESSION>
auto BindDataOf(const EXPRESSION &expr, long) -> decltype(expr.bind_info.get()) {
	return expr.bind_info.get();
}

//! The shared answer of a call whose arguments are all constants, null for any other call. Throws when the optimizer tries to evaluate a call that only
//! turned constant during planning: it evaluates without an input chunk, and takes an error as "not now".
ConstantCallAnswer *ConstantCall(ExpressionState &state) {
	bool constant = true;
	ExpressionIterator::EnumerateChildren(state.expr, [&](const Expression &argument) { constant = constant && argument.IsFoldable(); });
	if (!constant) {
		return nullptr;
	}
	auto &data = BindDataOf(state.expr.Cast<BoundFunctionExpression>(), 0)->Cast<ScoringCallData>();
	if (!data.constant_at_bind && !state.root.executor->chunk) {
		throw InvalidInputException("anofox_decide: a scoring call does not run while the query is planned");
	}
	return &data.answer;
}

//! The answers to a chunk's requests. `constant` is set when they are all the same request, see ConstantCallAnswer.
vector<vector<DecideAnswer>> Evaluate(ClientContext &context, const char *function, const vector<DecideBatchRequest> &requests,
                                      ConstantCallAnswer *constant) {
	if (!constant || requests.empty()) {
		return DecideEvaluateBatch(context, requests, function);
	}
	const idx_t query = context.transaction.GetActiveQuery();
	std::lock_guard<std::mutex> guard(constant->lock);
	if (!constant->query.IsValid() || constant->query.GetIndex() != query) {
		constant->answers.clear();
		constant->error = nullptr;
		try {
			constant->answers = DecideEvaluateBatch(context, {requests[0]}, function)[0];
		} catch (...) {
			constant->error = std::current_exception();
		}
		constant->query = query;
	}
	if (constant->error) {
		std::rethrow_exception(constant->error);
	}
	return vector<vector<DecideAnswer>>(requests.size(), constant->answers);
}

// The three passes every scalar shares, so a chunk of rows is evaluated at once instead of row by row
// (identical rows sent once, remote requests concurrent; see DecideEvaluateBatch):
//   1. build(i, request) validates row i and fills its request, or sets the NULL result and returns false;
//   2. all requests of the chunk are evaluated together;
//   3. emit(i, request, answers) checks and writes the result of row i, in row order.
// Validation errors are raised in row order before any request is sent.
template <class BUILD, class EMIT>
void EvaluateRows(ExpressionState &state, const char *function, idx_t count, BUILD &&build, EMIT &&emit) {
	auto constant = ConstantCall(state);
	vector<DecideBatchRequest> requests;
	vector<idx_t> rows;
	for (idx_t i = 0; i < count; i++) {
		DecideBatchRequest request;
		if (build(i, request)) {
			requests.push_back(std::move(request));
			rows.push_back(i);
		}
	}
	auto answers = Evaluate(state.GetContext(), function, requests, constant);
	for (idx_t k = 0; k < rows.size(); k++) {
		emit(rows[k], requests[k], answers[k]);
	}
}

// Explicit threshold for decide_decision goes through the shared provider
// gate (Q2/F6): errors name this function.
double RequireDecisionThreshold(Value threshold_v) {
	return RequireThresholdValue(threshold_v, "decide_decision");
}

ScoringCallData &CallDataOf(ExpressionState &state) {
	return BindDataOf(state.expr.Cast<BoundFunctionExpression>(), 0)->Cast<ScoringCallData>();
}

// decide_probability(state, question[, model][, local_only]) -> DOUBLE.
void DecideProbabilityFun(DataChunk &args, ExpressionState &state, Vector &result) {
	ClientContext &context = state.GetContext();
	auto opt = ParseOptionalArgs(args, 2);
	string def = DecideDefaultModel(context);
	DecideModelCache cache{CallDataOf(state).pins};
	EvaluateRows(
	    state, "decide_probability", args.size(),
	    [&](idx_t i, DecideBatchRequest &request) {
		    auto state_v = args.data[0].GetValue(i);
		    auto question_v = args.data[1].GetValue(i);
		    if (state_v.IsNull() || question_v.IsNull()) {
			    result.SetValue(i, Value(LogicalType::DOUBLE));
			    return false;
		    }
		    RequireQuestion("decide_probability", question_v);
		    const bool local_only = RowLocalOnly("decide_probability", args, opt, i);
		    request.entry = RowEntry(context, "decide_probability", cache, args, opt, i, def, local_only);
		    request.local_only = local_only;
		    request.state = state_v.ToString();
		    request.questions = {BinaryQuestion(question_v.ToString())};
		    return true;
	    },
	    [&](idx_t i, const DecideBatchRequest &, const vector<DecideAnswer> &answers) {
		    // A refused answer (the service declined) is NULL, like a NULL input.
		    result.SetValue(i, answers[0].refused ? Value(LogicalType::DOUBLE) : Value::DOUBLE(answers[0].probability));
	    });
	result.SetVectorType(VectorType::FLAT_VECTOR);
}

// decide_score(state, question, levels[, model][, local_only]) -> DOUBLE: the expected level
// index (0-based) over an ordered rubric of 2..10 level descriptions, lowest
// first. NULL state/question/levels -> NULL; bad rubrics raise actionable errors.
void DecideScoreFun(DataChunk &args, ExpressionState &state, Vector &result) {
	ClientContext &context = state.GetContext();
	auto opt = ParseOptionalArgs(args, 3);
	string def = DecideDefaultModel(context);
	DecideModelCache cache{CallDataOf(state).pins};
	EvaluateRows(
	    state, "decide_score", args.size(),
	    [&](idx_t i, DecideBatchRequest &request) {
		    auto state_v = args.data[0].GetValue(i);
		    auto question_v = args.data[1].GetValue(i);
		    auto levels_v = args.data[2].GetValue(i);
		    if (state_v.IsNull() || question_v.IsNull() || levels_v.IsNull()) {
			    result.SetValue(i, Value(LogicalType::DOUBLE));
			    return false;
		    }
		    auto levels = ListValue::GetChildren(levels_v);
		    DecideQuestion q;
		    q.id = "q";
		    q.kind = "score";
		    q.instruction = question_v.ToString();
		    for (auto &level : levels) {
			    if (level.IsNull()) {
				    throw InvalidInputException(DecideMsg("decide_score", "the levels list contains NULL",
				                                          "give every level a description, lowest first, e.g. "
				                                          "['low','medium','high']"));
			    }
			    q.options.push_back(level.ToString());
		    }
		    DecideValidateScoreLevels("decide_score", q.id, q.options);
		    RequireQuestion("decide_score", question_v);
		    const bool local_only = RowLocalOnly("decide_score", args, opt, i);
		    request.entry = RowEntry(context, "decide_score", cache, args, opt, i, def, local_only);
		    request.local_only = local_only;
		    request.state = state_v.ToString();
		    request.questions = {std::move(q)};
		    return true;
	    },
	    [&](idx_t i, const DecideBatchRequest &request, const vector<DecideAnswer> &answers) {
		    if (answers[0].refused) {
			    result.SetValue(i, Value(LogicalType::DOUBLE));
			    return;
		    }
		    if (!std::isfinite(answers[0].expected)) {
			    throw InvalidInputException(DecideMsg(
			        "decide_score", "model '" + request.entry.id + "' returned an invalid score (NaN or infinity)",
			        "this is a problem on the model side: retry, or use another model (SELECT * FROM decide_doctor() "
			        "checks the setup)"));
		    }
		    result.SetValue(i, Value::DOUBLE(answers[0].expected));
	    });
	result.SetVectorType(VectorType::FLAT_VECTOR);
}

// decide_decision(state, question, threshold[, model][, local_only]) -> BOOLEAN (nullable).
//
// A binary result is a probability plus a nullable decision
// derived from an EXPLICIT threshold — the 3-arg threshold has no default and
// a probability is never silently converted to a boolean. NULL state,
// question, or threshold returns NULL. Non-finite provider scores are
// actionable errors, not silent decisions.
void DecideDecisionFun(DataChunk &args, ExpressionState &state, Vector &result) {
	ClientContext &context = state.GetContext();
	auto opt = ParseOptionalArgs(args, 3);
	string def = DecideDefaultModel(context);
	DecideModelCache cache{CallDataOf(state).pins};
	vector<double> thresholds(args.size(), 0.0);
	EvaluateRows(
	    state, "decide_decision", args.size(),
	    [&](idx_t i, DecideBatchRequest &request) {
		    auto state_v = args.data[0].GetValue(i);
		    auto question_v = args.data[1].GetValue(i);
		    auto threshold_v = args.data[2].GetValue(i);
		    if (state_v.IsNull() || question_v.IsNull() || threshold_v.IsNull()) {
			    result.SetValue(i, Value(LogicalType::BOOLEAN));
			    return false;
		    }
		    thresholds[i] = RequireDecisionThreshold(threshold_v);
		    RequireQuestion("decide_decision", question_v);
		    const bool local_only = RowLocalOnly("decide_decision", args, opt, i);
		    request.entry = RowEntry(context, "decide_decision", cache, args, opt, i, def, local_only);
		    request.local_only = local_only;
		    request.state = state_v.ToString();
		    request.questions = {BinaryQuestion(question_v.ToString())};
		    return true;
	    },
	    [&](idx_t i, const DecideBatchRequest &request, const vector<DecideAnswer> &answers) {
		    if (answers[0].refused) {
			    result.SetValue(i, Value(LogicalType::BOOLEAN));
			    return;
		    }
		    const double p = answers[0].probability;
		    if (!std::isfinite(p)) {
			    throw InvalidInputException(DecideMsg(
			        "decide_decision",
			        "model '" + request.entry.id + "' returned an invalid probability (NaN or infinity)",
			        "this is a problem on the model side: retry, or use another model (SELECT * FROM decide_doctor() "
			        "checks the setup)"));
		    }
		    result.SetValue(i, Value::BOOLEAN(p >= thresholds[i]));
	    });
	result.SetVectorType(VectorType::FLAT_VECTOR);
}

// decide_choice(state, question, options[, model][, local_only]) -> VARCHAR (stub: first option).
//
// options is VARCHAR[] plus a LIST(SQLNULL) overload: the canonical empty
// literal `[]` is typed "NULL"[] and binds to neither VARCHAR[] nor ANY[],
// so the extra overload routes it to the actionable empty-list error below
// instead of dying in the binder with "No function matches".
static void DecideChoiceCore(const char *func, bool as_map, DataChunk &args, ExpressionState &state, Vector &result) {
	ClientContext &context = state.GetContext();
	auto opt = ParseOptionalArgs(args, 3);
	string def = DecideDefaultModel(context);
	DecideModelCache cache{CallDataOf(state).pins};
	EvaluateRows(
	    state, func, args.size(),
	    [&](idx_t i, DecideBatchRequest &request) {
		    auto state_v = args.data[0].GetValue(i);
		    auto question_v = args.data[1].GetValue(i);
		    auto options_v = args.data[2].GetValue(i);
		    if (state_v.IsNull() || question_v.IsNull() || options_v.IsNull()) {
			    result.SetValue(i, as_map ? Value(LogicalType::MAP(LogicalType::VARCHAR, LogicalType::DOUBLE))
			                              : Value(LogicalType::VARCHAR));
			    return false;
		    }
		    auto options = ListValue::GetChildren(options_v);
		    if (options.empty()) {
			    throw InvalidInputException(DecideMsg(
			        func, "the options list is empty",
			        string("list the answers to choose from, e.g. ") + func + "(state, 'Which team?', "
			        "['billing','defect','other'])"));
		    }
		    for (auto &o : options) {
			    if (o.IsNull()) {
				    throw InvalidInputException(DecideMsg(func, "the options list contains NULL",
				                                          "remove the NULL option or replace it with 'other'"));
			    }
		    }
		    RequireQuestion(func, question_v);
		    const bool local_only = RowLocalOnly(func, args, opt, i);
		    request.entry = RowEntry(context, func, cache, args, opt, i, def, local_only);
		    request.local_only = local_only;
		    DecideQuestion q;
		    q.id = "q";
		    q.kind = "choice";
		    q.instruction = question_v.ToString();
		    for (auto &o : options) {
			    q.options.push_back(o.ToString());
		    }
		    request.state = state_v.ToString();
		    request.questions = {std::move(q)};
		    return true;
	    },
	    [&](idx_t i, const DecideBatchRequest &request, const vector<DecideAnswer> &answers) {
		    if (answers[0].refused) {
			    result.SetValue(i, as_map ? Value(LogicalType::MAP(LogicalType::VARCHAR, LogicalType::DOUBLE))
			                              : Value(LogicalType::VARCHAR));
			    return;
		    }
		    if (!as_map) {
			    result.SetValue(i, Value(answers[0].choice));
			    return;
		    }
		    vector<Value> keys, values;
		    for (auto &kv : answers[0].distribution) {
			    keys.emplace_back(kv.first);
			    values.emplace_back(Value::DOUBLE(kv.second));
		    }
		    if (keys.empty()) {
			    throw InvalidInputException(DecideMsg(
			        func, "model '" + request.entry.id + "' returned no probability distribution",
			        "this is a problem on the model side: retry, or use another model (SELECT * FROM decide_doctor() "
			        "checks the setup)"));
		    }
		    result.SetValue(i, Value::MAP(LogicalType::VARCHAR, LogicalType::DOUBLE, std::move(keys), std::move(values)));
	    });
	result.SetVectorType(VectorType::FLAT_VECTOR);
}

void DecideChoiceFun(DataChunk &args, ExpressionState &state, Vector &result) {
	DecideChoiceCore("decide_choice", false, args, state, result);
}

// decide_choice_distribution(state, question, options[, model]) -> MAP(VARCHAR, DOUBLE): the probability of
// every option (same arguments, NULL contract and errors as decide_choice).
void DecideChoiceDistributionFun(DataChunk &args, ExpressionState &state, Vector &result) {
	DecideChoiceCore("decide_choice_distribution", true, args, state, result);
}

// decide_many(state, questions_json[, model]) -> VARCHAR batch JSON.
//
// One remote request per distinct row (a chunk's remote requests run concurrently, see
// anofox_decide_max_concurrency); the stub answers deterministically. Question validation (ids,
// kinds, options, per-call limit) runs before any I/O on every path.
void DecideManyFun(DataChunk &args, ExpressionState &state, Vector &result) {
	ClientContext &context = state.GetContext();
	auto opt = ParseOptionalArgs(args, 2);
	string def = DecideDefaultModel(context);
	DecideModelCache cache{CallDataOf(state).pins};
	idx_t max_questions = DecideMaxQuestions(context);
	EvaluateRows(
	    state, "decide_many", args.size(),
	    [&](idx_t i, DecideBatchRequest &request) {
		    auto state_v = args.data[0].GetValue(i);
		    auto questions_v = args.data[1].GetValue(i);
		    if (state_v.IsNull() || questions_v.IsNull()) {
			    result.SetValue(i, Value(LogicalType::VARCHAR));
			    return false;
		    }
		    const bool local_only = RowLocalOnly("decide_many", args, opt, i);
		    request.entry = RowEntry(context, "decide_many", cache, args, opt, i, def, local_only);
		    request.local_only = local_only;
		    request.questions = DecideParseManyQuestions(questions_v.ToString(), max_questions);
		    request.state = state_v.ToString();
		    return true;
	    },
	    [&](idx_t i, const DecideBatchRequest &request, const vector<DecideAnswer> &answers) {
		    result.SetValue(i, Value(DecideBuildManyResultJson(
		                           answers[0].model.empty() ? request.entry.id : answers[0].model, request.questions,
		                           answers)));
	    });
	result.SetVectorType(VectorType::FLAT_VECTOR);
}

// decide_answers(state, questions_json[, model][, local_only]) -> LIST(STRUCT(...)): the rows of decide_table for one
// text, as a value (unnest(decide_answers(...), recursive := true) gives decide_table's columns). Runs in
// the scalar pipeline, so a chunk's remote requests are concurrent, identical rows are sent once and
// calibration applies. NULL state or questions return NULL (unnest then yields no rows).
void DecideAnswersFun(DataChunk &args, ExpressionState &state, Vector &result) {
	ClientContext &context = state.GetContext();
	auto opt = ParseOptionalArgs(args, 2);
	string def = DecideDefaultModel(context);
	DecideModelCache cache{CallDataOf(state).pins};
	idx_t max_questions = DecideMaxQuestions(context);
	const auto struct_type = DecideAnswerStructType();
	const auto list_type = LogicalType::LIST(struct_type);
	EvaluateRows(
	    state, "decide_answers", args.size(),
	    [&](idx_t i, DecideBatchRequest &request) {
		    auto state_v = args.data[0].GetValue(i);
		    auto questions_v = args.data[1].GetValue(i);
		    if (state_v.IsNull() || questions_v.IsNull()) {
			    result.SetValue(i, Value(list_type));
			    return false;
		    }
		    const bool local_only = RowLocalOnly("decide_answers", args, opt, i);
		    request.entry = RowEntry(context, "decide_answers", cache, args, opt, i, def, local_only);
		    request.local_only = local_only;
		    request.questions = DecideParseManyQuestions(questions_v.ToString(), max_questions, "decide_answers");
		    request.state = state_v.ToString();
		    return true;
	    },
	    [&](idx_t i, const DecideBatchRequest &request, const vector<DecideAnswer> &answers) {
		    vector<Value> rows;
		    rows.reserve(answers.size());
		    for (auto &a : answers) {
			    rows.push_back(DecideAnswerStructValue(a, request.entry.id));
		    }
		    result.SetValue(i, Value::LIST(struct_type, std::move(rows)));
	    });
	result.SetVectorType(VectorType::FLAT_VECTOR);
}

// decide_register_model(id[, provider[, graph_path[, tokenizer_path[, profile]]]]) -> BOOLEAN,
// or decide_register_model(id, provider, options MAP(VARCHAR, VARCHAR)) for remote providers
// (keys: endpoint, path, model, key_env, criteria, calibration), or the same options MAP as a 6th
// argument after the local positional arguments (id, 'local', graph, tokenizer, profile, MAP).
// `calibration` ('platt:a,b') works for every provider.
void DecideRegisterModelFun(DataChunk &args, ExpressionState &state, Vector &result) {
	ClientContext &context = state.GetContext();
	auto count = args.size();
	const idx_t ncols = args.ColumnCount();
	const bool has_map = ncols >= 3 && args.data[ncols - 1].GetType().id() == LogicalTypeId::MAP;
	const idx_t positional_end = has_map ? ncols - 1 : ncols; // columns [1, positional_end) are positional
	static const char *option_names[] = {"endpoint",    "path",       "model", "key_env",         "criteria",
	                                     "calibration", "account_id", "input", "prompt_cache_key",
	                                     "max_options"};
	for (idx_t i = 0; i < count; i++) {
		auto id_v = args.data[0].GetValue(i);
		if (id_v.IsNull()) {
			throw InvalidInputException(DecideMsg("decide_register_model", "the model id is NULL",
			                                      "pass a text id, e.g. SELECT decide_register_model('my-model', "
			                                      "'typesafe');"));
		}
		string provider = "stub";
		string graph_path;
		string tokenizer_path;
		string profile;
		DecideRegisterOptions options;
		if (has_map) {
			auto map_v = args.data[ncols - 1].GetValue(i);
			if (args.data[1].GetValue(i).IsNull() || map_v.IsNull()) {
				throw InvalidInputException(DecideMsg("decide_register_model", "the provider or the options MAP is NULL",
				                                      "pass both, e.g. SELECT decide_register_model('m', 'liquid', "
				                                      "MAP {'model': 'd1.2'});"));
			}
			for (auto &entry : MapValue::GetChildren(map_v)) {
				auto &kv = StructValue::GetChildren(entry);
				if (kv[0].IsNull() || kv[1].IsNull()) {
					throw InvalidInputException(DecideMsg("decide_register_model", "an option key or value is NULL",
					                                      "every MAP entry needs a text key and value, e.g. "
					                                      "MAP {'endpoint': 'https://host'}"));
				}
				auto key = kv[0].ToString();
				auto value = kv[1].ToString();
				if (key == "endpoint") {
					options.endpoint = value;
				} else if (key == "path") {
					options.path = value;
				} else if (key == "model") {
					options.wire_model = value;
				} else if (key == "key_env") {
					options.key_env = value;
				} else if (key == "criteria") {
					options.criteria = value;
				} else if (key == "calibration") {
					options.calibration = value;
				} else if (key == "account_id") {
					options.account_id = value;
				} else if (key == "input") {
					options.input_mode = value;
				} else if (key == "prompt_cache_key") {
					options.prompt_cache_key = value;
					options.prompt_cache_key_set = true;
				} else if (key == "max_options") {
					options.max_options = value;
				} else {
					string what = "unknown option '" + key + "'";
					const string close =
					    DecideDidYouMean(key, vector<string>(std::begin(option_names), std::end(option_names)));
					if (!close.empty()) {
						what += ". Did you mean '" + close + "'?";
					}
					throw InvalidInputException(DecideMsg(
					    "decide_register_model", what,
					    "supported options: endpoint, path, model, key_env, criteria, calibration, account_id, input, "
					    "prompt_cache_key, max_options, e.g. MAP "
					    "{'endpoint': 'https://host', 'model': 'my-model'} (API keys go in CREATE SECRET or an env "
					    "var, not here)"));
				}
			}
		}
		const char *names[4] = {"provider", "graph path", "tokenizer path", "profile"};
		for (idx_t a = 1; a < positional_end && a <= 4; a++) {
			auto v = args.data[a].GetValue(i);
			if (v.IsNull()) {
				throw InvalidInputException(DecideMsg(
				    "decide_register_model", string("the ") + names[a - 1] + " argument is NULL",
				    "omit the argument, or pass a text value, e.g. SELECT decide_register_model('m', 'local', "
				    "'/models/julia1.onnx', '/models/tokenizer/tokenizer.json');"));
			}
			if (a == 1) {
				provider = v.ToString();
			} else if (a == 2) {
				graph_path = v.ToString();
			} else if (a == 3) {
				tokenizer_path = v.ToString();
			} else {
				profile = v.ToString();
			}
		}
		DecideRegistry::Get(context)->RegisterModel(context, id_v.ToString(), provider, graph_path, tokenizer_path,
		                                            profile, options);
		result.SetValue(i, Value::BOOLEAN(true));
	}
	result.SetVectorType(VectorType::FLAT_VECTOR);
}

// Telemetry (tabfm convention): each function records one aggregated call at
// bind time, never per row; the recorded name is always one of these fixed
// identifiers.
#define DECIDE_SCALAR_TELEMETRY_BIND(FN, NAME)                                                                  \
	unique_ptr<FunctionData> FN##Body() {                                                                       \
		PostHogTelemetry::Instance().RecordFunctionCall(NAME);                                                   \
		return nullptr;                                                                                         \
	}                                                                                                           \
	constexpr bind_scalar_function_t FN = &DecideArgsIgnoredBind<bind_scalar_function_t>::Call<&FN##Body>;

//! Marks a call whose arguments are all constants as VOLATILE, so it is not evaluated while the query is planned (see ScoringCallData).
template <class FUNCTION>
unique_ptr<FunctionData> ScoringBindCall(FUNCTION &bound_function, const vector<unique_ptr<Expression>> &arguments) {
	bool constant = true;
	for (auto &argument : arguments) {
		constant = constant && argument->IsFoldable();
	}
	if (constant) {
		duckdb_compat::SetStability(bound_function, FunctionStability::VOLATILE);
	}
	return make_uniq<ScoringCallData>(constant);
}

struct ScoringBind {
	template <class FUNCTION>
	static unique_ptr<FunctionData> Bind(ClientContext &, FUNCTION &bound_function, vector<unique_ptr<Expression>> &arguments) { // DuckDB 1.x
		return ScoringBindCall(bound_function, arguments);
	}
	template <class INPUT>
	static unique_ptr<FunctionData> Bind(INPUT &input) { // DuckDB 2.x
		return ScoringBindCall(input.GetBoundFunction(), input.GetArguments());
	}
};

#define DECIDE_SCORING_BIND(FN, NAME)                                                                           \
	struct FN##Handler {                                                                                        \
		template <class... ARGS>                                                                                \
		static unique_ptr<FunctionData> Bind(ARGS &...args) {                                                   \
			PostHogTelemetry::Instance().RecordFunctionCall(NAME);                                               \
			return ScoringBind::Bind(args...);                                                                  \
		}                                                                                                       \
	};                                                                                                          \
	constexpr bind_scalar_function_t FN = &DecideForwardingBind<bind_scalar_function_t>::Call<FN##Handler>;
DECIDE_SCORING_BIND(DecideProbabilityBind, "decide_probability")
DECIDE_SCORING_BIND(DecideChoiceBind, "decide_choice")
DECIDE_SCORING_BIND(DecideChoiceDistributionBind, "decide_choice_distribution")
DECIDE_SCORING_BIND(DecideScoreBind, "decide_score")
DECIDE_SCORING_BIND(DecideDecisionBind, "decide_decision")
DECIDE_SCORING_BIND(DecideManyBind, "decide_many")
DECIDE_SCORING_BIND(DecideAnswersBind, "decide_answers")
DECIDE_SCALAR_TELEMETRY_BIND(DecideRegisterModelBind, "decide_register_model")
DECIDE_SCALAR_TELEMETRY_BIND(DecideUnregisterModelBind, "decide_unregister_model")

// decide_unregister_model(id) -> BOOLEAN: remove a registered model (the built-in stub stays).
void DecideUnregisterModelFun(DataChunk &args, ExpressionState &state, Vector &result) {
	ClientContext &context = state.GetContext();
	auto registry = DecideRegistry::Get(context);
	for (idx_t i = 0; i < args.size(); i++) {
		auto id_v = args.data[0].GetValue(i);
		if (id_v.IsNull()) {
			throw InvalidInputException(DecideMsg("decide_unregister_model", "the model id is NULL",
			                                      "pass the id to remove, e.g. SELECT decide_unregister_model('my-model');"));
		}
		const string id = id_v.ToString();
		if (id == "stub") {
			throw InvalidInputException(DecideMsg("decide_unregister_model",
			                                      "the built-in 'stub' test model cannot be removed",
			                                      "remove one of your own models; SELECT * FROM decide_models() lists them"));
		}
		if (!registry->Unregister(id)) {
			string what = "model '" + id + "' is not registered";
			const string close = DecideDidYouMean(id, registry->Ids());
			if (!close.empty()) {
				what += ". Did you mean '" + close + "'?";
			}
			throw InvalidInputException(DecideMsg("decide_unregister_model", what,
			                                      "SELECT * FROM decide_models() lists the registered models"));
		}
		result.SetValue(i, Value::BOOLEAN(true));
	}
	result.SetVectorType(VectorType::FLAT_VECTOR);
}

// SPECIAL null handling: the NULL contract (NULL state/question ->
// NULL, actionable errors for empty/duplicate/invalid inputs) is implemented
// in the function bodies above and verified by the contract tests — DuckDB's
// default NULL-in/NULL-out would bypass them (e.g. a NULL register id would
// silently return NULL instead of the actionable error).
ScalarFunction DecideScalar(string name, vector<LogicalType> args, LogicalType ret, scalar_function_t fun,
                            bind_scalar_function_t bind) {
	ScalarFunction f(duckdb_compat::FunctionName(name), std::move(args), std::move(ret), fun, bind);
	duckdb_compat::SetNullHandling(f, FunctionNullHandling::SPECIAL_HANDLING);
	// Every decide scalar raises actionable errors; 2.0 turns an error from a function not marked
	// fallible into an INTERNAL error.
	duckdb_compat::SetFallible(f);
	return f;
}

//! Registration changes the instance's registry, so it must run once, when the query runs. A function without this mark is
//! evaluated while a query with constant arguments is planned: EXPLAIN registered the model, and the DuckDB 2.0 CLI's agent
//! mode, which plans a statement before it runs it, reported every registration as a duplicate.
ScalarFunction SideEffect(ScalarFunction f) {
	duckdb_compat::SetStability(f, FunctionStability::VOLATILE);
	return f;
}

} // namespace

// DECIDE_GUARD appends the issue-link hint to unexpected errors only (see decide_guard.hpp).
// The argument-type list goes last so its commas fold into __VA_ARGS__.
#define DECIDE_SCALAR(NAME, RET, FUN, BIND, ...)                                                                \
	DecideScalar(NAME, vector<LogicalType> __VA_ARGS__, RET, DECIDE_GUARD(FUN), BIND)

void RegisterDecideScalars(ExtensionLoader &loader) {
	const auto V = LogicalType::VARCHAR;
	const auto D = LogicalType::DOUBLE;
	const auto B = LogicalType::BOOLEAN;
	const auto options_type = LogicalType::LIST(LogicalType::VARCHAR);
	// The `[]` literal is typed "NULL"[] (LIST(SQLNULL)), which binds to
	// neither VARCHAR[] nor ANY[] — so it gets a dedicated overload that
	// routes straight to the actionable empty-list error in DecideChoiceFun.
	const auto null_options = LogicalType::LIST(LogicalType(LogicalTypeId::SQLNULL));
	const auto map_type = LogicalType::MAP(LogicalType::VARCHAR, LogicalType::VARCHAR);

	// Primary names are anofox_decide_*; decide_* are aliases (tabfm
	// convention, anofox_function_alias.hpp: copy-then-rename, alias_of set).
	{
		ScalarFunctionSet set("anofox_decide_probability");
		set.AddFunction(DECIDE_SCALAR("anofox_decide_probability", D, DecideProbabilityFun, DecideProbabilityBind, {V, V}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_probability", D, DecideProbabilityFun, DecideProbabilityBind, {V, V, V}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_probability", D, DecideProbabilityFun, DecideProbabilityBind, {V, V, B}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_probability", D, DecideProbabilityFun, DecideProbabilityBind, {V, V, V, B}));
		RegisterScalarFunctionSetWithAlias(
		    loader, std::move(set), "decide_probability",
		    DecideDocs("Probability (0 to 1) that the statement `question` holds for `state`, scored by the named "
		               "model (`model :=`, or the anofox_decide_model setting; with neither the call fails and says how "
		               "to choose one). Pass `local_only := true` to atomically enforce non-remote inference and pin "
		               "the resolved model revision for the query. NULL state or question returns NULL; unknown models, "
		               "remote calls without opt-in and missing API keys raise errors that name the fixing call.",
		               "evaluate",
		               {{{"state", "question"}, {V, V},
		                 "-- uses the session default model: SET anofox_decide_model = '<id>';\nSELECT decide_probability('The customer requests a refund.', 'A refund is requested.');"},
		                {{"state", "question", "model"}, {V, V, V},
		                 "SELECT decide_probability(body, 'A refund is requested.', model := 'jev-latest') FROM tickets;"},
		                {{"state", "question", "local_only"}, {V, V, B},
		                 "SELECT decide_probability('The customer requests a refund.', 'A refund is requested.', local_only := true);"},
		                {{"state", "question", "model", "local_only"}, {V, V, V, B},
		                 "SELECT decide_probability(body, 'A refund is requested.', model := 'julia-1.5', local_only := true) FROM tickets;"}}));
	}
	{
		ScalarFunctionSet set("anofox_decide_choice");
		set.AddFunction(DECIDE_SCALAR("anofox_decide_choice", V, DecideChoiceFun, DecideChoiceBind, {V, V, options_type}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_choice", V, DecideChoiceFun, DecideChoiceBind, {V, V, options_type, V}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_choice", V, DecideChoiceFun, DecideChoiceBind, {V, V, options_type, B}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_choice", V, DecideChoiceFun, DecideChoiceBind, {V, V, options_type, V, B}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_choice", V, DecideChoiceFun, DecideChoiceBind, {V, V, null_options}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_choice", V, DecideChoiceFun, DecideChoiceBind, {V, V, null_options, V}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_choice", V, DecideChoiceFun, DecideChoiceBind, {V, V, null_options, B}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_choice", V, DecideChoiceFun, DecideChoiceBind, {V, V, null_options, V, B}));
		const string desc =
		    "Choose the single best answer for `question` from a runtime-defined list of `options` given `state`. "
		    "Returns the winning option; the score distribution is available through decide_choice_distribution, "
		    "decide_many and decide_table. Pass `local_only := true` to atomically enforce non-remote inference. "
		    "An empty or NULL option list raises an actionable error.";
		RegisterScalarFunctionSetWithAlias(
		    loader, std::move(set), "decide_choice",
		    DecideDocs(desc, "evaluate",
		               {{{"state", "question", "options"}, {V, V, options_type},
		                 "-- uses the session default model: SET anofox_decide_model = '<id>';\nSELECT decide_choice('Invoice charged twice', 'Primary issue?', ['billing','defect','other']);"},
		                {{"state", "question", "options", "model"}, {V, V, options_type, V},
		                 "SELECT decide_choice(body, 'Which team owns this?', ['billing','defect','other'], model := 'jev-latest') FROM tickets;"},
		                {{"state", "question", "options", "local_only"}, {V, V, options_type, B},
		                 "SELECT decide_choice('Invoice charged twice', 'Primary issue?', ['billing','defect'], local_only := true);"},
		                {{"state", "question", "options", "model", "local_only"}, {V, V, options_type, V, B},
		                 "SELECT decide_choice('Invoice charged twice', 'Primary issue?', ['billing','defect'], model := 'stub', local_only := true);"},
		                {{"state", "question", "options"}, {V, V, null_options},
		                 "-- uses the session default model: SET anofox_decide_model = '<id>';\nSELECT decide_choice('Invoice charged twice', 'Primary issue?', ['billing','defect']);"},
		                {{"state", "question", "options", "model"}, {V, V, null_options, V},
		                 "SELECT decide_choice('Invoice charged twice', 'Primary issue?', ['billing','defect'], model := 'stub');"},
		                {{"state", "question", "options", "local_only"}, {V, V, null_options, B},
		                 "SELECT decide_choice('Invoice charged twice', 'Primary issue?', ['billing','defect'], local_only := true);"},
		                {{"state", "question", "options", "model", "local_only"}, {V, V, null_options, V, B},
		                 "SELECT decide_choice('Invoice charged twice', 'Primary issue?', ['billing','defect'], model := 'stub', local_only := true);"}}));
	}
	{
		ScalarFunctionSet set("anofox_decide_score");
		set.AddFunction(DECIDE_SCALAR("anofox_decide_score", D, DecideScoreFun, DecideScoreBind, {V, V, options_type}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_score", D, DecideScoreFun, DecideScoreBind, {V, V, options_type, V}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_score", D, DecideScoreFun, DecideScoreBind, {V, V, options_type, B}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_score", D, DecideScoreFun, DecideScoreBind, {V, V, options_type, V, B}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_score", D, DecideScoreFun, DecideScoreBind, {V, V, null_options}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_score", D, DecideScoreFun, DecideScoreBind, {V, V, null_options, V}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_score", D, DecideScoreFun, DecideScoreBind, {V, V, null_options, B}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_score", D, DecideScoreFun, DecideScoreBind, {V, V, null_options, V, B}));
		const string desc =
		    "Rate `state` on an ordered rubric of 2 to 10 level descriptions (lowest first) and return the "
		    "expected level index (0-based) as a DOUBLE, e.g. 1.4 between 'frustrated' (1) and 'angry' (2). "
		    "Per-level probabilities and confidence are available through decide_many and decide_table. "
		    "Pass `local_only := true` to atomically enforce non-remote inference. "
		    "NULL state, question or levels returns NULL; empty, repeated, NULL or out-of-range levels raise an "
		    "actionable error.";
		const string ex1 = "-- uses the session default model: SET anofox_decide_model = '<id>';\n"
		                   "SELECT decide_score('Help! My payouts failed for 3 days!', 'How frustrated is the writer?', "
		                   "['calm','frustrated','angry']);";
		const string ex2 = "SELECT decide_score(body, 'How urgent is this?', ['can wait','this week','today'], "
		                   "model := 'jev-latest') FROM tickets;";
		const string ex3 = "SELECT decide_score('Help!', 'Urgency?', ['low','high'], local_only := true);";
		const string ex4 = "SELECT decide_score('Help!', 'Urgency?', ['low','high'], model := 'stub', local_only := true);";
		RegisterScalarFunctionSetWithAlias(
		    loader, std::move(set), "decide_score",
		    DecideDocs(desc, "evaluate",
		               {{{"state", "question", "levels"}, {V, V, options_type}, ex1},
		                {{"state", "question", "levels", "model"}, {V, V, options_type, V}, ex2},
		                {{"state", "question", "levels", "local_only"}, {V, V, options_type, B}, ex3},
		                {{"state", "question", "levels", "model", "local_only"}, {V, V, options_type, V, B}, ex4},
		                {{"state", "question", "levels"}, {V, V, null_options}, ex1},
		                {{"state", "question", "levels", "model"}, {V, V, null_options, V}, ex2},
		                {{"state", "question", "levels", "local_only"}, {V, V, null_options, B}, ex3},
		                {{"state", "question", "levels", "model", "local_only"}, {V, V, null_options, V, B}, ex4}}));
	}
	{
		const auto dist_type = LogicalType::MAP(V, D);
		ScalarFunctionSet set("anofox_decide_choice_distribution");
		set.AddFunction(DECIDE_SCALAR("anofox_decide_choice_distribution", dist_type, DecideChoiceDistributionFun, DecideChoiceDistributionBind, {V, V, options_type}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_choice_distribution", dist_type, DecideChoiceDistributionFun, DecideChoiceDistributionBind, {V, V, options_type, V}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_choice_distribution", dist_type, DecideChoiceDistributionFun, DecideChoiceDistributionBind, {V, V, options_type, B}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_choice_distribution", dist_type, DecideChoiceDistributionFun, DecideChoiceDistributionBind, {V, V, options_type, V, B}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_choice_distribution", dist_type, DecideChoiceDistributionFun, DecideChoiceDistributionBind, {V, V, null_options}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_choice_distribution", dist_type, DecideChoiceDistributionFun, DecideChoiceDistributionBind, {V, V, null_options, V}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_choice_distribution", dist_type, DecideChoiceDistributionFun, DecideChoiceDistributionBind, {V, V, null_options, B}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_choice_distribution", dist_type, DecideChoiceDistributionFun, DecideChoiceDistributionBind, {V, V, null_options, V, B}));
		const string desc =
		    "Probability of every option for `question` given `state`, as MAP(VARCHAR, DOUBLE) (the probabilities "
		    "sum to 1). Same arguments as decide_choice, which returns only the winner; use this to read the "
		    "confidence, set a minimum probability and abstain, or compare models. Pass `local_only := true` to "
		    "atomically enforce non-remote inference and pin the model revision for the query. An empty or NULL "
		    "option list raises an actionable error.";
		RegisterScalarFunctionSetWithAlias(
		    loader, std::move(set), "decide_choice_distribution",
		    DecideDocs(desc, "evaluate",
		               {{{"state", "question", "options"}, {V, V, options_type},
		                 "SELECT decide_choice_distribution('Invoice charged twice', 'Primary issue?', ['billing','defect','other']);"},
		                {{"state", "question", "options", "model"}, {V, V, options_type, V},
		                 "SELECT map_extract(decide_choice_distribution(body, 'Which team owns this?', ['billing','defect','other'], model := 'jev-latest'), 'billing')[1] AS p_billing FROM tickets;"},
		                {{"state", "question", "options", "local_only"}, {V, V, options_type, B},
		                 "SELECT decide_choice_distribution('Invoice charged twice', 'Primary issue?', ['billing','defect'], local_only := true);"},
		                {{"state", "question", "options", "model", "local_only"}, {V, V, options_type, V, B},
		                 "SELECT decide_choice_distribution('Invoice charged twice', 'Primary issue?', ['billing','defect'], model := 'stub', local_only := true);"},
		                {{"state", "question", "options"}, {V, V, null_options},
		                 "SELECT decide_choice_distribution('Invoice charged twice', 'Primary issue?', ['billing','defect']);"},
		                {{"state", "question", "options", "model"}, {V, V, null_options, V},
		                 "SELECT decide_choice_distribution('Invoice charged twice', 'Primary issue?', ['billing','defect'], model := 'stub');"},
		                {{"state", "question", "options", "local_only"}, {V, V, null_options, B},
		                 "SELECT decide_choice_distribution('Invoice charged twice', 'Primary issue?', ['billing','defect'], local_only := true);"},
		                {{"state", "question", "options", "model", "local_only"}, {V, V, null_options, V, B},
		                 "SELECT decide_choice_distribution('Invoice charged twice', 'Primary issue?', ['billing','defect'], model := 'stub', local_only := true);"}}));
	}
	{
		ScalarFunctionSet set("anofox_decide_decision");
		set.AddFunction(DECIDE_SCALAR("anofox_decide_decision", B, DecideDecisionFun, DecideDecisionBind, {V, V, D}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_decision", B, DecideDecisionFun, DecideDecisionBind, {V, V, D, V}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_decision", B, DecideDecisionFun, DecideDecisionBind, {V, V, D, B}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_decision", B, DecideDecisionFun, DecideDecisionBind, {V, V, D, V, B}));
		RegisterScalarFunctionSetWithAlias(
		    loader, std::move(set), "decide_decision",
		    DecideDocs("Boolean decision: true when the probability that `question` holds for `state` reaches "
		               "`threshold` (0 to 1, inclusive). Pass `local_only := true` to atomically enforce non-remote "
		               "inference. NULL state or question returns NULL; NaN or out-of-range thresholds raise an error "
		               "instead of clamping.",
		               "evaluate",
		               {{{"state", "question", "threshold"}, {V, V, D},
		                 "-- uses the session default model: SET anofox_decide_model = '<id>';\nSELECT decide_decision('The customer requests a refund.', 'A refund is requested.', 0.7);"},
		                {{"state", "question", "threshold", "model"}, {V, V, D, V},
		                 "SELECT decide_decision(body, 'A refund is requested.', 0.7, model := 'jev-latest') FROM tickets;"},
		                {{"state", "question", "threshold", "local_only"}, {V, V, D, B},
		                 "SELECT decide_decision('The customer requests a refund.', 'A refund is requested.', 0.7, local_only := true);"},
		                {{"state", "question", "threshold", "model", "local_only"}, {V, V, D, V, B},
		                 "SELECT decide_decision(body, 'A refund is requested.', 0.7, model := 'stub', local_only := true) FROM tickets;"}}));
	}
	{
		ScalarFunctionSet set("anofox_decide_many");
		set.AddFunction(DECIDE_SCALAR("anofox_decide_many", V, DecideManyFun, DecideManyBind, {V, V}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_many", V, DecideManyFun, DecideManyBind, {V, V, V}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_many", V, DecideManyFun, DecideManyBind, {V, V, B}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_many", V, DecideManyFun, DecideManyBind, {V, V, V, B}));
		RegisterScalarFunctionSetWithAlias(
		    loader, std::move(set), "decide_many",
		    DecideDocs("Evaluate several questions against one `state` in a single provider call. `questions` is a "
		               "JSON array of {id, kind: 'binary'|'choice'|'score', instruction[, options | levels]} objects; returns a "
		               "JSON object {model, results: [...]} with one answer per question, in order: id, kind and "
		               "probability; a choice adds `choice` and the per-option `probabilities`; a score adds `score` "
		               "(the expected 0-based level) and the per-level `probabilities`. Pass `local_only := true` to "
		               "atomically enforce non-remote inference. Remote providers receive one request for the whole batch.",
		               "evaluate",
		               {{{"state", "questions"}, {V, V},
		                 "-- uses the session default model: SET anofox_decide_model = '<id>';\nSELECT decide_many('The bill is wrong.', '[{\"id\":\"refund\",\"kind\":\"binary\",\"instruction\":\"A refund is requested.\"}]');"},
		                {{"state", "questions", "model"}, {V, V, V},
		                 "SELECT decide_many(body, '[{\"id\":\"refund\",\"kind\":\"binary\",\"instruction\":\"A refund is requested.\"}]', model := 'jev-latest') FROM tickets;"},
		                {{"state", "questions", "local_only"}, {V, V, B},
		                 "SELECT decide_many('The bill is wrong.', '[{\"id\":\"refund\",\"kind\":\"binary\",\"instruction\":\"A refund is requested.\"}]', local_only := true);"},
		                {{"state", "questions", "model", "local_only"}, {V, V, V, B},
		                 "SELECT decide_many('The bill is wrong.', '[{\"id\":\"refund\",\"kind\":\"binary\",\"instruction\":\"A refund is requested.\"}]', model := 'stub', local_only := true);"}}));
	}
	{
		const auto answers_type = LogicalType::LIST(DecideAnswerStructType());
		ScalarFunctionSet set("anofox_decide_answers");
		set.AddFunction(DECIDE_SCALAR("anofox_decide_answers", answers_type, DecideAnswersFun, DecideAnswersBind, {V, V}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_answers", answers_type, DecideAnswersFun, DecideAnswersBind, {V, V, V}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_answers", answers_type, DecideAnswersFun, DecideAnswersBind, {V, V, B}));
		set.AddFunction(DECIDE_SCALAR("anofox_decide_answers", answers_type, DecideAnswersFun, DecideAnswersBind, {V, V, V, B}));
		RegisterScalarFunctionSetWithAlias(
		    loader, std::move(set), "decide_answers",
		    DecideDocs("Evaluate several questions against one `state` and return one row per question as a list of "
		               "structs (question_id, kind, probability, choice, confidence, model, score, distribution), the "
		               "same rows decide_table returns. `questions` is the JSON array decide_many takes. Use "
		               "unnest(decide_answers(...), recursive := true) to get decide_table's columns for every row of a "
		               "table. Pass `local_only := true` to atomically enforce non-remote inference. Unlike LATERAL "
		               "decide_table, it runs in the scalar pipeline: the rows of a chunk are scored concurrently "
		               "(anofox_decide_max_concurrency), identical rows are sent once and calibration applies. NULL "
		               "state or questions returns NULL (no rows after unnest).",
		               "evaluate",
		               {{{"state", "questions"}, {V, V},
		                 "-- uses the session default model: SET anofox_decide_model = '<id>';\nSELECT decide_answers('The bill is wrong.', '[{\"id\":\"refund\",\"kind\":\"binary\",\"instruction\":\"A refund is requested.\"}]');"},
		                {{"state", "questions", "model"}, {V, V, V},
		                 "SELECT id, unnest(decide_answers(body, '[{\"id\":\"refund\",\"kind\":\"binary\",\"instruction\":\"A refund is requested.\"}]', model := 'jev-latest'), recursive := true) FROM tickets;"},
		                {{"state", "questions", "local_only"}, {V, V, B},
		                 "SELECT decide_answers('The bill is wrong.', '[{\"id\":\"refund\",\"kind\":\"binary\",\"instruction\":\"A refund is requested.\"}]', local_only := true);"},
		                {{"state", "questions", "model", "local_only"}, {V, V, V, B},
		                 "SELECT decide_answers('The bill is wrong.', '[{\"id\":\"refund\",\"kind\":\"binary\",\"instruction\":\"A refund is requested.\"}]', model := 'stub', local_only := true);"}}));
	}
	{
		ScalarFunctionSet set("anofox_decide_unregister_model");
		set.AddFunction(SideEffect(DECIDE_SCALAR("anofox_decide_unregister_model", B, DecideUnregisterModelFun,
		                              DecideUnregisterModelBind, {V})));
		RegisterScalarFunctionSetWithAlias(
		    loader, std::move(set), "decide_unregister_model",
		    DecideDocs("Remove a registered model by id and return true, e.g. to re-register it with different "
		               "settings. The built-in 'stub' test model cannot be removed. An unknown id raises an error "
		               "that suggests a close match.",
		               "models", {{{"id"}, {V}, "SELECT decide_unregister_model('my-model');"}}));
	}
	{
		ScalarFunctionSet set("anofox_decide_register_model");
		set.AddFunction(SideEffect(DECIDE_SCALAR("anofox_decide_register_model", B, DecideRegisterModelFun, DecideRegisterModelBind, {V})));
		set.AddFunction(SideEffect(DECIDE_SCALAR("anofox_decide_register_model", B, DecideRegisterModelFun, DecideRegisterModelBind, {V, V})));
		set.AddFunction(SideEffect(DECIDE_SCALAR("anofox_decide_register_model", B, DecideRegisterModelFun, DecideRegisterModelBind, {V, V, V})));
		set.AddFunction(SideEffect(DECIDE_SCALAR("anofox_decide_register_model", B, DecideRegisterModelFun, DecideRegisterModelBind, {V, V, V, V})));
		set.AddFunction(SideEffect(DECIDE_SCALAR("anofox_decide_register_model", B, DecideRegisterModelFun, DecideRegisterModelBind, {V, V, V, V, V})));
		set.AddFunction(SideEffect(DECIDE_SCALAR("anofox_decide_register_model", B, DecideRegisterModelFun, DecideRegisterModelBind, {V, V, map_type})));
		set.AddFunction(SideEffect(DECIDE_SCALAR("anofox_decide_register_model", B, DecideRegisterModelFun, DecideRegisterModelBind, {V, V, V, V, V, map_type})));
		const string desc =
		    "Register a model id for this database instance and return true. Providers: 'stub' (deterministic), "
		    "'local' (ONNX graph and tokenizer paths, optional profile 'julia-1' or 'laya'), and the remote "
		    "providers 'typesafe', 'liquid', 'cloudflare' (Clef on Workers AI: models 'clef-2', 'clef', 'clef-flash' and 'clef-omni', "
		    "account id from the account_id option, the secret's ACCOUNT_ID or CLOUDFLARE_ACCOUNT_ID), 'openai' (OpenAI Decisions, model "
		    "'gpt-6-luna', key OPENAI_API_KEY; options input ('auto', 'text' or 'json': JSON state is sent as "
		    "structured data) and prompt_cache_key; a refused answer is NULL), 'gemini' (Gemini Decisions, models "
		    "'gemini-decision-2' and 'gemini-decision-1', key GEMINI_API_KEY; a safety block is NULL), 'microsoft' (Microsoft Decision: your deployment's "
		    "name and its endpoint), 'openrouter' (OpenRouter System One aggregator, key OPENROUTER_API_KEY, model ids "
		    "'<author>/<model>' e.g. 'perplexity/pplx-decider-v1.3:free'), 'systemone' and 'strands' (optional "
		    "options MAP with endpoint, path, model, key_env, criteria, account_id, and max_options, the most options "
		    "the server takes in one choice question). The options MAP also takes "
		    "calibration, 'platt:a,b', for any provider: it rescales that model's yes/no probabilities (fit a and b "
		    "with decide_fit_calibration). Duplicate ids, unsupported providers and unreadable files raise "
		    "actionable errors.";
		RegisterScalarFunctionSetWithAlias(
		    loader, std::move(set), "decide_register_model",
		    DecideDocs(desc, "models",
		               {{{"id"}, {V}, "SELECT decide_register_model('my-stub');"},
		                {{"id", "provider"}, {V, V}, "SELECT decide_register_model('jev-latest', 'typesafe');"},
		                {{"id", "provider", "graph_path"}, {V, V, V},
		                 "SELECT decide_register_model('julia-1', 'local', '/models/julia1.onnx');"},
		                {{"id", "provider", "graph_path", "tokenizer_path"}, {V, V, V, V},
		                 "SELECT decide_register_model('julia-1', 'local', '/models/julia1.onnx', '/models/tokenizer/tokenizer.json');"},
		                {{"id", "provider", "graph_path", "tokenizer_path", "profile"}, {V, V, V, V, V},
		                 "SELECT decide_register_model('laya', 'local', '/models/laya.onnx', '/models/tokenizer/tokenizer.json', 'laya');"},
		                {{"id", "provider", "options"}, {V, V, map_type},
		                 "SELECT decide_register_model('kev-latest', 'systemone', MAP {'endpoint': 'http://127.0.0.1:8009'});"},
		                {{"id", "provider", "graph_path", "tokenizer_path", "profile", "options"},
		                 {V, V, V, V, V, map_type},
		                 "SELECT decide_register_model('laya', 'local', '/models/laya.onnx', '/models/tokenizer/tokenizer.json', 'laya', MAP {'calibration': 'platt:1.1,-0.3'});"}}));
	}
}

} // namespace anofox
} // namespace duckdb
