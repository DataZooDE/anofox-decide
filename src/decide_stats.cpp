#include "decide_stats.hpp"

#include "anofox_function_alias.hpp"
#include "decide_function_docs.hpp"
#include "decide_guard.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/transaction/transaction_context.hpp"
#include "yyjson.hpp"

#include <algorithm>
#include <cctype>

namespace duckdb {
namespace anofox {

using namespace duckdb_yyjson; // NOLINT

namespace {

thread_local DecideStatsCollector *g_active_stats_collector = nullptr;

string StatsKey(const DecideEvalStats &stats) {
	return stats.model_id + '\x1f' + stats.provider + '\x1f' + stats.device;
}

string LowerAscii(const string &s) {
	string out = s;
	for (char &c : out) {
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	}
	return out;
}

} // namespace

void DecideEvalStats::Merge(const DecideEvalStats &other) {
	if (model_id.empty()) {
		model_id = other.model_id;
	}
	if (provider.empty()) {
		provider = other.provider;
	}
	if (device.empty()) {
		device = other.device;
	}
	batches += other.batches;
	questions_total += other.questions_total;
	questions_deduped += other.questions_deduped;
	http_requests += other.http_requests;
	http_retries += other.http_retries;
	http_unanswered += other.http_unanswered;
	refusals += other.refusals;
	inference_ms += other.inference_ms;
	input_tokens += other.input_tokens;
	input_tokens_estimated = input_tokens_estimated || other.input_tokens_estimated;
	output_tokens += other.output_tokens;
	if (other.has_cost) {
		cost_usd += other.cost_usd;
		has_cost = true;
	}
}

void DecideStatsCollector::Record(const DecideEvalStats &stats) {
	std::lock_guard<std::mutex> guard(lock_);
	const string key = StatsKey(stats);
	auto it = by_key_.find(key);
	if (it == by_key_.end()) {
		by_key_.emplace(key, stats);
	} else {
		it->second.Merge(stats);
	}
}

DecideEvalStats DecideStatsCollector::Summary() const {
	std::lock_guard<std::mutex> guard(lock_);
	DecideEvalStats total;
	for (const auto &kv : by_key_) {
		total.Merge(kv.second);
	}
	return total;
}

vector<DecideEvalStats> DecideStatsCollector::Entries() const {
	std::lock_guard<std::mutex> guard(lock_);
	vector<DecideEvalStats> out;
	out.reserve(by_key_.size());
	for (const auto &kv : by_key_) {
		out.push_back(kv.second);
	}
	return out;
}

void DecideStatsCollector::Clear() {
	std::lock_guard<std::mutex> guard(lock_);
	by_key_.clear();
}

DecideScopedStats::DecideScopedStats(DecideStatsCollector *target)
    : target_(target ? target : &owned_), prev_(g_active_stats_collector) {
	g_active_stats_collector = target_;
}

DecideScopedStats::~DecideScopedStats() {
	if (prev_ && target_ == &owned_) {
		for (const auto &entry : owned_.Entries()) {
			prev_->Record(entry);
		}
	}
	g_active_stats_collector = prev_;
}

DecideStatsCollector *DecideScopedStats::Current() {
	return g_active_stats_collector;
}

shared_ptr<DecideSessionStats> DecideSessionStats::Get(ClientContext &context) {
	return ObjectCache::GetObjectCache(context).GetOrCreate<DecideSessionStats>(OBJECT_CACHE_KEY);
}

void DecideSessionStats::Record(idx_t query_id, const DecideEvalStats &stats) {
	std::lock_guard<std::mutex> guard(lock_);
	if (!has_query_id_ || current_query_id_ != query_id) {
		last_query_.Clear();
		current_query_id_ = query_id;
		has_query_id_ = true;
	}
	last_query_.Record(stats);
	session_total_.Record(stats);
}

vector<DecideEvalStats> DecideSessionStats::LastQueryEntries() const {
	std::lock_guard<std::mutex> guard(lock_);
	return last_query_.Entries();
}

vector<DecideEvalStats> DecideSessionStats::SessionEntries() const {
	std::lock_guard<std::mutex> guard(lock_);
	return session_total_.Entries();
}

void DecideSessionStats::Clear() {
	std::lock_guard<std::mutex> guard(lock_);
	has_query_id_ = false;
	current_query_id_ = 0;
	last_query_.Clear();
	session_total_.Clear();
}

void DecideRecordEvalStats(ClientContext &context, const DecideEvalStats &stats) {
	if (auto *scoped = DecideScopedStats::Current()) {
		scoped->Record(stats);
	}
	const idx_t query_id = context.transaction.HasActiveTransaction() ? context.transaction.GetActiveQuery() : 0;
	DecideSessionStats::Get(context)->Record(query_id, stats);
}

int64_t DecideEstimateTokensFromChars(size_t chars) {
	if (chars == 0) {
		return 0;
	}
	return std::max<int64_t>(1, static_cast<int64_t>(chars / 4));
}

string DecideNormalizeDeviceName(const string &backend) {
	const string low = LowerAscii(backend);
	if (low.empty() || low == "cpu") {
		return "CPU";
	}
	if (low == "cuda") {
		return "CUDA";
	}
	if (low == "rocm") {
		return "ROCm";
	}
	if (low == "mlx") {
		return "MLX";
	}
	if (low == "remote") {
		return "remote";
	}
	return backend;
}

string DecideStatsToJson(const DecideEvalStats &stats) {
	yyjson_mut_doc *doc = yyjson_mut_doc_new(nullptr);
	if (!doc) {
		return "{}";
	}
	auto root = yyjson_mut_obj(doc);
	yyjson_mut_doc_set_root(doc, root);
	yyjson_mut_obj_add_strcpy(doc, root, "model", stats.model_id.c_str());
	yyjson_mut_obj_add_strcpy(doc, root, "provider", stats.provider.c_str());
	yyjson_mut_obj_add_strcpy(doc, root, "device", stats.device.c_str());
	yyjson_mut_obj_add_sint(doc, root, "batches", stats.batches);
	yyjson_mut_obj_add_sint(doc, root, "questions", stats.questions_total);
	yyjson_mut_obj_add_sint(doc, root, "dedup_hits", stats.questions_deduped);
	yyjson_mut_obj_add_sint(doc, root, "http_requests", stats.http_requests);
	yyjson_mut_obj_add_sint(doc, root, "http_retries", stats.http_retries);
	yyjson_mut_obj_add_sint(doc, root, "http_unanswered", stats.http_unanswered);
	yyjson_mut_obj_add_sint(doc, root, "refusals", stats.refusals);
	yyjson_mut_obj_add_real(doc, root, "inference_ms", stats.inference_ms);
	yyjson_mut_obj_add_sint(doc, root, "input_tokens", stats.input_tokens);
	yyjson_mut_obj_add_bool(doc, root, "tokens_estimated", stats.input_tokens_estimated);
	yyjson_mut_obj_add_sint(doc, root, "output_tokens", stats.output_tokens);
	if (stats.has_cost) {
		yyjson_mut_obj_add_real(doc, root, "cost_usd", stats.cost_usd);
	} else {
		yyjson_mut_obj_add_null(doc, root, "cost_usd");
	}
	size_t len = 0;
	char *raw = yyjson_mut_write(doc, 0, &len);
	string out = raw ? string(raw, len) : string("{}");
	if (raw) {
		free(raw);
	}
	yyjson_mut_doc_free(doc);
	return out;
}

namespace {

struct DecideStatsRow {
	string scope;
	DecideEvalStats stats;
};

struct DecideStatsBindData : public TableFunctionData {};

struct DecideStatsGlobalState : public GlobalTableFunctionState {
	vector<DecideStatsRow> rows;
	idx_t offset = 0;
};

unique_ptr<FunctionData> DecideStatsBind(ClientContext &context, TableFunctionBindInput &input,
                                        vector<LogicalType> &return_types, duckdb_compat::BindNames &names) {
	(void)context;
	(void)input;
	names.emplace_back("scope");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("model");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("provider");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("device");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("batches");
	return_types.emplace_back(LogicalType::BIGINT);
	names.emplace_back("questions");
	return_types.emplace_back(LogicalType::BIGINT);
	names.emplace_back("dedup_hits");
	return_types.emplace_back(LogicalType::BIGINT);
	names.emplace_back("http_requests");
	return_types.emplace_back(LogicalType::BIGINT);
	names.emplace_back("http_retries");
	return_types.emplace_back(LogicalType::BIGINT);
	names.emplace_back("refusals");
	return_types.emplace_back(LogicalType::BIGINT);
	names.emplace_back("inference_ms");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("input_tokens");
	return_types.emplace_back(LogicalType::BIGINT);
	names.emplace_back("tokens_estimated");
	return_types.emplace_back(LogicalType::BOOLEAN);
	names.emplace_back("output_tokens");
	return_types.emplace_back(LogicalType::BIGINT);
	names.emplace_back("cost_usd");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("http_unanswered"); // last: a column in between would move the others
	return_types.emplace_back(LogicalType::BIGINT);
	return make_uniq<DecideStatsBindData>();
}

unique_ptr<GlobalTableFunctionState> DecideStatsInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
	(void)input;
	auto gstate = make_uniq<DecideStatsGlobalState>();
	auto session = DecideSessionStats::Get(context);
	for (auto &e : session->LastQueryEntries()) {
		gstate->rows.push_back({"last_query", std::move(e)});
	}
	for (auto &e : session->SessionEntries()) {
		gstate->rows.push_back({"session", std::move(e)});
	}
	return std::move(gstate);
}

void DecideStatsScan(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	(void)context;
	auto &gstate = data.global_state->Cast<DecideStatsGlobalState>();
	idx_t count = 0;
	while (gstate.offset < gstate.rows.size() && count < STANDARD_VECTOR_SIZE) {
		const auto &r = gstate.rows[gstate.offset];
		const auto &s = r.stats;
		output.SetValue(0, count, Value(r.scope));
		output.SetValue(1, count, Value(s.model_id));
		output.SetValue(2, count, Value(s.provider));
		output.SetValue(3, count, Value(s.device));
		output.SetValue(4, count, Value::BIGINT(s.batches));
		output.SetValue(5, count, Value::BIGINT(s.questions_total));
		output.SetValue(6, count, Value::BIGINT(s.questions_deduped));
		output.SetValue(7, count, Value::BIGINT(s.http_requests));
		output.SetValue(8, count, Value::BIGINT(s.http_retries));
		output.SetValue(9, count, Value::BIGINT(s.refusals));
		output.SetValue(10, count, Value::DOUBLE(s.inference_ms));
		output.SetValue(11, count, Value::BIGINT(s.input_tokens));
		output.SetValue(12, count, Value::BOOLEAN(s.input_tokens_estimated));
		output.SetValue(13, count, Value::BIGINT(s.output_tokens));
		output.SetValue(14, count, s.has_cost ? Value::DOUBLE(s.cost_usd) : Value(LogicalType::DOUBLE));
		output.SetValue(15, count, Value::BIGINT(s.http_unanswered));
		gstate.offset++;
		count++;
	}
	duckdb_compat::SetChildCardinality(output, count);
}

} // namespace

void RegisterDecideStats(ExtensionLoader &loader) {
	TableFunction func("anofox_decide_stats", {}, DECIDE_GUARD(DecideStatsScan), DECIDE_GUARD(DecideStatsBind),
	                   DecideStatsInitGlobal);
	RegisterTableFunctionWithAlias(
	    loader, std::move(func), "decide_stats",
	    DecideDocs("Return last-query and cumulative session evaluation telemetry (model, provider, device, batches, "
	               "questions, dedup_hits, http_requests, http_retries, refusals, inference_ms, input_tokens, "
	               "tokens_estimated, output_tokens, cost_usd, http_unanswered: requests that may have been billed although no answer came) across all scalar and table-function decide calls.",
	               "diagnostics", {{{}, {}, "SELECT * FROM decide_stats();"}}));
}

} // namespace anofox
} // namespace duckdb
