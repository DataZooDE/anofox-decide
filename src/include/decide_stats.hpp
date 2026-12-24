#pragma once

#include "duckdb/common/common.hpp"
#include "duckdb/common/mutex.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/table_function.hpp"
#if defined(__has_include) && __has_include("duckdb/main/profiler/profiling_node.hpp")
#include "duckdb/main/profiler/profiling_node.hpp"
#endif
#include "duckdb/storage/object_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace duckdb {

class ClientContext;
class ExtensionLoader;

namespace anofox {

//! Aggregated telemetry for DecideEvaluate / DecideEvaluateBatch calls.
struct DecideEvalStats {
	string model_id;
	string provider;
	string device; // "CPU", "CUDA", "ROCm", "MLX", "remote"
	int64_t batches = 0;
	int64_t questions_total = 0;
	int64_t questions_deduped = 0;
	int64_t http_requests = 0;
	int64_t http_retries = 0;
	int64_t http_unanswered = 0; // of http_requests: sent, but no answer came; the provider may have billed them
	int64_t refusals = 0;
	double inference_ms = 0.0;
	int64_t input_tokens = 0;
	bool input_tokens_estimated = false;
	int64_t output_tokens = 0;
	double cost_usd = 0.0;
	bool has_cost = false;

	void Merge(const DecideEvalStats &other);
};

//! Thread-safe collector of DecideEvalStats, keyed by (model_id, provider, device).
class DecideStatsCollector {
public:
	void Record(const DecideEvalStats &stats);
	DecideEvalStats Summary() const;
	vector<DecideEvalStats> Entries() const;
	void Clear();

private:
	mutable mutex lock_;
	map<string, DecideEvalStats> by_key_;
};

//! RAII thread-local scope so table functions and operators can capture exact per-operator stats.
class DecideScopedStats {
public:
	explicit DecideScopedStats(DecideStatsCollector *target = nullptr);
	~DecideScopedStats();

	DecideScopedStats(const DecideScopedStats &) = delete;
	DecideScopedStats &operator=(const DecideScopedStats &) = delete;

	DecideStatsCollector &Collector() {
		return *target_;
	}
	DecideEvalStats Summary() const {
		return target_->Summary();
	}
	static DecideStatsCollector *Current();

private:
	DecideStatsCollector owned_;
	DecideStatsCollector *target_;
	DecideStatsCollector *prev_;
};

//! Per-DatabaseInstance session & last-query stats stored in DuckDB's ObjectCache.
class DecideSessionStats : public ObjectCacheEntry {
public:
	static constexpr const char *OBJECT_CACHE_KEY = "anofox_decide_session_stats";

	static string ObjectType() {
		return OBJECT_CACHE_KEY;
	}
	string GetObjectType() override {
		return ObjectType();
	}
	optional_idx GetEstimatedCacheMemory() const override {
		return optional_idx();
	}

	static shared_ptr<DecideSessionStats> Get(ClientContext &context);

	void Record(idx_t query_id, const DecideEvalStats &stats);
	vector<DecideEvalStats> LastQueryEntries() const;
	vector<DecideEvalStats> SessionEntries() const;
	void Clear();

private:
	mutable mutex lock_;
	idx_t current_query_id_ = 0;
	bool has_query_id_ = false;
	DecideStatsCollector last_query_;
	DecideStatsCollector session_total_;
};

//! Records stats into both the active DecideScopedStats (if any) and DecideSessionStats for `context`.
void DecideRecordEvalStats(ClientContext &context, const DecideEvalStats &stats);

//! Estimates token count from character length (chars / 4, minimum 1 when non-empty).
int64_t DecideEstimateTokensFromChars(size_t chars);

//! Normalizes backend name ("", "cpu", "cuda", "rocm", "mlx", "remote") to canonical display device.
string DecideNormalizeDeviceName(const string &backend);

//! Formats DecideEvalStats as a compact JSON object string for embedding in audit decisions JSON.
string DecideStatsToJson(const DecideEvalStats &stats);

//! Registers `anofox_decide_stats` and `decide_stats` table functions.
void RegisterDecideStats(ExtensionLoader &loader);

namespace detail {

template <class TF, class Fn, class = void>
struct HasToStringHook : std::false_type {};
template <class TF, class Fn>
struct HasToStringHook<TF, Fn, std::void_t<decltype(std::declval<TF &>().to_string = std::declval<Fn>())>>
    : std::true_type {};

template <class TF, class Fn, class = void>
struct HasGetMetricsHook : std::false_type {};
template <class TF, class Fn>
struct HasGetMetricsHook<TF, Fn, std::void_t<decltype(std::declval<TF &>().get_metrics = std::declval<Fn>())>>
    : std::true_type {};

template <class TF, class Fn, class = void>
struct HasProgressHook : std::false_type {};
template <class TF, class Fn>
struct HasProgressHook<TF, Fn, std::void_t<decltype(std::declval<TF &>().table_scan_progress = std::declval<Fn>())>>
    : std::true_type {};

template <class Metrics, class = void>
struct HasAddExtraInfo : std::false_type {};
template <class Metrics>
struct HasAddExtraInfo<
    Metrics, std::void_t<decltype(std::declval<Metrics &>().AddExtraInfo(std::declval<string>(), std::declval<string>()))>>
    : std::true_type {};

} // namespace detail

//! Populates OperatorMetrics extra info entries from DecideEvalStats using shape-based SFINAE.
template <class MetricsT>
void PopulateDecideExplainMetrics(MetricsT &metrics, const DecideEvalStats &stats) {
	if constexpr (detail::HasAddExtraInfo<MetricsT>::value) {
		metrics.AddExtraInfo("Model", stats.model_id.empty() ? string("(none)") : stats.model_id);
		metrics.AddExtraInfo("Device", stats.device.empty() ? string("CPU") : stats.device);
		metrics.AddExtraInfo("Model Calls",
		                     std::to_string(stats.batches) + " batches / " + std::to_string(stats.questions_total) +
		                         " questions / " + std::to_string(stats.questions_deduped) + " dedup hits");
		metrics.AddExtraInfo("Inference Time", StringUtil::Format("%.2f ms", stats.inference_ms));
		metrics.AddExtraInfo("HTTP Retries", std::to_string(stats.http_retries));
		metrics.AddExtraInfo("Tokens", std::to_string(stats.input_tokens) +
		                                   (stats.input_tokens_estimated ? " (est)" : "") + " in / " +
		                                   std::to_string(stats.output_tokens) + " out");
		metrics.AddExtraInfo("Estimated Cost",
		                     stats.has_cost ? StringUtil::Format("$%.6f", stats.cost_usd) : string("N/A"));
	} else {
		(void)metrics;
		(void)stats;
	}
}

//! Returns true if the compiled DuckDB TableFunction exposes the `get_metrics` EXPLAIN ANALYZE hook.
inline bool HasDecideGetMetricsSupport() {
#if defined(__has_include) && __has_include("duckdb/main/profiler/profiling_node.hpp")
	return detail::HasGetMetricsHook<TableFunction, std::nullptr_t>::value;
#else
	return false;
#endif
}

//! Attaches EXPLAIN (to_string), EXPLAIN ANALYZE (get_metrics), and optional progress hooks via SFINAE.
template <class ToStringFn, class GetMetricsFn, class ProgressFn = std::nullptr_t>
void AttachDecideExplainHooks(TableFunction &tf, ToStringFn to_string_fn, GetMetricsFn get_metrics_fn,
                              ProgressFn progress_fn = nullptr) {
	if constexpr (detail::HasToStringHook<TableFunction, ToStringFn>::value &&
	              !std::is_same<typename std::decay<ToStringFn>::type, std::nullptr_t>::value) {
		if (to_string_fn) {
			tf.to_string = to_string_fn;
		}
	} else {
		(void)to_string_fn;
	}
	if constexpr (detail::HasGetMetricsHook<TableFunction, GetMetricsFn>::value &&
	              !std::is_same<typename std::decay<GetMetricsFn>::type, std::nullptr_t>::value) {
		if (get_metrics_fn) {
			tf.get_metrics = get_metrics_fn;
		}
	} else {
		(void)get_metrics_fn;
	}
	if constexpr (detail::HasProgressHook<TableFunction, ProgressFn>::value &&
	              !std::is_same<typename std::decay<ProgressFn>::type, std::nullptr_t>::value) {
		if (progress_fn) {
			tf.table_scan_progress = progress_fn;
		}
	} else {
		(void)progress_fn;
	}
}

} // namespace anofox
} // namespace duckdb
