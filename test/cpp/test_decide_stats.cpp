#include "catch.hpp"
#include "anofox_decide_extension.hpp"
#include "decide_provider.hpp"
#include "decide_remote.hpp"
#include "decide_stats.hpp"

#include "duckdb.hpp"
#include "duckdb_compat.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"

#include <atomic>
#include <string>
#include <thread>
#include <vector>

using namespace duckdb;
using namespace duckdb::anofox;
using Catch::Matchers::Contains;

namespace {

class MockSystemOneServer {
public:
	explicit MockSystemOneServer(std::string response_body, int status = 200)
	    : response_body_(std::move(response_body)), status_(status) {
		svr_.Post("/decisions/v1/systemone",
		          [this](const duckdb_httplib_openssl::Request &, duckdb_httplib_openssl::Response &res) {
			          hits_++;
			          res.status = status_;
			          res.set_content(response_body_, "application/json");
		          });
		port_ = svr_.bind_to_any_port("127.0.0.1");
		thread_ = std::thread([this]() { svr_.listen_after_bind(); });
		svr_.wait_until_ready();
	}

	~MockSystemOneServer() {
		svr_.stop();
		if (thread_.joinable()) {
			thread_.join();
		}
	}

	int Port() const {
		return port_;
	}
	int Hits() const {
		return hits_.load();
	}

private:
	std::string response_body_;
	int status_;
	duckdb_httplib_openssl::Server svr_;
	std::thread thread_;
	std::atomic<int> hits_ {0};
	int port_ = 0;
};

struct StatsExtensionFallback : public Extension {
	void Load(ExtensionLoader &loader) override {
		RegisterDecideStats(loader);
	}
	std::string Name() override {
		return "anofox_decide_stats_test";
	}
	std::string Version() const override {
		return "0.1.0";
	}
};

struct StatsTestDB {
	DuckDB db;
	Connection con;

	StatsTestDB() : db(nullptr), con(db) {
		db.LoadStaticExtension<AnofoxDecideExtension>();
		auto check = con.Query("SELECT count(*) FROM duckdb_functions() WHERE function_name = 'decide_stats';");
		if (check && !check->HasError() && duckdb_compat::ResultValue(*check, 0, 0).GetValue<int64_t>() == 0) {
			db.LoadStaticExtension<StatsExtensionFallback>();
		}
	}

	auto Query(const std::string &sql) {
		auto res = con.Query(sql);
		INFO("SQL: " << sql << "\nError: " << (res->HasError() ? res->GetError() : ""));
		REQUIRE_FALSE(res->HasError());
		return res;
	}
};

template <class ResultT>
std::string CollectExplainText(ResultT &res) {
	std::string out;
	for (idx_t r = 0; r < res.RowCount(); r++) {
		for (idx_t c = 0; c < res.ColumnCount(); c++) {
			out += duckdb_compat::ResultValue(res, c, r).ToString();
			out += "\n";
		}
	}
	return out;
}

} // namespace

TEST_CASE("decide_table EXPLAIN makes 0 HTTP requests and EXPLAIN ANALYZE reports metrics",
          "[anofox_decide][decide_stats]") {
	const std::string mock_body = R"({
		"model": "mock-d1",
		"answers": {
			"q1": {"type": "noul", "noul": 0.91}
		},
		"usage": {
			"prompt_tokens": 42,
			"completion_tokens": 7,
			"cost": 0.000125
		}
	})";
	MockSystemOneServer server(mock_body);

	StatsTestDB tdb;
	tdb.Query("SET anofox_decide_allow_remote = true;");
	tdb.Query("CREATE SECRET mock_sec (TYPE anofox_decide, SERVICE 'liquid', API_KEY 'test-key', SCOPE '127.0.0.1');");
	tdb.Query("SELECT decide_register_model('mock-d1', 'liquid', MAP {'endpoint': 'http://127.0.0.1:" +
	          std::to_string(server.Port()) + "'});");

	auto explain_res = tdb.Query(
	    "EXPLAIN SELECT * FROM decide_table('I want a refund.', "
	    "'[{\"id\":\"q1\",\"kind\":\"binary\",\"instruction\":\"A refund is requested.\"}]', "
	    "model := 'mock-d1', local_only := false);");
	REQUIRE(server.Hits() == 0);
	const std::string explain_text = CollectExplainText(*explain_res);
	REQUIRE_THAT(explain_text, Contains("Model"));
	REQUIRE_THAT(explain_text, Contains("mock-d1"));
	REQUIRE_THAT(explain_text, Contains("Local Only"));

	auto analyze_res = tdb.Query(
	    "EXPLAIN (ANALYZE, FORMAT JSON) SELECT * FROM decide_table('I want a refund.', "
	    "'[{\"id\":\"q1\",\"kind\":\"binary\",\"instruction\":\"A refund is requested.\"}]', "
	    "model := 'mock-d1');");
	REQUIRE(server.Hits() == 1);
	const std::string analyze_text = CollectExplainText(*analyze_res);
	if (HasDecideGetMetricsSupport()) {
		REQUIRE_THAT(analyze_text, Contains("Model Calls"));
		REQUIRE_THAT(analyze_text, Contains("Inference Time"));
		REQUIRE_THAT(analyze_text, Contains("42 in / 7 out"));
		REQUIRE_THAT(analyze_text, Contains("$0.000125"));
	}
}

TEST_CASE("decide_stats() tracks scalar and table-function calls in last_query and session scopes",
          "[anofox_decide][decide_stats]") {
	StatsTestDB tdb;

	// Scalar call: decide_probability
	tdb.Query("SELECT decide_probability('The bill is wrong.', 'A refund is requested.', model := 'stub');");
	{
		auto stats = tdb.Query(
		    "SELECT scope, model, provider, device, batches, questions, dedup_hits, input_tokens, tokens_estimated, "
		    "cost_usd FROM decide_stats() ORDER BY scope, model;");
		REQUIRE(stats->RowCount() == 2);
		// Row 0: last_query, Row 1: session
		REQUIRE(duckdb_compat::ResultValue(*stats, 0, 0).ToString() == "last_query");
		REQUIRE(duckdb_compat::ResultValue(*stats, 1, 0).ToString() == "stub");
		REQUIRE(duckdb_compat::ResultValue(*stats, 4, 0).GetValue<int64_t>() == 1);
		REQUIRE(duckdb_compat::ResultValue(*stats, 5, 0).GetValue<int64_t>() == 1);
		REQUIRE(duckdb_compat::ResultValue(*stats, 8, 0).GetValue<bool>() == true);
		REQUIRE(duckdb_compat::ResultValue(*stats, 9, 0).GetValue<double>() == Approx(0.0));

		REQUIRE(duckdb_compat::ResultValue(*stats, 0, 1).ToString() == "session");
		REQUIRE(duckdb_compat::ResultValue(*stats, 4, 1).GetValue<int64_t>() == 1);
	}

	// Table function call: decide_table with 2 questions
	tdb.Query(
	    "SELECT * FROM decide_table('The bill is wrong.', "
	    "'[{\"id\":\"q1\",\"kind\":\"binary\",\"instruction\":\"A refund is requested.\"},"
	    "{\"id\":\"q2\",\"kind\":\"binary\",\"instruction\":\"Urgent.\"}]', model := 'stub');");
	{
		auto stats = tdb.Query(
		    "SELECT scope, batches, questions FROM decide_stats() ORDER BY scope;");
		REQUIRE(stats->RowCount() == 2);
		// last_query has 1 batch, 2 questions
		REQUIRE(duckdb_compat::ResultValue(*stats, 0, 0).ToString() == "last_query");
		REQUIRE(duckdb_compat::ResultValue(*stats, 1, 0).GetValue<int64_t>() == 1);
		REQUIRE(duckdb_compat::ResultValue(*stats, 2, 0).GetValue<int64_t>() == 2);
		// session has 2 batches, 3 questions total
		REQUIRE(duckdb_compat::ResultValue(*stats, 0, 1).ToString() == "session");
		REQUIRE(duckdb_compat::ResultValue(*stats, 1, 1).GetValue<int64_t>() == 2);
		REQUIRE(duckdb_compat::ResultValue(*stats, 2, 1).GetValue<int64_t>() == 3);
	}
}

TEST_CASE("DecideScopedStats and DecideStatsToJson capture batch deduplication",
          "[anofox_decide][decide_stats]") {
	StatsTestDB tdb;
	DecideModelEntry stub_entry;
	stub_entry.id = "stub";
	stub_entry.provider = "stub";
	stub_entry.mode = "test";

	DecideQuestion q;
	q.id = "q1";
	q.kind = "noul";
	q.instruction = "Is this urgent?";

	vector<DecideBatchRequest> reqs(3);
	for (auto &r : reqs) {
		r.entry = stub_entry;
		r.state = "Same text";
		r.questions = {q};
	}

	DecideScopedStats scope;
	auto answers = DecideEvaluateBatch(*tdb.con.context, reqs, "test_batch");
	REQUIRE(answers.size() == 3);

	const auto summary = scope.Summary();
	REQUIRE(summary.batches == 1);
	REQUIRE(summary.questions_total == 3);
	REQUIRE(summary.questions_deduped == 2);
	const std::string json = DecideStatsToJson(summary);
	REQUIRE_THAT(json, Contains("\"dedup_hits\":2"));
	REQUIRE_THAT(json, Contains("\"questions\":3"));
}
