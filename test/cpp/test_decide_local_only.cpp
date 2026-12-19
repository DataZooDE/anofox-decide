// Atomic local_only := true policy and per-query model revision pinning (issue #74):
// - local_only := true is enforced atomically against the exact registry entry used for inference,
//   before any provider setup, secret lookup, or network activity.
// - Each query pins the resolved model entry (provider, configuration, monotonic revision) on first
//   resolution so concurrent unregister/re-register between batches cannot silently mix models or
//   redirect an in-flight query to a hosted provider.
// - Prepared statements re-resolve on each EXECUTE (new query id) and reject a replaced hosted model
//   without sending any HTTP request.
#include "catch.hpp"
#include "anofox_decide_extension.hpp"
#include "decide_provider.hpp"

#include "duckdb.hpp"
#include "duckdb_compat.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"

#include <atomic>
#include <cmath>
#include <set>
#include <string>
#include <thread>

using namespace duckdb;
using namespace duckdb::anofox;
using Catch::Matchers::Contains;

namespace {

// Real loopback HTTP server that counts every POST request it receives.
class CountingRemoteServer {
public:
	CountingRemoteServer() {
		svr.Post("/v1/systemone",
		         [this](const duckdb_httplib_openssl::Request &, duckdb_httplib_openssl::Response &res) {
			         hits++;
			         res.status = 200;
			         res.set_content(
			             R"({"model":"remote-m","answers":{"q":{"type":"noul","noul":0.91},"c":{"type":"choice","choice":"b","probabilities":{"a":0.1,"b":0.9}}}})",
			             "application/json");
		         });
		port = svr.bind_to_any_port("127.0.0.1");
		thread = std::thread([this]() { svr.listen_after_bind(); });
		svr.wait_until_ready();
	}
	~CountingRemoteServer() {
		svr.stop();
		if (thread.joinable()) {
			thread.join();
		}
	}
	string Endpoint() const {
		return "http://127.0.0.1:" + std::to_string(port);
	}
	duckdb_httplib_openssl::Server svr;
	std::thread thread;
	std::atomic<int> hits {0};
	int port = 0;
};

template <class CONN>
auto StreamQueryImpl(CONN &c, const string &sql, int) -> decltype(c.Submit(sql)) {
	return c.Submit(sql);
}
template <class CONN>
auto StreamQueryImpl(CONN &c, const string &sql, long) -> decltype(c.SendQuery(sql)) {
	return c.SendQuery(sql);
}
unique_ptr<QueryResult> StreamQuery(Connection &c, const string &sql) {
	return StreamQueryImpl(c, sql, 0);
}

struct TwoConnDB {
	DuckDB db;
	Connection con1;
	Connection con2;

	TwoConnDB() : db(nullptr), con1(db), con2(db) {
		db.LoadStaticExtension<AnofoxDecideExtension>();
		Exec(con1, "SET threads = 1");
		Exec(con2, "SET threads = 1");
		Exec(con1, "SET anofox_decide_allow_remote = true");
		Exec(con2, "SET anofox_decide_allow_remote = true");
		Exec(con1, "CREATE SECRET (TYPE anofox_decide, API_KEY 'test-key')");
	}

	static void Exec(Connection &c, const string &sql) {
		auto r = c.Query(sql);
		if (r->HasError()) {
			FAIL(sql + " failed: " + r->GetError());
		}
	}

	static string ErrorOf(Connection &c, const string &sql) {
		auto r = c.Query(sql);
		return r->HasError() ? r->GetError() : "";
	}
};

} // namespace

TEST_CASE("local_only := true rejects remote models across all scoring functions with zero HTTP requests",
          "[anofox_decide][local_only]") {
	CountingRemoteServer server;
	TwoConnDB d;
	TwoConnDB::Exec(d.con1, "SELECT decide_register_model('hosted', 'systemone', MAP {'endpoint': '" +
	                            server.Endpoint() + "'})");
	TwoConnDB::Exec(d.con1, "SET anofox_decide_model = 'hosted'");

	const vector<pair<string, string>> calls = {
	    {"decide_probability", "SELECT decide_probability('s', 'q?', model := 'hosted', local_only := true)"},
	    {"decide_probability", "SELECT decide_probability('s', 'q?', local_only := true)"},
	    {"decide_choice", "SELECT decide_choice('s', 'q?', ['a','b'], model := 'hosted', local_only := true)"},
	    {"decide_choice", "SELECT decide_choice('s', 'q?', ['a','b'], local_only := true)"},
	    {"decide_choice_distribution",
	     "SELECT decide_choice_distribution('s', 'q?', ['a','b'], model := 'hosted', local_only := true)"},
	    {"decide_choice_distribution", "SELECT decide_choice_distribution('s', 'q?', ['a','b'], local_only := true)"},
	    {"decide_score", "SELECT decide_score('s', 'q?', ['low','high'], model := 'hosted', local_only := true)"},
	    {"decide_score", "SELECT decide_score('s', 'q?', ['low','high'], local_only := true)"},
	    {"decide_decision", "SELECT decide_decision('s', 'q?', 0.5, model := 'hosted', local_only := true)"},
	    {"decide_decision", "SELECT decide_decision('s', 'q?', 0.5, local_only := true)"},
	    {"decide_many",
	     "SELECT decide_many('s', '[{\"id\":\"q\",\"kind\":\"binary\",\"instruction\":\"q?\"}]', model := 'hosted', "
	     "local_only := true)"},
	    {"decide_many",
	     "SELECT decide_many('s', '[{\"id\":\"q\",\"kind\":\"binary\",\"instruction\":\"q?\"}]', local_only := true)"},
	    {"decide_answers",
	     "SELECT decide_answers('s', '[{\"id\":\"q\",\"kind\":\"binary\",\"instruction\":\"q?\"}]', model := 'hosted', "
	     "local_only := true)"},
	    {"decide_answers",
	     "SELECT decide_answers('s', '[{\"id\":\"q\",\"kind\":\"binary\",\"instruction\":\"q?\"}]', local_only := true)"},
	    {"decide_table",
	     "SELECT * FROM decide_table('s', '[{\"id\":\"q\",\"kind\":\"binary\",\"instruction\":\"q?\"}]', "
	     "model := 'hosted', local_only := true)"},
	    {"decide_table",
	     "SELECT * FROM decide_table('s', '[{\"id\":\"q\",\"kind\":\"binary\",\"instruction\":\"q?\"}]', "
	     "local_only := true)"},
	    {"decide_table",
	     "SELECT dt.* FROM (VALUES ('s')) t(body), LATERAL (SELECT * FROM decide_table(t.body, "
	     "'[{\"id\":\"q\",\"kind\":\"binary\",\"instruction\":\"q?\"}]', model := 'hosted', local_only := true)) dt"},
	    {"decide_table",
	     "SELECT dt.* FROM (VALUES ('s')) t(body), LATERAL (SELECT * FROM decide_table(t.body, "
	     "'[{\"id\":\"q\",\"kind\":\"binary\",\"instruction\":\"q?\"}]', local_only := true)) dt"},
	};

	for (auto &tc : calls) {
		const string err = TwoConnDB::ErrorOf(d.con1, tc.second);
		INFO(tc.second);
		REQUIRE_THAT(err, Contains(tc.first));
		REQUIRE_THAT(err, Contains("local_only"));
		REQUIRE_THAT(err, Contains("systemone"));
	}
	REQUIRE(server.hits.load() == 0);

	// Unchanged behavior when remote inference is permitted (omitted or local_only := false).
	auto ok1 = d.con1.Query("SELECT decide_probability('s', 'q?', model := 'hosted')");
	REQUIRE(!ok1->HasError());
	REQUIRE(DoubleValue::Get(duckdb_compat::ResultValue(*ok1, 0, 0)) == Approx(0.91));
	REQUIRE(server.hits.load() == 1);

	auto ok2 = d.con1.Query("SELECT decide_probability('s', 'q?', model := 'hosted', local_only := false)");
	REQUIRE(!ok2->HasError());
	REQUIRE(DoubleValue::Get(duckdb_compat::ResultValue(*ok2, 0, 0)) == Approx(0.91));
	REQUIRE(server.hits.load() == 2);
}

TEST_CASE("Prepared query with local_only := true rejects hosted replacement before execution and missing ids",
          "[anofox_decide][local_only]") {
	CountingRemoteServer server;
	TwoConnDB d;
	TwoConnDB::Exec(d.con1, "SELECT decide_register_model('swap-m', 'stub')");

	TwoConnDB::Exec(
	    d.con1,
	    "PREPARE p_dist AS SELECT decide_choice_distribution($1, 'Which?', ['a','b'], model := 'swap-m', local_only := true)");
	TwoConnDB::Exec(
	    d.con1,
	    "PREPARE p_const AS SELECT decide_probability('fixed', 'q?', model := 'swap-m', local_only := true)");

	// First EXECUTE succeeds against the stub model.
	auto r1 = d.con1.Query("EXECUTE p_dist('hello')");
	REQUIRE(!r1->HasError());
	auto c1 = d.con1.Query("EXECUTE p_const");
	REQUIRE(!c1->HasError());
	REQUIRE(DoubleValue::Get(duckdb_compat::ResultValue(*c1, 0, 0)) == Approx(0.5));

	// Another connection unregisters 'swap-m' -> missing-id error on next EXECUTE.
	TwoConnDB::Exec(d.con2, "SELECT decide_unregister_model('swap-m')");
	REQUIRE_THAT(TwoConnDB::ErrorOf(d.con1, "EXECUTE p_dist('hello')"), Contains("not registered"));
	REQUIRE_THAT(TwoConnDB::ErrorOf(d.con1, "EXECUTE p_const"), Contains("not registered"));

	// Another connection re-registers 'swap-m' as a hosted remote model.
	TwoConnDB::Exec(d.con2, "SELECT decide_register_model('swap-m', 'systemone', MAP {'endpoint': '" +
	                            server.Endpoint() + "'})");

	// Next EXECUTE rejects the hosted replacement atomically with ZERO HTTP requests.
	const string err_dist = TwoConnDB::ErrorOf(d.con1, "EXECUTE p_dist('hello')");
	REQUIRE_THAT(err_dist, Contains("local_only"));
	const string err_const = TwoConnDB::ErrorOf(d.con1, "EXECUTE p_const");
	REQUIRE_THAT(err_const, Contains("local_only"));
	REQUIRE(server.hits.load() == 0);
}

TEST_CASE("Replacing a model with a hosted provider between batches never calls the hosted provider",
          "[anofox_decide][local_only]") {
	CountingRemoteServer server;
	TwoConnDB d;
	TwoConnDB::Exec(d.con1, "SELECT decide_register_model('batch-m', 'stub')");
	// 5000 rows forces at least 3 standard DuckDB chunks (2048 rows each).
	TwoConnDB::Exec(d.con1, "CREATE TABLE rows AS SELECT 'row-' || i::VARCHAR AS body FROM range(5000) t(i)");

	auto stream = StreamQuery(
	    d.con1,
	    "SELECT decide_choice_distribution(body, 'Which?', ['a','b'], model := 'batch-m', local_only := true) FROM rows");
	REQUIRE(!stream->HasError());

	// Fetch first chunk (pins 'batch-m' at its stub revision for this query).
	auto chunk1 = stream->Fetch();
	REQUIRE(chunk1 != nullptr);
	REQUIRE(chunk1->size() > 0);
	idx_t total_rows = chunk1->size();

	// Between batches, connection 2 replaces 'batch-m' with a hosted remote model.
	TwoConnDB::Exec(d.con2, "SELECT decide_unregister_model('batch-m')");
	TwoConnDB::Exec(d.con2, "SELECT decide_register_model('batch-m', 'systemone', MAP {'endpoint': '" +
	                            server.Endpoint() + "'})");

	// Drain remaining chunks of the in-flight query: must keep using the pinned stub entry and make 0 HTTP calls.
	while (auto chunk = stream->Fetch()) {
		if (chunk->size() == 0) {
			break;
		}
		total_rows += chunk->size();
	}
	REQUIRE(!stream->HasError());
	REQUIRE(total_rows == 5000);
	REQUIRE(server.hits.load() == 0);

	// A new query after the swap sees the new hosted registration and rejects it immediately.
	const string next_err = TwoConnDB::ErrorOf(
	    d.con1,
	    "SELECT decide_choice_distribution('x', 'Which?', ['a','b'], model := 'batch-m', local_only := true)");
	REQUIRE_THAT(next_err, Contains("local_only"));
	REQUIRE(server.hits.load() == 0);
}

TEST_CASE("Pinned revision consistency prevents a query from silently mixing model revisions between batches",
          "[anofox_decide][local_only]") {
	TwoConnDB d;
	// Revision 1: stub with Platt calibration (2.0, +1.5) -> sigmoid(1.5) ~= 0.8176
	TwoConnDB::Exec(d.con1, "SELECT decide_register_model('rev-m', 'stub', '', '', '', MAP {'calibration': 'platt:2.0,1.5'})");
	TwoConnDB::Exec(d.con1, "CREATE TABLE rows AS SELECT 'row-' || i::VARCHAR AS body FROM range(5000) t(i)");

	auto stream = StreamQuery(
	    d.con1, "SELECT decide_probability(body, 'q?', model := 'rev-m', local_only := true) FROM rows");
	REQUIRE(!stream->HasError());

	auto chunk1 = stream->Fetch();
	REQUIRE(chunk1 != nullptr);
	REQUIRE(chunk1->size() > 0);
	const double first_p = DoubleValue::Get(chunk1->GetValue(0, 0));
	REQUIRE(first_p > 0.7);

	// Between batches, connection 2 replaces 'rev-m' with a different calibration -> sigmoid(-1.5) ~= 0.1824.
	TwoConnDB::Exec(d.con2, "SELECT decide_unregister_model('rev-m')");
	TwoConnDB::Exec(d.con2, "SELECT decide_register_model('rev-m', 'stub', '', '', '', MAP {'calibration': 'platt:2.0,-1.5'})");

	idx_t total_rows = chunk1->size();
	while (auto chunk = stream->Fetch()) {
		if (chunk->size() == 0) {
			break;
		}
		for (idx_t r = 0; r < chunk->size(); r++) {
			REQUIRE(DoubleValue::Get(chunk->GetValue(0, r)) == Approx(first_p));
		}
		total_rows += chunk->size();
	}
	REQUIRE(!stream->HasError());
	REQUIRE(total_rows == 5000);

	// The next query sees the new revision (~0.1824).
	auto next = d.con1.Query("SELECT decide_probability('x', 'q?', model := 'rev-m', local_only := true)");
	REQUIRE(!next->HasError());
	REQUIRE(DoubleValue::Get(duckdb_compat::ResultValue(*next, 0, 0)) < 0.3);
}

TEST_CASE("Real local ONNX/GGML fixture succeeds with local_only := true and rejects hosted swap",
          "[anofox_decide][local_only]") {
	CountingRemoteServer server;
	TwoConnDB d;
	TwoConnDB::Exec(d.con1, "SELECT decide_register_model('tiny-pin', 'local', 'test/fixtures/julia1_tiny.onnx', "
	                            "'test/fixtures/tiny_tokenizer.json')");

	auto r = d.con1.Query(
	    "SELECT decide_choice_distribution('Customer wants a refund.', 'Primary issue?', ['billing', 'other'], "
	    "model := 'tiny-pin', local_only := true)");
	REQUIRE(!r->HasError());
	REQUIRE(!duckdb_compat::ResultValue(*r, 0, 0).IsNull());
	REQUIRE(server.hits.load() == 0);

	// Swap to hosted remote model -> rejected immediately with 0 HTTP requests.
	TwoConnDB::Exec(d.con2, "SELECT decide_unregister_model('tiny-pin')");
	TwoConnDB::Exec(d.con2, "SELECT decide_register_model('tiny-pin', 'systemone', MAP {'endpoint': '" +
	                            server.Endpoint() + "'})");
	REQUIRE_THAT(TwoConnDB::ErrorOf(
	                 d.con1,
	                 "SELECT decide_choice_distribution('Customer wants a refund.', 'Primary issue?', "
	                 "['billing', 'other'], model := 'tiny-pin', local_only := true)"),
	             Contains("local_only"));
	REQUIRE(server.hits.load() == 0);
}
