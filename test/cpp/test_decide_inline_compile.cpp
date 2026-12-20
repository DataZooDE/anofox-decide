#include "catch.hpp"
#include "anofox_decide_extension.hpp"
#include "decide_inline_compile.hpp"
#include "decide_peg_dialect.hpp"
#include "decide_provider.hpp"
#include "decide_stats.hpp"

#include "duckdb.hpp"
#include "duckdb_compat.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"

#include <atomic>
#include <string>
#include <thread>

using namespace duckdb;
using namespace duckdb::anofox;
using Catch::Matchers::Contains;

namespace {

class MockInlineSystemOneServer {
public:
	explicit MockInlineSystemOneServer(std::function<std::string(const std::string &)> handler)
	    : handler_(std::move(handler)) {
		svr_.Post("/decisions/v1/systemone",
		          [this](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
			          hits_++;
			          res.status = 200;
			          res.set_content(handler_(req.body), "application/json");
		          });
		port_ = svr_.bind_to_any_port("127.0.0.1");
		thread_ = std::thread([this]() { svr_.listen_after_bind(); });
		svr_.wait_until_ready();
	}

	~MockInlineSystemOneServer() {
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
	void ResetHits() {
		hits_ = 0;
	}

private:
	std::function<std::string(const std::string &)> handler_;
	duckdb_httplib_openssl::Server svr_;
	std::thread thread_;
	std::atomic<int> hits_ {0};
	int port_ = 0;
};

struct InlineCompileTestDB {
	DuckDB db;
	Connection con;

	InlineCompileTestDB() : db(nullptr), con(db) {
		db.LoadStaticExtension<AnofoxDecideExtension>();
		REQUIRE(!con.Query(
		               "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, order_date DATE, freight DOUBLE, ship_country VARCHAR);"
		               "INSERT INTO orders VALUES "
		               "(1, DATE '1997-03-14', 32.38, 'Germany'),"
		               "(2, DATE '1997-04-17', 140.51, 'Austria'),"
		               "(3, DATE '1997-08-20', 76.83, 'Germany'),"
		               "(4, DATE '1998-01-12', 95.00, 'Germany');"
		               "CREATE TABLE tickets (id INTEGER PRIMARY KEY, channel VARCHAR, text VARCHAR);"
		               "COMMENT ON COLUMN tickets.text IS 'Customer support message body';"
		               "INSERT INTO tickets VALUES "
		               "(1, 'email', 'Please refund my duplicate charge immediately'),"
		               "(2, 'chat', 'How do I export a CSV report?');")
		             ->HasError());
	}
};

} // namespace

TEST_CASE("decide_compile_sql resolves structured WHERE DECIDE into pure SQL with 0 per-row calls",
          "[anofox_decide][decide_inline_compile]") {
	// Mock server returns high probability (0.92) for structured predicates matching Germany/1997/50
	MockInlineSystemOneServer server([](const std::string &body) {
		if (body.find("\"col_") != std::string::npos) {
			return R"JSON({"model":"mock_inline","answers":{"col_0":{"type":"choice","choice":"orders.ship_country (VARCHAR, text/prose column)","probabilities":{"orders.ship_country (VARCHAR, text/prose column)":0.9,"MULTI_COLUMN_ROW (multiple columns combined)":0.1}}},"usage":{"prompt_tokens":10,"completion_tokens":2}})JSON";
		}
		return R"({"model":"mock_inline","answers":{"struct_0":{"type":"noul","noul":0.05},"struct_1":{"type":"noul","noul":0.92},"struct_2":{"type":"noul","noul":0.92},"struct_3":{"type":"noul","noul":0.92}},"usage":{"prompt_tokens":20,"completion_tokens":3}})";
	});

	InlineCompileTestDB tdb;
	REQUIRE(!tdb.con.Query("SET anofox_decide_allow_remote = true")->HasError());
	REQUIRE(!tdb.con.Query("CREATE SECRET mock_sec (TYPE anofox_decide, SERVICE 'liquid', API_KEY 'test-key', SCOPE '127.0.0.1')")->HasError());
	const string url = "http://127.0.0.1:" + std::to_string(server.Port());
	REQUIRE(!tdb.con
	             .Query("SELECT decide_register_model('mock_inline', 'liquid', MAP {'endpoint': '" + url + "'})")
	             ->HasError());

	// 1. EXPLAIN must make 0 HTTP calls
	server.ResetHits();
	auto exp_res = tdb.con.Query(
	    "EXPLAIN SELECT * FROM decide_compile_sql("
	    "$$SELECT order_id, freight FROM orders WHERE DECIDE 'orders shipped to Germany in 1997 with freight over 50'$$, "
	    "model := 'mock_inline')");
	REQUIRE(!exp_res->HasError());
	CHECK(server.Hits() == 0);

	// 2. Actual compile_sql resolves structured predicates into pure SQL
	auto res = tdb.con.Query(
	    "SELECT sql, status, bind_ok, decisions FROM decide_compile_sql("
	    "$$SELECT order_id, freight FROM orders WHERE DECIDE 'orders shipped to Germany in 1997 with freight over 50'$$, "
	    "model := 'mock_inline')");
	INFO("Error: " << (res->HasError() ? res->GetError() : ""));
	REQUIRE(!res->HasError());
	auto chunk = res->Fetch();
	REQUIRE(chunk);
	REQUIRE(chunk->size() == 1);
	const string compiled_sql = chunk->GetValue(0, 0).ToString();
	CHECK(chunk->GetValue(1, 0).ToString() == "ok");
	CHECK(chunk->GetValue(2, 0).GetValue<bool>() == true);
	CHECK_THAT(compiled_sql, Contains("ship_country"));
	CHECK_THAT(compiled_sql, Contains("'Germany'"));
	CHECK_THAT(compiled_sql, Contains("1997-01-01"));
	CHECK_THAT(compiled_sql, !Contains("anofox_decide_probability"));
	CHECK_THAT(chunk->GetValue(3, 0).ToString(), Contains("\"metrics\""));
}

TEST_CASE("decide_compile_sql resolves semantic WHERE/SCORE without ON to concrete column tickets.text",
          "[anofox_decide][decide_inline_compile]") {
	InlineCompileTestDB tdb;

	// With stub, option 0 is chosen for choice; let's test explicit ON and omitted ON
	auto res_on = tdb.con.Query(
	    "SELECT sql, status, bind_ok FROM decide_compile_sql("
	    "$$SELECT id, text FROM tickets WHERE DECIDE 'customer requests a refund' ON text > 0.75 "
	    "ORDER BY DECIDE SCORE 'how frustrated is the writer' ON text ['calm', 'frustrated', 'angry'] DESC$$, "
	    "model := 'stub')");
	REQUIRE(!res_on->HasError());
	auto chunk_on = res_on->Fetch();
	REQUIRE(chunk_on);
	CHECK(chunk_on->GetValue(1, 0).ToString() == "ok");
	CHECK(chunk_on->GetValue(2, 0).GetValue<bool>() == true);
	const string sql_on = chunk_on->GetValue(0, 0).ToString();
	CHECK_THAT(sql_on, Contains("anofox_decide_probability(\"text\", 'customer requests a refund'"));
	CHECK_THAT(sql_on, Contains("anofox_decide_score(\"text\", 'how frustrated is the writer'"));

	// Without ON: resolves to concrete column (never opaque row_state(*))
	auto res_no_on = tdb.con.Query(
	    "SELECT sql, status, bind_ok FROM decide_compile_sql("
	    "$$SELECT id, text FROM tickets WHERE DECIDE 'customer requests a refund' > 0.75$$, "
	    "model := 'stub')");
	REQUIRE(!res_no_on->HasError());
	auto chunk_no_on = res_no_on->Fetch();
	REQUIRE(chunk_no_on);
	CHECK(chunk_no_on->GetValue(1, 0).ToString() == "ok");
	CHECK(chunk_no_on->GetValue(2, 0).GetValue<bool>() == true);
	const string sql_no_on = chunk_no_on->GetValue(0, 0).ToString();
	CHECK_THAT(sql_no_on, Contains("tickets."));
	CHECK_THAT(sql_no_on, !Contains("row_state(*)"));
}

TEST_CASE("decide_compile_query executes inline DECIDE directly via bind_replace",
          "[anofox_decide][decide_inline_compile]") {
	InlineCompileTestDB tdb;
	auto res = tdb.con.Query(
	    "SELECT id FROM decide_compile_query("
	    "$$SELECT id, DECIDE CHOICE 'team' ON text ['billing', 'defect', 'other'] AS team FROM tickets ORDER BY id$$, "
	    "model := 'stub')");
	INFO("Error: " << (res->HasError() ? res->GetError() : ""));
	REQUIRE(!res->HasError());
	auto chunk = res->Fetch();
	REQUIRE(chunk);
	CHECK(chunk->size() == 2);
}

TEST_CASE("decide_compile_sql rejects non-SELECT, multi-statement, and local_only remote models",
          "[anofox_decide][decide_inline_compile]") {
	InlineCompileTestDB tdb;

	auto res_ddl = tdb.con.Query("SELECT status, bind_ok FROM decide_compile_sql('DROP TABLE tickets', model := 'stub')");
	REQUIRE(!res_ddl->HasError());
	auto c1 = res_ddl->Fetch();
	CHECK(c1->GetValue(0, 0).ToString() == "bind_error");
	CHECK(c1->GetValue(1, 0).GetValue<bool>() == false);

	auto res_multi = tdb.con.Query("SELECT status, bind_ok FROM decide_compile_sql('SELECT 1; SELECT 2', model := 'stub')");
	REQUIRE(!res_multi->HasError());
	auto c2 = res_multi->Fetch();
	CHECK(c2->GetValue(0, 0).ToString() == "bind_error");
	CHECK(c2->GetValue(1, 0).GetValue<bool>() == false);

	REQUIRE(!tdb.con.Query("SET anofox_decide_allow_remote = true")->HasError());
	REQUIRE(!tdb.con.Query("SELECT decide_register_model('remote_m', 'liquid')")->HasError());
	auto res_local = tdb.con.Query(
	    "SELECT * FROM decide_compile_sql($$SELECT id FROM tickets WHERE DECIDE 'refund' > 0.5$$, "
	    "model := 'remote_m', local_only := true)");
	CHECK(res_local->HasError());
}

TEST_CASE("DECIDE SQL (...) and inline DECIDE PEG syntax work end-to-end when PEG dialect is active",
          "[anofox_decide][decide_inline_compile]") {
	if (!HasDecidePegDialectSupport()) {
		SUCCEED("PEG DialectExtension not present on this DuckDB line");
		return;
	}
	InlineCompileTestDB tdb;
	REQUIRE(!tdb.con.Query("SET current_dialect = 'decide'")->HasError());
	REQUIRE(!tdb.con.Query("SET anofox_decide_model = 'stub'")->HasError());

	auto res = tdb.con.Query(
	    "DECIDE SQL (SELECT id, text FROM tickets WHERE DECIDE 'customer requests a refund' ON text > 0.75)");
	INFO("Error: " << (res->HasError() ? res->GetError() : ""));
	REQUIRE(!res->HasError());
	auto chunk = res->Fetch();
	REQUIRE(chunk);
	REQUIRE(chunk->size() == 1);
	CHECK(chunk->GetValue(1, 0).ToString() == "ok");
	CHECK(chunk->GetValue(6, 0).GetValue<bool>() == true);
	CHECK_THAT(chunk->GetValue(0, 0).ToString(),
	           Contains("anofox_decide_probability(\"text\", 'customer requests a refund')"));

	// Direct execution without DECIDE SQL (...) wrapper
	auto res_exec = tdb.con.Query(
	    "SELECT id, DECIDE CHOICE 'which team' ON text ['billing', 'defect', 'other'] AS team FROM tickets ORDER BY id");
	REQUIRE(!res_exec->HasError());
	auto c_exec = res_exec->Fetch();
	REQUIRE(c_exec);
	CHECK(c_exec->size() == 2);
}

TEST_CASE("Inline DECIDE ON expr in projection & predicate, thousands numbers, subqueries, and EXPLAIN ANALYZE metrics",
          "[anofox_decide][decide_inline_compile]") {
	InlineCompileTestDB tdb;

	// P0 #1: DECIDE '...' ON <expr> in SELECT projection must emit anofox_decide_probability, not bare column
	auto proj_res = tdb.con.Query(
	    "SELECT sql, status, bind_ok FROM decide_compile_sql("
	    "$$SELECT id, DECIDE 'mentions duplicate charge' ON text AS p_dup FROM tickets$$, model := 'stub')");
	REQUIRE(!proj_res->HasError());
	auto pc = proj_res->Fetch();
	REQUIRE(pc);
	CHECK(pc->GetValue(1, 0).ToString() == "ok");
	CHECK(pc->GetValue(2, 0).GetValue<bool>() == true);
	CHECK_THAT(pc->GetValue(0, 0).ToString(), Contains("anofox_decide_probability(\"text\""));

	// P0 #2: WHERE DECIDE '...' ON <expr> (without threshold) must emit >= 0.5
	auto pred_res = tdb.con.Query(
	    "SELECT sql, status, bind_ok FROM decide_compile_sql("
	    "$$SELECT id FROM tickets WHERE DECIDE 'mentions duplicate charge' ON text$$, model := 'stub')");
	REQUIRE(!pred_res->HasError());
	auto prc = pred_res->Fetch();
	REQUIRE(prc);
	CHECK(prc->GetValue(1, 0).ToString() == "ok");
	CHECK(prc->GetValue(2, 0).GetValue<bool>() == true);
	CHECK_THAT(prc->GetValue(0, 0).ToString(), Contains("anofox_decide_probability(\"text\""));
	CHECK_THAT(prc->GetValue(0, 0).ToString(), Contains(">= "));
	CHECK_THAT(prc->GetValue(0, 0).ToString(), Contains("0.5"));

	// P0 #4: Thousands-separated number "1,500" must compile to > 1500 (not > 1)
	MockInlineSystemOneServer server([](const std::string &body) {
		if (body.find("\"col_") != std::string::npos) {
			return R"JSON({"model":"mock_m","answers":{"col_0":{"type":"choice","choice":"orders.ship_country (VARCHAR, text/prose column)","probabilities":{"orders.ship_country (VARCHAR, text/prose column)":0.9,"MULTI_COLUMN_ROW (multiple columns combined)":0.1}}},"usage":{"prompt_tokens":10,"completion_tokens":2}})JSON";
		}
		return R"JSON({"model":"mock_m","answers":{"struct_0":{"type":"noul","noul":0.05},"struct_1":{"type":"noul","noul":0.95}},"usage":{"prompt_tokens":20,"completion_tokens":3,"cost":0.001}})JSON";
	});
	REQUIRE(!tdb.con.Query("SET anofox_decide_allow_remote = true")->HasError());
	REQUIRE(!tdb.con.Query("CREATE SECRET mock_sec2 (TYPE anofox_decide, SERVICE 'liquid', API_KEY 'k', SCOPE '127.0.0.1')")->HasError());
	REQUIRE(!tdb.con.Query("SELECT decide_register_model('mock_m', 'liquid', MAP {'endpoint': 'http://127.0.0.1:" +
	                       std::to_string(server.Port()) + "'})")->HasError());

	auto num_res = tdb.con.Query(
	    "SELECT sql, status, bind_ok FROM decide_compile_sql("
	    "$$SELECT order_id FROM orders WHERE DECIDE 'freight over 1,500'$$, model := 'mock_m')");
	REQUIRE(!num_res->HasError());
	auto nc = num_res->Fetch();
	REQUIRE(nc);
	CHECK(nc->GetValue(1, 0).ToString() == "ok");
	CHECK(nc->GetValue(2, 0).GetValue<bool>() == true);
	CHECK_THAT(nc->GetValue(0, 0).ToString(), Contains("1500"));

	// P0 #3: EXPLAIN (ANALYZE, FORMAT JSON) on BOTH decide_compile_sql and decide_sql emits full metrics
	auto collect_text = [](QueryResult &r) {
		string out;
		while (auto ch = r.Fetch()) {
			for (idx_t row = 0; row < ch->size(); row++) {
				for (idx_t col = 0; col < ch->ColumnCount(); col++) {
					out += ch->GetValue(col, row).ToString() + "\n";
				}
			}
		}
		return out;
	};

	auto ea_compile = tdb.con.Query(
	    "EXPLAIN (ANALYZE, FORMAT JSON) SELECT * FROM decide_compile_sql("
	    "$$SELECT order_id FROM orders WHERE DECIDE 'freight over 1,500'$$, model := 'mock_m')");
	REQUIRE(!ea_compile->HasError());
	const string ea_compile_txt = collect_text(*ea_compile);
	if (HasDecideGetMetricsSupport()) {
		CHECK_THAT(ea_compile_txt, Contains("Model Calls"));
		CHECK_THAT(ea_compile_txt, Contains("Inference Time"));
		CHECK_THAT(ea_compile_txt, Contains("Tokens"));
		CHECK_THAT(ea_compile_txt, Contains("Device"));
		CHECK_THAT(ea_compile_txt, Contains("Estimated Cost"));
	}

	auto ea_sql = tdb.con.Query(
	    "EXPLAIN (ANALYZE, FORMAT JSON) SELECT * FROM decide_sql("
	    "$$Count orders$$, $$FROM orders SELECT ?agg[COUNT, MAX](order_id)$$, model := 'stub', verify := false)");
	REQUIRE(!ea_sql->HasError());
	const string ea_sql_txt = collect_text(*ea_sql);
	if (HasDecideGetMetricsSupport()) {
		CHECK_THAT(ea_sql_txt, Contains("Model Calls"));
		CHECK_THAT(ea_sql_txt, Contains("Inference Time"));
		CHECK_THAT(ea_sql_txt, Contains("Tokens"));
		CHECK_THAT(ea_sql_txt, Contains("Device"));
		CHECK_THAT(ea_sql_txt, Contains("Estimated Cost"));
	}

	// P1 #9: SubqueryExpression & FROM (SELECT ...) subquery & JOIN ON error
	auto sub_expr_res = tdb.con.Query(
	    "SELECT sql, status, bind_ok FROM decide_compile_sql("
	    "$$SELECT id FROM tickets WHERE id IN (SELECT id FROM tickets WHERE DECIDE 'refund' ON text > 0.5)$$, model := 'stub')");
	REQUIRE(!sub_expr_res->HasError());
	auto sec = sub_expr_res->Fetch();
	CHECK(sec->GetValue(1, 0).ToString() == "ok");
	CHECK(sec->GetValue(2, 0).GetValue<bool>() == true);
	CHECK_THAT(sec->GetValue(0, 0).ToString(), Contains("anofox_decide_probability"));

	auto from_sub_res = tdb.con.Query(
	    "SELECT sql, status, bind_ok FROM decide_compile_sql("
	    "$$SELECT sub.text FROM (SELECT text FROM tickets) AS sub WHERE DECIDE 'refund' > 0.5$$, model := 'stub')");
	REQUIRE(!from_sub_res->HasError());
	auto fsc = from_sub_res->Fetch();
	CHECK(fsc->GetValue(1, 0).ToString() == "ok");
	CHECK(fsc->GetValue(2, 0).GetValue<bool>() == true);

	auto join_on_res = tdb.con.Query(
	    "SELECT status, bind_ok FROM decide_compile_sql("
	    "$$SELECT t.id FROM tickets t JOIN orders o ON DECIDE 'same' > 0.5$$, model := 'stub')");
	REQUIRE(!join_on_res->HasError());
	auto joc = join_on_res->Fetch();
	CHECK(joc->GetValue(0, 0).ToString() == "bind_error");
	CHECK(joc->GetValue(1, 0).GetValue<bool>() == false);
}
