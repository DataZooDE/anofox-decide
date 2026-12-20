#include "catch.hpp"
#include "anofox_decide_extension.hpp"
#include "decide_map.hpp"
#include "decide_provider.hpp"
#include "decide_sql_catalog.hpp"
#include "decide_stats.hpp"

#include "duckdb.hpp"
#include "duckdb_compat.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"

#include <atomic>
#include <cmath>
#include <string>
#include <thread>
#include <vector>

using namespace duckdb;
using namespace duckdb::anofox;
using Catch::Matchers::Contains;

namespace {

class MockSystemOneMapServer {
public:
	explicit MockSystemOneMapServer(std::function<std::string(const std::string &)> handler)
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

	~MockSystemOneMapServer() {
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
	std::function<std::string(const std::string &)> handler_;
	duckdb_httplib_openssl::Server svr_;
	std::thread thread_;
	std::atomic<int> hits_ {0};
	int port_ = 0;
};

struct MapTestDB {
	DuckDB db;
	Connection con;

	MapTestDB() : db(nullptr), con(db) {
		db.LoadStaticExtension<AnofoxDecideExtension>();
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

TEST_CASE("Hungarian 1-to-1 bipartite assignment resolves conflicts", "[anofox_decide][decide_map]") {
	// 2 source columns, 2 target columns + 2 NONE dummy slots (cols 2, 3)
	// Source 0 strongly prefers target 0 (0.90), target 1 (0.05), NONE (0.05)
	// Source 1 slightly prefers target 0 (0.50), target 1 (0.45), NONE (0.05)
	// Optimal 1-to-1: Source 0 -> Target 0 (0.90), Source 1 -> Target 1 (0.45), total = 1.35
	// (vs Source 1 -> Target 0 + Source 0 -> Target 1 = 0.55)
	vector<vector<double>> probs = {
	    {0.90, 0.05, 0.05},
	    {0.50, 0.45, 0.05},
	};
	auto assignment = SolveHungarianMapAssignment(probs);
	REQUIRE(assignment.size() == 2);
	REQUIRE(assignment[0] == 0);
	REQUIRE(assignment[1] == 1);

	// When NONE is higher than any compatible target, route to NONE (-1)
	vector<vector<double>> none_probs = {
	    {0.10, 0.10, 0.80},
	    {0.85, 0.10, 0.05},
	};
	auto none_assign = SolveHungarianMapAssignment(none_probs);
	REQUIRE(none_assign.size() == 2);
	REQUIRE(none_assign[0] == -1);
	REQUIRE(none_assign[1] == 0);
}

TEST_CASE("Type and ENUM-overlap log-prior boosts compatible targets", "[anofox_decide][decide_map]") {
	DecideSqlColumn src_date;
	src_date.name = "Lieferdatum";
	src_date.type_name = "VARCHAR";
	src_date.category = "string";
	src_date.sample_values = {"2026-03-14", "18.03.2026", "2026-03-22"};

	DecideSqlColumn src_curr;
	src_curr.name = "Waehrung";
	src_curr.type_name = "VARCHAR";
	src_curr.category = "string";
	src_curr.sample_values = {"EUR", "USD", "GBP"};

	DecideSqlColumn tgt_date;
	tgt_date.name = "ship_date";
	tgt_date.type_name = "DATE";
	tgt_date.category = "temporal";

	DecideSqlColumn tgt_amt;
	tgt_amt.name = "total_amount";
	tgt_amt.type_name = "DOUBLE";
	tgt_amt.category = "numeric";

	DecideSqlColumn tgt_curr;
	tgt_curr.name = "currency";
	tgt_curr.type_name = "ENUM('EUR', 'USD', 'GBP')";
	tgt_curr.category = "string";
	tgt_curr.enum_values = {"EUR", "USD", "GBP"};

	vector<DecideSqlColumn> targets = {tgt_date, tgt_amt, tgt_curr};
	// Uniform raw probabilities [0.25, 0.25, 0.25, 0.25(NONE)]
	vector<double> raw = {0.25, 0.25, 0.25, 0.25};

	auto date_adj = ApplyMapTypeEnumPrior(src_date, targets, raw);
	REQUIRE(date_adj.size() == 4);
	REQUIRE(date_adj[0] > date_adj[1]); // temporal boosted over numeric
	REQUIRE(date_adj[0] > date_adj[3]); // temporal boosted over NONE

	auto curr_adj = ApplyMapTypeEnumPrior(src_curr, targets, raw);
	REQUIRE(curr_adj.size() == 4);
	REQUIRE(curr_adj[2] > curr_adj[0]); // ENUM overlap strongly boosts currency
	REQUIRE(curr_adj[2] > curr_adj[1]);
}

TEST_CASE("decide_map_columns and decide_map end-to-end with mock HTTP server", "[anofox_decide][decide_map]") {
	// Mock server inspects the request body to identify which source column is being scored
	// and returns calibrated SystemOne choice distribution JSON.
	MockSystemOneMapServer svr([](const std::string &body) -> std::string {
		std::vector<std::string> opts = {
		    "invoice_id (VARCHAR, PRIMARY KEY)",
		    "ship_date (DATE, NOT NULL)",
		    "customer_name (VARCHAR, NOT NULL)",
		    "total_amount (DOUBLE, NOT NULL)",
		    "currency (ENUM('EUR', 'USD', 'GBP'), NOT NULL)",
		    "imported_at (TIMESTAMP, DEFAULT current_timestamp)",
		    "NONE (no matching target column)",
		};
		std::vector<double> probs = {0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.94};
		std::string qid = "col_0";
		if (body.find("RechnungsNr") != std::string::npos) {
			qid = "col_0";
			probs = {0.92, 0.01, 0.02, 0.01, 0.01, 0.01, 0.02};
		} else if (body.find("Lieferdatum") != std::string::npos) {
			qid = "col_1";
			probs = {0.01, 0.91, 0.01, 0.01, 0.01, 0.03, 0.02};
		} else if (body.find("Kundenname") != std::string::npos) {
			qid = "col_2";
			probs = {0.02, 0.01, 0.90, 0.02, 0.01, 0.01, 0.03};
		} else if (body.find("Brutto_EUR") != std::string::npos) {
			qid = "col_3";
			probs = {0.01, 0.01, 0.01, 0.89, 0.02, 0.01, 0.05};
		} else if (body.find("Waehrung") != std::string::npos) {
			qid = "col_4";
			probs = {0.01, 0.01, 0.01, 0.02, 0.91, 0.01, 0.03};
		} else if (body.find("Notizen_Intern") != std::string::npos) {
			qid = "col_5";
			probs = {0.01, 0.01, 0.02, 0.01, 0.01, 0.04, 0.90};
		}
		size_t best = 0;
		for (size_t j = 1; j < probs.size(); j++) {
			if (probs[j] > probs[best]) {
				best = j;
			}
		}
		std::string out = "{\"model\":\"mock-map\",\"answers\":{\"" + qid +
		                  "\":{\"type\":\"choice\",\"choice\":\"" + opts[best] + "\",\"probabilities\":{";
		for (size_t j = 0; j < opts.size(); j++) {
			if (j > 0) {
				out += ",";
			}
			out += "\"" + opts[j] + "\":" + std::to_string(probs[j]);
		}
		out += "}}},\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":18,\"cost\":0.00012}}";
		return out;
	});

	MapTestDB tdb;
	tdb.Query("SET anofox_decide_allow_remote = true;");
	tdb.Query("CREATE SECRET mock_map_sec (TYPE anofox_decide, SERVICE 'liquid', API_KEY 'test-key', SCOPE '127.0.0.1');");
	tdb.Query("SELECT decide_register_model('mock-map', 'liquid', MAP {'endpoint': 'http://127.0.0.1:" +
	          std::to_string(svr.Port()) + "'});");
	tdb.Query("SET anofox_decide_model = 'mock-map';");

	tdb.Query("CREATE TYPE curr_enum AS ENUM ('EUR', 'USD', 'GBP');");
	tdb.Query(
	    "CREATE TABLE invoices ("
	    "invoice_id VARCHAR PRIMARY KEY, "
	    "ship_date DATE NOT NULL, "
	    "customer_name VARCHAR NOT NULL, "
	    "total_amount DOUBLE NOT NULL, "
	    "currency curr_enum NOT NULL, "
	    "imported_at TIMESTAMP DEFAULT current_timestamp"
	    ");");

	// 1. EXPLAIN must make 0 HTTP calls
	int hits_before = svr.Hits();
	auto explain_res = tdb.Query("EXPLAIN SELECT * FROM decide_map_columns('examples/data/vendor_export_de.csv', 'invoices');");
	REQUIRE(svr.Hits() == hits_before);
	std::string explain_text = CollectExplainText(*explain_res);
	REQUIRE_THAT(explain_text, Contains("mock-map"));
	REQUIRE_THAT(explain_text, Contains("Plan Calls: 0"));

	// 2. EXPLAIN (ANALYZE, FORMAT JSON) executes and populates stats
	auto analyze_res = tdb.Query(
	    "EXPLAIN (ANALYZE, FORMAT JSON) SELECT * FROM decide_map_columns('examples/data/vendor_export_de.csv', 'invoices');");
	REQUIRE(svr.Hits() == hits_before + 6);
	std::string analyze_text = CollectExplainText(*analyze_res);
#if defined(__has_include) && __has_include("duckdb/main/profiler/profiling_node.hpp")
	REQUIRE_THAT(analyze_text, Contains("Model Calls"));
#else
	(void)analyze_text;
#endif

	auto stats_res = tdb.Query("SELECT scope, model, batches, questions FROM decide_stats() WHERE model = 'mock-map';");
	REQUIRE(stats_res->RowCount() >= 1);

	// 3. Audit columns: 5 mapped, 1 unmapped (Notizen_Intern), 0 missing_required (imported_at has DEFAULT)
	auto audit_res = tdb.Query(
	    "SELECT source_col, target_col, status, projected_sql "
	    "FROM decide_map_columns('examples/data/vendor_export_de.csv', 'invoices') "
	    "ORDER BY source_col;");
	REQUIRE(audit_res->RowCount() == 6);
	std::string projected_sql;
	int mapped_count = 0;
	int unmapped_count = 0;
	for (idx_t r = 0; r < audit_res->RowCount(); r++) {
		std::string src = duckdb_compat::ResultValue(*audit_res, 0, r).ToString();
		std::string status = duckdb_compat::ResultValue(*audit_res, 2, r).ToString();
		if (status == "mapped") {
			mapped_count++;
		} else if (status == "unmapped") {
			unmapped_count++;
			REQUIRE(src == "Notizen_Intern");
		}
		if (projected_sql.empty()) {
			projected_sql = duckdb_compat::ResultValue(*audit_res, 3, r).ToString();
		}
	}
	REQUIRE(mapped_count == 5);
	REQUIRE(unmapped_count == 1);
	REQUIRE_THAT(projected_sql, Contains("TRY_CAST("));

	// 4. decide_map bind_replace -> INSERT INTO invoices
	tdb.Query("INSERT INTO invoices SELECT * FROM decide_map('examples/data/vendor_export_de.csv', 'invoices');");
	auto inv_count = tdb.Query("SELECT count(*), min(invoice_id), max(total_amount) FROM invoices;");
	REQUIRE(duckdb_compat::ResultValue(*inv_count, 0, 0).GetValue<int64_t>() == 5);
	REQUIRE(duckdb_compat::ResultValue(*inv_count, 1, 0).ToString() == "RE-2026-001");
}

TEST_CASE("decide_map missing_required, allow_partial, and guardrails", "[anofox_decide][decide_map]") {
	MapTestDB tdb;
	tdb.Query(
	    "CREATE TABLE strict_tgt ("
	    "a VARCHAR NOT NULL, "
	    "b VARCHAR NOT NULL, "
	    "c VARCHAR NOT NULL, "
	    "opt VARCHAR DEFAULT 'x'"
	    ");");
	tdb.Query("CREATE TABLE small_src (col1 VARCHAR, col2 VARCHAR);");
	tdb.Query("INSERT INTO small_src VALUES ('v1', 'v2');");

	// With stub, choice returns [1.0, 0.0, ...] -> col1 maps to 'a', col2 is unmapped -> 2 missing_required rows (b, c)
	auto res = tdb.Query(
	    "SELECT source_col, target_col, status FROM decide_map_columns('small_src', 'strict_tgt', model := 'stub') "
	    "ORDER BY status, target_col;");
	int missing_req = 0;
	for (idx_t r = 0; r < res->RowCount(); r++) {
		if (duckdb_compat::ResultValue(*res, 2, r).ToString() == "missing_required") {
			missing_req++;
		}
	}
	REQUIRE(missing_req == 2);

	// decide_map must fail with actionable Fix: error on missing_required
	auto err_res = tdb.con.Query("SELECT * FROM decide_map('small_src', 'strict_tgt', model := 'stub');");
	REQUIRE(err_res->HasError());
	REQUIRE_THAT(err_res->GetError(), Contains("Fix:"));

	// Invalid sample_rows bounds
	auto bound_err = tdb.con.Query("SELECT * FROM decide_map_columns('small_src', 'strict_tgt', sample_rows := 0, model := 'stub');");
	REQUIRE(bound_err->HasError());

	auto bound_err2 = tdb.con.Query("SELECT * FROM decide_map_columns('small_src', 'strict_tgt', sample_rows := 101, model := 'stub');");
	REQUIRE(bound_err2->HasError());

	// SQL injection rejection
	auto inj_err = tdb.con.Query("SELECT * FROM decide_map_columns('small_src; DROP TABLE strict_tgt', 'strict_tgt', model := 'stub');");
	REQUIRE(inj_err->HasError());

	// TEMP table rejection
	tdb.Query("CREATE TEMP TABLE tmp_src (col1 VARCHAR);");
	tdb.Query("INSERT INTO tmp_src VALUES ('x');");
	auto tmp_err = tdb.con.Query("SELECT * FROM decide_map_columns('tmp_src', 'strict_tgt', model := 'stub');");
	REQUIRE(tmp_err->HasError());
	REQUIRE_THAT(tmp_err->GetError(), Contains("Fix:"));
}
