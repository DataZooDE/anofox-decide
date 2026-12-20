#include "catch.hpp"
#include "anofox_decide_extension.hpp"
#include "decide_plot.hpp"
#include "decide_stats.hpp"

#include "duckdb.hpp"
#include "duckdb_compat.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"

#include <atomic>
#include <functional>
#include <string>
#include <thread>
#include <vector>

using namespace duckdb;
using namespace duckdb::anofox;
using Catch::Matchers::Contains;

namespace {

class MockSystemOnePlotServer {
public:
	explicit MockSystemOnePlotServer(std::function<std::string(const std::string &)> handler)
	    : handler_(std::move(handler)) {
		auto handle = [this](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
			hits_++;
			res.status = 200;
			res.set_content(handler_(req.body), "application/json");
		};
		svr_.Post("/decisions/v1/systemone", handle);
		svr_.Post("/v1/systemone", handle);
		svr_.Post("/v1/decisions", handle);
		port_ = svr_.bind_to_any_port("127.0.0.1");
		thread_ = std::thread([this]() { svr_.listen_after_bind(); });
		svr_.wait_until_ready();
	}

	~MockSystemOnePlotServer() {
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

struct PlotTestDB {
	DuckDB db;
	Connection con;

	PlotTestDB() : db(nullptr), con(db) {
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

bool ContainsStr(const vector<string> &items, const string &target) {
	for (const auto &item : items) {
		if (item == target) {
			return true;
		}
	}
	return false;
}

} // namespace

TEST_CASE("Schema-constrained chart whitelist enforces structural rules", "[anofox_decide][decide_plot]") {
	SECTION("1 categorical + 1 numeric (multi-row): BARCHART, BOXPLOT, TABLE only") {
		DecidePlotSchemaProfile p;
		p.row_count = 5;
		p.columns = {{"team", "VARCHAR", "categorical", "", 5, 3}, {"tickets", "BIGINT", "numeric", "", 5, 5}};
		auto allowed = DecidePlotAllowedChartTypes(p);
		CHECK(ContainsStr(allowed, "BARCHART"));
		CHECK(ContainsStr(allowed, "BOXPLOT"));
		CHECK(ContainsStr(allowed, "TABLE"));
		CHECK_FALSE(ContainsStr(allowed, "LINECHART"));
		CHECK_FALSE(ContainsStr(allowed, "HEATMAP"));
		CHECK_FALSE(ContainsStr(allowed, "SCATTER"));
		CHECK_FALSE(ContainsStr(allowed, "KPI"));
	}

	SECTION("Temporal + categorical + numeric: adds LINECHART and BARCHART_STACKED") {
		DecidePlotSchemaProfile p;
		p.row_count = 12;
		p.columns = {{"month", "DATE", "temporal", "", 12, 6},
		             {"channel", "VARCHAR", "categorical", "", 12, 2},
		             {"revenue", "DOUBLE", "numeric", "", 12, 12}};
		auto allowed = DecidePlotAllowedChartTypes(p);
		CHECK(ContainsStr(allowed, "LINECHART"));
		CHECK(ContainsStr(allowed, "BARCHART"));
		CHECK(ContainsStr(allowed, "BARCHART_STACKED"));
		CHECK(ContainsStr(allowed, "BOXPLOT"));
		CHECK(ContainsStr(allowed, "TABLE"));
		CHECK_FALSE(ContainsStr(allowed, "HEATMAP"));
		CHECK_FALSE(ContainsStr(allowed, "SCATTER"));
		CHECK_FALSE(ContainsStr(allowed, "KPI"));
	}

	SECTION("2 categorical + 2 numeric: adds HEATMAP and SCATTER") {
		DecidePlotSchemaProfile p;
		p.row_count = 20;
		p.columns = {{"language", "VARCHAR", "categorical", "", 20, 3},
		             {"team", "VARCHAR", "categorical", "", 20, 3},
		             {"p_refund", "DOUBLE", "numeric", "", 20, 20},
		             {"frustration", "DOUBLE", "numeric", "", 20, 15}};
		auto allowed = DecidePlotAllowedChartTypes(p);
		CHECK(ContainsStr(allowed, "HEATMAP"));
		CHECK(ContainsStr(allowed, "SCATTER"));
		CHECK(ContainsStr(allowed, "BARCHART"));
		CHECK(ContainsStr(allowed, "BARCHART_STACKED"));
		CHECK(ContainsStr(allowed, "BOXPLOT"));
		CHECK(ContainsStr(allowed, "TABLE"));
		CHECK_FALSE(ContainsStr(allowed, "LINECHART"));
	}

	SECTION("1 row + 1 numeric: KPI and TABLE") {
		DecidePlotSchemaProfile p;
		p.row_count = 1;
		p.columns = {{"total_revenue", "DOUBLE", "numeric", "", 1, 1}};
		auto allowed = DecidePlotAllowedChartTypes(p);
		CHECK(ContainsStr(allowed, "KPI"));
		CHECK(ContainsStr(allowed, "TABLE"));
		CHECK_FALSE(ContainsStr(allowed, "LINECHART"));
		CHECK_FALSE(ContainsStr(allowed, "HEATMAP"));
		CHECK_FALSE(ContainsStr(allowed, "SCATTER"));
	}
}

TEST_CASE("::ROLE SQL assembly across all 8 roles with escaping and YFORMAT", "[anofox_decide][decide_plot]") {
	const string data_sql = "SELECT team, lang, rate, count_val, order_date, x_num, y_num FROM t";

	SECTION("BARCHART with YFORMAT and escaped title/identifiers") {
		DecidePlotChoice c;
		c.chart_type = "BARCHART";
		c.x_col = "team";
		c.y_col = "rate";
		c.title = "Refund's rate by \"team\"";
		c.emit_percent_yformat = true;
		auto out = DecidePlotAssembleSql(data_sql, c);
		CHECK(out.plot_sql.find("::XAXIS") != string::npos);
		CHECK(out.plot_sql.find("::BARCHART") != string::npos);
		CHECK(out.plot_sql.find("'percent'::YFORMAT") != string::npos);
		CHECK(out.plot_sql.find("'Refund''s rate by \"team\"'::TITLE") != string::npos);
		CHECK(out.uncasted_sql.find("::XAXIS") == string::npos);
		CHECK(out.uncasted_sql.find("::BARCHART") == string::npos);
	}

	SECTION("BARCHART_STACKED with category") {
		DecidePlotChoice c;
		c.chart_type = "BARCHART_STACKED";
		c.x_col = "team";
		c.category_col = "lang";
		c.y_col = "count_val";
		c.title = "Tickets by team and language";
		auto out = DecidePlotAssembleSql(data_sql, c);
		CHECK(out.plot_sql.find("::XAXIS") != string::npos);
		CHECK(out.plot_sql.find("::CATEGORY") != string::npos);
		CHECK(out.plot_sql.find("::BARCHART_STACKED") != string::npos);
	}

	SECTION("LINECHART") {
		DecidePlotChoice c;
		c.chart_type = "LINECHART";
		c.x_col = "order_date";
		c.category_col = "lang";
		c.y_col = "count_val";
		c.title = "Trend";
		auto out = DecidePlotAssembleSql(data_sql, c);
		CHECK(out.plot_sql.find("::XAXIS") != string::npos);
		CHECK(out.plot_sql.find("::CATEGORY") != string::npos);
		CHECK(out.plot_sql.find("::LINECHART") != string::npos);
	}

	SECTION("SCATTER") {
		DecidePlotChoice c;
		c.chart_type = "SCATTER";
		c.x_col = "x_num";
		c.y_col = "y_num";
		c.title = "Scatter";
		auto out = DecidePlotAssembleSql(data_sql, c);
		CHECK(out.plot_sql.find("::XAXIS") != string::npos);
		CHECK(out.plot_sql.find("::SCATTER") != string::npos);
	}

	SECTION("HEATMAP") {
		DecidePlotChoice c;
		c.chart_type = "HEATMAP";
		c.x_col = "team";
		c.category_col = "lang";
		c.y_col = "count_val";
		c.title = "Heatmap";
		auto out = DecidePlotAssembleSql(data_sql, c);
		CHECK(out.plot_sql.find("::XAXIS") != string::npos);
		CHECK(out.plot_sql.find("::YAXIS") != string::npos);
		CHECK(out.plot_sql.find("::HEATMAP") != string::npos);
		CHECK(out.plot_sql.find("''::DATALABELS") != string::npos);
	}

	SECTION("BOXPLOT") {
		DecidePlotChoice c;
		c.chart_type = "BOXPLOT";
		c.x_col = "team";
		c.y_col = "y_num";
		c.title = "Boxplot";
		auto out = DecidePlotAssembleSql(data_sql, c);
		CHECK(out.plot_sql.find("::XAXIS") != string::npos);
		CHECK(out.plot_sql.find("::BOXPLOT") != string::npos);
	}

	SECTION("KPI") {
		DecidePlotChoice c;
		c.chart_type = "KPI";
		c.y_col = "count_val";
		c.title = "Total";
		auto out = DecidePlotAssembleSql(data_sql, c);
		CHECK(out.plot_sql.find("::KPI") != string::npos);
		CHECK(out.plot_sql.find("::TITLE") != string::npos);
	}

	SECTION("TABLE") {
		DecidePlotChoice c;
		c.chart_type = "TABLE";
		c.title = "Table";
		auto out = DecidePlotAssembleSql(data_sql, c);
		CHECK(out.plot_sql.find("SELECT *, 'Table'::TITLE FROM") != string::npos);
	}
}

TEST_CASE("decide_plot standalone bind_ok and decide_plot_query with live TypeCatalogEntry",
          "[anofox_decide][decide_plot]") {
	PlotTestDB tdb;
	tdb.Query("CREATE TABLE scored_tickets (language VARCHAR, team VARCHAR, refund_rate DOUBLE);");
	tdb.Query("COMMENT ON TABLE scored_tickets IS 'Customer support tickets';");
	tdb.Query("COMMENT ON COLUMN scored_tickets.refund_rate IS 'Refund percentage rate';");
	tdb.Query("INSERT INTO scored_tickets VALUES ('en', 'billing', 0.45), ('de', 'defect', 0.12);");

	// Without anofox_visualization loaded: decide_plot succeeds with bind_ok = true and YFORMAT
	auto res = tdb.Query(
	    "SELECT plot_sql, chart_type, encodings['YFORMAT'], status, bind_ok "
	    "FROM decide_plot('Refund rate by team', source := 'scored_tickets', model := 'stub');");
	REQUIRE(res->RowCount() == 1);
	CHECK(duckdb_compat::ResultValue(*res, 0, 0).ToString().find("::BARCHART") != string::npos);
	CHECK(duckdb_compat::ResultValue(*res, 0, 0).ToString().find("'percent'::YFORMAT") != string::npos);
	CHECK(duckdb_compat::ResultValue(*res, 1, 0).ToString() == "BARCHART");
	CHECK(duckdb_compat::ResultValue(*res, 2, 0).ToString() == "percent");
	CHECK(duckdb_compat::ResultValue(*res, 3, 0).ToString() == "ok");
	CHECK(duckdb_compat::ResultValue(*res, 4, 0).GetValue<bool>() == true);

	// Substring false-positive guard: moderation_score ("ratio") and operation_count ("rate") must NOT trigger
	// 'percent'::YFORMAT
	tdb.Query("CREATE TABLE mod_scores (team VARCHAR, moderation_score DOUBLE, operation_count BIGINT);");
	tdb.Query("INSERT INTO mod_scores VALUES ('billing', 0.85, 12), ('defect', 0.42, 7);");
	auto no_pct = tdb.Query(
	    "SELECT plot_sql, encodings['YFORMAT'] "
	    "FROM decide_plot('Moderation score by team', source := 'mod_scores', model := 'stub');");
	REQUIRE(no_pct->RowCount() == 1);
	CHECK(duckdb_compat::ResultValue(*no_pct, 0, 0).ToString().find("::YFORMAT") == string::npos);
	CHECK(duckdb_compat::ResultValue(*no_pct, 1, 0).IsNull());

	// decide_plot_query fails with actionable Fix: when anofox_visualization types are absent
	auto q_err = tdb.con.Query(
	    "SELECT * FROM decide_plot_query('Refund rate by team', source := 'scored_tickets', model := 'stub');");
	REQUIRE(q_err->HasError());
	CHECK_THAT(q_err->GetError(), Contains("LOAD anofox_visualization"));

	// Register mock anofox_visualization role types in DuckDB's live TypeCatalogEntry
	tdb.Query("CREATE TYPE XAXIS AS VARCHAR;");
	tdb.Query("CREATE TYPE YAXIS AS VARCHAR;");
	tdb.Query("CREATE TYPE CATEGORY AS VARCHAR;");
	tdb.Query("CREATE TYPE BARCHART AS DOUBLE;");
	tdb.Query("CREATE TYPE YFORMAT AS VARCHAR;");
	tdb.Query("CREATE TYPE TITLE AS VARCHAR;");

	auto q_ok = tdb.Query(
	    "SELECT * FROM decide_plot_query('Refund rate by team', source := 'scored_tickets', model := 'stub');");
	REQUIRE(q_ok->RowCount() == 2);
}

TEST_CASE("decide_plot propagates needs_clarification from ExecuteDecideSql without fabricating chart",
          "[anofox_decide][decide_plot]") {
	// Mock server returning a 0.51 / 0.49 tie on table selection -> needs_clarification
	MockSystemOnePlotServer server([](const std::string &) -> std::string {
		return R"({
			"model": "mock-d1",
			"answers": {
				"table_select": {
					"type": "choice",
					"choice": "alpha_orders",
					"probabilities": {"alpha_orders": 0.51, "beta_orders": 0.49}
				}
			}
		})";
	});

	PlotTestDB tdb;
	tdb.Query("CREATE TABLE alpha_orders (id INT, amount DOUBLE);");
	tdb.Query("CREATE TABLE beta_orders (id INT, amount DOUBLE);");
	tdb.Query("SET anofox_decide_allow_remote = true;");
	tdb.Query("SELECT decide_register_model('mock_tie', 'strands', MAP {'endpoint': 'http://127.0.0.1:" +
	          std::to_string(server.Port()) + "'});");

	auto res = tdb.Query(
	    "SELECT plot_sql, status, bind_ok FROM decide_plot('Total amount', model := 'mock_tie', verify := false);");
	REQUIRE(res->RowCount() == 1);
	CHECK(duckdb_compat::ResultValue(*res, 0, 0).IsNull());
	CHECK(duckdb_compat::ResultValue(*res, 1, 0).ToString() == "needs_clarification");
	CHECK(duckdb_compat::ResultValue(*res, 2, 0).GetValue<bool>() == false);
}

TEST_CASE("decide_plot SQL injection and TEMP table rejection", "[anofox_decide][decide_plot]") {
	PlotTestDB tdb;
	tdb.Query("CREATE TEMP TABLE tmp_secret (a VARCHAR, b DOUBLE);");

	auto r1 = tdb.con.Query("SELECT * FROM decide_plot('p', source := 't; DROP TABLE t', model := 'stub');");
	REQUIRE(r1->HasError());
	CHECK_THAT(r1->GetError(), Contains("Fix:"));

	auto r2 = tdb.con.Query("SELECT * FROM decide_plot('p', source := 'INSERT INTO t VALUES (1)', model := 'stub');");
	REQUIRE(r2->HasError());
	CHECK_THAT(r2->GetError(), Contains("Fix:"));

	auto r3 = tdb.con.Query("SELECT * FROM decide_plot('p', source := 'tmp_secret', model := 'stub');");
	REQUIRE(r3->HasError());
	CHECK_THAT(r3->GetError(), Contains("Fix:"));
}

TEST_CASE("decide_plot refusal/shuffled JSON safety, EXPLAIN 0 calls, EXPLAIN ANALYZE & decide_stats",
          "[anofox_decide][decide_plot]") {
	// Return shuffled distribution order and explicit choice label (or refusal)
	std::atomic<bool> return_refusal {false};
	MockSystemOnePlotServer server([&](const std::string &req_body) -> std::string {
		if (return_refusal.load()) {
			return R"({
				"model": "mock-d1",
				"answers": [
					{
						"name": "chart_type",
						"type": "refusal",
						"reason": "ambiguous chart request"
					},
					{"name": "x_col", "type": "choice", "choice": "language", "probabilities": [{"label": "language", "probability": 0.9}, {"label": "team", "probability": 0.1}]},
					{"name": "y_col", "type": "choice", "choice": "amount", "probabilities": [{"label": "amount", "probability": 0.9}, {"label": "score", "probability": 0.1}]},
					{"name": "category_col", "type": "choice", "choice": "team", "probabilities": [{"label": "team", "probability": 0.85}, {"label": "language", "probability": 0.10}, {"label": "NONE", "probability": 0.05}]}
				],
				"usage": {"prompt_tokens": 30, "completion_tokens": 5}
			})";
		}
		// Shuffled order: SCATTER first in probabilities, but choice is BARCHART!
		return R"({
			"model": "mock-d1",
			"answers": [
				{
					"name": "chart_type",
					"type": "choice",
					"choice": "BARCHART: bar chart comparing categories",
					"probabilities": [
						{"label": "SCATTER: scatter plot of two numeric metrics", "probability": 0.12},
						{"label": "BARCHART: bar chart comparing categories", "probability": 0.88}
					]
				},
				{
					"name": "x_col",
					"type": "choice",
					"choice": "language",
					"probabilities": [{"label": "team", "probability": 0.08}, {"label": "language", "probability": 0.92}]
				},
				{
					"name": "y_col",
					"type": "choice",
					"choice": "amount",
					"probabilities": [{"label": "score", "probability": 0.05}, {"label": "amount", "probability": 0.95}]
				},
				{
					"name": "category_col",
					"type": "choice",
					"choice": "team",
					"probabilities": [{"label": "NONE", "probability": 0.05}, {"label": "language", "probability": 0.10}, {"label": "team", "probability": 0.85}]
				}
			],
			"usage": {"prompt_tokens": 60, "completion_tokens": 12, "cost": 0.0002}
		})";
	});

	PlotTestDB tdb;
	tdb.Query("CREATE TABLE metrics (language VARCHAR, team VARCHAR, amount DOUBLE, score DOUBLE);");
	tdb.Query("INSERT INTO metrics VALUES ('en', 'billing', 100.0, 0.5), ('de', 'defect', 50.0, 0.8);");
	tdb.Query("SET anofox_decide_allow_remote = true;");
	tdb.Query("CREATE SECRET (TYPE anofox_decide, SERVICE 'openai', API_KEY 'test-key', SCOPE '127.0.0.1');");
	tdb.Query("SELECT decide_register_model('mock_plot', 'openai', MAP {'endpoint': 'http://127.0.0.1:" +
	          std::to_string(server.Port()) + "'});");

	// decide_plot_query must check visualization types BEFORE making any model calls (0 HTTP hits)
	auto q_no_types = tdb.con.Query(
	    "SELECT * FROM decide_plot_query('Amount by language', source := 'metrics', model := 'mock_plot');");
	REQUIRE(q_no_types->HasError());
	CHECK_THAT(q_no_types->GetError(), Contains("LOAD anofox_visualization"));
	CHECK(server.Hits() == 0);

	// EXPLAIN must make 0 HTTP calls!
	auto explain_res = tdb.Query(
	    "EXPLAIN SELECT * FROM decide_plot('Amount by language', source := 'metrics', model := 'mock_plot');");
	CHECK(server.Hits() == 0);
	auto explain_txt = CollectExplainText(*explain_res);
	CHECK_THAT(explain_txt, Contains("Plan Calls"));
	CHECK_THAT(explain_txt, Contains("0 (deferred to scan)"));
	CHECK_THAT(explain_txt, Contains("Provider"));
	CHECK_THAT(explain_txt, Contains("Device"));
	CHECK_THAT(explain_txt, Contains("from_source"));

	// Normal execution: matches exact option label (BARCHART), not positional [0]
	auto run_res = tdb.Query(
	    "SELECT chart_type, encodings['XAXIS'], encodings['CATEGORY'], encodings['BARCHART'], decisions "
	    "FROM decide_plot('Amount by language', source := 'metrics', model := 'mock_plot');");
	CHECK(server.Hits() == 1);
	REQUIRE(run_res->RowCount() == 1);
	CHECK(duckdb_compat::ResultValue(*run_res, 0, 0).ToString() == "BARCHART");
	CHECK(duckdb_compat::ResultValue(*run_res, 1, 0).ToString() == "language");
	CHECK(duckdb_compat::ResultValue(*run_res, 2, 0).ToString() == "team");
	CHECK(duckdb_compat::ResultValue(*run_res, 3, 0).ToString() == "amount");
	CHECK_THAT(duckdb_compat::ResultValue(*run_res, 4, 0).ToString(), Contains("\"metrics\""));

	if (HasDecideGetMetricsSupport()) {
		auto ea_res = tdb.Query(
		    "EXPLAIN ANALYZE SELECT * FROM decide_plot('Amount by language', source := 'metrics', model := 'mock_plot');");
		auto ea_txt = CollectExplainText(*ea_res);
		CHECK_THAT(ea_txt, Contains("Model Calls:"));
		CHECK_THAT(ea_txt, Contains("Inference Time:"));
	}

	auto stats_res = tdb.Query("SELECT sum(batches) FROM decide_stats() WHERE model = 'mock_plot';");
	CHECK(duckdb_compat::ResultValue(*stats_res, 0, 0).GetValue<int64_t>() >= 1);

	// Refusal -> clean fallback to TABLE with low_confidence and refused_fallback=true
	return_refusal.store(true);
	auto ref_res = tdb.Query(
	    "SELECT chart_type, status, bind_ok, decisions "
	    "FROM decide_plot('Amount', source := 'metrics', model := 'mock_plot');");
	REQUIRE(ref_res->RowCount() == 1);
	CHECK(duckdb_compat::ResultValue(*ref_res, 0, 0).ToString() == "TABLE");
	CHECK(duckdb_compat::ResultValue(*ref_res, 1, 0).ToString() == "low_confidence");
	CHECK(duckdb_compat::ResultValue(*ref_res, 2, 0).GetValue<bool>() == true);
	CHECK_THAT(duckdb_compat::ResultValue(*ref_res, 3, 0).ToString(), Contains("\"refused_fallback\":true"));
}
