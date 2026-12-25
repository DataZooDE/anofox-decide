#include "catch.hpp"
#include "anofox_decide_extension.hpp"
#include "decide_provider.hpp"
#include "decide_stats.hpp"

#include "duckdb.hpp"
#include "duckdb_compat.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"
#include "yyjson.hpp"

#include <atomic>
#include <cmath>
#include <string>
#include <thread>
#include <vector>

using namespace duckdb;
using namespace duckdb::anofox;
using Catch::Matchers::Contains;

namespace {

// The row index that question ids carried until F8 would defeat the de-duplication of identical rows, so a row is
// recognized by its text: `rows` pairs a piece of the text with one probability per rule (question "q<rule>"); NaN is a
// refusal. Texts that match no row get 0.5.
class MockCheckServer {
public:
	using Rows = std::vector<std::pair<std::string, std::vector<double>>>;

	explicit MockCheckServer(Rows rows) : rows_(std::move(rows)) {
		svr_.Post("/decisions/v1/systemone",
		          [this](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
			          hits_++;
			          using namespace duckdb_yyjson;
			          yyjson_doc *in_doc = yyjson_read(req.body.data(), req.body.size(), 0);
			          yyjson_mut_doc *out_doc = yyjson_mut_doc_new(nullptr);
			          auto *root = yyjson_mut_obj(out_doc);
			          yyjson_mut_doc_set_root(out_doc, root);
			          yyjson_mut_obj_add_str(out_doc, root, "model", "mock-check");
			          auto *answers = yyjson_mut_obj(out_doc);
			          yyjson_mut_obj_add_val(out_doc, root, "answers", answers);

			          if (in_doc) {
				          auto *in_root = yyjson_doc_get_root(in_doc);
				          auto *qs = yyjson_obj_get(in_root, "questions");
				          if (qs && yyjson_is_obj(qs)) {
					          size_t idx = 0;
					          size_t max = 0;
					          yyjson_val *key_val = nullptr;
					          yyjson_val *q = nullptr;
					          yyjson_obj_foreach(qs, idx, max, key_val, q) {
						          const char *qid = key_val ? yyjson_get_str(key_val) : "q0";
						          const double p = Probability(yyjson_obj_get(in_root, "state"), qid);
						          auto *ans = yyjson_mut_obj(out_doc);
						          if (std::isnan(p)) {
							          yyjson_mut_obj_add_str(out_doc, ans, "type", "refusal");
							          yyjson_mut_obj_add_str(out_doc, ans, "reason", "policy");
						          } else {
							          yyjson_mut_obj_add_str(out_doc, ans, "type", "noul");
							          yyjson_mut_obj_add_real(out_doc, ans, "noul", p);
						          }
						          yyjson_mut_obj_add(answers, yyjson_mut_strcpy(out_doc, qid), ans);
					          }
				          }
				          yyjson_doc_free(in_doc);
			          }

			          auto *usage = yyjson_mut_obj(out_doc);
			          yyjson_mut_obj_add_int(out_doc, usage, "prompt_tokens", 30);
			          yyjson_mut_obj_add_int(out_doc, usage, "completion_tokens", 6);
			          yyjson_mut_obj_add_real(out_doc, usage, "cost", 0.0002);
			          yyjson_mut_obj_add_val(out_doc, root, "usage", usage);

			          char *raw = yyjson_mut_write(out_doc, 0, nullptr);
			          res.status = 200;
			          res.set_content(raw ? raw : "{}", "application/json");
			          if (raw) {
				          free(raw);
			          }
			          yyjson_mut_doc_free(out_doc);
		          });
		svr_.Post("/v1/decisions",
		          [this](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
			          hits_++;
			          using namespace duckdb_yyjson;
			          yyjson_doc *in_doc = yyjson_read(req.body.data(), req.body.size(), 0);
			          yyjson_mut_doc *out_doc = yyjson_mut_doc_new(nullptr);
			          auto *root = yyjson_mut_obj(out_doc);
			          yyjson_mut_doc_set_root(out_doc, root);
			          yyjson_mut_obj_add_str(out_doc, root, "model", "mock-check");
			          auto *answers = yyjson_mut_arr(out_doc);
			          yyjson_mut_obj_add_val(out_doc, root, "answers", answers);

			          if (in_doc) {
				          auto *in_root = yyjson_doc_get_root(in_doc);
				          auto *qs = yyjson_obj_get(in_root, "questions");
				          if (qs && yyjson_is_arr(qs)) {
					          size_t idx = 0;
					          size_t max = 0;
					          yyjson_val *q = nullptr;
					          yyjson_arr_foreach(qs, idx, max, q) {
						          auto *name_val = yyjson_obj_get(q, "name");
						          const char *qid = name_val ? yyjson_get_str(name_val) : "q0";
						          const double p = Probability(yyjson_obj_get(in_root, "input"), qid);
						          auto *ans = yyjson_mut_obj(out_doc);
						          yyjson_mut_obj_add_strcpy(out_doc, ans, "name", qid);
						          if (std::isnan(p)) {
							          yyjson_mut_obj_add_str(out_doc, ans, "type", "refusal");
						          } else {
							          yyjson_mut_obj_add_str(out_doc, ans, "type", "predicate");
							          yyjson_mut_obj_add_real(out_doc, ans, "probability", p);
						          }
						          yyjson_mut_arr_add_val(answers, ans);
					          }
				          }
				          yyjson_doc_free(in_doc);
			          }

			          char *raw = yyjson_mut_write(out_doc, 0, nullptr);
			          res.status = 200;
			          res.set_content(raw ? raw : "{}", "application/json");
			          if (raw) {
				          free(raw);
			          }
			          yyjson_mut_doc_free(out_doc);
		          });
		port_ = svr_.bind_to_any_port("127.0.0.1");
		thread_ = std::thread([this]() { svr_.listen_after_bind(); });
		svr_.wait_until_ready();
	}

	~MockCheckServer() {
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
	double Probability(duckdb_yyjson::yyjson_val *state, const char *qid) const {
		char *raw = duckdb_yyjson::yyjson_val_write(state, 0, nullptr); // OpenAI sends a JSON state as an object
		const std::string text = raw ? raw : "";
		free(raw);
		size_t rule = 0;
		if (!qid || std::sscanf(qid, "q%zu", &rule) != 1) {
			return 0.5;
		}
		for (const auto &row : rows_) {
			if (text.find(row.first) != std::string::npos && rule < row.second.size()) {
				return row.second[rule];
			}
		}
		return 0.5;
	}

	Rows rows_;
	duckdb_httplib_openssl::Server svr_;
	std::thread thread_;
	std::atomic<int> hits_ {0};
	int port_ = 0;
};

struct CheckTestDB {
	DuckDB db;
	Connection con;

	CheckTestDB() : db(nullptr), con(db) {
		db.LoadStaticExtension<AnofoxDecideExtension>();
	}

	auto Query(const std::string &sql) {
		auto res = con.Query(sql);
		INFO("SQL: " << sql << "\nError: " << (res->HasError() ? res->GetError() : ""));
		REQUIRE_FALSE(res->HasError());
		return res;
	}

	void ExpectError(const std::string &sql, const std::string &substr = "") {
		auto res = con.Query(sql);
		INFO("Expected error for SQL: " << sql);
		REQUIRE(res->HasError());
		if (!substr.empty()) {
			REQUIRE_THAT(res->GetError(), Contains(substr));
		}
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

TEST_CASE("decide_check rule validation and parameter guardrails", "[anofox_decide][decide_check]") {
	CheckTestDB tdb;
	tdb.Query("CREATE TABLE items (id INTEGER PRIMARY KEY, body VARCHAR);");
	tdb.Query("INSERT INTO items VALUES (1, 'hello');");

	// Both min_p and max_p set on one rule
	tdb.ExpectError("SELECT * FROM decide_check('items', "
	                "[{'name': 'r1', 'rule': 'ok', 'min_p': 0.7, 'max_p': 0.3}], model := 'stub');",
	                "mutually exclusive");

	// Threshold out of (0.0, 1.0)
	tdb.ExpectError("SELECT * FROM decide_check('items', "
	                "[{'name': 'r1', 'rule': 'ok', 'min_p': 1.0}], model := 'stub');",
	                "(0.0, 1.0)");
	tdb.ExpectError("SELECT * FROM decide_check('items', "
	                "[{'name': 'r1', 'rule': 'ok', 'max_p': 0.0}], model := 'stub');",
	                "(0.0, 1.0)");

	// Invalid review_margin
	tdb.ExpectError("SELECT * FROM decide_check('items', MAP {'r1': 'ok'}, review_margin := 0.5, model := 'stub');",
	                "review_margin");
	tdb.ExpectError("SELECT * FROM decide_check('items', MAP {'r1': 'ok'}, review_margin := -0.05, model := 'stub');",
	                "review_margin");

	// Invalid max_rows
	tdb.ExpectError("SELECT * FROM decide_check('items', MAP {'r1': 'ok'}, max_rows := 0, model := 'stub');",
	                "max_rows");

	// Empty rule name / text
	tdb.ExpectError("SELECT * FROM decide_check('items', MAP {'': 'ok'}, model := 'stub');", "rule");
	tdb.ExpectError("SELECT * FROM decide_check('items', MAP {'r1': ''}, model := 'stub');", "rule");
}

TEST_CASE("decide_check SQL-injection and non-SELECT source rejection", "[anofox_decide][decide_check]") {
	CheckTestDB tdb;
	tdb.Query("CREATE TABLE items (id INTEGER PRIMARY KEY, body VARCHAR);");

	tdb.ExpectError("SELECT * FROM decide_check('DROP TABLE items', MAP {'r1': 'ok'}, model := 'stub');");
	tdb.ExpectError("SELECT * FROM decide_check('SELECT 1; SELECT 2', MAP {'r1': 'ok'}, model := 'stub');");
	tdb.ExpectError("SELECT * FROM decide_check('INSERT INTO items VALUES (2, ''x'')', MAP {'r1': 'ok'}, model := 'stub');");
	tdb.ExpectError("SELECT * FROM decide_check('nonexistent_table_xyz', MAP {'r1': 'ok'}, model := 'stub');");
}

TEST_CASE("decide_check verdict math (min_p, max_p, review_margin) and decide_check_summary",
          "[anofox_decide][decide_check]") {
	// 3 rows * 2 rules = 6 questions evaluated in one batch:
	// row 1: min_p(0.85 -> pass), max_p(0.10 -> pass)
	// row 2: min_p(0.65 -> review, since 0.70 - 0.10 = 0.60), max_p(0.30 -> review, since 0.25 + 0.10 = 0.35)
	// row 3: min_p(0.40 -> fail), max_p(0.60 -> fail)
	MockCheckServer server({{"clean", {0.85, 0.10}}, {"wine", {0.65, 0.30}}, {"IBAN", {0.40, 0.60}}});

	CheckTestDB tdb;
	tdb.Query("SET anofox_decide_allow_remote = true;");
	tdb.Query("CREATE SECRET mock_chk (TYPE anofox_decide, SERVICE 'liquid', API_KEY 'k', SCOPE '127.0.0.1');");
	tdb.Query("SELECT decide_register_model('mock-chk', 'liquid', MAP {'endpoint': 'http://127.0.0.1:" +
	          std::to_string(server.Port()) + "'});");

	tdb.Query("CREATE TABLE expenses (expense_id VARCHAR PRIMARY KEY, description VARCHAR, notes VARCHAR);");
	tdb.Query("INSERT INTO expenses VALUES ('E1', 'Flight', 'clean'), ('E2', 'Dinner', 'wine'), ('E3', 'Spa', 'IBAN');");

	auto res = tdb.Query(
	    "SELECT row_id, rule_name, verdict, round(probability, 2), round(threshold, 2), direction "
	    "FROM decide_check('expenses', ["
	    "  {'name': 'business_only', 'rule': 'Business expense', 'min_p': 0.70},"
	    "  {'name': 'no_pii', 'rule': 'Contains PII', 'max_p': 0.25, 'column': 'notes'}"
	    "], review_margin := 0.10, model := 'mock-chk') "
	    "ORDER BY row_id, rule_name;");
	REQUIRE(res->RowCount() == 6);
	REQUIRE(server.Hits() == 6); // One HTTP request per unique (row, state) in DecideEvaluateBatch

	// E1
	CHECK(duckdb_compat::ResultValue(*res, 0, 0).ToString() == "E1");
	CHECK(duckdb_compat::ResultValue(*res, 1, 0).ToString() == "business_only");
	CHECK(duckdb_compat::ResultValue(*res, 2, 0).ToString() == "pass");
	CHECK(duckdb_compat::ResultValue(*res, 5, 0).ToString() == "min_p");

	CHECK(duckdb_compat::ResultValue(*res, 0, 1).ToString() == "E1");
	CHECK(duckdb_compat::ResultValue(*res, 1, 1).ToString() == "no_pii");
	CHECK(duckdb_compat::ResultValue(*res, 2, 1).ToString() == "pass");
	CHECK(duckdb_compat::ResultValue(*res, 5, 1).ToString() == "max_p");

	// E2
	CHECK(duckdb_compat::ResultValue(*res, 2, 2).ToString() == "review");
	CHECK(duckdb_compat::ResultValue(*res, 2, 3).ToString() == "review");

	// E3
	CHECK(duckdb_compat::ResultValue(*res, 2, 4).ToString() == "fail");
	CHECK(duckdb_compat::ResultValue(*res, 2, 5).ToString() == "fail");

	// Summary mode
	auto sum = tdb.Query(
	    "SELECT rule_name, total_rows, pass_count, review_count, fail_count, "
	    "round(pass_rate, 4), round(mean_probability, 4), worst_row_id, round(worst_probability, 2) "
	    "FROM decide_check_summary('expenses', ["
	    "  {'name': 'business_only', 'rule': 'Business expense', 'min_p': 0.70},"
	    "  {'name': 'no_pii', 'rule': 'Contains PII', 'max_p': 0.25, 'column': 'notes'}"
	    "], review_margin := 0.10, model := 'mock-chk') "
	    "ORDER BY rule_name;");
	REQUIRE(sum->RowCount() == 2);
	// business_only: worst is min probability (E3 = 0.40)
	CHECK(duckdb_compat::ResultValue(*sum, 0, 0).ToString() == "business_only");
	CHECK(duckdb_compat::ResultValue(*sum, 1, 0).GetValue<int64_t>() == 3);
	CHECK(duckdb_compat::ResultValue(*sum, 2, 0).GetValue<int64_t>() == 1);
	CHECK(duckdb_compat::ResultValue(*sum, 3, 0).GetValue<int64_t>() == 1);
	CHECK(duckdb_compat::ResultValue(*sum, 4, 0).GetValue<int64_t>() == 1);
	CHECK(duckdb_compat::ResultValue(*sum, 7, 0).ToString() == "E3");
	CHECK(duckdb_compat::ResultValue(*sum, 8, 0).GetValue<double>() == Approx(0.40));

	// no_pii: worst is max probability (E3 = 0.60)
	CHECK(duckdb_compat::ResultValue(*sum, 0, 1).ToString() == "no_pii");
	CHECK(duckdb_compat::ResultValue(*sum, 7, 1).ToString() == "E3");
	CHECK(duckdb_compat::ResultValue(*sum, 8, 1).GetValue<double>() == Approx(0.60));
}

TEST_CASE("decide_check catalog-comment mode, ATTACHed table, and EXPLAIN/EXPLAIN ANALYZE",
          "[anofox_decide][decide_check]") {
	MockCheckServer server({{"", {0.80, 0.90}}});
	CheckTestDB tdb;
	tdb.Query("SET anofox_decide_allow_remote = true;");
	tdb.Query("CREATE SECRET mock_chk2 (TYPE anofox_decide, SERVICE 'liquid', API_KEY 'k', SCOPE '127.0.0.1');");
	tdb.Query("SELECT decide_register_model('mock-chk2', 'liquid', MAP {'endpoint': 'http://127.0.0.1:" +
	          std::to_string(server.Port()) + "'});");

	// Table without comments and without rules -> actionable Fix: error
	tdb.Query("CREATE TABLE bare_tbl (id INTEGER PRIMARY KEY, txt VARCHAR);");
	tdb.ExpectError("SELECT * FROM decide_check('bare_tbl', model := 'mock-chk2');", "COMMENT ON COLUMN");

	// Table with COMMENT ON COLUMN + ATTACHed DB
	tdb.Query("ATTACH ':memory:' AS ext_db;");
	tdb.Query("CREATE TABLE ext_db.main.policies (doc_id VARCHAR PRIMARY KEY, summary VARCHAR, disclosure VARCHAR);");
	tdb.Query("COMMENT ON COLUMN ext_db.main.policies.summary IS 'Concise executive summary';");
	tdb.Query("COMMENT ON COLUMN ext_db.main.policies.disclosure IS 'Includes mandatory risk disclaimer';");
	tdb.Query("INSERT INTO ext_db.main.policies VALUES ('D1', 'Q1 revenue up 12%', 'Past performance disclaimer');");

	// EXPLAIN must make 0 model calls!
	auto exp = tdb.Query("EXPLAIN SELECT * FROM decide_check('ext_db.main.policies', model := 'mock-chk2');");
	REQUIRE(server.Hits() == 0);
	const std::string exp_text = CollectExplainText(*exp);
	REQUIRE_THAT(exp_text, Contains("Model"));
	REQUIRE_THAT(exp_text, Contains("mock-chk2"));
	REQUIRE_THAT(exp_text, Contains("Local Only"));
	REQUIRE_THAT(exp_text, Contains("Source"));
	REQUIRE_THAT(exp_text, Contains("Rules"));

	// local_only := true must reject remote model before any HTTP call
	tdb.ExpectError("SELECT * FROM decide_check('ext_db.main.policies', model := 'mock-chk2', local_only := true);",
	                "local_only");
	REQUIRE(server.Hits() == 0);

	// EXPLAIN ANALYZE executes and populates profiler metrics + decide_stats()
	auto ana = tdb.Query("EXPLAIN (ANALYZE, FORMAT JSON) SELECT * FROM decide_check('ext_db.main.policies', model := 'mock-chk2');");
	REQUIRE(server.Hits() == 2);
	const std::string ana_text = CollectExplainText(*ana);
	if (HasDecideGetMetricsSupport()) {
		REQUIRE_THAT(ana_text, Contains("Model Calls"));
		REQUIRE_THAT(ana_text, Contains("Inference Time"));
		REQUIRE_THAT(ana_text, Contains("Tokens"));
		REQUIRE_THAT(ana_text, Contains("Estimated Cost"));
	}

	auto st = tdb.Query("SELECT count(*) FROM decide_stats() WHERE model = 'mock-chk2';");
	REQUIRE(duckdb_compat::ResultValue(*st, 0, 0).GetValue<int64_t>() >= 1);
}

TEST_CASE("decide_check max_rows guardrail and TEMP table rejection", "[anofox_decide][decide_check]") {
	MockCheckServer server({{"", {0.9}}});
	CheckTestDB tdb;
	tdb.Query("SET anofox_decide_allow_remote = true;");
	tdb.Query("CREATE SECRET mock_g (TYPE anofox_decide, SERVICE 'liquid', API_KEY 'k', SCOPE '127.0.0.1');");
	tdb.Query("SELECT decide_register_model('mock-g', 'liquid', MAP {'endpoint': 'http://127.0.0.1:" +
	          std::to_string(server.Port()) + "'});");

	tdb.Query("CREATE TABLE items (id VARCHAR PRIMARY KEY, txt VARCHAR);");
	tdb.Query("INSERT INTO items VALUES ('I1', 'a'), ('I2', 'b'), ('I3', 'c');");

	tdb.ExpectError("SELECT * FROM decide_check('items', MAP {'ok': 'Valid'}, model := 'mock-g', max_rows := 2);",
	                "exceeds max_rows");
	tdb.ExpectError(
	    "SELECT * FROM decide_check_summary('items', MAP {'ok': 'Valid'}, model := 'mock-g', max_rows := 2);",
	    "exceeds max_rows");

	auto ok = tdb.Query("SELECT count(*) FROM decide_check('items', MAP {'ok': 'Valid'}, model := 'mock-g', max_rows := 3);");
	REQUIRE(duckdb_compat::ResultValue(*ok, 0, 0).GetValue<int64_t>() == 3);

	tdb.Query("CREATE TEMP TABLE tmp_items (id VARCHAR PRIMARY KEY, txt VARCHAR);");
	tdb.Query("INSERT INTO tmp_items VALUES ('T1', 'hello');");
	tdb.ExpectError("SELECT * FROM decide_check('tmp_items', MAP {'ok': 'Valid'}, model := 'mock-g');",
	                "non-TEMP table");
}

TEST_CASE("decide_check refusal classifies as review with NULL probability and excludes from summary stats",
          "[anofox_decide][decide_check]") {
	MockCheckServer server({{"refused row", {std::nan("")}}, {"", {0.90}}});
	CheckTestDB tdb;
	tdb.Query("SET anofox_decide_allow_remote = true;");
	tdb.Query("CREATE SECRET mock_ref (TYPE anofox_decide, SERVICE 'openai', API_KEY 'k', SCOPE '127.0.0.1');");
	tdb.Query("SELECT decide_register_model('mock-ref', 'openai', MAP {'endpoint': 'http://127.0.0.1:" +
	          std::to_string(server.Port()) + "'});");

	tdb.Query("CREATE TABLE docs (id VARCHAR PRIMARY KEY, txt VARCHAR);");
	tdb.Query("INSERT INTO docs VALUES ('R1', 'refused row'), ('R2', 'valid row');");

	auto res = tdb.Query(
	    "SELECT row_id, verdict, probability FROM decide_check('docs', MAP {'ok': 'Valid'}, model := 'mock-ref') "
	    "ORDER BY row_id;");
	REQUIRE(res->RowCount() == 2);
	CHECK(duckdb_compat::ResultValue(*res, 0, 0).ToString() == "R1");
	CHECK(duckdb_compat::ResultValue(*res, 1, 0).ToString() == "review");
	CHECK(duckdb_compat::ResultValue(*res, 2, 0).IsNull());
	CHECK(duckdb_compat::ResultValue(*res, 0, 1).ToString() == "R2");
	CHECK(duckdb_compat::ResultValue(*res, 1, 1).ToString() == "pass");
	CHECK(duckdb_compat::ResultValue(*res, 2, 1).GetValue<double>() == Approx(0.90));

	auto sum = tdb.Query(
	    "SELECT total_rows, pass_count, review_count, fail_count, mean_probability, worst_row_id, worst_probability "
	    "FROM decide_check_summary('docs', MAP {'ok': 'Valid'}, model := 'mock-ref');");
	REQUIRE(sum->RowCount() == 1);
	CHECK(duckdb_compat::ResultValue(*sum, 0, 0).GetValue<int64_t>() == 2);
	CHECK(duckdb_compat::ResultValue(*sum, 1, 0).GetValue<int64_t>() == 1);
	CHECK(duckdb_compat::ResultValue(*sum, 2, 0).GetValue<int64_t>() == 1);
	CHECK(duckdb_compat::ResultValue(*sum, 3, 0).GetValue<int64_t>() == 0);
	CHECK(duckdb_compat::ResultValue(*sum, 4, 0).GetValue<double>() == Approx(0.90));
	CHECK(duckdb_compat::ResultValue(*sum, 5, 0).ToString() == "R2");
	CHECK(duckdb_compat::ResultValue(*sum, 6, 0).GetValue<double>() == Approx(0.90));
}

TEST_CASE("decide_check sends identical rows of a chunk once", "[anofox_decide][decide_check]") {
	MockCheckServer server({{"", {0.9, 0.2}}});
	CheckTestDB tdb;
	tdb.Query("SET anofox_decide_allow_remote = true;");
	tdb.Query("CREATE SECRET mock_dup (TYPE anofox_decide, SERVICE 'liquid', API_KEY 'k', SCOPE '127.0.0.1');");
	tdb.Query("SELECT decide_register_model('mock-dup', 'liquid', MAP {'endpoint': 'http://127.0.0.1:" +
	          std::to_string(server.Port()) + "'});");
	const auto stats = [&]() {
		auto res = tdb.Query("SELECT batches, questions, dedup_hits FROM decide_stats() WHERE scope = 'last_query';");
		REQUIRE(res->RowCount() == 1);
		return std::vector<int64_t> {duckdb_compat::ResultValue(*res, 0, 0).GetValue<int64_t>(),
		                             duckdb_compat::ResultValue(*res, 1, 0).GetValue<int64_t>(),
		                             duckdb_compat::ResultValue(*res, 2, 0).GetValue<int64_t>()};
	};

	// The ids differ, the scored column does not.
	tdb.Query("CREATE TABLE same100 AS SELECT i AS id, 'same text' AS body FROM range(100) t(i);");
	auto res = tdb.Query("SELECT count(DISTINCT row_id), count(*) FILTER (WHERE verdict = 'pass') FROM decide_check("
	                     "'same100', [{'name': 'ok', 'rule': 'Valid', 'column': 'body'}], model := 'mock-dup');");
	CHECK(duckdb_compat::ResultValue(*res, 0, 0).GetValue<int64_t>() == 100);
	CHECK(duckdb_compat::ResultValue(*res, 1, 0).GetValue<int64_t>() == 100);
	CHECK(stats() == std::vector<int64_t> {1, 100, 99});
	CHECK(server.Hits() == 1);

	// Two rules on one text: one request with two questions, whose ids must stay distinct.
	auto two = tdb.Query("SELECT rule_name, count(*), min(probability), max(probability) FROM decide_check('same100', "
	                     "[{'name': 'a', 'rule': 'Valid', 'column': 'body'}, {'name': 'b', 'rule': 'Polite', 'column': 'body'}], "
	                     "model := 'mock-dup') GROUP BY ALL ORDER BY 1;");
	REQUIRE(two->RowCount() == 2);
	CHECK(duckdb_compat::ResultValue(*two, 2, 0).GetValue<double>() == Approx(0.9));
	CHECK(duckdb_compat::ResultValue(*two, 3, 0).GetValue<double>() == Approx(0.9));
	CHECK(duckdb_compat::ResultValue(*two, 2, 1).GetValue<double>() == Approx(0.2));
	CHECK(duckdb_compat::ResultValue(*two, 3, 1).GetValue<double>() == Approx(0.2));
	CHECK(server.Hits() == 2);

	// Sharing is per chunk of 2048 rows: ceil(5000 / 2048) = 3 model calls.
	tdb.Query("CREATE TABLE same5000 AS SELECT i AS id, 'same text' AS body FROM range(5000) t(i);");
	tdb.Query("SELECT count(*) FROM decide_check('same5000', [{'name': 'ok', 'rule': 'Valid', 'column': 'body'}], "
	          "model := 'mock-dup');");
	CHECK(stats() == std::vector<int64_t> {3, 5000, 4997});
}

TEST_CASE("decide_check names the row of a failing request", "[anofox_decide][decide_check]") {
	duckdb_httplib_openssl::Server svr;
	svr.Post(".*", [](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
		const bool bad = req.body.find("broken") != std::string::npos;
		res.status = bad ? 422 : 200;
		res.set_content(bad ? R"({"detail":"cannot score this"})" : R"({"answers":{"q0":{"type":"noul","noul":0.9}}})",
		                "application/json");
	});
	const int port = svr.bind_to_any_port("127.0.0.1");
	std::thread thread([&]() { svr.listen_after_bind(); });
	svr.wait_until_ready();
	std::string error;
	{
		CheckTestDB tdb;
		tdb.Query("SET anofox_decide_allow_remote = true;");
		tdb.Query("CREATE SECRET mock_err (TYPE anofox_decide, SERVICE 'liquid', API_KEY 'k', SCOPE '127.0.0.1');");
		tdb.Query("SELECT decide_register_model('mock-err', 'liquid', MAP {'endpoint': 'http://127.0.0.1:" +
		          std::to_string(port) + "'});");
		tdb.Query("CREATE TABLE docs (id VARCHAR PRIMARY KEY, txt VARCHAR);");
		tdb.Query("INSERT INTO docs VALUES ('R1', 'fine'), ('R2', 'broken'), ('R3', 'fine too');");
		auto res = tdb.con.Query("SELECT * FROM decide_check('docs', MAP {'ok': 'Valid'}, model := 'mock-err');");
		error = res->HasError() ? res->GetError() : "";
	}
	svr.stop();
	thread.join();
	CHECK_THAT(error, Contains("cannot score this") && Contains("row 'R2'"));
}
