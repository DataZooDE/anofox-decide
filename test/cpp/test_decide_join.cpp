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

class MockJoinServer {
public:
	using ScorerFn = std::function<double(const std::string &state, bool &refuse_out)>;

	explicit MockJoinServer(ScorerFn scorer) : scorer_(std::move(scorer)) {
		svr_.Post("/decisions/v1/systemone",
		          [this](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
			          hits_++;
			          using namespace duckdb_yyjson;
			          yyjson_doc *in_doc = yyjson_read(req.body.data(), req.body.size(), 0);
			          yyjson_mut_doc *out_doc = yyjson_mut_doc_new(nullptr);
			          auto *root = yyjson_mut_obj(out_doc);
			          yyjson_mut_doc_set_root(out_doc, root);
			          yyjson_mut_obj_add_str(out_doc, root, "model", "mock-join");
			          auto *answers = yyjson_mut_obj(out_doc);
			          yyjson_mut_obj_add_val(out_doc, root, "answers", answers);

			          if (in_doc) {
				          auto *in_root = yyjson_doc_get_root(in_doc);
				          auto *state_val = yyjson_obj_get(in_root, "input");
				          const std::string state = state_val && yyjson_get_str(state_val) ? yyjson_get_str(state_val) : "";
				          auto *qs = yyjson_obj_get(in_root, "questions");
				          if (qs && yyjson_is_obj(qs)) {
					          size_t idx = 0;
					          size_t max = 0;
					          yyjson_val *key_val = nullptr;
					          yyjson_val *q = nullptr;
					          yyjson_obj_foreach(qs, idx, max, key_val, q) {
						          const char *qid = key_val ? yyjson_get_str(key_val) : "p0";
						          bool refuse = false;
						          double p = scorer_ ? scorer_(req.body, refuse) : 0.5;
						          auto *ans = yyjson_mut_obj(out_doc);
						          if (refuse) {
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
			          yyjson_mut_obj_add_int(out_doc, usage, "prompt_tokens", 25);
			          yyjson_mut_obj_add_int(out_doc, usage, "completion_tokens", 5);
			          yyjson_mut_obj_add_real(out_doc, usage, "cost", 0.0001);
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
			          yyjson_mut_obj_add_str(out_doc, root, "model", "mock-join");
			          auto *answers = yyjson_mut_arr(out_doc);
			          yyjson_mut_obj_add_val(out_doc, root, "answers", answers);

			          if (in_doc) {
				          auto *in_root = yyjson_doc_get_root(in_doc);
				          auto *state_val = yyjson_obj_get(in_root, "input");
				          const std::string state = state_val && yyjson_get_str(state_val) ? yyjson_get_str(state_val) : "";
				          auto *qs = yyjson_obj_get(in_root, "questions");
				          if (qs && yyjson_is_arr(qs)) {
					          size_t idx = 0;
					          size_t max = 0;
					          yyjson_val *q = nullptr;
					          yyjson_arr_foreach(qs, idx, max, q) {
						          auto *name_val = yyjson_obj_get(q, "name");
						          const char *qid = name_val ? yyjson_get_str(name_val) : "p0";
						          bool refuse = false;
						          double p = scorer_ ? scorer_(req.body, refuse) : 0.5;
						          auto *ans = yyjson_mut_obj(out_doc);
						          yyjson_mut_obj_add_strcpy(out_doc, ans, "name", qid);
						          if (refuse) {
							          yyjson_mut_obj_add_str(out_doc, ans, "type", "refusal");
							          yyjson_mut_obj_add_str(out_doc, ans, "reason", "policy");
						          } else {
							          yyjson_mut_obj_add_str(out_doc, ans, "type", "predicate");
							          yyjson_mut_obj_add_real(out_doc, ans, "probability", p);
						          }
						          yyjson_mut_arr_append(answers, ans);
					          }
				          }
				          yyjson_doc_free(in_doc);
			          }

			          auto *usage = yyjson_mut_obj(out_doc);
			          yyjson_mut_obj_add_int(out_doc, usage, "prompt_tokens", 25);
			          yyjson_mut_obj_add_int(out_doc, usage, "completion_tokens", 5);
			          yyjson_mut_obj_add_real(out_doc, usage, "cost", 0.0001);
			          yyjson_mut_obj_add_val(out_doc, root, "usage", usage);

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

	~MockJoinServer() {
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
	ScorerFn scorer_;
	duckdb_httplib_openssl::Server svr_;
	int port_ = 0;
	std::thread thread_;
	std::atomic<int> hits_ {0};
};

struct JoinTestDB {
	DuckDB db;
	Connection con;
	JoinTestDB() : db(nullptr), con(db) {
		db.LoadStaticExtension<AnofoxDecideExtension>();
	}
	auto Query(const std::string &sql) {
		auto res = con.Query(sql);
		REQUIRE(res);
		if (res->HasError()) {
			FAIL("SQL failed: " + sql + "\nError: " + res->GetError());
		}
		return res;
	}
	void ExpectError(const std::string &sql, const std::string &needle) {
		auto res = con.Query(sql);
		REQUIRE(res);
		REQUIRE(res->HasError());
		REQUIRE_THAT(res->GetError(), Contains(needle));
	}
};

std::string CollectExplainText(QueryResult &res) {
	std::string out;
	while (true) {
		auto chunk = res.Fetch();
		if (!chunk || chunk->size() == 0) {
			break;
		}
		for (idx_t r = 0; r < chunk->size(); r++) {
			for (idx_t c = 0; c < chunk->ColumnCount(); c++) {
				out += chunk->GetValue(c, r).ToString();
				out += "\n";
			}
		}
	}
	return out;
}

} // namespace

TEST_CASE("decide_join blocking, ASCII-folded trigram shortlist, review band, and refusal",
          "[anofox_decide][decide_join]") {
	MockJoinServer server([](const std::string &state, bool &refuse) -> double {
		if (state.find("RefuseCo") != std::string::npos) {
			refuse = true;
			return 0.0;
		}
		if (state.find("Müller Logistik AG") != std::string::npos &&
		    state.find("Mueller Logistics GmbH") != std::string::npos) {
			return 0.92;
		}
		if (state.find("Acme Corp.") != std::string::npos && state.find("ACME Corporation") != std::string::npos) {
			return 0.88;
		}
		if (state.find("Borderline") != std::string::npos && state.find("Border Line") != std::string::npos) {
			return 0.65;
		}
		return 0.15;
	});

	JoinTestDB tdb;
	tdb.Query("SET anofox_decide_allow_remote = true;");
	tdb.Query("CREATE SECRET mock_jn (TYPE anofox_decide, SERVICE 'openai', API_KEY 'k', SCOPE '127.0.0.1');");
	tdb.Query("SELECT decide_register_model('mock-join', 'openai', MAP {'endpoint': 'http://127.0.0.1:" +
	          std::to_string(server.Port()) + "'});");

	tdb.Query("CREATE TABLE left_ents (lid VARCHAR PRIMARY KEY, name VARCHAR, country VARCHAR);");
	tdb.Query("INSERT INTO left_ents VALUES "
	          "('L1', 'Müller Logistik AG', 'DE'), "
	          "('L2', 'Acme Corp.', 'US'), "
	          "('L3', 'Borderline Tech', 'US'), "
	          "('L4', 'RefuseCo Ltd', 'FR'), "
	          "('L5', 'Unmatched Co', 'JP');");

	tdb.Query("CREATE TABLE right_ents (rid VARCHAR PRIMARY KEY, name VARCHAR, country VARCHAR);");
	tdb.Query("INSERT INTO right_ents VALUES "
	          "('R1', 'Mueller Logistics GmbH', 'DE'), "
	          "('R2', 'ACME Corporation', 'US'), "
	          "('R3', 'Border Line Systems', 'US'), "
	          "('R4', 'RefuseCo Partner', 'FR');");

	auto res = tdb.Query("SELECT left_id, right_id, match_status, match_p, lexical_score > 0 "
	                     "FROM decide_join('left_ents', 'right_ents', 'Same company', "
	                     "block_on := ['country'], top_k := 2, threshold := 0.80, review_threshold := 0.55, "
	                     "include_unmatched := true, model := 'mock-join') "
	                     "ORDER BY left_id;");

	REQUIRE(res->RowCount() == 5);
	// L1 -> R1 match
	CHECK(duckdb_compat::ResultValue(*res, 0, 0).ToString() == "L1");
	CHECK(duckdb_compat::ResultValue(*res, 1, 0).ToString() == "R1");
	CHECK(duckdb_compat::ResultValue(*res, 2, 0).ToString() == "match");
	CHECK(duckdb_compat::ResultValue(*res, 3, 0).GetValue<double>() == Approx(0.92));
	CHECK(duckdb_compat::ResultValue(*res, 4, 0).GetValue<bool>() == true);

	// L2 -> R2 match
	CHECK(duckdb_compat::ResultValue(*res, 0, 1).ToString() == "L2");
	CHECK(duckdb_compat::ResultValue(*res, 1, 1).ToString() == "R2");
	CHECK(duckdb_compat::ResultValue(*res, 2, 1).ToString() == "match");

	// L3 -> R3 review
	CHECK(duckdb_compat::ResultValue(*res, 0, 2).ToString() == "L3");
	CHECK(duckdb_compat::ResultValue(*res, 1, 2).ToString() == "R3");
	CHECK(duckdb_compat::ResultValue(*res, 2, 2).ToString() == "review");

	// L4 -> R4 refusal -> match_status = 'review', match_p IS NULL
	CHECK(duckdb_compat::ResultValue(*res, 0, 3).ToString() == "L4");
	CHECK(duckdb_compat::ResultValue(*res, 1, 3).ToString() == "R4");
	CHECK(duckdb_compat::ResultValue(*res, 2, 3).ToString() == "review");
	CHECK(duckdb_compat::ResultValue(*res, 3, 3).IsNull());

	// L5 -> no candidates in JP -> unmatched with right_id IS NULL
	CHECK(duckdb_compat::ResultValue(*res, 0, 4).ToString() == "L5");
	CHECK(duckdb_compat::ResultValue(*res, 1, 4).IsNull());
	CHECK(duckdb_compat::ResultValue(*res, 2, 4).ToString() == "no_match");
}

TEST_CASE("decide_join one_to_one Hungarian assignment", "[anofox_decide][decide_join]") {
	// L1 likes R1 (0.95) and R2 (0.85). L2 likes R1 (0.90) and R2 (0.20).
	// Greedy would give L1->R1 (0.95) and leave L2->R2 (0.20), total 1.15.
	// Hungarian optimal gives L1->R2 (0.85) + L2->R1 (0.90) = 1.75!
	MockJoinServer server([](const std::string &state, bool &refuse) -> double {
		refuse = false;
		const bool l1 = state.find("Alpha") != std::string::npos;
		const bool l2 = state.find("Beta") != std::string::npos;
		const bool r1 = state.find("TargetOne") != std::string::npos;
		const bool r2 = state.find("TargetTwo") != std::string::npos;
		if (l1 && r1) {
			return 0.95;
		}
		if (l1 && r2) {
			return 0.85;
		}
		if (l2 && r1) {
			return 0.90;
		}
		if (l2 && r2) {
			return 0.20;
		}
		return 0.10;
	});

	JoinTestDB tdb;
	tdb.Query("SET anofox_decide_allow_remote = true;");
	tdb.Query("CREATE SECRET mock_jn1 (TYPE anofox_decide, SERVICE 'liquid', API_KEY 'k', SCOPE '127.0.0.1');");
	tdb.Query("SELECT decide_register_model('mock-join-1to1', 'liquid', MAP {'endpoint': 'http://127.0.0.1:" +
	          std::to_string(server.Port()) + "'});");

	tdb.Query("CREATE TABLE l_tbl (id VARCHAR PRIMARY KEY, name VARCHAR);");
	tdb.Query("INSERT INTO l_tbl VALUES ('L1', 'Alpha'), ('L2', 'Beta');");
	tdb.Query("CREATE TABLE r_tbl (id VARCHAR PRIMARY KEY, name VARCHAR);");
	tdb.Query("INSERT INTO r_tbl VALUES ('R1', 'TargetOne'), ('R2', 'TargetTwo');");

	auto res = tdb.Query("SELECT left_id, right_id, match_status "
	                     "FROM decide_join('l_tbl', 'r_tbl', 'Same entity', "
	                     "top_k := 2, one_to_one := true, threshold := 0.80, review_threshold := 0.55, "
	                     "model := 'mock-join-1to1') "
	                     "ORDER BY left_id;");
	REQUIRE(res->RowCount() == 2);
	CHECK(duckdb_compat::ResultValue(*res, 0, 0).ToString() == "L1");
	CHECK(duckdb_compat::ResultValue(*res, 1, 0).ToString() == "R2");
	CHECK(duckdb_compat::ResultValue(*res, 0, 1).ToString() == "L2");
	CHECK(duckdb_compat::ResultValue(*res, 1, 1).ToString() == "R1");
}

TEST_CASE("decide_join guardrails, TEMP rejection, SQL injection, EXPLAIN and EXPLAIN ANALYZE",
          "[anofox_decide][decide_join]") {
	MockJoinServer server([](const std::string &, bool &refuse) -> double {
		refuse = false;
		return 0.90;
	});

	JoinTestDB tdb;
	tdb.Query("SET anofox_decide_allow_remote = true;");
	tdb.Query("CREATE SECRET mock_jng (TYPE anofox_decide, SERVICE 'liquid', API_KEY 'k', SCOPE '127.0.0.1');");
	tdb.Query("SELECT decide_register_model('mock-join-g', 'liquid', MAP {'endpoint': 'http://127.0.0.1:" +
	          std::to_string(server.Port()) + "'});");

	tdb.Query("CREATE TABLE j_left (id INTEGER PRIMARY KEY, name VARCHAR, country VARCHAR);");
	tdb.Query("INSERT INTO j_left VALUES (1, 'Acme', 'US'), (2, 'Beta', 'US');");
	tdb.Query("CREATE TABLE j_right (id INTEGER PRIMARY KEY, name VARCHAR, country VARCHAR);");
	tdb.Query("INSERT INTO j_right VALUES (10, 'Acme Corp', 'US'), (20, 'Beta LLC', 'US');");

	// max_pairs guardrail
	tdb.ExpectError("SELECT * FROM decide_join('j_left', 'j_right', 'Same', top_k := 2, max_pairs := 3, model := 'stub');",
	                "max_pairs");

	// TEMP table rejection
	tdb.Query("CREATE TEMP TABLE j_tmp (id INT, name VARCHAR);");
	tdb.ExpectError("SELECT * FROM decide_join('j_tmp', 'j_right', 'Same', model := 'stub');", "COMMIT or materialize");

	// SQL injection rejection
	tdb.ExpectError("SELECT * FROM decide_join('j_left; DROP TABLE j_right', 'j_right', 'Same', model := 'stub');",
	                "invalid left_source");
	tdb.ExpectError("SELECT * FROM decide_join('SELECT 1; DROP TABLE j_right', 'j_right', 'Same', model := 'stub');",
	                "single");

	// EXPLAIN makes 0 model calls
	auto exp = tdb.Query("EXPLAIN SELECT * FROM decide_join('j_left', 'j_right', 'Same company', "
	                     "block_on := ['country'], model := 'mock-join-g');");
	REQUIRE(server.Hits() == 0);
	const std::string exp_text = CollectExplainText(*exp);
	REQUIRE_THAT(exp_text, Contains("Model"));
	REQUIRE_THAT(exp_text, Contains("mock-join-g"));
	REQUIRE_THAT(exp_text, Contains("liquid"));
	REQUIRE_THAT(exp_text, Contains("Block On"));
	REQUIRE_THAT(exp_text, Contains("Plan Calls"));

	// EXPLAIN ANALYZE executes and populates profiler metrics + decide_stats()
	auto ana = tdb.Query("EXPLAIN (ANALYZE, FORMAT JSON) SELECT * FROM decide_join('j_left', 'j_right', "
	                     "'Same company', block_on := ['country'], top_k := 1, model := 'mock-join-g');");
	REQUIRE(server.Hits() == 2);
	if (HasDecideGetMetricsSupport()) {
		const std::string ana_text = CollectExplainText(*ana);
		REQUIRE_THAT(ana_text, Contains("Model Calls"));
		REQUIRE_THAT(ana_text, Contains("Inference Time"));
		REQUIRE_THAT(ana_text, Contains("Tokens"));
		REQUIRE_THAT(ana_text, Contains("Estimated Cost"));
	}

	auto st = tdb.Query("SELECT count(*) FROM decide_stats() WHERE model = 'mock-join-g';");
	REQUIRE(duckdb_compat::ResultValue(*st, 0, 0).GetValue<int64_t>() >= 1);
}

TEST_CASE("decide_join one_to_one with unbalanced no_match pairs does not drop true match",
          "[anofox_decide][decide_join]") {
	// Counterexample: L0->R0=0.95 (match), L0->R1=0.05 (no_match), L1->R0=0.05 (no_match), L1->R1=none.
	// Without unmatched dummy columns & filtering no_match edges, Hungarian routes L0->R1 (0.05) and L1->R0 (0.05),
	// dropping the true L0->R0=0.95 match!
	MockJoinServer server([](const std::string &state, bool &refuse) -> double {
		refuse = false;
		const bool l0 = state.find("LeftZeroEntity") != std::string::npos;
		const bool r0 = state.find("RightZeroEntity") != std::string::npos;
		if (l0 && r0) {
			return 0.95;
		}
		return 0.05;
	});

	JoinTestDB tdb;
	tdb.Query("SET anofox_decide_allow_remote = true;");
	tdb.Query("CREATE SECRET mock_jn_unbal (TYPE anofox_decide, SERVICE 'liquid', API_KEY 'k', SCOPE '127.0.0.1');");
	tdb.Query("SELECT decide_register_model('mock-join-unbal', 'liquid', MAP {'endpoint': 'http://127.0.0.1:" +
	          std::to_string(server.Port()) + "'});");

	tdb.Query("CREATE TABLE l_unbal (id VARCHAR PRIMARY KEY, name VARCHAR);");
	tdb.Query("INSERT INTO l_unbal VALUES ('L0', 'LeftZeroEntity'), ('L1', 'LeftOneEntity');");
	tdb.Query("CREATE TABLE r_unbal (id VARCHAR PRIMARY KEY, name VARCHAR);");
	tdb.Query("INSERT INTO r_unbal VALUES ('R0', 'RightZeroEntity'), ('R1', 'RightOneEntity');");

	auto res = tdb.Query("SELECT left_id, right_id, match_status, match_p "
	                     "FROM decide_join('l_unbal', 'r_unbal', 'Same entity', "
	                     "top_k := 2, one_to_one := true, include_unmatched := true, "
	                     "threshold := 0.80, review_threshold := 0.55, model := 'mock-join-unbal') "
	                     "ORDER BY left_id;");
	REQUIRE(res->RowCount() == 2);
	CHECK(duckdb_compat::ResultValue(*res, 0, 0).ToString() == "L0");
	CHECK(duckdb_compat::ResultValue(*res, 1, 0).ToString() == "R0");
	CHECK(duckdb_compat::ResultValue(*res, 2, 0).ToString() == "match");
	CHECK(duckdb_compat::ResultValue(*res, 3, 0).GetValue<double>() == Approx(0.95));

	CHECK(duckdb_compat::ResultValue(*res, 0, 1).ToString() == "L1");
	CHECK(duckdb_compat::ResultValue(*res, 2, 1).ToString() == "no_match");
	CHECK(duckdb_compat::ResultValue(*res, 3, 1).GetValue<double>() == Approx(0.05));
}

TEST_CASE("decide_join sends identical pairs once", "[anofox_decide][decide_join]") {
	MockJoinServer server([](const std::string &, bool &) { return 0.9; });
	JoinTestDB tdb;
	tdb.Query("SET anofox_decide_allow_remote = true;");
	tdb.Query("CREATE SECRET mock_dup (TYPE anofox_decide, SERVICE 'openai', API_KEY 'k', SCOPE '127.0.0.1');");
	tdb.Query("SELECT decide_register_model('mock-dup', 'openai', MAP {'endpoint': 'http://127.0.0.1:" +
	          std::to_string(server.Port()) + "'});");
	tdb.Query("CREATE TABLE l AS SELECT i AS id, 'Acme Corp' AS name FROM range(20) t(i);");
	tdb.Query("CREATE TABLE r AS SELECT 1 AS id, 'ACME Corporation' AS name;");
	auto res = tdb.Query("SELECT count(DISTINCT left_id), count(*) FILTER (WHERE match_status = 'match') FROM "
	                     "decide_join('l', 'r', 'Same company', left_cols := ['name'], right_cols := ['name'], "
	                     "left_id_col := 'id', right_id_col := 'id', model := 'mock-dup');");
	CHECK(duckdb_compat::ResultValue(*res, 0, 0).GetValue<int64_t>() == 20);
	CHECK(duckdb_compat::ResultValue(*res, 1, 0).GetValue<int64_t>() == 20);
	auto stats = tdb.Query("SELECT batches, dedup_hits FROM decide_stats() WHERE scope = 'last_query';");
	REQUIRE(stats->RowCount() == 1);
	CHECK(duckdb_compat::ResultValue(*stats, 0, 0).GetValue<int64_t>() == 1);
	CHECK(duckdb_compat::ResultValue(*stats, 1, 0).GetValue<int64_t>() == 19);
	CHECK(server.Hits() == 1);
}
