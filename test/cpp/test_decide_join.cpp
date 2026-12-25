#include "catch.hpp"
#include "anofox_decide_extension.hpp"
#include "decide_join.hpp"
#include "decide_provider.hpp"
#include "decide_stats.hpp"

#include "duckdb.hpp"
#include "duckdb_compat.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"
#include "yyjson.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <random>
#include <set>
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
	void UseMock(const MockJoinServer &server) {
		Query("SET anofox_decide_allow_remote = true;");
		Query("CREATE SECRET mock_jk (TYPE anofox_decide, SERVICE 'openai', API_KEY 'k', SCOPE '127.0.0.1');");
		Query("SELECT decide_register_model('mock', 'openai', MAP {'endpoint': 'http://127.0.0.1:" +
		      std::to_string(server.Port()) + "'});");
	}
	//! The result as "a|b|c" lines, in order.
	std::vector<std::string> Lines(const std::string &sql) {
		auto res = Query(sql);
		std::vector<std::string> out;
		for (idx_t r = 0; r < res->RowCount(); r++) {
			std::string line;
			for (idx_t c = 0; c < res->ColumnCount(); c++) {
				line += (c > 0 ? "|" : "") + duckdb_compat::ResultValue(*res, c, r).ToString();
			}
			out.push_back(line);
		}
		return out;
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
	CHECK(duckdb_compat::ResultValue(*res, 1, 1).IsNull());
	CHECK(duckdb_compat::ResultValue(*res, 2, 1).ToString() == "no_match");
	CHECK(duckdb_compat::ResultValue(*res, 3, 1).IsNull());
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

namespace {

using Lines = std::vector<std::string>;

//! Scores a pair 0.95 when `name` occurs on both sides, else 0.05.
MockJoinServer::ScorerFn SameName(std::vector<std::string> names) {
	return [names](const std::string &body, bool &) {
		for (const auto &name : names) {
			const auto first = body.find(name);
			if (first != std::string::npos && body.find(name, first + 1) != std::string::npos) {
				return 0.95;
			}
		}
		return 0.05;
	};
}

double TotalWeight(const vector<DecideAssignmentEdge> &edges, const vector<idx_t> &chosen) {
	double total = 0;
	std::set<idx_t> lefts;
	std::set<idx_t> rights;
	for (auto ei : chosen) {
		total += edges[ei].weight;
		CHECK(lefts.insert(edges[ei].left).second);
		CHECK(rights.insert(edges[ei].right).second);
	}
	return total;
}

//! The best total weight, by trying every subset of edges.
double BruteForce(const vector<DecideAssignmentEdge> &edges, idx_t from, std::set<idx_t> &lefts,
                  std::set<idx_t> &rights) {
	if (from == edges.size()) {
		return 0;
	}
	double best = BruteForce(edges, from + 1, lefts, rights);
	const auto &edge = edges[from];
	if (!lefts.count(edge.left) && !rights.count(edge.right)) {
		lefts.insert(edge.left);
		rights.insert(edge.right);
		best = std::max(best, edge.weight + BruteForce(edges, from + 1, lefts, rights));
		lefts.erase(edge.left);
		rights.erase(edge.right);
	}
	return best;
}

} // namespace

TEST_CASE("decide_join shortlists exact matches in every script", "[anofox_decide][decide_join]") {
	JoinTestDB tdb;
	struct Case {
		std::string left;
		std::string decoy1;
		std::string decoy2;
		std::string right;
	};
	const std::vector<Case> cases = {
	    {"Газпром", "Лукойл", "Роснефть", "Газпром"},
	    {"ГАЗПРОМ", "Лукойл", "Роснефть", "газпром"},
	    {"ΟΔΟΣ", "Αθήνα", "Πάτρα", "οδος"}, // the final sigma has its own lowercase form
	    {"أرامكو", "سابك", "الراجحي", "أرامكو"},
	    {"東京", "大阪", "名古屋", "東京"},
	    {"株式会社東京電力", "大阪", "名古屋鉄道", "東京電力"}, // no spaces: only trigrams overlap
	    {"北", "南", "西", "北"},
	    {"दिल्ली", "मुंबई", "चेन्नई", "दिल्ली"},
	    {"Łódź", "Kraków", "Gdynia", "Lodz"},
	    {"Škoda", "Tatra", "Avia", "SKODA"},
	    {"Müller", "Meyer", "Schmidt", "Mueller"},
	    {"Straße", "Gasse", "Allee", "STRASSE"},
	};
	for (const auto &c : cases) {
		INFO(c.left << " -> " << c.right);
		// Top 1 with the exact match in the last place, so that a tie broken by position fails.
		const auto sql = "SELECT right_id, lexical_score > 0 FROM decide_join('SELECT 1 AS id, ''" + c.left +
		                 "'' AS name', 'SELECT * FROM (VALUES (1, ''" + c.decoy1 + "''), (2, ''" + c.decoy2 +
		                 "''), (3, ''" + c.right +
		                 "'')) t(id, name)', 'same', left_id_col := 'id', right_id_col := 'id', left_cols := ['name'], "
		                 "right_cols := ['name'], top_k := 1, review_threshold := 0.45, model := 'stub')";
		CHECK(tdb.Lines(sql) == Lines {"3|true"});
	}
	// Composed and decomposed accents are the same text.
	CHECK(tdb.Lines("SELECT lexical_score = 1 FROM decide_join('SELECT ''Café'' AS name', "
	                "'SELECT ''Cafe'' || chr(769) AS name', 'same', review_threshold := 0.45, model := 'stub')") ==
	      Lines {"true"});
}

TEST_CASE("decide_join matches a Cyrillic name behind two decoys", "[anofox_decide][decide_join]") {
	MockJoinServer server(SameName({"Газпром"}));
	JoinTestDB tdb;
	tdb.UseMock(server);
	tdb.Query("CREATE TABLE l AS SELECT 'L1' AS id, 'Газпром' AS name");
	tdb.Query("CREATE TABLE r AS SELECT * FROM (VALUES ('R1', 'Лукойл'), ('R2', 'Роснефть'), ('R3', 'Газпром')) t(id, name)");
	CHECK(tdb.Lines("SELECT left_id, right_id, match_status, lexical_score, candidate_rank FROM decide_join('l', 'r', "
	                "'Same company', left_id_col := 'id', right_id_col := 'id', left_cols := ['name'], "
	                "right_cols := ['name'], top_k := 2, model := 'mock')") == Lines {"L1|R3|match|1.0|1"});
	CHECK(server.Hits() == 2);
}

TEST_CASE("decide_join block_on keeps scripts apart and never matches NULL", "[anofox_decide][decide_join]") {
	JoinTestDB tdb;
	const std::string opts = ", 'same', left_id_col := 'id', right_id_col := 'id', left_cols := ['name'], "
	                         "right_cols := ['name'], top_k := 50, review_threshold := 0.45, model := 'stub', ";
	tdb.Query("CREATE TABLE l AS SELECT * FROM (VALUES (1, 'a', '東京', 'x'), (2, 'a', '大阪', 'x'), (3, 'a', NULL, 'x'), "
	          "(4, 'a', ' МОСКВА ', 'x'), (5, 'a', '京都', NULL)) t(id, name, city, unit)");
	tdb.Query("CREATE TABLE r AS SELECT * FROM (VALUES (10, 'a', '東京', 'x'), (20, 'a', '大阪', 'x'), (30, 'a', NULL, 'x'), "
	          "(40, 'a', 'москва', 'x'), (50, 'a', '京都', NULL)) t(id, name, city, unit)");

	CHECK(tdb.Lines("SELECT left_id, right_id FROM decide_join('l', 'r'" + opts + "block_on := ['city']) ORDER BY ALL") ==
	      Lines {"1|10", "2|20", "4|40", "5|50"});
	// One NULL among several key columns is enough.
	CHECK(tdb.Lines("SELECT left_id, right_id, right_row, match_p, match_status, lexical_score, candidate_rank FROM "
	                "decide_join('l', 'r'" +
	                opts + "block_on := ['city', 'unit'], include_unmatched := true) WHERE right_id IS NULL ORDER BY ALL") ==
	      Lines {"3|NULL|NULL|NULL|no_match|0.0|0", "5|NULL|NULL|NULL|no_match|0.0|0"});

	// Punctuation is part of a key, and column boundaries count.
	tdb.Query("CREATE TABLE p AS SELECT * FROM (VALUES (1, 'a', 'C++', 'ab', 'c'), (2, 'a', 'C#', 'a', 'bc')) "
	          "t(id, name, lang, k1, k2)");
	CHECK(tdb.Lines("SELECT left_id, right_id FROM decide_join('p', 'p'" + opts + "block_on := ['lang']) ORDER BY ALL") ==
	      Lines {"1|1", "2|2"});
	CHECK(tdb.Lines("SELECT left_id, right_id FROM decide_join('p', 'p'" + opts +
	                "block_on := ['k1', 'k2']) ORDER BY ALL") == Lines {"1|1", "2|2"});
}

TEST_CASE("decide_join one_to_one with include_unmatched uses a right row once", "[anofox_decide][decide_join]") {
	MockJoinServer server([](const std::string &body, bool &) { return body.find("Acme Corp") != std::string::npos ? 0.95 : 0.90; });
	JoinTestDB tdb;
	tdb.UseMock(server);
	tdb.Query("CREATE TABLE l AS SELECT * FROM (VALUES (1, 'Acme Inc'), (2, 'Acme Corp')) t(id, name)");
	tdb.Query("CREATE TABLE r AS SELECT 10 AS id, 'Acme' AS name");
	const std::string sql = "SELECT left_id, right_id, right_row, match_p, match_status, candidate_rank, lexical_score > 0 "
	                        "FROM decide_join('l', 'r', 'Same', left_id_col := 'id', right_id_col := 'id', "
	                        "left_cols := ['name'], right_cols := ['name'], include_unmatched := true, model := 'mock', "
	                        "one_to_one := ";
	CHECK(tdb.Lines(sql + "true) ORDER BY left_id") ==
	      Lines {"1|NULL|NULL|NULL|no_match|0|false", "2|10|{\"name\":\"Acme\"}|0.95|match|1|true"});
	// Without one_to_one both rows keep their match.
	CHECK(tdb.Lines(sql + "false) ORDER BY left_id") ==
	      Lines {"1|10|{\"name\":\"Acme\"}|0.9|match|1|true", "2|10|{\"name\":\"Acme\"}|0.95|match|1|true"});
}

TEST_CASE("decide_join checks max_pairs and max_rows before any work", "[anofox_decide][decide_join]") {
	MockJoinServer server([](const std::string &, bool &) { return 0.9; });
	JoinTestDB tdb;
	tdb.UseMock(server);
	tdb.Query("CREATE TABLE small AS SELECT i AS id, 'name ' || i AS name, i % 2 AS grp FROM range(3) t(i)");
	tdb.Query("CREATE TABLE big AS SELECT i AS id, 'name ' || i AS name, i % 2 AS grp FROM range(1000) t(i)");
	auto join = [](const std::string &l, const std::string &r, const std::string &opts) {
		return "SELECT * FROM decide_join('" + l + "', '" + r + "', 'Same', model := 'mock', " + opts + ")";
	};

	tdb.ExpectError(join("big", "big", "top_k := 10, max_pairs := 50"),
	                "candidate pairs exceed max_pairs (50): 10000 pairs to score");
	// 200,000 x 200,000 pairs take far longer to score than this test may run.
	const auto start = std::chrono::steady_clock::now();
	tdb.ExpectError(join("SELECT i AS id, ''n'' AS name FROM range(200000) t(i)",
	                     "SELECT i AS id, ''n'' AS name FROM range(200000) t(i)", "max_rows := 200000"),
	                "1000000 pairs to score");
	CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(20));
	// Blocks smaller than top_k count with their size: 3 left rows see 2, 1 and 2 right rows.
	tdb.ExpectError(join("small", "small", "block_on := ['grp'], max_pairs := 4"), "5 pairs to score");

	tdb.ExpectError(join("big", "small", "max_rows := 999"), "left_source exceeds max_rows (999)");
	tdb.ExpectError(join("small", "big", "max_rows := 999"), "right_source exceeds max_rows (999)");
	tdb.ExpectError(join("small", "small", "max_rows := 0"), "max_rows must be >= 1");
	tdb.ExpectError(join("SELECT i AS id FROM range(100001) t(i)", "small", "top_k := 1"),
	                "left_source exceeds max_rows (100000)");
	CHECK(server.Hits() == 0);

	// The limits themselves are allowed, and the largest one does not overflow.
	CHECK(tdb.Query(join("small", "small", "block_on := ['grp'], max_pairs := 5, max_rows := 3"))->RowCount() == 5);
	CHECK(tdb.Query(join("small", "small", "max_rows := 9223372036854775807"))->RowCount() == 9);
}

TEST_CASE("SolveDecideOneToOne finds the best assignment per component", "[anofox_decide][decide_join]") {
	CHECK(SolveDecideOneToOne({}, 0).empty());

	std::mt19937 rng(42);
	std::uniform_real_distribution<double> weight(0.0, 1.0);
	for (int round = 0; round < 200; round++) {
		// Three components that share no row, with their edges interleaved
		vector<DecideAssignmentEdge> edges;
		for (idx_t l = 0; l < 9; l++) {
			for (idx_t r = 0; r < 9; r++) {
				if (l % 3 == r % 3 && weight(rng) < 0.6) {
					edges.push_back({l * 100, r * 7, weight(rng)});
				}
			}
		}
		std::shuffle(edges.begin(), edges.end(), rng);
		std::set<idx_t> lefts;
		std::set<idx_t> rights;
		INFO("round " << round);
		// 3 x (3 + 3) cells per component; one matrix over all of them would need 162.
		CHECK(TotalWeight(edges, SolveDecideOneToOne(edges, 18)) == Approx(BruteForce(edges, 0, lefts, rights)));
	}

	// A chain of 3 left and 2 right rows is one component of 3 x (2 + 3) cells.
	const vector<DecideAssignmentEdge> chain = {{0, 0, 0.9}, {1, 0, 0.8}, {1, 1, 0.7}, {2, 1, 0.6}};
	CHECK(TotalWeight(chain, SolveDecideOneToOne(chain, 15)) == Approx(1.6));
	CHECK_THROWS_WITH(SolveDecideOneToOne(chain, 14), Contains("3 left and 2 right rows") && Contains("block_on"));
}

TEST_CASE("decide_join one_to_one limits the size of a component, not of the join", "[anofox_decide][decide_join]") {
	JoinTestDB tdb;
	// Every left row has the one right row of its group as its only candidate.
	const std::string sql = "SELECT count(*), count(DISTINCT left_id), count(DISTINCT right_id) FROM decide_join("
	                        "'SELECT i AS id, ''n'' AS name, i % 10 AS grp FROM range(2500) t(i)', "
	                        "'SELECT i AS id, ''n'' AS name, i AS grp FROM range(10) t(i)', 'Same', left_id_col := 'id', "
	                        "right_id_col := 'id', left_cols := ['name'], right_cols := ['name'], top_k := 1, "
	                        "review_threshold := 0.45, model := 'stub', one_to_one := true";
	CHECK(tdb.Lines(sql + ", block_on := ['grp'])") == Lines {"10|10|10"});
	// Unblocked, all of them tie on the first right row: 2500 x 2501 cells.
	tdb.ExpectError(sql + ")", "2500 left and 1 right rows are linked");
	tdb.ExpectError(sql + ")", "one_to_one := false");
}

TEST_CASE("decide_join stops lexical scoring when interrupted", "[anofox_decide][decide_join][interrupt]") {
	JoinTestDB tdb;
	tdb.Query("CREATE TABLE big AS SELECT i AS id, 'company number ' || hash(i) AS name FROM range(30000) t(i)");
	std::atomic<bool> done {false};
	std::string error;
	std::thread query([&]() {
		auto res = tdb.con.Query("SELECT * FROM decide_join('big', 'big', 'Same', top_k := 1, max_pairs := 30000, "
		                         "model := 'stub')");
		error = res->HasError() ? res->GetError() : "query finished";
		done = true;
	});
	std::this_thread::sleep_for(std::chrono::milliseconds(1500));
	CHECK_FALSE(done.load());
	const auto start = std::chrono::steady_clock::now();
	tdb.con.Interrupt();
	query.join();
	CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(1));
	CHECK_THAT(error, Contains("Interrupted") || Contains("INTERRUPT"));
	CHECK(tdb.Lines("SELECT 1") == Lines {"1"});
}

TEST_CASE("decide_join ignores composite primary keys during id_col auto-discovery", "[anofox_decide][decide_join]") {
	JoinTestDB tdb;
	tdb.Query("CREATE TABLE comp_left (order_id INT, line_no INT, name VARCHAR, PRIMARY KEY (order_id, line_no))");
	tdb.Query("INSERT INTO comp_left VALUES (100, 1, 'Acme Corp'), (100, 2, 'Beta Inc')");
	tdb.Query("CREATE TABLE comp_right (tenant_id INT, seq INT, name VARCHAR, PRIMARY KEY (tenant_id, seq))");
	tdb.Query("INSERT INTO comp_right VALUES (7, 1, 'Acme Corp'), (7, 2, 'Beta Inc')");

	// Neither side should auto-pick order_id=100 or tenant_id=7 (which would emit duplicate IDs);
	// both fall back to 1-based row indices.
	CHECK(tdb.Lines("SELECT left_id, right_id FROM decide_join('comp_left', 'comp_right', 'Same', top_k := 1, "
	                "review_threshold := 0.45, model := 'stub') ORDER BY left_id") == Lines {"1|1", "2|2"});

	// Explicit id_col overrides still work when requested.
	CHECK(tdb.Lines("SELECT left_id, right_id FROM decide_join('comp_left', 'comp_right', 'Same', "
	                "left_id_col := 'line_no', right_id_col := 'seq', top_k := 1, review_threshold := 0.45, "
	                "model := 'stub') ORDER BY left_id") == Lines {"1|1", "2|2"});

	// Single-column PRIMARY KEY still auto-discovers as before.
	tdb.Query("CREATE TABLE single_pk (uid VARCHAR PRIMARY KEY, name VARCHAR)");
	tdb.Query("INSERT INTO single_pk VALUES ('L9', 'Acme Corp')");
	CHECK(tdb.Lines("SELECT left_id, right_id FROM decide_join('single_pk', 'comp_right', 'Same', top_k := 1, "
	                "review_threshold := 0.45, model := 'stub')") == Lines {"L9|1"});
}

TEST_CASE("decide_join asks once about identical pairs", "[anofox_decide][decide_join][concurrency][dedup]") {
	MockJoinServer server([](const std::string &state, bool &) { return state.find("Globex") != std::string::npos ? 0.1 : 0.9; });
	JoinTestDB tdb;
	tdb.Query("SET anofox_decide_allow_remote = true");
	tdb.Query("CREATE SECRET same (TYPE anofox_decide, SERVICE 'openai', API_KEY 'k', SCOPE '127.0.0.1')");
	tdb.Query("SELECT decide_register_model('same', 'openai', MAP {'endpoint': 'http://127.0.0.1:" + std::to_string(server.Port()) + "'})");
	tdb.Query("CREATE TABLE a AS SELECT i AS id, 'Acme Corp' AS name FROM range(5) t(i)");
	tdb.Query("CREATE TABLE b AS SELECT * FROM (VALUES (1, 'Acme Corporation'), (2, 'Globex Corporation')) t(id, name)");
	auto rows = tdb.Query("SELECT * FROM decide_join('a', 'b', 'Same company', left_id_col := 'id', right_id_col := 'id', left_cols := ['name'], "
	                      "right_cols := ['name'], top_k := 2, model := 'same') WHERE match_status = 'match' AND right_id = '1'");
	CHECK(rows->RowCount() == 5);
	CHECK(server.Hits() == 2); // was 10
}
