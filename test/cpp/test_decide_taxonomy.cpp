#include "catch.hpp"
#include "anofox_decide_extension.hpp"
#include "decide_provider.hpp"
#include "decide_stats.hpp"

#include "duckdb.hpp"
#include "duckdb_compat.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"
#include "telemetry.hpp"
#include "yyjson.hpp"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace duckdb;
using namespace duckdb::anofox;
using Catch::Matchers::Contains;

namespace {

class MockTaxonomyServer {
public:
	// Handler receives (state, instruction, options) and returns (is_refusal, [(opt, prob), ...]).
	using Handler = std::function<std::pair<bool, std::vector<std::pair<std::string, double>>>(
	    const std::string &state, const std::string &instruction, const std::vector<std::string> &options)>;

	explicit MockTaxonomyServer(Handler handler, bool shuffle_keys = false)
	    : handler_(std::move(handler)), shuffle_keys_(shuffle_keys) {
		svr_.Post("/decisions/v1/systemone",
		          [this](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
			          hits_++;
			          using namespace duckdb_yyjson;
			          yyjson_doc *in_doc = yyjson_read(req.body.data(), req.body.size(), 0);
			          yyjson_mut_doc *out_doc = yyjson_mut_doc_new(nullptr);
			          auto *root = yyjson_mut_obj(out_doc);
			          yyjson_mut_doc_set_root(out_doc, root);
			          yyjson_mut_obj_add_str(out_doc, root, "model", "mock-taxonomy");
			          auto *answers = yyjson_mut_obj(out_doc);
			          yyjson_mut_obj_add_val(out_doc, root, "answers", answers);

			          if (in_doc) {
				          auto *in_root = yyjson_doc_get_root(in_doc);
				          auto *state_v = yyjson_obj_get(in_root, "state");
				          std::string state = state_v && yyjson_is_str(state_v)
				                                  ? std::string(yyjson_get_str(state_v), yyjson_get_len(state_v))
				                                  : "";
				          {
					          std::lock_guard<std::mutex> lk(mu_);
					          last_states_.push_back(state);
				          }
				          auto *qs = yyjson_obj_get(in_root, "questions");
				          if (qs && yyjson_is_obj(qs)) {
					          size_t idx = 0;
					          size_t max = 0;
					          yyjson_val *key_val = nullptr;
					          yyjson_val *q = nullptr;
					          yyjson_obj_foreach(qs, idx, max, key_val, q) {
						          const char *qid = key_val ? yyjson_get_str(key_val) : "q0";
						          auto *inst_v = yyjson_obj_get(q, "instructions");
						          if (!inst_v) {
							          inst_v = yyjson_obj_get(q, "instruction");
						          }
						          std::string inst =
						              inst_v && yyjson_is_str(inst_v)
						                  ? std::string(yyjson_get_str(inst_v), yyjson_get_len(inst_v))
						                  : "";
						          {
							          std::lock_guard<std::mutex> lk(mu_);
							          last_instructions_.push_back(inst);
						          }

						          std::vector<std::string> opts;
						          auto *opts_v = yyjson_obj_get(q, "options");
						          if (!opts_v) {
							          opts_v = yyjson_obj_get(q, "criteria");
						          }
						          if (opts_v && yyjson_is_arr(opts_v)) {
							          size_t oidx = 0, omax = 0;
							          yyjson_val *ov = nullptr;
							          yyjson_arr_foreach(opts_v, oidx, omax, ov) {
								          if (yyjson_is_str(ov)) {
									          opts.emplace_back(yyjson_get_str(ov), yyjson_get_len(ov));
								          }
							          }
						          } else if (opts_v && yyjson_is_obj(opts_v)) {
							          size_t oidx = 0, omax = 0;
							          yyjson_val *ok = nullptr, *ov = nullptr;
							          yyjson_obj_foreach(opts_v, oidx, omax, ok, ov) {
								          if (ok && yyjson_is_str(ok)) {
									          opts.emplace_back(yyjson_get_str(ok), yyjson_get_len(ok));
								          }
							          }
						          }

						          auto result = handler_(state, inst, opts);
						          auto *ans = yyjson_mut_obj(out_doc);
						          if (result.first) {
							          yyjson_mut_obj_add_str(out_doc, ans, "type", "refusal");
							          yyjson_mut_obj_add_str(out_doc, ans, "reason", "policy");
						          } else {
							          auto dist = result.second;
							          std::string top_opt = dist.empty() ? "" : dist[0].first;
							          double top_p = -1.0;
							          for (const auto &kv : dist) {
								          if (kv.second > top_p) {
									          top_p = kv.second;
									          top_opt = kv.first;
								          }
							          }
							          if (shuffle_keys_ && dist.size() >= 2) {
								          std::reverse(dist.begin(), dist.end());
							          }
							          yyjson_mut_obj_add_str(out_doc, ans, "type", "choice");
							          yyjson_mut_obj_add_strcpy(out_doc, ans, "choice", top_opt.c_str());
							          auto *probs = yyjson_mut_obj(out_doc);
							          for (const auto &kv : dist) {
								          yyjson_mut_obj_add(
								              probs, yyjson_mut_strcpy(out_doc, kv.first.c_str()),
								              yyjson_mut_real(out_doc, kv.second));
							          }
							          yyjson_mut_obj_add_val(out_doc, ans, "probabilities", probs);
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
			          yyjson_mut_obj_add_str(out_doc, root, "model", "mock-taxonomy-openai");
			          auto *answers = yyjson_mut_arr(out_doc);
			          yyjson_mut_obj_add_val(out_doc, root, "answers", answers);

			          if (in_doc) {
				          auto *in_root = yyjson_doc_get_root(in_doc);
				          auto *qs = yyjson_obj_get(in_root, "questions");
				          if (qs && yyjson_is_arr(qs)) {
					          size_t idx = 0, max = 0;
					          yyjson_val *q = nullptr;
					          yyjson_arr_foreach(qs, idx, max, q) {
						          auto *name_v = yyjson_obj_get(q, "name");
						          const char *qid = name_v ? yyjson_get_str(name_v) : "q0";
						          std::vector<std::string> opts;
						          auto *opts_v = yyjson_obj_get(q, "choices");
						          if (!opts_v) {
							          opts_v = yyjson_obj_get(q, "options");
						          }
						          if (opts_v && yyjson_is_arr(opts_v)) {
							          size_t oidx = 0, omax = 0;
							          yyjson_val *ov = nullptr;
							          yyjson_arr_foreach(opts_v, oidx, omax, ov) {
								          if (yyjson_is_str(ov)) {
									          opts.emplace_back(yyjson_get_str(ov), yyjson_get_len(ov));
								          } else if (yyjson_is_obj(ov)) {
									          auto *val_v = yyjson_obj_get(ov, "value");
									          if (val_v && yyjson_is_str(val_v)) {
										          opts.emplace_back(yyjson_get_str(val_v), yyjson_get_len(val_v));
									          }
								          }
							          }
						          }
						          auto result = handler_("", "", opts);
						          auto *ans = yyjson_mut_obj(out_doc);
						          yyjson_mut_obj_add_strcpy(out_doc, ans, "name", qid);
						          if (result.first) {
							          yyjson_mut_obj_add_str(out_doc, ans, "type", "refusal");
						          } else {
							          auto dist = result.second;
							          std::string top_opt = dist.empty() ? "" : dist[0].first;
							          double top_p = -1.0;
							          for (const auto &kv : dist) {
								          if (kv.second > top_p) {
									          top_p = kv.second;
									          top_opt = kv.first;
								          }
							          }
							          yyjson_mut_obj_add_str(out_doc, ans, "type", "choice");
							          yyjson_mut_obj_add_strcpy(out_doc, ans, "choice", top_opt.c_str());
							          auto *probs = yyjson_mut_arr(out_doc);
							          for (const auto &kv : dist) {
								          auto *pobj = yyjson_mut_obj(out_doc);
								          yyjson_mut_obj_add_strcpy(out_doc, pobj, "value", kv.first.c_str());
								          yyjson_mut_obj_add_real(out_doc, pobj, "probability", kv.second);
								          yyjson_mut_arr_add_val(probs, pobj);
							          }
							          yyjson_mut_obj_add_val(out_doc, ans, "probabilities", probs);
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

	~MockTaxonomyServer() {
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
		hits_.store(0);
	}
	std::vector<std::string> LastStates() const {
		std::lock_guard<std::mutex> lk(mu_);
		return last_states_;
	}
	std::vector<std::string> LastInstructions() const {
		std::lock_guard<std::mutex> lk(mu_);
		return last_instructions_;
	}

private:
	Handler handler_;
	bool shuffle_keys_ = false;
	duckdb_httplib_openssl::Server svr_;
	std::thread thread_;
	std::atomic<int> hits_ {0};
	int port_ = 0;
	mutable std::mutex mu_;
	std::vector<std::string> last_states_;
	std::vector<std::string> last_instructions_;
};

void RegisterMockModel(Connection &con, const std::string &name, int port,
                       const std::string &provider = "liquid") {
	con.Query("SET anofox_decide_allow_remote = true;");
	con.Query("CREATE SECRET mock_tax_sec (TYPE anofox_decide, SERVICE '" + provider +
	          "', API_KEY 'mock_secret_key_123', SCOPE '127.0.0.1');");
	auto res = con.Query("SELECT decide_register_model('" + name + "', '" + provider +
	                     "', MAP {'endpoint': 'http://127.0.0.1:" + std::to_string(port) + "'})");
	REQUIRE(res);
	REQUIRE(!res->HasError());
}

} // namespace

TEST_CASE("decide_classify_tree validates taxonomy graph invariants", "[anofox_decide][decide_taxonomy]") {
	DuckDB db(nullptr);
	Connection con(db);
	con.Query("CREATE TABLE tickets (id VARCHAR PRIMARY KEY, text VARCHAR)");
	con.Query("INSERT INTO tickets VALUES ('T1', 'Double charge on my invoice')");

	SECTION("Cycle detection names the cycle node") {
		con.Query("CREATE TABLE tax_cycle (node_id VARCHAR PRIMARY KEY, parent_id VARCHAR, label VARCHAR)");
		con.Query("INSERT INTO tax_cycle VALUES ('A', NULL, 'Root'), ('B', 'C', 'Node B'), ('C', 'B', 'Node C')");
		auto res = con.Query("SELECT * FROM decide_classify_tree('tickets', 'text', 'tax_cycle', model := 'stub')");
		REQUIRE(res->HasError());
		REQUIRE_THAT(res->GetError(), Contains("cycle"));
	}

	SECTION("Orphan parent_id detection") {
		con.Query("CREATE TABLE tax_orphan (node_id VARCHAR PRIMARY KEY, parent_id VARCHAR, label VARCHAR)");
		con.Query("INSERT INTO tax_orphan VALUES ('A', NULL, 'Root'), ('B', 'MISSING', 'Orphan')");
		auto res = con.Query("SELECT * FROM decide_classify_tree('tickets', 'text', 'tax_orphan', model := 'stub')");
		REQUIRE(res->HasError());
		REQUIRE_THAT(res->GetError(), Contains("MISSING"));
	}

	SECTION("Duplicate node_id rejection") {
		con.Query("CREATE TABLE tax_dup (node_id VARCHAR, parent_id VARCHAR, label VARCHAR)");
		con.Query("INSERT INTO tax_dup VALUES ('A', NULL, 'Root 1'), ('A', NULL, 'Root 2')");
		auto res = con.Query("SELECT * FROM decide_classify_tree('tickets', 'text', 'tax_dup', model := 'stub')");
		REQUIRE(res->HasError());
		REQUIRE_THAT(res->GetError(), Contains("duplicate"));
	}

	SECTION("No root nodes rejection") {
		con.Query("CREATE TABLE tax_noroot (node_id VARCHAR PRIMARY KEY, parent_id VARCHAR, label VARCHAR)");
		con.Query("INSERT INTO tax_noroot VALUES ('A', 'B', 'A'), ('B', 'A', 'B')");
		auto res = con.Query("SELECT * FROM decide_classify_tree('tickets', 'text', 'tax_noroot', model := 'stub')");
		REQUIRE(res->HasError());
	}
}

TEST_CASE("decide_classify_tree single-child deterministic advance uses 0 model calls",
          "[anofox_decide][decide_taxonomy]") {
	MockTaxonomyServer svr([](const std::string &, const std::string &, const std::vector<std::string> &opts) {
		std::vector<std::pair<std::string, double>> dist;
		for (size_t i = 0; i < opts.size(); i++) {
			dist.emplace_back(opts[i], i == 0 ? 1.0 : 0.0);
		}
		return std::make_pair(false, dist);
	});

	DuckDB db(nullptr);
	Connection con(db);
	RegisterMockModel(con, "mock_tax", svr.Port());

	con.Query("CREATE TABLE tickets (id VARCHAR PRIMARY KEY, text VARCHAR)");
	con.Query("INSERT INTO tickets VALUES ('T1', 'Slow query on dashboard')");

	// Linear chain: Root -> Performance -> Slow Query (every level has exactly 1 child!)
	con.Query("CREATE TABLE tax_chain (node_id VARCHAR PRIMARY KEY, parent_id VARCHAR, label VARCHAR, description VARCHAR)");
	con.Query("INSERT INTO tax_chain VALUES "
	          "('tech', NULL, 'Technical', 'Technical issues'), "
	          "('perf', 'tech', 'Performance', 'Speed issues'), "
	          "('slow', 'perf', 'Slow Query', 'Queries take too long')");

	auto res = con.Query(
	    "SELECT row_id, leaf_id, leaf_label, path, confidence, abstained, runner_up_path "
	    "FROM decide_classify_tree('tickets', 'text', 'tax_chain', model := 'mock_tax')");
	REQUIRE(!res->HasError());
	REQUIRE(res->RowCount() == 1);
	REQUIRE(duckdb_compat::ResultValue(*res, 0, 0).ToString() == "T1");
	REQUIRE(duckdb_compat::ResultValue(*res, 1, 0).ToString() == "slow");
	REQUIRE(duckdb_compat::ResultValue(*res, 2, 0).ToString() == "Slow Query");
	REQUIRE(duckdb_compat::ResultValue(*res, 3, 0).ToString() == "Technical > Performance > Slow Query");
	REQUIRE(duckdb_compat::ResultValue(*res, 4, 0).GetValue<double>() == Approx(1.0).epsilon(1e-6));
	REQUIRE(duckdb_compat::ResultValue(*res, 5, 0).GetValue<bool>() == false);
	REQUIRE(duckdb_compat::ResultValue(*res, 6, 0).IsNull());
	REQUIRE(svr.Hits() == 0);
}

TEST_CASE("decide_classify_tree beam search computes exact conditional product, runner-up, and shuffled keys",
          "[anofox_decide][decide_taxonomy]") {
	// Shuffled JSON keys in response! Tests exact label-keyed distribution lookup.
	MockTaxonomyServer svr(
	    [](const std::string &, const std::string &, const std::vector<std::string> &opts) {
		    std::vector<std::pair<std::string, double>> dist;
		    for (const auto &opt : opts) {
			    if (opt.rfind("Billing", 0) == 0) {
				    dist.emplace_back(opt, 0.80);
			    } else if (opt.rfind("Technical", 0) == 0) {
				    dist.emplace_back(opt, 0.20);
			    } else if (opt.rfind("Refunds", 0) == 0) {
				    dist.emplace_back(opt, 0.75);
			    } else if (opt.rfind("Invoices", 0) == 0) {
				    dist.emplace_back(opt, 0.25);
			    } else if (opt.rfind("Crash", 0) == 0) {
				    dist.emplace_back(opt, 0.90);
			    } else if (opt.rfind("Auth", 0) == 0) {
				    dist.emplace_back(opt, 0.10);
			    } else if (opt.rfind("Duplicate Charge", 0) == 0) {
				    dist.emplace_back(opt, 0.90);
			    } else if (opt.rfind("Product Refund", 0) == 0) {
				    dist.emplace_back(opt, 0.10);
			    } else {
				    dist.emplace_back(opt, 1.0 / static_cast<double>(opts.size()));
			    }
		    }
		    return std::make_pair(false, dist);
	    },
	    /*shuffle_keys=*/true);

	DuckDB db(nullptr);
	Connection con(db);
	RegisterMockModel(con, "mock_tax", svr.Port());

	con.Query("CREATE TABLE tickets (id VARCHAR PRIMARY KEY, text VARCHAR)");
	con.Query("INSERT INTO tickets VALUES ('T1', 'Charged twice on March invoice')");

	con.Query("CREATE TABLE tax (node_id VARCHAR PRIMARY KEY, parent_id VARCHAR REFERENCES tax(node_id), "
	          "label VARCHAR, description VARCHAR)");
	con.Query("COMMENT ON TABLE tax IS 'SaaS customer support routing taxonomy'");
	con.Query("INSERT INTO tax VALUES "
	          "('billing', NULL, 'Billing', 'Payments and refunds'), "
	          "('tech', NULL, 'Technical', 'Bugs and crashes')");
	con.Query("INSERT INTO tax VALUES "
	          "('refunds', 'billing', 'Refunds', 'Money back'), "
	          "('invoices', 'billing', 'Invoices', 'VAT and receipts'), "
	          "('crash', 'tech', 'Crash', 'App crash'), "
	          "('auth', 'tech', 'Auth', 'Login issues')");
	con.Query("INSERT INTO tax VALUES "
	          "('dup', 'refunds', 'Duplicate Charge', 'Billed twice'), "
	          "('prod_ref', 'refunds', 'Product Refund', 'Dissatisfied')");

	// Notice: no id_col, parent_col, row_id_col passed -> catalog PK & self-FK auto-discovered!
	auto res = con.Query(
	    "SELECT row_id, leaf_id, leaf_label, path, path_ids, confidence, level_probs, abstained, "
	    "runner_up_path, runner_up_confidence "
	    "FROM decide_classify_tree('tickets', 'text', 'tax', beam_width := 2, min_confidence := 0.30, model := 'mock_tax')");
	INFO((res->HasError() ? res->GetError() : ""));
	REQUIRE(!res->HasError());
	REQUIRE(res->RowCount() == 1);
	REQUIRE(duckdb_compat::ResultValue(*res, 0, 0).ToString() == "T1");
	REQUIRE(duckdb_compat::ResultValue(*res, 1, 0).ToString() == "dup");
	REQUIRE(duckdb_compat::ResultValue(*res, 2, 0).ToString() == "Duplicate Charge");
	REQUIRE(duckdb_compat::ResultValue(*res, 3, 0).ToString() == "Billing > Refunds > Duplicate Charge");
	// Exact conditional product: 0.80 * 0.75 * 0.90 = 0.54
	REQUIRE(duckdb_compat::ResultValue(*res, 5, 0).GetValue<double>() == Approx(0.54).epsilon(1e-6));
	REQUIRE(duckdb_compat::ResultValue(*res, 7, 0).GetValue<bool>() == false);
	// Runner-up: Billing > Invoices = 0.80 * 0.25 = 0.20 (or Technical > Crash = 0.20 * 0.90 = 0.18)
	REQUIRE(duckdb_compat::ResultValue(*res, 8, 0).ToString() == "Billing > Invoices");
	REQUIRE(duckdb_compat::ResultValue(*res, 9, 0).GetValue<double>() == Approx(0.20).epsilon(1e-6));

	// Verify COMMENT ON TABLE framing is in instruction, NOT in row state!
	REQUIRE(!svr.LastInstructions().empty());
	REQUIRE_THAT(svr.LastInstructions()[0], Contains("SaaS customer support routing taxonomy"));
	for (const auto &st : svr.LastStates()) {
		REQUIRE(st == "Charged twice on March invoice");
	}
}

TEST_CASE("decide_classify_tree early abstention and refusal handling", "[anofox_decide][decide_taxonomy]") {
	SECTION("Early abstention stops at parent when child drops below min_confidence") {
		MockTaxonomyServer svr([](const std::string &, const std::string &, const std::vector<std::string> &opts) {
			std::vector<std::pair<std::string, double>> dist;
			for (const auto &opt : opts) {
				if (opt.rfind("Billing", 0) == 0) {
					dist.emplace_back(opt, 0.90);
				} else if (opt.rfind("Technical", 0) == 0) {
					dist.emplace_back(opt, 0.10);
				} else if (opt.rfind("Refunds", 0) == 0) {
					dist.emplace_back(opt, 0.50); // 0.90 * 0.50 = 0.45 < min_confidence (0.60)
				} else if (opt.rfind("Invoices", 0) == 0) {
					dist.emplace_back(opt, 0.50);
				} else {
					dist.emplace_back(opt, 1.0 / static_cast<double>(opts.size()));
				}
			}
			return std::make_pair(false, dist);
		});

		DuckDB db(nullptr);
		Connection con(db);
		RegisterMockModel(con, "mock_tax", svr.Port(), "liquid");
		con.Query("CREATE TABLE tickets (id VARCHAR PRIMARY KEY, text VARCHAR)");
		con.Query("INSERT INTO tickets VALUES ('T1', 'Something about billing')");
		con.Query("CREATE TABLE tax (node_id VARCHAR PRIMARY KEY, parent_id VARCHAR, label VARCHAR)");
		con.Query("INSERT INTO tax VALUES "
		          "('billing', NULL, 'Billing'), ('tech', NULL, 'Technical'), "
		          "('refunds', 'billing', 'Refunds'), ('invoices', 'billing', 'Invoices')");

		auto res = con.Query(
		    "SELECT leaf_id, path, confidence, abstained FROM decide_classify_tree("
		    "'tickets', 'text', 'tax', beam_width := 1, min_confidence := 0.60, model := 'mock_tax')");
		INFO((res->HasError() ? res->GetError() : ""));
		REQUIRE(!res->HasError());
		REQUIRE(res->RowCount() == 1);
		REQUIRE(duckdb_compat::ResultValue(*res, 0, 0).ToString() == "billing");
		REQUIRE(duckdb_compat::ResultValue(*res, 1, 0).ToString() == "Billing");
		REQUIRE(duckdb_compat::ResultValue(*res, 2, 0).GetValue<double>() == Approx(0.90).epsilon(1e-6));
		REQUIRE(duckdb_compat::ResultValue(*res, 3, 0).GetValue<bool>() == true);
	}

	SECTION("Beam width >= 2 recovers confident leaf when beam 1 abstains early") {
		MockTaxonomyServer svr([](const std::string &, const std::string &, const std::vector<std::string> &opts) {
			if (opts.size() == 3 && opts[0].rfind("Billing", 0) == 0) {
				// Sums to 1.00: Billing=0.50, Account=0.45, Tech=0.05
				return std::make_pair(false, std::vector<std::pair<std::string, double>> {
				                                 {opts[0], 0.50}, {opts[1], 0.45}, {opts[2], 0.05}});
			}
			if (opts.size() == 2 && opts[0].rfind("Refunds", 0) == 0) {
				// 0.50 * 0.50 = 0.25 < 0.40 -> beam 1 abstains early, retaining 0.50
				return std::make_pair(
				    false, std::vector<std::pair<std::string, double>> {{opts[0], 0.50}, {opts[1], 0.50}});
			}
			if (opts.size() == 2 && opts[0].rfind("Login", 0) == 0) {
				// 0.45 * 0.95 = 0.4275 >= 0.40 -> beam 2 reaches confident leaf (0.4275 < 0.50)
				return std::make_pair(
				    false, std::vector<std::pair<std::string, double>> {{opts[0], 0.95}, {opts[1], 0.05}});
			}
			return std::make_pair(true, std::vector<std::pair<std::string, double>> {});
		});

		DuckDB db(nullptr);
		Connection con(db);
		RegisterMockModel(con, "mock_tax", svr.Port(), "openai");
		con.Query("CREATE TABLE tickets (id VARCHAR PRIMARY KEY, text VARCHAR)");
		con.Query("INSERT INTO tickets VALUES ('T1', 'Cannot log in to billing portal')");
		con.Query("CREATE TABLE tax (node_id VARCHAR PRIMARY KEY, parent_id VARCHAR, label VARCHAR)");
		con.Query("INSERT INTO tax VALUES "
		          "('billing', NULL, 'Billing'), ('account', NULL, 'Account'), ('tech', NULL, 'Tech'), "
		          "('refunds', 'billing', 'Refunds'), ('invoices', 'billing', 'Invoices'), "
		          "('login', 'account', 'Login'), ('seats', 'account', 'Seats')");

		auto res = con.Query(
		    "SELECT leaf_id, path, confidence, abstained FROM decide_classify_tree("
		    "'tickets', 'text', 'tax', beam_width := 2, min_confidence := 0.40, model := 'mock_tax')");
		INFO((res->HasError() ? res->GetError() : ""));
		REQUIRE(!res->HasError());
		REQUIRE(res->RowCount() == 1);
		REQUIRE(duckdb_compat::ResultValue(*res, 0, 0).ToString() == "login");
		REQUIRE(duckdb_compat::ResultValue(*res, 1, 0).ToString() == "Account > Login");
		REQUIRE(duckdb_compat::ResultValue(*res, 2, 0).GetValue<double>() == Approx(0.4275).epsilon(1e-4));
		REQUIRE(duckdb_compat::ResultValue(*res, 3, 0).GetValue<bool>() == false);
	}

	SECTION("Refusal at level 2 preserves parent beam with abstained = true") {
		MockTaxonomyServer svr([](const std::string &, const std::string &, const std::vector<std::string> &opts) {
			if (opts.size() == 2 && opts[0].rfind("Billing", 0) == 0) {
				return std::make_pair(false, std::vector<std::pair<std::string, double>> {{opts[0], 0.85}, {opts[1], 0.15}});
			}
			return std::make_pair(true, std::vector<std::pair<std::string, double>> {});
		});

		DuckDB db(nullptr);
		Connection con(db);
		RegisterMockModel(con, "mock_tax", svr.Port(), "openai");
		con.Query("CREATE TABLE tickets (id VARCHAR PRIMARY KEY, text VARCHAR)");
		con.Query("INSERT INTO tickets VALUES ('T1', 'Refused at L2')");
		con.Query("CREATE TABLE tax (node_id VARCHAR PRIMARY KEY, parent_id VARCHAR, label VARCHAR)");
		con.Query("INSERT INTO tax VALUES "
		          "('billing', NULL, 'Billing'), ('tech', NULL, 'Technical'), "
		          "('refunds', 'billing', 'Refunds'), ('invoices', 'billing', 'Invoices')");

		auto res = con.Query(
		    "SELECT leaf_id, confidence, abstained FROM decide_classify_tree("
		    "'tickets', 'text', 'tax', beam_width := 1, min_confidence := 0.50, model := 'mock_tax')");
		INFO((res->HasError() ? res->GetError() : ""));
		REQUIRE(!res->HasError());
		REQUIRE(res->RowCount() == 1);
		REQUIRE(duckdb_compat::ResultValue(*res, 0, 0).ToString() == "billing");
		REQUIRE(duckdb_compat::ResultValue(*res, 1, 0).GetValue<double>() == Approx(0.85).epsilon(1e-6));
		REQUIRE(duckdb_compat::ResultValue(*res, 2, 0).GetValue<bool>() == true);
	}
}

TEST_CASE("decide_classify_tree guardrails: max_rows, TEMP table, SQL injection, EXPLAIN/EXPLAIN ANALYZE",
          "[anofox_decide][decide_taxonomy]") {
	MockTaxonomyServer svr([](const std::string &, const std::string &, const std::vector<std::string> &opts) {
		std::vector<std::pair<std::string, double>> dist;
		for (size_t i = 0; i < opts.size(); i++) {
			dist.emplace_back(opts[i], i == 0 ? 0.8 : 0.2);
		}
		return std::make_pair(false, dist);
	});

	DuckDB db(nullptr);
	Connection con(db);
	RegisterMockModel(con, "mock_tax", svr.Port());

	con.Query("CREATE TABLE tickets (id VARCHAR PRIMARY KEY, text VARCHAR)");
	con.Query("INSERT INTO tickets VALUES ('T1', 'a'), ('T2', 'b'), ('T3', 'c')");
	con.Query("CREATE TABLE tax (node_id VARCHAR PRIMARY KEY, parent_id VARCHAR, label VARCHAR)");
	con.Query("INSERT INTO tax VALUES ('billing', NULL, 'Billing'), ('tech', NULL, 'Technical')");

	SECTION("max_rows guardrail rejects oversized source with 0 model calls") {
		svr.ResetHits();
		auto res = con.Query(
		    "SELECT * FROM decide_classify_tree('tickets', 'text', 'tax', max_rows := 2, model := 'mock_tax')");
		REQUIRE(res->HasError());
		REQUIRE_THAT(res->GetError(), Contains("max_rows"));
		REQUIRE_THAT(res->GetError(), Contains("Fix:"));
		REQUIRE(svr.Hits() == 0);

		// Also verify > STANDARD_VECTOR_SIZE (2048) fails preflight with 0 model calls.
		con.Query("CREATE TABLE big_tickets AS SELECT 'T' || i::VARCHAR AS id, 'text ' || i::VARCHAR AS text "
		          "FROM range(2050) tbl(i)");
		svr.ResetHits();
		auto res_big = con.Query(
		    "SELECT * FROM decide_classify_tree('big_tickets', 'text', 'tax', max_rows := 2049, model := 'mock_tax')");
		REQUIRE(res_big->HasError());
		REQUIRE_THAT(res_big->GetError(), Contains("max_rows"));
		REQUIRE(svr.Hits() == 0);
	}

	SECTION("TEMP table rejected with actionable Fix message") {
		con.Query("CREATE TEMP TABLE tmp_tickets (id VARCHAR, text VARCHAR)");
		con.Query("INSERT INTO tmp_tickets VALUES ('1', 'hello')");
		auto res = con.Query("SELECT * FROM decide_classify_tree('tmp_tickets', 'text', 'tax', model := 'stub')");
		REQUIRE(res->HasError());
		REQUIRE_THAT(res->GetError(), Contains("TEMP"));
		REQUIRE_THAT(res->GetError(), Contains("Fix:"));
	}

	SECTION("SQL injection in source or taxonomy_table rejected") {
		auto r1 = con.Query(
		    "SELECT * FROM decide_classify_tree('tickets; DROP TABLE tickets', 'text', 'tax', model := 'stub')");
		REQUIRE(r1->HasError());
		auto r2 = con.Query(
		    "SELECT * FROM decide_classify_tree('tickets', 'text', 'tax; DROP TABLE tax', model := 'stub')");
		REQUIRE(r2->HasError());
	}

	SECTION("EXPLAIN resolves default model from setting and makes 0 model calls") {
		con.Query("SET anofox_decide_model = 'mock_tax'");
		svr.ResetHits();
		auto exp_def = con.Query("EXPLAIN SELECT * FROM decide_classify_tree('tickets', 'text', 'tax')");
		REQUIRE(!exp_def->HasError());
		REQUIRE(svr.Hits() == 0);
		const std::string plan_def = duckdb_compat::ResultValue(*exp_def, 1, 0).ToString();
		REQUIRE_THAT(plan_def, Contains("mock_tax"));
		REQUIRE_THAT(plan_def, !Contains("(default)"));
		REQUIRE_THAT(plan_def, !Contains("(unresolved)"));
	}

	SECTION("EXPLAIN makes 0 model calls and EXPLAIN ANALYZE + decide_stats work") {
		svr.ResetHits();
		auto exp = con.Query(
		    "EXPLAIN SELECT * FROM decide_classify_tree('tickets', 'text', 'tax', model := 'mock_tax')");
		REQUIRE(!exp->HasError());
		REQUIRE(svr.Hits() == 0);
		const std::string plan = duckdb_compat::ResultValue(*exp, 1, 0).ToString();
		REQUIRE_THAT(plan, Contains("Model"));
		REQUIRE_THAT(plan, Contains("Plan Calls"));
		REQUIRE_THAT(plan, Contains("0 (deferred to scan)"));

		auto ea = con.Query(
		    "EXPLAIN ANALYZE SELECT * FROM decide_classify_tree('tickets', 'text', 'tax', model := 'mock_tax')");
		REQUIRE(!ea->HasError());
		REQUIRE(svr.Hits() >= 1);
		if (HasDecideGetMetricsSupport()) {
			const std::string ea_str = duckdb_compat::ResultValue(*ea, 1, 0).ToString();
			REQUIRE_THAT(ea_str, Contains("Model Calls"));
		}

		auto stats = con.Query("SELECT scope, batches, questions FROM decide_stats() WHERE scope = 'last_query'");
		INFO((stats->HasError() ? stats->GetError() : ""));
		REQUIRE(!stats->HasError());
		REQUIRE(stats->RowCount() >= 1);
		REQUIRE(duckdb_compat::ResultValue(*stats, 1, 0).GetValue<int64_t>() >= 1);
	}
}

TEST_CASE("decide_classify_tree sends identical rows once per level", "[anofox_decide][decide_taxonomy]") {
	MockTaxonomyServer svr([](const std::string &, const std::string &, const std::vector<std::string> &opts) {
		std::vector<std::pair<std::string, double>> dist;
		for (size_t i = 0; i < opts.size(); i++) {
			dist.emplace_back(opts[i], i == 0 ? 0.9 : 0.1 / static_cast<double>(opts.size() - 1));
		}
		return std::make_pair(false, dist);
	});
	DuckDB db(nullptr);
	Connection con(db);
	RegisterMockModel(con, "mock_dup", svr.Port());
	con.Query("CREATE TABLE docs AS SELECT i AS id, 'same text' AS body FROM range(100) t(i)");
	con.Query("CREATE TABLE tax (id VARCHAR PRIMARY KEY, parent_id VARCHAR, label VARCHAR)");
	con.Query("INSERT INTO tax VALUES ('a', NULL, 'A'), ('b', NULL, 'B'), ('a1', 'a', 'A1'), ('a2', 'a', 'A2')");
	// One task per row and level: 99 hits on each of the two levels.
	auto res = con.Query("SELECT count(*), min(leaf_id), max(leaf_id) FROM decide_classify_tree('docs', 'body', 'tax', "
	                     "beam_width := 1, model := 'mock_dup')");
	INFO(res->GetError());
	REQUIRE(!res->HasError());
	CHECK(duckdb_compat::ResultValue(*res, 0, 0).GetValue<int64_t>() == 100);
	CHECK(duckdb_compat::ResultValue(*res, 1, 0).ToString() == "a1");
	CHECK(duckdb_compat::ResultValue(*res, 2, 0).ToString() == "a1");
	auto stats = con.Query("SELECT batches, dedup_hits FROM decide_stats() WHERE scope = 'last_query'");
	REQUIRE(stats->RowCount() == 1);
	CHECK(duckdb_compat::ResultValue(*stats, 0, 0).GetValue<int64_t>() == 2);
	CHECK(duckdb_compat::ResultValue(*stats, 1, 0).GetValue<int64_t>() == 2 * 99);
	CHECK(svr.Hits() == 2);
}

namespace {
//! Telemetry records nothing in CI unless this variable is set; the library reads it once and caches it.
struct TelemetryInCI {
	TelemetryInCI() {
		Set("1");
	}
	~TelemetryInCI() {
		Set("");
	}
	static void Set(const char *value) {
#ifdef _WIN32
		_putenv_s("DATAZOO_TELEMETRY_IN_CI", value);
#else
		setenv("DATAZOO_TELEMETRY_IN_CI", value, 1);
#endif
		PostHogTelemetry::ResetDetectionCacheForTesting();
	}
};
} // namespace

TEST_CASE("decide_join and decide_classify_tree record their function calls", "[anofox_decide][decide_taxonomy]") {
	// Usage counts go to the telemetry aggregator, not to decide_stats(). The transport is replaced, so nothing is sent.
	DuckDB db(nullptr);
	Connection con(db);
	con.Query("CREATE TABLE docs AS SELECT 1 AS id, 'text' AS body");
	con.Query("CREATE TABLE tax AS SELECT 'a' AS id, NULL::VARCHAR AS parent_id, 'A' AS label");
	TelemetryInCI record_in_ci;
	auto &telemetry = PostHogTelemetry::Instance();
	const bool was_enabled = telemetry.IsEnabled();
	std::mutex lock;
	std::string sent;
	telemetry.SetAutoFlushEnabledForTesting(false);
	telemetry.SetTransportForTesting(
	    [&](const std::string &, const std::string &, const std::vector<PostHogEvent> &events) {
		    std::lock_guard<std::mutex> guard(lock);
		    for (const auto &event : events) {
			    sent += event.GetPropertiesJson();
		    }
	    });
	telemetry.SetEnabled(true);
	auto tree = con.Query("SELECT * FROM decide_classify_tree('docs', 'body', 'tax', model := 'stub')");
	auto join = con.Query("SELECT * FROM decide_join('docs', 'docs', 'Same', model := 'stub')");
	telemetry.Flush();
	telemetry.SetEnabled(was_enabled);
	telemetry.SetTransportForTesting({});
	telemetry.SetAutoFlushEnabledForTesting(true);
	INFO(tree->GetError() << join->GetError());
	CHECK(!tree->HasError());
	CHECK(!join->HasError());
	CHECK_THAT(sent, Contains("decide_classify_tree"));
	CHECK_THAT(sent, Contains("decide_join"));
}

TEST_CASE("decide_classify_tree ignores composite primary keys during auto-discovery",
          "[anofox_decide][decide_taxonomy]") {
	DuckDB db(nullptr);
	Connection con(db);

	// 1. Source table with composite PK (order_id, line_no): must not auto-pick order_id as row_id.
	REQUIRE(!con.Query("CREATE TABLE comp_src (order_id INT, line_no INT, body VARCHAR, "
	                   "PRIMARY KEY (order_id, line_no))")
	             ->HasError());
	REQUIRE(!con.Query("INSERT INTO comp_src VALUES (42, 1, 'refund'), (42, 2, 'shipping')")->HasError());
	REQUIRE(!con.Query("CREATE TABLE good_tax (node_code VARCHAR PRIMARY KEY, parent_id VARCHAR, label VARCHAR)")
	             ->HasError());
	REQUIRE(!con.Query("INSERT INTO good_tax VALUES ('a', NULL, 'Billing'), ('b', NULL, 'Shipping')")->HasError());

	auto src_res = con.Query("SELECT row_id FROM decide_classify_tree('comp_src', 'body', 'good_tax', model := 'stub') "
	                         "ORDER BY row_id");
	INFO(src_res->GetError());
	REQUIRE(!src_res->HasError());
	REQUIRE(src_res->RowCount() == 2);
	CHECK(duckdb_compat::ResultValue(*src_res, 0, 0).ToString() == "1");
	CHECK(duckdb_compat::ResultValue(*src_res, 0, 1).ToString() == "2");

	// 2. Taxonomy table with composite PK (tenant_id, code): must not auto-pick tenant_id as id_col.
	REQUIRE(!con.Query("CREATE TABLE comp_tax_code (tenant_id INT, code VARCHAR, parent_id VARCHAR, label VARCHAR, "
	                   "PRIMARY KEY (tenant_id, code))")
	             ->HasError());
	REQUIRE(!con.Query("INSERT INTO comp_tax_code VALUES (1, 'a', NULL, 'Billing'), (1, 'b', NULL, 'Shipping')")
	             ->HasError());
	auto err_code = con.Query("SELECT * FROM decide_classify_tree('comp_src', 'body', 'comp_tax_code', model := 'stub')");
	REQUIRE(err_code->HasError());
	CHECK_THAT(err_code->GetError(), Contains("could not auto-discover id_col"));

	// Passing id_col explicitly succeeds when the chosen column has unique node ids.
	auto ok_explicit = con.Query("SELECT count(*) FROM decide_classify_tree('comp_src', 'body', 'comp_tax_code', "
	                             "id_col := 'code', model := 'stub')");
	INFO(ok_explicit->GetError());
	REQUIRE(!ok_explicit->HasError());
	CHECK(duckdb_compat::ResultValue(*ok_explicit, 0, 0).GetValue<int64_t>() == 2);

	// 3. Taxonomy table with composite PK (tenant_id, id): even a column named 'id' must not be auto-picked
	//    when it is a non-unique member of a composite PRIMARY KEY.
	REQUIRE(!con.Query("CREATE TABLE comp_tax_id (tenant_id INT, id VARCHAR, parent_id VARCHAR, label VARCHAR, "
	                   "PRIMARY KEY (tenant_id, id))")
	             ->HasError());
	REQUIRE(!con.Query("INSERT INTO comp_tax_id VALUES (1, 'a', NULL, 'Billing'), (1, 'b', NULL, 'Shipping')")
	             ->HasError());
	auto err_id = con.Query("SELECT * FROM decide_classify_tree('comp_src', 'body', 'comp_tax_id', model := 'stub')");
	REQUIRE(err_id->HasError());
	CHECK_THAT(err_id->GetError(), Contains("could not auto-discover id_col"));
}
