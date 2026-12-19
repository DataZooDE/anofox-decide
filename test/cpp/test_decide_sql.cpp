#include "catch.hpp"
#include "anofox_decide_extension.hpp"
#include "decide_peg_dialect.hpp"
#include "decide_sql_engine.hpp"
#include "duckdb.hpp"
#include "duckdb_compat.hpp"
#include "yyjson.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"

#include <atomic>
#include <cstdlib>
#include <functional>
#include <thread>

using namespace duckdb;
using namespace duckdb::anofox;

namespace {

static void SetTestEnv(const char *name, const char *value) {
#ifdef _WIN32
	_putenv_s(name, value);
#else
	setenv(name, value, 1);
#endif
}

// Flexible loopback HTTP server supporting SystemOne JSON requests for testing
// Stage 1 table selection, batched slot resolution, near-tie clarification, and verify pass.
class DecideSqlLoopback {
public:
	using HandlerFn = std::function<std::string(const std::string &body)>;

	explicit DecideSqlLoopback(HandlerFn handler) : handler_(std::move(handler)) {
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

	~DecideSqlLoopback() {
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

	std::string Endpoint() const {
		return "http://127.0.0.1:" + std::to_string(port_);
	}

private:
	HandlerFn handler_;
	duckdb_httplib_openssl::Server svr_;
	std::thread thread_;
	std::atomic<int> hits_ {0};
	int port_ = 0;
};

struct DecideSqlFixture {
	DuckDB db;
	Connection con;

	DecideSqlFixture() : db(nullptr), con(db) {
		db.LoadStaticExtension<AnofoxDecideExtension>();
		auto res = con.Query("SET anofox_decide_allow_remote = true");
		REQUIRE_FALSE(res->HasError());
	}

	void Exec(const std::string &sql) {
		auto res = con.Query(sql);
		INFO("SQL: " << sql << "\nError: " << (res->HasError() ? res->GetError() : ""));
		REQUIRE_FALSE(res->HasError());
	}

	void RegisterMockRemote(const std::string &id, const DecideSqlLoopback &srv) {
		Exec("SELECT decide_register_model('" + id + "', 'liquid', options := MAP {'endpoint': '" + srv.Endpoint() +
		     "', 'key_env': 'ANOFOX_TEST_DUMMY_KEY'})");
	}
};

} // namespace

TEST_CASE("ExecuteDecideSql zero-template single table and empty catalog", "[decide_sql]") {
	DecideSqlFixture fx;

	// Empty catalog -> bind_error
	{
		DecideSqlOptions opts;
		opts.prompt = "Total spend";
		opts.model = "stub";
		opts.verify = false;
		auto res = ExecuteDecideSql(*fx.con.context, opts);
		REQUIRE(res.status == "bind_error");
		REQUIRE_FALSE(res.bind_ok);
		REQUIRE_FALSE(res.has_sql);
	}

	// Single table -> 0 model calls for table selection, bind_ok = true
	fx.Exec("CREATE TABLE card_spend (id INT, department VARCHAR, amount DOUBLE, spend_date DATE)");
	fx.Exec("INSERT INTO card_spend VALUES (1, 'Eng', 120.5, DATE '2025-03-10'), (2, 'Sales', 80.0, DATE '2025-04-01')");

	DecideSqlOptions opts;
	opts.prompt = "Total card spend by department";
	opts.model = "stub";
	opts.verify = false;
	auto res = ExecuteDecideSql(*fx.con.context, opts);
	INFO("SQL: " << res.sql << "\nErr: " << res.bind_error);
	REQUIRE(res.status == "ok");
	REQUIRE(res.bind_ok);
	REQUIRE(res.has_sql);
	REQUIRE(res.tables.size() == 1);
	REQUIRE(res.tables[0].find("card_spend") != std::string::npos);

	// Verify generated SQL actually executes cleanly
	auto q = fx.con.Query(res.sql);
	INFO("Generated SQL: " << res.sql << "\nErr: " << (q->HasError() ? q->GetError() : ""));
	REQUIRE_FALSE(q->HasError());
}

TEST_CASE("ExecuteDecideSql templated AST specialization and literal binding", "[decide_sql]") {
	DecideSqlFixture fx;
	fx.Exec("CREATE TABLE departments (department_id INT PRIMARY KEY, name VARCHAR)");
	fx.Exec("INSERT INTO departments VALUES (1, 'Engineering'), (2, 'Marketing')");
	fx.Exec("CREATE TABLE card_spend (id INT, department_id INT REFERENCES departments(department_id), amount DOUBLE, "
	        "spend_date DATE, category VARCHAR)");
	fx.Exec("INSERT INTO card_spend VALUES "
	        "(1, 1, 600.0, DATE '2025-03-15', 'Cloud'), "
	        "(2, 1, 800.0, DATE '2025-04-20', 'Travel'), "
	        "(3, 2, 1200.0, DATE '2025-04-25', 'Ads')");

	const std::string tpl =
	    "FROM card_spend s "
	    "JOIN? departments d USING (department_id) "
	    "SELECT "
	    "  ?dim[d.name, s.category, NONE] AS breakdown, "
	    "  ?agg[SUM, AVG, COUNT](s.amount) AS spend "
	    "WHERE? d.name = ?dept(SELECT DISTINCT name FROM departments ORDER BY name) "
	    "  AND? s.spend_date BETWEEN ?from:DATE AND ?to:DATE "
	    "  AND? s.amount >= ?min_amt:NUMBER "
	    "GROUP BY ALL "
	    "ORDER BY spend ?dir[DESC, ASC] "
	    "LIMIT? ?top_n:NUMBER";

	DecideSqlOptions opts;
	opts.prompt = "Average card spend for Engineering from March to May 2025 over 500 top 5";
	opts.template_sql = tpl;
	opts.model = "stub";
	opts.min_confidence = 0.0;
	opts.verify = false;

	auto res = ExecuteDecideSql(*fx.con.context, opts);
	INFO("SQL: " << res.sql << "\nErr: " << res.bind_error);
	REQUIRE(res.status == "ok");
	REQUIRE(res.bind_ok);
	REQUIRE(res.has_sql);
	REQUIRE(res.sql.find("2025-03-01") != std::string::npos);
	REQUIRE(res.sql.find("2025-05-31") != std::string::npos);

	// Verify execution
	auto q = fx.con.Query(res.sql);
	INFO("Err: " << (q->HasError() ? q->GetError() : ""));
	REQUIRE_FALSE(q->HasError());
}

TEST_CASE("ExecuteDecideSql prunes false optional clauses, NONE items, and orphaned join aliases", "[decide_sql]") {
	DecideSqlFixture fx;
	fx.Exec("CREATE TABLE departments (department_id INT PRIMARY KEY, name VARCHAR)");
	fx.Exec("INSERT INTO departments VALUES (1, 'Engineering')");
	fx.Exec("CREATE TABLE card_spend (id INT, department_id INT, amount DOUBLE, spend_date DATE)");
	fx.Exec("INSERT INTO card_spend VALUES (1, 1, 100.0, DATE '2025-03-10')");

	// Loopback server that returns false for JOIN?, WHERE?, AND?, LIMIT?, and NONE for ?dim
	DecideSqlLoopback srv([](const std::string &body) {
		auto *doc = duckdb_yyjson::yyjson_read(body.c_str(), body.size(), 0);
		auto *root = duckdb_yyjson::yyjson_doc_get_root(doc);
		auto *qs = duckdb_yyjson::yyjson_obj_get(root, "questions");

		auto *odoc = duckdb_yyjson::yyjson_mut_doc_new(nullptr);
		auto *oroot = duckdb_yyjson::yyjson_mut_obj(odoc);
		duckdb_yyjson::yyjson_mut_doc_set_root(odoc, oroot);
		auto *ans_obj = duckdb_yyjson::yyjson_mut_obj(odoc);

		duckdb_yyjson::yyjson_obj_iter iter;
		duckdb_yyjson::yyjson_obj_iter_init(qs, &iter);
		duckdb_yyjson::yyjson_val *k = nullptr;
		while ((k = duckdb_yyjson::yyjson_obj_iter_next(&iter)) != nullptr) {
			auto *v = duckdb_yyjson::yyjson_obj_iter_get_val(k);
			const char *id = duckdb_yyjson::yyjson_get_str(k);
			const char *kind = duckdb_yyjson::yyjson_get_str(duckdb_yyjson::yyjson_obj_get(v, "type"));
			auto *ao = duckdb_yyjson::yyjson_mut_obj(odoc);
			if (kind && std::string(kind) == "choice") {
				std::vector<std::string> all_opts;
				std::string chosen;
				auto *opts = duckdb_yyjson::yyjson_obj_get(v, "criteria");
				duckdb_yyjson::yyjson_obj_iter oiter;
				duckdb_yyjson::yyjson_obj_iter_init(opts, &oiter);
				duckdb_yyjson::yyjson_val *ok = nullptr;
				while ((ok = duckdb_yyjson::yyjson_obj_iter_next(&oiter)) != nullptr) {
					const char *s = duckdb_yyjson::yyjson_get_str(ok);
					if (!s) {
						continue;
					}
					std::string opt_s(s);
					all_opts.push_back(opt_s);
					if (opt_s == "NONE" || opt_s == "\"NONE\"" || opt_s.rfind("NONE (", 0) == 0) {
						chosen = opt_s;
					}
				}
				if (chosen.empty() && !all_opts.empty()) {
					chosen = all_opts[0];
				}
				duckdb_yyjson::yyjson_mut_obj_add_strcpy(odoc, ao, "type", "choice");
				duckdb_yyjson::yyjson_mut_obj_add_strcpy(odoc, ao, "choice", chosen.c_str());
				auto *dist = duckdb_yyjson::yyjson_mut_obj(odoc);
				if (all_opts.size() <= 1) {
					duckdb_yyjson::yyjson_mut_obj_add_val(odoc, dist, chosen.c_str(),
					                                      duckdb_yyjson::yyjson_mut_real(odoc, 1.0));
				} else {
					double rem = 0.05 / static_cast<double>(all_opts.size() - 1);
					for (const auto &o : all_opts) {
						duckdb_yyjson::yyjson_mut_obj_add(
						    dist, duckdb_yyjson::yyjson_mut_strcpy(odoc, o.c_str()),
						    duckdb_yyjson::yyjson_mut_real(odoc, (o == chosen) ? 0.95 : rem));
					}
				}
				duckdb_yyjson::yyjson_mut_obj_add_val(odoc, ao, "probabilities", dist);
			} else {
				double p = (id && std::string(id) == "verify_sql") ? 0.95 : 0.10;
				duckdb_yyjson::yyjson_mut_obj_add_strcpy(odoc, ao, "type", "noul");
				duckdb_yyjson::yyjson_mut_obj_add_real(odoc, ao, "noul", p);
			}
			duckdb_yyjson::yyjson_mut_obj_add_val(odoc, ans_obj, id, ao);
		}
		duckdb_yyjson::yyjson_mut_obj_add_val(odoc, oroot, "answers", ans_obj);
		char *raw = duckdb_yyjson::yyjson_mut_write(odoc, 0, nullptr);
		std::string out = raw ? std::string(raw) : "{}";
		if (raw) {
			free(raw);
		}
		duckdb_yyjson::yyjson_mut_doc_free(odoc);
		duckdb_yyjson::yyjson_doc_free(doc);
		return out;
	});

	SetTestEnv("ANOFOX_TEST_DUMMY_KEY", "test-key");
	fx.RegisterMockRemote("mock_prune", srv);

	const std::string tpl =
	    "FROM card_spend s "
	    "JOIN? departments d USING (department_id) "
	    "SELECT d.name AS dept_name, ?dim[s.id, NONE] AS extra, ?agg[SUM, COUNT](s.amount) AS total "
	    "WHERE? d.name = 'Engineering' "
	    "  AND? s.amount >= ?min_amt:NUMBER "
	    "GROUP BY ALL "
	    "LIMIT? ?top_n:NUMBER";

	DecideSqlOptions opts;
	opts.prompt = "Total card spend";
	opts.template_sql = tpl;
	opts.model = "mock_prune";
	opts.verify = true;

	auto res = ExecuteDecideSql(*fx.con.context, opts);
	INFO("SQL: " << res.sql << "\nErr: " << res.bind_error);
	REQUIRE(res.status == "ok");
	REQUIRE(res.bind_ok);
	// Pruned JOIN? departments d must also prune d.name from SELECT and WHERE!
	REQUIRE(res.sql.find("departments") == std::string::npos);
	REQUIRE(res.sql.find("d.name") == std::string::npos);
	REQUIRE(res.sql.find("NONE") == std::string::npos);

	auto q = fx.con.Query(res.sql);
	REQUIRE_FALSE(q->HasError());
}

TEST_CASE("ExecuteDecideSql near-tie table selection triggers needs_clarification", "[decide_sql]") {
	DecideSqlFixture fx;
	fx.Exec("CREATE TABLE orders_a (id INT, amount DOUBLE)");
	fx.Exec("CREATE TABLE orders_b (id INT, amount DOUBLE)");

	DecideSqlLoopback srv([](const std::string &body) {
		// Return near-tie distribution: 0.48 vs 0.45
		(void)body;
		return R"({"answers":{"table_select":{"type":"choice","choice":"orders_a","probabilities":{"orders_a":0.51,"orders_b":0.49}}}})";
	});
	SetTestEnv("ANOFOX_TEST_DUMMY_KEY", "test-key");
	fx.RegisterMockRemote("mock_tie", srv);

	DecideSqlOptions opts;
	opts.prompt = "Total orders";
	opts.model = "mock_tie";
	opts.verify = false;

	auto res = ExecuteDecideSql(*fx.con.context, opts);
	INFO("Status: " << res.status << "\nSQL: " << res.sql << "\nErr: " << res.bind_error);
	REQUIRE(res.status == "needs_clarification");
	REQUIRE_FALSE(res.has_sql);
	REQUIRE(res.has_clarification);
	REQUIRE(res.clarification.find("orders_a") != std::string::npos);
	REQUIRE(res.clarification.find("orders_b") != std::string::npos);
}

TEST_CASE("ExecuteDecideSql local_only blocks remote HTTP hits", "[decide_sql]") {
	DecideSqlFixture fx;
	fx.Exec("CREATE TABLE items (id INT, price DOUBLE)");

	DecideSqlLoopback srv([](const std::string &) {
		return R"({"answers":{}})";
	});
	SetTestEnv("ANOFOX_TEST_DUMMY_KEY", "test-key");
	fx.RegisterMockRemote("mock_remote", srv);

	DecideSqlOptions opts;
	opts.prompt = "Total price";
	opts.model = "mock_remote";
	opts.local_only = true;
	REQUIRE_THROWS(ExecuteDecideSql(*fx.con.context, opts));
	REQUIRE(srv.Hits() == 0);
}

TEST_CASE("SQL functions decide_sql, decide_query, and decide_sql_template", "[decide_sql]") {
	DecideSqlFixture fx;
	fx.Exec("CREATE TABLE sales (id INT, region VARCHAR, revenue DOUBLE, sale_date DATE)");
	fx.Exec("INSERT INTO sales VALUES (1, 'EMEA', 100.0, DATE '2025-01-10'), (2, 'US', 250.0, DATE '2025-02-15')");

	// decide_sql_template()
	{
		auto r = fx.con.Query("SELECT decide_sql_template()");
		INFO("Err: " << (r->HasError() ? r->GetError() : ""));
		REQUIRE_FALSE(r->HasError());
		REQUIRE(r->RowCount() == 1);
		auto tpl = duckdb_compat::ResultValue(*r, 0, 0).ToString();
		REQUIRE(tpl.find("sales") != std::string::npos);
	}

	// decide_sql(...)
	std::string generated_sql;
	{
		auto r = fx.con.Query("SELECT sql, status, bind_ok, array_length(tables) FROM decide_sql('Total revenue', "
		                      "model := 'stub', verify := false)");
		INFO("Err: " << (r->HasError() ? r->GetError() : ""));
		REQUIRE_FALSE(r->HasError());
		REQUIRE(r->RowCount() == 1);
		generated_sql = duckdb_compat::ResultValue(*r, 0, 0).ToString();
		REQUIRE(duckdb_compat::ResultValue(*r, 1, 0).ToString() == "ok");
		REQUIRE(duckdb_compat::ResultValue(*r, 2, 0).GetValue<bool>() == true);
		REQUIRE(duckdb_compat::ResultValue(*r, 3, 0).GetValue<int64_t>() == 1);
	}

	// decide_query(...) via bind_replace
	{
		auto r = fx.con.Query("SELECT * FROM decide_query('Total revenue', model := 'stub', verify := false)");
		INFO("Generated SQL: " << generated_sql << "\nErr: " << (r->HasError() ? r->GetError() : ""));
		REQUIRE_FALSE(r->HasError());
		REQUIRE(r->RowCount() >= 1);
	}

	// decide_query(...) throws actionable error when min_confidence is higher than stub binary confidence (0.5)
	{
		auto r = fx.con.Query("SELECT * FROM decide_query('Total revenue', 'FROM sales SELECT ?agg[SUM, COUNT](revenue) "
		                      "AS total LIMIT? 5', model := 'stub', min_confidence := 1.0, verify := false)");
		REQUIRE(r->HasError());
		INFO("Err: " << r->GetError());
		REQUIRE(r->GetError().find("decide_sql") != std::string::npos);
	}

	// decide_sql_template 1-arg and 5-arg overloads
	{
		auto r1 = fx.con.Query("SELECT decide_sql_template('sales')");
		REQUIRE_FALSE(r1->HasError());
		REQUIRE(duckdb_compat::ResultValue(*r1, 0, 0).ToString().find("sales") != std::string::npos);

		auto r5 = fx.con.Query("SELECT decide_sql_template(NULL, NULL, ['sales'], true, 10)");
		REQUIRE_FALSE(r5->HasError());
		REQUIRE(duckdb_compat::ResultValue(*r5, 0, 0).ToString().find("sales") != std::string::npos);
	}
}

TEST_CASE("ExecuteDecideSql BOOL, qualified TABLE_CHOICE, Top-5 vs over-500, open-ended date, GROUP BY ALL & ORDER BY NONE",
          "[decide_sql]") {
	DecideSqlFixture fx;
	fx.Exec("ATTACH ':memory:' AS ext_db");
	fx.Exec("CREATE TABLE ext_db.main.invoices (id INT, amount DOUBLE, issued_at DATE, active BOOLEAN)");
	fx.Exec("INSERT INTO ext_db.main.invoices VALUES (1, 600.0, DATE '2025-02-01', true), (2, 100.0, DATE '2024-12-01', true)");
	fx.Exec("CREATE TABLE card_spend (id INT, amount DOUBLE)");

	// 1. Qualified TABLE_CHOICE + ?flag:BOOL + "Top 5 ... over 500" + "since Jan 2025" (open-ended) + ?dir[DESC, ASC]
	{
		const std::string tpl =
		    "SELECT t.id, t.amount "
		    "FROM ?tbl[ext_db.main.invoices, card_spend] AS t "
		    "WHERE? t.active = ?flag:BOOL "
		    "  AND? t.issued_at >= ?from:DATE "
		    "  AND? t.amount >= ?min_amt:NUMBER "
		    "ORDER BY t.amount ?dir[DESC, ASC] "
		    "LIMIT? ?top_n:NUMBER";

		DecideSqlOptions opts;
		opts.prompt = "Top 5 active invoices since Jan 2025 over 500";
		opts.template_sql = tpl;
		opts.model = "stub";
		opts.min_confidence = 0.0;
		opts.verify = false;

		auto res = ExecuteDecideSql(*fx.con.context, opts);
		INFO("SQL: " << res.sql << "\nErr: " << res.bind_error);
		REQUIRE(res.status == "ok");
		REQUIRE(res.bind_ok);
		REQUIRE(res.sql.find("ext_db.main.invoices") != std::string::npos);
		REQUIRE(res.sql.find("2025-01-01") != std::string::npos);
		REQUIRE(res.sql.find("500") != std::string::npos);
		REQUIRE(res.sql.find("LIMIT ") != std::string::npos);
		REQUIRE(res.sql.find("DESC") != std::string::npos);
		auto q = fx.con.Query(res.sql);
		REQUIRE_FALSE(q->HasError());
	}

	// 2. Duplicate slot names in decide_sql MAP + GROUP BY ALL cleanup + ORDER BY dropped alias
	{
		DecideSqlLoopback srv([](const std::string &body) {
			auto *doc = duckdb_yyjson::yyjson_read(body.c_str(), body.size(), 0);
			auto *root = duckdb_yyjson::yyjson_doc_get_root(doc);
			auto *qs = duckdb_yyjson::yyjson_obj_get(root, "questions");

			auto *odoc = duckdb_yyjson::yyjson_mut_doc_new(nullptr);
			auto *oroot = duckdb_yyjson::yyjson_mut_obj(odoc);
			duckdb_yyjson::yyjson_mut_doc_set_root(odoc, oroot);
			auto *ans_obj = duckdb_yyjson::yyjson_mut_obj(odoc);

			duckdb_yyjson::yyjson_obj_iter iter;
			duckdb_yyjson::yyjson_obj_iter_init(qs, &iter);
			duckdb_yyjson::yyjson_val *k = nullptr;
			while ((k = duckdb_yyjson::yyjson_obj_iter_next(&iter)) != nullptr) {
				auto *v = duckdb_yyjson::yyjson_obj_iter_get_val(k);
				const char *id = duckdb_yyjson::yyjson_get_str(k);
				const char *kind = duckdb_yyjson::yyjson_get_str(duckdb_yyjson::yyjson_obj_get(v, "type"));
				auto *ao = duckdb_yyjson::yyjson_mut_obj(odoc);
				if (kind && std::string(kind) == "choice") {
					std::vector<std::string> all_opts;
					std::string chosen;
					auto *opts = duckdb_yyjson::yyjson_obj_get(v, "criteria");
					duckdb_yyjson::yyjson_obj_iter oiter;
					duckdb_yyjson::yyjson_obj_iter_init(opts, &oiter);
					duckdb_yyjson::yyjson_val *ok = nullptr;
					while ((ok = duckdb_yyjson::yyjson_obj_iter_next(&oiter)) != nullptr) {
						const char *s = duckdb_yyjson::yyjson_get_str(ok);
						if (!s) {
							continue;
						}
						std::string opt_s(s);
						all_opts.push_back(opt_s);
						if (opt_s == "NONE" || opt_s == "\"NONE\"" || opt_s.rfind("NONE (", 0) == 0) {
							chosen = opt_s;
						}
					}
					if (chosen.empty() && !all_opts.empty()) {
						chosen = all_opts[0];
					}
					duckdb_yyjson::yyjson_mut_obj_add_strcpy(odoc, ao, "type", "choice");
					duckdb_yyjson::yyjson_mut_obj_add_strcpy(odoc, ao, "choice", chosen.c_str());
					auto *dist = duckdb_yyjson::yyjson_mut_obj(odoc);
					if (all_opts.size() <= 1) {
						duckdb_yyjson::yyjson_mut_obj_add(dist, duckdb_yyjson::yyjson_mut_strcpy(odoc, chosen.c_str()),
						                                  duckdb_yyjson::yyjson_mut_real(odoc, 1.0));
					} else {
						double rem = 0.05 / static_cast<double>(all_opts.size() - 1);
						for (const auto &o : all_opts) {
							duckdb_yyjson::yyjson_mut_obj_add(
							    dist, duckdb_yyjson::yyjson_mut_strcpy(odoc, o.c_str()),
							    duckdb_yyjson::yyjson_mut_real(odoc, (o == chosen) ? 0.95 : rem));
						}
					}
					duckdb_yyjson::yyjson_mut_obj_add_val(odoc, ao, "probabilities", dist);
				} else {
					duckdb_yyjson::yyjson_mut_obj_add_strcpy(odoc, ao, "type", "noul");
					duckdb_yyjson::yyjson_mut_obj_add_real(odoc, ao, "noul", 0.90);
				}
				duckdb_yyjson::yyjson_mut_obj_add_val(odoc, ans_obj, id, ao);
			}
			duckdb_yyjson::yyjson_mut_obj_add_val(odoc, oroot, "answers", ans_obj);
			char *raw = duckdb_yyjson::yyjson_mut_write(odoc, 0, nullptr);
			std::string out = raw ? std::string(raw) : "{}";
			if (raw) {
				free(raw);
			}
			duckdb_yyjson::yyjson_mut_doc_free(odoc);
			duckdb_yyjson::yyjson_doc_free(doc);
			return out;
		});
		SetTestEnv("ANOFOX_TEST_DUMMY_KEY", "test-key");
		fx.RegisterMockRemote("mock_dup", srv);

		auto r = fx.con.Query(
		    "SELECT sql, status, bind_ok, map_keys(slots) FROM decide_sql('Show amounts', "
		    "'FROM card_spend SELECT ?x[amount, id] AS amt, ?x[id, NONE] AS breakdown GROUP BY ALL ORDER BY breakdown', "
		    "model := 'mock_dup', verify := false)");
		INFO("Err: " << (r->HasError() ? r->GetError() : ""));
		REQUIRE_FALSE(r->HasError());
		auto sql = duckdb_compat::ResultValue(*r, 0, 0).ToString();
		REQUIRE(duckdb_compat::ResultValue(*r, 1, 0).ToString() == "ok");
		REQUIRE(duckdb_compat::ResultValue(*r, 2, 0).GetValue<bool>() == true);
		REQUIRE(sql.find("GROUP BY ALL") == std::string::npos);
		REQUIRE(sql.find("breakdown") == std::string::npos);
	}
}

TEST_CASE("ExecuteDecideSql rejects out-of-whitelist model choice (injection safety)", "[decide_sql]") {
	DecideSqlFixture fx;
	fx.Exec("CREATE TABLE card_spend (id INT, amount DOUBLE)");

	DecideSqlLoopback srv([](const std::string &) {
		return R"({"answers":{"__anofox_slot_0":{"type":"choice","choice":"(SELECT 1); DROP TABLE card_spend","probabilities":{"SUM":0.05,"AVG":0.95}}}})";
	});
	SetTestEnv("ANOFOX_TEST_DUMMY_KEY", "test-key");
	fx.RegisterMockRemote("mock_evil", srv);

	DecideSqlOptions opts;
	opts.prompt = "Total spend";
	opts.template_sql = "FROM card_spend SELECT ?agg[SUM, AVG](amount)";
	opts.model = "mock_evil";
	opts.verify = false;
	REQUIRE_THROWS(ExecuteDecideSql(*fx.con.context, opts));
}

TEST_CASE("DECIDE PEG dialect E2E with DECIDE and DECIDE SQL", "[decide_sql]") {
	if (!HasDecidePegDialectSupport()) {
		return;
	}
	DecideSqlFixture fx;
	fx.Exec("CREATE TABLE sales (id INT, region VARCHAR, revenue DOUBLE)");
	fx.Exec("INSERT INTO sales VALUES (1, 'EMEA', 100.0), (2, 'US', 250.0)");
	fx.Exec("SET anofox_decide_model = 'stub'");
	fx.Exec("SET current_dialect = 'decide'");

	auto r_sql = fx.con.Query("DECIDE SQL 'Total revenue' WITH (verify = false)");
	INFO("Err: " << (r_sql->HasError() ? r_sql->GetError() : ""));
	REQUIRE_FALSE(r_sql->HasError());
	REQUIRE(r_sql->RowCount() == 1);
	REQUIRE(duckdb_compat::ResultValue(*r_sql, 1, 0).ToString() == "ok");

	auto r_exec = fx.con.Query("DECIDE 'Total revenue' WITH (verify = false)");
	INFO("Err: " << (r_exec->HasError() ? r_exec->GetError() : ""));
	REQUIRE_FALSE(r_exec->HasError());
	REQUIRE(r_exec->RowCount() >= 1);
}

TEST_CASE("ExecuteDecideSql rewrites synthesized COUNT to COUNT(*), deduplicates shared literal filters, and flags unmatched grouping",
          "[decide_sql]") {
	DecideSqlFixture fx;
	fx.Exec(R"(
		CREATE TABLE tickets (
			ticket_id INTEGER PRIMARY KEY,
			created_at DATE,
			language VARCHAR,
			team VARCHAR,
			team_pred VARCHAR,
			refund BOOLEAN,
			frustration DOUBLE,
			p_refund DOUBLE
		);
		INSERT INTO tickets VALUES
			(1, DATE '2025-03-01', 'English', 'billing', 'billing', true,  0.88, 0.91),
			(2, DATE '2025-03-10', 'German',  'billing', 'billing', false, 0.64, 0.20),
			(3, DATE '2025-04-05', 'English', 'defect',  'other',   true,  0.72, 0.80);
	)");

	// Loopback server returning clean uniform-ish choices (lets Bayesian schema-linking + verify_dim_match run)
	DecideSqlLoopback srv([](const std::string &body) {
		auto *doc = duckdb_yyjson::yyjson_read(body.c_str(), body.size(), 0);
		auto *root = duckdb_yyjson::yyjson_doc_get_root(doc);
		auto *qs = duckdb_yyjson::yyjson_obj_get(root, "questions");

		auto *odoc = duckdb_yyjson::yyjson_mut_doc_new(nullptr);
		auto *oroot = duckdb_yyjson::yyjson_mut_obj(odoc);
		duckdb_yyjson::yyjson_mut_doc_set_root(odoc, oroot);
		auto *ans_obj = duckdb_yyjson::yyjson_mut_obj(odoc);

		duckdb_yyjson::yyjson_obj_iter iter;
		duckdb_yyjson::yyjson_obj_iter_init(qs, &iter);
		duckdb_yyjson::yyjson_val *k = nullptr;
		while ((k = duckdb_yyjson::yyjson_obj_iter_next(&iter)) != nullptr) {
			auto *v = duckdb_yyjson::yyjson_obj_iter_get_val(k);
			const char *id = duckdb_yyjson::yyjson_get_str(k);
			const char *kind = duckdb_yyjson::yyjson_get_str(duckdb_yyjson::yyjson_obj_get(v, "type"));
			auto *ao = duckdb_yyjson::yyjson_mut_obj(odoc);
			if (kind && std::string(kind) == "choice") {
				std::vector<std::string> all_opts;
				auto *opts = duckdb_yyjson::yyjson_obj_get(v, "criteria");
				duckdb_yyjson::yyjson_obj_iter oiter;
				duckdb_yyjson::yyjson_obj_iter_init(opts, &oiter);
				duckdb_yyjson::yyjson_val *ok = nullptr;
				while ((ok = duckdb_yyjson::yyjson_obj_iter_next(&oiter)) != nullptr) {
					const char *s = duckdb_yyjson::yyjson_get_str(ok);
					if (s) {
						all_opts.emplace_back(s);
					}
				}
				std::string chosen = all_opts.empty() ? "" : all_opts[0];
				duckdb_yyjson::yyjson_mut_obj_add_strcpy(odoc, ao, "type", "choice");
				duckdb_yyjson::yyjson_mut_obj_add_strcpy(odoc, ao, "choice", chosen.c_str());
				auto *dist = duckdb_yyjson::yyjson_mut_obj(odoc);
				double p = all_opts.empty() ? 1.0 : (1.0 / static_cast<double>(all_opts.size()));
				for (const auto &o : all_opts) {
					duckdb_yyjson::yyjson_mut_obj_add(dist, duckdb_yyjson::yyjson_mut_strcpy(odoc, o.c_str()),
					                                  duckdb_yyjson::yyjson_mut_real(odoc, p));
				}
				duckdb_yyjson::yyjson_mut_obj_add_val(odoc, ao, "probabilities", dist);
			} else {
				double p = (id && std::string(id) == "verify_dim_match") ? 0.20 : 0.90;
				duckdb_yyjson::yyjson_mut_obj_add_strcpy(odoc, ao, "type", "noul");
				duckdb_yyjson::yyjson_mut_obj_add_real(odoc, ao, "noul", p);
			}
			duckdb_yyjson::yyjson_mut_obj_add_val(odoc, ans_obj, id, ao);
		}
		duckdb_yyjson::yyjson_mut_obj_add_val(odoc, oroot, "answers", ans_obj);
		char *raw = duckdb_yyjson::yyjson_mut_write(odoc, 0, nullptr);
		std::string out = raw ? std::string(raw) : "{}";
		if (raw) {
			free(raw);
		}
		duckdb_yyjson::yyjson_mut_doc_free(odoc);
		duckdb_yyjson::yyjson_doc_free(doc);
		return out;
	});
	SetTestEnv("ANOFOX_TEST_DUMMY_KEY", "test-key");
	fx.RegisterMockRemote("mock_ent", srv);

	// 1. "How many tickets by refund flag": COUNT(*) rewrite + boolean dim suppresses contradictory WHERE refund = true
	{
		DecideSqlOptions opts;
		opts.prompt = "How many tickets by refund flag";
		opts.model = "mock_ent";
		opts.verify = true;
		auto res = ExecuteDecideSql(*fx.con.context, opts);
		INFO("SQL: " << res.sql << "\nClar: " << res.clarification);
		REQUIRE(res.status == "ok");
		REQUIRE(res.bind_ok);
		REQUIRE(res.sql.find("count(*)") != std::string::npos);
		REQUIRE(res.sql.find("WHERE") == std::string::npos);
		// Pruned filter_refund must NOT leak into result.slots
		for (const auto &kv : res.slots) {
			REQUIRE(kv.first != "filter_refund");
		}
	}

	// 2. "Average frustration by language for billing": deduplicates team vs team_pred to single WHERE team = 'billing'
	{
		DecideSqlOptions opts;
		opts.prompt = "Average frustration by language for billing";
		opts.model = "mock_ent";
		opts.verify = true;
		auto res = ExecuteDecideSql(*fx.con.context, opts);
		INFO("SQL: " << res.sql << "\nClar: " << res.clarification);
		REQUIRE(res.status == "ok");
		REQUIRE(res.bind_ok);
		REQUIRE(res.sql.find("t0.team = 'billing'") != std::string::npos);
		REQUIRE(res.sql.find("team_pred") == std::string::npos);
	}

	// 3. Unknown grouping column "Show frustration by sales rep" -> needs_clarification (never hallucinates column)
	{
		DecideSqlOptions opts;
		opts.prompt = "Average frustration by sales rep";
		opts.model = "mock_ent";
		opts.verify = true;
		auto res = ExecuteDecideSql(*fx.con.context, opts);
		INFO("Status: " << res.status << "\nSQL: " << res.sql);
		REQUIRE(res.status == "needs_clarification");
		REQUIRE_FALSE(res.has_sql);
		REQUIRE(res.has_clarification);
		REQUIRE(res.clarification.find("sales rep") != std::string::npos);
	}

	// 4. Repro 1: "Average refund probability by team" must NOT spuriously inject WHERE refund = true
	//    (because "refund" only names the numeric metric p_refund, not a boolean filter)
	{
		DecideSqlOptions opts;
		opts.prompt = "Average refund probability by team";
		opts.model = "mock_ent";
		opts.verify = false;
		auto res = ExecuteDecideSql(*fx.con.context, opts);
		INFO("SQL: " << res.sql);
		REQUIRE(res.status == "ok");
		REQUIRE(res.bind_ok);
		REQUIRE(res.sql.find("refund = true") == std::string::npos);
		REQUIRE(res.sql.find("p_refund") != std::string::npos);
	}

	// 5. Repro 3: "Average frustration by language excluding billing" must NOT inject WHERE team = 'billing'
	{
		DecideSqlOptions opts;
		opts.prompt = "Average frustration by language excluding billing";
		opts.model = "mock_ent";
		opts.verify = false;
		auto res = ExecuteDecideSql(*fx.con.context, opts);
		INFO("SQL: " << res.sql);
		REQUIRE(res.bind_ok);
		REQUIRE(res.sql.find("= 'billing'") == std::string::npos);
	}

	// 6. Repro 2: "Count of latest orders by region" must NOT match boolean is_late ("latest" != "late")
	{
		fx.Exec(R"(
			CREATE TABLE shipments (
				ship_id INTEGER PRIMARY KEY,
				region VARCHAR,
				flag_code VARCHAR,
				days DOUBLE,
				is_late BOOLEAN
			);
			INSERT INTO shipments VALUES (1, 'eu', 'N', 5.0, true), (2, 'us', 'Y', 3.0, false);
		)");
		DecideSqlOptions opts;
		opts.prompt = "Count of latest shipments by region";
		opts.scope.tables = {"shipments"};
		opts.model = "mock_ent";
		opts.verify = false;
		auto res = ExecuteDecideSql(*fx.con.context, opts);
		INFO("SQL: " << res.sql);
		REQUIRE(res.status == "ok");
		REQUIRE(res.bind_ok);
		REQUIRE(res.sql.find("is_late") == std::string::npos);
	}
}
