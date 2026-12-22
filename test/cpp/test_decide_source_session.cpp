// Source resolution and the read session shared by decide_check, decide_join, decide_map,
// decide_classify_tree and decide_plot: which relation a source name means, what the second
// connection inherits from the calling session, and that a source cannot write, hang or outgrow
// max_rows.

#include "catch.hpp"
#include "anofox_decide_extension.hpp"
#include "decide_source.hpp"
#include "decide_sql_catalog.hpp"

#include "duckdb.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb_compat.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"
#include "yyjson.hpp"

#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

using namespace duckdb;
using namespace duckdb::anofox;
using Catch::Matchers::Contains;

namespace {

//! Answers every question with p = 0.9 and counts the requests.
class CountingServer {
public:
	CountingServer() {
		svr_.Post("/decisions/v1/systemone",
		          [this](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
			          hits_++;
			          using namespace duckdb_yyjson;
			          std::string answers;
			          yyjson_doc *doc = yyjson_read(req.body.data(), req.body.size(), 0);
			          auto *questions = doc ? yyjson_obj_get(yyjson_doc_get_root(doc), "questions") : nullptr;
			          size_t idx = 0;
			          size_t max = 0;
			          yyjson_val *key = nullptr;
			          yyjson_val *question = nullptr;
			          yyjson_obj_foreach(questions, idx, max, key, question) {
				          answers += std::string(answers.empty() ? "" : ",") + "\"" + yyjson_get_str(key) +
				                     "\":{\"type\":\"noul\",\"noul\":0.9}";
			          }
			          yyjson_doc_free(doc);
			          res.set_content("{\"model\":\"mock\",\"answers\":{" + answers + "}}", "application/json");
		          });
		port_ = svr_.bind_to_any_port("127.0.0.1");
		thread_ = std::thread([this]() { svr_.listen_after_bind(); });
		svr_.wait_until_ready();
	}
	~CountingServer() {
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
	duckdb_httplib_openssl::Server svr_;
	std::thread thread_;
	std::atomic<int> hits_ {0};
	int port_ = 0;
};

using Rows = std::vector<std::vector<std::string>>;

struct SourceTestDB {
	DuckDB db;
	Connection con;

	SourceTestDB() : db(nullptr), con(db) {
		db.LoadStaticExtension<AnofoxDecideExtension>();
	}

	void Exec(const std::string &sql) {
		auto res = con.Query(sql);
		INFO("SQL: " << sql << "\nError: " << (res->HasError() ? res->GetError() : ""));
		REQUIRE_FALSE(res->HasError());
	}

	Rows Query(const std::string &sql) {
		auto res = con.Query(sql);
		INFO("SQL: " << sql << "\nError: " << (res->HasError() ? res->GetError() : ""));
		REQUIRE_FALSE(res->HasError());
		Rows rows;
		for (const auto &row : duckdb_compat::FetchRows(*res)) {
			rows.emplace_back();
			for (const auto &value : row) {
				rows.back().push_back(value.ToString());
			}
		}
		return rows;
	}

	std::string Error(const std::string &sql) {
		auto res = con.Query(sql);
		INFO("Expected an error from: " << sql);
		REQUIRE(res->HasError());
		return res->GetError();
	}

	void RegisterMock(const CountingServer &server) {
		Exec("CREATE SECRET mock_src (TYPE anofox_decide, SERVICE 'liquid', API_KEY 'k', SCOPE '127.0.0.1');");
		Exec("SELECT decide_register_model('mock-src', 'liquid', MAP {'endpoint': 'http://127.0.0.1:" +
		     std::to_string(server.Port()) + "'});");
	}

	std::string ScoredBatches() {
		return Query("SELECT coalesce(sum(batches), 0)::BIGINT FROM decide_stats()")[0][0];
	}
};

const char *const RULES = "MAP {'ok': 'Row is fine'}, model := 'stub'";

std::string CheckIds(SourceTestDB &t, const std::string &source) {
	std::string ids;
	for (const auto &row :
	     t.Query("SELECT row_id FROM decide_check('" + source + "', " + RULES + ") ORDER BY row_id")) {
		ids += (ids.empty() ? "" : ",") + row[0];
	}
	return ids;
}

} // namespace

TEST_CASE("decide sources resolve same-named relations like the calling session", "[anofox_decide][decide_source]") {
	SourceTestDB t;
	// Same names, other keys and columns, so that reading the wrong one is visible.
	t.Exec("CREATE TABLE main.t (id VARCHAR PRIMARY KEY, body VARCHAR)");
	t.Exec("INSERT INTO main.t VALUES ('main-1', 'main body')");
	t.Exec("CREATE SCHEMA s2");
	t.Exec("CREATE TABLE s2.t (body VARCHAR, code VARCHAR PRIMARY KEY, amount DOUBLE)");
	t.Exec("INSERT INTO s2.t VALUES ('s2 body', 's2-1', 1.5), ('s2 body too', 's2-2', 2.5)");
	t.Exec("COMMENT ON TABLE main.t IS 'comment of main.t'");
	t.Exec("COMMENT ON TABLE s2.t IS 'comment of s2.t'");
	t.Exec("CREATE TABLE main.tax (node VARCHAR PRIMARY KEY, parent_id VARCHAR REFERENCES main.tax(node), label VARCHAR)");
	t.Exec("INSERT INTO main.tax VALUES ('main-root', NULL, 'Main Root')");
	t.Exec("CREATE TABLE s2.tax (label VARCHAR, node_key VARCHAR PRIMARY KEY, parent_id VARCHAR)");
	t.Exec("INSERT INTO s2.tax VALUES ('S2 Root', 's2-root', NULL)");
	t.Exec("ATTACH ':memory:' AS archive");
	t.Exec("CREATE TABLE main.o2 (id VARCHAR PRIMARY KEY, body VARCHAR)");
	t.Exec("INSERT INTO main.o2 VALUES ('main-o2', 'x')");
	t.Exec("CREATE TABLE archive.o2 (body VARCHAR, order_no VARCHAR PRIMARY KEY)");
	t.Exec("INSERT INTO archive.o2 VALUES ('x', 'archive-o2')");

	const auto join_ids = [&]() {
		return t.Query("SELECT DISTINCT left_id FROM decide_join('t', 't', 'same thing', model := 'stub', "
		               "review_threshold := 0.4, threshold := 0.45) ORDER BY left_id")[0][0];
	};
	const auto map_columns = [&]() {
		std::string cols;
		for (const auto &row : t.Query("SELECT DISTINCT source_col FROM decide_map_columns('t', 't', model := 'stub') "
		                               "WHERE source_col IS NOT NULL ORDER BY 1")) {
			cols += (cols.empty() ? "" : ",") + row[0];
		}
		return cols;
	};
	const auto tree_leaf = [&]() {
		const auto rows = t.Query("SELECT row_id, path FROM decide_classify_tree('t', 'body', 'tax', model := 'stub') "
		                          "ORDER BY row_id");
		return rows[0][0] + "/" + rows[0][1];
	};
	const auto plot_sql = [&]() {
		return t.Query("SELECT data_sql FROM decide_plot('', source := 't', model := 'stub')")[0][0];
	};

	SECTION("default search path") {
		CHECK(CheckIds(t, "t") == "main-1");
		CHECK(join_ids() == "main-1");
		CHECK(map_columns() == "body,id");
		CHECK(tree_leaf() == "main-1/Main Root");
		CHECK_THAT(plot_sql(), Contains("\"main\".\"t\""));
	}
	SECTION("SET schema") {
		t.Exec("SET schema = 's2'");
		CHECK(CheckIds(t, "t") == "s2-1,s2-2");
		CHECK(join_ids() == "s2-1");
		CHECK(map_columns() == "amount,body,code");
		CHECK(tree_leaf() == "s2-1/S2 Root");
		CHECK_THAT(plot_sql(), Contains("\"s2\".\"t\""));
		// An unqualified name inside a SELECT goes through the read session's own search path.
		CHECK(CheckIds(t, "SELECT code AS id FROM t WHERE amount > 2") == "1");
		CHECK(t.Query("SELECT row_id FROM decide_check('SELECT * FROM t WHERE amount > 2', " + std::string(RULES) +
		              ", id_col := 'code')") == Rows {{"s2-2"}});
	}
	SECTION("USE schema and USE database") {
		t.Exec("USE s2");
		CHECK(CheckIds(t, "t") == "s2-1,s2-2");
		t.Exec("USE archive");
		CHECK(CheckIds(t, "o2") == "archive-o2");
		CHECK(CheckIds(t, "memory.main.o2") == "main-o2");
	}
	SECTION("search_path with several entries") {
		t.Exec("CREATE TABLE s2.only_s2 (id VARCHAR PRIMARY KEY, body VARCHAR)");
		t.Exec("INSERT INTO s2.only_s2 VALUES ('from-s2', 'x')");
		t.Exec("SET search_path = 'main,s2'");
		CHECK(CheckIds(t, "t") == "main-1");
		CHECK(CheckIds(t, "only_s2") == "from-s2");
		t.Exec("SET search_path = 's2,main'");
		CHECK(CheckIds(t, "t") == "s2-1,s2-2");
		CHECK(CheckIds(t, "o2") == "main-o2");
		CHECK(t.Query("SELECT row_id FROM decide_check('SELECT * FROM only_s2, (SELECT 1) one', " +
		              std::string(RULES) + ", id_col := 'id')") == Rows {{"from-s2"}});
	}
	SECTION("qualified names") {
		CHECK(CheckIds(t, "s2.t") == "s2-1,s2-2");
		CHECK(CheckIds(t, "archive.o2") == "archive-o2");
		CHECK(CheckIds(t, "archive.main.o2") == "archive-o2");
		CHECK(CheckIds(t, "main.o2") == "main-o2");
		CHECK(CheckIds(t, "\"memory\" . \"s2\".t") == "s2-1,s2-2");
		CHECK_THAT(t.Error("SELECT * FROM decide_check('\"t', " + std::string(RULES) + ")"), Contains("invalid source"));
		CHECK_THAT(t.Error("SELECT * FROM decide_check('nope.t', " + std::string(RULES) + ")"),
		           Contains("invalid source 'nope.t'"));
	}
	SECTION("map target and inline compile describe the same relation the SQL reads") {
		t.Exec("SET schema = 's2'");
		CHECK(t.Query("SELECT DISTINCT target_col FROM decide_map_columns('main.t', 't', model := 'stub') "
		              "WHERE target_col = 'id'")
		          .empty());
		DecideSqlRelation rel;
		REQUIRE(LookupDecideCatalogRelation(*t.con.context, "", "", "t", rel));
		CHECK(rel.schema == "s2");
		CHECK(rel.comment == "comment of s2.t");
		REQUIRE(LookupDecideCatalogRelation(*t.con.context, "", "archive", "o2", rel));
		CHECK(rel.catalog == "archive");
		CHECK_FALSE(LookupDecideCatalogRelation(*t.con.context, "", "", "missing", rel));
	}
}

TEST_CASE("decide sources reject TEMP relations that shadow permanent ones", "[anofox_decide][decide_source]") {
	SourceTestDB t;
	t.Exec("CREATE TABLE items (id VARCHAR PRIMARY KEY, body VARCHAR)");
	t.Exec("INSERT INTO items VALUES ('permanent', 'x')");
	t.Exec("CREATE TABLE tax (id VARCHAR PRIMARY KEY, parent_id VARCHAR, label VARCHAR)");
	t.Exec("INSERT INTO tax VALUES ('root', NULL, 'Root')");
	t.Exec("CREATE TEMP TABLE items (id VARCHAR PRIMARY KEY, body VARCHAR)");
	t.Exec("INSERT INTO items VALUES ('temporary', 'y')");

	const std::string rules = RULES;
	// "main" is also the schema of the TEMP catalog, so DuckDB itself reads main.items from there.
	REQUIRE(t.Query("SELECT id FROM main.items") == Rows {{"temporary"}});
	for (const std::string source :
	     {"items", "temp.items", "main.items", "SELECT * FROM items", "SELECT 1 AS id WHERE EXISTS (FROM items)",
	      "WITH c AS (SELECT * FROM items) SELECT * FROM c", "SELECT 1 AS id UNION ALL SELECT 2 FROM items",
	      "WITH items AS (SELECT * FROM items) SELECT * FROM items",
	      "SELECT * FROM (SELECT * FROM main.tax JOIN items USING (id))"}) {
		INFO("source: " << source);
		CHECK_THAT(t.Error("SELECT * FROM decide_check('" + source + "', " + rules + ")"),
		           Contains("TEMP") && Contains("Fix:"));
	}
	CHECK_THAT(t.Error("SELECT * FROM decide_join('items', 'tax', 'same', model := 'stub')"), Contains("TEMP"));
	CHECK_THAT(t.Error("SELECT * FROM decide_map_columns('items', 'tax', model := 'stub')"), Contains("TEMP"));
	CHECK_THAT(t.Error("SELECT * FROM decide_classify_tree('items', 'body', 'tax', model := 'stub')"), Contains("TEMP"));
	CHECK_THAT(t.Error("SELECT * FROM decide_plot('', source := 'items', model := 'stub')"), Contains("TEMP"));

	// Permanent tables, CTEs that only share the name, and VALUES lists stay usable.
	CHECK(CheckIds(t, "memory.main.items") == "permanent");
	CHECK(CheckIds(t, "SELECT * FROM memory.main.items") == "1");
	CHECK(CheckIds(t, "WITH items AS (SELECT 1 AS id) SELECT * FROM items") == "1");
	CHECK(CheckIds(t, "WITH RECURSIVE items AS (SELECT 1 AS id UNION ALL SELECT id + 1 FROM items WHERE id < 3) "
	                  "SELECT * FROM items") == "1,2,3");
	CHECK(CheckIds(t, "SELECT * FROM (VALUES (1), (2)) v(id)") == "1,2");
}

TEST_CASE("decide sources run in a read-only transaction", "[anofox_decide][decide_source]") {
	SourceTestDB t;
	t.Exec("CREATE SEQUENCE seq START 1");
	const auto error = t.Error("SELECT * FROM decide_check('SELECT nextval(''seq'') AS id', " + std::string(RULES) + ")");
	CHECK_THAT(error, Contains("read-only") || Contains("READ ONLY"));
	CHECK(t.Query("SELECT nextval('seq')") == Rows {{"1"}});

	SECTION("a failed query does not poison the session, and results outlive it") {
		t.Exec("CREATE TABLE nums AS SELECT i AS id, 'v' || i AS v FROM range(5000) r(i)");
		unique_ptr<QueryResult> res;
		idx_t row_count = 0;
		{
			DecideReadSession session(*t.con.context);
			CHECK(session.Query("SELECT nextval('seq')")->HasError());
			CHECK(session.Query("SELECT * FROM no_such_table")->HasError());
			CHECK(session.Query("SELECT error('boom') FROM nums")->HasError());
			res = session.Query("SELECT * FROM nums ORDER BY id", &row_count);
		}
		REQUIRE_FALSE(res->HasError());
		CHECK(row_count == 5000);
		const auto rows = duckdb_compat::FetchRows(*res);
		REQUIRE(rows.size() == 5000);
		CHECK(rows.back()[1].ToString() == "v4999");
	}
}

TEST_CASE("decide read session inherits the safety settings of the caller", "[anofox_decide][decide_source]") {
	CountingServer server;
	SourceTestDB t;
	t.Exec("SET GLOBAL anofox_decide_allow_remote = true");
	t.RegisterMock(server);
	t.Exec("CREATE TABLE items (id VARCHAR PRIMARY KEY, body VARCHAR)");
	t.Exec("INSERT INTO items VALUES ('a', 'x')");
	const std::string nested = "SELECT * FROM decide_check('SELECT id, decide_probability(''fine?'', body, model := "
	                           "''mock-src'') AS p FROM items', " +
	                           std::string(RULES) + ")";

	SECTION("session allow_remote = false beats the global true") {
		t.Exec("SET SESSION anofox_decide_allow_remote = false");
		CHECK_THAT(t.Error(nested), Contains("allow_remote"));
		CHECK(server.Hits() == 0);
	}
	SECTION("also when the configuration is locked") {
		t.Exec("SET SESSION anofox_decide_allow_remote = false");
		t.Exec("SET lock_configuration = true");
		CHECK_THAT(t.Error(nested), Contains("allow_remote"));
		CHECK(server.Hits() == 0);
		CHECK(CheckIds(t, "items") == "a");
	}
	SECTION("control: the same source reaches the server when the session allows it") {
		CHECK(t.Query(nested).size() == 1);
		CHECK(server.Hits() > 0);
	}
	SECTION("TimeZone") {
		if (t.con.Query("LOAD icu")->HasError()) {
			WARN("icu is not available in this build; TimeZone is not covered");
			return;
		}
		t.Exec("SET TimeZone = 'Asia/Tokyo'");
		DecideReadSession session(*t.con.context);
		auto res = session.Query("SELECT current_setting('TimeZone')");
		REQUIRE_FALSE(res->HasError());
		CHECK(duckdb_compat::FetchRows(*res)[0][0].ToString() == "Asia/Tokyo");
	}
}

TEST_CASE("decide sources detect columns that changed since planning", "[anofox_decide][decide_source]") {
	SourceTestDB t;
	t.Exec("CREATE TABLE tickets (id VARCHAR PRIMARY KEY, body VARCHAR)");
	t.Exec("INSERT INTO tickets VALUES ('T1', 'x')");
	t.Exec("CREATE TABLE tax (id VARCHAR, parent_id VARCHAR, label VARCHAR, descr VARCHAR)");
	t.Exec("INSERT INTO tax VALUES ('root', NULL, 'Root', 'd')");
	const std::string classify = "SELECT * FROM decide_classify_tree('tickets', 'body', 'tax', id_col := 'id', "
	                             "parent_col := 'parent_id', label_col := 'label', model := 'stub')";

	// The caller binds against its own uncommitted table; the read session still sees the committed one.
	for (const std::string ddl :
	     {"CREATE OR REPLACE TABLE tax AS SELECT 'pad' AS a, 1 AS b, 2 AS c, 3 AS d, 4 AS label, 5 AS parent_id, 6 AS id",
	      "CREATE OR REPLACE TABLE tax AS SELECT 1 AS id, 'x' AS parent_id, 'x' AS label, 'x' AS descr",
	      "CREATE OR REPLACE TABLE tax AS SELECT 'x' AS label, 'x' AS parent_id, 'x' AS id, 'x' AS descr"}) {
		INFO(ddl);
		t.Exec("BEGIN");
		t.Exec(ddl);
		const auto error = t.Error(classify);
		CHECK_THAT(error, Contains("Invalid Input Error") && Contains("schema mismatch") && Contains("taxonomy_table"));
		t.con.Query("ROLLBACK");
		CHECK(t.Query("SELECT 1") == Rows {{"1"}});
	}
	CHECK(t.Query(classify).size() == 1);

	// Binding and running agree on the odd cases: duplicate names, NULL-typed and nested columns.
	CHECK(CheckIds(t, "SELECT 1 AS a, 2 AS a, NULL AS n, [NULL] AS l, {''x'': NULL} AS s, ''e''::ENUM(''e'') AS e") == "1");
}

TEST_CASE("decide sources over max_rows fail before any model call", "[anofox_decide][decide_source]") {
	CountingServer server;
	SourceTestDB t;
	t.Exec("SET anofox_decide_allow_remote = true");
	t.RegisterMock(server);
	// More than one 2048-row chunk: the limit used to be noticed only after the first chunk was scored.
	t.Exec("CREATE TABLE big AS SELECT i::VARCHAR AS id, 'text ' || i AS body FROM range(5000) r(i)");
	t.Exec("CREATE TABLE tax (id VARCHAR PRIMARY KEY, parent_id VARCHAR, label VARCHAR)");
	t.Exec("INSERT INTO tax VALUES ('a', NULL, 'A'), ('b', NULL, 'B')");

	const auto before = t.ScoredBatches();
	CHECK_THAT(t.Error("SELECT * FROM decide_check('big', MAP {'r': 'ok'}, model := 'mock-src', max_rows := 4999)"),
	           Contains("exceeds max_rows (4999)"));
	CHECK_THAT(t.Error("SELECT * FROM decide_classify_tree('big', 'body', 'tax', model := 'mock-src', max_rows := 4999)"),
	           Contains("exceeds max_rows (4999)"));
	CHECK(server.Hits() == 0);
	CHECK(t.ScoredBatches() == before);

	// The limit itself is allowed, and the largest one does not overflow.
	const std::string count = "SELECT count(*) FROM decide_check('big', " + std::string(RULES) + ", max_rows := ";
	CHECK(t.Query(count + "5000)") == Rows {{"5000"}});
	CHECK(t.Query(count + "9223372036854775807)") == Rows {{"5000"}});
}

TEST_CASE("decide sources stop when the calling query is interrupted", "[anofox_decide][decide_source]") {
	SourceTestDB t;
	std::atomic<bool> done {false};
	std::string error;
	std::thread query([&]() {
		auto res = t.con.Query("SELECT * FROM decide_check('SELECT count(*) AS id FROM range(10000000) a(x), "
		                       "range(10000000) b(y) WHERE hash(x, y) = 42', " +
		                       std::string(RULES) + ")");
		error = res->HasError() ? res->GetError() : "query finished";
		done = true;
	});
	std::this_thread::sleep_for(std::chrono::milliseconds(300));
	CHECK_FALSE(done.load());
	const auto start = std::chrono::steady_clock::now();
	t.con.Interrupt();
	query.join();
	const auto elapsed = std::chrono::steady_clock::now() - start;
	CHECK(std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() < 2000);
	CHECK_THAT(error, Contains("Interrupted") || Contains("INTERRUPT"));
	CHECK(t.Query("SELECT 1") == Rows {{"1"}});
}

TEST_CASE("decide SELECT sources may end in a comment or a semicolon", "[anofox_decide][decide_source]") {
	SourceTestDB t;
	t.Exec("CREATE TABLE items (id VARCHAR PRIMARY KEY, name VARCHAR, amount DOUBLE)");
	t.Exec("INSERT INTO items VALUES ('a', 'Acme', 1), ('b', 'Bolt', 2)");
	for (const std::string tail : {" -- comment", ";", "; -- comment", " /* c */"}) {
		INFO("tail: " << tail);
		const std::string source = "'SELECT * FROM items" + tail + "'";
		CHECK_FALSE(t.Query("SELECT * FROM decide_join(" + source + ", " + source +
		                    ", 'same company', model := 'stub', include_unmatched := true)")
		                .empty());
		CHECK_THAT(t.Query("SELECT plot_sql FROM decide_plot('amount by name', source := " + source +
		                   ", model := 'stub')")[0][0],
		           Contains("items") && !Contains("--"));
		CHECK(t.Query("SELECT * FROM decide_check(" + source + ", " + RULES + ")").size() == 2);
	}
}

TEST_CASE("catalog sampling reads one bounded batch and never offers cut values", "[anofox_decide][decide_source]") {
	SourceTestDB t;
	t.Exec("CREATE TYPE color AS ENUM ('red', 'blue')");
	t.Exec("CREATE TABLE s (id INTEGER, city VARCHAR, blob_text VARCHAR, c color, \"odd \"\"name\" VARCHAR)");
	t.Exec("INSERT INTO s VALUES "
	       "(1, 'Paris', repeat('x', 256), 'red', 'q'), (2, 'Berlin', repeat('y', 257), 'blue', NULL), "
	       "(3, 'Paris', repeat('z', 5000), 'red', 'q'), (4, NULL, repeat('ä', 200), NULL, 'p'), (5, '', 'short', 'red', 'q')");

	DecideSqlRelation rel;
	REQUIRE(LookupDecideCatalogRelation(*t.con.context, "", "", "s", rel));
	const auto samples = [&](idx_t limit) {
		DecidePopulateSampleValues(*t.con.context, rel, limit);
		return rel.columns;
	};
	auto cols = samples(25);
	CHECK(cols[0].sample_values.empty()); // not a string column
	CHECK(cols[1].sample_values == vector<string> {"", "Berlin", "Paris"});
	CHECK(cols[2].sample_values == vector<string> {"short", string(256, 'x')});
	CHECK(cols[2].has_long_values);
	CHECK(cols[3].sample_values == vector<string> {"blue", "red"});
	CHECK(cols[4].sample_values == vector<string> {"p", "q"});
	CHECK_FALSE(cols[4].has_long_values);

	cols = samples(2);
	CHECK(cols[1].sample_values == vector<string> {"", "Berlin"});

	// One column that cannot be read does not cost the others their samples.
	t.Exec("CREATE VIEW v AS SELECT city, CASE WHEN id > 0 THEN error('boom') ELSE 'x' END AS bad FROM s");
	REQUIRE(LookupDecideCatalogRelation(*t.con.context, "", "", "v", rel));
	cols = samples(25);
	CHECK(cols[0].sample_values == vector<string> {"", "Berlin", "Paris"});
	CHECK(cols[1].sample_values.empty());
}
