#include "catch.hpp"
#include "decide_row_state.hpp"

#include "duckdb.hpp"
#include "duckdb_compat.hpp"
#include "duckdb/main/extension/extension_loader.hpp"

#include <string>

using namespace duckdb;
using namespace duckdb::anofox;
using Catch::Matchers::Contains;

namespace {

[[maybe_unused]] QueryResult &Res(QueryResult &r) {
	return r;
}
template <class RESULT>
[[maybe_unused]] QueryResult &Res(unique_ptr<RESULT> &r) {
	return *r;
}
template <class RESULT>
[[maybe_unused]] QueryResult &Res(unique_ptr<RESULT> &&r) {
	static thread_local unique_ptr<QueryResult> keep;
	keep = std::move(r);
	return *keep;
}
#define REQUIRE_NO_FAIL(x)                                                                                             \
	do {                                                                                                               \
		auto &nf_result = Res(x);                                                                                      \
		INFO(nf_result.GetError());                                                                                    \
		REQUIRE(!nf_result.HasError());                                                                                \
	} while (0)

} // namespace

TEST_CASE("decide_row_state formats scalars, NULLs, and JSON escaping", "[anofox_decide][decide_row_state]") {
	DuckDB db(nullptr);
	ExtensionLoader loader(*db.instance, "anofox_decide");
	RegisterDecideRowState(loader);

	Connection con(db);
	REQUIRE_NO_FAIL(con.Query(R"(
		CREATE TABLE events (
			id INTEGER,
			amount DOUBLE,
			active BOOLEAN,
			note VARCHAR
		);
		INSERT INTO events VALUES
			(1, 42.5, true, E'Line 1\n"quoted" \\ slash'),
			(2, NULL, false, NULL),
			(NULL, NULL, NULL, NULL);
	)"));

	auto res = con.Query("SELECT decide_row_state(id, amount, active, note) AS st FROM events");
	REQUIRE_NO_FAIL(res);
	auto rows = ::duckdb_compat::FetchRows(*res);
	REQUIRE(rows.size() == 3);

	// Row 0: compact JSON, numeric/bool unquoted, string escaped
	auto row0 = rows[0][0].ToString();
	REQUIRE_THAT(row0, Contains("\"id\":1"));
	REQUIRE_THAT(row0, Contains("\"amount\":42.5"));
	REQUIRE_THAT(row0, Contains("\"active\":true"));
	REQUIRE_THAT(row0, Contains("\"note\":\"Line 1\\n\\\"quoted\\\" \\\\ slash\""));

	// Row 1: NULL fields omitted, non-NULL fields kept
	auto row1 = rows[1][0].ToString();
	REQUIRE_THAT(row1, Contains("\"id\":2"));
	REQUIRE_THAT(row1, Contains("\"active\":false"));
	REQUIRE(row1.find("amount") == std::string::npos);
	REQUIRE(row1.find("note") == std::string::npos);

	// Row 2: all arguments NULL -> returns SQL NULL
	REQUIRE(rows[2][0].IsNull());

	// Primary name anofox_decide_row_state works identically
	auto res_primary = con.Query("SELECT anofox_decide_row_state(10, 'ok')");
	REQUIRE_NO_FAIL(res_primary);
	auto rows_primary = ::duckdb_compat::FetchRows(*res_primary);
	REQUIRE(rows_primary.size() == 1);
	REQUIRE(!rows_primary[0][0].IsNull());
}

TEST_CASE("decide_row_state deduplicates JOIN column names and supports COLUMNS(*)",
          "[anofox_decide][decide_row_state]") {
	DuckDB db(nullptr);
	ExtensionLoader loader(*db.instance, "anofox_decide");
	RegisterDecideRowState(loader);

	Connection con(db);
	REQUIRE_NO_FAIL(con.Query(R"(
		CREATE TABLE a (id INTEGER, name VARCHAR);
		CREATE TABLE b (id INTEGER, name VARCHAR);
		CREATE TABLE c (id INTEGER, tag VARCHAR);
		INSERT INTO a VALUES (1, 'alpha');
		INSERT INTO b VALUES (1, 'beta');
		INSERT INTO c VALUES (1, 'gamma');
	)"));

	// Multi-table JOIN with duplicate column names (id, name) must not error and must deduplicate as _2, _3
	auto res_join = con.Query(
	    "SELECT decide_row_state(a.id, b.id, c.id, a.name, b.name, c.tag) "
	    "FROM a JOIN b ON a.id = b.id JOIN c ON a.id = c.id");
	REQUIRE_NO_FAIL(res_join);
	auto rows_join = ::duckdb_compat::FetchRows(*res_join);
	REQUIRE(rows_join.size() == 1);
	auto j = rows_join[0][0].ToString();
	REQUIRE_THAT(j, Contains("\"id\":1"));
	REQUIRE_THAT(j, Contains("\"id_2\":1"));
	REQUIRE_THAT(j, Contains("\"id_3\":1"));
	REQUIRE_THAT(j, Contains("\"name\":\"alpha\""));
	REQUIRE_THAT(j, Contains("\"name_2\":\"beta\""));
	REQUIRE_THAT(j, Contains("\"tag\":\"gamma\""));

	// *COLUMNS(*) expansion
	auto res_cols = con.Query("SELECT decide_row_state(*COLUMNS(*)) FROM a");
	REQUIRE_NO_FAIL(res_cols);
	auto rows_cols = ::duckdb_compat::FetchRows(*res_cols);
	REQUIRE(rows_cols.size() == 1);
	auto c_json = rows_cols[0][0].ToString();
	REQUIRE_THAT(c_json, Contains("\"id\":1"));
	REQUIRE_THAT(c_json, Contains("\"name\":\"alpha\""));
}

TEST_CASE("decide_row_state truncates string values > 1024 bytes cleanly with ellipsis",
          "[anofox_decide][decide_row_state]") {
	DuckDB db(nullptr);
	ExtensionLoader loader(*db.instance, "anofox_decide");
	RegisterDecideRowState(loader);

	Connection con(db);
	std::string long_str(1500, 'x');
	auto res = con.Query("SELECT decide_row_state(body) FROM (SELECT '" + long_str + "' AS body)");
	REQUIRE_NO_FAIL(res);
	auto rows = ::duckdb_compat::FetchRows(*res);
	REQUIRE(rows.size() == 1);
	auto out = rows[0][0].ToString();
	REQUIRE_THAT(out, Contains("...\""));
	REQUIRE(out.size() < 1100);
}

TEST_CASE("decide_row_state registers DecideDocs metadata", "[anofox_decide][decide_row_state]") {
	DuckDB db(nullptr);
	ExtensionLoader loader(*db.instance, "anofox_decide");
	RegisterDecideRowState(loader);

	Connection con(db);
	auto res = con.Query(
	    "SELECT function_name, categories FROM duckdb_functions() "
	    "WHERE function_name IN ('anofox_decide_row_state', 'decide_row_state') ORDER BY function_name");
	REQUIRE_NO_FAIL(res);
	auto rows = ::duckdb_compat::FetchRows(*res);
	REQUIRE(rows.size() >= 2);
}
