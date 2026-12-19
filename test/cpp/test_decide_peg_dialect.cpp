#include "catch.hpp"
#include "decide_peg_dialect.hpp"

#include "duckdb.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb_compat.hpp"

#include <algorithm>
#include <string>
#include <vector>

using namespace duckdb;
using namespace duckdb::anofox;

namespace {

static string GetScalarString(unique_ptr<QueryResult> res) {
	REQUIRE(res);
	REQUIRE(!res->HasError());
	auto chunk = res->Fetch();
	REQUIRE(chunk);
	REQUIRE(chunk->size() >= 1);
	return chunk->GetValue(0, 0).ToString();
}

static int32_t GetScalarInt32(unique_ptr<QueryResult> res) {
	REQUIRE(res);
	REQUIRE(!res->HasError());
	auto chunk = res->Fetch();
	REQUIRE(chunk);
	REQUIRE(chunk->size() >= 1);
	return chunk->GetValue(0, 0).GetValue<int32_t>();
}

#define REQUIRE_NO_FAIL(x)                                                                                             \
	do {                                                                                                               \
		auto nf_result = (x);                                                                                          \
		INFO(nf_result->GetError());                                                                                   \
		REQUIRE(!nf_result->HasError());                                                                               \
	} while (0)

string ParseToSql(ClientContext &context, const string &sql) {
	auto stmts = duckdb_compat::ParseStatements(context, sql);
	REQUIRE(stmts.size() == 1);
	return stmts[0]->ToString();
}

void AssertSlotsEqual(const vector<DecideTemplateSlot> &lhs, const vector<DecideTemplateSlot> &rhs) {
	REQUIRE(lhs.size() == rhs.size());
	for (idx_t i = 0; i < lhs.size(); i++) {
		INFO("Slot index " << i << " (" << lhs[i].slot_name << " vs " << rhs[i].slot_name << ")");
		CHECK(lhs[i].kind == rhs[i].kind);
		CHECK(lhs[i].slot_name == rhs[i].slot_name);
		CHECK(lhs[i].typed_kind == rhs[i].typed_kind);
		CHECK(lhs[i].options == rhs[i].options);
		CHECK(lhs[i].allow_none == rhs[i].allow_none);
		CHECK(lhs[i].subquery_sql == rhs[i].subquery_sql);
		CHECK(lhs[i].join_type == rhs[i].join_type);
	}
}

} // namespace

TEST_CASE("DECIDE PEG dialect registration and activation", "[decide_peg_dialect][anofox_decide]") {
	DuckDB db(nullptr);
	RegisterDecidePegDialect(*db.instance);
	Connection con(db);

	REQUIRE(HasDecidePegDialectSupport());

	CHECK(GetScalarString(con.Query("SELECT dialect_name FROM duckdb_dialects() WHERE dialect_name = 'decide'")) ==
	      "decide");

	REQUIRE_NO_FAIL(con.Query("SET current_dialect = 'decide'"));
	CHECK(GetScalarString(con.Query("SELECT current_setting('current_dialect')")) == "decide");
}

TEST_CASE("DECIDE and DECIDE SQL statement transformation", "[decide_peg_dialect][anofox_decide]") {
	DuckDB db(nullptr);
	RegisterDecidePegDialect(*db.instance);
	Connection con(db);

	REQUIRE_NO_FAIL(con.Query("SET current_dialect = 'decide'"));

	SECTION("Zero-template DECIDE") {
		auto sql = ParseToSql(*con.context, "DECIDE 'Top 5 departments by spend'");
		CHECK(sql.find("anofox_decide_query") != string::npos);
		CHECK(sql.find("'Top 5 departments by spend'") != string::npos);
	}

	SECTION("Zero-template DECIDE SQL") {
		auto sql = ParseToSql(*con.context, "DECIDE SQL 'Top 5 departments by spend'");
		CHECK(sql.find("anofox_decide_sql") != string::npos);
		CHECK(sql.find("'Top 5 departments by spend'") != string::npos);
	}

	SECTION("DECIDE with WITH options") {
		auto sql = ParseToSql(
		    *con.context,
		    "DECIDE 'Monthly revenue' WITH (model = 'laya-multilingual', local_only = true, catalog = 'pg_prod')");
		CHECK(sql.find("anofox_decide_query") != string::npos);
		CHECK(sql.find("model := 'laya-multilingual'") != string::npos);
		CHECK(sql.find("local_only := true") != string::npos);
		CHECK((sql.find("catalog := 'pg_prod'") != string::npos || sql.find("\"catalog\" := 'pg_prod'") != string::npos));
	}

	SECTION("DECIDE with inline template") {
		auto sql = ParseToSql(*con.context, "DECIDE 'Total spend' FROM card_spend SELECT ?agg[SUM, AVG](amount)");
		CHECK(sql.find("anofox_decide_query") != string::npos);
		CHECK((sql.find("template :=") != string::npos || sql.find("\"template\" :=") != string::npos));
		CHECK(sql.find("card_spend") != string::npos);
	}

	SECTION("CTE composition with DECIDE") {
		auto sql = ParseToSql(*con.context,
		                      "WITH q AS (DECIDE 'Monthly revenue' WITH (catalog = 'pg_prod')) SELECT * FROM q");
		CHECK(sql.find("WITH q AS") != string::npos);
		CHECK(sql.find("anofox_decide_query") != string::npos);
		CHECK((sql.find("catalog := 'pg_prod'") != string::npos || sql.find("\"catalog\" := 'pg_prod'") != string::npos));
	}
}

TEST_CASE("Standard prepared statement ? parameters preserved under decide dialect",
          "[decide_peg_dialect][anofox_decide]") {
	DuckDB db(nullptr);
	RegisterDecidePegDialect(*db.instance);
	Connection con(db);

	REQUIRE_NO_FAIL(con.Query("SET current_dialect = 'decide'"));
	REQUIRE_NO_FAIL(con.Query("PREPARE p_add AS SELECT ?::INT + ?::INT AS total"));
	CHECK(GetScalarInt32(con.Query("EXECUTE p_add(19, 23)")) == 42);
}

TEST_CASE("ParseDecideTemplate and Token Desugarer parity for all slot constructs",
          "[decide_peg_dialect][anofox_decide]") {
	DuckDB db(nullptr);
	RegisterDecidePegDialect(*db.instance);
	Connection con(db);

	SECTION("Choice expression ?name[a, b, NONE] and unnamed ?[a, b]") {
		const string tmpl = "SELECT ?dim[v.name, d.name, NONE] AS breakdown, ?['day', 'month'] AS grain FROM t";
		auto peg = ParseDecideTemplate(*con.context, tmpl);
		auto des = ParseDecideTemplateViaDesugarer(*con.context, tmpl);
		REQUIRE(peg.statement);
		REQUIRE(des.statement);
		CHECK(peg.used_peg_dialect);
		CHECK(!des.used_peg_dialect);
		CHECK(peg.statement->ToString() == des.statement->ToString());
		AssertSlotsEqual(peg.slots, des.slots);
		REQUIRE(peg.slots.size() == 2);
		CHECK(peg.slots[0].kind == DecideSlotKind::CHOICE_EXPR);
		CHECK(peg.slots[0].slot_name == "dim");
		CHECK(peg.slots[0].allow_none);
		CHECK(peg.slots[0].options.size() == 3);
		CHECK(peg.slots[1].kind == DecideSlotKind::CHOICE_EXPR);
		CHECK(peg.slots[1].slot_name.empty());
		CHECK(!peg.slots[1].allow_none);
		CHECK(peg.slots[1].options.size() == 2);
	}

	SECTION("Function call choice ?agg[SUM, AVG, MAX, COUNT](expr)") {
		const string tmpl = "SELECT ?agg[SUM, AVG, MAX, COUNT](s.amount) AS spend FROM card_spend s";
		auto peg = ParseDecideTemplate(*con.context, tmpl);
		auto des = ParseDecideTemplateViaDesugarer(*con.context, tmpl);
		REQUIRE(peg.statement);
		REQUIRE(des.statement);
		CHECK(peg.statement->ToString() == des.statement->ToString());
		AssertSlotsEqual(peg.slots, des.slots);
		REQUIRE(peg.slots.size() == 1);
		CHECK(peg.slots[0].kind == DecideSlotKind::CALL_CHOICE);
		CHECK(peg.slots[0].slot_name == "agg");
		CHECK(peg.slots[0].options == vector<string> {"SUM", "AVG", "MAX", "COUNT"});
	}

	SECTION("Subquery-backed option slot ?dept(SELECT ...)") {
		const string tmpl = "SELECT * FROM card_spend WHERE dept = ?dept(SELECT DISTINCT name FROM departments)";
		auto peg = ParseDecideTemplate(*con.context, tmpl);
		auto des = ParseDecideTemplateViaDesugarer(*con.context, tmpl);
		REQUIRE(peg.statement);
		REQUIRE(des.statement);
		CHECK(peg.statement->ToString() == des.statement->ToString());
		AssertSlotsEqual(peg.slots, des.slots);
		REQUIRE(peg.slots.size() == 1);
		CHECK(peg.slots[0].kind == DecideSlotKind::SUBQUERY_OPTIONS);
		CHECK(peg.slots[0].slot_name == "dept");
		CHECK(peg.slots[0].subquery_sql.find("departments") != string::npos);
	}

	SECTION("Typed literal slots :DATE, :NUMBER, :TEXT, :BOOL") {
		const string tmpl = "SELECT * FROM t WHERE dt >= ?from:DATE AND amt >= ?min_amt:NUMBER AND tag = ?q:TEXT AND "
		                    "active = ?flag:BOOL";
		auto peg = ParseDecideTemplate(*con.context, tmpl);
		auto des = ParseDecideTemplateViaDesugarer(*con.context, tmpl);
		REQUIRE(peg.statement);
		REQUIRE(des.statement);
		CHECK(peg.statement->ToString() == des.statement->ToString());
		AssertSlotsEqual(peg.slots, des.slots);
		REQUIRE(peg.slots.size() == 4);
		CHECK(peg.slots[0].kind == DecideSlotKind::TYPED_LITERAL);
		CHECK(peg.slots[0].slot_name == "from");
		CHECK(peg.slots[0].typed_kind == "DATE");
		CHECK(peg.slots[1].slot_name == "min_amt");
		CHECK(peg.slots[1].typed_kind == "NUMBER");
		CHECK(peg.slots[2].slot_name == "q");
		CHECK(peg.slots[2].typed_kind == "TEXT");
		CHECK(peg.slots[3].slot_name == "flag");
		CHECK(peg.slots[3].typed_kind == "BOOL");
	}

	SECTION("Table choice FROM ?tbl[card_spend, invoices] AS s") {
		const string tmpl = "SELECT s.id FROM ?tbl[card_spend, invoices] AS s";
		auto peg = ParseDecideTemplate(*con.context, tmpl);
		auto des = ParseDecideTemplateViaDesugarer(*con.context, tmpl);
		REQUIRE(peg.statement);
		REQUIRE(des.statement);
		CHECK(peg.statement->ToString() == des.statement->ToString());
		AssertSlotsEqual(peg.slots, des.slots);
		REQUIRE(peg.slots.size() == 1);
		CHECK(peg.slots[0].kind == DecideSlotKind::TABLE_CHOICE);
		CHECK(peg.slots[0].slot_name == "tbl");
		CHECK(peg.slots[0].options == vector<string> {"card_spend", "invoices"});
	}

	SECTION("Optional JOIN?, LEFT JOIN?, WHERE?, AND?, ORDER BY ?dir[DESC, ASC], LIMIT?") {
		const string tmpl =
		    "SELECT "
		    "  date_trunc(?grain['day', 'week', 'month', 'quarter'], s.spend_date) AS period, "
		    "  ?dim[v.name, d.name, s.category, NONE] AS breakdown, "
		    "  ?agg[SUM, AVG, MAX, COUNT](s.amount) AS spend "
		    "FROM card_spend s "
		    "JOIN? vendors v USING (vendor_id) "
		    "LEFT JOIN? departments d ON d.id = s.department_id "
		    "WHERE? d.name = ?dept(SELECT DISTINCT name FROM departments) "
		    "  AND? s.spend_date BETWEEN ?from:DATE AND ?to:DATE "
		    "  AND? s.amount >= ?min_amt:NUMBER "
		    "GROUP BY ALL "
		    "ORDER BY spend ?dir[DESC, ASC] "
		    "LIMIT? ?top_n:NUMBER";

		auto peg = ParseDecideTemplate(*con.context, tmpl);
		auto des = ParseDecideTemplateViaDesugarer(*con.context, tmpl);
		REQUIRE(peg.statement);
		REQUIRE(des.statement);
		CHECK(peg.statement->ToString() == des.statement->ToString());
		AssertSlotsEqual(peg.slots, des.slots);

		// Verify we found all expected slot kinds
		auto count_kind = [&](DecideSlotKind k) {
			return std::count_if(peg.slots.begin(), peg.slots.end(),
			                     [&](const DecideTemplateSlot &s) { return s.kind == k; });
		};
		CHECK(count_kind(DecideSlotKind::CHOICE_EXPR) == 2);
		CHECK(count_kind(DecideSlotKind::CALL_CHOICE) == 1);
		CHECK(count_kind(DecideSlotKind::OPTIONAL_JOIN) == 2);
		CHECK(count_kind(DecideSlotKind::OPTIONAL_WHERE) == 1);
		CHECK(count_kind(DecideSlotKind::OPTIONAL_AND) == 2);
		CHECK(count_kind(DecideSlotKind::SUBQUERY_OPTIONS) == 1);
		CHECK(count_kind(DecideSlotKind::TYPED_LITERAL) == 4);
		CHECK(count_kind(DecideSlotKind::ORDER_DIRECTION) == 1);
		CHECK(count_kind(DecideSlotKind::OPTIONAL_LIMIT) == 1);
	}
}
