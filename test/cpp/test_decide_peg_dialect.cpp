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
		INFO((nf_result->HasError() ? nf_result->GetError() : ""));                                                                                   \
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
	if (!HasDecidePegDialectSupport()) {
		SUCCEED("PEG DialectExtension not present on this DuckDB line");
		return;
	}
	DuckDB db(nullptr);
	RegisterDecidePegDialect(*db.instance);
	Connection con(db);

	CHECK(GetScalarString(con.Query("SELECT dialect_name FROM duckdb_dialects() WHERE dialect_name = 'decide'")) ==
	      "decide");

	REQUIRE_NO_FAIL(con.Query("SET current_dialect = 'decide'"));
	CHECK(GetScalarString(con.Query("SELECT current_setting('current_dialect')")) == "decide");
}

TEST_CASE("DECIDE and DECIDE SQL statement transformation", "[decide_peg_dialect][anofox_decide]") {
	if (!HasDecidePegDialectSupport()) {
		SUCCEED("PEG DialectExtension not present on this DuckDB line");
		return;
	}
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

	if (HasDecidePegDialectSupport()) {
		REQUIRE_NO_FAIL(con.Query("SET current_dialect = 'decide'"));
	}
	REQUIRE_NO_FAIL(con.Query("PREPARE p_add AS SELECT ?::INT + ?::INT AS total"));
	CHECK(GetScalarInt32(con.Query("EXECUTE p_add(19, 23)")) == 42);

	REQUIRE_NO_FAIL(con.Query("PREPARE p_where_limit AS SELECT x FROM (VALUES (1), (2), (3)) t(x) WHERE ? = 1 LIMIT ?"));
	CHECK(GetScalarInt32(con.Query("EXECUTE p_where_limit(1, 2)")) == 1);

	// Plain '?' preserved through ParseDecideTemplateViaDesugarer
	auto des_param = ParseDecideTemplateViaDesugarer(*con.context, "SELECT x FROM t WHERE a = ? LIMIT ?");
	REQUIRE(des_param.statement);
	CHECK(des_param.slots.empty());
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
		CHECK(peg.used_peg_dialect == HasDecidePegDialectSupport());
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

	SECTION("FROM-first template with JOIN? ... ON ... SELECT ...") {
		const string tmpl = "FROM t0 JOIN? t1 ON t0.id = t1.id SELECT ?agg[SUM, AVG](t0.amount), ?c[COUNT](*)";
		auto peg = ParseDecideTemplate(*con.context, tmpl);
		auto des = ParseDecideTemplateViaDesugarer(*con.context, tmpl);
		REQUIRE(peg.statement);
		REQUIRE(des.statement);
		CHECK(peg.statement->ToString() == des.statement->ToString());
		AssertSlotsEqual(peg.slots, des.slots);
		REQUIRE(peg.slots.size() == 3);
		CHECK(peg.slots[0].kind == DecideSlotKind::OPTIONAL_JOIN);
		CHECK(peg.slots[1].kind == DecideSlotKind::CALL_CHOICE);
		CHECK(peg.slots[2].kind == DecideSlotKind::CALL_CHOICE);
	}

	SECTION("Multi-table FROM ?t1[...] JOIN ?t2[...]") {
		const string tmpl = "SELECT * FROM ?t1[a, b] AS x JOIN ?t2[c, d] AS y ON x.id = y.id";
		auto peg = ParseDecideTemplate(*con.context, tmpl);
		auto des = ParseDecideTemplateViaDesugarer(*con.context, tmpl);
		REQUIRE(peg.statement);
		REQUIRE(des.statement);
		CHECK(peg.statement->ToString() == des.statement->ToString());
		AssertSlotsEqual(peg.slots, des.slots);
		REQUIRE(peg.slots.size() == 2);
		CHECK(peg.slots[0].kind == DecideSlotKind::TABLE_CHOICE);
		CHECK(peg.slots[1].kind == DecideSlotKind::TABLE_CHOICE);
	}

	SECTION("ORDER BY coalesce(a, b) ?dir[DESC, ASC] and ORDER BY ?dim[a, b] DESC") {
		const string tmpl1 = "SELECT a, b FROM t ORDER BY coalesce(a, b) ?dir[DESC, ASC]";
		auto peg1 = ParseDecideTemplate(*con.context, tmpl1);
		auto des1 = ParseDecideTemplateViaDesugarer(*con.context, tmpl1);
		REQUIRE(peg1.statement);
		REQUIRE(des1.statement);
		CHECK(peg1.statement->ToString() == des1.statement->ToString());
		AssertSlotsEqual(peg1.slots, des1.slots);
		REQUIRE(peg1.slots.size() == 1);
		CHECK(peg1.slots[0].kind == DecideSlotKind::ORDER_DIRECTION);

		const string tmpl2 = "SELECT a, b FROM t ORDER BY ?dim[a, b] DESC";
		auto peg2 = ParseDecideTemplate(*con.context, tmpl2);
		auto des2 = ParseDecideTemplateViaDesugarer(*con.context, tmpl2);
		REQUIRE(peg2.statement);
		REQUIRE(des2.statement);
		CHECK(peg2.statement->ToString() == des2.statement->ToString());
		AssertSlotsEqual(peg2.slots, des2.slots);
		REQUIRE(peg2.slots.size() == 1);
		CHECK(peg2.slots[0].kind == DecideSlotKind::CHOICE_EXPR);
	}

	SECTION("Subquery ORDER BY reset and QUALIFY choice expr") {
		const string tmpl1 = "SELECT * FROM (SELECT x, y FROM t ORDER BY y ?dir[DESC, ASC]) s WHERE a = ?opt[1, 2]";
		auto peg1 = ParseDecideTemplate(*con.context, tmpl1);
		auto des1 = ParseDecideTemplateViaDesugarer(*con.context, tmpl1);
		REQUIRE(peg1.statement);
		REQUIRE(des1.statement);
		CHECK(peg1.statement->ToString() == des1.statement->ToString());
		AssertSlotsEqual(peg1.slots, des1.slots);
		REQUIRE(peg1.slots.size() == 2);
		CHECK(peg1.slots[0].kind == DecideSlotKind::ORDER_DIRECTION);
		CHECK(peg1.slots[1].kind == DecideSlotKind::CHOICE_EXPR);

		const string tmpl2 = "SELECT * FROM t QUALIFY ?q[1, 2] = 1";
		auto peg2 = ParseDecideTemplate(*con.context, tmpl2);
		auto des2 = ParseDecideTemplateViaDesugarer(*con.context, tmpl2);
		REQUIRE(peg2.statement);
		REQUIRE(des2.statement);
		CHECK(peg2.statement->ToString() == des2.statement->ToString());
		AssertSlotsEqual(peg2.slots, des2.slots);
		REQUIRE(peg2.slots.size() == 1);
		CHECK(peg2.slots[0].kind == DecideSlotKind::CHOICE_EXPR);
	}

	SECTION("Unbalanced bracket throws ParserException") {
		CHECK_THROWS(DesugarDecideTemplateToSql("SELECT ?dim[a, b FROM t"));
	}

	if (HasDecidePegDialectSupport()) {
		SECTION("Round-trip DECIDE inline template through ParseDecideTemplate") {
			REQUIRE_NO_FAIL(con.Query("SET current_dialect = 'decide'"));
			auto sql = ParseToSql(*con.context,
			                      "DECIDE 'Total spend' FROM card_spend SELECT ?agg[SUM, AVG](amount)");
			CHECK(sql.find("anofox_decide_query") != string::npos);
			auto parsed = ParseDecideTemplate(*con.context, "FROM card_spend SELECT ?agg[SUM, AVG](amount)");
			REQUIRE(parsed.statement);
			REQUIRE(parsed.slots.size() == 1);
			CHECK(parsed.slots[0].kind == DecideSlotKind::CALL_CHOICE);
		}
	}

	SECTION("Unaliased FROM table followed directly by WHERE? or LIMIT? is not eaten as TableAlias") {
		const string tmpl = "SELECT ship_country, ?agg[SUM, COUNT](freight) AS total "
		                    "FROM nw_archive.main.legacy_orders "
		                    "WHERE? order_date BETWEEN ?from:DATE AND ?to:DATE "
		                    "GROUP BY ALL LIMIT? ?top_n:NUMBER";
		auto peg = ParseDecideTemplate(*con.context, tmpl);
		auto des = ParseDecideTemplateViaDesugarer(*con.context, tmpl);
		REQUIRE(peg.statement);
		REQUIRE(des.statement);
		CHECK(peg.statement->ToString() == des.statement->ToString());
		AssertSlotsEqual(peg.slots, des.slots);

		const string tmpl_limit = "SELECT ship_country FROM legacy_orders LIMIT? ?top_n:NUMBER";
		auto peg2 = ParseDecideTemplate(*con.context, tmpl_limit);
		auto des2 = ParseDecideTemplateViaDesugarer(*con.context, tmpl_limit);
		REQUIRE(peg2.statement);
		REQUIRE(des2.statement);
		CHECK(peg2.statement->ToString() == des2.statement->ToString());
		AssertSlotsEqual(peg2.slots, des2.slots);
	}

	SECTION("Wildcard slots ?dim[*], ?metric[*], ?period[*], and ?[*]") {
		const string tmpl = "SELECT ?period[*] AS period, ?dim[*] AS breakdown, "
		                    "?agg[AVG, SUM, COUNT](?metric[*]) AS value, ?[*] AS extra "
		                    "GROUP BY ALL ORDER BY value ?dir[DESC, ASC]";
		auto peg = ParseDecideTemplate(*con.context, tmpl);
		auto des = ParseDecideTemplateViaDesugarer(*con.context, tmpl);
		REQUIRE(peg.statement);
		REQUIRE(des.statement);
		CHECK(peg.statement->ToString() == des.statement->ToString());
		AssertSlotsEqual(peg.slots, des.slots);
		REQUIRE(peg.slots.size() == 6);
		CHECK(peg.slots[0].kind == DecideSlotKind::CHOICE_WILDCARD);
		CHECK(peg.slots[0].slot_name == "period");
		CHECK(peg.slots[1].kind == DecideSlotKind::CHOICE_WILDCARD);
		CHECK(peg.slots[1].slot_name == "dim");
		CHECK(peg.slots[2].kind == DecideSlotKind::CALL_CHOICE);
		CHECK(peg.slots[2].slot_name == "agg");
		CHECK(peg.slots[3].kind == DecideSlotKind::CHOICE_WILDCARD);
		CHECK(peg.slots[3].slot_name == "metric");
		CHECK(peg.slots[4].kind == DecideSlotKind::CHOICE_WILDCARD);
		CHECK(peg.slots[4].slot_name.empty());
		CHECK(peg.slots[5].kind == DecideSlotKind::ORDER_DIRECTION);
	}
}

TEST_CASE("DECIDE CHOOSE, PARTS, COMBINE inline syntax and contextual keyword safety",
          "[decide_peg_dialect][anofox_decide]") {
	if (!HasDecidePegDialectSupport()) {
		SUCCEED("PEG DialectExtension not present on this DuckDB line");
		return;
	}
	DuckDB db(nullptr);
	RegisterDecidePegDialect(*db.instance);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("SET current_dialect = 'decide'"));

	SECTION("DECIDE CHOOSE with descriptions, without descriptions, WITH options, and inside CTE") {
		auto sql = ParseToSql(*con.context,
		                      "DECIDE 'Top carriers' "
		                      "CHOOSE ("
		                      "  products 'Product catalog': (FROM products SELECT ?dim[category] AS b, ?agg[AVG](unit_price) AS v),"
		                      "  shipments: (FROM shipments SELECT carrier, delay_days WHERE? is_late = ?late:BOOL)"
		                      ")");
		CHECK(sql.find("anofox_decide_query") != string::npos);
		CHECK((sql.find("templates := list_value(") != string::npos ||
		       sql.find("\"templates\" := list_value(") != string::npos));
		CHECK(sql.find("struct_pack(") != string::npos);
		CHECK(sql.find("products") != string::npos);
		CHECK(sql.find("Product catalog") != string::npos);
		CHECK(sql.find("shipments") != string::npos);

		auto sql_with_cte = ParseToSql(
		    *con.context,
		    "WITH r AS ("
		    "  DECIDE SQL 'Monthly revenue' WITH (model = 'laya-multilingual') "
		    "  CHOOSE (orders 'Order revenue': (SELECT ?agg[SUM, COUNT](amount) FROM orders))"
		    ") SELECT * FROM r");
		CHECK(sql_with_cte.find("WITH r AS") != string::npos);
		CHECK(sql_with_cte.find("anofox_decide_sql") != string::npos);
		CHECK(sql_with_cte.find("model := 'laya-multilingual'") != string::npos);
		CHECK((sql_with_cte.find("templates := list_value(") != string::npos ||
		       sql_with_cte.find("\"templates\" := list_value(") != string::npos));
	}

	SECTION("DECIDE PARTS with and without descriptions, ON clauses, and COMBINE with wildcards") {
		auto sql_parts = ParseToSql(
		    *con.context,
		    "DECIDE 'Delivery delay for electronics' "
		    "PARTS ("
		    "  products 'Product catalog': (FROM products AS p SELECT p.product_id, p.category WHERE? p.category = ?cat:TEXT),"
		    "  orders ON (orders.product_id = products.product_id): (FROM orders AS o SELECT o.order_id, o.product_id),"
		    "  shipments 'Deliveries' ON (shipments.order_id = orders.order_id): (FROM shipments AS s SELECT s.order_id, s.delay_days)"
		    ")");
		CHECK(sql_parts.find("anofox_decide_query") != string::npos);
		CHECK((sql_parts.find("parts := list_value(") != string::npos ||
		       sql_parts.find("\"parts\" := list_value(") != string::npos));
		CHECK(sql_parts.find("orders.product_id = products.product_id") != string::npos);
		CHECK(sql_parts.find("combine :=") == string::npos);

		auto sql_combine = ParseToSql(
		    *con.context,
		    "DECIDE SQL 'Top 3 categories by delay' WITH (local_only = true) "
		    "PARTS ("
		    "  products: (SELECT product_id, category FROM products),"
		    "  shipments: (SELECT order_id, delay_days FROM shipments)"
		    ") "
		    "COMBINE ("
		    "  SELECT ?dim[*] AS breakdown, ?agg[AVG, MAX](?metric[*]) AS value "
		    "  GROUP BY ALL ORDER BY value ?dir[DESC, ASC] LIMIT? ?top_n:NUMBER"
		    ")");
		CHECK(sql_combine.find("anofox_decide_sql") != string::npos);
		CHECK(sql_combine.find("local_only := true") != string::npos);
		CHECK((sql_combine.find("parts := list_value(") != string::npos ||
		       sql_combine.find("\"parts\" := list_value(") != string::npos));
		CHECK((sql_combine.find("combine :=") != string::npos ||
		       sql_combine.find("\"combine\" :=") != string::npos));
		CHECK(sql_combine.find("__anofox_slot_wildcard(''dim'')") != string::npos);
		CHECK(sql_combine.find("__anofox_slot_wildcard(''metric'')") != string::npos);
	}

	SECTION("Contextual keyword safety: choose, parts, combine remain valid identifiers") {
		auto sql1 = ParseToSql(*con.context,
		                       "SELECT choose, parts, combine FROM choose JOIN parts ON choose.id = parts.id");
		CHECK(sql1.find("choose") != string::npos);
		CHECK(sql1.find("parts") != string::npos);
		CHECK(sql1.find("combine") != string::npos);

		REQUIRE_NO_FAIL(con.Query("CREATE TEMP TABLE choose (id INT, parts VARCHAR, combine INT)"));
		REQUIRE_NO_FAIL(con.Query("INSERT INTO choose VALUES (1, 'p1', 42)"));
		CHECK(GetScalarInt32(con.Query("SELECT combine FROM choose WHERE parts = 'p1'")) == 42);
	}

	SECTION("End-to-end DECIDE SQL CHOOSE and PARTS COMBINE execution under decide dialect") {
		REQUIRE_NO_FAIL(con.Query("CREATE TEMP TABLE p_items (item_id INT PRIMARY KEY, category VARCHAR, price DOUBLE)"));
		REQUIRE_NO_FAIL(con.Query("INSERT INTO p_items VALUES (1, 'Books', 20.0)"));

		auto q_choose = con.Query(
		    "SELECT status, bind_ok FROM ("
		    "  DECIDE SQL 'Average price' WITH (model = 'stub', verify = false) "
		    "  CHOOSE (items 'Catalog': (FROM p_items SELECT ?dim[category] AS b, ?agg[AVG, MAX](price) AS v GROUP BY ALL))"
		    ")");
		REQUIRE_FALSE(q_choose->HasError());
		auto c_chunk = q_choose->Fetch();
		REQUIRE(c_chunk);
		REQUIRE(c_chunk->size() == 1);
		CHECK(c_chunk->GetValue(0, 0).ToString() == "ok");
		CHECK(BooleanValue::Get(c_chunk->GetValue(1, 0)));

		auto q_parts = con.Query(
		    "SELECT status, bind_ok FROM ("
		    "  DECIDE SQL 'Average price' WITH (model = 'stub', part_threshold = 0.45, verify = false) "
		    "  PARTS (items 'Catalog': (FROM p_items SELECT item_id, category, price)) "
		    "  COMBINE (SELECT ?dim[*] AS b, ?agg[AVG, COUNT](?metric[*]) AS v GROUP BY ALL)"
		    ")");
		REQUIRE_FALSE(q_parts->HasError());
		auto p_chunk = q_parts->Fetch();
		REQUIRE(p_chunk);
		REQUIRE(p_chunk->size() == 1);
		CHECK(p_chunk->GetValue(0, 0).ToString() == "ok");
		CHECK(BooleanValue::Get(p_chunk->GetValue(1, 0)));
	}
}

TEST_CASE("Inline DECIDE expressions PEG and 1.5.6 token-desugarer parity", "[decide_peg_dialect][anofox_decide]") {
	const string sql1 =
	    "SELECT id, DECIDE CHOICE 'which team' ON text ['billing', 'defect', 'other'] AS team "
	    "FROM tickets WHERE DECIDE 'refund requested' > 0.75 "
	    "ORDER BY DECIDE SCORE 'frustration' ['calm', 'frustrated', 'angry'] DESC";
	const string desugared1 = DesugarDecideTemplateToSql(sql1);
	CHECK(desugared1.find("__anofox_inline_decide('choice', 'which team', text, list_value('billing', 'defect', 'other'))") !=
	      string::npos);
	CHECK(desugared1.find("__anofox_inline_decide('binary', 'refund requested', NULL, NULL)") != string::npos);
	CHECK(desugared1.find("__anofox_inline_decide('score', 'frustration', NULL, list_value('calm', 'frustrated', 'angry'))") !=
	      string::npos);

	const string sql2 = "DECIDE SQL (SELECT id FROM tickets WHERE DECIDE 'refund' WITH (local_only = true) > 0.5)";
	const string desugared2 = DesugarDecideTemplateToSql(sql2);
	CHECK(desugared2.find("anofox_decide_compile_sql(") != string::npos);
	CHECK(desugared2.find("__anofox_inline_decide") != string::npos);

	const string sql3 = "SELECT id FROM tickets WHERE DECIDE 'refund' WITH (model = 'x=y>=1', local_only = true) > 0.5";
	const string desugared3 = DesugarDecideTemplateToSql(sql3);
	CHECK(desugared3.find("model := 'x=y>=1'") != string::npos);
	CHECK(desugared3.find("local_only := true") != string::npos);

	if (!HasDecidePegDialectSupport()) {
		return;
	}
	DuckDB db(nullptr);
	RegisterDecidePegDialect(*db.instance);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("SET current_dialect = 'decide'"));

	const string peg_sql1 = ParseToSql(*con.context, sql1);
	CHECK(peg_sql1.find("anofox_decide_compile_query(") != string::npos);

	const string peg_sql2 = ParseToSql(*con.context, sql2);
	CHECK(peg_sql2.find("anofox_decide_compile_sql(") != string::npos);
}

TEST_CASE("DECIDE CHECK PEG dialect rules", "[decide_peg_dialect][anofox_decide]") {
	if (!HasDecidePegDialectSupport()) {
		SUCCEED("PEG DialectExtension not present on this DuckDB line");
		return;
	}
	DuckDB db(nullptr);
	RegisterDecidePegDialect(*db.instance);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("SET current_dialect = 'decide'"));

	SECTION("Contextual keyword safety for tables and columns named check / summary") {
		auto s1 = ParseToSql(*con.context, "SELECT \"check\", summary FROM \"check\"");
		CHECK(s1.find("SELECT") != string::npos);
		auto s2 = ParseToSql(*con.context, "SELECT summary FROM summary WHERE summary = 'ok'");
		CHECK(s2.find("SELECT") != string::npos);
	}

	SECTION("DECIDE CHECK ON table with inline rules and WITH options") {
		auto sql = ParseToSql(*con.context,
		                      "DECIDE CHECK ON expenses WITH (id_col = 'expense_id', review_margin = 0.15) ("
		                      "  category_match 'Matches category' (min_p = 0.75),"
		                      "  no_pii 'Contains PII' (max_p = 0.25, column = 'notes')"
		                      ")");
		CHECK(sql.find("anofox_decide_check") != string::npos);
		CHECK(sql.find("'expenses'") != string::npos);
		CHECK(sql.find("category_match") != string::npos);
		CHECK(sql.find("no_pii") != string::npos);
		CHECK(sql.find("id_col := 'expense_id'") != string::npos);
		CHECK(sql.find("review_margin := 0.15") != string::npos);
	}

	SECTION("DECIDE CHECK SUMMARY ON table (zero-boilerplate catalog-comment mode)") {
		auto sql = ParseToSql(*con.context, "DECIDE CHECK SUMMARY ON expenses");
		CHECK(sql.find("anofox_decide_check_summary") != string::npos);
		CHECK(sql.find("'expenses'") != string::npos);
	}

	SECTION("DECIDE CHECK SQL and DECIDE CHECK SUMMARY SQL lower to anofox_decide_compile_sql") {
		auto sql = ParseToSql(*con.context,
		                      "DECIDE CHECK SQL ON expenses ("
		                      "  business_only 'Valid business expense' (min_p = 0.70)"
		                      ")");
		CHECK(sql.find("anofox_decide_compile_sql(") != string::npos);
		CHECK(sql.find("anofox_decide_check") != string::npos);

		auto sum_sql = ParseToSql(*con.context, "DECIDE CHECK SUMMARY SQL ON expenses");
		CHECK(sum_sql.find("anofox_decide_compile_sql(") != string::npos);
		CHECK(sum_sql.find("anofox_decide_check_summary") != string::npos);
	}

	SECTION("DECIDE CHECK ON (SELECT ...) subquery form") {
		auto sql = ParseToSql(*con.context,
		                      "DECIDE CHECK ON (SELECT id, notes FROM expenses WHERE amount_eur > 50) "
		                      "(no_pii 'Contains PII' (max_p = 0.25, column = 'notes'))");
		CHECK(sql.find("anofox_decide_check(") != string::npos);
		CHECK(sql.find("amount_eur > 50") != string::npos);
		CHECK(sql.find("no_pii") != string::npos);
	}
}

TEST_CASE("DECIDE MAP PEG dialect rules", "[decide_peg_dialect][anofox_decide]") {
	if (!HasDecidePegDialectSupport()) {
		SUCCEED("PEG DialectExtension not present on this DuckDB line");
		return;
	}
	DuckDB db(nullptr);
	RegisterDecidePegDialect(*db.instance);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("SET current_dialect = 'decide'"));

	SECTION("Contextual keyword safety for tables and columns named map / into") {
		auto s1 = ParseToSql(*con.context, "SELECT \"map\", \"into\" FROM \"map\"");
		CHECK(s1.find("SELECT") != string::npos);
		auto s2 = ParseToSql(*con.context, "SELECT map FROM map WHERE map = 'ok'");
		CHECK(s2.find("SELECT") != string::npos);
	}

	SECTION("DECIDE MAP FROM file INTO target WITH options") {
		auto sql = ParseToSql(*con.context,
		                      "DECIDE MAP FROM 'examples/data/vendor_export_de.csv' INTO invoices "
		                      "WITH (min_confidence = 0.70, allow_partial = true)");
		CHECK(sql.find("anofox_decide_map(") != string::npos);
		CHECK(sql.find("'examples/data/vendor_export_de.csv'") != string::npos);
		CHECK(sql.find("'invoices'") != string::npos);
		CHECK(sql.find("min_confidence := 0.70") != string::npos);
		CHECK(sql.find("allow_partial := true") != string::npos);
	}

	SECTION("DECIDE MAP SQL FROM table INTO schema.target") {
		auto sql = ParseToSql(*con.context,
		                      "DECIDE MAP SQL FROM staging.vendor_raw INTO main.invoices");
		CHECK(sql.find("anofox_decide_map_columns(") != string::npos);
		CHECK(sql.find("'staging.vendor_raw'") != string::npos);
		CHECK(sql.find("'main.invoices'") != string::npos);
	}

	SECTION("DECIDE MAP FROM (SELECT ...) subquery INTO target") {
		auto sql = ParseToSql(*con.context,
		                      "DECIDE MAP FROM (SELECT RechnungsNr, Brutto_EUR FROM vendor_raw) INTO invoices");
		CHECK(sql.find("anofox_decide_map(") != string::npos);
		CHECK(sql.find("RechnungsNr") != string::npos);
		CHECK(sql.find("'invoices'") != string::npos);
	}
}

TEST_CASE("DECIDE JOIN PEG dialect rules", "[decide_peg_dialect][anofox_decide]") {
	if (!HasDecidePegDialectSupport()) {
		SUCCEED("PEG DialectExtension not present on this DuckDB line");
		return;
	}
	DuckDB db(nullptr);
	RegisterDecidePegDialect(*db.instance);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("SET current_dialect = 'decide'"));

	SECTION("FROM a DECIDE JOIN b ON '...' WITH (...) lowers to anofox_decide_join") {
		auto sql = ParseToSql(*con.context,
		                      "SELECT left_id, right_id, match_p, match_status "
		                      "FROM crm_accounts DECIDE JOIN erp_vendors "
		                      "ON 'Same company or legal entity' "
		                      "WITH (block_on = ['country'], top_k = 5, threshold = 0.80, max_rows := 7) "
		                      "WHERE match_status = 'match'");
		CHECK(sql.find("anofox_decide_join(") != string::npos);
		CHECK(sql.find("'crm_accounts'") != string::npos);
		CHECK(sql.find("'erp_vendors'") != string::npos);
		CHECK(sql.find("'Same company or legal entity'") != string::npos);
		CHECK(sql.find("block_on :=") != string::npos);
		CHECK(sql.find("'country'") != string::npos);
		CHECK(sql.find("top_k := 5") != string::npos);
		CHECK(sql.find("max_rows := 7") != string::npos);
		CHECK(sql.find("threshold := 0.80") != string::npos);
		CHECK(sql.find("match_status = 'match'") != string::npos);
	}

	SECTION("Aliased FROM a AS la DECIDE JOIN b AS rb ON '...'") {
		auto sql = ParseToSql(*con.context,
		                      "SELECT left_id, right_id FROM crm_accounts AS la "
		                      "DECIDE JOIN erp_vendors AS rb ON 'Same company'");
		CHECK(sql.find("anofox_decide_join(") != string::npos);
		CHECK(sql.find("'crm_accounts'") != string::npos);
		CHECK(sql.find("'erp_vendors'") != string::npos);
	}

	SECTION("DECIDE SQL (SELECT ... FROM a DECIDE JOIN b ON '...') lowers to anofox_decide_compile_sql") {
		auto sql = ParseToSql(*con.context,
		                      "DECIDE SQL (SELECT left_id, right_id FROM crm_accounts "
		                      "DECIDE JOIN erp_vendors ON 'Same company')");
		CHECK(sql.find("anofox_decide_compile_sql(") != string::npos);
		CHECK(sql.find("anofox_decide_join(") != string::npos);
	}

	SECTION("Contextual safety: AS decide JOIN still parses as normal SQL JOIN") {
		auto sql = ParseToSql(*con.context, "SELECT * FROM crm_accounts AS decide JOIN erp_vendors AS v ON decide.id = v.id");
		CHECK(sql.find("JOIN") != string::npos);
		CHECK(sql.find("anofox_decide_join") == string::npos);
	}

	SECTION("Contextual safety: FROM decide JOIN and bare alias decide JOIN parse as normal SQL JOIN") {
		auto s1 = ParseToSql(*con.context, "SELECT * FROM decide JOIN other ON decide.id = other.id");
		CHECK(s1.find("JOIN") != string::npos);
		CHECK(s1.find("anofox_decide_join") == string::npos);

		auto s2 = ParseToSql(*con.context, "SELECT * FROM mytable decide JOIN other ON decide.id = other.id");
		CHECK(s2.find("JOIN") != string::npos);
		CHECK(s2.find("anofox_decide_join") == string::npos);

		auto s3 = ParseToSql(*con.context, "SELECT * FROM x, decide JOIN other ON decide.id = other.id");
		CHECK(s3.find("JOIN") != string::npos);
		CHECK(s3.find("anofox_decide_join") == string::npos);
	}
}

TEST_CASE("DECIDE PLOT PEG dialect rules", "[decide_peg_dialect][anofox_decide]") {
	if (!HasDecidePegDialectSupport()) {
		SUCCEED("PEG DialectExtension not present on this DuckDB line");
		return;
	}
	DuckDB db(nullptr);
	RegisterDecidePegDialect(*db.instance);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("SET current_dialect = 'decide'"));

	SECTION("Contextual keyword safety for columns/tables named plot") {
		auto s1 = ParseToSql(*con.context, "SELECT \"plot\" FROM \"plot\" WHERE plot = 1");
		CHECK(s1.find("SELECT") != string::npos);

		auto s2 = ParseToSql(*con.context, "SELECT plot FROM decide");
		CHECK(s2.find("SELECT") != string::npos);
		CHECK(s2.find("anofox_decide_plot") == string::npos);

		auto s3 = ParseToSql(*con.context, "SELECT decide, plot FROM t");
		CHECK(s3.find("SELECT") != string::npos);
		CHECK(s3.find("anofox_decide_plot") == string::npos);
	}

	SECTION("DECIDE PLOT SQL end-to-end") {
		auto sql = ParseToSql(*con.context, "DECIDE PLOT SQL 'Monthly revenue by channel in 2025'");
		CHECK(sql.find("anofox_decide_plot(") != string::npos);
		CHECK(sql.find("'Monthly revenue by channel in 2025'") != string::npos);
	}

	SECTION("DECIDE PLOT direct execution") {
		auto sql = ParseToSql(*con.context, "DECIDE PLOT 'Monthly revenue by channel in 2025'");
		CHECK(sql.find("anofox_decide_plot_query(") != string::npos);
		CHECK(sql.find("'Monthly revenue by channel in 2025'") != string::npos);
	}

	SECTION("DECIDE PLOT SQL FROM table WITH options") {
		auto sql = ParseToSql(*con.context,
		                      "DECIDE PLOT SQL 'Compare frustration by language' FROM scored_tickets "
		                      "WITH (local_only = true, min_confidence = 0.6)");
		CHECK(sql.find("anofox_decide_plot(") != string::npos);
		CHECK(sql.find("source") != string::npos);
		CHECK(sql.find("'scored_tickets'") != string::npos);
		CHECK(sql.find("local_only := true") != string::npos);
		CHECK(sql.find("min_confidence := 0.6") != string::npos);
	}

	SECTION("DECIDE PLOT FROM (SELECT ...) subquery") {
		auto sql = ParseToSql(*con.context,
		                      "DECIDE PLOT 'Revenue by region' FROM (SELECT region, sum(rev) AS r FROM orders GROUP BY 1)");
		CHECK(sql.find("anofox_decide_plot_query(") != string::npos);
		CHECK(sql.find("source") != string::npos);
		CHECK(sql.find("orders") != string::npos);
	}

	SECTION("DECIDE PLOT SQL FROM '<sql>' string source") {
		auto sql = ParseToSql(*con.context,
		                      "DECIDE PLOT SQL 'Revenue by region' FROM 'SELECT region, sum(rev) AS r FROM orders GROUP BY 1'");
		CHECK(sql.find("anofox_decide_plot(") != string::npos);
		CHECK(sql.find("source") != string::npos);
		CHECK(sql.find("orders") != string::npos);
	}
}
