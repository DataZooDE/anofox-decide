#include "catch.hpp"
#include "decide_peg_dialect.hpp"
#include "decide_sql_catalog.hpp"
#include "decide_sql_compose.hpp"

#include "duckdb.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb_compat.hpp"

#include <algorithm>
#include <string>
#include <vector>

using namespace duckdb;
using namespace duckdb::anofox;

namespace {

[[maybe_unused]] QueryResult &Res(QueryResult &r) {
	return r;
}
template <class RESULT>
QueryResult &Res(unique_ptr<RESULT> &r) {
	return *r;
}
template <class RESULT>
QueryResult &Res(unique_ptr<RESULT> &&r) {
	static thread_local unique_ptr<QueryResult> keep;
	keep = std::move(r);
	return *keep;
}
#define REQUIRE_NO_FAIL(x)                                                                                             \
	do {                                                                                                               \
		auto &nf_result = Res(x);                                                                                      \
		INFO((nf_result.HasError() ? nf_result.GetError() : ""));                                                                                    \
		REQUIRE(!nf_result.HasError());                                                                                \
	} while (0)

void SetupEcommerceSchema(Connection &con) {
	REQUIRE_NO_FAIL(con.Query(R"(
		CREATE TABLE customers (
			customer_id INTEGER PRIMARY KEY,
			company_name VARCHAR NOT NULL,
			country VARCHAR,
			segment VARCHAR
		);
		COMMENT ON COLUMN customers.country IS 'Customer country';

		CREATE TABLE products (
			product_id INTEGER PRIMARY KEY,
			product_name VARCHAR NOT NULL,
			category VARCHAR,
			unit_price DOUBLE
		);
		COMMENT ON COLUMN products.unit_price IS 'Catalog unit price';

		CREATE TABLE orders (
			order_id INTEGER PRIMARY KEY,
			customer_id INTEGER REFERENCES customers(customer_id),
			product_id INTEGER REFERENCES products(product_id),
			order_date DATE,
			quantity INTEGER,
			amount DOUBLE
		);

		CREATE TABLE shipments (
			shipment_id INTEGER PRIMARY KEY,
			order_id INTEGER REFERENCES orders(order_id),
			carrier VARCHAR,
			shipped_at DATE,
			delay_days DOUBLE,
			is_late BOOLEAN
		);

		INSERT INTO customers VALUES (1, 'Acme', 'DE', 'Enterprise'), (2, 'Globex', 'US', 'SMB');
		INSERT INTO products VALUES (10, 'Widget A', 'Electronics', 99.0), (20, 'Gadget B', 'Home', 49.0);
		INSERT INTO orders VALUES (100, 1, 10, DATE '2025-02-10', 2, 198.0), (101, 2, 20, DATE '2025-03-05', 1, 49.0);
		INSERT INTO shipments VALUES (1000, 100, 'DHL', DATE '2025-02-12', 1.5, false),
		                             (1001, 101, 'FedEx', DATE '2025-03-08', 4.0, true);
	)"));
}

vector<DecideSqlTemplatePart> MakeEcommerceParts() {
	return {
	    {"customers", "Customer names, countries, segments", "",
	     "FROM customers AS c SELECT c.customer_id, c.company_name, c.country, c.segment WHERE? c.country = ?country:TEXT"},
	    {"products", "Product catalog, names, categories, unit prices", "",
	     "FROM products AS p SELECT p.product_id, p.product_name, p.category, p.unit_price WHERE? p.category = ?category:TEXT"},
	    {"orders", "Customer orders, order dates, quantities, revenue", "",
	     "FROM orders AS o SELECT o.order_id, o.customer_id, o.product_id, o.order_date, o.quantity, o.amount WHERE? o.order_date BETWEEN ?from:DATE AND ?to:DATE"},
	    {"shipments", "Deliveries, carriers, ship dates, transit delay days, late flag", "",
	     "FROM shipments AS s SELECT s.shipment_id, s.order_id, s.carrier, s.shipped_at, s.delay_days, s.is_late WHERE? s.shipped_at BETWEEN ?from_ship:DATE AND ?to_ship:DATE AND? s.is_late = ?is_late:BOOL"},
	};
}

vector<DecideSqlRelation> IntrospectAll(Connection &con, bool sample_values = false) {
	vector<DecideSqlRelation> rels;
	con.context->RunFunctionInTransaction([&]() {
		DecideSqlScope scope;
		scope.sample_values = sample_values;
		rels = DecideIntrospectCatalog(*con.context, scope);
	});
	return rels;
}

vector<DecideSqlPartMeta> AnalyzeAll(Connection &con, const vector<DecideSqlTemplatePart> &parts,
                                     const vector<DecideSqlRelation> &rels, bool sample_values = false) {
	vector<DecideSqlPartMeta> metas;
	con.context->RunFunctionInTransaction([&]() {
		for (const auto &p : parts) {
			metas.push_back(AnalyzeTemplatePart(*con.context, p, rels, sample_values, 10));
		}
	});
	return metas;
}

bool ContainsString(const vector<string> &v, const string &target) {
	return std::find(v.begin(), v.end(), target) != v.end();
}

} // namespace

TEST_CASE("ComposeTemplateParts 4-table FK schema composition", "[anofox_decide][decide_sql_compose]") {
	DuckDB db(nullptr);
	Connection con(db);
	SetupEcommerceSchema(con);

	auto rels = IntrospectAll(con, true);
	auto parts = MakeEcommerceParts();
	auto metas = AnalyzeAll(con, parts, rels, true);
	REQUIRE(metas.size() == 4);
	for (const auto &m : metas) {
		INFO(m.error_message);
		REQUIRE(m.valid);
		REQUIRE(m.has_optional_filters);
	}

	auto edges = BuildPartJoinGraph(metas, rels);
	REQUIRE(edges.size() >= 3);

	SECTION("1-part selection [products] has no joins and no bridge CTEs") {
		auto plan = ComposeTemplateParts(*con.context, metas, edges, {1}, 1, std::nullopt);
		CHECK(plan.connected);
		CHECK(!plan.chasm_trap);
		CHECK(plan.root_part == "products");
		CHECK(plan.selected_parts == vector<string>{"products"});
		CHECK(plan.bridge_parts.empty());
		CHECK(plan.ordered_joins.empty());
		CHECK(plan.composed_template_sql.find("part_products") != string::npos);
		CHECK(plan.composed_template_sql.find("JOIN") == string::npos);
		CHECK(plan.composed_template_sql.find("part_products.\"unit_price\"") != string::npos);
		CHECK(plan.composed_template_sql.find("part_products.\"category\"") != string::npos);

		auto parsed = ParseDecideTemplate(*con.context, plan.composed_template_sql);
		REQUIRE(parsed.statement != nullptr);
		CHECK(!parsed.slots.empty());
	}

	SECTION("2-part selection [products, orders] joins orders -> products (N:1)") {
		auto plan = ComposeTemplateParts(*con.context, metas, edges, {1, 2}, 1, std::nullopt);
		CHECK(plan.connected);
		CHECK(!plan.chasm_trap);
		CHECK(plan.root_part == "orders");
		CHECK(plan.bridge_parts.empty());
		REQUIRE(plan.ordered_joins.size() == 1);
		CHECK(plan.ordered_joins[0].is_fanout_safe);
		CHECK(plan.composed_template_sql.find("part_orders") != string::npos);
		CHECK(plan.composed_template_sql.find("part_products") != string::npos);
		CHECK(plan.composed_template_sql.find("part_orders.\"amount\"") != string::npos);

		auto parsed = ParseDecideTemplate(*con.context, plan.composed_template_sql);
		REQUIRE(parsed.statement != nullptr);
	}

	SECTION("2-part auto-bridged [products, shipments] pulls orders as pruned bridge CTE") {
		auto plan = ComposeTemplateParts(*con.context, metas, edges, {1, 3}, 3, std::nullopt);
		CHECK(plan.connected);
		CHECK(!plan.chasm_trap);
		CHECK(plan.root_part == "shipments");
		CHECK(plan.selected_parts.size() == 2);
		CHECK(ContainsString(plan.selected_parts, "products"));
		CHECK(ContainsString(plan.selected_parts, "shipments"));
		CHECK(plan.bridge_parts == vector<string>{"orders"});
		REQUIRE(plan.ordered_joins.size() == 2);
		for (const auto &j : plan.ordered_joins) {
			CHECK(j.is_fanout_safe);
		}
		// Bridge CTE must use SELECT DISTINCT and strip WHERE?/?from:DATE/?to:DATE from orders
		CHECK(plan.composed_template_sql.find("part_orders AS") != string::npos);
		CHECK(plan.composed_template_sql.find("DISTINCT") != string::npos);
		CHECK(plan.composed_template_sql.find("?from:DATE") == string::npos);
		// Bridge columns (orders.amount, orders.quantity) must be excluded from outer ?dim/?metric
		CHECK(plan.composed_template_sql.find("part_orders.\"amount\"") == string::npos);
		CHECK(plan.composed_template_sql.find("part_orders.\"quantity\"") == string::npos);
		// Selected columns must be present
		CHECK(plan.composed_template_sql.find("part_shipments.\"delay_days\"") != string::npos);
		CHECK(plan.composed_template_sql.find("part_products.\"category\"") != string::npos);

		auto parsed = ParseDecideTemplate(*con.context, plan.composed_template_sql);
		REQUIRE(parsed.statement != nullptr);
	}

	SECTION("3-part Steiner [customers, products, shipments] bridges via orders rooted at shipments") {
		auto plan = ComposeTemplateParts(*con.context, metas, edges, {0, 1, 3}, 3, std::nullopt);
		CHECK(plan.connected);
		CHECK(!plan.chasm_trap);
		CHECK(plan.root_part == "shipments");
		CHECK(plan.selected_parts.size() == 3);
		CHECK(plan.bridge_parts == vector<string>{"orders"});
		REQUIRE(plan.ordered_joins.size() == 3);
		for (const auto &j : plan.ordered_joins) {
			CHECK(j.is_fanout_safe);
		}

		auto parsed = ParseDecideTemplate(*con.context, plan.composed_template_sql);
		REQUIRE(parsed.statement != nullptr);
	}
}

TEST_CASE("ComposeTemplateParts auto-projects missing FK/PK join keys inside CTEs",
          "[anofox_decide][decide_sql_compose]") {
	DuckDB db(nullptr);
	Connection con(db);
	SetupEcommerceSchema(con);
	auto rels = IntrospectAll(con, false);

	// Omit product_id from both products and orders SELECT lists!
	vector<DecideSqlTemplatePart> parts = {
	    {"products", "Products", "", "FROM products AS p SELECT p.product_name, p.category, p.unit_price"},
	    {"orders", "Orders", "", "FROM orders AS o SELECT o.order_date, o.amount"},
	};
	auto metas = AnalyzeAll(con, parts, rels);
	REQUIRE(metas[0].valid);
	REQUIRE(metas[1].valid);

	auto edges = BuildPartJoinGraph(metas, rels);
	REQUIRE(edges.size() == 1);
	CHECK(edges[0].source == "catalog_fk");

	auto plan = ComposeTemplateParts(*con.context, metas, edges, {0, 1}, 1, std::nullopt);
	CHECK(plan.connected);
	CHECK(plan.root_part == "orders");
	// Both CTEs must auto-project product_id so the outer JOIN binds cleanly
	CHECK(plan.composed_template_sql.find("product_id") != string::npos);

	auto parsed = ParseDecideTemplate(*con.context, plan.composed_template_sql);
	REQUIRE(parsed.statement != nullptr);
}

TEST_CASE("BuildPartJoinGraph explicit ON, shared_key fallback, and disconnected rejection",
          "[anofox_decide][decide_sql_compose]") {
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query(R"(
		CREATE TABLE v_products (id INTEGER PRIMARY KEY, name VARCHAR, price DOUBLE);
		CREATE TABLE v_orders (oid INTEGER, prod_ref INTEGER, qty DOUBLE);
		CREATE TABLE shared_parent (parent_id INTEGER PRIMARY KEY, label VARCHAR);
		CREATE TABLE shared_child (cid INTEGER, parent_id INTEGER, val DOUBLE);
		CREATE TABLE isolated_logs (log_id INTEGER PRIMARY KEY, msg VARCHAR, severity VARCHAR);
	)"));
	auto rels = IntrospectAll(con, false);

	SECTION("Explicit ON(...) without catalog FKs") {
		vector<DecideSqlTemplatePart> parts = {
		    {"v_products", "Products", "", "FROM v_products SELECT id, name, price"},
		    {"v_orders", "Orders", "v_orders.prod_ref = v_products.id", "FROM v_orders SELECT oid, prod_ref, qty"},
		};
		auto metas = AnalyzeAll(con, parts, rels);
		REQUIRE(metas[0].valid);
		REQUIRE(metas[1].valid);

		auto edges = BuildPartJoinGraph(metas, rels);
		REQUIRE(edges.size() == 1);
		CHECK(edges[0].source == "explicit_on");
		CHECK(edges[0].join_condition_sql.find("part_v_orders") != string::npos);
		CHECK(edges[0].join_condition_sql.find("part_v_products") != string::npos);

		auto plan = ComposeTemplateParts(*con.context, metas, edges, {0, 1}, 1, std::nullopt);
		CHECK(plan.connected);
		auto parsed = ParseDecideTemplate(*con.context, plan.composed_template_sql);
		REQUIRE(parsed.statement != nullptr);
	}

	SECTION("Conservative shared PK-to-*_id fallback") {
		vector<DecideSqlTemplatePart> parts = {
		    {"shared_parent", "Parent", "", "FROM shared_parent SELECT parent_id, label"},
		    {"shared_child", "Child", "", "FROM shared_child SELECT cid, parent_id, val"},
		};
		auto metas = AnalyzeAll(con, parts, rels);
		auto edges = BuildPartJoinGraph(metas, rels);
		REQUIRE(edges.size() == 1);
		CHECK(edges[0].source == "shared_key");
		CHECK(edges[0].from_part == "shared_child");
		CHECK(edges[0].to_part == "shared_parent");
		CHECK(edges[0].from_is_child_many);
	}

	SECTION("Disconnected parts return connected = false and never emit CROSS JOIN") {
		vector<DecideSqlTemplatePart> parts = {
		    {"v_products", "Products", "", "FROM v_products SELECT id, name, price"},
		    {"isolated_logs", "Logs", "", "FROM isolated_logs SELECT log_id, msg, severity"},
		};
		auto metas = AnalyzeAll(con, parts, rels);
		auto edges = BuildPartJoinGraph(metas, rels);
		CHECK(edges.empty());

		auto plan = ComposeTemplateParts(*con.context, metas, edges, {0, 1}, 0, std::nullopt);
		CHECK(!plan.connected);
		CHECK(plan.disconnected_parts == vector<string>{"isolated_logs"});
		CHECK(plan.composed_template_sql.find("CROSS JOIN") == string::npos);
	}
}

TEST_CASE("ComposeTemplateParts chasm-trap detection and pre-aggregation", "[anofox_decide][decide_sql_compose]") {
	DuckDB db(nullptr);
	Connection con(db);
	SetupEcommerceSchema(con);

	SECTION("N:1:M sibling fact with categorical dims flags chasm_trap = true") {
		REQUIRE_NO_FAIL(con.Query(R"(
			CREATE TABLE support_tickets (
				ticket_id INTEGER PRIMARY KEY,
				customer_id INTEGER REFERENCES customers(customer_id),
				priority VARCHAR,
				resolution_hours DOUBLE
			);
		)"));
		auto rels = IntrospectAll(con, false);
		vector<DecideSqlTemplatePart> parts = {
		    {"customers", "Customers", "", "FROM customers SELECT customer_id, company_name, country"},
		    {"orders", "Orders", "", "FROM orders SELECT order_id, customer_id, amount"},
		    {"support_tickets", "Support tickets", "",
		     "FROM support_tickets SELECT ticket_id, customer_id, priority, resolution_hours"},
		};
		auto metas = AnalyzeAll(con, parts, rels);
		auto edges = BuildPartJoinGraph(metas, rels);

		auto plan = ComposeTemplateParts(*con.context, metas, edges, {1, 2}, 1, std::nullopt);
		CHECK(plan.connected);
		CHECK(plan.chasm_trap);
		CHECK(!plan.chasm_detail.empty());
	}

	SECTION("N:1:M sibling fact with only join key + numeric measures pre-aggregates safely") {
		REQUIRE_NO_FAIL(con.Query(R"(
			CREATE TABLE ticket_metrics (
				ticket_id INTEGER PRIMARY KEY,
				customer_id INTEGER REFERENCES customers(customer_id),
				ticket_count INTEGER,
				resolution_hours DOUBLE
			);
		)"));
		auto rels = IntrospectAll(con, false);
		vector<DecideSqlTemplatePart> parts = {
		    {"customers", "Customers", "", "FROM customers SELECT customer_id, company_name, country"},
		    {"orders", "Orders", "", "FROM orders SELECT order_id, customer_id, amount"},
		    {"ticket_metrics", "Ticket metrics", "",
		     "FROM ticket_metrics SELECT ticket_id, customer_id, ticket_count, resolution_hours"},
		};
		auto metas = AnalyzeAll(con, parts, rels);
		auto edges = BuildPartJoinGraph(metas, rels);

		auto plan = ComposeTemplateParts(*con.context, metas, edges, {1, 2}, 1, std::nullopt);
		CHECK(plan.connected);
		CHECK(!plan.chasm_trap);
		CHECK(plan.pre_agg_parts == vector<string>{"ticket_metrics"});
		CHECK(plan.composed_template_sql.find("GROUP BY") != string::npos);

		auto parsed = ParseDecideTemplate(*con.context, plan.composed_template_sql);
		REQUIRE(parsed.statement != nullptr);
	}
}

TEST_CASE("ComposeTemplateParts custom COMBINE with ?dim[*] and ?metric[*]", "[anofox_decide][decide_sql_compose]") {
	DuckDB db(nullptr);
	Connection con(db);
	SetupEcommerceSchema(con);
	auto rels = IntrospectAll(con, false);
	auto parts = MakeEcommerceParts();
	auto metas = AnalyzeAll(con, parts, rels);
	auto edges = BuildPartJoinGraph(metas, rels);

	const string combine_sql =
	    "SELECT ?dim[*] AS breakdown, ?agg[AVG, MAX, SUM, COUNT](?metric[*]) AS metric_value "
	    "GROUP BY ALL ORDER BY metric_value ?dir[DESC, ASC] LIMIT? ?top_n:NUMBER";

	auto plan = ComposeTemplateParts(*con.context, metas, edges, {1, 3}, 3, combine_sql);
	CHECK(plan.connected);
	CHECK(plan.bridge_parts == vector<string>{"orders"});
	CHECK(plan.composed_template_sql.find("FROM part_shipments") != string::npos);
	CHECK(plan.composed_template_sql.find("part_products.\"category\"") != string::npos);
	CHECK(plan.composed_template_sql.find("part_shipments.\"delay_days\"") != string::npos);
	// Bridge-only columns must NOT appear in expanded ?dim[*] or ?metric[*]
	CHECK(plan.composed_template_sql.find("part_orders.\"amount\"") == string::npos);
	CHECK(plan.composed_template_sql.find("?dim[*]") == string::npos);
	CHECK(plan.composed_template_sql.find("?metric[*]") == string::npos);

	auto parsed = ParseDecideTemplate(*con.context, plan.composed_template_sql);
	REQUIRE(parsed.statement != nullptr);
}

TEST_CASE("ComposeTemplateParts rejects DML and multi-statement SQL injection",
          "[anofox_decide][decide_sql_compose]") {
	DuckDB db(nullptr);
	Connection con(db);
	SetupEcommerceSchema(con);
	auto rels = IntrospectAll(con, false);

	SECTION("DML in part.sql") {
		DecideSqlTemplatePart bad{"bad", "Bad", "", "DELETE FROM orders"};
		auto meta = AnalyzeTemplatePart(*con.context, bad, rels);
		CHECK(!meta.valid);
	}

	SECTION("Multi-statement injection in part.sql") {
		DecideSqlTemplatePart bad{"bad", "Bad", "", "SELECT * FROM products; DROP TABLE orders"};
		auto meta = AnalyzeTemplatePart(*con.context, bad, rels);
		CHECK(!meta.valid);
	}

	SECTION("Multi-statement injection in part.join_on") {
		DecideSqlTemplatePart bad{"bad", "Bad", "1=1; DROP TABLE orders", "FROM products SELECT product_id, category"};
		auto meta = AnalyzeTemplatePart(*con.context, bad, rels);
		CHECK(!meta.valid);
	}

	SECTION("DML / multi-statement in combine_sql") {
		auto parts = MakeEcommerceParts();
		auto metas = AnalyzeAll(con, parts, rels);
		auto edges = BuildPartJoinGraph(metas, rels);

		REQUIRE_THROWS(ComposeTemplateParts(*con.context, metas, edges, {1}, 1, string("DELETE FROM products")));
		REQUIRE_THROWS(
		    ComposeTemplateParts(*con.context, metas, edges, {1}, 1, string("SELECT 1; DROP TABLE products")));
		REQUIRE_THROWS(ComposeTemplateParts(
		    *con.context, metas, edges, {1}, 1,
		    string("WITH x AS (SELECT 1 AS a) SELECT a FROM x")));
	}

	SECTION("join_on with ORDER BY / HAVING / LIMIT is rejected") {
		DecideSqlTemplatePart bad{"bad", "Bad", "1=1 ORDER BY 1 LIMIT 1",
		                          "FROM products SELECT product_id, category"};
		auto meta = AnalyzeTemplatePart(*con.context, bad, rels);
		CHECK(!meta.valid);
	}
}

TEST_CASE("ComposeTemplateParts review regressions: col_comments, explicit_on key_pairs, COMBINE FROM+ORDER BY, chasm integer dim",
          "[anofox_decide][decide_sql_compose]") {
	DuckDB db(nullptr);
	Connection con(db);
	SetupEcommerceSchema(con);
	REQUIRE_NO_FAIL(con.Query("COMMENT ON COLUMN orders.amount IS 'Order revenue in USD'"));
	auto rels = IntrospectAll(con, false);
	auto parts = MakeEcommerceParts();
	auto metas = AnalyzeAll(con, parts, rels);
	auto edges = BuildPartJoinGraph(metas, rels);

	SECTION("col_comments stored under unqualified lowercase column name") {
		auto plan = ComposeTemplateParts(*con.context, metas, edges, {2}, 2, std::nullopt);
		REQUIRE(plan.col_comments.count("amount") == 1);
		CHECK(plan.col_comments.at("amount") == "Order revenue in USD");
	}

	SECTION("explicit_on populates key_pairs and infers N:1 direction from PK") {
		vector<DecideSqlTemplatePart> vparts = {
		    {"p_a", "Catalog", "", "FROM products SELECT product_id, category, unit_price"},
		    {"p_b", "Bridge", "p_b.product_id = p_a.product_id", "FROM orders SELECT order_id, product_id, amount"},
		};
		auto vmetas = AnalyzeAll(con, vparts, rels);
		auto vedges = BuildPartJoinGraph(vmetas, {});
		REQUIRE(vedges.size() == 1);
		CHECK(vedges[0].source == "explicit_on");
		CHECK(!vedges[0].key_pairs.empty());
		CHECK(vedges[0].from_part == "p_b");
		CHECK(vedges[0].to_part == "p_a");
		CHECK(vedges[0].from_is_child_many);
	}

	SECTION("COMBINE with explicit FROM and ?dim[*] in SELECT + ORDER BY preserves AST rewrite") {
		const string combine_sql =
		    "SELECT ?dim[*] AS breakdown, ?agg[AVG, COUNT](?metric[*]) AS v "
		    "FROM part_shipments JOIN part_orders ON part_shipments.order_id = part_orders.order_id "
		    "JOIN part_products ON part_orders.product_id = part_products.product_id "
		    "GROUP BY ALL ORDER BY ?dim[*] ASC";
		auto plan = ComposeTemplateParts(*con.context, metas, edges, {1, 3}, 3, combine_sql);
		CHECK(plan.composed_template_sql.find("?dim[*]") == string::npos);
		CHECK(plan.composed_template_sql.find("?metric[*]") == string::npos);
		CHECK(plan.composed_template_sql.find("__anofox_slot_wildcard") == string::npos);
	}

	SECTION("Chasm-trap rejects pre-aggregation when sibling has categorical integer column") {
		REQUIRE_NO_FAIL(con.Query(R"(
			CREATE TABLE ticket_cats (
				ticket_id INTEGER PRIMARY KEY,
				customer_id INTEGER REFERENCES customers(customer_id),
				category_code INTEGER,
				resolution_hours DOUBLE
			);
		)"));
		auto rels2 = IntrospectAll(con, false);
		vector<DecideSqlTemplatePart> cparts = {
		    {"customers", "Customers", "", "FROM customers SELECT customer_id, company_name, country"},
		    {"orders", "Orders", "", "FROM orders SELECT order_id, customer_id, amount"},
		    {"ticket_cats", "Tickets", "",
		     "FROM ticket_cats SELECT ticket_id, customer_id, category_code, resolution_hours"},
		};
		auto cmetas = AnalyzeAll(con, cparts, rels2);
		auto cedges = BuildPartJoinGraph(cmetas, rels2);
		auto plan = ComposeTemplateParts(*con.context, cmetas, cedges, {1, 2}, 1, std::nullopt);
		CHECK(plan.chasm_trap);
	}
}
