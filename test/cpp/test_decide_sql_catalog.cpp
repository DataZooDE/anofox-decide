#include "catch.hpp"
#include "decide_sql_catalog.hpp"

#include "duckdb.hpp"
#include "duckdb_compat.hpp"

#include <algorithm>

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

const DecideSqlRelation *FindRel(const vector<DecideSqlRelation> &rels, const string &name,
                                 const string &catalog = "") {
	for (const auto &rel : rels) {
		if (StringUtil::CIEquals(rel.name, name) &&
		    (catalog.empty() || StringUtil::CIEquals(rel.catalog, catalog))) {
			return &rel;
		}
	}
	return nullptr;
}

const DecideSqlColumn *FindCol(const DecideSqlRelation &rel, const string &name) {
	for (const auto &col : rel.columns) {
		if (StringUtil::CIEquals(col.name, name)) {
			return &col;
		}
	}
	return nullptr;
}

} // namespace

TEST_CASE("DecideIntrospectCatalog discovers tables, views, comments, PKs, FKs, and attached catalogs",
          "[decide_sql_catalog][anofox_decide]") {
	DuckDB db(nullptr);
	Connection con(db);

	REQUIRE_NO_FAIL(con.Query(R"(
		CREATE TABLE vendors (
			vendor_id INTEGER PRIMARY KEY,
			name VARCHAR NOT NULL,
			tier VARCHAR
		);
		COMMENT ON TABLE vendors IS 'Approved corporate vendors';
		COMMENT ON COLUMN vendors.name IS 'Vendor legal name';

		CREATE TABLE departments (
			department_id INTEGER PRIMARY KEY,
			name VARCHAR NOT NULL
		);

		CREATE TABLE card_spend (
			spend_id BIGINT PRIMARY KEY,
			vendor_id INTEGER REFERENCES vendors(vendor_id),
			department_id INTEGER REFERENCES departments(department_id),
			spend_date DATE,
			amount DOUBLE,
			is_reimbursable BOOLEAN,
			category VARCHAR,
			notes VARCHAR
		);
		COMMENT ON TABLE card_spend IS 'Corporate credit card transactions';
		COMMENT ON COLUMN card_spend.amount IS 'Transaction amount in USD';

		INSERT INTO vendors VALUES (1, 'Acme Corp', 'gold'), (2, 'Globex', 'silver');
		INSERT INTO departments VALUES (10, 'Engineering'), (20, 'Sales');
		INSERT INTO card_spend VALUES
			(100, 1, 10, DATE '2025-03-15', 1250.50, true, 'Software', 'Annual license'),
			(101, 2, 20, DATE '2025-04-01', 300.00, false, 'Travel', NULL);

		CREATE VIEW engineering_spend AS
		SELECT s.spend_id, s.amount, v.name AS vendor_name
		FROM card_spend s
		JOIN vendors v ON s.vendor_id = v.vendor_id
		WHERE s.department_id = 10;
		COMMENT ON VIEW engineering_spend IS 'Spend filtered to Engineering';

		ATTACH ':memory:' AS ext_db;
		CREATE TABLE ext_db.main.invoices (
			invoice_id INTEGER PRIMARY KEY,
			total_due DECIMAL(12, 2),
			issued_at TIMESTAMP
		);
	)"));

	con.context->transaction.BeginTransaction();
	DecideSqlScope scope;
	scope.sample_values = false;
	vector<string> skipped_notes;
	auto rels = DecideIntrospectCatalog(*con.context, scope, &skipped_notes);
	con.context->transaction.Commit();

	// System/internal catalogs and schemas must be excluded.
	for (const auto &rel : rels) {
		REQUIRE(!StringUtil::CIEquals(rel.catalog, "system"));
		REQUIRE(!StringUtil::CIEquals(rel.schema, "information_schema"));
		REQUIRE(!StringUtil::CIEquals(rel.schema, "pg_catalog"));
	}

	auto *vendors = FindRel(rels, "vendors");
	auto *departments = FindRel(rels, "departments");
	auto *card_spend = FindRel(rels, "card_spend");
	auto *eng_view = FindRel(rels, "engineering_spend");
	auto *invoices = FindRel(rels, "invoices", "ext_db");

	REQUIRE(vendors != nullptr);
	REQUIRE(departments != nullptr);
	REQUIRE(card_spend != nullptr);
	REQUIRE(eng_view != nullptr);
	REQUIRE(invoices != nullptr);

	// Table vs View flags & comments
	REQUIRE(!vendors->is_view);
	REQUIRE(vendors->comment == "Approved corporate vendors");
	REQUIRE(card_spend->comment == "Corporate credit card transactions");
	REQUIRE(eng_view->is_view);
	REQUIRE(eng_view->comment == "Spend filtered to Engineering");

	// Qualified SQL quoting
	REQUIRE_THAT(invoices->qualified_sql, Contains("\"ext_db\""));
	REQUIRE_THAT(invoices->qualified_sql, Contains("\"invoices\""));

	// Columns, categories, PKs, and comments
	auto *v_id = FindCol(*vendors, "vendor_id");
	auto *v_name = FindCol(*vendors, "name");
	REQUIRE(v_id != nullptr);
	REQUIRE(v_id->is_pk);
	REQUIRE(v_id->category == "numeric");
	REQUIRE(v_name != nullptr);
	REQUIRE(!v_name->is_pk);
	REQUIRE(v_name->category == "string");
	REQUIRE(v_name->comment == "Vendor legal name");

	auto *s_date = FindCol(*card_spend, "spend_date");
	auto *s_amt = FindCol(*card_spend, "amount");
	auto *s_reimb = FindCol(*card_spend, "is_reimbursable");
	auto *s_cat = FindCol(*card_spend, "category");
	REQUIRE(s_date != nullptr);
	REQUIRE(s_date->category == "temporal");
	REQUIRE(s_amt != nullptr);
	REQUIRE(s_amt->category == "numeric");
	REQUIRE(s_amt->comment == "Transaction amount in USD");
	REQUIRE(s_reimb != nullptr);
	REQUIRE(s_reimb->category == "boolean");
	REQUIRE(s_cat != nullptr);
	REQUIRE(s_cat->category == "string");
	REQUIRE(s_cat->sample_values.empty());

	// View columns
	auto *vw_amt = FindCol(*eng_view, "amount");
	auto *vw_vname = FindCol(*eng_view, "vendor_name");
	REQUIRE(vw_amt != nullptr);
	REQUIRE(vw_amt->category == "numeric");
	REQUIRE(vw_vname != nullptr);
	REQUIRE(vw_vname->category == "string");

	// Foreign key edges: outgoing on card_spend, incoming on vendors & departments
	REQUIRE(card_spend->foreign_keys.size() == 2);
	REQUIRE(!vendors->foreign_keys.empty());
	REQUIRE(!departments->foreign_keys.empty());

	bool found_vendor_fk = false;
	for (const auto &fk : card_spend->foreign_keys) {
		if (StringUtil::CIEquals(fk.to_relation, vendors->qualified_sql) ||
		    StringUtil::CIEquals(fk.to_relation, vendors->display_name) ||
		    fk.to_relation.find("vendors") != string::npos) {
			found_vendor_fk = true;
			REQUIRE(fk.from_columns == vector<string> {"vendor_id"});
			REQUIRE(fk.to_columns == vector<string> {"vendor_id"});
		}
	}
	REQUIRE(found_vendor_fk);

	// OptionDescription contains relation name, comment, and key columns
	auto desc = card_spend->OptionDescription();
	REQUIRE_THAT(desc, Contains("card_spend"));
	REQUIRE_THAT(desc, Contains("Corporate credit card transactions"));
	REQUIRE_THAT(desc, Contains("amount"));

	// Scope filtering by catalog & tables
	con.context->transaction.BeginTransaction();
	DecideSqlScope ext_scope;
	ext_scope.catalog = "ext_db";
	auto ext_rels = DecideIntrospectCatalog(*con.context, ext_scope);
	con.context->transaction.Commit();
	REQUIRE(ext_rels.size() == 1);
	REQUIRE(StringUtil::CIEquals(ext_rels[0].name, "invoices"));

	con.context->transaction.BeginTransaction();
	DecideSqlScope tbl_scope;
	tbl_scope.tables = {"vendors", "card_spend"};
	auto tbl_rels = DecideIntrospectCatalog(*con.context, tbl_scope);
	con.context->transaction.Commit();
	REQUIRE(tbl_rels.size() == 2);
}

TEST_CASE("DecideIntrospectCatalog sample_values=false vs sample_values=true",
          "[decide_sql_catalog][anofox_decide]") {
	DuckDB db(nullptr);
	Connection con(db);

	REQUIRE_NO_FAIL(con.Query(R"(
		CREATE TABLE items (
			id INTEGER PRIMARY KEY,
			category VARCHAR,
			status ENUM('open', 'closed', 'pending'),
			price DOUBLE
		);
		INSERT INTO items VALUES
			(1, 'Books', 'open', 19.99),
			(2, 'Electronics', 'closed', 299.00),
			(3, 'Books', 'pending', 12.50),
			(4, NULL, 'open', 5.00);
	)"));

	con.context->transaction.BeginTransaction();
	DecideSqlScope no_sample;
	no_sample.tables = {"items"};
	no_sample.sample_values = false;
	auto rels_no_sample = DecideIntrospectCatalog(*con.context, no_sample);
	con.context->transaction.Commit();

	REQUIRE(rels_no_sample.size() == 1);
	auto *cat_no = FindCol(rels_no_sample[0], "category");
	auto *stat_no = FindCol(rels_no_sample[0], "status");
	REQUIRE(cat_no != nullptr);
	REQUIRE(cat_no->sample_values.empty());
	REQUIRE(stat_no != nullptr);
	REQUIRE(stat_no->sample_values.empty());

	con.context->transaction.BeginTransaction();
	DecideSqlScope with_sample;
	with_sample.tables = {"items"};
	with_sample.sample_values = true;
	with_sample.sample_limit = 2;
	auto rels_sample = DecideIntrospectCatalog(*con.context, with_sample);
	con.context->transaction.Commit();

	REQUIRE(rels_sample.size() == 1);
	auto *cat_yes = FindCol(rels_sample[0], "category");
	auto *stat_yes = FindCol(rels_sample[0], "status");
	auto *price_yes = FindCol(rels_sample[0], "price");
	REQUIRE(cat_yes != nullptr);
	REQUIRE(cat_yes->sample_values == vector<string> {"Books", "Electronics"});
	REQUIRE(stat_yes != nullptr);
	REQUIRE(stat_yes->sample_values.size() == 2); // sorted, limited to 2: 'closed', 'open'
	REQUIRE(stat_yes->sample_values == vector<string> {"closed", "open"});
	REQUIRE(price_yes != nullptr);
	REQUIRE(price_yes->sample_values.empty()); // numeric column not sampled
}

TEST_CASE("SynthesizeTablePegTemplate emits valid PEG SQL template with FK JOIN?, ?agg, WHERE?, AND?, GROUP BY ALL, ORDER BY, LIMIT?",
          "[decide_sql_catalog][anofox_decide]") {
	DuckDB db(nullptr);
	Connection con(db);

	REQUIRE_NO_FAIL(con.Query(R"(
		CREATE TABLE vendors (
			vendor_id INTEGER PRIMARY KEY,
			name VARCHAR NOT NULL
		);
		CREATE TABLE card_spend (
			spend_id BIGINT PRIMARY KEY,
			vendor_id INTEGER REFERENCES vendors(vendor_id),
			spend_date DATE,
			amount DOUBLE,
			category VARCHAR
		);
		INSERT INTO vendors VALUES (1, 'Acme');
		INSERT INTO card_spend VALUES (1, 1, DATE '2025-03-01', 100.0, 'Software');
	)"));

	con.context->transaction.BeginTransaction();
	DecideSqlScope scope;
	scope.sample_values = true;
	scope.sample_limit = 10;
	auto rels = DecideIntrospectCatalog(*con.context, scope);
	con.context->transaction.Commit();

	auto *card_spend = FindRel(rels, "card_spend");
	auto *vendors = FindRel(rels, "vendors");
	REQUIRE(card_spend != nullptr);
	REQUIRE(vendors != nullptr);

	auto tpl = SynthesizeTablePegTemplate(*card_spend, {*vendors}, scope);
	REQUIRE_THAT(tpl, Contains("FROM "));
	REQUIRE_THAT(tpl, Contains("JOIN? "));
	REQUIRE_THAT(tpl, Contains("SELECT"));
	REQUIRE_THAT(tpl, Contains("?agg[SUM, AVG, MIN, MAX, COUNT](t0.\"amount\")"));
	REQUIRE(tpl.find("?agg[SUM, AVG, MIN, MAX, COUNT](t0.\"vendor_id\")") == string::npos);
	REQUIRE_THAT(tpl, Contains("t0.\"amount\" >= ?min_val:NUMBER"));
	REQUIRE_THAT(tpl, Contains("t1.\"name\" = ?filter_"));
	REQUIRE_THAT(tpl, Contains("WHERE? "));
	REQUIRE_THAT(tpl, Contains("AND? "));
	REQUIRE_THAT(tpl, Contains("GROUP BY ALL"));
	REQUIRE_THAT(tpl, Contains("ORDER BY "));
	REQUIRE_THAT(tpl, Contains("?dir[DESC, ASC]"));
	REQUIRE_THAT(tpl, Contains("LIMIT? ?top_n:NUMBER"));
}

TEST_CASE("SynthesizeTablePegTemplate skips unrelated/self neighbors and handles degenerate tables",
          "[decide_sql_catalog][anofox_decide]") {
	DuckDB db(nullptr);
	Connection con(db);

	REQUIRE_NO_FAIL(con.Query(R"(
		CREATE TABLE vendors (
			vendor_id INTEGER PRIMARY KEY,
			name VARCHAR NOT NULL
		);
		CREATE TABLE card_spend (
			spend_id BIGINT PRIMARY KEY,
			vendor_id INTEGER REFERENCES vendors(vendor_id),
			amount DOUBLE
		);
		CREATE TABLE unrelated (
			uid INTEGER PRIMARY KEY,
			label VARCHAR
		);
		CREATE TABLE flags_only (
			flag BOOLEAN,
			raw_data BLOB
		);
	)"));

	con.context->transaction.BeginTransaction();
	DecideSqlScope scope;
	auto rels = DecideIntrospectCatalog(*con.context, scope);
	con.context->transaction.Commit();

	auto *card_spend = FindRel(rels, "card_spend");
	auto *vendors = FindRel(rels, "vendors");
	auto *unrelated = FindRel(rels, "unrelated");
	auto *flags_only = FindRel(rels, "flags_only");
	REQUIRE(card_spend != nullptr);
	REQUIRE(vendors != nullptr);
	REQUIRE(unrelated != nullptr);
	REQUIRE(flags_only != nullptr);

	// Parent-side FK_TYPE_PRIMARY_KEY_TABLE direction on vendors->foreign_keys
	REQUIRE(vendors->foreign_keys.size() == 1);
	REQUIRE(vendors->foreign_keys[0].from_relation == card_spend->qualified_sql);
	REQUIRE(vendors->foreign_keys[0].to_relation == vendors->qualified_sql);
	REQUIRE(vendors->foreign_keys[0].from_columns == vector<string> {"vendor_id"});
	REQUIRE(vendors->foreign_keys[0].to_columns == vector<string> {"vendor_id"});

	// Passing self + unrelated + valid FK neighbor must not emit ON TRUE or self-join
	auto tpl = SynthesizeTablePegTemplate(*card_spend, {*card_spend, *unrelated, *vendors}, scope);
	REQUIRE(tpl.find("ON TRUE") == string::npos);
	REQUIRE(tpl.find("unrelated") == string::npos);
	REQUIRE_THAT(tpl, Contains("JOIN? " + vendors->qualified_sql + " AS t1 ON t0.\"vendor_id\" = t1.\"vendor_id\""));
	REQUIRE_THAT(tpl, Contains("t1.\"name\" = ?filter_"));

	// Degenerate table with no temporal/numeric/string columns falls back to ?agg[COUNT](*)
	auto deg_tpl = SynthesizeTablePegTemplate(*flags_only, {}, scope);
	REQUIRE_THAT(deg_tpl, Contains("?agg[COUNT](*) AS metric_value"));
	REQUIRE_THAT(deg_tpl, Contains("GROUP BY ALL"));
}

TEST_CASE("SynthesizeTablePegTemplate handles wide NYC Yellow Taxi schema with optional ?period, integer ID ?dim, and selectable ?metric",
          "[decide_sql_catalog][anofox_decide]") {
	DuckDB db(nullptr);
	Connection con(db);

	REQUIRE_NO_FAIL(con.Query(R"(
		CREATE TABLE yellow_taxi (
			VendorID BIGINT,
			tpep_pickup_datetime TIMESTAMP,
			tpep_dropoff_datetime TIMESTAMP,
			passenger_count BIGINT,
			trip_distance DOUBLE,
			RatecodeID BIGINT,
			store_and_fwd_flag VARCHAR,
			PULocationID INTEGER,
			DOLocationID INTEGER,
			payment_type BIGINT,
			fare_amount DOUBLE,
			extra DOUBLE,
			mta_tax DOUBLE,
			tip_amount DOUBLE,
			tolls_amount DOUBLE,
			improvement_surcharge DOUBLE,
			total_amount DOUBLE,
			congestion_surcharge DOUBLE,
			Airport_fee DOUBLE
		);
	)"));

	con.context->transaction.BeginTransaction();
	DecideSqlScope scope;
	auto rels = DecideIntrospectCatalog(*con.context, scope);
	con.context->transaction.Commit();

	auto *taxi = FindRel(rels, "yellow_taxi");
	REQUIRE(taxi != nullptr);

	auto tpl = SynthesizeTablePegTemplate(*taxi, {}, scope);
	// Time period must be OPTIONAL (includes NONE, not mandatory ?grain)
	REQUIRE_THAT(tpl, Contains("?period[NONE, date_trunc('day', t0.\"tpep_pickup_datetime\")"));
	REQUIRE(tpl.find("?grain[") == string::npos);
	// Integer/ID/type columns must appear in ?dim[...]
	REQUIRE_THAT(tpl, Contains("t0.\"VendorID\""));
	REQUIRE_THAT(tpl, Contains("t0.\"payment_type\""));
	REQUIRE_THAT(tpl, Contains("t0.\"PULocationID\""));
	// Multiple numeric measures must emit selectable ?metric[...] inside ?agg[...]
	REQUIRE_THAT(tpl, Contains("?agg[SUM, AVG, MIN, MAX, COUNT](?metric["));
	REQUIRE_THAT(tpl, Contains("t0.\"passenger_count\""));
	REQUIRE_THAT(tpl, Contains("t0.\"trip_distance\""));
	REQUIRE_THAT(tpl, Contains("t0.\"fare_amount\""));
	REQUIRE_THAT(tpl, Contains("t0.\"tip_amount\""));
	REQUIRE_THAT(tpl, Contains("t0.\"total_amount\""));
}

TEST_CASE("DecideIntrospectCatalog handles schema filtering, broken views, odd identifiers, and quotes in samples",
          "[decide_sql_catalog][anofox_decide]") {
	DuckDB db(nullptr);
	Connection con(db);

	REQUIRE_NO_FAIL(con.Query(R"(
		CREATE SCHEMA analytics;
		CREATE TABLE analytics."odd""tbl space" (
			"odd""col space" VARCHAR,
			val INTEGER
		);
		INSERT INTO analytics."odd""tbl space" VALUES ('O''Reilly', 1), ('Acme', 2);

		CREATE TABLE base_tbl (id INTEGER);
		CREATE VIEW broken_view AS SELECT id FROM base_tbl;
		DROP TABLE base_tbl;
	)"));

	con.context->transaction.BeginTransaction();
	DecideSqlScope scope;
	scope.schema = "analytics";
	scope.sample_values = true;
	scope.sample_limit = 10;
	vector<string> skipped_notes;
	auto rels = DecideIntrospectCatalog(*con.context, scope, &skipped_notes);
	con.context->transaction.Commit();

	REQUIRE(rels.size() == 1);
	REQUIRE(rels[0].schema == "analytics");
	REQUIRE(rels[0].name == "odd\"tbl space");
	REQUIRE_THAT(rels[0].qualified_sql, Contains("\"odd\"\"tbl space\""));
	REQUIRE(!rels[0].columns.empty());
	REQUIRE(rels[0].columns[0].sample_values == vector<string> {"Acme", "O'Reilly"});

	auto tpl = SynthesizeTablePegTemplate(rels[0], {}, scope);
	REQUIRE_THAT(tpl, Contains("'O''Reilly'"));

	// Introspecting main schema with broken_view must not abort and must record skipped_notes
	con.context->transaction.BeginTransaction();
	DecideSqlScope main_scope;
	main_scope.schema = "main";
	vector<string> main_notes;
	auto main_rels = DecideIntrospectCatalog(*con.context, main_scope, &main_notes);
	con.context->transaction.Commit();

	REQUIRE(main_rels.empty());
	REQUIRE(!main_notes.empty());
}

TEST_CASE("SynthesizeTablePegTemplate emits non-PK FK neighbor dims, multi-column string & bool filters, and skips prose",
          "[decide_sql_catalog][anofox_decide]") {
	DuckDB db(nullptr);
	Connection con(db);

	REQUIRE_NO_FAIL(con.Query(R"(
		CREATE TABLE suppliers (
			supplier_id VARCHAR PRIMARY KEY,
			supplier_name VARCHAR NOT NULL,
			region VARCHAR NOT NULL,
			promised_days INTEGER
		);
		CREATE TABLE purchase_orders (
			po_id VARCHAR PRIMARY KEY,
			supplier_id VARCHAR REFERENCES suppliers(supplier_id),
			ordered_at DATE,
			status VARCHAR,
			priority VARCHAR,
			lead_time_days DOUBLE,
			is_late BOOLEAN,
			ticket_text VARCHAR
		);
		INSERT INTO suppliers VALUES ('SUP-1', 'Nordic Steel', 'eu', 7), ('SUP-2', 'Pacific Parts', 'asia', 14);
		INSERT INTO purchase_orders VALUES
			('PO-1', 'SUP-1', DATE '2025-02-01', 'closed', 'high', 9.0, true,
			 'Long customer narrative describing delivery issues across multiple warehouses in detail'),
			('PO-2', 'SUP-2', DATE '2025-03-01', 'open', 'low', 17.0, false,
			 'Another extended free-text note explaining supplier rescheduling and customs clearance');
	)"));

	con.context->transaction.BeginTransaction();
	DecideSqlScope scope;
	scope.sample_values = true;
	scope.sample_limit = 10;
	auto rels = DecideIntrospectCatalog(*con.context, scope);
	con.context->transaction.Commit();

	auto *po = FindRel(rels, "purchase_orders");
	auto *sup = FindRel(rels, "suppliers");
	REQUIRE(po != nullptr);
	REQUIRE(sup != nullptr);

	auto tpl = SynthesizeTablePegTemplate(*po, {*sup}, scope);
	// Joined FK neighbor must expose non-PK categorical columns (NOT stop at VARCHAR PK supplier_id)
	REQUIRE_THAT(tpl, Contains("t1.\"supplier_name\""));
	REQUIRE_THAT(tpl, Contains("t1.\"region\""));
	// Multi-column string filters + boolean filter on primary table
	REQUIRE_THAT(tpl, Contains("t0.\"status\" = ?filter_status["));
	REQUIRE_THAT(tpl, Contains("t0.\"priority\" = ?filter_priority["));
	REQUIRE_THAT(tpl, Contains("t0.\"is_late\" = ?filter_is_late:BOOL"));
	// Free-text prose column and VARCHAR PK must not pollute ?dim or filter predicates
	REQUIRE(tpl.find("ticket_text") == string::npos);
	REQUIRE(tpl.find("po_id") == string::npos);
}

TEST_CASE("SynthesizeTablePegTemplate keeps integer measures (heart_rate, stock_level, payment_cents, FinancialAid) in ?metric",
          "[decide_sql_catalog][anofox_decide]") {
	DuckDB db(nullptr);
	Connection con(db);

	REQUIRE_NO_FAIL(con.Query(R"(
		CREATE TABLE clinical_ops (
			patient_id INTEGER PRIMARY KEY,
			ward VARCHAR,
			heart_rate INTEGER,
			hourly_rate INTEGER,
			payment_cents INTEGER,
			stock_level INTEGER,
			moderated_count INTEGER,
			FinancialAid INTEGER,
			payment_type INTEGER
		);
	)"));

	con.context->transaction.BeginTransaction();
	DecideSqlScope scope;
	scope.sample_values = false;
	auto rels = DecideIntrospectCatalog(*con.context, scope);
	con.context->transaction.Commit();

	auto *ops = FindRel(rels, "clinical_ops");
	REQUIRE(ops != nullptr);
	auto tpl = SynthesizeTablePegTemplate(*ops, {}, scope);

	auto metric_pos = tpl.find("?metric[");
	REQUIRE(metric_pos != string::npos);
	auto metric_end = tpl.find("]", metric_pos);
	string metric_slice = tpl.substr(metric_pos, metric_end - metric_pos);

	REQUIRE_THAT(metric_slice, Contains("heart_rate"));
	REQUIRE_THAT(metric_slice, Contains("hourly_rate"));
	REQUIRE_THAT(metric_slice, Contains("payment_cents"));
	REQUIRE_THAT(metric_slice, Contains("stock_level"));
	REQUIRE_THAT(metric_slice, Contains("moderated_count"));
	REQUIRE_THAT(metric_slice, Contains("FinancialAid"));
	REQUIRE(metric_slice.find("payment_type") == string::npos);
	REQUIRE(metric_slice.find("patient_id") == string::npos);
}

TEST_CASE("DecideIntrospectCatalog extracts ENUM, NOT NULL, UNIQUE, CHECK, DEFAULT, schema comments, and self-referencing FKs",
          "[decide_sql_catalog][anofox_decide]") {
	DuckDB db(nullptr);
	Connection con(db);

	REQUIRE_NO_FAIL(con.Query(R"(
		CREATE SCHEMA hr;

		CREATE TYPE hr.ticket_status AS ENUM ('open', 'triaged', 'resolved');

		CREATE TABLE hr.employees (
			emp_id INTEGER PRIMARY KEY,
			email VARCHAR NOT NULL UNIQUE,
			manager_id INTEGER REFERENCES hr.employees(emp_id),
			status hr.ticket_status DEFAULT 'open',
			salary DOUBLE NOT NULL CHECK (salary > 0),
			bio VARCHAR
		);
		COMMENT ON TABLE hr.employees IS 'Employee directory and reporting hierarchy';
		COMMENT ON COLUMN hr.employees.manager_id IS 'Self-referencing manager FK';
	)"));

	con.context->transaction.BeginTransaction();
	DecideSqlScope scope;
	scope.schema = "hr";
	scope.sample_values = false;
	auto rels = DecideIntrospectCatalog(*con.context, scope);
	con.context->transaction.Commit();

	REQUIRE(rels.size() == 1);
	const auto &emp = rels[0];
	REQUIRE(emp.schema_comment.empty());
	REQUIRE(emp.comment == "Employee directory and reporting hierarchy");
	REQUIRE(!emp.check_constraints.empty());
	bool found_salary_check = false;
	for (const auto &chk : emp.check_constraints) {
		if (chk.find("salary") != string::npos) {
			found_salary_check = true;
		}
	}
	REQUIRE(found_salary_check);

	// Self-referencing FK: employees(manager_id) -> employees(emp_id)
	REQUIRE(emp.foreign_keys.size() == 1);
	REQUIRE(emp.foreign_keys[0].from_relation == emp.qualified_sql);
	REQUIRE(emp.foreign_keys[0].to_relation == emp.qualified_sql);
	REQUIRE(emp.foreign_keys[0].from_columns == vector<string> {"manager_id"});
	REQUIRE(emp.foreign_keys[0].to_columns == vector<string> {"emp_id"});

	auto *c_emp_id = FindCol(emp, "emp_id");
	auto *c_email = FindCol(emp, "email");
	auto *c_mgr = FindCol(emp, "manager_id");
	auto *c_status = FindCol(emp, "status");
	auto *c_salary = FindCol(emp, "salary");
	auto *c_bio = FindCol(emp, "bio");

	REQUIRE(c_emp_id != nullptr);
	REQUIRE(c_emp_id->is_pk);
	REQUIRE(c_emp_id->is_not_null);
	REQUIRE(c_emp_id->is_unique);

	REQUIRE(c_email != nullptr);
	REQUIRE(!c_email->is_pk);
	REQUIRE(c_email->is_not_null);
	REQUIRE(c_email->is_unique);

	REQUIRE(c_mgr != nullptr);
	REQUIRE(!c_mgr->is_not_null);
	REQUIRE(c_mgr->comment == "Self-referencing manager FK");

	REQUIRE(c_status != nullptr);
	REQUIRE(c_status->has_default);
	REQUIRE_THAT(c_status->default_sql, Contains("open"));
	REQUIRE(c_status->enum_values == vector<string> {"open", "triaged", "resolved"});
	REQUIRE(c_status->sample_values.empty()); // zero table scan when sample_values=false

	REQUIRE(c_salary != nullptr);
	REQUIRE(c_salary->is_not_null);
	REQUIRE(!c_salary->has_default);

	REQUIRE(c_bio != nullptr);
	REQUIRE(!c_bio->is_not_null);
	REQUIRE(!c_bio->is_unique);
	REQUIRE(!c_bio->has_default);

	// SynthesizeTablePegTemplate must populate ENUM filter hints even with sample_values=false
	auto tpl = SynthesizeTablePegTemplate(emp, {}, scope);
	REQUIRE_THAT(tpl, Contains("t0.\"status\" = ?filter_status['open', 'triaged', 'resolved']"));
}

TEST_CASE("decide_catalog and anofox_decide_catalog expose enriched metadata across native, TEMP, and ATTACHed catalogs",
          "[decide_sql_catalog][anofox_decide]") {
	DuckDB db(nullptr);
	ExtensionLoader loader(*db.instance, "anofox_decide");
	RegisterDecideCatalogMetadata(loader);

	Connection con(db);
	REQUIRE_NO_FAIL(con.Query(R"(
		CREATE SCHEMA ops;
		CREATE TYPE ops.sev_enum AS ENUM ('low', 'high');
		CREATE TABLE ops.alerts (
			alert_id INTEGER PRIMARY KEY,
			code VARCHAR NOT NULL UNIQUE,
			severity ops.sev_enum DEFAULT 'low',
			score DOUBLE CHECK (score >= 0.0)
		);
		COMMENT ON TABLE ops.alerts IS 'System alerts';
		COMMENT ON COLUMN ops.alerts.code IS 'Unique alert code';

		CREATE TEMP TABLE tmp_notes (
			note_id INTEGER PRIMARY KEY,
			body VARCHAR
		);

		ATTACH ':memory:' AS ext_cat;
		CREATE TABLE ext_cat.main.ext_items (
			item_id INTEGER PRIMARY KEY,
			parent_id INTEGER REFERENCES ext_cat.main.ext_items(item_id),
			label VARCHAR NOT NULL
		);
	)"));

	// 0-arg decide_catalog() returns all columns across native, TEMP, and ATTACHed
	auto res_all = con.Query("SELECT catalog_name, schema_name, relation_name, relation_type, relation_comment, "
	                         "schema_comment, column_name, column_type, category, column_comment, is_pk, "
	                         "is_not_null, is_unique, has_default, default_sql, enum_values, foreign_keys, "
	                         "check_constraints FROM decide_catalog() ORDER BY catalog_name, schema_name, relation_name, column_name");
	REQUIRE_NO_FAIL(res_all);
	REQUIRE(res_all->ColumnCount() == 18);
	auto rows_all = ::duckdb_compat::FetchRows(*res_all);
	REQUIRE(rows_all.size() >= 9); // 4 alerts + 2 tmp_notes + 3 ext_items

	// Named parameter filtering: catalog, schema, tables
	auto prep_alerts = con.Prepare(
	    "SELECT relation_name, relation_type, relation_comment, schema_comment, column_name, column_comment, "
	    "is_pk, is_not_null, is_unique, has_default, default_sql, enum_values, check_constraints "
	    "FROM anofox_decide_catalog(schema := 'ops', tables := $1) ORDER BY column_name");
	REQUIRE(!prep_alerts->HasError());
	auto res_alerts = prep_alerts->Execute(Value::LIST(LogicalType::VARCHAR, {Value("alerts")}));
	REQUIRE_NO_FAIL(res_alerts);
	auto rows_alerts = ::duckdb_compat::FetchRows(*res_alerts);
	REQUIRE(rows_alerts.size() == 4);

	// Rows ordered by column_name: alert_id (0), code (1), score (2), severity (3)
	REQUIRE(rows_alerts[0][4].ToString() == "alert_id");
	REQUIRE(rows_alerts[0][6].GetValue<bool>() == true); // is_pk
	REQUIRE(rows_alerts[0][7].GetValue<bool>() == true); // is_not_null
	REQUIRE(rows_alerts[0][8].GetValue<bool>() == true); // is_unique

	REQUIRE(rows_alerts[1][4].ToString() == "code");
	REQUIRE(rows_alerts[1][5].ToString() == "Unique alert code");
	REQUIRE(rows_alerts[1][7].GetValue<bool>() == true); // is_not_null
	REQUIRE(rows_alerts[1][8].GetValue<bool>() == true); // is_unique

	REQUIRE(rows_alerts[3][4].ToString() == "severity");
	REQUIRE(rows_alerts[3][9].GetValue<bool>() == true); // has_default
	REQUIRE_THAT(rows_alerts[3][10].ToString(), Contains("low"));
	auto enum_val = rows_alerts[3][11];
	REQUIRE(ListValue::GetChildren(enum_val).size() == 2);
	REQUIRE(ListValue::GetChildren(enum_val)[0].ToString() == "low");
	REQUIRE(ListValue::GetChildren(enum_val)[1].ToString() == "high");

	auto chk_val = rows_alerts[3][12];
	REQUIRE(ListValue::GetChildren(chk_val).size() == 1);

	// ATTACHed catalog filter + self-referencing FK
	auto prep_ext = con.Prepare(
	    "SELECT column_name, foreign_keys FROM decide_catalog(catalog := 'ext_cat', tables := $1) "
	    "WHERE column_name = 'parent_id'");
	REQUIRE(!prep_ext->HasError());
	auto res_ext = prep_ext->Execute(Value::LIST(LogicalType::VARCHAR, {Value("ext_items")}));
	REQUIRE_NO_FAIL(res_ext);
	auto rows_ext = ::duckdb_compat::FetchRows(*res_ext);
	REQUIRE(rows_ext.size() == 1);
	auto fk_list = ListValue::GetChildren(rows_ext[0][1]);
	REQUIRE(fk_list.size() == 1);
	REQUIRE_THAT(fk_list[0].ToString(), Contains("parent_id"));

	// TEMP catalog visible in 0-arg scan
	auto prep_tmp = con.Prepare("SELECT relation_name FROM decide_catalog(tables := $1)");
	REQUIRE(!prep_tmp->HasError());
	auto res_tmp = prep_tmp->Execute(Value::LIST(LogicalType::VARCHAR, {Value("tmp_notes")}));
	REQUIRE_NO_FAIL(res_tmp);
	auto rows_tmp = ::duckdb_compat::FetchRows(*res_tmp);
	REQUIRE(rows_tmp.size() == 2);

	// duckdb_functions() docs & categories check
	auto res_docs = con.Query(
	    "SELECT function_name, categories FROM duckdb_functions() "
	    "WHERE function_name IN ('anofox_decide_catalog', 'decide_catalog') ORDER BY function_name");
	REQUIRE_NO_FAIL(res_docs);
	auto rows_docs = ::duckdb_compat::FetchRows(*res_docs);
	REQUIRE(rows_docs.size() >= 2);
}
