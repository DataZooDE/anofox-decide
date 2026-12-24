#include "decide_source.hpp"

#include "decide_ast_compat.hpp"
#include "decide_errors.hpp"
#include "decide_interrupt.hpp"
#include "decide_sql_engine.hpp"
#include "decide_trim.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/schema_catalog_entry.hpp"
#include "duckdb/catalog/catalog_search_path.hpp"
#include "duckdb/catalog/entry_lookup_info.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/client_data.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database_manager.hpp"
#include "duckdb/parser/parsed_expression_iterator.hpp"
#include "duckdb/parser/qualified_name.hpp"
#include "duckdb/parser/query_node/recursive_cte_node.hpp"
#include "duckdb/parser/query_node/select_node.hpp"
#include "duckdb/parser/tableref/expressionlistref.hpp"
#include "duckdb/parser/tableref/joinref.hpp"
#include "duckdb/parser/tableref/pivotref.hpp"
#include "duckdb/parser/tableref/showref.hpp"
#include "duckdb/parser/tableref/subqueryref.hpp"
#include "duckdb/parser/tableref/table_function_ref.hpp"
#include "duckdb/planner/binder.hpp"

#include <cctype>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <type_traits>
#include <unordered_set>

namespace duckdb {
namespace anofox {

namespace {

// --- Session state -----------------------------------------------------------

template <class ENTRY>
auto FillSearchCatalog(ENTRY &entry, ClientContext &context, int)
    -> decltype(entry.SetCatalog(entry.GetCatalog()), void()) {
	if (entry.GetCatalog().empty()) {
		entry.SetCatalog(DatabaseManager::GetDefaultDatabase(context));
	}
}
template <class ENTRY>
auto FillSearchCatalog(ENTRY &entry, ClientContext &context, long) -> decltype(entry.catalog.empty(), void()) {
	if (entry.catalog.empty()) {
		entry.catalog = DatabaseManager::GetDefaultDatabase(context);
	}
}
template <class ENTRY>
auto SearchSchemaEmpty(const ENTRY &entry, int) -> decltype(entry.GetSchema().empty()) {
	return entry.GetSchema().empty();
}
template <class ENTRY>
auto SearchSchemaEmpty(const ENTRY &entry, long) -> decltype(entry.schema.empty()) {
	return entry.schema.empty();
}

void CopySearchPath(ClientContext &outer, ClientContext &inner) {
	const auto &set_paths = ClientData::Get(outer).catalog_search_path->GetSetPaths();
	if (set_paths.empty()) {
		return;
	}
	vector<CatalogSearchEntry> entries(set_paths.begin(), set_paths.end());
	for (auto &entry : entries) {
		FillSearchCatalog(entry, outer, 0);
		if (SearchSchemaEmpty(entry, 0)) {
			// Set() treats this as an internal error, which would invalidate the database.
			throw InvalidInputException(
			    "anofox_decide: cannot read sources with a search_path entry that names no schema (%s). Fix: SET "
			    "search_path to fully qualified schemas, e.g. 'my_db.main'",
			    entry.ToString());
		}
	}
	ClientData::Get(inner).catalog_search_path->Set(std::move(entries), CatalogSetPathType::SET_DIRECTLY);
}

//! Writes the effective values straight into the inner session's settings: a SQL SET would be
//! refused under lock_configuration, and allow_remote must not silently fall back to the global value.
void CopySettings(ClientContext &outer, ClientContext &inner) {
	for (const auto &kv : DBConfig::GetConfig(outer).user_settings.GetExtensionSettings()) {
		const string name = duckdb_compat::Str(kv.first);
		const string lower = StringUtil::Lower(name);
		if (lower != "timezone" && !StringUtil::StartsWith(lower, "anofox_decide_")) {
			continue;
		}
		if (!kv.second.setting_index.IsValid()) {
			throw InvalidInputException("anofox_decide: setting '%s' cannot be carried over to the read session", name);
		}
		Value value;
		if (!duckdb_compat::TryGetContextSetting(outer, name, value)) {
			if (kv.second.default_value.IsNull()) {
				continue; // never set and without a default: unset on both sides
			}
			throw InvalidInputException("anofox_decide: setting '%s' cannot be read from the calling session", name);
		}
		inner.config.user_settings.SetUserSetting(kv.second.setting_index.GetIndex(), std::move(value));
	}
}

// --- Execution ---------------------------------------------------------------

void ForwardInterrupt(Connection &conn, ClientContext &outer) {
	if (DecideInterrupted(outer)) {
		conn.Interrupt();
		throw InterruptException();
	}
}

void WaitForTasks() {
	std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

//! Watches the calling context while a secondary query runs on the calling thread, so an interrupt
//! reaches DuckDB even during a long single ExecuteTask() call (such as a large cross product).
class InterruptForwarder {
public:
	InterruptForwarder(ClientContext &outer_p, Connection &inner_p) : outer(outer_p), inner(inner_p) {
		worker = std::thread([this]() {
			std::unique_lock<std::mutex> lk(mu);
			while (!stop) {
				if (DecideInterrupted(outer)) {
					inner.Interrupt();
					return;
				}
				cv.wait_for(lk, std::chrono::milliseconds(10), [this]() { return stop; });
			}
		});
	}
	~InterruptForwarder() {
		{
			std::lock_guard<std::mutex> lk(mu);
			stop = true;
		}
		cv.notify_one();
		if (worker.joinable()) {
			worker.join();
		}
	}

private:
	ClientContext &outer;
	Connection &inner;
	std::mutex mu;
	std::condition_variable cv;
	bool stop = false;
	std::thread worker;
};

//! DuckDB 2.0: one QueryResult handle drives the query and then holds its rows.
template <class CONN>
auto ExecuteInterruptible(CONN &conn, const string &sql, ClientContext &outer, idx_t &row_count, int)
    -> decltype(conn.Submit(sql)->Materialize(), unique_ptr<QueryResult>()) {
	auto res = conn.Submit(sql);
	if (res->HasError()) {
		return res;
	}
	res->Materialize();
	while (true) {
		ForwardInterrupt(conn, outer);
		const auto state = res->ExecuteTask();
		ForwardInterrupt(conn, outer);
		if (res->HasError() || IsTerminal(state)) {
			break;
		}
		using STATE = std::decay_t<decltype(state)>;
		if (state == STATE::BLOCKED || state == STATE::NO_TASKS_AVAILABLE || state == STATE::READY) {
			WaitForTasks();
		}
	}
	if (!res->HasError()) {
		row_count = res->RowCount();
	}
	return res;
}

//! DuckDB 1.5: a PendingQueryResult is driven to completion and exchanged for the rows. RowCount
//! exists only on the materialized subclass, so it has to be read here.
template <class CONN>
auto ExecuteInterruptible(CONN &conn, const string &sql, ClientContext &outer, idx_t &row_count, long)
    -> decltype(conn.PendingQuery(sql)->Execute(), unique_ptr<QueryResult>()) {
	using MATERIALIZED = typename decltype(conn.Query(sql))::element_type;
	auto pending = conn.PendingQuery(sql);
	using PENDING = std::decay_t<decltype(*pending)>;
	while (!pending->HasError()) {
		ForwardInterrupt(conn, outer);
		const auto state = pending->ExecuteTask();
		ForwardInterrupt(conn, outer);
		if (PENDING::IsResultReady(state)) {
			break;
		}
		using STATE = std::decay_t<decltype(state)>;
		if (state == STATE::BLOCKED || state == STATE::NO_TASKS_AVAILABLE) {
			WaitForTasks();
		}
	}
	if (pending->HasError()) {
		return make_uniq<MATERIALIZED>(pending->GetErrorObject());
	}
	auto res = pending->Execute();
	if (!res->HasError()) {
		row_count = res->template Cast<MATERIALIZED>().RowCount();
	}
	return res;
}

//! Ends the transaction on every path out of a query, so that no scan snapshot is held while models
//! run and a failed query cannot poison the next one.
class ReadOnlyTransaction {
public:
	explicit ReadOnlyTransaction(Connection &conn_p) : conn(conn_p) {
		auto res = conn.Query("BEGIN TRANSACTION READ ONLY");
		if (res->HasError()) {
			res->ThrowError();
		}
		open = true;
	}
	~ReadOnlyTransaction() {
		if (open) {
			try {
				conn.Query("ROLLBACK");
			} catch (...) { // NOLINT: nothing to report from a destructor
			}
		}
	}
	void Commit() {
		open = false;
		auto res = conn.Query("COMMIT");
		if (res->HasError()) {
			res->ThrowError();
		}
	}

private:
	Connection &conn;
	bool open = false;
};

// --- Catalog lookup ----------------------------------------------------------

template <class FN>
void InTransaction(ClientContext &context, FN &&fn) {
	if (context.transaction.HasActiveTransaction()) {
		fn();
	} else {
		context.RunFunctionInTransaction(fn);
	}
}

template <class LOOKUP, class QNAME, class ID>
auto GetTableEntry(ClientContext &context, const ID &catalog, const ID &schema, const ID &name, int)
    -> decltype(Catalog::GetEntry(context, LOOKUP(CatalogType::TABLE_ENTRY, QNAME(catalog, schema, name)),
                                  OnEntryNotFound::RETURN_NULL)) {
	return Catalog::GetEntry(context, LOOKUP(CatalogType::TABLE_ENTRY, QNAME(catalog, schema, name)),
	                         OnEntryNotFound::RETURN_NULL);
}
template <class LOOKUP, class QNAME, class ID>
optional_ptr<CatalogEntry> GetTableEntry(ClientContext &context, const ID &catalog, const ID &schema, const ID &name,
                                         long) {
	return Catalog::GetEntry(context, catalog, schema, LOOKUP(CatalogType::TABLE_ENTRY, name),
	                         OnEntryNotFound::RETURN_NULL);
}

//! The entry a table reference binds to, or null. Needs an active transaction. Same steps as the
//! binder: `a.b` may be schema.table or catalog.table, and an unqualified name walks the search path,
//! which starts with TEMP.
optional_ptr<CatalogEntry> LookupTableEntry(ClientContext &context, const TableNameParts &parts) {
	using ID = duckdb_compat::IdentifierType;
	ID catalog(parts.catalog);
	ID schema(parts.schema);
	const ID name(parts.name);
	Binder::BindSchemaOrCatalog(context, catalog, schema);
	return GetTableEntry<EntryLookupInfo, QualifiedName, ID>(context, catalog, schema, name, 0);
}

//! Parts of a relation name, right-aligned: [name], [schema, name] or [catalog, schema, name].
TableNameParts ToTableName(const vector<string> &parts) {
	TableNameParts out;
	out.name = parts.back();
	out.schema = parts.size() >= 2 ? parts[parts.size() - 2] : string();
	out.catalog = parts.size() == 3 ? parts[0] : string();
	return out;
}

bool IsTempEntry(CatalogEntry &entry) {
	return StringUtil::CIEquals(duckdb_compat::Str(entry.ParentCatalog().GetName()), TEMP_CATALOG);
}

template <class SCHEMA>
auto SchemaPath(const SCHEMA &schema, int) -> decltype(duckdb_compat::Strs(schema.GetSchemaPath())) {
	return duckdb_compat::Strs(schema.GetSchemaPath());
}
template <class SCHEMA>
vector<string> SchemaPath(const SCHEMA &schema, long) {
	return {duckdb_compat::Str(schema.name)};
}

string Quote(const string &s, const string &quote) {
	return quote + StringUtil::Replace(s, quote, quote + quote) + quote;
}

string JoinQuoted(const vector<string> &parts) {
	string out;
	for (const auto &part : parts) {
		if (!out.empty()) {
			out += ".";
		}
		out += Quote(part, "\"");
	}
	return out;
}

string QualifiedEntrySql(CatalogEntry &entry) {
	vector<string> parts {duckdb_compat::Str(entry.ParentCatalog().GetName())};
	for (auto &schema : SchemaPath(entry.ParentSchema(), 0)) {
		parts.push_back(schema);
	}
	parts.push_back(duckdb_compat::Str(entry.name));
	return JoinQuoted(parts);
}

[[noreturn]] void ThrowTempSource(const string &fn_name, const string &name) {
	throw InvalidInputException(
	    DecideMsg(fn_name, "TEMP table '" + name + "' is not visible to the separate read-only scan connection",
	              "COMMIT or materialize into a non-TEMP table first"));
}

// --- TEMP references inside a SELECT ------------------------------------------

//! Finds the first table reference of a statement that means a TEMP table or view. Follows CTE scoping,
//! because a CTE may carry the name of a TEMP table without reading it.
class TempReferenceFinder {
public:
	explicit TempReferenceFinder(ClientContext &context_p) : context(context_p) {
	}

	string Find(SelectStatement &stmt) {
		VisitNode(stmt.node.get(), {});
		return found;
	}

private:
	using CteNames = std::unordered_set<string>;

	void VisitNode(QueryNode *node, CteNames ctes) {
		if (!node || !found.empty()) {
			return;
		}
		for (auto &cte : node->cte_map.map) {
			if (!cte.second) {
				continue;
			}
			const string name = StringUtil::Lower(IdToStr(cte.first));
			auto *body = GetCteNodeMut(*cte.second);
			CteNames visible = ctes;
			if (body && body->type == QueryNodeType::RECURSIVE_CTE_NODE) {
				visible.insert(name);
			}
			VisitNode(body, std::move(visible));
			ctes.insert(name);
		}
		switch (node->type) {
		case QueryNodeType::SELECT_NODE: {
			auto &select = node->Cast<SelectNode>();
			VisitRef(select.from_table.get(), ctes);
			VisitExprs(select.select_list, ctes);
			VisitExpr(select.where_clause.get(), ctes);
			VisitExprs(select.groups.group_expressions, ctes);
			VisitExpr(select.having.get(), ctes);
			VisitExpr(select.qualify.get(), ctes);
			break;
		}
		case QueryNodeType::SET_OPERATION_NODE:
			ForEachSetOpChildMut(node->Cast<SetOperationNode>(), [&](QueryNode *child) { VisitNode(child, ctes); });
			break;
		case QueryNodeType::RECURSIVE_CTE_NODE: {
			auto &recursive = node->Cast<RecursiveCTENode>();
			VisitNode(recursive.left.get(), ctes);
			VisitNode(recursive.right.get(), ctes);
			break;
		}
		default:
			break;
		}
		ParsedExpressionIterator::EnumerateQueryNodeModifiers(
		    *node, [&](unique_ptr<ParsedExpression> &expr) { VisitExpr(expr.get(), ctes); });
	}

	void VisitRef(TableRef *ref, const CteNames &ctes) {
		if (!ref || !found.empty()) {
			return;
		}
		switch (ref->type) {
		case TableReferenceType::BASE_TABLE:
			VisitTable(ref->Cast<BaseTableRef>(), ctes);
			break;
		case TableReferenceType::SUBQUERY:
			VisitStatement(ref->Cast<SubqueryRef>().subquery.get(), ctes);
			break;
		case TableReferenceType::JOIN: {
			auto &join = ref->Cast<JoinRef>();
			VisitRef(join.left.get(), ctes);
			VisitRef(join.right.get(), ctes);
			VisitExpr(join.condition.get(), ctes);
			break;
		}
		case TableReferenceType::TABLE_FUNCTION: {
			auto &fn = ref->Cast<TableFunctionRef>();
			VisitExpr(fn.function.get(), ctes);
			VisitStatement(fn.subquery.get(), ctes);
			break;
		}
		case TableReferenceType::PIVOT: {
			auto &pivot = ref->Cast<PivotRef>();
			VisitRef(pivot.source.get(), ctes);
			VisitExprs(pivot.aggregates, ctes);
			for (auto &column : pivot.pivots) {
				VisitNode(column.subquery.get(), ctes);
			}
			break;
		}
		case TableReferenceType::EXPRESSION_LIST:
			for (auto &row : ref->Cast<ExpressionListRef>().values) {
				VisitExprs(row, ctes);
			}
			break;
		case TableReferenceType::SHOW_REF:
			VisitNode(ref->Cast<ShowRef>().query.get(), ctes);
			break;
		default:
			break;
		}
	}

	void VisitStatement(SelectStatement *stmt, const CteNames &ctes) {
		if (stmt) {
			VisitNode(stmt->node.get(), ctes);
		}
	}

	void VisitExprs(vector<unique_ptr<ParsedExpression>> &exprs, const CteNames &ctes) {
		for (auto &expr : exprs) {
			VisitExpr(expr.get(), ctes);
		}
	}

	void VisitExpr(ParsedExpression *expr, const CteNames &ctes) {
		if (!expr || !found.empty()) {
			return;
		}
		if (expr->GetExpressionType() == ExpressionType::SUBQUERY) {
			VisitStatement(GetSubqueryStmtMut(expr->Cast<SubqueryExpression>()), ctes);
		}
		ParsedExpressionIterator::EnumerateChildren(*expr,
		                                            [&](ParsedExpression &child) { VisitExpr(&child, ctes); });
	}

	void VisitTable(const BaseTableRef &table, const CteNames &ctes) {
		const auto parts = GetBaseTableParts(table);
		if (parts.catalog.empty() && parts.schema.empty() && ctes.count(StringUtil::Lower(parts.name)) > 0) {
			return;
		}
		try {
			auto entry = LookupTableEntry(context, parts);
			if (entry && IsTempEntry(*entry)) {
				found = GetBaseTableFull(table);
			}
		} catch (const std::exception &) { // NOLINT
			// Ambiguous or unresolvable: binding the statement reports it with its position.
		}
	}

	ClientContext &context;
	string found;
};

bool FileReaderFor(const string &path, string &reader_fn) {
	const string lower = StringUtil::Lower(path);
	if (StringUtil::EndsWith(lower, ".csv")) {
		reader_fn = "read_csv";
	} else if (StringUtil::EndsWith(lower, ".parquet")) {
		reader_fn = "read_parquet";
	} else if (StringUtil::EndsWith(lower, ".json") || StringUtil::EndsWith(lower, ".jsonl") ||
	           StringUtil::EndsWith(lower, ".ndjson")) {
		reader_fn = "read_json";
	} else {
		return false;
	}
	return true;
}

//! Binds the scan of `src` once and records its columns.
void BindSource(ClientContext &context, DecideResolvedSource &src, const string &error_prefix, const string &fn_name,
                const string &role, const string &fix) {
	string bind_error;
	if (!VerifyDecideSqlBind(context, DecideSourceScanSql(src.source_sql), bind_error, &src.col_names,
	                         &src.col_types)) {
		throw InvalidInputException(DecideMsg(fn_name, error_prefix + bind_error, fix));
	}
	if (src.col_names.empty()) {
		throw InvalidInputException(DecideMsg(fn_name, role + " returned zero columns"));
	}
}

DecideResolvedSource ResolveRelationName(ClientContext &context, const string &raw, const vector<string> &parts,
                                         const string &fn_name, const string &role, const string &fix) {
	DecideResolvedSource src;
	src.is_relation_name = true;
	const string invalid = "invalid " + role + " '" + raw + "': ";
	optional_ptr<CatalogEntry> entry;
	try {
		entry = LookupTableEntry(context, ToTableName(parts));
	} catch (const std::exception &ex) {
		throw InvalidInputException(DecideMsg(fn_name, invalid + DecideCleanExceptionMessage(ex), fix));
	}
	if (entry && IsTempEntry(*entry)) {
		ThrowTempSource(fn_name, raw);
	}
	// Without an entry the name may still bind through a replacement scan ("data.csv").
	src.from_sql = entry ? QualifiedEntrySql(*entry) : JoinQuoted(parts);
	src.source_sql = "SELECT * FROM " + src.from_sql;
	BindSource(context, src, invalid, fn_name, role, fix);
	if (entry) {
		try {
			src.has_rel = DecideDescribeCatalogEntry(context, *entry, src.rel);
		} catch (const std::exception &) { // NOLINT
			// The source itself binds; only its comments and keys are unavailable.
			src.has_rel = false;
		}
	}
	return src;
}

DecideResolvedSource ResolveSelect(ClientContext &context, const string &raw, const string &fn_name,
                                   const string &role, const string &fix) {
	const string invalid = "invalid " + role + ": must be a relation name or a single read-only SELECT statement: ";
	vector<unique_ptr<SQLStatement>> stmts;
	try {
		stmts = duckdb_compat::ParseStatements(context, raw);
	} catch (const std::exception &ex) {
		throw InvalidInputException(DecideMsg(fn_name, invalid + DecideCleanExceptionMessage(ex), fix));
	}
	if (stmts.size() != 1 || stmts[0]->type != StatementType::SELECT_STATEMENT) {
		throw InvalidInputException(DecideMsg(fn_name, invalid + "Expected a single SELECT statement", fix));
	}
	auto &stmt = stmts[0]->Cast<SelectStatement>();
	DecideRejectTempReferences(context, stmt, fn_name);

	DecideResolvedSource src;
	// Rendered from the AST: the raw text may end in a semicolon or a line comment, either of which
	// would swallow whatever is appended to it.
	src.source_sql = stmt.ToString();
	src.from_sql = "(" + src.source_sql + ")";
	BindSource(context, src, invalid, fn_name, role, fix);
	return src;
}

} // namespace

DecideReadSession::DecideReadSession(ClientContext &outer_context) : outer(outer_context) {
	if (!outer.db) {
		throw InvalidInputException("anofox_decide: no database instance available");
	}
	conn = make_uniq<Connection>(*outer.db);
	CopySearchPath(outer, *conn->context);
	CopySettings(outer, *conn->context);
}

unique_ptr<QueryResult> DecideReadSession::Query(const string &sql, idx_t *row_count_out) {
	ForwardInterrupt(*conn, outer);
	idx_t row_count = 0;
	ReadOnlyTransaction transaction(*conn);
	unique_ptr<QueryResult> res;
	{
		InterruptForwarder forwarder(outer, *conn);
		res = ExecuteInterruptible(*conn, sql, outer, row_count, 0);
	}
	ForwardInterrupt(*conn, outer);
	if (!res->HasError()) {
		transaction.Commit();
	}
	if (row_count_out) {
		*row_count_out = row_count;
	}
	return res;
}

unique_ptr<QueryResult> DecideReadSession::QueryValidated(const string &sql, const vector<string> &expected_names,
                                                          const vector<LogicalType> &expected_types,
                                                          const string &fn_name, idx_t *row_count_out,
                                                          const string &role) {
	auto res = Query(sql, row_count_out);
	if (res->HasError()) {
		const string &error = res->GetError();
		const bool missing = error.find("does not exist") != string::npos || error.find("Catalog Error") != string::npos;
		throw InvalidInputException(DecideMsg(
		    fn_name, "failed to read " + role + ": " + error,
		    missing ? "TEMP tables and uncommitted transaction tables are not visible to a separate read-only scan "
		              "connection; COMMIT or materialize into a non-TEMP table first"
		            : ""));
	}
	const auto names = duckdb_compat::ResultNames(*res);
	const auto &types = duckdb_compat::ResultTypes(*res);
	auto describe = [](const string &name, const LogicalType &type) {
		return "'" + name + "' " + type.ToString();
	};
	string mismatch;
	if (names.size() != expected_names.size()) {
		mismatch = "expected " + std::to_string(expected_names.size()) + " columns, got " + std::to_string(names.size());
	}
	for (idx_t i = 0; i < names.size() && mismatch.empty(); i++) {
		if (!StringUtil::CIEquals(names[i], expected_names[i]) || types[i] != expected_types[i]) {
			mismatch = "column " + std::to_string(i + 1) + " was " + describe(expected_names[i], expected_types[i]) +
			           ", now " + describe(names[i], types[i]);
		}
	}
	if (!mismatch.empty()) {
		throw InvalidInputException(DecideMsg(
		    fn_name, "schema mismatch: " + role + " has other columns than when the query was planned (" + mismatch + ")",
		    "COMMIT pending schema changes and run the query again"));
	}
	return res;
}

string DecideSourceScanSql(const string &source_sql, optional_idx limit) {
	string sql = "SELECT * FROM (" + source_sql + ") AS _decide_src";
	// DuckDB rejects a LIMIT above 2^62; no source has that many rows.
	if (limit.IsValid() && limit.GetIndex() <= (idx_t(1) << 62)) {
		sql += " LIMIT " + std::to_string(limit.GetIndex());
	}
	return sql;
}

bool ParseDecideRelationParts(const string &raw, vector<string> &parts_out) {
	parts_out.clear();
	string s = raw;
	DecideTrim(s);
	auto skip_space = [&](size_t &i) {
		while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) {
			i++;
		}
	};
	size_t i = 0;
	while (true) {
		string part;
		if (i < s.size() && s[i] == '"') {
			bool closed = false;
			for (i++; i < s.size() && !closed; i++) {
				if (s[i] != '"') {
					part.push_back(s[i]);
				} else if (i + 1 < s.size() && s[i + 1] == '"') {
					part.push_back('"');
					i++;
				} else {
					closed = true;
				}
			}
			if (!closed) {
				return false;
			}
			skip_space(i);
		} else {
			for (; i < s.size() && s[i] != '.'; i++) {
				const auto c = static_cast<unsigned char>(s[i]);
				if (std::isspace(c) || c == ';' || c == '(' || c == ')' || c == '\'' || c == ',' || c == '"') {
					return false;
				}
				part.push_back(s[i]);
			}
		}
		if (part.empty()) {
			return false;
		}
		parts_out.push_back(std::move(part));
		if (i == s.size()) {
			return parts_out.size() <= 3;
		}
		if (s[i] != '.') {
			return false;
		}
		i++;
		skip_space(i);
	}
}

bool LookupDecideCatalogRelation(ClientContext &context, const string &catalog, const string &schema,
                                 const string &name, DecideSqlRelation &rel_out) {
	bool found = false;
	InTransaction(context, [&]() {
		TableNameParts parts;
		parts.catalog = catalog;
		parts.schema = schema;
		parts.name = name;
		auto entry = LookupTableEntry(context, parts);
		found = entry && DecideDescribeCatalogEntry(context, *entry, rel_out);
	});
	return found;
}

bool LookupDecideCatalogRelation(ClientContext &context, const vector<string> &name_parts,
                                 DecideSqlRelation &rel_out) {
	const auto name = ToTableName(name_parts);
	return LookupDecideCatalogRelation(context, name.catalog, name.schema, name.name, rel_out);
}

void DecideRejectTempReferences(ClientContext &context, SelectStatement &stmt, const string &fn_name) {
	string temp_name;
	InTransaction(context, [&]() { temp_name = TempReferenceFinder(context).Find(stmt); });
	if (!temp_name.empty()) {
		ThrowTempSource(fn_name, temp_name);
	}
}

DecideResolvedSource ResolveDecideSource(ClientContext &context, const string &raw_source, const string &fn_name,
                                         const string &role, bool allow_file_paths) {
	string raw = raw_source;
	DecideTrim(raw);
	const string fix = allow_file_paths ? "pass an existing file path (.csv/.parquet/.json/.jsonl), table/view name, or "
	                                      "a single SELECT query"
	                                    : "pass an existing table/view name or a single SELECT query";
	if (raw.empty()) {
		throw InvalidInputException(DecideMsg(fn_name, role + " cannot be empty", fix));
	}

	DecideResolvedSource src;
	InTransaction(context, [&]() {
		string reader_fn;
		vector<string> parts;
		if (allow_file_paths && FileReaderFor(raw, reader_fn)) {
			src.from_sql = reader_fn + "(" + Quote(raw, "'") + ")";
			src.source_sql = "SELECT * FROM " + src.from_sql;
			BindSource(context, src, "invalid " + role + " '" + raw + "': ", fn_name, role, fix);
		} else if (ParseDecideRelationParts(raw, parts)) {
			src = ResolveRelationName(context, raw, parts, fn_name, role, fix);
		} else {
			src = ResolveSelect(context, raw, fn_name, role, fix);
		}
	});
	return src;
}

} // namespace anofox
} // namespace duckdb
