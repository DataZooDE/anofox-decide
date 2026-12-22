#include "decide_sql_compose.hpp"

#include "decide_peg_dialect.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/parser/expression/columnref_expression.hpp"
#include "duckdb/parser/expression/comparison_expression.hpp"
#include "duckdb/parser/expression/conjunction_expression.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/expression/function_expression.hpp"
#include "duckdb/parser/expression/star_expression.hpp"
#include "duckdb/parser/expression/subquery_expression.hpp"
#include "duckdb/parser/parsed_expression_iterator.hpp"
#include "duckdb/parser/query_node/select_node.hpp"
#include "duckdb/parser/result_modifier.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb/parser/tableref/basetableref.hpp"
#include "duckdb/parser/tableref/joinref.hpp"
#include "duckdb/parser/tableref/subqueryref.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb_compat.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <queue>
#include <sstream>
#include <unordered_set>

namespace duckdb {
namespace anofox {

namespace {

constexpr const char *SENTINEL_OPT_WHERE = "__anofox_opt_where";
constexpr const char *SENTINEL_OPT_AND = "__anofox_opt_and";
constexpr const char *SENTINEL_SLOT_WILDCARD = "__anofox_slot_wildcard";
constexpr idx_t MAX_COMPOSE_PARTS = 16;

// --- Shape-based SFINAE helpers for DuckDB 1.5.6 vs 2.0.1 AST compatibility ---

template <class ID>
auto IdToStrImpl(const ID &id, int) -> decltype(id.GetIdentifierName()) {
	return id.GetIdentifierName();
}
inline const string &IdToStrImpl(const string &id, long) {
	return id;
}
template <class ID>
string IdToStr(const ID &id) {
	return IdToStrImpl(id, 0);
}

template <class FN>
auto GetFnNameImpl(const FN &fn, int) -> decltype(fn.FunctionName().GetIdentifierName()) {
	return fn.FunctionName().GetIdentifierName();
}
template <class FN>
auto GetFnNameImpl(const FN &fn, long) -> decltype(fn.function_name) {
	return fn.function_name;
}
string GetFnName(const FunctionExpression &fn) {
	return GetFnNameImpl(fn, 0);
}

template <class FN>
auto GetFnChildrenImpl(const FN &fn, int) -> decltype(fn.Children()) {
	return fn.Children();
}
template <class FN>
auto GetFnChildrenImpl(const FN &fn, long) -> decltype((fn.children)) {
	return fn.children;
}
auto GetFnChildren(const FunctionExpression &fn) -> decltype(GetFnChildrenImpl(fn, 0)) {
	return GetFnChildrenImpl(fn, 0);
}

inline const ParsedExpression *ExprPtrOf(const ParsedExpression &e) {
	return &e;
}
inline const ParsedExpression *ExprPtrOf(const unique_ptr<ParsedExpression> &e) {
	return e.get();
}

vector<const ParsedExpression *> GetFnChildPtrs(const FunctionExpression &fn) {
	vector<const ParsedExpression *> out;
	for (const auto &c : GetFnChildren(fn)) {
		out.push_back(ExprPtrOf(c));
	}
	return out;
}

template <class CE>
auto ExtractConstStrImpl(const CE &ce, int) -> decltype(ce.GetLiteral().IsNull(), string()) {
	const auto &lit = ce.GetLiteral();
	return lit.IsNull() ? string() : lit.ToValue().ToString();
}
template <class CE>
auto ExtractConstStrImpl(const CE &ce, long) -> decltype(ce.value.IsNull(), string()) {
	return ce.value.IsNull() ? string() : ce.value.ToString();
}
string ExtractConstStr(const ConstantExpression &ce) {
	return ExtractConstStrImpl(ce, 0);
}

template <class EXPR>
auto GetExprAliasImpl(const EXPR &e, int) -> decltype(IdToStr(e.GetAlias())) {
	return IdToStr(e.GetAlias());
}
template <class EXPR>
auto GetExprAliasImpl(const EXPR &e, long) -> decltype(string(e.alias)) {
	return e.alias;
}
string GetExprAlias(const ParsedExpression &e) {
	return GetExprAliasImpl(e, 0);
}

template <class CR>
auto GetColumnNamesImpl(const CR &cr, int) -> decltype(cr.ColumnNames()) {
	return cr.ColumnNames();
}
template <class CR>
auto GetColumnNamesImpl(const CR &cr, long) -> decltype((cr.column_names)) {
	return cr.column_names;
}
vector<string> GetColumnNameStrings(const ColumnRefExpression &cr) {
	vector<string> out;
	for (const auto &c : GetColumnNamesImpl(cr, 0)) {
		out.push_back(IdToStr(c));
	}
	return out;
}

template <class CR>
auto SetColumnNamesImpl(CR &cr, const vector<string> &names, int) -> decltype(cr.ColumnNamesMutable(), void()) {
	auto &mut = cr.ColumnNamesMutable();
	mut.clear();
	for (const auto &n : names) {
		mut.emplace_back(n);
	}
}
template <class CR>
auto SetColumnNamesImpl(CR &cr, const vector<string> &names, long) -> decltype(cr.column_names, void()) {
	cr.column_names = names;
}
void SetColumnNameStrings(ColumnRefExpression &cr, const vector<string> &names) {
	SetColumnNamesImpl(cr, names, 0);
}

template <class SE>
auto GetStarRelationImpl(const SE &se, int) -> decltype(IdToStr(se.RelationName())) {
	return IdToStr(se.RelationName());
}
template <class SE>
auto GetStarRelationImpl(const SE &se, long) -> decltype(string(se.relation_name)) {
	return se.relation_name;
}
string GetStarRelationName(const StarExpression &se) {
	return GetStarRelationImpl(se, 0);
}

template <class BT>
auto GetBaseTableNameImpl(const BT &bt, int) -> decltype(bt.Table().GetIdentifierName()) {
	return bt.Table().GetIdentifierName();
}
template <class BT>
auto GetBaseTableNameImpl(const BT &bt, long) -> decltype(bt.table_name) {
	return bt.table_name;
}
string GetBaseTableName(const BaseTableRef &bt) {
	return GetBaseTableNameImpl(bt, 0);
}

template <class BT>
auto GetBaseTableFullImpl(const BT &bt, int) -> decltype(bt.GetQualifiedName().Name(), string()) {
	const auto &qn = bt.GetQualifiedName();
	string full;
	if (!qn.Catalog().empty()) {
		full += qn.Catalog().GetIdentifierName() + ".";
	}
	if (!qn.Schema().empty()) {
		full += qn.Schema().GetIdentifierName() + ".";
	}
	full += qn.Name().GetIdentifierName();
	return full;
}
template <class BT>
auto GetBaseTableFullImpl(const BT &bt, long) -> decltype(bt.table_name) {
	string full;
	if (!bt.catalog_name.empty()) {
		full += bt.catalog_name + ".";
	}
	if (!bt.schema_name.empty()) {
		full += bt.schema_name + ".";
	}
	full += bt.table_name;
	return full;
}
string GetBaseTableFull(const BaseTableRef &bt) {
	return GetBaseTableFullImpl(bt, 0);
}

template <class CONJ>
auto GetConjChildrenMutImpl(CONJ &c, int) -> decltype(c.ChildrenMutable()) {
	return c.ChildrenMutable();
}
template <class CONJ>
auto GetConjChildrenMutImpl(CONJ &c, long) -> decltype((c.children)) {
	return c.children;
}
auto GetConjChildrenMut(ConjunctionExpression &c) -> decltype(GetConjChildrenMutImpl(c, 0)) {
	return GetConjChildrenMutImpl(c, 0);
}

template <class EXPR>
auto GetExprClassImpl(const EXPR &e, int) -> decltype(e.GetExpressionClass()) {
	return e.GetExpressionClass();
}
template <class EXPR>
auto GetExprClassImpl(const EXPR &e, long) -> decltype(e.expression_class) {
	return e.expression_class;
}
ExpressionClass GetExprClass(const ParsedExpression &e) {
	return GetExprClassImpl(e, 0);
}

template <class EXPR>
auto GetExprTypeImpl(const EXPR &e, int) -> decltype(e.GetExpressionType()) {
	return e.GetExpressionType();
}
template <class EXPR>
auto GetExprTypeImpl(const EXPR &e, long) -> decltype(e.type) {
	return e.type;
}
ExpressionType GetExprType(const ParsedExpression &e) {
	return GetExprTypeImpl(e, 0);
}

template <class P = Parser>
auto ParseBuiltinSqlImpl(const string &sql, int) -> decltype(P::GetBuiltinParser(), vector<unique_ptr<SQLStatement>>()) {
	auto parser = P::GetBuiltinParser();
	parser.ParseQuery(sql);
	return std::move(parser.statements);
}
template <class P = Parser>
vector<unique_ptr<SQLStatement>> ParseBuiltinSqlImpl(const string &sql, long) {
	P parser;
	parser.ParseQuery(sql);
	return std::move(parser.statements);
}
vector<unique_ptr<SQLStatement>> ParseBuiltinSql(const string &sql) {
	return ParseBuiltinSqlImpl(sql, 0);
}

// --- Identifier & Column Classification Helpers (aligned with decide_sql_catalog.cpp) ---

string QuoteIdent(const string &ident) {
	return "\"" + StringUtil::Replace(ident, "\"", "\"\"") + "\"";
}

string CategorizeType(const LogicalType &type) {
	if (type.id() == LogicalTypeId::BOOLEAN) {
		return "boolean";
	}
	if (type.IsNumeric()) {
		return "numeric";
	}
	if (type.IsTemporal()) {
		return "temporal";
	}
	if (type.id() == LogicalTypeId::VARCHAR || type.id() == LogicalTypeId::CHAR ||
	    type.id() == LogicalTypeId::ENUM) {
		return "string";
	}
	return "other";
}

bool IsIdLikeColumn(const string &col_name) {
	const string lower = StringUtil::Lower(col_name);
	if (lower == "id" || lower == "uuid" || lower == "guid" || StringUtil::EndsWith(lower, "_id")) {
		return true;
	}
	if (col_name.size() >= 3 && (StringUtil::EndsWith(col_name, "ID") || StringUtil::EndsWith(col_name, "Id"))) {
		unsigned char prev = static_cast<unsigned char>(col_name[col_name.size() - 3]);
		if (std::islower(prev) || std::isdigit(prev) || prev == '_') {
			return true;
		}
	}
	return false;
}

vector<string> SplitIdentTokens(const string &ident) {
	vector<string> toks;
	string cur;
	auto flush = [&]() {
		if (!cur.empty()) {
			toks.push_back(std::move(cur));
			cur.clear();
		}
	};
	for (size_t i = 0; i < ident.size(); ++i) {
		unsigned char uc = static_cast<unsigned char>(ident[i]);
		if (ident[i] == '_' || ident[i] == '-' || ident[i] == ' ') {
			flush();
			continue;
		}
		if (i > 0 && std::isupper(uc)) {
			unsigned char prev = static_cast<unsigned char>(ident[i - 1]);
			bool prev_lower = std::islower(prev) != 0;
			bool next_lower = (i + 1 < ident.size() && std::islower(static_cast<unsigned char>(ident[i + 1])) != 0);
			if (prev_lower || (std::isupper(prev) && next_lower)) {
				flush();
			}
		}
		cur.push_back(static_cast<char>(std::tolower(uc)));
	}
	flush();
	return toks;
}

bool IsIntegerTypeName(const string &type_name) {
	const string upper = StringUtil::Upper(type_name);
	return upper == "TINYINT" || upper == "SMALLINT" || upper == "INTEGER" || upper == "BIGINT" ||
	       upper == "HUGEINT" || upper == "UTINYINT" || upper == "USMALLINT" || upper == "UINTEGER" ||
	       upper == "UBIGINT" || upper == "UHUGEINT" || upper == "INT" || upper == "INT1" || upper == "INT2" ||
	       upper == "INT4" || upper == "INT8";
}

bool IsForeignKeyCol(const DecideSqlPartMeta &meta, const string &col_name) {
	for (const auto &fk : meta.fk_columns) {
		if (StringUtil::CIEquals(fk, col_name)) {
			return true;
		}
	}
	return false;
}

bool IsCategoricalNumericCol(const DecideSqlPartMeta &meta, const DecideSqlColumn &col) {
	if (col.category != "numeric" || !IsIntegerTypeName(col.type_name)) {
		return false;
	}
	if (col.is_pk || IsForeignKeyCol(meta, col.name) || IsIdLikeColumn(col.name)) {
		return false;
	}
	static const std::unordered_set<string> kCatTokens = {
	    "type", "code", "flag", "status", "category", "zone", "region", "country", "vendor", "location", "tier",
	    "channel", "kind"};
	for (const auto &tok : SplitIdentTokens(col.name)) {
		if (kCatTokens.count(tok)) {
			return true;
		}
	}
	return false;
}

bool IsProseStringCol(const DecideSqlColumn &col) {
	if (col.category != "string") {
		return false;
	}
	const string lower = StringUtil::Lower(col.name);
	static const char *const kProseExact[] = {"text", "description", "body", "message", "notes", "comment", "content",
	                                          "summary"};
	for (const char *w : kProseExact) {
		if (lower == w) {
			return true;
		}
	}
	static const char *const kProseSuffix[] = {"_text",  "_description", "_body",    "_message",
	                                           "_notes", "_comment",     "_content", "_summary"};
	for (const char *suf : kProseSuffix) {
		if (StringUtil::EndsWith(lower, suf)) {
			return true;
		}
	}
	if (col.has_long_values) {
		return true;
	}
	if (!col.sample_values.empty()) {
		size_t total_len = 0;
		for (const auto &sv : col.sample_values) {
			total_len += sv.size();
			if (sv.size() > 64 && sv.find(' ') != string::npos) {
				return true;
			}
		}
		if (total_len / col.sample_values.size() > 40) {
			return true;
		}
	}
	return false;
}

bool IsCategoricalStringCol(const DecideSqlPartMeta &meta, const DecideSqlColumn &col) {
	return col.category == "string" && !col.is_pk && !IsForeignKeyCol(meta, col.name) && !IsIdLikeColumn(col.name) &&
	       !IsProseStringCol(col);
}

const DecideSqlRelation *FindCatalogRelation(const vector<DecideSqlRelation> &relations, const string &table_name) {
	for (const auto &rel : relations) {
		const string sch_tbl = rel.schema.empty() ? rel.name : (rel.schema + "." + rel.name);
		const string full_tbl =
		    (rel.catalog.empty() || rel.schema.empty()) ? rel.name : (rel.catalog + "." + rel.schema + "." + rel.name);
		if (StringUtil::CIEquals(table_name, rel.name) || StringUtil::CIEquals(table_name, rel.display_name) ||
		    StringUtil::CIEquals(table_name, rel.qualified_sql) || StringUtil::CIEquals(table_name, sch_tbl) ||
		    StringUtil::CIEquals(table_name, full_tbl)) {
			return &rel;
		}
	}
	return nullptr;
}

const DecideSqlColumn *FindRelationColumn(const DecideSqlRelation &rel, const string &col_name) {
	for (const auto &c : rel.columns) {
		if (StringUtil::CIEquals(c.name, col_name)) {
			return &c;
		}
	}
	return nullptr;
}

bool HasColumn(const DecideSqlPartMeta &meta, const string &col_name) {
	for (const auto &c : meta.columns) {
		if (StringUtil::CIEquals(c.name, col_name)) {
			return true;
		}
	}
	return false;
}

void CollectBaseTablesFromRef(const TableRef &ref, vector<string> &base_tables,
                              vector<pair<string, string>> &alias_pairs) {
	if (ref.type == TableReferenceType::BASE_TABLE) {
		const auto &bt = ref.Cast<BaseTableRef>();
		string full = GetBaseTableFull(bt);
		string short_name = GetBaseTableName(bt);
		base_tables.push_back(full);
		string ref_alias = IdToStr(ref.alias);
		if (ref_alias.empty()) {
			ref_alias = short_name;
		}
		alias_pairs.emplace_back(ref_alias, full);
	} else if (ref.type == TableReferenceType::JOIN) {
		const auto &jr = ref.Cast<JoinRef>();
		if (jr.left) {
			CollectBaseTablesFromRef(*jr.left, base_tables, alias_pairs);
		}
		if (jr.right) {
			CollectBaseTablesFromRef(*jr.right, base_tables, alias_pairs);
		}
	} else if (ref.type == TableReferenceType::SUBQUERY) {
		const auto &sr = ref.Cast<SubqueryRef>();
		if (sr.subquery && sr.subquery->node && sr.subquery->node->type == QueryNodeType::SELECT_NODE) {
			const auto &sn = sr.subquery->node->Cast<SelectNode>();
			if (sn.from_table) {
				CollectBaseTablesFromRef(*sn.from_table, base_tables, alias_pairs);
			}
		}
	}
}

bool ContainsSubqueryExpr(const ParsedExpression &expr) {
	if (GetExprType(expr) == ExpressionType::SUBQUERY) {
		return true;
	}
	bool found = false;
	ParsedExpressionIterator::EnumerateChildren(expr, [&](const ParsedExpression &child) {
		if (ContainsSubqueryExpr(child)) {
			found = true;
		}
	});
	return found;
}

bool StripOptionalFiltersFromExpr(unique_ptr<ParsedExpression> &expr) {
	if (!expr) {
		return false;
	}
	if (GetExprClass(*expr) == ExpressionClass::FUNCTION) {
		const auto &fn = expr->Cast<FunctionExpression>();
		const string fname = StringUtil::Lower(GetFnName(fn));
		if (fname == SENTINEL_OPT_WHERE || fname == SENTINEL_OPT_AND) {
			expr.reset();
			return true;
		}
	}
	if (GetExprClass(*expr) == ExpressionClass::CONJUNCTION) {
		auto &conj = expr->Cast<ConjunctionExpression>();
		const ExpressionType conj_type = GetExprType(*expr);
		vector<unique_ptr<ParsedExpression>> kept;
		for (auto &ch : GetConjChildrenMut(conj)) {
			unique_ptr<ParsedExpression> copy_ch = ch->Copy();
			StripOptionalFiltersFromExpr(copy_ch);
			if (copy_ch) {
				kept.push_back(std::move(copy_ch));
			}
		}
		if (kept.empty()) {
			expr.reset();
			return true;
		}
		if (kept.size() == 1) {
			expr = std::move(kept[0]);
			return false;
		}
		auto new_conj = make_uniq<ConjunctionExpression>(conj_type);
		for (auto &k : kept) {
			new_conj->AddExpression(std::move(k));
		}
		expr = std::move(new_conj);
		return false;
	}
	return false;
}

bool HasSemicolonOutsideQuotes(const string &sql) {
	bool in_single = false;
	bool in_double = false;
	for (size_t i = 0; i < sql.size(); ++i) {
		char c = sql[i];
		if (c == '\'' && !in_double) {
			if (in_single && i + 1 < sql.size() && sql[i + 1] == '\'') {
				++i;
				continue;
			}
			in_single = !in_single;
		} else if (c == '"' && !in_single) {
			if (in_double && i + 1 < sql.size() && sql[i + 1] == '"') {
				++i;
				continue;
			}
			in_double = !in_double;
		} else if (c == ';' && !in_single && !in_double) {
			return true;
		}
	}
	return false;
}

//! Find part index matching qualifier (by part name, "part_" + name, or unambiguous base table / alias).
idx_t ResolvePartByQualifier(const string &qual, const vector<DecideSqlPartMeta> &parts_meta) {
	for (idx_t i = 0; i < parts_meta.size(); ++i) {
		if (StringUtil::CIEquals(qual, parts_meta[i].name) ||
		    StringUtil::CIEquals(qual, parts_meta[i].cte_name)) {
			return i;
		}
	}
	idx_t matched = DConstants::INVALID_INDEX;
	idx_t count = 0;
	for (idx_t i = 0; i < parts_meta.size(); ++i) {
		for (const auto &bt : parts_meta[i].base_tables) {
			string short_bt = bt;
			auto dot = bt.rfind('.');
			if (dot != string::npos) {
				short_bt = bt.substr(dot + 1);
			}
			if (StringUtil::CIEquals(qual, bt) || StringUtil::CIEquals(qual, short_bt)) {
				matched = i;
				++count;
				break;
			}
		}
	}
	return (count == 1) ? matched : DConstants::INVALID_INDEX;
}

void CollectAndRewriteJoinExpr(ParsedExpression &expr, const vector<DecideSqlPartMeta> &parts_meta,
                               std::unordered_set<idx_t> &referenced_parts, bool &all_resolved) {
	if (GetExprClass(expr) == ExpressionClass::COLUMN_REF) {
		auto &cr = expr.Cast<ColumnRefExpression>();
		auto names = GetColumnNameStrings(cr);
		if (names.size() >= 2) {
			idx_t p_idx = ResolvePartByQualifier(names[0], parts_meta);
			if (p_idx == DConstants::INVALID_INDEX) {
				all_resolved = false;
				return;
			}
			referenced_parts.insert(p_idx);
			vector<string> new_names = {parts_meta[p_idx].cte_name, names.back()};
			SetColumnNameStrings(cr, new_names);
		} else {
			all_resolved = false;
		}
		return;
	}
	ParsedExpressionIterator::EnumerateChildren(expr, [&](ParsedExpression &child) {
		CollectAndRewriteJoinExpr(child, parts_meta, referenced_parts, all_resolved);
	});
}

const DecideSqlPartEdge *FindEdgeBetween(const vector<DecideSqlPartEdge> &edges, const vector<DecideSqlPartMeta> &parts,
                                         idx_t a, idx_t b) {
	const string &na = parts[a].name;
	const string &nb = parts[b].name;
	for (const auto &e : edges) {
		if ((StringUtil::CIEquals(e.from_part, na) && StringUtil::CIEquals(e.to_part, nb)) ||
		    (StringUtil::CIEquals(e.from_part, nb) && StringUtil::CIEquals(e.to_part, na))) {
			return &e;
		}
	}
	return nullptr;
}

idx_t FindPartIndex(const vector<DecideSqlPartMeta> &parts, const string &name) {
	for (idx_t i = 0; i < parts.size(); ++i) {
		if (StringUtil::CIEquals(parts[i].name, name)) {
			return i;
		}
	}
	return DConstants::INVALID_INDEX;
}

//! Expand ?dim[*], ?metric[*], ?period[*], ?slot[*] outside SQL string literals and comments.
string ExpandWildcardsInText(const string &sql, const string &dim_list_sql, const string &metric_list_sql,
                             const string &period_list_sql, const string &all_cols_list_sql) {
	string out;
	out.reserve(sql.size() + 128);
	bool in_single = false;
	bool in_double = false;
	bool in_line_comment = false;
	bool in_block_comment = false;

	auto lookup_options = [&](const string &slot_name) -> const string & {
		const string lower = StringUtil::Lower(slot_name);
		if (lower == "dim" || lower == "dimension" || lower == "breakdown" || lower == "group") {
			return dim_list_sql;
		}
		if (lower == "metric" || lower == "measure" || lower == "val" || lower == "value") {
			return metric_list_sql;
		}
		if (lower == "period" || lower == "time" || lower == "date") {
			return period_list_sql;
		}
		return all_cols_list_sql;
	};

	for (size_t i = 0; i < sql.size(); ++i) {
		char c = sql[i];
		if (in_line_comment) {
			out.push_back(c);
			if (c == '\n') {
				in_line_comment = false;
			}
			continue;
		}
		if (in_block_comment) {
			out.push_back(c);
			if (c == '*' && i + 1 < sql.size() && sql[i + 1] == '/') {
				out.push_back('/');
				++i;
				in_block_comment = false;
			}
			continue;
		}
		if (in_single) {
			out.push_back(c);
			if (c == '\'' && i + 1 < sql.size() && sql[i + 1] == '\'') {
				out.push_back('\'');
				++i;
			} else if (c == '\'') {
				in_single = false;
			}
			continue;
		}
		if (in_double) {
			out.push_back(c);
			if (c == '"' && i + 1 < sql.size() && sql[i + 1] == '"') {
				out.push_back('"');
				++i;
			} else if (c == '"') {
				in_double = false;
			}
			continue;
		}
		if (c == '-' && i + 1 < sql.size() && sql[i + 1] == '-') {
			out += "--";
			++i;
			in_line_comment = true;
			continue;
		}
		if (c == '/' && i + 1 < sql.size() && sql[i + 1] == '*') {
			out += "/*";
			++i;
			in_block_comment = true;
			continue;
		}
		if (c == '\'') {
			in_single = true;
			out.push_back(c);
			continue;
		}
		if (c == '"') {
			in_double = true;
			out.push_back(c);
			continue;
		}

		if (c == '?') {
			size_t j = i + 1;
			string name;
			while (j < sql.size()) {
				unsigned char uc = static_cast<unsigned char>(sql[j]);
				if (std::isalnum(uc) || sql[j] == '_') {
					name.push_back(sql[j]);
					++j;
				} else {
					break;
				}
			}
			size_t k = j;
			while (k < sql.size() && std::isspace(static_cast<unsigned char>(sql[k]))) {
				++k;
			}
			if (k < sql.size() && sql[k] == '[') {
				size_t m = k + 1;
				while (m < sql.size() && std::isspace(static_cast<unsigned char>(sql[m]))) {
					++m;
				}
				if (m < sql.size() && sql[m] == '*') {
					size_t n = m + 1;
					while (n < sql.size() && std::isspace(static_cast<unsigned char>(sql[n]))) {
						++n;
					}
					if (n < sql.size() && sql[n] == ']') {
						const string &opts = lookup_options(name);
						out.push_back('?');
						out += name;
						out.push_back('[');
						out += opts;
						out.push_back(']');
						i = n;
						continue;
					}
				}
			}
		}
		out.push_back(c);
	}
	return out;
}

//! Insert `from_join_sql` into a COMBINE SELECT template at top-level before WHERE/GROUP/HAVING/ORDER/LIMIT.
string InsertFromClauseIntoCombineSql(const string &sql, const string &from_join_sql) {
	bool in_single = false;
	bool in_double = false;
	bool in_line_comment = false;
	bool in_block_comment = false;
	int depth = 0;

	auto is_ident_char = [](char ch) {
		unsigned char uc = static_cast<unsigned char>(ch);
		return std::isalnum(uc) || ch == '_';
	};
	static const std::unordered_set<string> kClauseKeywords = {
	    "WHERE", "GROUP", "HAVING", "WINDOW", "QUALIFY", "ORDER", "LIMIT", "OFFSET", "FETCH"};

	for (size_t i = 0; i < sql.size(); ++i) {
		char c = sql[i];
		if (in_line_comment) {
			if (c == '\n') {
				in_line_comment = false;
			}
			continue;
		}
		if (in_block_comment) {
			if (c == '*' && i + 1 < sql.size() && sql[i + 1] == '/') {
				++i;
				in_block_comment = false;
			}
			continue;
		}
		if (in_single) {
			if (c == '\'' && i + 1 < sql.size() && sql[i + 1] == '\'') {
				++i;
			} else if (c == '\'') {
				in_single = false;
			}
			continue;
		}
		if (in_double) {
			if (c == '"' && i + 1 < sql.size() && sql[i + 1] == '"') {
				++i;
			} else if (c == '"') {
				in_double = false;
			}
			continue;
		}
		if (c == '-' && i + 1 < sql.size() && sql[i + 1] == '-') {
			++i;
			in_line_comment = true;
			continue;
		}
		if (c == '/' && i + 1 < sql.size() && sql[i + 1] == '*') {
			++i;
			in_block_comment = true;
			continue;
		}
		if (c == '\'') {
			in_single = true;
			continue;
		}
		if (c == '"') {
			in_double = true;
			continue;
		}
		if (c == '(') {
			++depth;
			continue;
		}
		if (c == ')') {
			if (depth > 0) {
				--depth;
			}
			continue;
		}
		if (depth == 0 && is_ident_char(c) && (i == 0 || !is_ident_char(sql[i - 1]))) {
			size_t j = i;
			while (j < sql.size() && is_ident_char(sql[j])) {
				++j;
			}
			string word = StringUtil::Upper(sql.substr(i, j - i));
			if (kClauseKeywords.count(word)) {
				return sql.substr(0, i) + "\n" + from_join_sql + "\n" + sql.substr(i);
			}
			i = j - 1;
		}
	}
	return sql + "\n" + from_join_sql;
}

//! Replace __anofox_slot_wildcard('name') AST nodes with __anofox_slot_expr('name', ...) if present.
bool ReplaceWildcardSentinelInExpr(unique_ptr<ParsedExpression> &expr, ClientContext &context,
                                   const string &dim_list_sql, const string &metric_list_sql,
                                   const string &period_list_sql, const string &all_cols_list_sql) {
	if (!expr) {
		return false;
	}
	if (GetExprClass(*expr) == ExpressionClass::FUNCTION) {
		auto &fn = expr->Cast<FunctionExpression>();
		if (StringUtil::Lower(GetFnName(fn)) == SENTINEL_SLOT_WILDCARD) {
			auto child_ptrs = GetFnChildPtrs(fn);
			string slot_name;
			if (!child_ptrs.empty() && GetExprClass(*child_ptrs[0]) == ExpressionClass::CONSTANT) {
				slot_name = ExtractConstStr(child_ptrs[0]->Cast<ConstantExpression>());
			}
			const string lower = StringUtil::Lower(slot_name);
			string opts = all_cols_list_sql;
			if (lower == "dim" || lower == "dimension" || lower == "breakdown" || lower == "group") {
				opts = dim_list_sql;
			} else if (lower == "metric" || lower == "measure" || lower == "val" || lower == "value") {
				opts = metric_list_sql;
			} else if (lower == "period" || lower == "time" || lower == "date") {
				opts = period_list_sql;
			}
			const string alias = GetExprAlias(*expr);
			string peg_frag = "?" + slot_name + "[" + opts + "]";
			if (!alias.empty()) {
				peg_frag += " AS " + QuoteIdent(alias);
			}
			auto parsed = ParseDecideTemplate(context, "SELECT " + peg_frag);
			if (parsed.statement && parsed.statement->node &&
			    parsed.statement->node->type == QueryNodeType::SELECT_NODE) {
				auto &sn = parsed.statement->node->Cast<SelectNode>();
				if (!sn.select_list.empty()) {
					expr = std::move(sn.select_list[0]);
					return true;
				}
			}
		}
	}
	bool changed = false;
	ParsedExpressionIterator::EnumerateChildren(*expr, [&](unique_ptr<ParsedExpression> &child) {
		if (ReplaceWildcardSentinelInExpr(child, context, dim_list_sql, metric_list_sql, period_list_sql,
		                                  all_cols_list_sql)) {
			changed = true;
		}
	});
	return changed;
}

struct SelectedOuterColumns {
	vector<string> dim_candidates;
	vector<string> metric_candidates;
	vector<string> period_candidates;
	vector<string> all_non_pk_candidates;
	vector<string> temporal_cols;
	string dim_list_sql;
	string metric_list_sql;
	string period_list_sql;
	string all_cols_list_sql;
};

SelectedOuterColumns CollectSelectedOuterColumns(const vector<DecideSqlPartMeta> &parts_meta,
                                                 const vector<idx_t> &selected_indices) {
	SelectedOuterColumns res;
	std::unordered_set<string> dim_seen;
	std::unordered_set<string> metric_seen;
	std::unordered_set<string> all_seen;

	auto add_dim = [&](const string &expr) {
		if (res.dim_candidates.size() < 18 && dim_seen.insert(StringUtil::Lower(expr)).second) {
			res.dim_candidates.push_back(expr);
		}
	};
	auto add_metric = [&](const string &expr) {
		if (res.metric_candidates.size() < 16 && metric_seen.insert(StringUtil::Lower(expr)).second) {
			res.metric_candidates.push_back(expr);
		}
	};

	for (idx_t idx : selected_indices) {
		const auto &meta = parts_meta[idx];
		for (const auto &col : meta.columns) {
			const string qcol = meta.cte_name + "." + QuoteIdent(col.name);
			if (col.category == "temporal") {
				res.temporal_cols.push_back(qcol);
			}
			if (IsCategoricalStringCol(meta, col) || col.category == "boolean" || IsCategoricalNumericCol(meta, col)) {
				add_dim(qcol);
			}
			if (!col.is_pk && all_seen.insert(StringUtil::Lower(qcol)).second) {
				res.all_non_pk_candidates.push_back(qcol);
			}
		}
	}

	// Fallback for string columns or integer ID/FK columns if no categorical dimensions were found
	if (res.dim_candidates.empty()) {
		for (idx_t idx : selected_indices) {
			const auto &meta = parts_meta[idx];
			for (const auto &col : meta.columns) {
				if (col.category == "string") {
					add_dim(meta.cte_name + "." + QuoteIdent(col.name));
				}
			}
		}
	}
	if (res.dim_candidates.empty()) {
		for (idx_t idx : selected_indices) {
			const auto &meta = parts_meta[idx];
			for (const auto &col : meta.columns) {
				if (col.category == "numeric" && IsIntegerTypeName(col.type_name) &&
				    (col.is_pk || IsForeignKeyCol(meta, col.name) || IsIdLikeColumn(col.name))) {
					add_dim(meta.cte_name + "." + QuoteIdent(col.name));
				}
			}
		}
	}

	// Numeric measures: prefer non-PK, non-FK, non-ID, non-categorical numeric columns first
	for (idx_t idx : selected_indices) {
		const auto &meta = parts_meta[idx];
		for (const auto &col : meta.columns) {
			if (col.category == "numeric" && !col.is_pk && !IsForeignKeyCol(meta, col.name) &&
			    !IsIdLikeColumn(col.name) && !IsCategoricalNumericCol(meta, col)) {
				add_metric(meta.cte_name + "." + QuoteIdent(col.name));
			}
		}
	}
	if (res.metric_candidates.empty()) {
		for (idx_t idx : selected_indices) {
			const auto &meta = parts_meta[idx];
			for (const auto &col : meta.columns) {
				if (col.category == "numeric" && !col.is_pk && !IsForeignKeyCol(meta, col.name)) {
					add_metric(meta.cte_name + "." + QuoteIdent(col.name));
				}
			}
		}
	}
	if (res.metric_candidates.empty()) {
		for (idx_t idx : selected_indices) {
			const auto &meta = parts_meta[idx];
			for (const auto &col : meta.columns) {
				if (col.category == "numeric") {
					add_metric(meta.cte_name + "." + QuoteIdent(col.name));
				}
			}
		}
	}

	// Build comma-separated slot option strings
	{
		std::ostringstream ds;
		for (size_t i = 0; i < res.dim_candidates.size(); ++i) {
			if (i > 0) {
				ds << ", ";
			}
			ds << res.dim_candidates[i];
		}
		if (!res.dim_candidates.empty()) {
			ds << ", ";
		}
		ds << "NONE";
		res.dim_list_sql = ds.str();
	}
	{
		std::ostringstream ms;
		if (res.metric_candidates.empty()) {
			ms << "1";
		} else {
			for (size_t i = 0; i < res.metric_candidates.size(); ++i) {
				if (i > 0) {
					ms << ", ";
				}
				ms << res.metric_candidates[i];
			}
		}
		res.metric_list_sql = ms.str();
	}
	{
		std::ostringstream ps;
		ps << "NONE";
		if (!res.temporal_cols.empty()) {
			const string &tcol = res.temporal_cols[0];
			ps << ", date_trunc('day', " << tcol << ")"
			   << ", date_trunc('week', " << tcol << ")"
			   << ", date_trunc('month', " << tcol << ")"
			   << ", date_trunc('quarter', " << tcol << ")"
			   << ", date_trunc('year', " << tcol << ")";
		}
		res.period_list_sql = ps.str();
	}
	{
		std::ostringstream as;
		if (res.all_non_pk_candidates.empty()) {
			as << "NONE";
		} else {
			for (size_t i = 0; i < res.all_non_pk_candidates.size(); ++i) {
				if (i > 0) {
					as << ", ";
				}
				as << res.all_non_pk_candidates[i];
			}
		}
		res.all_cols_list_sql = as.str();
	}
	return res;
}

string BuildAutoOuterSelect(const SelectedOuterColumns &cols, const string &from_join_sql) {
	std::ostringstream os;
	os << "SELECT\n";
	bool need_comma = false;
	if (!cols.temporal_cols.empty()) {
		os << "    ?period[" << cols.period_list_sql << "] AS period";
		need_comma = true;
	}
	if (!cols.dim_candidates.empty()) {
		if (need_comma) {
			os << ",\n";
		}
		os << "    ?dim[" << cols.dim_list_sql << "] AS breakdown";
		need_comma = true;
	}
	if (need_comma) {
		os << ",\n";
	}
	if (cols.metric_candidates.size() == 1) {
		os << "    ?agg[SUM, AVG, MIN, MAX, COUNT](" << cols.metric_candidates[0] << ") AS metric_value\n";
	} else if (cols.metric_candidates.size() >= 2) {
		os << "    ?agg[SUM, AVG, MIN, MAX, COUNT](?metric[" << cols.metric_list_sql << "]) AS metric_value\n";
	} else {
		os << "    ?agg[COUNT](*) AS metric_value\n";
	}
	os << from_join_sql << "\n";
	os << "GROUP BY ALL\n";
	os << "ORDER BY metric_value ?dir[DESC, ASC]\n";
	os << "LIMIT? ?top_n:NUMBER";
	return os.str();
}

string BuildSelectedPartCteSql(ClientContext &context, const DecideSqlTemplatePart &part,
                               const vector<string> &extra_project_cols) {
	if (extra_project_cols.empty()) {
		return part.sql;
	}
	try {
		auto parsed = ParseDecideTemplate(context, part.sql);
		if (parsed.statement && parsed.statement->node &&
		    parsed.statement->node->type == QueryNodeType::SELECT_NODE) {
			auto &sn = parsed.statement->node->Cast<SelectNode>();
			for (const auto &col : extra_project_cols) {
				sn.select_list.push_back(make_uniq<ColumnRefExpression>(duckdb_compat::Ident(col)));
			}
			return parsed.statement->ToString();
		}
	} catch (...) {
	}
	return part.sql;
}

string BuildBridgePartCteSql(ClientContext &context, const DecideSqlPartMeta &meta, const string &part_sql,
                             const vector<string> &required_keys) {
	try {
		auto parsed = ParseDecideTemplate(context, part_sql);
		if (parsed.statement && parsed.statement->node &&
		    parsed.statement->node->type == QueryNodeType::SELECT_NODE) {
			auto &sn = parsed.statement->node->Cast<SelectNode>();
			StripOptionalFiltersFromExpr(sn.where_clause);
			sn.select_list.clear();
			for (const auto &k : required_keys) {
				sn.select_list.push_back(make_uniq<ColumnRefExpression>(duckdb_compat::Ident(k)));
			}
			if (sn.select_list.empty()) {
				sn.select_list.push_back(make_uniq<StarExpression>());
			}
			bool has_distinct = false;
			for (const auto &mod : sn.modifiers) {
				if (mod && mod->type == ResultModifierType::DISTINCT_MODIFIER) {
					has_distinct = true;
					break;
				}
			}
			if (!has_distinct) {
				sn.modifiers.insert(sn.modifiers.begin(), make_uniq<DistinctModifier>());
			}
			return parsed.statement->ToString();
		}
	} catch (...) {
	}
	std::ostringstream os;
	os << "SELECT DISTINCT ";
	for (size_t i = 0; i < required_keys.size(); ++i) {
		if (i > 0) {
			os << ", ";
		}
		os << QuoteIdent(required_keys[i]);
	}
	if (!meta.base_tables.empty()) {
		os << " FROM " << meta.base_tables[0];
	}
	return os.str();
}

} // namespace

DecideSqlPartMeta AnalyzeTemplatePart(ClientContext &context, const DecideSqlTemplatePart &part,
                                      const vector<DecideSqlRelation> &catalog_relations, bool populate_samples,
                                      idx_t sample_limit) {
	DecideSqlPartMeta meta;
	meta.name = part.name;
	meta.description = part.description;
	meta.join_on = part.join_on;
	meta.sql = part.sql;
	meta.cte_name = "part_" + part.name;

	if (part.name.empty()) {
		meta.valid = false;
		meta.error_message = "Template part name cannot be empty";
		return meta;
	}
	if (HasSemicolonOutsideQuotes(part.sql)) {
		meta.valid = false;
		meta.error_message = "Template part '" + part.name + "' must be a single SELECT statement (semicolon rejected)";
		return meta;
	}
	if (!part.join_on.empty()) {
		if (HasSemicolonOutsideQuotes(part.join_on)) {
			meta.valid = false;
			meta.error_message = "Join ON clause for part '" + part.name + "' must not contain semicolons";
			return meta;
		}
		try {
			auto on_stmts = duckdb_compat::ParseStatements(context, "SELECT 1 WHERE (" + part.join_on + ")");
			if (on_stmts.size() != 1 || on_stmts[0]->type != StatementType::SELECT_STATEMENT) {
				meta.valid = false;
				meta.error_message = "Join ON clause for part '" + part.name + "' is not a valid expression";
				return meta;
			}
			auto &sel = on_stmts[0]->Cast<SelectStatement>();
			if (!sel.node || sel.node->type != QueryNodeType::SELECT_NODE) {
				meta.valid = false;
				meta.error_message = "Join ON clause for part '" + part.name + "' is not a valid expression";
				return meta;
			}
			auto &sn = sel.node->Cast<SelectNode>();
			if (!sn.where_clause || ContainsSubqueryExpr(*sn.where_clause) || !sn.modifiers.empty() || sn.having ||
			    sn.qualify || !sn.groups.grouping_sets.empty()) {
				meta.valid = false;
				meta.error_message = "Join ON clause for part '" + part.name + "' must be a pure boolean expression";
				return meta;
			}
		} catch (std::exception &ex) {
			meta.valid = false;
			meta.error_message = "Invalid join ON clause for part '" + part.name + "': " + ex.what();
			return meta;
		}
	}

	DecideParsedTemplate parsed;
	try {
		parsed = ParseDecideTemplate(context, part.sql);
	} catch (std::exception &ex) {
		meta.valid = false;
		meta.error_message = "Part '" + part.name + "' failed to parse as single SELECT: " + ex.what();
		return meta;
	}
	if (!parsed.statement || !parsed.statement->node ||
	    parsed.statement->node->type != QueryNodeType::SELECT_NODE) {
		meta.valid = false;
		meta.error_message = "Part '" + part.name + "' must be a single SELECT statement";
		return meta;
	}

	for (const auto &slot : parsed.slots) {
		if (slot.kind == DecideSlotKind::OPTIONAL_WHERE || slot.kind == DecideSlotKind::OPTIONAL_AND) {
			meta.has_optional_filters = true;
			break;
		}
	}

	const auto &snode = parsed.statement->node->Cast<SelectNode>();
	vector<pair<string, string>> alias_pairs;
	if (snode.from_table) {
		CollectBaseTablesFromRef(*snode.from_table, meta.base_tables, alias_pairs);
	}

	// Match primary relation if unambiguous
	const DecideSqlRelation *primary_rel = nullptr;
	if (meta.base_tables.size() == 1) {
		primary_rel = FindCatalogRelation(catalog_relations, meta.base_tables[0]);
		if (primary_rel) {
			meta.primary_relation_qualified = primary_rel->qualified_sql;
			for (const auto &fk : primary_rel->foreign_keys) {
				if (StringUtil::CIEquals(fk.from_relation, primary_rel->qualified_sql)) {
					for (const auto &fc : fk.from_columns) {
						meta.fk_columns.push_back(fc);
					}
				}
			}
		}
	}

	// Optional sample population cache per relation
	unordered_map<string, DecideSqlRelation> sampled_rels;
	auto get_rel_with_samples = [&](const string &table_name) -> const DecideSqlRelation * {
		const DecideSqlRelation *found = FindCatalogRelation(catalog_relations, table_name);
		if (!found) {
			return nullptr;
		}
		if (!populate_samples) {
			return found;
		}
		auto it = sampled_rels.find(found->qualified_sql);
		if (it == sampled_rels.end()) {
			DecideSqlRelation copy = *found;
			try {
				DecidePopulateSampleValues(context, copy, sample_limit);
			} catch (...) {
			}
			it = sampled_rels.emplace(found->qualified_sql, std::move(copy)).first;
		}
		return &it->second;
	};

	auto lookup_col_in_part_rels = [&](const string &qualifier, const string &col_name) -> const DecideSqlColumn * {
		if (!qualifier.empty()) {
			for (const auto &ap : alias_pairs) {
				if (StringUtil::CIEquals(ap.first, qualifier)) {
					const auto *rel = get_rel_with_samples(ap.second);
					if (rel) {
						return FindRelationColumn(*rel, col_name);
					}
				}
			}
		}
		for (const auto &bt : meta.base_tables) {
			const auto *rel = get_rel_with_samples(bt);
			if (rel) {
				const auto *c = FindRelationColumn(*rel, col_name);
				if (c) {
					return c;
				}
			}
		}
		return nullptr;
	};

	// Extract exposed columns from select_list
	for (const auto &expr : snode.select_list) {
		if (!expr) {
			continue;
		}
		if (GetExprClass(*expr) == ExpressionClass::STAR) {
			const auto &se = expr->Cast<StarExpression>();
			const string star_rel = GetStarRelationName(se);
			if (!star_rel.empty()) {
				for (const auto &ap : alias_pairs) {
					if (StringUtil::CIEquals(ap.first, star_rel)) {
						const auto *rel = get_rel_with_samples(ap.second);
						if (rel) {
							for (const auto &rc : rel->columns) {
								meta.columns.push_back(rc);
							}
						}
						break;
					}
				}
			} else {
				for (const auto &bt : meta.base_tables) {
					const auto *rel = get_rel_with_samples(bt);
					if (rel) {
						for (const auto &rc : rel->columns) {
							meta.columns.push_back(rc);
						}
					}
				}
			}
			continue;
		}
		if (GetExprClass(*expr) == ExpressionClass::COLUMN_REF) {
			const auto &cr = expr->Cast<ColumnRefExpression>();
			auto names = GetColumnNameStrings(cr);
			if (names.empty()) {
				continue;
			}
			const string src_col = names.back();
			const string qual = names.size() >= 2 ? names[names.size() - 2] : string();
			const string alias = GetExprAlias(*expr);
			const string out_name = alias.empty() ? src_col : alias;

			DecideSqlColumn col;
			col.name = out_name;
			const auto *cat_col = lookup_col_in_part_rels(qual, src_col);
			if (cat_col) {
				col.type_name = cat_col->type_name;
				col.category = cat_col->category;
				col.comment = cat_col->comment;
				col.is_pk = cat_col->is_pk;
				col.sample_values = cat_col->sample_values;
				col.has_long_values = cat_col->has_long_values;
			} else {
				col.category = "other";
			}
			meta.columns.push_back(std::move(col));
			continue;
		}
		const string alias = GetExprAlias(*expr);
		if (!alias.empty()) {
			DecideSqlColumn col;
			col.name = alias;
			col.category = "other";
			meta.columns.push_back(std::move(col));
		}
	}

	// Binder dry-run fallback for any unresolved column types (or SELECT * on views)
	bool needs_bind_types = meta.columns.empty();
	if (!needs_bind_types) {
		for (const auto &c : meta.columns) {
			if (c.type_name.empty()) {
				needs_bind_types = true;
				break;
			}
		}
	}
	if (needs_bind_types) {
		try {
			auto copy = unique_ptr_cast<SQLStatement, SelectStatement>(parsed.statement->Copy());
			if (copy && copy->node && copy->node->type == QueryNodeType::SELECT_NODE) {
				auto &sn = copy->node->Cast<SelectNode>();
				StripOptionalFiltersFromExpr(sn.where_clause);
				auto run_bind = [&]() {
					auto binder = Binder::CreateBinder(context);
					auto bound = binder->Bind(*static_cast<SQLStatement *>(copy.get()));
					if (meta.columns.empty()) {
						for (idx_t i = 0; i < bound.names.size() && i < bound.types.size(); ++i) {
							DecideSqlColumn col;
							col.name = IdToStr(bound.names[i]);
							col.type_name = bound.types[i].ToString();
							col.category = CategorizeType(bound.types[i]);
							meta.columns.push_back(std::move(col));
						}
					} else {
						for (idx_t i = 0; i < meta.columns.size() && i < bound.types.size(); ++i) {
							if (meta.columns[i].type_name.empty()) {
								meta.columns[i].type_name = bound.types[i].ToString();
								meta.columns[i].category = CategorizeType(bound.types[i]);
							}
						}
					}
				};
				if (context.transaction.HasActiveTransaction()) {
					run_bind();
				} else {
					context.RunFunctionInTransaction(run_bind);
				}
			}
		} catch (...) {
		}
	}

	return meta;
}

vector<DecideSqlPartEdge> BuildPartJoinGraph(const vector<DecideSqlPartMeta> &parts_meta,
                                             const vector<DecideSqlRelation> &catalog_relations) {
	vector<DecideSqlPartEdge> edges;
	const idx_t n = parts_meta.size();
	std::unordered_set<string> connected_pairs;
	auto pair_key = [](idx_t a, idx_t b) {
		if (a > b) {
			std::swap(a, b);
		}
		return std::to_string(a) + ":" + std::to_string(b);
	};

	// 1. Explicit ON(...) edges
	for (idx_t i = 0; i < n; ++i) {
		if (!parts_meta[i].valid || parts_meta[i].join_on.empty()) {
			continue;
		}
		try {
			auto stmts = ParseBuiltinSql("SELECT 1 WHERE " + parts_meta[i].join_on);
			if (stmts.size() != 1 || stmts[0]->type != StatementType::SELECT_STATEMENT) {
				continue;
			}
			auto &sel = stmts[0]->Cast<SelectStatement>();
			auto &sn = sel.node->Cast<SelectNode>();
			if (!sn.where_clause) {
				continue;
			}
			std::unordered_set<idx_t> ref_parts;
			bool all_resolved = true;
			CollectAndRewriteJoinExpr(*sn.where_clause, parts_meta, ref_parts, all_resolved);
			if (!all_resolved || ref_parts.size() != 2) {
				continue;
			}
			auto it = ref_parts.begin();
			idx_t p_a = *it++;
			idx_t p_b = *it;
			if (!connected_pairs.insert(pair_key(p_a, p_b)).second) {
				continue;
			}
			DecideSqlPartEdge edge;
			edge.from_part = parts_meta[p_a].name;
			edge.to_part = parts_meta[p_b].name;
			edge.join_condition_sql = sn.where_clause->ToString();
			edge.source = "explicit_on";
			edge.from_is_child_many = false;

			// Extract equality key pairs from explicit ON expression
			std::function<void(const ParsedExpression &)> extract_eq_keys = [&](const ParsedExpression &e) {
				if (GetExprClass(e) == ExpressionClass::COMPARISON &&
				    (GetExprType(e) == ExpressionType::COMPARE_EQUAL ||
				     GetExprType(e) == ExpressionType::COMPARE_NOT_DISTINCT_FROM)) {
					vector<const ColumnRefExpression *> cr_pair;
					ParsedExpressionIterator::EnumerateChildren(e, [&](const ParsedExpression &child) {
						if (GetExprClass(child) == ExpressionClass::COLUMN_REF) {
							cr_pair.push_back(&child.Cast<ColumnRefExpression>());
						}
					});
					if (cr_pair.size() == 2) {
						const auto lns = GetColumnNameStrings(*cr_pair[0]);
						const auto rns = GetColumnNameStrings(*cr_pair[1]);
						if (lns.size() >= 2 && rns.size() >= 2) {
							if (StringUtil::CIEquals(lns[0], parts_meta[p_a].cte_name) &&
							    StringUtil::CIEquals(rns[0], parts_meta[p_b].cte_name)) {
								edge.key_pairs.emplace_back(lns.back(), rns.back());
							} else if (StringUtil::CIEquals(lns[0], parts_meta[p_b].cte_name) &&
							           StringUtil::CIEquals(rns[0], parts_meta[p_a].cte_name)) {
								edge.key_pairs.emplace_back(rns.back(), lns.back());
							}
						}
					}
				}
				ParsedExpressionIterator::EnumerateChildren(
				    e, [&](const ParsedExpression &child) { extract_eq_keys(child); });
			};
			extract_eq_keys(*sn.where_clause);

			// Enrich N:1 direction if catalog FKs confirm it, or infer from PK on one side
			const auto *rel_a = parts_meta[p_a].primary_relation_qualified.empty()
			                        ? nullptr
			                        : FindCatalogRelation(catalog_relations, parts_meta[p_a].primary_relation_qualified);
			const auto *rel_b = parts_meta[p_b].primary_relation_qualified.empty()
			                        ? nullptr
			                        : FindCatalogRelation(catalog_relations, parts_meta[p_b].primary_relation_qualified);
			if (rel_a && rel_b) {
				for (const auto &fk : rel_a->foreign_keys) {
					if (StringUtil::CIEquals(fk.from_relation, rel_a->qualified_sql) &&
					    StringUtil::CIEquals(fk.to_relation, rel_b->qualified_sql)) {
						edge.from_is_child_many = true;
						break;
					}
				}
				if (!edge.from_is_child_many) {
					for (const auto &fk : rel_b->foreign_keys) {
						if (StringUtil::CIEquals(fk.from_relation, rel_b->qualified_sql) &&
						    StringUtil::CIEquals(fk.to_relation, rel_a->qualified_sql)) {
							std::swap(edge.from_part, edge.to_part);
							for (auto &kp : edge.key_pairs) {
								std::swap(kp.first, kp.second);
							}
							edge.from_is_child_many = true;
							break;
						}
					}
				}
			}
			if (!edge.from_is_child_many && !edge.key_pairs.empty()) {
				auto is_col_pk = [](const DecideSqlPartMeta &pm, const string &cname) {
					for (const auto &c : pm.columns) {
						if (StringUtil::CIEquals(c.name, cname) && c.is_pk) {
							return true;
						}
					}
					return false;
				};
				bool a_pk = is_col_pk(parts_meta[p_a], edge.key_pairs[0].first);
				bool b_pk = is_col_pk(parts_meta[p_b], edge.key_pairs[0].second);
				if (b_pk && !a_pk) {
					edge.from_is_child_many = true;
				} else if (a_pk && !b_pk) {
					std::swap(edge.from_part, edge.to_part);
					for (auto &kp : edge.key_pairs) {
						std::swap(kp.first, kp.second);
					}
					edge.from_is_child_many = true;
				}
			}
			edges.push_back(std::move(edge));
		} catch (...) {
		}
	}

	// 2. Live catalog ForeignKeyConstraint edges
	for (idx_t i = 0; i < n; ++i) {
		if (!parts_meta[i].valid || parts_meta[i].primary_relation_qualified.empty()) {
			continue;
		}
		const auto *rel_i = FindCatalogRelation(catalog_relations, parts_meta[i].primary_relation_qualified);
		if (!rel_i) {
			continue;
		}
		for (idx_t j = 0; j < n; ++j) {
			if (i == j || !parts_meta[j].valid || parts_meta[j].primary_relation_qualified.empty()) {
				continue;
			}
			if (connected_pairs.count(pair_key(i, j))) {
				continue;
			}
			const auto *rel_j = FindCatalogRelation(catalog_relations, parts_meta[j].primary_relation_qualified);
			if (!rel_j) {
				continue;
			}
			for (const auto &fk : rel_i->foreign_keys) {
				if (StringUtil::CIEquals(fk.from_relation, rel_i->qualified_sql) &&
				    StringUtil::CIEquals(fk.to_relation, rel_j->qualified_sql) && !fk.from_columns.empty() &&
				    fk.from_columns.size() == fk.to_columns.size()) {
					connected_pairs.insert(pair_key(i, j));
					DecideSqlPartEdge edge;
					edge.from_part = parts_meta[i].name;
					edge.to_part = parts_meta[j].name;
					edge.source = "catalog_fk";
					edge.from_is_child_many = true;
					std::ostringstream on_os;
					for (size_t k = 0; k < fk.from_columns.size(); ++k) {
						if (k > 0) {
							on_os << " AND ";
						}
						on_os << parts_meta[i].cte_name << "." << QuoteIdent(fk.from_columns[k]) << " = "
						      << parts_meta[j].cte_name << "." << QuoteIdent(fk.to_columns[k]);
						edge.key_pairs.emplace_back(fk.from_columns[k], fk.to_columns[k]);
					}
					edge.join_condition_sql = on_os.str();
					edges.push_back(std::move(edge));
					break;
				}
			}
		}
	}

	// 3. Conservative shared PK-to-*_id fallback
	for (idx_t i = 0; i < n; ++i) {
		if (!parts_meta[i].valid) {
			continue;
		}
		for (idx_t j = 0; j < n; ++j) {
			if (i == j || !parts_meta[j].valid || connected_pairs.count(pair_key(i, j))) {
				continue;
			}
			for (const auto &pk_col : parts_meta[i].columns) {
				if (!pk_col.is_pk || !IsIdLikeColumn(pk_col.name)) {
					continue;
				}
				for (const auto &other_col : parts_meta[j].columns) {
					if (StringUtil::CIEquals(pk_col.name, other_col.name)) {
						connected_pairs.insert(pair_key(i, j));
						DecideSqlPartEdge edge;
						edge.from_part = parts_meta[j].name; // child (or peer)
						edge.to_part = parts_meta[i].name;   // parent with PK
						edge.source = "shared_key";
						edge.from_is_child_many = !other_col.is_pk;
						edge.key_pairs.emplace_back(other_col.name, pk_col.name);
						edge.join_condition_sql = parts_meta[j].cte_name + "." + QuoteIdent(other_col.name) + " = " +
						                          parts_meta[i].cte_name + "." + QuoteIdent(pk_col.name);
						edges.push_back(std::move(edge));
						goto next_pair;
					}
				}
			}
		next_pair:;
		}
	}

	return edges;
}

DecideSqlComposePlan ComposeTemplateParts(ClientContext &context, const vector<DecideSqlPartMeta> &parts_meta,
                                          const vector<DecideSqlPartEdge> &edges,
                                          const vector<idx_t> &selected_indices_in, idx_t primary_index,
                                          const std::optional<string> &combine_sql) {
	DecideSqlComposePlan plan;
	if (parts_meta.size() > MAX_COMPOSE_PARTS) {
		throw InvalidInputException("ComposeTemplateParts supports at most 16 parts");
	}
	if (selected_indices_in.empty()) {
		throw InvalidInputException("ComposeTemplateParts requires at least one selected part");
	}

	// Deduplicate selected indices preserving order
	vector<idx_t> selected_indices;
	std::unordered_set<idx_t> selected_set;
	for (idx_t idx : selected_indices_in) {
		if (idx >= parts_meta.size()) {
			throw InvalidInputException("Selected part index out of range");
		}
		if (!parts_meta[idx].valid) {
			throw InvalidInputException("Selected part '" + parts_meta[idx].name +
			                            "' is invalid: " + parts_meta[idx].error_message);
		}
		if (selected_set.insert(idx).second) {
			selected_indices.push_back(idx);
			plan.selected_parts.push_back(parts_meta[idx].name);
		}
	}

	// Validate combine_sql early if provided (must be a single SELECT_STATEMENT, no DML/multi-statement)
	if (combine_sql.has_value()) {
		if (HasSemicolonOutsideQuotes(*combine_sql)) {
			throw InvalidInputException("COMBINE clause must be a single SELECT statement (semicolon rejected)");
		}
	}

	const idx_t n = parts_meta.size();
	// Build adjacency list
	vector<vector<idx_t>> adj(n);
	for (const auto &e : edges) {
		idx_t u = FindPartIndex(parts_meta, e.from_part);
		idx_t v = FindPartIndex(parts_meta, e.to_part);
		if (u != DConstants::INVALID_INDEX && v != DConstants::INVALID_INDEX && u != v) {
			adj[u].push_back(v);
			adj[v].push_back(u);
		}
	}

	std::unordered_set<idx_t> active_set(selected_indices.begin(), selected_indices.end());
	vector<pair<idx_t, idx_t>> tree_edges;

	if (selected_indices.size() == 1) {
		plan.connected = true;
		plan.root_part = parts_meta[selected_indices[0]].name;
	} else {
		// All-pairs shortest paths via BFS
		const idx_t INF = std::numeric_limits<idx_t>::max();
		vector<vector<idx_t>> dist(n, vector<idx_t>(n, INF));
		vector<vector<idx_t>> parent(n, vector<idx_t>(n, DConstants::INVALID_INDEX));
		for (idx_t s = 0; s < n; ++s) {
			std::queue<idx_t> q;
			dist[s][s] = 0;
			q.push(s);
			while (!q.empty()) {
				idx_t u = q.front();
				q.pop();
				for (idx_t v : adj[u]) {
					if (dist[s][v] == INF) {
						dist[s][v] = dist[s][u] + 1;
						parent[s][v] = u;
						q.push(v);
					}
				}
			}
		}

		// Connectivity check from primary_index (or first selected)
		idx_t anchor = selected_set.count(primary_index) ? primary_index : selected_indices[0];
		for (idx_t s : selected_indices) {
			if (dist[anchor][s] == INF) {
				plan.disconnected_parts.push_back(parts_meta[s].name);
			}
		}
		if (!plan.disconnected_parts.empty()) {
			plan.connected = false;
			return plan;
		}
		plan.connected = true;

		// Prim's MST on metric closure of selected_indices -> expand shortest paths to form Steiner active_set
		const idx_t k = selected_indices.size();
		vector<bool> in_mst(k, false);
		vector<idx_t> min_d(k, INF);
		vector<idx_t> mst_from(k, DConstants::INVALID_INDEX);
		min_d[0] = 0;

		for (idx_t iter = 0; iter < k; ++iter) {
			idx_t u_pos = DConstants::INVALID_INDEX;
			for (idx_t i = 0; i < k; ++i) {
				if (!in_mst[i] && (u_pos == DConstants::INVALID_INDEX || min_d[i] < min_d[u_pos])) {
					u_pos = i;
				}
			}
			in_mst[u_pos] = true;
			if (mst_from[u_pos] != DConstants::INVALID_INDEX) {
				idx_t src = selected_indices[mst_from[u_pos]];
				idx_t dst = selected_indices[u_pos];
				idx_t cur = dst;
				while (cur != src && cur != DConstants::INVALID_INDEX) {
					active_set.insert(cur);
					cur = parent[src][cur];
				}
				active_set.insert(src);
			}
			for (idx_t v_pos = 0; v_pos < k; ++v_pos) {
				if (!in_mst[v_pos]) {
					idx_t d = dist[selected_indices[u_pos]][selected_indices[v_pos]];
					if (d < min_d[v_pos]) {
						min_d[v_pos] = d;
						mst_from[v_pos] = u_pos;
					}
				}
			}
		}

		for (idx_t idx : active_set) {
			if (!selected_set.count(idx)) {
				plan.bridge_parts.push_back(parts_meta[idx].name);
			}
		}

		// Anti-fan-out N:1 rooting: compute longest directed child(N)->parent(1) depth within active_set
		vector<idx_t> n1_depth(n, 0);
		for (idx_t iter = 0; iter < active_set.size(); ++iter) {
			for (const auto &e : edges) {
				if (!e.from_is_child_many) {
					continue;
				}
				idx_t u = FindPartIndex(parts_meta, e.from_part);
				idx_t v = FindPartIndex(parts_meta, e.to_part);
				if (active_set.count(u) && active_set.count(v)) {
					n1_depth[u] = std::max(n1_depth[u], n1_depth[v] + 1);
				}
			}
		}

		idx_t root_idx = anchor;
		auto is_better_root = [&](idx_t cand, idx_t best) {
			if (n1_depth[cand] != n1_depth[best]) {
				return n1_depth[cand] > n1_depth[best];
			}
			bool cand_sel = selected_set.count(cand) > 0;
			bool best_sel = selected_set.count(best) > 0;
			if (cand_sel != best_sel) {
				return cand_sel;
			}
			if (cand == primary_index) {
				return true;
			}
			return false;
		};
		for (idx_t idx : active_set) {
			if (is_better_root(idx, root_idx)) {
				root_idx = idx;
			}
		}
		plan.root_part = parts_meta[root_idx].name;

		// Build rooted spanning tree over active_set via BFS from root_idx (preferring N:1 safe edges)
		std::unordered_set<idx_t> visited;
		std::queue<idx_t> q;
		visited.insert(root_idx);
		q.push(root_idx);
		while (!q.empty()) {
			idx_t u = q.front();
			q.pop();
			for (idx_t v : adj[u]) {
				if (active_set.count(v) && !visited.count(v)) {
					visited.insert(v);
					tree_edges.emplace_back(u, v);
					q.push(v);
				}
			}
		}

		// Check fan-out safety and chasm-trap (N:1:M)
		bool root_has_n1_branch = (n1_depth[root_idx] > 0);
		for (const auto &te : tree_edges) {
			idx_t u = te.first;
			idx_t v = te.second;
			const auto *e = FindEdgeBetween(edges, parts_meta, u, v);
			if (!e) {
				continue;
			}
			bool safe = true;
			if (e->from_is_child_many && StringUtil::CIEquals(e->to_part, parts_meta[u].name) &&
			    StringUtil::CIEquals(e->from_part, parts_meta[v].name)) {
				// Traversing parent (u) -> child (v): 1:M fan-out!
				safe = false;
				if (selected_set.count(v) && (root_has_n1_branch || tree_edges.size() >= 2)) {
					// Determine if v can be safely pre-aggregated by its join key(s)
					std::unordered_set<string> join_key_cols;
					for (const auto &kp : e->key_pairs) {
						join_key_cols.insert(StringUtil::Lower(kp.first));
					}
					bool has_numeric_measure = false;
					bool has_non_key_dim = false;
					for (const auto &col : parts_meta[v].columns) {
						if (col.is_pk || join_key_cols.count(StringUtil::Lower(col.name))) {
							continue;
						}
						if (col.category == "numeric" && !IsCategoricalNumericCol(parts_meta[v], col)) {
							has_numeric_measure = true;
						} else if (col.category == "string" || col.category == "temporal" || col.category == "boolean" ||
						           IsCategoricalNumericCol(parts_meta[v], col)) {
							has_non_key_dim = true;
						}
					}
					if (has_numeric_measure && !has_non_key_dim && !join_key_cols.empty()) {
						plan.pre_agg_parts.push_back(parts_meta[v].name);
						safe = true;
					} else {
						plan.chasm_trap = true;
						plan.chasm_detail = "Chasm trap (N:1:M): '" + parts_meta[root_idx].name + "' and '" +
						                    parts_meta[v].name + "' both fan out from '" + parts_meta[u].name +
						                    "'. Select one fact part at a time or aggregate one branch.";
					}
				}
			}
			DecideSqlOrderedJoin oj;
			oj.from_part = parts_meta[u].name;
			oj.to_part = parts_meta[v].name;
			oj.join_type = "INNER";
			oj.on_sql = e->join_condition_sql;
			oj.source = e->source;
			oj.is_fanout_safe = safe;
			plan.ordered_joins.push_back(std::move(oj));
		}
	}

	// Collect required join keys per part (for auto-projection on selected parts & DISTINCT projection on bridge parts)
	vector<vector<string>> required_keys(n);
	for (const auto &te : tree_edges) {
		const auto *e = FindEdgeBetween(edges, parts_meta, te.first, te.second);
		if (!e) {
			continue;
		}
		idx_t from_i = FindPartIndex(parts_meta, e->from_part);
		idx_t to_i = FindPartIndex(parts_meta, e->to_part);
		for (const auto &kp : e->key_pairs) {
			if (from_i != DConstants::INVALID_INDEX) {
				required_keys[from_i].push_back(kp.first);
			}
			if (to_i != DConstants::INVALID_INDEX) {
				required_keys[to_i].push_back(kp.second);
			}
		}
	}

	// Build CTEs
	std::unordered_set<string> pre_agg_set(plan.pre_agg_parts.begin(), plan.pre_agg_parts.end());
	std::ostringstream with_os;
	with_os << "WITH\n";
	bool first_cte = true;
	for (idx_t idx = 0; idx < n; ++idx) {
		if (!active_set.count(idx)) {
			continue;
		}
		if (!first_cte) {
			with_os << ",\n";
		}
		first_cte = false;

		const auto &meta = parts_meta[idx];
		for (const auto &bt : meta.base_tables) {
			plan.referenced_tables.push_back(bt);
		}
		if (!meta.base_tables.empty()) {
			plan.alias_to_table[meta.cte_name] = meta.base_tables[0];
		}

		// Deduplicate required_keys[idx]
		vector<string> dedup_keys;
		std::unordered_set<string> key_seen;
		for (const auto &rk : required_keys[idx]) {
			if (key_seen.insert(StringUtil::Lower(rk)).second) {
				dedup_keys.push_back(rk);
			}
		}

		if (selected_set.count(idx)) {
			// Record comments and samples for selected parts only (unqualified lowercase key for HumanizeColumnOption)
			for (const auto &col : meta.columns) {
				if (!col.comment.empty()) {
					plan.col_comments[StringUtil::Lower(col.name)] = col.comment;
				}
				if (!col.sample_values.empty()) {
					plan.col_samples[StringUtil::Lower(col.name)] = col.sample_values;
				}
			}

			vector<string> missing_keys;
			for (const auto &rk : dedup_keys) {
				if (!HasColumn(meta, rk)) {
					missing_keys.push_back(rk);
				}
			}
			DecideSqlTemplatePart tmp_part{meta.name, meta.description, meta.join_on, meta.sql};
			string cte_sql = BuildSelectedPartCteSql(context, tmp_part, missing_keys);
			if (pre_agg_set.count(meta.name) && !dedup_keys.empty()) {
				std::ostringstream pa;
				pa << "SELECT ";
				for (size_t k = 0; k < dedup_keys.size(); ++k) {
					if (k > 0) {
						pa << ", ";
					}
					pa << QuoteIdent(dedup_keys[k]);
				}
				for (const auto &col : meta.columns) {
					if (col.is_pk || key_seen.count(StringUtil::Lower(col.name))) {
						continue;
					}
					if (col.category == "numeric" && !IsCategoricalNumericCol(meta, col)) {
						pa << ", SUM(" << QuoteIdent(col.name) << ") AS " << QuoteIdent(col.name);
					}
				}
				pa << " FROM (" << cte_sql << ") AS _pre_agg GROUP BY ";
				for (size_t k = 0; k < dedup_keys.size(); ++k) {
					if (k > 0) {
						pa << ", ";
					}
					pa << QuoteIdent(dedup_keys[k]);
				}
				cte_sql = pa.str();
			}
			with_os << "    " << meta.cte_name << " AS (\n        " << cte_sql << "\n    )";
		} else {
			// Bridge-only CTE: strip WHERE?/AND? and SELECT DISTINCT only required join keys
			string bridge_sql = BuildBridgePartCteSql(context, meta, meta.sql, dedup_keys);
			with_os << "    " << meta.cte_name << " AS (\n        " << bridge_sql << "\n    )";
		}
	}

	// Build composed FROM + JOIN chain
	std::ostringstream from_os;
	from_os << "FROM " << ("part_" + plan.root_part);
	for (const auto &oj : plan.ordered_joins) {
		from_os << "\n" << oj.join_type << " JOIN part_" << oj.to_part << " ON (" << oj.on_sql << ")";
	}
	const string from_join_sql = from_os.str();

	// Build outer SELECT
	const SelectedOuterColumns outer_cols = CollectSelectedOuterColumns(parts_meta, selected_indices);
	string outer_sql;
	if (combine_sql.has_value() && !combine_sql->empty()) {
		const string expanded_combine =
		    ExpandWildcardsInText(*combine_sql, outer_cols.dim_list_sql, outer_cols.metric_list_sql,
		                          outer_cols.period_list_sql, outer_cols.all_cols_list_sql);
		DecideParsedTemplate parsed_combine = ParseDecideTemplate(context, expanded_combine);
		if (!parsed_combine.statement || !parsed_combine.statement->node ||
		    parsed_combine.statement->node->type != QueryNodeType::SELECT_NODE) {
			throw InvalidInputException("COMBINE clause must be a single SELECT statement");
		}
		auto &sn = parsed_combine.statement->node->Cast<SelectNode>();
		if (!sn.cte_map.map.empty()) {
			throw InvalidInputException("COMBINE clause cannot contain a WITH CTE");
		}
		bool ast_replaced = false;
		for (auto &expr : sn.select_list) {
			if (ReplaceWildcardSentinelInExpr(expr, context, outer_cols.dim_list_sql, outer_cols.metric_list_sql,
			                                  outer_cols.period_list_sql, outer_cols.all_cols_list_sql)) {
				ast_replaced = true;
			}
		}
		if (sn.where_clause &&
		    ReplaceWildcardSentinelInExpr(sn.where_clause, context, outer_cols.dim_list_sql, outer_cols.metric_list_sql,
		                                  outer_cols.period_list_sql, outer_cols.all_cols_list_sql)) {
			ast_replaced = true;
		}
		if (sn.having &&
		    ReplaceWildcardSentinelInExpr(sn.having, context, outer_cols.dim_list_sql, outer_cols.metric_list_sql,
		                                  outer_cols.period_list_sql, outer_cols.all_cols_list_sql)) {
			ast_replaced = true;
		}
		for (auto &mod : sn.modifiers) {
			if (mod && mod->type == ResultModifierType::ORDER_MODIFIER) {
				auto &om = mod->Cast<OrderModifier>();
				for (auto &ord : om.orders) {
					if (ord.expression &&
					    ReplaceWildcardSentinelInExpr(ord.expression, context, outer_cols.dim_list_sql,
					                                  outer_cols.metric_list_sql, outer_cols.period_list_sql,
					                                  outer_cols.all_cols_list_sql)) {
						ast_replaced = true;
					}
				}
			}
		}
		if (!sn.from_table || sn.from_table->type == TableReferenceType::EMPTY_FROM) {
			if (ast_replaced || expanded_combine.find(SENTINEL_SLOT_WILDCARD) != string::npos) {
				auto from_stmts = duckdb_compat::ParseStatements(context, "SELECT 1 " + from_join_sql);
				if (from_stmts.size() == 1 && from_stmts[0]->type == StatementType::SELECT_STATEMENT) {
					auto &fsel = from_stmts[0]->Cast<SelectStatement>();
					if (fsel.node && fsel.node->type == QueryNodeType::SELECT_NODE) {
						sn.from_table = std::move(fsel.node->Cast<SelectNode>().from_table);
					}
				}
				outer_sql = parsed_combine.statement->ToString();
			} else {
				outer_sql = InsertFromClauseIntoCombineSql(expanded_combine, from_join_sql);
			}
		} else {
			outer_sql = ast_replaced ? parsed_combine.statement->ToString() : expanded_combine;
		}
	} else {
		outer_sql = BuildAutoOuterSelect(outer_cols, from_join_sql);
	}

	plan.composed_template_sql = with_os.str() + "\n" + outer_sql;
	return plan;
}

} // namespace anofox
} // namespace duckdb
