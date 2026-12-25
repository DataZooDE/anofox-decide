#pragma once

// Parsed-AST accessors that compile unchanged on DuckDB 1.5.6 (public string
// members) and 2.0 (private members behind Identifier-returning accessors).
//
// Every helper selects the overload by the *shape* of the type: the `int`
// overload names the 2.0 accessor and drops out through SFINAE on 1.5.6, where
// the `long` overload takes over. There is no DuckDB version macro in here and
// there must not be one: community-extensions builds the same tree against
// several DuckDB lines, and a version check breaks on the next one.
//
// Include this from .cpp files only.

#include "duckdb/common/string.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/parser/common_table_expression_info.hpp"
#include "duckdb/parser/expression/columnref_expression.hpp"
#include "duckdb/parser/expression/conjunction_expression.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/expression/function_expression.hpp"
#include "duckdb/parser/expression/subquery_expression.hpp"
#include "duckdb/parser/parser_options.hpp"
#include "duckdb/parser/query_node/set_operation_node.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb/parser/tableref/basetableref.hpp"
#include "duckdb_compat.hpp"

#include <utility>

namespace duckdb {
namespace anofox {

namespace ast_compat_detail {

// --- FunctionExpression ------------------------------------------------------

template <class FN>
auto FnName(const FN &fn, int) -> decltype(duckdb_compat::Str(fn.FunctionName())) {
	return duckdb_compat::Str(fn.FunctionName());
}
template <class FN>
string FnName(const FN &fn, long) {
	return duckdb_compat::Str(fn.function_name);
}

template <class FN>
auto FnChildren(const FN &fn, int) -> decltype(fn.Children()) {
	return fn.Children();
}
template <class FN>
auto FnChildren(const FN &fn, long) -> decltype((fn.children)) {
	return fn.children;
}

//! Mutable children of any expression that has them (FUNCTION, CONJUNCTION).
template <class EXPR>
auto ChildrenMut(EXPR &e, int) -> decltype(e.ChildrenMutable()) {
	return e.ChildrenMutable();
}
template <class EXPR>
auto ChildrenMut(EXPR &e, long) -> decltype((e.children)) {
	return e.children;
}

template <class ARG>
auto TakeArg(ARG &arg, int) -> decltype(std::move(arg.GetExpressionMutable())) {
	return std::move(arg.GetExpressionMutable());
}
template <class ARG>
auto TakeArg(ARG &arg, long) -> decltype(std::move(arg)) {
	return std::move(arg);
}

template <class FN>
auto FnDistinct(const FN &fn, int) -> decltype(fn.Distinct()) {
	return fn.Distinct();
}
template <class FN>
auto FnDistinct(const FN &fn, long) -> decltype(fn.distinct) {
	return fn.distinct;
}

// --- Aliases, constants, column references -----------------------------------

template <class EXPR>
auto SetAlias(EXPR &e, const string &alias, int)
    -> decltype(e.SetAlias(duckdb_compat::IdentifierType(alias)), void()) {
	e.SetAlias(duckdb_compat::IdentifierType(alias));
}
template <class EXPR>
auto SetAlias(EXPR &e, const string &alias, long) -> decltype(e.alias = alias, void()) {
	e.alias = alias;
}

template <class CE>
auto ConstValue(const CE &ce, int) -> decltype(ce.GetLiteral().ToValue()) {
	return ce.GetLiteral().ToValue();
}
template <class CE>
auto ConstValue(const CE &ce, long) -> decltype(ce.value) {
	return ce.value;
}

template <class CR>
auto ColumnNames(const CR &cr, int) -> decltype(cr.ColumnNames()) {
	return cr.ColumnNames();
}
template <class CR>
auto ColumnNames(const CR &cr, long) -> decltype((cr.column_names)) {
	return cr.column_names;
}

// --- BaseTableRef ------------------------------------------------------------

struct TableNameParts {
	string catalog;
	string schema;
	string name;
};

template <class BT>
auto TableParts(const BT &bt, int) -> decltype((void)bt.GetQualifiedName().Name(), TableNameParts()) {
	const auto &qn = bt.GetQualifiedName();
	TableNameParts out;
	out.catalog = duckdb_compat::Str(qn.Catalog());
	out.schema = duckdb_compat::Str(qn.Schema());
	out.name = duckdb_compat::Str(qn.Name());
	return out;
}
template <class BT>
auto TableParts(const BT &bt, long) -> decltype((void)bt.table_name, TableNameParts()) {
	TableNameParts out;
	out.catalog = bt.catalog_name;
	out.schema = bt.schema_name;
	out.name = bt.table_name;
	return out;
}

template <class BT>
auto SetTableName(BT &bt, const string &name, int)
    -> decltype(bt.SetTable(duckdb_compat::IdentifierType(name)), void()) {
	bt.SetTable(duckdb_compat::IdentifierType(name));
}
template <class BT>
auto SetTableName(BT &bt, const string &name, long) -> decltype(bt.table_name = name, void()) {
	bt.table_name = name;
}

// --- Nested query nodes ------------------------------------------------------

template <class CTE>
auto CteNode(CTE &cte, int) -> decltype(cte.query_node.get()) {
	return cte.query_node.get();
}
template <class CTE>
auto CteNode(CTE &cte, long) -> decltype(cte.query->node.get()) {
	return cte.query ? cte.query->node.get() : nullptr;
}

template <class SUBQ>
auto SubqueryStmt(SUBQ &s, int) -> decltype(s.SubqueryMutable().get()) {
	return s.SubqueryMutable().get();
}
template <class SUBQ>
auto SubqueryStmt(SUBQ &s, long) -> decltype(s.subquery.get()) {
	return s.subquery.get();
}

//! 2.0 set operations are n-ary (`children`), 1.5.6 ones binary (`left`/`right`).
template <class S, class Fn>
auto SetOpChildren(S &s, Fn &&fn, int) -> decltype((s.children), void()) {
	for (auto &ch : s.children) {
		fn(ch.get());
	}
}
template <class S, class Fn>
auto SetOpChildren(S &s, Fn &&fn, long) -> decltype((s.left), void()) {
	fn(s.left.get());
	fn(s.right.get());
}

template <class P>
auto BuiltinOptions(int) -> decltype(P::Builtin()) {
	return P::Builtin();
}
template <class P>
P BuiltinOptions(long) {
	return P();
}

} // namespace ast_compat_detail

using ast_compat_detail::TableNameParts;

//! Identifier (2.0) or string (1.5.6) -> string.
template <class ID>
string IdToStr(const ID &id) {
	return duckdb_compat::Str(id);
}

inline ParserOptions MakeBuiltinParserOptions() {
	return ast_compat_detail::BuiltinOptions<ParserOptions>(0);
}

// --- FunctionExpression ------------------------------------------------------

inline string GetFnName(const FunctionExpression &fn) {
	return ast_compat_detail::FnName(fn, 0);
}
//! Elements are FunctionArgument on 2.0 and unique_ptr<ParsedExpression> on
//! 1.5.6; read them through ExprPtrOf / DerefExpr / IdToStr(GetExprAlias(..)).
inline auto GetFnChildren(const FunctionExpression &fn) -> decltype(ast_compat_detail::FnChildren(fn, 0)) {
	return ast_compat_detail::FnChildren(fn, 0);
}
inline auto GetFnChildrenMut(FunctionExpression &fn) -> decltype(ast_compat_detail::ChildrenMut(fn, 0)) {
	return ast_compat_detail::ChildrenMut(fn, 0);
}
inline auto GetConjChildrenMut(ConjunctionExpression &c) -> decltype(ast_compat_detail::ChildrenMut(c, 0)) {
	return ast_compat_detail::ChildrenMut(c, 0);
}
inline bool IsFnDistinct(const FunctionExpression &fn) {
	return ast_compat_detail::FnDistinct(fn, 0);
}

inline const ParsedExpression *ExprPtrOf(const ParsedExpression &e) {
	return &e;
}
inline const ParsedExpression *ExprPtrOf(const unique_ptr<ParsedExpression> &e) {
	return e.get();
}
inline const ParsedExpression &DerefExpr(const ParsedExpression &e) {
	return e;
}
inline const ParsedExpression &DerefExpr(const unique_ptr<ParsedExpression> &e) {
	return *e;
}

inline vector<const ParsedExpression *> GetFnChildPtrs(const FunctionExpression &fn) {
	vector<const ParsedExpression *> out;
	for (const auto &c : GetFnChildren(fn)) {
		out.push_back(ExprPtrOf(c));
	}
	return out;
}

template <class ARG>
unique_ptr<ParsedExpression> TakeFnArgExpr(ARG &arg) {
	return ast_compat_detail::TakeArg(arg, 0);
}
//! Moves all argument expressions out of `fn`.
inline vector<unique_ptr<ParsedExpression>> TakeFnChildExprs(FunctionExpression &fn) {
	vector<unique_ptr<ParsedExpression>> out;
	for (auto &c : GetFnChildrenMut(fn)) {
		out.push_back(TakeFnArgExpr(c));
	}
	return out;
}

// --- Aliases, constants, column references -----------------------------------

inline string GetExprAlias(const ParsedExpression &e) {
	return duckdb_compat::Str(e.GetAlias());
}
inline string GetExprAlias(const unique_ptr<ParsedExpression> &e) {
	return e ? GetExprAlias(*e) : string();
}
inline void SetExprAlias(ParsedExpression &e, const string &alias) {
	ast_compat_detail::SetAlias(e, alias, 0);
}

inline Value GetConstValue(const ConstantExpression &ce) {
	return ast_compat_detail::ConstValue(ce, 0);
}
//! The constant as text, with NULL as the empty string.
inline string GetConstString(const ConstantExpression &ce) {
	const Value v = GetConstValue(ce);
	return v.IsNull() ? string() : v.ToString();
}

inline vector<string> GetColumnNameStrings(const ColumnRefExpression &cr) {
	vector<string> out;
	for (const auto &c : ast_compat_detail::ColumnNames(cr, 0)) {
		out.push_back(IdToStr(c));
	}
	return out;
}

// --- Table references --------------------------------------------------------

//! Catalog/schema/name as written in the query; unwritten parts are empty.
inline TableNameParts GetBaseTableParts(const BaseTableRef &bt) {
	return ast_compat_detail::TableParts(bt, 0);
}
inline string GetBaseTableName(const BaseTableRef &bt) {
	return GetBaseTableParts(bt).name;
}
//! `catalog.schema.name`, unquoted, without the parts that were not written.
inline string GetBaseTableFull(const BaseTableRef &bt) {
	const auto parts = GetBaseTableParts(bt);
	string full;
	if (!parts.catalog.empty()) {
		full += parts.catalog + ".";
	}
	if (!parts.schema.empty()) {
		full += parts.schema + ".";
	}
	return full + parts.name;
}
inline void SetBaseTableName(BaseTableRef &bt, const string &name) {
	ast_compat_detail::SetTableName(bt, name, 0);
}
template <class TR>
string GetTableAlias(const TR &tr) {
	return IdToStr(tr.alias);
}

// --- Nested query nodes ------------------------------------------------------

inline QueryNode *GetCteNodeMut(CommonTableExpressionInfo &cte) {
	return ast_compat_detail::CteNode(cte, 0);
}
inline SelectStatement *GetSubqueryStmtMut(SubqueryExpression &e) {
	return ast_compat_detail::SubqueryStmt(e, 0);
}
//! Calls fn(QueryNode *) for every branch of a UNION / INTERSECT / EXCEPT.
template <class Fn>
void ForEachSetOpChildMut(SetOperationNode &s, Fn &&fn) {
	ast_compat_detail::SetOpChildren(s, std::forward<Fn>(fn), 0);
}
//! Calls fn(const QueryNode *) for every branch.
template <class Fn>
void ForEachSetOpChild(const SetOperationNode &s, Fn &&fn) {
	ast_compat_detail::SetOpChildren(s, std::forward<Fn>(fn), 0);
}

} // namespace anofox
} // namespace duckdb
