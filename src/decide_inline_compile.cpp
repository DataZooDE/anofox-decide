#include "decide_inline_compile.hpp"
#include "decide_check.hpp"
#include "decide_join.hpp"

#include "decide_peg_dialect.hpp"
#include "decide_provider.hpp"
#include "decide_remote.hpp"
#include "decide_sql_catalog.hpp"
#include "decide_sql_literals.hpp"
#include "decide_stats.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/parser/expression/between_expression.hpp"
#include "duckdb/parser/expression/cast_expression.hpp"
#include "duckdb/parser/expression/columnref_expression.hpp"
#include "duckdb/parser/expression/comparison_expression.hpp"
#include "duckdb/parser/expression/conjunction_expression.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/expression/function_expression.hpp"
#include "duckdb/parser/expression/operator_expression.hpp"
#include "duckdb/parser/expression/subquery_expression.hpp"
#include "duckdb/parser/keyword_helper.hpp"
#include "duckdb/parser/parsed_expression_iterator.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/query_node/select_node.hpp"
#include "duckdb/parser/query_node/set_operation_node.hpp"
#include "duckdb/parser/result_modifier.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb/parser/tableref/basetableref.hpp"
#include "duckdb/parser/tableref/joinref.hpp"
#include "duckdb/parser/tableref/subqueryref.hpp"
#include "duckdb/parser/tableref/table_function_ref.hpp"
#include "duckdb_compat.hpp"
#include "yyjson.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace duckdb {
namespace anofox {

namespace {
using namespace duckdb_yyjson;

constexpr const char *SENTINEL_INLINE_DECIDE = "__anofox_inline_decide";
constexpr const char *HOLE_PLACEHOLDER_PREFIX = "__anofox_inline_hole_";
constexpr idx_t MAX_STRUCTURED_CANDIDATES_PER_HOLE = 24;
constexpr idx_t MAX_COLUMN_CHOICES_PER_NODE = 32;

// Shape-based SFINAE helpers for DuckDB 1.5.6 vs 2.0 AST compatibility.
template <class ID>
auto InlineIdToStrImpl(const ID &id, int) -> decltype(id.GetIdentifierName()) {
	return id.GetIdentifierName();
}
inline const string &InlineIdToStrImpl(const string &id, long) {
	return id;
}
template <class ID>
string InlineIdToStr(const ID &id) {
	return InlineIdToStrImpl(id, 0);
}

template <class P = ParserOptions>
auto MakeBuiltinParserOptionsImpl(int) -> decltype(P::Builtin()) {
	return P::Builtin();
}
template <class P = ParserOptions>
P MakeBuiltinParserOptionsImpl(long) {
	return P();
}
inline ParserOptions MakeBuiltinParserOptions() {
	return MakeBuiltinParserOptionsImpl(0);
}

inline duckdb_compat::IdentifierType MakeCompatIdent(const string &s) {
	return duckdb_compat::IdentifierType(s);
}

inline unique_ptr<ParsedExpression> MakeStringConstExpr(const string &s) {
	return duckdb_compat::ParsedConstant(Value(s));
}

template <class FN>
auto InlineGetFnNameImpl(const FN &fn, int) -> decltype(fn.FunctionName().GetIdentifierName()) {
	return fn.FunctionName().GetIdentifierName();
}
template <class FN>
auto InlineGetFnNameImpl(const FN &fn, long) -> decltype(fn.function_name) {
	return fn.function_name;
}
string InlineGetFnName(const FunctionExpression &fn) {
	return InlineGetFnNameImpl(fn, 0);
}

template <class FN>
auto InlineGetFnChildrenImpl(const FN &fn, int) -> decltype(fn.Children()) {
	return fn.Children();
}
template <class FN>
auto InlineGetFnChildrenImpl(const FN &fn, long) -> decltype((fn.children)) {
	return fn.children;
}
auto InlineGetFnChildren(const FunctionExpression &fn) -> decltype(InlineGetFnChildrenImpl(fn, 0)) {
	return InlineGetFnChildrenImpl(fn, 0);
}

template <class FN>
auto InlineGetFnChildrenMutImpl(FN &fn, int) -> decltype(fn.ChildrenMutable()) {
	return fn.ChildrenMutable();
}
template <class FN>
auto InlineGetFnChildrenMutImpl(FN &fn, long) -> decltype((fn.children)) {
	return fn.children;
}
auto InlineGetFnChildrenMut(FunctionExpression &fn) -> decltype(InlineGetFnChildrenMutImpl(fn, 0)) {
	return InlineGetFnChildrenMutImpl(fn, 0);
}

inline const ParsedExpression *InlineExprPtrOf(const ParsedExpression &e) {
	return &e;
}
inline const ParsedExpression *InlineExprPtrOf(const unique_ptr<ParsedExpression> &e) {
	return e.get();
}

template <class ARG>
auto InlineTakeFnArgExprImpl(ARG &arg, int) -> decltype(std::move(arg.GetExpressionMutable())) {
	return std::move(arg.GetExpressionMutable());
}
template <class ARG>
auto InlineTakeFnArgExprImpl(ARG &arg, long) -> decltype(std::move(arg)) {
	return std::move(arg);
}
template <class ARG>
unique_ptr<ParsedExpression> InlineTakeFnArgExpr(ARG &arg) {
	return InlineTakeFnArgExprImpl(arg, 0);
}

template <class E>
auto InlineGetExprAliasImpl(const E &e, int) -> decltype((void)e.GetAlias().GetIdentifierName(), string()) {
	return e.GetAlias().empty() ? string() : e.GetAlias().GetIdentifierName();
}
template <class E>
auto InlineGetExprAliasImpl(const E &e, long) -> decltype((void)e.GetAlias(), string()) {
	return e.GetAlias();
}
string InlineGetExprAlias(const ParsedExpression &e) {
	return InlineGetExprAliasImpl(e, 0);
}
inline string InlineGetExprAlias(const unique_ptr<ParsedExpression> &e) {
	return e ? InlineGetExprAlias(*e) : string();
}

template <class E>
auto InlineSetExprAliasImpl(E &e, const string &a, int) -> decltype(e.SetAlias(MakeCompatIdent(a)), void()) {
	if (!a.empty()) {
		e.SetAlias(MakeCompatIdent(a));
	}
}
template <class E>
auto InlineSetExprAliasImpl(E &e, const string &a, long) -> decltype(e.alias = a, void()) {
	if (!a.empty()) {
		e.alias = a;
	}
}
void InlineSetExprAlias(ParsedExpression &e, const string &a) {
	InlineSetExprAliasImpl(e, a, 0);
}

template <class BT>
auto InlineGetTableNameImpl(const BT &bt, int) -> decltype(bt.GetQualifiedName().Name().GetIdentifierName()) {
	return bt.GetQualifiedName().Name().GetIdentifierName();
}
template <class BT>
auto InlineGetTableNameImpl(const BT &bt, long) -> decltype(bt.table_name) {
	return bt.table_name;
}

template <class BT>
auto InlineGetSchemaNameImpl(const BT &bt, int) -> decltype((void)bt.GetQualifiedName().Schema(), string()) {
	const auto &s = bt.GetQualifiedName().Schema();
	return s.empty() ? string() : s.GetIdentifierName();
}
template <class BT>
auto InlineGetSchemaNameImpl(const BT &bt, long) -> decltype(bt.schema_name) {
	return bt.schema_name;
}

template <class BT>
auto InlineGetCatalogNameImpl(const BT &bt, int) -> decltype((void)bt.GetQualifiedName().Catalog(), string()) {
	const auto &c = bt.GetQualifiedName().Catalog();
	return c.empty() ? string() : c.GetIdentifierName();
}
template <class BT>
auto InlineGetCatalogNameImpl(const BT &bt, long) -> decltype(bt.catalog_name) {
	return bt.catalog_name;
}

template <class TR>
string InlineGetTableAlias(const TR &tr) {
	return InlineIdToStr(tr.alias);
}

vector<unique_ptr<ParsedExpression>> InlineTakeFnChildExprs(FunctionExpression &fn) {
	vector<unique_ptr<ParsedExpression>> out;
	for (auto &c : InlineGetFnChildrenMut(fn)) {
		out.push_back(InlineTakeFnArgExpr(c));
	}
	return out;
}

template <class C>
auto InlineExtractConstValueImpl(const C &c, int) -> decltype(c.GetLiteral().ToValue()) {
	return c.GetLiteral().ToValue();
}
template <class C>
auto InlineExtractConstValueImpl(const C &c, long) -> decltype(c.value) {
	return c.value;
}
Value InlineExtractConstValue(const ConstantExpression &c) {
	return InlineExtractConstValueImpl(c, 0);
}

template <class SUBQ>
auto InlineGetSubqueryStmtImpl(SUBQ &s, int) -> decltype(s.SubqueryMutable().get()) {
	return s.SubqueryMutable().get();
}
template <class SUBQ>
auto InlineGetSubqueryStmtImpl(SUBQ &s, long) -> decltype(s.subquery.get()) {
	return s.subquery.get();
}

template <class CTE>
auto InlineGetCteNodeImpl(CTE &cte, int) -> decltype(cte.query_node.get()) {
	return cte.query_node.get();
}
template <class CTE>
auto InlineGetCteNodeImpl(CTE &cte, long) -> decltype(cte.query ? cte.query->node.get() : nullptr) {
	return cte.query ? cte.query->node.get() : nullptr;
}

string ExtractConstStringOrEmpty(const ParsedExpression *expr) {
	if (!expr || expr->GetExpressionType() != ExpressionType::VALUE_CONSTANT) {
		return string();
	}
	auto v = InlineExtractConstValue(expr->Cast<ConstantExpression>());
	return v.IsNull() ? string() : v.ToString();
}

bool IsNullConstant(const ParsedExpression *expr) {
	if (!expr || expr->GetExpressionType() != ExpressionType::VALUE_CONSTANT) {
		return false;
	}
	return InlineExtractConstValue(expr->Cast<ConstantExpression>()).IsNull();
}

string EscapeSqlLiteral(const string &val) {
	string out = "'";
	for (char ch : val) {
		if (ch == '\'') {
			out += "''";
		} else if (static_cast<unsigned char>(ch) >= 0x20) {
			out += ch;
		}
	}
	out += "'";
	return out;
}

string SanitizeLiteralForQuestion(const string &val) {
	string out;
	out.reserve(std::min<size_t>(val.size(), 40));
	for (char ch : val) {
		if (out.size() >= 40) {
			break;
		}
		unsigned char uch = static_cast<unsigned char>(ch);
		if (uch >= 0x20 && uch != '\x7f') {
			out += ch;
		}
	}
	StringUtil::Trim(out);
	return out;
}

string QuoteIdentIfNeeded(const string &ident) {
	if (ident.empty()) {
		return "\"\"";
	}
	return KeywordHelper::WriteOptionallyQuoted(ident);
}

unique_ptr<ParsedExpression> MakeColumnRefExpr(const string &qualifier, const string &col_name) {
	if (qualifier.empty()) {
		return make_uniq<ColumnRefExpression>(MakeCompatIdent(col_name));
	}
	return make_uniq<ColumnRefExpression>(MakeCompatIdent(col_name), MakeCompatIdent(qualifier));
}

unique_ptr<ParsedExpression> ParseSingleExpressionSql(const string &expr_sql) {
	Parser parser(MakeBuiltinParserOptions());
	parser.ParseQuery("SELECT " + expr_sql);
	if (parser.statements.size() != 1 || parser.statements[0]->type != StatementType::SELECT_STATEMENT) {
		throw InvalidInputException("decide_compile_sql: failed to parse compiled expression '%s'", expr_sql);
	}
	auto &stmt = parser.statements[0]->Cast<SelectStatement>();
	auto &node = stmt.node->Cast<SelectNode>();
	if (node.select_list.size() != 1) {
		throw InvalidInputException("decide_compile_sql: expected single compiled expression, got %llu in '%s'",
		                            static_cast<unsigned long long>(node.select_list.size()), expr_sql);
	}
	return std::move(node.select_list[0]);
}

enum class HolePosition : uint8_t {
	STANDALONE_PREDICATE,
	SCORING_EXPR,
	PROJECTION_OR_GROUP_INTENT
};

struct InlineDecideHole {
	idx_t hole_id = 0;
	idx_t node_id = 0;
	HolePosition position = HolePosition::SCORING_EXPR;
	string kind; // "binary", "choice", "score"
	string prompt;
	unique_ptr<ParsedExpression> on_expr;
	vector<unique_ptr<ParsedExpression>> option_exprs;
	vector<string> option_strings;
	string model_override;
	bool local_only_override = false;
	bool has_local_only_override = false;
};

struct FromRelationBinding {
	string qualifier;
	DecideSqlRelation relation;
};

struct ColumnCandidate {
	string qualifier;
	DecideSqlColumn column;
	string qualified_sql;
	string description;
};

struct StructuredCandidate {
	string col_key; // qualifier.column
	string sql_expr;
	string human_desc;
};

struct SelectNodeContext {
	idx_t node_id = 0;
	vector<FromRelationBinding> bindings;
	vector<ColumnCandidate> columns;
};

template <class S, class Fn>
auto ForEachSetOpChildImpl(const S &s, Fn &&fn, int) -> decltype((s.children), void()) {
	for (const auto &ch : s.children) {
		fn(ch.get());
	}
}
template <class S, class Fn>
auto ForEachSetOpChildImpl(const S &s, Fn &&fn, long) -> decltype((s.left), void()) {
	fn(s.left.get());
	fn(s.right.get());
}
template <class S, class Fn>
auto ForEachSetOpChildMutImpl(S &s, Fn &&fn, int) -> decltype((s.children), void()) {
	for (auto &ch : s.children) {
		fn(ch.get());
	}
}
template <class S, class Fn>
auto ForEachSetOpChildMutImpl(S &s, Fn &&fn, long) -> decltype((s.left), void()) {
	fn(s.left.get());
	fn(s.right.get());
}

bool ContainsInlineSentinelInNode(const QueryNode *node);

bool ContainsInlineSentinelInExpr(const ParsedExpression *expr) {
	if (!expr) {
		return false;
	}
	if (expr->GetExpressionType() == ExpressionType::FUNCTION) {
		const auto &fn = expr->Cast<FunctionExpression>();
		if (StringUtil::CIEquals(InlineGetFnName(fn), SENTINEL_INLINE_DECIDE)) {
			return true;
		}
	}
	if (expr->GetExpressionType() == ExpressionType::SUBQUERY) {
		auto &sub_expr = const_cast<SubqueryExpression &>(expr->Cast<SubqueryExpression>());
		auto *sub_stmt = InlineGetSubqueryStmtImpl(sub_expr, 0);
		if (sub_stmt && ContainsInlineSentinelInNode(sub_stmt->node.get())) {
			return true;
		}
	}
	bool found = false;
	ParsedExpressionIterator::EnumerateChildren(*expr, [&](const ParsedExpression &child) {
		if (!found && ContainsInlineSentinelInExpr(&child)) {
			found = true;
		}
	});
	return found;
}

bool ContainsInlineSentinelInTableRef(const TableRef *ref) {
	if (!ref) {
		return false;
	}
	if (ref->type == TableReferenceType::SUBQUERY) {
		const auto &sr = ref->Cast<SubqueryRef>();
		return sr.subquery && ContainsInlineSentinelInNode(sr.subquery->node.get());
	}
	if (ref->type == TableReferenceType::JOIN) {
		const auto &jr = ref->Cast<JoinRef>();
		return ContainsInlineSentinelInTableRef(jr.left.get()) || ContainsInlineSentinelInTableRef(jr.right.get());
	}
	return false;
}

bool ContainsInlineSentinelInNode(const QueryNode *node) {
	if (!node) {
		return false;
	}
	if (node->type == QueryNodeType::SELECT_NODE) {
		const auto &sn = node->Cast<SelectNode>();
		for (const auto &e : sn.select_list) {
			if (ContainsInlineSentinelInExpr(e.get())) {
				return true;
			}
		}
		if (ContainsInlineSentinelInExpr(sn.where_clause.get()) || ContainsInlineSentinelInExpr(sn.having.get()) ||
		    ContainsInlineSentinelInExpr(sn.qualify.get())) {
			return true;
		}
		for (const auto &g : sn.groups.group_expressions) {
			if (ContainsInlineSentinelInExpr(g.get())) {
				return true;
			}
		}
		for (const auto &mod : sn.modifiers) {
			if (mod->type == ResultModifierType::ORDER_MODIFIER) {
				const auto &om = mod->Cast<OrderModifier>();
				for (const auto &o : om.orders) {
					if (ContainsInlineSentinelInExpr(o.expression.get())) {
						return true;
					}
				}
			}
		}
	} else if (node->type == QueryNodeType::SET_OPERATION_NODE) {
		const auto &setop = node->Cast<SetOperationNode>();
		bool found = false;
		ForEachSetOpChildImpl(setop, [&](const QueryNode *ch) {
			if (!found && ContainsInlineSentinelInNode(ch)) {
				found = true;
			}
		}, 0);
		return found;
	}
	return false;
}

void ExtractInlineHoleFromFunction(FunctionExpression &fn, idx_t hole_id, idx_t node_id, HolePosition pos,
                                   InlineDecideHole &out) {
	out.hole_id = hole_id;
	out.node_id = node_id;
	out.position = pos;

	vector<string> arg_aliases;
	for (const auto &c : InlineGetFnChildren(fn)) {
		arg_aliases.push_back(InlineGetExprAlias(c));
	}
	auto children = InlineTakeFnChildExprs(fn);
	if (children.size() < 2) {
		throw InvalidInputException("decide_compile_sql: malformed inline DECIDE sentinel");
	}
	out.kind = StringUtil::Lower(ExtractConstStringOrEmpty(children[0].get()));
	out.prompt = ExtractConstStringOrEmpty(children[1].get());
	if (out.kind != "binary" && out.kind != "choice" && out.kind != "score") {
		throw InvalidInputException("decide_compile_sql: unknown inline DECIDE kind '%s'", out.kind);
	}
	if (out.prompt.empty()) {
		throw InvalidInputException("decide_compile_sql: inline DECIDE prompt cannot be empty");
	}

	if (children.size() >= 3) {
		if (children[2] && !IsNullConstant(children[2].get())) {
			out.on_expr = std::move(children[2]);
		}
	}

	if (children.size() >= 4) {
		if (children[3] && !IsNullConstant(children[3].get())) {
			if (children[3]->GetExpressionType() == ExpressionType::FUNCTION) {
				auto &list_fn = children[3]->Cast<FunctionExpression>();
				auto list_children = InlineTakeFnChildExprs(list_fn);
				for (auto &opt_expr : list_children) {
					if (opt_expr) {
						string opt_str = opt_expr->GetExpressionType() == ExpressionType::VALUE_CONSTANT
						                     ? ExtractConstStringOrEmpty(opt_expr.get())
						                     : opt_expr->ToString();
						out.option_strings.push_back(opt_str);
						out.option_exprs.push_back(std::move(opt_expr));
					}
				}
			}
		}
	}

	// Named WITH (...) options in children[4..]
	for (idx_t i = 4; i < children.size(); i++) {
		string alias = i < arg_aliases.size() ? arg_aliases[i] : string();
		auto &val_expr = children[i];
		if (alias.empty() && val_expr) {
			alias = InlineGetExprAlias(*val_expr);
		}
		const auto key = StringUtil::Lower(alias);
		if (key == "model" && val_expr) {
			out.model_override = ExtractConstStringOrEmpty(val_expr.get());
		} else if (key == "local_only" && val_expr && val_expr->GetExpressionType() == ExpressionType::VALUE_CONSTANT) {
			auto v = InlineExtractConstValue(val_expr->Cast<ConstantExpression>());
			if (!v.IsNull()) {
				out.local_only_override = BooleanValue::Get(v.DefaultCastAs(LogicalType::BOOLEAN));
				out.has_local_only_override = true;
			}
		}
	}

	if ((out.kind == "choice" || out.kind == "score") && out.option_strings.size() < 2) {
		throw InvalidInputException("decide_compile_sql: DECIDE %s requires at least 2 options",
		                            StringUtil::Upper(out.kind));
	}
	// Keep STANDALONE_PREDICATE when ON <expr> is set in predicate position (compiles to probability(...) >= 0.5).
	// Flip PROJECTION_OR_GROUP_INTENT to SCORING_EXPR when ON <expr> is set so SELECT DECIDE '...' ON col emits
	// anofox_decide_probability(col, '...'), not bare col.
	if (out.on_expr && out.position == HolePosition::PROJECTION_OR_GROUP_INTENT) {
		out.position = HolePosition::SCORING_EXPR;
	}
	if ((out.kind == "choice" || out.kind == "score") && out.position != HolePosition::SCORING_EXPR) {
		out.position = HolePosition::SCORING_EXPR;
	}
}

void CollectAndReplaceHolesInExpr(unique_ptr<ParsedExpression> &expr, idx_t node_id, bool in_predicate_root,
                                  bool in_comparison_or_func, vector<InlineDecideHole> &holes) {
	if (!expr) {
		return;
	}
	if (expr->GetExpressionType() == ExpressionType::FUNCTION) {
		auto &fn = expr->Cast<FunctionExpression>();
		if (StringUtil::CIEquals(InlineGetFnName(fn), SENTINEL_INLINE_DECIDE)) {
			HolePosition pos = HolePosition::SCORING_EXPR;
			if (in_predicate_root && !in_comparison_or_func) {
				pos = HolePosition::STANDALONE_PREDICATE;
			} else if (!in_predicate_root && !in_comparison_or_func) {
				pos = HolePosition::PROJECTION_OR_GROUP_INTENT;
			}
			InlineDecideHole hole;
			idx_t hid = holes.size();
			ExtractInlineHoleFromFunction(fn, hid, node_id, pos, hole);
			const string alias = InlineGetExprAlias(*expr);
			holes.push_back(std::move(hole));
			auto placeholder = make_uniq<FunctionExpression>(
			    MakeCompatIdent(HOLE_PLACEHOLDER_PREFIX + std::to_string(hid)),
			    vector<unique_ptr<ParsedExpression>> {});
			InlineSetExprAlias(*placeholder, alias);
			expr = std::move(placeholder);
			return;
		}
	}

	bool child_in_comp_or_func = in_comparison_or_func;
	bool child_in_pred_root = in_predicate_root;
	auto etype = expr->GetExpressionType();
	if (etype == ExpressionType::CONJUNCTION_AND || etype == ExpressionType::CONJUNCTION_OR ||
	    etype == ExpressionType::OPERATOR_NOT) {
		// Preserve predicate root status across boolean connectives.
	} else if (etype == ExpressionType::SUBQUERY) {
		// Subqueries have their own SelectNode; handled at QueryNode level.
	} else {
		child_in_comp_or_func = true;
	}

	ParsedExpressionIterator::EnumerateChildren(*expr, [&](unique_ptr<ParsedExpression> &child) {
		CollectAndReplaceHolesInExpr(child, node_id, child_in_pred_root, child_in_comp_or_func, holes);
	});
}

void CollectFromBindings(ClientContext &context, const TableRef *ref, const DecideSqlOptions &options,
                         const unordered_map<string, DecideSqlRelation> &cte_rels,
                         vector<FromRelationBinding> &bindings, vector<string> &referenced_tables,
                         unordered_set<string> &seen_tables) {
	if (!ref) {
		return;
	}
	if (ref->type == TableReferenceType::BASE_TABLE) {
		const auto &bt = ref->Cast<BaseTableRef>();
		DecideSqlScope s = options.scope;
		s.tables.clear();
		const string tbl_name = InlineGetTableNameImpl(bt, 0);
		const string sch_name = InlineGetSchemaNameImpl(bt, 0);
		const string cat_name = InlineGetCatalogNameImpl(bt, 0);
		const string tbl_alias = InlineGetTableAlias(bt);
		if (!sch_name.empty()) {
			s.schema = sch_name;
		}
		if (!cat_name.empty()) {
			s.catalog = cat_name;
		}
		// Check CTEs first
		auto cte_it = cte_rels.find(StringUtil::Lower(tbl_name));
		if (cte_it != cte_rels.end() && sch_name.empty() && cat_name.empty()) {
			FromRelationBinding b;
			b.qualifier = tbl_alias.empty() ? tbl_name : tbl_alias;
			b.relation = cte_it->second;
			bindings.push_back(std::move(b));
			if (seen_tables.insert(StringUtil::Lower(tbl_name)).second) {
				referenced_tables.push_back(tbl_name);
			}
			return;
		}

		s.tables.push_back(tbl_name);
		auto rels = DecideIntrospectCatalog(context, s);
		if (rels.empty()) {
			throw InvalidInputException("decide_compile_sql: table or view '%s' not found in catalog",
			                            bt.ToString());
		}
		auto rel = rels[0];
		if (!(options.sample_values_explicit && !options.scope.sample_values)) {
			DecidePopulateSampleValues(context, rel, options.scope.sample_limit > 0 ? options.scope.sample_limit : 25);
		}
		FromRelationBinding b;
		b.qualifier = tbl_alias.empty() ? rel.name : tbl_alias;
		if (seen_tables.insert(StringUtil::Lower(rel.display_name)).second) {
			referenced_tables.push_back(rel.display_name);
		}
		b.relation = std::move(rel);
		bindings.push_back(std::move(b));
	} else if (ref->type == TableReferenceType::JOIN) {
		const auto &jr = ref->Cast<JoinRef>();
		if (jr.condition && ContainsInlineSentinelInExpr(jr.condition.get())) {
			throw InvalidInputException(
			    "decide_compile_sql: inline DECIDE expressions are not supported inside JOIN ON conditions; "
			    "place them in WHERE or SELECT instead");
		}
		CollectFromBindings(context, jr.left.get(), options, cte_rels, bindings, referenced_tables, seen_tables);
		CollectFromBindings(context, jr.right.get(), options, cte_rels, bindings, referenced_tables, seen_tables);
	} else if (ref->type == TableReferenceType::SUBQUERY) {
		const auto &sr = ref->Cast<SubqueryRef>();
		const string sub_alias = InlineGetTableAlias(sr);
		DecideSqlRelation sub_rel;
		sub_rel.name = sub_alias.empty() ? "subquery" : sub_alias;
		sub_rel.display_name = sub_rel.name;
		sub_rel.qualified_sql = QuoteIdentIfNeeded(sub_rel.name);
		sub_rel.is_view = true;
		if (sr.subquery && sr.subquery->node && sr.subquery->node->type == QueryNodeType::SELECT_NODE) {
			const auto &sub_sn = sr.subquery->node->Cast<SelectNode>();
			for (const auto &expr : sub_sn.select_list) {
				DecideSqlColumn col;
				const string ealias = InlineGetExprAlias(*expr);
				col.name = ealias.empty() ? InlineIdToStr(expr->GetName()) : ealias;
				col.type_name = "ANY";
				col.category = "string";
				if (!col.name.empty()) {
					sub_rel.columns.push_back(std::move(col));
				}
			}
		}
		if (!sub_rel.columns.empty()) {
			FromRelationBinding b;
			b.qualifier = sub_rel.name;
			b.relation = std::move(sub_rel);
			bindings.push_back(std::move(b));
		}
	}
}

string HumanizeColumnDescription(const ColumnCandidate &cand) {
	string desc = cand.qualified_sql + " (" + cand.column.type_name;
	if (!cand.column.comment.empty()) {
		desc += ", " + cand.column.comment;
	} else if (cand.column.category == "string" && !cand.column.is_pk) {
		desc += ", text/prose column";
	}
	if (!cand.column.enum_values.empty()) {
		desc += ", enum: ";
		for (idx_t i = 0; i < cand.column.enum_values.size() && i < 6; i++) {
			if (i > 0) {
				desc += "/";
			}
			desc += cand.column.enum_values[i];
		}
	}
	desc += ")";
	return desc;
}

string InferNumericOperator(const DecideNumberCandidate &num, const string &prompt_lower) {
	string hint = StringUtil::Lower(num.context_hint);
	auto has_any = [&](const string &s, const vector<string> &needles) {
		for (const auto &n : needles) {
			if (s.find(n) != string::npos) {
				return true;
			}
		}
		return false;
	};
	if (has_any(hint, {">=", "at least", "min", "minimum", "not less"})) {
		return ">=";
	}
	if (has_any(hint, {"<=", "at most", "max", "maximum", "not more"})) {
		return "<=";
	}
	if (has_any(hint, {">", "over", "above", "more than", "greater than", "exceed", "higher than"})) {
		return ">";
	}
	if (has_any(hint, {"<", "under", "below", "less than", "fewer than", "lower than"})) {
		return "<";
	}
	if (has_any(prompt_lower, {"over " + StringUtil::Lower(num.raw), "above " + StringUtil::Lower(num.raw),
	                           "greater than " + StringUtil::Lower(num.raw)})) {
		return ">";
	}
	if (has_any(prompt_lower, {"at least " + StringUtil::Lower(num.raw)})) {
		return ">=";
	}
	if (has_any(prompt_lower, {"under " + StringUtil::Lower(num.raw), "below " + StringUtil::Lower(num.raw),
	                           "less than " + StringUtil::Lower(num.raw)})) {
		return "<";
	}
	return "=";
}

string OperatorToWords(const string &op) {
	if (op == ">") {
		return "is greater than";
	}
	if (op == ">=") {
		return "is at least";
	}
	if (op == "<") {
		return "is less than";
	}
	if (op == "<=") {
		return "is at most";
	}
	return "equals";
}

bool ContainsTokenCaseInsensitive(const string &haystack_lower, const string &needle) {
	if (needle.empty()) {
		return false;
	}
	string needle_lower = StringUtil::Lower(needle);
	auto pos = haystack_lower.find(needle_lower);
	while (pos != string::npos) {
		bool left_ok = (pos == 0) || !std::isalnum(static_cast<unsigned char>(haystack_lower[pos - 1]));
		size_t end = pos + needle_lower.size();
		bool right_ok = (end == haystack_lower.size()) || !std::isalnum(static_cast<unsigned char>(haystack_lower[end]));
		if (left_ok && right_ok) {
			return true;
		}
		pos = haystack_lower.find(needle_lower, pos + 1);
	}
	return false;
}

string StripCommasFromNumericLiteral(const string &raw) {
	string out;
	out.reserve(raw.size());
	for (char ch : raw) {
		if (ch != ',') {
			out += ch;
		}
	}
	return out;
}

vector<StructuredCandidate> BuildStructuredCandidates(const InlineDecideHole &hole, const SelectNodeContext &nctx,
                                                      const string &reference_date_iso) {
	vector<StructuredCandidate> out;
	auto literals = DecideExtractPromptLiterals(hole.prompt, reference_date_iso);
	const string prompt_lower = StringUtil::Lower(hole.prompt);

	for (const auto &col : nctx.columns) {
		const string qual_col = col.qualified_sql;
		const string col_label = col.column.comment.empty() ? col.column.name : (col.column.name + " (" + col.column.comment + ")");

		if (col.column.category == "temporal") {
			for (const auto &span : literals.date_spans) {
				if (out.size() >= MAX_STRUCTURED_CANDIDATES_PER_HOLE) {
					break;
				}
				StructuredCandidate sc;
				sc.col_key = qual_col;
				if (span.from_iso == span.to_iso) {
					sc.sql_expr = qual_col + " = DATE " + EscapeSqlLiteral(span.from_iso);
					sc.human_desc = col_label + " is " + span.from_iso;
				} else {
					sc.sql_expr = qual_col + " BETWEEN DATE " + EscapeSqlLiteral(span.from_iso) + " AND DATE " +
					              EscapeSqlLiteral(span.to_iso);
					sc.human_desc = col_label + " is between " + span.from_iso + " and " + span.to_iso;
				}
				out.push_back(std::move(sc));
			}
		} else if (col.column.category == "numeric") {
			for (const auto &num : literals.numbers) {
				if (num.looks_like_limit || out.size() >= MAX_STRUCTURED_CANDIDATES_PER_HOLE) {
					continue;
				}
				const string op = InferNumericOperator(num, prompt_lower);
				const string clean_num = StripCommasFromNumericLiteral(num.raw);
				StructuredCandidate sc;
				sc.col_key = qual_col;
				sc.sql_expr = qual_col + " " + op + " " + clean_num;
				sc.human_desc = col_label + " " + OperatorToWords(op) + " " + clean_num;
				out.push_back(std::move(sc));
			}
		} else if (col.column.category == "boolean") {
			if (out.size() + 2 <= MAX_STRUCTURED_CANDIDATES_PER_HOLE &&
			    (ContainsTokenCaseInsensitive(prompt_lower, col.column.name) ||
			     prompt_lower.find("true") != string::npos || prompt_lower.find("false") != string::npos ||
			     prompt_lower.find("not ") != string::npos || prompt_lower.find("is ") != string::npos)) {
				StructuredCandidate sc_true;
				sc_true.col_key = qual_col;
				sc_true.sql_expr = qual_col + " = TRUE";
				sc_true.human_desc = col_label + " is true";
				out.push_back(std::move(sc_true));

				StructuredCandidate sc_false;
				sc_false.col_key = qual_col;
				sc_false.sql_expr = qual_col + " = FALSE";
				sc_false.human_desc = col_label + " is false";
				out.push_back(std::move(sc_false));
			}
		} else if (col.column.category == "string" || !col.column.enum_values.empty()) {
			unordered_set<string> seen_vals;
			auto try_val = [&](const string &raw_val) {
				if (out.size() >= MAX_STRUCTURED_CANDIDATES_PER_HOLE) {
					return;
				}
				string clean_q = SanitizeLiteralForQuestion(raw_val);
				if (clean_q.empty() || !seen_vals.insert(StringUtil::Lower(raw_val)).second) {
					return;
				}
				bool matches_prompt = ContainsTokenCaseInsensitive(prompt_lower, raw_val) ||
				                      ContainsTokenCaseInsensitive(prompt_lower, clean_q);
				if (!matches_prompt) {
					for (const auto &lit_str : literals.strings) {
						if (StringUtil::CIEquals(lit_str.value, raw_val) ||
						    StringUtil::CIEquals(lit_str.value, clean_q)) {
							matches_prompt = true;
							break;
						}
					}
				}
				if (matches_prompt) {
					StructuredCandidate sc;
					sc.col_key = qual_col;
					sc.sql_expr = qual_col + " = " + EscapeSqlLiteral(raw_val);
					sc.human_desc = col_label + " equals '" + clean_q + "'";
					out.push_back(std::move(sc));
				}
			};
			for (const auto &ev : col.column.enum_values) {
				try_val(ev);
			}
			for (const auto &sv : col.column.sample_values) {
				try_val(sv);
			}
		}
	}
	return out;
}

unique_ptr<ParsedExpression> BuildRowStateExpression(const SelectNodeContext &nctx) {
	vector<unique_ptr<ParsedExpression>> args;
	for (const auto &col : nctx.columns) {
		args.push_back(MakeColumnRefExpr(col.qualifier, col.column.name));
	}
	if (args.empty()) {
		throw InvalidInputException("decide_compile_sql: no columns available for anofox_decide_row_state");
	}
	return make_uniq<FunctionExpression>(MakeCompatIdent("anofox_decide_row_state"), std::move(args));
}

unique_ptr<ParsedExpression> BuildCompiledScoringExpr(const InlineDecideHole &hole,
                                                      unique_ptr<ParsedExpression> target_expr,
                                                      const string &explicit_model, bool local_only) {
	vector<unique_ptr<ParsedExpression>> args;
	args.push_back(std::move(target_expr));
	args.push_back(MakeStringConstExpr(hole.prompt));
	if (hole.kind != "binary") {
		vector<unique_ptr<ParsedExpression>> list_elems;
		for (const auto &oe : hole.option_exprs) {
			list_elems.push_back(oe->Copy());
		}
		args.push_back(make_uniq<FunctionExpression>(MakeCompatIdent("list_value"), std::move(list_elems)));
	}
	if (!explicit_model.empty()) {
		auto m_arg = MakeStringConstExpr(explicit_model);
		InlineSetExprAlias(*m_arg, "model");
		args.push_back(std::move(m_arg));
	}
	if (local_only) {
		auto lo_arg = duckdb_compat::ParsedConstant(Value::BOOLEAN(true));
		InlineSetExprAlias(*lo_arg, "local_only");
		args.push_back(std::move(lo_arg));
	}
	const char *fn_name = hole.kind == "binary" ? "anofox_decide_probability"
	                                            : (hole.kind == "choice" ? "anofox_decide_choice" : "anofox_decide_score");
	return make_uniq<FunctionExpression>(MakeCompatIdent(fn_name), std::move(args));
}

void ReplaceHolePlaceholdersInNode(QueryNode *node,
                                   const unordered_map<string, unique_ptr<ParsedExpression>> &replacements);

void ReplaceHolePlaceholdersInExpr(unique_ptr<ParsedExpression> &expr,
                                   const unordered_map<string, unique_ptr<ParsedExpression>> &replacements) {
	if (!expr) {
		return;
	}
	if (expr->GetExpressionType() == ExpressionType::FUNCTION) {
		const auto &fn = expr->Cast<FunctionExpression>();
		const auto fname = InlineGetFnName(fn);
		auto it = replacements.find(fname);
		if (it != replacements.end()) {
			const string alias = InlineGetExprAlias(*expr);
			expr = it->second->Copy();
			InlineSetExprAlias(*expr, alias);
			return;
		}
	}
	if (expr->GetExpressionType() == ExpressionType::SUBQUERY) {
		auto &sub_expr = expr->Cast<SubqueryExpression>();
		auto *sub_stmt = InlineGetSubqueryStmtImpl(sub_expr, 0);
		if (sub_stmt) {
			ReplaceHolePlaceholdersInNode(sub_stmt->node.get(), replacements);
		}
	}
	ParsedExpressionIterator::EnumerateChildren(*expr, [&](unique_ptr<ParsedExpression> &child) {
		ReplaceHolePlaceholdersInExpr(child, replacements);
	});
}

void ReplaceHolePlaceholdersInNode(QueryNode *node,
                                   const unordered_map<string, unique_ptr<ParsedExpression>> &replacements) {
	if (!node) {
		return;
	}
	for (auto &cte_entry : node->cte_map.map) {
		if (cte_entry.second) {
			auto *cte_qnode = InlineGetCteNodeImpl(*cte_entry.second, 0);
			ReplaceHolePlaceholdersInNode(cte_qnode, replacements);
		}
	}
	if (node->type == QueryNodeType::SELECT_NODE) {
		auto &sn = node->Cast<SelectNode>();
		auto walk_table_ref = [&](auto &self, TableRef *ref) -> void {
			if (!ref) {
				return;
			}
			if (ref->type == TableReferenceType::SUBQUERY) {
				auto &sr = ref->Cast<SubqueryRef>();
				if (sr.subquery) {
					ReplaceHolePlaceholdersInNode(sr.subquery->node.get(), replacements);
				}
			} else if (ref->type == TableReferenceType::JOIN) {
				auto &jr = ref->Cast<JoinRef>();
				self(self, jr.left.get());
				self(self, jr.right.get());
			}
		};
		walk_table_ref(walk_table_ref, sn.from_table.get());
		for (auto &e : sn.select_list) {
			ReplaceHolePlaceholdersInExpr(e, replacements);
		}
		ReplaceHolePlaceholdersInExpr(sn.where_clause, replacements);
		ReplaceHolePlaceholdersInExpr(sn.having, replacements);
		ReplaceHolePlaceholdersInExpr(sn.qualify, replacements);
		for (auto &g : sn.groups.group_expressions) {
			ReplaceHolePlaceholdersInExpr(g, replacements);
		}
		for (auto &mod : sn.modifiers) {
			if (mod->type == ResultModifierType::ORDER_MODIFIER) {
				auto &om = mod->Cast<OrderModifier>();
				for (auto &o : om.orders) {
					ReplaceHolePlaceholdersInExpr(o.expression, replacements);
				}
			}
		}
	} else if (node->type == QueryNodeType::SET_OPERATION_NODE) {
		auto &setop = node->Cast<SetOperationNode>();
		ForEachSetOpChildMutImpl(setop, [&](QueryNode *ch) { ReplaceHolePlaceholdersInNode(ch, replacements); }, 0);
	}
}

void WalkAndCollectSelectNodes(ClientContext &context, QueryNode *node, const DecideSqlOptions &options,
                               unordered_map<string, DecideSqlRelation> cte_rels,
                               vector<SelectNodeContext> &node_contexts, vector<InlineDecideHole> &holes,
                               vector<string> &referenced_tables, unordered_set<string> &seen_tables) {
	if (!node) {
		return;
	}
	// Collect CTEs defined on this QueryNode
	for (auto &cte_entry : node->cte_map.map) {
		if (cte_entry.second) {
			auto *cte_qnode = InlineGetCteNodeImpl(*cte_entry.second, 0);
			if (cte_qnode) {
				WalkAndCollectSelectNodes(context, cte_qnode, options, cte_rels, node_contexts, holes,
				                          referenced_tables, seen_tables);
				// Build lightweight CTE relation metadata for column resolution
				const string cte_name = InlineIdToStr(cte_entry.first);
				DecideSqlRelation cte_rel;
				cte_rel.name = cte_name;
				cte_rel.display_name = cte_name;
				cte_rel.qualified_sql = QuoteIdentIfNeeded(cte_name);
				cte_rel.is_view = true;
				if (cte_qnode->type == QueryNodeType::SELECT_NODE) {
					const auto &sn = cte_qnode->Cast<SelectNode>();
					for (const auto &expr : sn.select_list) {
						DecideSqlColumn col;
						const string ealias = InlineGetExprAlias(*expr);
						col.name = ealias.empty() ? InlineIdToStr(expr->GetName()) : ealias;
						col.type_name = "ANY";
						col.category = "string";
						if (!col.name.empty()) {
							cte_rel.columns.push_back(std::move(col));
						}
					}
				}
				cte_rels[StringUtil::Lower(cte_name)] = std::move(cte_rel);
			}
		}
	}

	if (node->type == QueryNodeType::SET_OPERATION_NODE) {
		auto &setop = node->Cast<SetOperationNode>();
		ForEachSetOpChildMutImpl(setop, [&](QueryNode *ch) {
			WalkAndCollectSelectNodes(context, ch, options, cte_rels, node_contexts, holes, referenced_tables,
			                          seen_tables);
		}, 0);
		return;
	}

	if (node->type != QueryNodeType::SELECT_NODE) {
		return;
	}

	auto &sn = node->Cast<SelectNode>();
	auto walk_subqueries_in_expr = [&](auto &self, ParsedExpression *expr) -> void {
		if (!expr) {
			return;
		}
		if (expr->GetExpressionType() == ExpressionType::SUBQUERY) {
			auto &sub_expr = expr->Cast<SubqueryExpression>();
			auto *sub_stmt = InlineGetSubqueryStmtImpl(sub_expr, 0);
			if (sub_stmt) {
				WalkAndCollectSelectNodes(context, sub_stmt->node.get(), options, cte_rels, node_contexts, holes,
				                          referenced_tables, seen_tables);
			}
		}
		ParsedExpressionIterator::EnumerateChildren(*expr, [&](ParsedExpression &child) { self(self, &child); });
	};
	for (auto &e : sn.select_list) {
		walk_subqueries_in_expr(walk_subqueries_in_expr, e.get());
	}
	walk_subqueries_in_expr(walk_subqueries_in_expr, sn.where_clause.get());
	walk_subqueries_in_expr(walk_subqueries_in_expr, sn.having.get());
	walk_subqueries_in_expr(walk_subqueries_in_expr, sn.qualify.get());
	for (auto &g : sn.groups.group_expressions) {
		walk_subqueries_in_expr(walk_subqueries_in_expr, g.get());
	}
	auto walk_table_ref = [&](auto &self, TableRef *ref) -> void {
		if (!ref) {
			return;
		}
		if (ref->type == TableReferenceType::SUBQUERY) {
			auto &sr = ref->Cast<SubqueryRef>();
			if (sr.subquery) {
				WalkAndCollectSelectNodes(context, sr.subquery->node.get(), options, cte_rels, node_contexts, holes,
				                          referenced_tables, seen_tables);
			}
		} else if (ref->type == TableReferenceType::JOIN) {
			auto &jr = ref->Cast<JoinRef>();
			self(self, jr.left.get());
			self(self, jr.right.get());
		}
	};
	walk_table_ref(walk_table_ref, sn.from_table.get());
	if (ContainsInlineSentinelInNode(node)) {
		idx_t node_id = node_contexts.size();
		SelectNodeContext nctx;
		nctx.node_id = node_id;
		CollectFromBindings(context, sn.from_table.get(), options, cte_rels, nctx.bindings, referenced_tables,
		                    seen_tables);
		if (nctx.bindings.empty()) {
			throw InvalidInputException(
			    "decide_compile_sql: no catalog tables found in FROM clause to resolve inline DECIDE expression");
		}
		for (const auto &b : nctx.bindings) {
			if (nctx.columns.size() >= MAX_COLUMN_CHOICES_PER_NODE) {
				break;
			}
			for (const auto &c : b.relation.columns) {
				if (nctx.columns.size() >= MAX_COLUMN_CHOICES_PER_NODE) {
					break;
				}
				ColumnCandidate cc;
				cc.qualifier = b.qualifier;
				cc.column = c;
				cc.qualified_sql = QuoteIdentIfNeeded(b.qualifier) + "." + QuoteIdentIfNeeded(c.name);
				cc.description = HumanizeColumnDescription(cc);
				nctx.columns.push_back(std::move(cc));
			}
		}
		node_contexts.push_back(std::move(nctx));

		for (auto &e : sn.select_list) {
			CollectAndReplaceHolesInExpr(e, node_id, false, false, holes);
		}
		CollectAndReplaceHolesInExpr(sn.where_clause, node_id, true, false, holes);
		CollectAndReplaceHolesInExpr(sn.having, node_id, true, false, holes);
		CollectAndReplaceHolesInExpr(sn.qualify, node_id, true, false, holes);
		for (auto &g : sn.groups.group_expressions) {
			CollectAndReplaceHolesInExpr(g, node_id, false, false, holes);
		}
		for (auto &mod : sn.modifiers) {
			if (mod->type == ResultModifierType::ORDER_MODIFIER) {
				auto &om = mod->Cast<OrderModifier>();
				for (auto &o : om.orders) {
					CollectAndReplaceHolesInExpr(o.expression, node_id, false, false, holes);
				}
			}
		}
	}
}

string BuildDecisionsJson(const DecideSqlResult &res, const DecideEvalStats &stats,
                          const vector<string> &decision_entries) {
	auto *doc = yyjson_mut_doc_new(nullptr);
	auto *root = yyjson_mut_obj(doc);
	yyjson_mut_doc_set_root(doc, root);
	yyjson_mut_obj_add_str(doc, root, "status", res.status.c_str());
	yyjson_mut_obj_add_real(doc, root, "confidence", res.confidence);
	auto *arr = yyjson_mut_arr(doc);
	for (const auto &d : decision_entries) {
		yyjson_mut_arr_add_strcpy(doc, arr, d.c_str());
	}
	yyjson_mut_obj_add_val(doc, root, "decisions", arr);

	string metrics_json = DecideStatsToJson(stats);
	auto *metrics_doc = yyjson_read(metrics_json.data(), metrics_json.size(), 0);
	if (metrics_doc) {
		auto *metrics_val = yyjson_val_mut_copy(doc, yyjson_doc_get_root(metrics_doc));
		yyjson_mut_obj_add_val(doc, root, "metrics", metrics_val);
		yyjson_doc_free(metrics_doc);
	}

	char *raw = yyjson_mut_write(doc, 0, nullptr);
	string out = raw ? string(raw) : "{}";
	if (raw) {
		free(raw);
	}
	yyjson_mut_doc_free(doc);
	return out;
}

} // namespace

DecideSqlResult CompileInlineDecideSql(ClientContext &context, const DecideSqlOptions &options) {
	DecideSqlResult result;
	DecideScopedStats scoped_stats;

	string sql = options.prompt;
	StringUtil::Trim(sql);
	if (sql.empty()) {
		result.status = "bind_error";
		result.bind_error = "SQL query cannot be empty";
		result.decisions_json = BuildDecisionsJson(result, scoped_stats.Summary(), {});
		return result;
	}

	unique_ptr<SelectStatement> stmt;
	try {
		if (sql.find(SENTINEL_INLINE_DECIDE) != string::npos) {
			Parser parser(MakeBuiltinParserOptions());
			parser.ParseQuery(sql);
			if (parser.statements.size() != 1 || parser.statements[0]->type != StatementType::SELECT_STATEMENT) {
				result.status = "bind_error";
				result.bind_error = "decide_compile_sql requires a single read-only SELECT statement";
				result.decisions_json = BuildDecisionsJson(result, scoped_stats.Summary(), {});
				return result;
			}
			stmt = unique_ptr_cast<SQLStatement, SelectStatement>(std::move(parser.statements[0]));
		} else {
			auto parsed = ParseDecideTemplate(context, sql);
			stmt = std::move(parsed.statement);
			// If the PEG dialect wrapped a top-level SelectStatement in anofox_decide_compile_query('<sentinel_sql>'),
			// unwrap it so CompileInlineDecideSql compiles the inner SelectStatement directly.
			if (stmt && stmt->node && stmt->node->type == QueryNodeType::SELECT_NODE) {
				auto &sn = stmt->node->Cast<SelectNode>();
				if (sn.from_table && sn.from_table->type == TableReferenceType::TABLE_FUNCTION) {
					auto &tfr = sn.from_table->Cast<TableFunctionRef>();
					if (tfr.function && tfr.function->GetExpressionType() == ExpressionType::FUNCTION) {
						auto &tfn = tfr.function->Cast<FunctionExpression>();
						if (StringUtil::CIEquals(InlineGetFnName(tfn), "anofox_decide_compile_query")) {
							auto targs = InlineTakeFnChildExprs(tfn);
							if (!targs.empty()) {
								string inner_sql = ExtractConstStringOrEmpty(targs[0].get());
								if (!inner_sql.empty()) {
									Parser parser(MakeBuiltinParserOptions());
									parser.ParseQuery(inner_sql);
									if (parser.statements.size() == 1 &&
									    parser.statements[0]->type == StatementType::SELECT_STATEMENT) {
										stmt = unique_ptr_cast<SQLStatement, SelectStatement>(
										    std::move(parser.statements[0]));
									}
								}
							}
						}
					}
				}
			}
		}
	} catch (const std::exception &ex) {
		result.status = "bind_error";
		result.bind_error = ex.what();
		result.decisions_json = BuildDecisionsJson(result, scoped_stats.Summary(), {});
		return result;
	}

	if (!stmt || !stmt->node) {
		result.status = "bind_error";
		result.bind_error = "Failed to parse SELECT statement";
		result.decisions_json = BuildDecisionsJson(result, scoped_stats.Summary(), {});
		return result;
	}

	vector<SelectNodeContext> node_contexts;
	vector<InlineDecideHole> holes;
	unordered_set<string> seen_tables;

	try {
		WalkAndCollectSelectNodes(context, stmt->node.get(), options, {}, node_contexts, holes, result.tables,
		                          seen_tables);
	} catch (const std::exception &ex) {
		result.status = "bind_error";
		result.bind_error = ex.what();
		result.decisions_json = BuildDecisionsJson(result, scoped_stats.Summary(), {});
		return result;
	}

	// If there were no inline DECIDE holes at all, resolve any catalog-comment DECIDE CHECK SQL and verify.
	if (holes.empty()) {
		string resolved_check_sql;
		vector<string> check_tables;
		string check_err;
		if (TryResolveDecideCheckSql(context, stmt->ToString(), resolved_check_sql, check_tables, check_err)) {
			if (!check_err.empty()) {
				result.status = "bind_error";
				result.bind_error = check_err;
				result.tables = std::move(check_tables);
				result.decisions_json = BuildDecisionsJson(result, scoped_stats.Summary(), {});
				return result;
			}
			result.sql = std::move(resolved_check_sql);
			result.tables = std::move(check_tables);
		} else if (TryResolveDecideJoinSql(context, stmt->ToString(), resolved_check_sql, check_tables, check_err)) {
			if (!check_err.empty()) {
				result.status = "bind_error";
				result.bind_error = check_err;
				result.tables = std::move(check_tables);
				result.decisions_json = BuildDecisionsJson(result, scoped_stats.Summary(), {});
				return result;
			}
			result.sql = std::move(resolved_check_sql);
			result.tables = std::move(check_tables);
		} else {
			result.sql = stmt->ToString();
		}
		result.has_sql = true;
		string bind_err;
		auto verified = VerifyDecideSqlBind(context, result.sql, bind_err);
		result.bind_ok = (verified != nullptr);
		result.bind_error = bind_err;
		result.status = result.bind_ok ? "ok" : "bind_error";
		result.confidence = result.bind_ok ? 1.0 : 0.0;
		result.decisions_json = BuildDecisionsJson(result, scoped_stats.Summary(), {});
		return result;
	}

	// Build a single batched DecideEvaluateBatch request across all holes.
	struct HoleBatchPlan {
		idx_t hole_idx = 0;
		vector<StructuredCandidate> structured_candidates;
		idx_t structured_req_start = 0;
		idx_t structured_req_count = 0;
		bool has_col_choice = false;
		idx_t col_choice_req_idx = 0;
		vector<string> col_choice_options;
		vector<idx_t> col_choice_indices;
		bool allow_multi_col = false;
	};

	vector<HoleBatchPlan> plans(holes.size());
	vector<DecideBatchRequest> batch_requests;

	for (idx_t hi = 0; hi < holes.size(); hi++) {
		const auto &hole = holes[hi];
		const auto &nctx = node_contexts[hole.node_id];
		auto &plan = plans[hi];
		plan.hole_idx = hi;

		const string explicit_model = hole.model_override.empty() ? options.model : hole.model_override;
		const string model_id = explicit_model.empty() ? DecideDefaultModel(context) : explicit_model;
		const bool from_setting = explicit_model.empty();
		const bool local_only = options.local_only || (hole.has_local_only_override && hole.local_only_override);
		auto entry = DecideResolveModel(context, "decide_compile_sql", model_id, from_setting, local_only);

		if (hole.position == HolePosition::STANDALONE_PREDICATE && !hole.on_expr) {
			plan.structured_candidates = BuildStructuredCandidates(hole, nctx, options.reference_date_iso);
			if (!plan.structured_candidates.empty()) {
				DecideBatchRequest req;
				req.entry = entry;
				req.state = hole.prompt;
				req.local_only = local_only;
				for (const auto &sc : plan.structured_candidates) {
					DecideQuestion q;
					q.id = "struct_" + std::to_string(req.questions.size());
					q.kind = "noul";
					q.instruction = "The filter condition specifies that " + sc.human_desc + ".";
					req.questions.push_back(std::move(q));
				}
				plan.structured_req_start = batch_requests.size();
				plan.structured_req_count = 1;
				batch_requests.push_back(std::move(req));
			}
		}

		// Column choice when ON <expr> is omitted
		if (!hole.on_expr) {
			plan.has_col_choice = true;
			const bool need_varchar = (hole.position != HolePosition::PROJECTION_OR_GROUP_INTENT);
			// Order commented and non-PK string columns first in candidate options.
			for (idx_t ci = 0; ci < nctx.columns.size(); ci++) {
				const auto &cc = nctx.columns[ci];
				if (need_varchar && cc.column.category != "string") {
					continue;
				}
				if (!cc.column.comment.empty() || (cc.column.category == "string" && !cc.column.is_pk)) {
					plan.col_choice_indices.push_back(ci);
				}
			}
			for (idx_t ci = 0; ci < nctx.columns.size(); ci++) {
				const auto &cc = nctx.columns[ci];
				if (need_varchar && cc.column.category != "string") {
					continue;
				}
				if (std::find(plan.col_choice_indices.begin(), plan.col_choice_indices.end(), ci) ==
				    plan.col_choice_indices.end()) {
					plan.col_choice_indices.push_back(ci);
				}
			}
			plan.allow_multi_col = need_varchar && (nctx.columns.size() > 1);
			for (idx_t ci : plan.col_choice_indices) {
				plan.col_choice_options.push_back(nctx.columns[ci].description);
			}
			if (plan.allow_multi_col) {
				plan.col_choice_options.push_back("MULTI_COLUMN_ROW (multiple columns combined)");
			}

			if (!plan.col_choice_options.empty()) {
				DecideBatchRequest req;
				req.entry = entry;
				req.state = hole.prompt;
				req.local_only = local_only;
				DecideQuestion q;
				q.id = "col_" + std::to_string(hi);
				q.kind = "choice";
				q.instruction = "Which column or row representation best evaluates: " + hole.prompt;
				q.options = plan.col_choice_options;
				req.questions.push_back(std::move(q));

				plan.col_choice_req_idx = batch_requests.size();
				batch_requests.push_back(std::move(req));
			}
		}
	}

	vector<vector<DecideAnswer>> batch_answers;
	if (!batch_requests.empty()) {
		batch_answers = DecideEvaluateBatch(context, batch_requests, "decide_compile_sql");
	}

	// Resolve each hole using strict whitelist validation.
	unordered_map<string, unique_ptr<ParsedExpression>> replacements;
	vector<string> decision_entries;
	double min_conf = 1.0;

	try {
		for (idx_t hi = 0; hi < holes.size(); hi++) {
			const auto &hole = holes[hi];
			const auto &nctx = node_contexts[hole.node_id];
			const auto &plan = plans[hi];
			const string placeholder_key = HOLE_PLACEHOLDER_PREFIX + std::to_string(hole.hole_id);

			const string explicit_model = hole.model_override.empty() ? options.model : hole.model_override;
			const bool local_only = options.local_only || (hole.has_local_only_override && hole.local_only_override);
			auto pick_column_expr = [&](string &chosen_label, double &col_prob) -> unique_ptr<ParsedExpression> {
				if (!plan.has_col_choice) {
					chosen_label = hole.on_expr->ToString();
					col_prob = 1.0;
					return hole.on_expr->Copy();
				}
				if (plan.col_choice_options.empty()) {
					chosen_label = "anofox_decide_row_state(...)";
					col_prob = 1.0;
					return BuildRowStateExpression(nctx);
				}
				const auto &ans = batch_answers[plan.col_choice_req_idx][0];
				col_prob = std::isfinite(ans.probability) ? ans.probability : 1.0;
				idx_t chosen_idx = 0;
				bool matched = false;
				for (idx_t oi = 0; oi < plan.col_choice_options.size(); oi++) {
					if (plan.col_choice_options[oi] == ans.choice) {
						chosen_idx = oi;
						matched = true;
						break;
					}
				}
				if (!matched) {
					if (plan.allow_multi_col) {
						chosen_label = "anofox_decide_row_state(...)";
						return BuildRowStateExpression(nctx);
					}
					throw InvalidInputException("decide_compile_sql: model returned unrecognized column option '%s'",
					                            ans.choice);
				}
				if ((plan.allow_multi_col && chosen_idx == plan.col_choice_indices.size()) ||
				    plan.col_choice_indices.empty()) {
					chosen_label = "anofox_decide_row_state(...)";
					return BuildRowStateExpression(nctx);
				}
				const auto &cc = nctx.columns[plan.col_choice_indices[chosen_idx]];
				chosen_label = cc.qualified_sql;
				return MakeColumnRefExpr(cc.qualifier, cc.column.name);
			};

			if (hole.position == HolePosition::STANDALONE_PREDICATE) {
				vector<unique_ptr<ParsedExpression>> matched_preds;
				unordered_map<string, pair<double, string>> best_per_col;
				vector<string> col_order;
				double struct_conf = 1.0;
				if (plan.structured_req_count > 0) {
					const auto &ans_vec = batch_answers[plan.structured_req_start];
					const double struct_thresh = std::max(0.5, options.min_confidence - 0.10);
					for (idx_t si = 0; si < plan.structured_candidates.size() && si < ans_vec.size(); si++) {
						double p = ans_vec[si].probability;
						if (std::isfinite(p) && p >= struct_thresh) {
							const auto &sc = plan.structured_candidates[si];
							auto it = best_per_col.find(sc.col_key);
							if (it == best_per_col.end()) {
								best_per_col[sc.col_key] = {p, sc.sql_expr};
								col_order.push_back(sc.col_key);
							} else if (p > it->second.first) {
								it->second = {p, sc.sql_expr};
							}
						}
					}
					for (const auto &ck : col_order) {
						const auto &best = best_per_col[ck];
						matched_preds.push_back(ParseSingleExpressionSql(best.second));
						struct_conf = std::min(struct_conf, best.first);
					}
				}

				if (!matched_preds.empty()) {
					unique_ptr<ParsedExpression> combined = std::move(matched_preds[0]);
					for (idx_t mi = 1; mi < matched_preds.size(); mi++) {
						combined = make_uniq<ConjunctionExpression>(ExpressionType::CONJUNCTION_AND,
						                                            std::move(combined), std::move(matched_preds[mi]));
					}
					const string pred_sql = combined->ToString();
					result.slots.emplace_back("where_structured_" + std::to_string(hi), pred_sql);
					decision_entries.push_back("structured_where:" + pred_sql);
					min_conf = std::min(min_conf, struct_conf);
					replacements[placeholder_key] = std::move(combined);
				} else {
					string chosen_label;
					double col_p = 1.0;
					auto target_expr = pick_column_expr(chosen_label, col_p);
					auto prob_call = BuildCompiledScoringExpr(hole, std::move(target_expr), explicit_model, local_only);
					auto cmp = make_uniq<ComparisonExpression>(ExpressionType::COMPARE_GREATERTHANOREQUALTO,
					                                           std::move(prob_call),
					                                           duckdb_compat::ParsedConstant(Value::DOUBLE(0.5)));
					result.slots.emplace_back("where_semantic_" + std::to_string(hi), chosen_label);
					decision_entries.push_back("semantic_where:" + chosen_label);
					min_conf = std::min(min_conf, col_p);
					replacements[placeholder_key] = std::move(cmp);
				}
			} else if (hole.position == HolePosition::PROJECTION_OR_GROUP_INTENT) {
				string chosen_label;
				double col_p = 1.0;
				auto target_expr = pick_column_expr(chosen_label, col_p);
				result.slots.emplace_back("column_intent_" + std::to_string(hi), chosen_label);
				decision_entries.push_back("column_intent:" + chosen_label);
				min_conf = std::min(min_conf, col_p);
				replacements[placeholder_key] = std::move(target_expr);
			} else {
				string chosen_label;
				double col_p = 1.0;
				auto target_expr = pick_column_expr(chosen_label, col_p);
				auto compiled_fn = BuildCompiledScoringExpr(hole, std::move(target_expr), explicit_model, local_only);
				result.slots.emplace_back("target_" + std::to_string(hi), chosen_label);
				decision_entries.push_back(hole.kind + ":" + chosen_label);
				min_conf = std::min(min_conf, col_p);
				replacements[placeholder_key] = std::move(compiled_fn);
			}
		}
	} catch (const std::exception &ex) {
		result.status = "bind_error";
		result.bind_error = ex.what();
		result.decisions_json = BuildDecisionsJson(result, scoped_stats.Summary(), decision_entries);
		return result;
	}

	ReplaceHolePlaceholdersInNode(stmt->node.get(), replacements);
	result.sql = stmt->ToString();
	result.has_sql = true;
	result.confidence = min_conf;

	string bind_err;
	auto verified = VerifyDecideSqlBind(context, result.sql, bind_err);
	result.bind_ok = (verified != nullptr);
	result.bind_error = bind_err;
	result.status = result.bind_ok ? "ok" : "bind_error";
	result.decisions_json = BuildDecisionsJson(result, scoped_stats.Summary(), decision_entries);
	return result;
}

} // namespace anofox
} // namespace duckdb
