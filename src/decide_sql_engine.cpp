#include "decide_sql_engine.hpp"

#include "decide_peg_dialect.hpp"
#include "decide_provider.hpp"
#include "decide_remote.hpp"
#include "decide_sql_literals.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/parser/expression/between_expression.hpp"
#include "duckdb/parser/expression/case_expression.hpp"
#include "duckdb/parser/expression/cast_expression.hpp"
#include "duckdb/parser/expression/columnref_expression.hpp"
#include "duckdb/parser/expression/comparison_expression.hpp"
#include "duckdb/parser/expression/conjunction_expression.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/expression/function_expression.hpp"
#include "duckdb/parser/expression/operator_expression.hpp"
#include "duckdb/parser/expression/star_expression.hpp"
#include "duckdb/parser/expression/subquery_expression.hpp"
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
#include "duckdb/planner/binder.hpp"
#include "duckdb_compat.hpp"
#include "yyjson.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace duckdb {
namespace anofox {

namespace {

constexpr const char *SENTINEL_SLOT_EXPR = "__anofox_slot_expr";
constexpr const char *SENTINEL_SLOT_CALL = "__anofox_slot_call";
constexpr const char *SENTINEL_SLOT_SUBQUERY = "__anofox_slot_subquery";
constexpr const char *SENTINEL_SLOT_TYPED = "__anofox_slot_typed";
constexpr const char *SENTINEL_SLOT_TABLE = "__anofox_slot_table";
constexpr const char *SENTINEL_SLOT_ORDER = "__anofox_slot_order";
constexpr const char *SENTINEL_OPT_JOIN = "__anofox_opt_join";
constexpr const char *SENTINEL_OPT_JOIN_USING = "__anofox_opt_join_using";
constexpr const char *SENTINEL_OPT_WHERE = "__anofox_opt_where";
constexpr const char *SENTINEL_OPT_AND = "__anofox_opt_and";
constexpr const char *SENTINEL_OPT_LIMIT = "__anofox_opt_limit";

constexpr idx_t STAGE1_CHUNK_SIZE = 24;
constexpr idx_t SUBQUERY_OPTIONS_LIMIT = 100;

// --- Shape-based SFINAE helpers for DuckDB 1.5.6 vs 2.0 AST compatibility ---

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

template <class FN>
auto GetFnChildrenMutImpl(FN &fn, int) -> decltype(fn.ChildrenMutable()) {
	return fn.ChildrenMutable();
}
template <class FN>
auto GetFnChildrenMutImpl(FN &fn, long) -> decltype((fn.children)) {
	return fn.children;
}
auto GetFnChildrenMut(FunctionExpression &fn) -> decltype(GetFnChildrenMutImpl(fn, 0)) {
	return GetFnChildrenMutImpl(fn, 0);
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

template <class ARG>
auto TakeFnArgExprImpl(ARG &arg, int) -> decltype(std::move(arg.GetExpressionMutable())) {
	return std::move(arg.GetExpressionMutable());
}
template <class ARG>
auto TakeFnArgExprImpl(ARG &arg, long) -> decltype(std::move(arg)) {
	return std::move(arg);
}
template <class ARG>
unique_ptr<ParsedExpression> TakeFnArgExpr(ARG &arg) {
	return TakeFnArgExprImpl(arg, 0);
}

vector<unique_ptr<ParsedExpression>> TakeFnChildExprs(FunctionExpression &fn) {
	vector<unique_ptr<ParsedExpression>> out;
	for (auto &c : GetFnChildrenMut(fn)) {
		out.push_back(TakeFnArgExpr(c));
	}
	return out;
}

template <class FN>
auto IsFnDistinctImpl(const FN &fn, int) -> decltype(fn.Distinct()) {
	return fn.Distinct();
}
template <class FN>
auto IsFnDistinctImpl(const FN &fn, long) -> decltype(fn.distinct) {
	return fn.distinct;
}
bool IsFnDistinct(const FunctionExpression &fn) {
	return IsFnDistinctImpl(fn, 0);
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

template <class EXPR>
auto SetExprAliasImpl(EXPR &e, const string &alias, int) -> decltype(e.SetAlias(Identifier(alias)), void()) {
	e.SetAlias(Identifier(alias));
}
template <class EXPR>
auto SetExprAliasImpl(EXPR &e, const string &alias, long) -> decltype(e.alias = alias, void()) {
	e.alias = alias;
}
void SetExprAlias(ParsedExpression &e, const string &alias) {
	SetExprAliasImpl(e, alias, 0);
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

template <class BT>
auto SetBaseTableNameImpl(BT &bt, const string &name, int) -> decltype(bt.SetTable(Identifier(name)), void()) {
	bt.SetTable(Identifier(name));
}
template <class BT>
auto SetBaseTableNameImpl(BT &bt, const string &name, long) -> decltype(bt.table_name = name, void()) {
	bt.table_name = name;
}
void SetBaseTableName(BaseTableRef &bt, const string &name) {
	SetBaseTableNameImpl(bt, name, 0);
}

template <class CONJ>
auto GetConjChildrenMutImpl(CONJ &c, int) -> decltype(c.ChildrenMutable()) {
	return c.ChildrenMutable();
}
template <class CONJ>
auto GetConjChildrenMutImpl(CONJ &c, long) -> decltype((c.children)) {
	return c.children;
}

string ExtractStringArg(const ParsedExpression &expr) {
	if (expr.GetExpressionType() == ExpressionType::VALUE_CONSTANT) {
		return ExtractConstStrImpl(expr.Cast<ConstantExpression>(), 0);
	}
	return expr.ToString();
}

vector<string> SplitCommaOptions(const string &csv) {
	vector<string> out;
	string cur;
	for (char c : csv) {
		if (c == ',') {
			StringUtil::Trim(cur);
			if (!cur.empty()) {
				out.push_back(cur);
			}
			cur.clear();
		} else {
			cur.push_back(c);
		}
	}
	StringUtil::Trim(cur);
	if (!cur.empty()) {
		out.push_back(cur);
	}
	return out;
}

template <class CTE>
auto GetCteNodeMutImpl(CTE &cte, int) -> decltype(cte.query_node.get()) {
	return cte.query_node.get();
}
template <class CTE>
auto GetCteNodeMutImpl(CTE &cte, long) -> decltype(cte.query->node.get()) {
	return cte.query ? cte.query->node.get() : nullptr;
}

unique_ptr<ParsedExpression> ParseSingleExpression(ClientContext &context, const string &expr_sql) {
	try {
		auto stmts = duckdb_compat::ParseStatements(context, "SELECT " + expr_sql);
		if (stmts.size() != 1 || stmts[0]->type != StatementType::SELECT_STATEMENT) {
			return nullptr;
		}
		auto &stmt = stmts[0]->Cast<SelectStatement>();
		if (!stmt.node || stmt.node->type != QueryNodeType::SELECT_NODE) {
			return nullptr;
		}
		auto &snode = stmt.node->Cast<SelectNode>();
		if (snode.select_list.size() != 1) {
			return nullptr;
		}
		return std::move(snode.select_list[0]);
	} catch (...) {
		return nullptr;
	}
}

unique_ptr<TableRef> MakeTableRefFromName(ClientContext &context, const string &table_name, const string &alias) {
	auto stmts = duckdb_compat::ParseStatements(context, "SELECT * FROM " + table_name);
	if (stmts.size() == 1 && stmts[0]->type == StatementType::SELECT_STATEMENT) {
		auto &stmt = stmts[0]->Cast<SelectStatement>();
		if (stmt.node && stmt.node->type == QueryNodeType::SELECT_NODE) {
			auto &snode = stmt.node->Cast<SelectNode>();
			if (snode.from_table && snode.from_table->type == TableReferenceType::BASE_TABLE) {
				snode.from_table->alias = duckdb_compat::FunctionName(alias);
				return std::move(snode.from_table);
			}
		}
	}
	auto bt = make_uniq<BaseTableRef>();
	SetBaseTableName(*bt, table_name);
	bt->alias = duckdb_compat::FunctionName(alias);
	return bt;
}

bool ReferencesAnyAlias(const ParsedExpression &expr, const unordered_set<string> &pruned_aliases) {
	if (pruned_aliases.empty()) {
		return false;
	}
	bool found = false;
	if (expr.GetExpressionClass() == ExpressionClass::COLUMN_REF) {
		const auto &cr = expr.Cast<ColumnRefExpression>();
		auto names = GetColumnNameStrings(cr);
		if (names.size() >= 2) {
			if (pruned_aliases.count(StringUtil::Lower(names[0]))) {
				return true;
			}
		}
	}
	ParsedExpressionIterator::EnumerateChildren(expr, [&](const ParsedExpression &child) {
		if (!found && ReferencesAnyAlias(child, pruned_aliases)) {
			found = true;
		}
	});
	return found;
}

void CollectTableRefNames(const TableRef &ref, vector<string> &out) {
	switch (ref.type) {
	case TableReferenceType::BASE_TABLE: {
		const auto &bt = ref.Cast<BaseTableRef>();
		string full = GetBaseTableFull(bt);
		if (std::find(out.begin(), out.end(), full) == out.end()) {
			out.push_back(full);
		}
		break;
	}
	case TableReferenceType::JOIN: {
		const auto &jr = ref.Cast<JoinRef>();
		if (jr.left) {
			CollectTableRefNames(*jr.left, out);
		}
		if (jr.right) {
			CollectTableRefNames(*jr.right, out);
		}
		break;
	}
	case TableReferenceType::SUBQUERY: {
		const auto &sr = ref.Cast<SubqueryRef>();
		if (sr.subquery && sr.subquery->node && sr.subquery->node->type == QueryNodeType::SELECT_NODE) {
			const auto &sn = sr.subquery->node->Cast<SelectNode>();
			if (sn.from_table) {
				CollectTableRefNames(*sn.from_table, out);
			}
		}
		break;
	}
	default:
		break;
	}
}

vector<string> ExecuteSubqueryOptions(ClientContext &context, const string &subquery_sql) {
	// Verify single SELECT_STATEMENT before executing
	auto stmts = duckdb_compat::ParseStatements(context, subquery_sql);
	if (stmts.size() != 1 || stmts[0]->type != StatementType::SELECT_STATEMENT) {
		throw InvalidInputException("decide_sql: SUBQUERY_OPTIONS must be a single SELECT statement: %s", subquery_sql);
	}
	Connection conn(*context.db);
	const string bounded_sql =
	    "SELECT DISTINCT * FROM (" + stmts[0]->ToString() + ") __anofox_opts LIMIT " +
	    std::to_string(SUBQUERY_OPTIONS_LIMIT);
	auto res = conn.Query(bounded_sql);
	if (res->HasError()) {
		return {};
	}
	vector<string> options;
	unordered_set<string> seen;
	for (idx_t r = 0; r < res->RowCount() && options.size() < SUBQUERY_OPTIONS_LIMIT; r++) {
		auto val = duckdb_compat::ResultValue(*res, 0, r);
		if (val.IsNull()) {
			continue;
		}
		auto s = val.ToString();
		if (!s.empty() && seen.insert(s).second) {
			options.push_back(std::move(s));
		}
	}
	return options;
}

struct ResolvedSlotValue {
	bool active = true;
	bool bool_val = true;
	string chosen_str;
	unique_ptr<ParsedExpression> expr_override;
	double probability = 1.0;
};

struct SlotMeta {
	DecideTemplateSlot slot;
	vector<string> subquery_options;
	string parent_optional_id;
	bool force_false = false;
};

void TagParentOptional(const ParsedExpression &expr, const string &current_opt_id,
                       unordered_map<string, string> &child_to_opt, idx_t &walk_idx) {
	if (expr.GetExpressionType() == ExpressionType::FUNCTION) {
		const auto &fn = expr.Cast<FunctionExpression>();
		const auto fname = StringUtil::Lower(GetFnName(fn));
		if (fname == SENTINEL_OPT_WHERE || fname == SENTINEL_OPT_AND || fname == SENTINEL_OPT_LIMIT) {
			string opt_id = "__anofox_slot_" + std::to_string(walk_idx++);
			for (const auto *c : GetFnChildPtrs(fn)) {
				TagParentOptional(*c, opt_id, child_to_opt, walk_idx);
			}
			return;
		}
		if (fname == SENTINEL_SLOT_EXPR || fname == SENTINEL_SLOT_CALL || fname == SENTINEL_SLOT_SUBQUERY ||
		    fname == SENTINEL_SLOT_TYPED || fname == SENTINEL_SLOT_ORDER) {
			string my_id = "__anofox_slot_" + std::to_string(walk_idx++);
			if (!current_opt_id.empty()) {
				child_to_opt[my_id] = current_opt_id;
			}
			if (fname == SENTINEL_SLOT_SUBQUERY || fname == SENTINEL_SLOT_TYPED) {
				return;
			}
		}
	}
	ParsedExpressionIterator::EnumerateChildren(
	    expr, [&](const ParsedExpression &child) { TagParentOptional(child, current_opt_id, child_to_opt, walk_idx); });
}

void ComputeParentOptionalsQueryNode(const QueryNode &node, unordered_map<string, string> &child_to_opt,
                                      idx_t &walk_idx);

void TagParentOptionalTableRef(const TableRef &ref, unordered_map<string, string> &child_to_opt, idx_t &walk_idx) {
	switch (ref.type) {
	case TableReferenceType::TABLE_FUNCTION: {
		const auto &tf = ref.Cast<TableFunctionRef>();
		if (tf.function && tf.function->GetExpressionType() == ExpressionType::FUNCTION) {
			const auto &fn = tf.function->Cast<FunctionExpression>();
			if (StringUtil::Lower(GetFnName(fn)) == SENTINEL_SLOT_TABLE) {
				walk_idx++;
			}
		}
		break;
	}
	case TableReferenceType::SUBQUERY: {
		const auto &sr = ref.Cast<SubqueryRef>();
		if (sr.subquery && sr.subquery->node) {
			ComputeParentOptionalsQueryNode(*sr.subquery->node, child_to_opt, walk_idx);
		}
		break;
	}
	case TableReferenceType::JOIN: {
		const auto &jr = ref.Cast<JoinRef>();
		if (jr.left) {
			TagParentOptionalTableRef(*jr.left, child_to_opt, walk_idx);
		}
		string opt_id;
		const ParsedExpression *opt_cond = nullptr;
		if (jr.condition && jr.condition->GetExpressionType() == ExpressionType::FUNCTION) {
			const auto &fn = jr.condition->Cast<FunctionExpression>();
			const auto fname = StringUtil::Lower(GetFnName(fn));
			if (fname == SENTINEL_OPT_JOIN) {
				opt_id = "__anofox_slot_" + std::to_string(walk_idx++);
				auto children = GetFnChildPtrs(fn);
				if (!children.empty()) {
					opt_cond = children[0];
				}
			} else if (fname == SENTINEL_OPT_JOIN_USING) {
				opt_id = "__anofox_slot_" + std::to_string(walk_idx++);
			}
		}
		if (jr.right) {
			TagParentOptionalTableRef(*jr.right, child_to_opt, walk_idx);
		}
		if (opt_cond) {
			TagParentOptional(*opt_cond, opt_id, child_to_opt, walk_idx);
		} else if (jr.condition && opt_id.empty()) {
			TagParentOptional(*jr.condition, "", child_to_opt, walk_idx);
		}
		break;
	}
	default:
		break;
	}
}

void ComputeParentOptionalsQueryNode(const QueryNode &node, unordered_map<string, string> &child_to_opt,
                                      idx_t &walk_idx) {
	for (const auto &cte : node.cte_map.map) {
		if (cte.second) {
			if (auto *cte_node = GetCteNodeMutImpl(const_cast<CommonTableExpressionInfo &>(*cte.second), 0)) {
				ComputeParentOptionalsQueryNode(*cte_node, child_to_opt, walk_idx);
			}
		}
	}
	if (node.type == QueryNodeType::SELECT_NODE) {
		const auto &sel = node.Cast<SelectNode>();
		if (sel.from_table) {
			TagParentOptionalTableRef(*sel.from_table, child_to_opt, walk_idx);
		}
		for (const auto &expr : sel.select_list) {
			if (expr) {
				TagParentOptional(*expr, "", child_to_opt, walk_idx);
			}
		}
		if (sel.where_clause) {
			TagParentOptional(*sel.where_clause, "", child_to_opt, walk_idx);
		}
		if (sel.having) {
			TagParentOptional(*sel.having, "", child_to_opt, walk_idx);
		}
		if (sel.qualify) {
			TagParentOptional(*sel.qualify, "", child_to_opt, walk_idx);
		}
	} else if (node.type == QueryNodeType::SET_OPERATION_NODE) {
		const auto &setop = node.Cast<SetOperationNode>();
		for (const auto &child : setop.children) {
			if (child) {
				ComputeParentOptionalsQueryNode(*child, child_to_opt, walk_idx);
			}
		}
	}
	for (const auto &mod : node.modifiers) {
		if (!mod) {
			continue;
		}
		if (mod->type == ResultModifierType::ORDER_MODIFIER) {
			for (const auto &ord : mod->Cast<OrderModifier>().orders) {
				if (ord.expression) {
					TagParentOptional(*ord.expression, "", child_to_opt, walk_idx);
				}
			}
		} else if (mod->type == ResultModifierType::LIMIT_MODIFIER) {
			const auto &lm = mod->Cast<LimitModifier>();
			if (lm.limit) {
				TagParentOptional(*lm.limit, "", child_to_opt, walk_idx);
			}
			if (lm.offset) {
				TagParentOptional(*lm.offset, "", child_to_opt, walk_idx);
			}
		}
	}
}

string DateSlotBoundIso(const string &slot_name, const DecideDateSpan &span, bool is_second_date) {
	auto lower = StringUtil::Lower(slot_name);
	if (lower.find("to") != string::npos || lower.find("end") != string::npos || lower.find("before") != string::npos ||
	    lower.find("until") != string::npos || lower.find("max") != string::npos) {
		return span.to_iso;
	}
	if (lower.find("from") != string::npos || lower.find("start") != string::npos ||
	    lower.find("after") != string::npos || lower.find("since") != string::npos ||
	    lower.find("min") != string::npos) {
		return span.from_iso;
	}
	return is_second_date ? span.to_iso : span.from_iso;
}

unique_ptr<ParsedExpression> MakeDateConstant(const string &iso_date) {
	auto d = Date::FromString(iso_date);
	return duckdb_compat::ParsedConstant(Value::DATE(d));
}

unique_ptr<ParsedExpression> MakeNumberConstant(const DecideNumberCandidate &num) {
	if (num.is_integer) {
		auto iv = static_cast<int64_t>(std::llround(num.value));
		return duckdb_compat::ParsedConstant(Value::BIGINT(iv));
	}
	return duckdb_compat::ParsedConstant(Value::DOUBLE(num.value));
}

// --- AST Specialization ---

struct SpecializerState {
	ClientContext &context;
	const unordered_map<string, ResolvedSlotValue> &resolved;
	unordered_set<string> pruned_aliases;
	idx_t slot_counter = 0;
	bool drop_current_item = false;

	string NextId() {
		return "__anofox_slot_" + std::to_string(slot_counter++);
	}
};

unique_ptr<ParsedExpression> SpecializeExpr(unique_ptr<ParsedExpression> expr, SpecializerState &st) {
	if (!expr) {
		return nullptr;
	}
	if (expr->GetExpressionType() == ExpressionType::FUNCTION) {
		auto &fn = expr->Cast<FunctionExpression>();
		const auto fname = StringUtil::Lower(GetFnName(fn));

		if (fname == SENTINEL_OPT_WHERE || fname == SENTINEL_OPT_AND) {
			string id = st.NextId();
			auto it = st.resolved.find(id);
			bool keep = (it == st.resolved.end()) ? true : it->second.bool_val;
			auto children = TakeFnChildExprs(fn);
			if (!keep || children.empty()) {
				for (auto &c : children) {
					SpecializeExpr(std::move(c), st);
				}
				return nullptr;
			}
			auto inner = SpecializeExpr(std::move(children[0]), st);
			if (!inner || ReferencesAnyAlias(*inner, st.pruned_aliases)) {
				return nullptr;
			}
			return inner;
		}

		if (fname == SENTINEL_OPT_LIMIT) {
			string id = st.NextId();
			auto it = st.resolved.find(id);
			bool keep = (it == st.resolved.end()) ? true : it->second.bool_val;
			auto children = TakeFnChildExprs(fn);
			if (!keep || children.empty()) {
				for (auto &c : children) {
					SpecializeExpr(std::move(c), st);
				}
				return nullptr;
			}
			return SpecializeExpr(std::move(children[0]), st);
		}

		if (fname == SENTINEL_SLOT_EXPR) {
			string id = st.NextId();
			auto children = GetFnChildPtrs(fn);
			string orig_alias = GetExprAlias(*expr);
			auto it = st.resolved.find(id);
			string chosen = (it != st.resolved.end() && !it->second.chosen_str.empty())
			                    ? it->second.chosen_str
			                    : (children.size() >= 2 ? children[1]->ToString() : "");
			if (StringUtil::CIEquals(chosen, "NONE") || StringUtil::CIEquals(chosen, "\"NONE\"")) {
				st.drop_current_item = true;
				return nullptr;
			}
			auto parsed = ParseSingleExpression(st.context, chosen);
			if (!parsed) {
				parsed = duckdb_compat::ParsedConstant(Value(chosen));
			}
			if (!orig_alias.empty()) {
				SetExprAlias(*parsed, orig_alias);
			}
			if (ReferencesAnyAlias(*parsed, st.pruned_aliases)) {
				st.drop_current_item = true;
				return nullptr;
			}
			return parsed;
		}

		if (fname == SENTINEL_SLOT_CALL) {
			string id = st.NextId();
			auto children = TakeFnChildExprs(fn);
			string orig_alias = GetExprAlias(*expr);
			auto it = st.resolved.find(id);
			string chosen_fn = "SUM";
			if (it != st.resolved.end() && !it->second.chosen_str.empty()) {
				chosen_fn = it->second.chosen_str;
			} else if (children.size() >= 2) {
				auto opts = SplitCommaOptions(ExtractStringArg(*children[1]));
				if (!opts.empty()) {
					chosen_fn = opts[0];
				}
			}
			vector<unique_ptr<ParsedExpression>> new_args;
			for (idx_t i = 2; i < children.size(); i++) {
				auto arg = SpecializeExpr(std::move(children[i]), st);
				if (arg) {
					new_args.push_back(std::move(arg));
				}
			}
			auto res = make_uniq<FunctionExpression>(duckdb_compat::FunctionName(chosen_fn), std::move(new_args), nullptr,
			                                         nullptr, IsFnDistinct(fn));
			if (!orig_alias.empty()) {
				SetExprAlias(*res, orig_alias);
			}
			return res;
		}

		if (fname == SENTINEL_SLOT_SUBQUERY) {
			string id = st.NextId();
			auto it = st.resolved.find(id);
			string chosen = (it != st.resolved.end()) ? it->second.chosen_str : "";
			string orig_alias = GetExprAlias(*expr);
			auto res = duckdb_compat::ParsedConstant(Value(chosen));
			if (!orig_alias.empty()) {
				SetExprAlias(*res, orig_alias);
			}
			return res;
		}

		if (fname == SENTINEL_SLOT_TYPED) {
			string id = st.NextId();
			auto it = st.resolved.find(id);
			string orig_alias = GetExprAlias(*expr);
			unique_ptr<ParsedExpression> res;
			if (it != st.resolved.end() && it->second.expr_override) {
				res = it->second.expr_override->Copy();
			} else {
				res = duckdb_compat::ParsedConstant(Value(0));
			}
			if (!orig_alias.empty()) {
				SetExprAlias(*res, orig_alias);
			}
			return res;
		}

		if (fname == SENTINEL_SLOT_ORDER) {
			string id = st.NextId();
			auto children = TakeFnChildExprs(fn);
			if (children.size() >= 3) {
				return SpecializeExpr(std::move(children[2]), st);
			}
			return expr;
		}
	}

	// Handle ConjunctionExpression(AND) specially so pruned OPTIONAL_AND terms are cleanly dropped
	if (expr->GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
		auto &conj = expr->Cast<ConjunctionExpression>();
		vector<unique_ptr<ParsedExpression>> kept;
		for (auto &child : GetConjChildrenMutImpl(conj, 0)) {
			auto spec = SpecializeExpr(std::move(child), st);
			if (spec && !ReferencesAnyAlias(*spec, st.pruned_aliases)) {
				kept.push_back(std::move(spec));
			}
		}
		if (kept.empty()) {
			return nullptr;
		}
		if (kept.size() == 1) {
			return std::move(kept[0]);
		}
		return make_uniq<ConjunctionExpression>(ExpressionType::CONJUNCTION_AND, std::move(kept));
	}

	ParsedExpressionIterator::EnumerateChildren(*expr, [&](unique_ptr<ParsedExpression> &child) {
		child = SpecializeExpr(std::move(child), st);
	});
	return expr;
}

void RecordPrunedAliases(const TableRef &ref, unordered_set<string> &pruned) {
	auto al = IdToStr(ref.alias);
	if (!al.empty()) {
		pruned.insert(StringUtil::Lower(al));
	}
	if (ref.type == TableReferenceType::BASE_TABLE) {
		const auto &bt = ref.Cast<BaseTableRef>();
		pruned.insert(StringUtil::Lower(GetBaseTableName(bt)));
	}
}

bool HasAggregateFunction(const ParsedExpression &expr) {
	if (expr.GetExpressionType() == ExpressionType::FUNCTION) {
		const auto &fn = expr.Cast<FunctionExpression>();
		auto upper = StringUtil::Upper(GetFnName(fn));
		static const unordered_set<string> aggs = {"SUM",        "AVG",       "COUNT",    "MIN",      "MAX",
		                                           "MEDIAN",     "STDDEV",    "STDDEV_SAMP", "STDDEV_POP",
		                                           "VARIANCE",   "VAR_SAMP",  "VAR_POP",  "STRING_AGG",
		                                           "ARRAY_AGG",  "LIST",      "ANY_VALUE", "FIRST",   "LAST",
		                                           "APPROX_COUNT_DISTINCT", "QUANTILE_CONT", "QUANTILE_DISC"};
		if (aggs.count(upper)) {
			return true;
		}
	}
	bool found = false;
	ParsedExpressionIterator::EnumerateChildren(expr, [&](const ParsedExpression &child) {
		if (!found && HasAggregateFunction(child)) {
			found = true;
		}
	});
	return found;
}

void SpecializeQueryNode(QueryNode &node, SpecializerState &st);

unique_ptr<TableRef> SpecializeTableRef(unique_ptr<TableRef> ref, SpecializerState &st) {
	if (!ref) {
		return nullptr;
	}
	switch (ref->type) {
	case TableReferenceType::TABLE_FUNCTION: {
		auto &tf = ref->Cast<TableFunctionRef>();
		if (tf.function && tf.function->GetExpressionType() == ExpressionType::FUNCTION) {
			auto &fn = tf.function->Cast<FunctionExpression>();
			if (StringUtil::Lower(GetFnName(fn)) == SENTINEL_SLOT_TABLE) {
				string id = st.NextId();
				auto it = st.resolved.find(id);
				string chosen_table;
				if (it != st.resolved.end() && !it->second.chosen_str.empty()) {
					chosen_table = it->second.chosen_str;
				} else {
					const auto children = GetFnChildPtrs(fn);
					if (children.size() >= 2) {
						chosen_table = ExtractStringArg(*children[1]);
					}
				}
				return MakeTableRefFromName(st.context, chosen_table, IdToStr(ref->alias));
			}
		}
		return ref;
	}
	case TableReferenceType::SUBQUERY: {
		auto &sr = ref->Cast<SubqueryRef>();
		if (sr.subquery && sr.subquery->node) {
			SpecializeQueryNode(*sr.subquery->node, st);
		}
		return ref;
	}
	case TableReferenceType::JOIN: {
		auto &jr = ref->Cast<JoinRef>();
		jr.left = SpecializeTableRef(std::move(jr.left), st);
		bool is_opt_join = false;
		bool is_using = false;
		vector<string> using_cols;
		unique_ptr<ParsedExpression> real_cond;
		if (jr.condition && jr.condition->GetExpressionType() == ExpressionType::FUNCTION) {
			auto &fn = jr.condition->Cast<FunctionExpression>();
			const auto fname = StringUtil::Lower(GetFnName(fn));
			auto children = TakeFnChildExprs(fn);
			if (fname == SENTINEL_OPT_JOIN && !children.empty()) {
				is_opt_join = true;
				real_cond = std::move(children[0]);
			} else if (fname == SENTINEL_OPT_JOIN_USING) {
				is_opt_join = true;
				is_using = true;
				for (const auto &c : children) {
					using_cols.push_back(ExtractStringArg(*c));
				}
			}
		}
		if (is_opt_join) {
			string id = st.NextId();
			auto it = st.resolved.find(id);
			bool keep = (it == st.resolved.end()) ? true : it->second.bool_val;
			if (!keep) {
				if (jr.right) {
					RecordPrunedAliases(*jr.right, st.pruned_aliases);
					SpecializeTableRef(std::move(jr.right), st);
				}
				if (real_cond) {
					SpecializeExpr(std::move(real_cond), st);
				}
				return std::move(jr.left);
			}
			jr.right = SpecializeTableRef(std::move(jr.right), st);
			if (is_using) {
				jr.condition.reset();
				jr.using_columns.clear();
				for (auto &uc : using_cols) {
					jr.using_columns.emplace_back(uc);
				}
			} else {
				jr.condition = SpecializeExpr(std::move(real_cond), st);
			}
			return ref;
		}
		jr.right = SpecializeTableRef(std::move(jr.right), st);
		if (jr.condition) {
			jr.condition = SpecializeExpr(std::move(jr.condition), st);
		}
		return ref;
	}
	default:
		return ref;
	}
}

void SpecializeQueryNode(QueryNode &qnode, SpecializerState &st) {
	for (auto &cte : qnode.cte_map.map) {
		if (cte.second) {
			if (auto *cte_node = GetCteNodeMutImpl(*cte.second, 0)) {
				SpecializeQueryNode(*cte_node, st);
			}
		}
	}

	unordered_set<string> surviving_aliases;
	unordered_set<string> dropped_aliases;
	if (qnode.type == QueryNodeType::SELECT_NODE) {
		auto &node = qnode.Cast<SelectNode>();
		// Traversal order MUST match CollectSlotsFromQueryNode in decide_peg_dialect.cpp:
		// 1. FROM / JOINs (populates st.pruned_aliases for pruned OPTIONAL_JOINs first!)
		if (node.from_table) {
			node.from_table = SpecializeTableRef(std::move(node.from_table), st);
		}

		// 2. SELECT list
		vector<unique_ptr<ParsedExpression>> new_select;
		bool any_agg = false;
		for (auto &expr : node.select_list) {
			string orig_al = expr ? GetExprAlias(*expr) : "";
			st.drop_current_item = false;
			auto spec = SpecializeExpr(std::move(expr), st);
			if (!st.drop_current_item && spec && !ReferencesAnyAlias(*spec, st.pruned_aliases)) {
				auto al = GetExprAlias(*spec);
				if (!al.empty()) {
					surviving_aliases.insert(StringUtil::Lower(al));
				}
				if (HasAggregateFunction(*spec)) {
					any_agg = true;
				}
				new_select.push_back(std::move(spec));
			} else if (!orig_al.empty()) {
				dropped_aliases.insert(StringUtil::Lower(orig_al));
			}
		}
		node.select_list = std::move(new_select);
		if (node.select_list.empty()) {
			node.select_list.push_back(make_uniq<StarExpression>());
		}
		// Drop GROUP BY ALL if no aggregate functions remain in SELECT
		if (!any_agg && node.aggregate_handling == AggregateHandling::FORCE_AGGREGATES &&
		    node.groups.group_expressions.empty()) {
			node.aggregate_handling = AggregateHandling::STANDARD_HANDLING;
		}

		// 3. WHERE
		if (node.where_clause) {
			node.where_clause = SpecializeExpr(std::move(node.where_clause), st);
			if (node.where_clause && ReferencesAnyAlias(*node.where_clause, st.pruned_aliases)) {
				node.where_clause.reset();
			}
		}

		// 4. HAVING
		if (node.having) {
			node.having = SpecializeExpr(std::move(node.having), st);
			if (node.having && ReferencesAnyAlias(*node.having, st.pruned_aliases)) {
				node.having.reset();
			}
		}

		// 5. QUALIFY
		if (node.qualify) {
			node.qualify = SpecializeExpr(std::move(node.qualify), st);
			if (node.qualify && ReferencesAnyAlias(*node.qualify, st.pruned_aliases)) {
				node.qualify.reset();
			}
		}
	} else if (qnode.type == QueryNodeType::SET_OPERATION_NODE) {
		auto &setop = qnode.Cast<SetOperationNode>();
		for (auto &child : setop.children) {
			if (child) {
				SpecializeQueryNode(*child, st);
			}
		}
	}

	// 6. Modifiers (ORDER BY, LIMIT)
	vector<unique_ptr<ResultModifier>> new_mods;
	for (auto &mod : qnode.modifiers) {
		if (!mod) {
			continue;
		}
		if (mod->type == ResultModifierType::ORDER_MODIFIER) {
			auto &om = mod->Cast<OrderModifier>();
			vector<OrderByNode> new_orders;
			for (auto &ord : om.orders) {
				if (ord.expression && ord.expression->GetExpressionType() == ExpressionType::FUNCTION) {
					auto &fn = ord.expression->Cast<FunctionExpression>();
					if (StringUtil::Lower(GetFnName(fn)) == SENTINEL_SLOT_ORDER) {
						string id = "__anofox_slot_" + std::to_string(st.slot_counter);
						auto it = st.resolved.find(id);
						if (it != st.resolved.end()) {
							if (StringUtil::CIEquals(it->second.chosen_str, "ASC")) {
								ord.type = OrderType::ASCENDING;
							} else if (StringUtil::CIEquals(it->second.chosen_str, "DESC")) {
								ord.type = OrderType::DESCENDING;
							}
						}
					}
				}
				ord.expression = SpecializeExpr(std::move(ord.expression), st);
				if (ord.expression && !ReferencesAnyAlias(*ord.expression, st.pruned_aliases)) {
					bool is_dropped_alias = false;
					if (ord.expression->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
						auto names = GetColumnNameStrings(ord.expression->Cast<ColumnRefExpression>());
						if (names.size() == 1 && dropped_aliases.count(StringUtil::Lower(names[0]))) {
							is_dropped_alias = true;
						}
					}
					if (!is_dropped_alias) {
						new_orders.push_back(std::move(ord));
					}
				}
			}
			if (!new_orders.empty()) {
				om.orders = std::move(new_orders);
				new_mods.push_back(std::move(mod));
			}
		} else if (mod->type == ResultModifierType::LIMIT_MODIFIER) {
			auto &lm = mod->Cast<LimitModifier>();
			if (lm.limit) {
				lm.limit = SpecializeExpr(std::move(lm.limit), st);
			}
			if (lm.offset) {
				lm.offset = SpecializeExpr(std::move(lm.offset), st);
			}
			if (lm.limit) {
				new_mods.push_back(std::move(mod));
			}
		} else {
			new_mods.push_back(std::move(mod));
		}
	}
	qnode.modifiers = std::move(new_mods);
}

string BuildDecisionsJson(const DecideSqlResult &res, const DecidePromptLiterals &literals,
                          const vector<DecideQuestion> &questions, const vector<DecideAnswer> &answers) {
	auto *doc = duckdb_yyjson::yyjson_mut_doc_new(nullptr);
	auto *root = duckdb_yyjson::yyjson_mut_obj(doc);
	duckdb_yyjson::yyjson_mut_doc_set_root(doc, root);

	duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, root, "status", res.status.c_str());
	duckdb_yyjson::yyjson_mut_obj_add_real(doc, root, "confidence", res.confidence);

	auto *lit_obj = duckdb_yyjson::yyjson_mut_obj(doc);
	auto *dates_arr = duckdb_yyjson::yyjson_mut_arr(doc);
	for (const auto &d : literals.date_spans) {
		auto *do_obj = duckdb_yyjson::yyjson_mut_obj(doc);
		duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, do_obj, "from", d.from_iso.c_str());
		duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, do_obj, "to", d.to_iso.c_str());
		duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, do_obj, "label", d.label.c_str());
		duckdb_yyjson::yyjson_mut_arr_append(dates_arr, do_obj);
	}
	duckdb_yyjson::yyjson_mut_obj_add_val(doc, lit_obj, "date_spans", dates_arr);

	auto *nums_arr = duckdb_yyjson::yyjson_mut_arr(doc);
	for (const auto &n : literals.numbers) {
		auto *no_obj = duckdb_yyjson::yyjson_mut_obj(doc);
		duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, no_obj, "raw", n.raw.c_str());
		duckdb_yyjson::yyjson_mut_obj_add_real(doc, no_obj, "value", n.value);
		duckdb_yyjson::yyjson_mut_obj_add_bool(doc, no_obj, "looks_like_limit", n.looks_like_limit);
		duckdb_yyjson::yyjson_mut_arr_append(nums_arr, no_obj);
	}
	duckdb_yyjson::yyjson_mut_obj_add_val(doc, lit_obj, "numbers", nums_arr);
	duckdb_yyjson::yyjson_mut_obj_add_val(doc, root, "literals", lit_obj);

	auto *q_arr = duckdb_yyjson::yyjson_mut_arr(doc);
	for (idx_t i = 0; i < questions.size() && i < answers.size(); i++) {
		auto *qo = duckdb_yyjson::yyjson_mut_obj(doc);
		duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, qo, "id", questions[i].id.c_str());
		duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, qo, "kind", questions[i].kind.c_str());
		duckdb_yyjson::yyjson_mut_obj_add_real(doc, qo, "probability", answers[i].probability);
		if (!answers[i].choice.empty()) {
			duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, qo, "choice", answers[i].choice.c_str());
		}
		duckdb_yyjson::yyjson_mut_arr_append(q_arr, qo);
	}
	duckdb_yyjson::yyjson_mut_obj_add_val(doc, root, "decisions", q_arr);

	char *raw = duckdb_yyjson::yyjson_mut_write(doc, 0, nullptr);
	string out = raw ? string(raw) : "{}";
	if (raw) {
		free(raw);
	}
	duckdb_yyjson::yyjson_mut_doc_free(doc);
	return out;
}

string StripOuterQuotes(const string &s) {
	if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
		return s.substr(1, s.size() - 2);
	}
	return s;
}

bool IsNoneLiteral(const string &opt) {
	auto u = StringUtil::Upper(StripOuterQuotes(opt));
	return u == "NONE";
}

// Convert "t0.\"VendorID\"" or "t0.\"passenger_count\"" into a clean human-readable label
// like "VendorID (vendor id)" or "passenger_count (passenger count)" so NLI / decision models
// match natural language words ("passengers", "vendor", "fare") reliably.
string HumanizeColumnOption(const string &raw_opt, const unordered_map<string, string> &col_comments) {
	if (IsNoneLiteral(raw_opt)) {
		return "NONE (none / omit)";
	}
	string col = raw_opt;
	auto dot = col.rfind('.');
	if (dot != string::npos) {
		col = col.substr(dot + 1);
	}
	col = StripOuterQuotes(col);
	string words;
	for (size_t i = 0; i < col.size(); ++i) {
		char c = col[i];
		if (c == '_' || c == '-' || c == ' ') {
			if (!words.empty() && words.back() != ' ') {
				words.push_back(' ');
			}
			continue;
		}
		if (i > 0 && std::isupper(static_cast<unsigned char>(c))) {
			char prev = col[i - 1];
			bool prev_lower = std::islower(static_cast<unsigned char>(prev)) != 0;
			bool next_lower = (i + 1 < col.size() && std::islower(static_cast<unsigned char>(col[i + 1])) != 0);
			if ((prev_lower || (std::isupper(static_cast<unsigned char>(prev)) && next_lower)) && !words.empty() &&
			    words.back() != ' ') {
				words.push_back(' ');
			}
		}
		words.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
	}
	string label = col;
	if (!words.empty() && !StringUtil::CIEquals(words, col)) {
		label += " (" + words + ")";
	}
	auto cit = col_comments.find(StringUtil::Lower(col));
	if (cit != col_comments.end() && !cit->second.empty()) {
		label += " - " + cit->second;
	}
	return label;
}

string HumanizeClauseSql(const string &clause_sql, const vector<SlotMeta> &metas,
                         const unordered_map<string, ResolvedSlotValue> &resolved) {
	string out = clause_sql;
	for (const auto &m : metas) {
		if (m.slot.kind != DecideSlotKind::TYPED_LITERAL) {
			continue;
		}
		string pat = "__anofox_slot_typed('" + m.slot.slot_name + "', '" + m.slot.typed_kind + "')";
		string repl = m.slot.slot_name.empty() ? m.slot.typed_kind : m.slot.slot_name;
		auto rit = resolved.find(m.slot.sentinel_id);
		if (rit != resolved.end() && !rit->second.chosen_str.empty()) {
			repl = rit->second.chosen_str;
		}
		out = StringUtil::Replace(out, pat, repl);
	}
	return out;
}

void BuildSemanticChoiceQuestion(const DecideTemplateSlot &s, const unordered_map<string, string> &col_comments,
                                 DecideQuestion &q, vector<string> &raw_opts_out) {
	raw_opts_out = s.options;
	q.kind = "choice";
	q.options.clear();
	const string sname = StringUtil::Lower(s.slot_name);

	if (s.kind == DecideSlotKind::CALL_CHOICE) {
		q.instruction = "Which aggregation does the user ask for?";
		for (const auto &opt : s.options) {
			const string u = StringUtil::Upper(opt);
			if (u == "SUM") {
				q.options.push_back("sum / total");
			} else if (u == "AVG") {
				q.options.push_back("average / mean");
			} else if (u == "MIN") {
				q.options.push_back("minimum / lowest");
			} else if (u == "MAX") {
				q.options.push_back("maximum / highest");
			} else if (u == "COUNT") {
				q.options.push_back("count of rows");
			} else if (u == "MEDIAN") {
				q.options.push_back("median");
			} else {
				q.options.push_back(opt);
			}
		}
		return;
	}

	if (s.kind == DecideSlotKind::ORDER_DIRECTION) {
		q.instruction = "How should the results be sorted?";
		for (const auto &opt : s.options) {
			const string u = StringUtil::Upper(opt);
			if (u == "DESC") {
				q.options.push_back("descending (highest / top first)");
			} else if (u == "ASC") {
				q.options.push_back("ascending (lowest / bottom first)");
			} else {
				q.options.push_back(opt);
			}
		}
		return;
	}

	if (s.kind == DecideSlotKind::TABLE_CHOICE) {
		q.instruction = "Which table contains the data needed to answer the user's request?";
		q.options = s.options;
		return;
	}

	// CHOICE_EXPR specializations
	bool looks_like_period = (sname == "period");
	if (!looks_like_period) {
		for (const auto &opt : s.options) {
			if (StringUtil::Lower(opt).find("date_trunc(") != string::npos) {
				looks_like_period = true;
				break;
			}
		}
	}

	if (looks_like_period) {
		q.instruction = "Which time period breakdown is requested (or no time grouping)?";
		for (const auto &opt : s.options) {
			const string lo = StringUtil::Lower(opt);
			if (IsNoneLiteral(opt)) {
				q.options.push_back("NONE (no time grouping)");
			} else if (lo.find("'day'") != string::npos) {
				q.options.push_back("daily (by day)");
			} else if (lo.find("'week'") != string::npos) {
				q.options.push_back("weekly (by week)");
			} else if (lo.find("'month'") != string::npos) {
				q.options.push_back("monthly (by month)");
			} else if (lo.find("'quarter'") != string::npos) {
				q.options.push_back("quarterly (by quarter)");
			} else if (lo.find("'year'") != string::npos) {
				q.options.push_back("yearly (by year)");
			} else {
				q.options.push_back(opt);
			}
		}
		return;
	}

	if (sname == "dim") {
		q.instruction = "Which grouping dimension ('by X' or 'per X') does the user ask for?";
		for (const auto &opt : s.options) {
			q.options.push_back(IsNoneLiteral(opt) ? "NONE (no grouping dimension)"
			                                       : HumanizeColumnOption(opt, col_comments));
		}
		return;
	}

	if (sname == "metric" || sname == "filter_metric") {
		q.instruction = (sname == "metric") ? "Which numeric column does the user want to measure?"
		                                    : "Which numeric column does the user filter on?";
		for (const auto &opt : s.options) {
			q.options.push_back(HumanizeColumnOption(opt, col_comments));
		}
		return;
	}

	if (sname == "grain") {
		q.instruction = "Which time grain (day, week, month, quarter, year) matches the user's request?";
		q.options = s.options;
		return;
	}

	q.instruction = "Which option for '" + (s.slot_name.empty() ? s.sentinel_id : s.slot_name) +
	                "' best matches the user's request?";
	for (const auto &opt : s.options) {
		q.options.push_back(IsNoneLiteral(opt) ? "NONE (omit / none)" : opt);
	}
}

} // namespace

unique_ptr<SelectStatement> VerifyDecideSqlBind(ClientContext &context, const string &sql, string &error_out) {
	try {
		auto stmts = duckdb_compat::ParseStatements(context, sql);
		if (stmts.size() != 1 || stmts[0]->type != StatementType::SELECT_STATEMENT) {
			error_out = "Expected a single SELECT statement";
			return nullptr;
		}
		auto stmt = unique_ptr_cast<SQLStatement, SelectStatement>(std::move(stmts[0]));
		auto bind_check = [&]() {
			auto copy = unique_ptr_cast<SQLStatement, SelectStatement>(stmt->Copy());
			auto binder = Binder::CreateBinder(context);
			binder->Bind(*static_cast<SQLStatement *>(copy.get()));
		};
		if (context.transaction.HasActiveTransaction()) {
			bind_check();
		} else {
			context.RunFunctionInTransaction(bind_check);
		}
		return stmt;
	} catch (std::exception &ex) {
		error_out = ex.what();
		return nullptr;
	}
}

DecideSqlResult ExecuteDecideSql(ClientContext &context, const DecideSqlOptions &options) {
	DecideSqlResult result;

	// Resolve model up-front (atomically enforces local_only and model existence)
	const string model_id = options.model.empty() ? DecideDefaultModel(context) : options.model;
	const bool from_setting = options.model.empty();
	auto entry = DecideResolveModel(context, "decide_sql", model_id, from_setting, options.local_only);

	string template_sql;
	string schema_context;
	unordered_map<string, string> col_comments;
	double stage1_conf = 1.0;

	if (options.template_sql.has_value() && !options.template_sql->empty()) {
		template_sql = *options.template_sql;
	} else {
		// Stage 1: Introspect catalog without sampling every table; only winner + FK neighbors are sampled below.
		vector<string> skipped_notes;
		vector<DecideSqlRelation> relations;
		DecideSqlScope introspect_scope = options.scope;
		introspect_scope.sample_values = false;
		auto introspect = [&]() {
			relations = DecideIntrospectCatalog(context, introspect_scope, &skipped_notes);
		};
		if (context.transaction.HasActiveTransaction()) {
			introspect();
		} else {
			context.RunFunctionInTransaction(introspect);
		}
		if (relations.empty()) {
			result.status = "bind_error";
			result.bind_ok = false;
			result.has_sql = false;
			result.bind_error = "No tables or views matched the requested scope";
			if (!options.scope.catalog.empty() || !options.scope.schema.empty() || !options.scope.tables.empty()) {
				result.bind_error += " (check catalog/schema/tables filters)";
			}
			result.decisions_json = "{\"status\":\"bind_error\",\"decisions\":[]}";
			return result;
		}

		idx_t winner_idx = 0;
		if (relations.size() > 1) {
			vector<idx_t> candidates(relations.size());
			for (idx_t i = 0; i < relations.size(); i++) {
				candidates[i] = i;
			}
			DecideAnswer final_ans;
			while (candidates.size() > 1) {
				vector<idx_t> next_round;
				bool is_final_round = (candidates.size() <= STAGE1_CHUNK_SIZE);
				for (idx_t start = 0; start < candidates.size(); start += STAGE1_CHUNK_SIZE) {
					idx_t end = std::min<idx_t>(candidates.size(), start + STAGE1_CHUNK_SIZE);
					std::ostringstream state_os;
					state_os << "Question: " << options.prompt << "\n\nCandidate tables:\n";
					vector<string> opt_names;
					for (idx_t j = start; j < end; j++) {
						const auto &rel = relations[candidates[j]];
						state_os << "- " << rel.OptionDescription() << "\n";
						opt_names.push_back(rel.display_name);
					}
					DecideQuestion q;
					q.id = is_final_round ? "table_select" : ("table_select_r_" + std::to_string(start));
					q.kind = "choice";
					q.instruction = "Which table best answers the question?";
					q.options = opt_names;
					auto answers = DecideEvaluate(context, entry, state_os.str(), {q}, "decide_sql", options.local_only);
					const auto &ans = answers[0];
					if (is_final_round) {
						final_ans = ans;
					}
					idx_t picked = candidates[start];
					for (idx_t j = start; j < end; j++) {
						if (StringUtil::CIEquals(relations[candidates[j]].display_name, ans.choice)) {
							picked = candidates[j];
							break;
						}
					}
					next_round.push_back(picked);
				}
				candidates = std::move(next_round);
			}
			winner_idx = candidates[0];

			// Near-tie detection on Stage 1
			vector<pair<string, double>> dist = final_ans.distribution;
			std::sort(dist.begin(), dist.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
			double top1 = dist.empty() ? final_ans.probability : dist[0].second;
			double top2 = dist.size() >= 2 ? dist[1].second : 0.0;
			stage1_conf = top1;
			if (top1 - top2 < 0.08 || top1 < 0.40) {
				result.status = "needs_clarification";
				result.has_sql = false;
				result.has_clarification = true;
				result.confidence = top1;
				std::ostringstream clar;
				clar << "Multiple tables could answer this question: ";
				for (idx_t i = 0; i < std::min<idx_t>(dist.size(), 3); i++) {
					if (i > 0) {
						clar << ", ";
					}
					clar << "'" << dist[i].first << "' (" << StringUtil::Format("%.2f", dist[i].second) << ")";
				}
				clar << ". Please specify the table name or pass template := ...";
				result.clarification = clar.str();
				result.decisions_json = "{\"status\":\"needs_clarification\",\"decisions\":[]}";
				return result;
			}
		}

		DecideSqlRelation winner = relations[winner_idx];
		// Find direct FK neighbors (outgoing or incoming)
		vector<DecideSqlRelation> fk_neighbors;
		unordered_set<string> neighbor_seen;
		neighbor_seen.insert(StringUtil::Lower(winner.display_name));
		auto matches_rel = [](const DecideSqlRelation &r, const string &target) {
			return StringUtil::CIEquals(r.name, target) || StringUtil::CIEquals(r.display_name, target) ||
			       StringUtil::CIEquals(r.qualified_sql, target);
		};
		for (const auto &fk : winner.foreign_keys) {
			for (const auto &rel : relations) {
				if (matches_rel(rel, fk.to_relation) && neighbor_seen.insert(StringUtil::Lower(rel.display_name)).second) {
					fk_neighbors.push_back(rel);
				}
			}
		}
		for (const auto &rel : relations) {
			for (const auto &fk : rel.foreign_keys) {
				if (matches_rel(winner, fk.to_relation) &&
				    neighbor_seen.insert(StringUtil::Lower(rel.display_name)).second) {
					fk_neighbors.push_back(rel);
				}
			}
		}

		if (options.scope.sample_values) {
			DecidePopulateSampleValues(context, winner, options.scope.sample_limit);
			for (auto &nb : fk_neighbors) {
				DecidePopulateSampleValues(context, nb, options.scope.sample_limit);
			}
		}

		template_sql = SynthesizeTablePegTemplate(winner, fk_neighbors, options.scope);
		schema_context = winner.OptionDescription();
		for (const auto &col : winner.columns) {
			if (!col.comment.empty()) {
				col_comments[StringUtil::Lower(col.name)] = col.comment;
			}
		}
		for (const auto &nb : fk_neighbors) {
			schema_context += "\nRelated table: " + nb.OptionDescription();
			for (const auto &col : nb.columns) {
				if (!col.comment.empty()) {
					col_comments[StringUtil::Lower(col.name)] = col.comment;
				}
			}
		}
	}

	// Parse template into sentinel AST + slot descriptors
	auto parsed = ParseDecideTemplate(context, template_sql);
	auto literals = DecideExtractPromptLiterals(options.prompt, options.reference_date_iso);

	// Map child slots to their enclosing optional clause (if any)
	unordered_map<string, string> child_to_opt;
	if (parsed.statement->node) {
		idx_t walk_idx = 0;
		ComputeParentOptionalsQueryNode(*parsed.statement->node, child_to_opt, walk_idx);
	}

	// Prepare SlotMeta & execute SUBQUERY_OPTIONS
	vector<SlotMeta> metas;
	unordered_map<string, idx_t> id_to_meta;
	for (const auto &slot : parsed.slots) {
		SlotMeta m;
		m.slot = slot;
		auto it = child_to_opt.find(slot.sentinel_id);
		if (it != child_to_opt.end()) {
			m.parent_optional_id = it->second;
		}
		if (slot.kind == DecideSlotKind::SUBQUERY_OPTIONS && !slot.subquery_sql.empty()) {
			m.subquery_options = ExecuteSubqueryOptions(context, slot.subquery_sql);
		}
		id_to_meta[slot.sentinel_id] = metas.size();
		metas.push_back(std::move(m));
	}

	// Pre-resolve deterministic TYPED_LITERALs and propagate force_false to empty optional clauses
	unordered_map<string, ResolvedSlotValue> resolved;
	idx_t date_slot_idx = 0;
	bool has_limit_num = false;
	bool has_filter_num = false;
	for (const auto &n : literals.numbers) {
		if (n.looks_like_limit) {
			has_limit_num = true;
		} else {
			has_filter_num = true;
		}
	}

	auto mark_parent_false = [&](const SlotMeta &m) {
		if (!m.parent_optional_id.empty()) {
			auto pit = id_to_meta.find(m.parent_optional_id);
			if (pit != id_to_meta.end()) {
				metas[pit->second].force_false = true;
			}
		}
	};

	for (auto &m : metas) {
		const auto &s = m.slot;
		if (s.kind == DecideSlotKind::SUBQUERY_OPTIONS && m.subquery_options.empty()) {
			mark_parent_false(m);
		} else if (s.kind == DecideSlotKind::TYPED_LITERAL) {
			if (s.typed_kind == "DATE") {
				if (literals.date_spans.empty()) {
					mark_parent_false(m);
				} else if (literals.date_spans.size() == 1) {
					const auto &span = literals.date_spans[0];
					string iso = DateSlotBoundIso(s.slot_name, span, date_slot_idx > 0);
					if (iso.empty()) {
						// Open-ended span (e.g. "since Jan 2025" has from_iso only):
						// if slot asks for upper bound and it's empty, fall back to non-empty bound or prune optional
						if (!m.parent_optional_id.empty()) {
							mark_parent_false(m);
							date_slot_idx++;
							continue;
						}
						iso = !span.from_iso.empty() ? span.from_iso : span.to_iso;
					}
					if (iso.empty()) {
						mark_parent_false(m);
					} else {
						ResolvedSlotValue rv;
						rv.chosen_str = iso;
						rv.expr_override = MakeDateConstant(iso);
						resolved[s.sentinel_id] = std::move(rv);
					}
				}
				date_slot_idx++;
			} else if (s.typed_kind == "NUMBER") {
				bool in_limit = false;
				if (!m.parent_optional_id.empty()) {
					auto pit = id_to_meta.find(m.parent_optional_id);
					if (pit != id_to_meta.end() &&
					    metas[pit->second].slot.kind == DecideSlotKind::OPTIONAL_LIMIT) {
						in_limit = true;
					}
				}
				if (literals.numbers.empty() || (in_limit && !has_limit_num) ||
				    (!in_limit && !m.parent_optional_id.empty() && !has_filter_num)) {
					mark_parent_false(m);
				} else {
					vector<DecideNumberCandidate> matching;
					for (const auto &n : literals.numbers) {
						if (in_limit ? n.looks_like_limit : !n.looks_like_limit) {
							matching.push_back(n);
						}
					}
					if (matching.empty()) {
						matching = literals.numbers;
					}
					if (matching.size() == 1) {
						ResolvedSlotValue rv;
						rv.chosen_str = matching[0].raw;
						rv.expr_override = MakeNumberConstant(matching[0]);
						resolved[s.sentinel_id] = std::move(rv);
					}
				}
			} else if (s.typed_kind == "TEXT") {
				if (literals.strings.empty()) {
					mark_parent_false(m);
				} else if (literals.strings.size() == 1) {
					ResolvedSlotValue rv;
					rv.chosen_str = literals.strings[0].value;
					rv.expr_override = duckdb_compat::ParsedConstant(Value(literals.strings[0].value));
					resolved[s.sentinel_id] = std::move(rv);
				}
			}
		}
	}

	// Build batched DecideEvaluate questions for all active unresolved slots
	vector<DecideQuestion> batch;
	vector<idx_t> batch_meta_idx;
	vector<vector<string>> batch_raw_options;
	for (idx_t i = 0; i < metas.size(); i++) {
		const auto &m = metas[i];
		const auto &s = m.slot;
		if (m.force_false) {
			ResolvedSlotValue rv;
			rv.active = false;
			rv.bool_val = false;
			resolved[s.sentinel_id] = std::move(rv);
			continue;
		}
		if (!m.parent_optional_id.empty()) {
			auto pit = id_to_meta.find(m.parent_optional_id);
			if (pit != id_to_meta.end() && metas[pit->second].force_false) {
				continue;
			}
		}
		if (resolved.count(s.sentinel_id)) {
			continue;
		}

		DecideQuestion q;
		q.id = s.sentinel_id;
		vector<string> raw_opts;
		bool add = false;

		switch (s.kind) {
		case DecideSlotKind::OPTIONAL_JOIN:
			q.kind = "noul";
			q.instruction = "The user's request requires joining " + s.clause_sql + ".";
			add = true;
			break;
		case DecideSlotKind::OPTIONAL_WHERE:
		case DecideSlotKind::OPTIONAL_AND:
			q.kind = "noul";
			q.instruction =
			    "The user's request explicitly filters by " + HumanizeClauseSql(s.clause_sql, metas, resolved) + ".";
			add = true;
			break;
		case DecideSlotKind::OPTIONAL_LIMIT:
			q.kind = "noul";
			q.instruction =
			    "The user's request asks for a row limit (" + HumanizeClauseSql(s.clause_sql, metas, resolved) + ").";
			add = true;
			break;
		case DecideSlotKind::CHOICE_EXPR:
		case DecideSlotKind::CALL_CHOICE:
		case DecideSlotKind::TABLE_CHOICE:
		case DecideSlotKind::ORDER_DIRECTION:
			if (s.options.size() == 1) {
				ResolvedSlotValue rv;
				rv.chosen_str = s.options[0];
				resolved[s.sentinel_id] = std::move(rv);
			} else if (s.options.size() >= 2) {
				BuildSemanticChoiceQuestion(s, col_comments, q, raw_opts);
				add = true;
			}
			break;
		case DecideSlotKind::SUBQUERY_OPTIONS:
			if (m.subquery_options.size() == 1) {
				ResolvedSlotValue rv;
				rv.chosen_str = m.subquery_options[0];
				resolved[s.sentinel_id] = std::move(rv);
			} else if (m.subquery_options.size() >= 2) {
				q.kind = "choice";
				q.instruction = "Which filter value for '" + (s.slot_name.empty() ? s.sentinel_id : s.slot_name) +
				                "' matches the user's request?";
				idx_t limit = std::min<idx_t>(m.subquery_options.size(), 24);
				for (idx_t k = 0; k < limit; k++) {
					q.options.push_back(m.subquery_options[k]);
					raw_opts.push_back(m.subquery_options[k]);
				}
				add = true;
			}
			break;
		case DecideSlotKind::TYPED_LITERAL:
			if (s.typed_kind == "BOOL") {
				q.kind = "noul";
				q.instruction = "The boolean parameter '" + s.slot_name + "' should be true.";
				add = true;
			} else if (s.typed_kind == "NUMBER" && literals.numbers.size() >= 2) {
				bool in_limit = false;
				if (!m.parent_optional_id.empty()) {
					auto pit = id_to_meta.find(m.parent_optional_id);
					if (pit != id_to_meta.end() &&
					    metas[pit->second].slot.kind == DecideSlotKind::OPTIONAL_LIMIT) {
						in_limit = true;
					}
				}
				vector<DecideNumberCandidate> matching;
				for (const auto &n : literals.numbers) {
					if (in_limit ? n.looks_like_limit : !n.looks_like_limit) {
						matching.push_back(n);
					}
				}
				if (matching.empty()) {
					matching = literals.numbers;
				}
				if (matching.size() >= 2) {
					q.kind = "choice";
					q.instruction = "Which number from the prompt belongs in '" + s.slot_name + "'?";
					for (const auto &n : matching) {
						string lbl = n.context_hint.empty() ? n.raw : n.context_hint;
						q.options.push_back(lbl);
						raw_opts.push_back(lbl);
					}
					add = true;
				}
			} else if (s.typed_kind == "DATE" && literals.date_spans.size() >= 2) {
				q.kind = "choice";
				q.instruction = "Which date span from the prompt belongs in '" + s.slot_name + "'?";
				for (const auto &d : literals.date_spans) {
					string lbl = d.from_iso + " .. " + d.to_iso + " (" + d.label + ")";
					q.options.push_back(lbl);
					raw_opts.push_back(lbl);
				}
				add = true;
			} else if (s.typed_kind == "TEXT" && literals.strings.size() >= 2) {
				q.kind = "choice";
				q.instruction = "Which text value from the prompt belongs in '" + s.slot_name + "'?";
				for (const auto &sv : literals.strings) {
					q.options.push_back(sv.value);
					raw_opts.push_back(sv.value);
				}
				add = true;
			}
			break;
		}
		if (add) {
			batch.push_back(std::move(q));
			batch_meta_idx.push_back(i);
			batch_raw_options.push_back(std::move(raw_opts));
		}
	}

	vector<DecideAnswer> batch_answers;
	double prob_sum = stage1_conf;
	idx_t prob_count = (options.template_sql.has_value() ? 0 : 1);
	if (prob_count == 0) {
		prob_sum = 0.0;
	}

	if (!batch.empty()) {
		// Keep state tightly focused on the user's natural-language request (no long raw schema/template
		// dump that dilutes attention or introduces first-column positional bias on compact NLI models).
		std::ostringstream state_os;
		state_os << options.prompt;
		if (!literals.suggested_grain.empty()) {
			state_os << " (time grain: " << literals.suggested_grain << ")";
		}
		(void)schema_context;

		batch_answers = DecideEvaluate(context, entry, state_os.str(), batch, "decide_sql", options.local_only);
		for (idx_t i = 0; i < batch.size() && i < batch_answers.size(); i++) {
			const auto &m = metas[batch_meta_idx[i]];
			const auto &s = m.slot;
			const auto &ans = batch_answers[i];
			ResolvedSlotValue rv;
			rv.probability = ans.probability;
			if (batch[i].kind == "noul") {
				const double noul_thresh =
				    (s.kind == DecideSlotKind::OPTIONAL_JOIN && options.min_confidence > 0.0) ? 0.55 : 0.5;
				rv.bool_val = (ans.probability >= noul_thresh);
				rv.chosen_str = rv.bool_val ? "true" : "false";
				prob_sum += rv.bool_val ? ans.probability : (1.0 - ans.probability);
				if (s.kind == DecideSlotKind::TYPED_LITERAL && s.typed_kind == "BOOL") {
					rv.expr_override = duckdb_compat::ParsedConstant(Value::BOOLEAN(rv.bool_val));
				}
			} else {
				// Strictly map model choice back to declared raw SQL option (security: never trust arbitrary strings)
				string validated_choice;
				const auto &disp_opts = batch[i].options;
				const auto &raw_opts = batch_raw_options[i];
				for (idx_t k = 0; k < disp_opts.size() && k < raw_opts.size(); k++) {
					if (disp_opts[k] == ans.choice || StringUtil::CIEquals(disp_opts[k], ans.choice) ||
					    raw_opts[k] == ans.choice || StringUtil::CIEquals(raw_opts[k], ans.choice)) {
						validated_choice = raw_opts[k];
						break;
					}
				}
				if (validated_choice.empty()) {
					throw InvalidInputException(
					    "decide_sql: model returned invalid choice '%s' for slot '%s' (not in declared options)",
					    ans.choice, s.slot_name.empty() ? s.sentinel_id : s.slot_name);
				}

				// Stage 2 near-tie detection on active required multi-option slots
				bool is_required_choice =
				    (s.kind == DecideSlotKind::TABLE_CHOICE || s.kind == DecideSlotKind::CALL_CHOICE ||
				     (s.kind == DecideSlotKind::CHOICE_EXPR && !s.allow_none) ||
				     (s.kind == DecideSlotKind::SUBQUERY_OPTIONS && m.parent_optional_id.empty()));
				if (is_required_choice && batch[i].options.size() >= 2 && options.min_confidence > 0.0) {
					vector<pair<string, double>> dist = ans.distribution;
					std::sort(dist.begin(), dist.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
					double top1 = dist.empty() ? ans.probability : dist[0].second;
					double top2 = dist.size() >= 2 ? dist[1].second : 0.0;
					if (top1 - top2 < 0.08) {
						result.status = "needs_clarification";
						result.has_sql = false;
						result.has_clarification = true;
						result.confidence = top1;
						std::ostringstream clar;
						clar << "Ambiguous choice for slot '" << (s.slot_name.empty() ? s.sentinel_id : s.slot_name)
						     << "': ";
						for (idx_t k = 0; k < std::min<idx_t>(dist.size(), 3); k++) {
							if (k > 0) {
								clar << ", ";
							}
							clar << "'" << dist[k].first << "' (" << StringUtil::Format("%.2f", dist[k].second) << ")";
						}
						clar << ". Please clarify your question.";
						result.clarification = clar.str();
						result.decisions_json = BuildDecisionsJson(result, literals, batch, batch_answers);
						return result;
					}
				}

				rv.chosen_str = validated_choice;
				prob_sum += ans.probability;
				if (s.kind == DecideSlotKind::TYPED_LITERAL && s.typed_kind == "NUMBER") {
					for (const auto &n : literals.numbers) {
						string label = n.context_hint.empty() ? n.raw : n.context_hint;
						if (label == validated_choice || n.raw == validated_choice) {
							rv.chosen_str = n.raw;
							rv.expr_override = MakeNumberConstant(n);
							break;
						}
					}
				} else if (s.kind == DecideSlotKind::TYPED_LITERAL && s.typed_kind == "DATE") {
					for (const auto &d : literals.date_spans) {
						string label = d.from_iso + " .. " + d.to_iso + " (" + d.label + ")";
						if (label == validated_choice) {
							string iso = DateSlotBoundIso(s.slot_name, d, false);
							if (iso.empty()) {
								iso = !d.from_iso.empty() ? d.from_iso : d.to_iso;
							}
							rv.chosen_str = iso;
							if (!iso.empty()) {
								rv.expr_override = MakeDateConstant(iso);
							}
							break;
						}
					}
				} else if (s.kind == DecideSlotKind::TYPED_LITERAL && s.typed_kind == "TEXT") {
					rv.expr_override = duckdb_compat::ParsedConstant(Value(validated_choice));
				}
			}
			prob_count++;
			resolved[s.sentinel_id] = std::move(rv);
		}
	}

	result.confidence = prob_count > 0 ? (prob_sum / static_cast<double>(prob_count)) : 1.0;

	// Record slot bindings for inspection
	for (const auto &m : metas) {
		auto it = resolved.find(m.slot.sentinel_id);
		if (it != resolved.end()) {
			string key = m.slot.slot_name.empty() ? m.slot.sentinel_id : m.slot.slot_name;
			result.slots.emplace_back(key, it->second.chosen_str);
		}
	}

	// Specialize the SelectStatement AST
	SpecializerState st {context, resolved};
	if (parsed.statement->node) {
		SpecializeQueryNode(*parsed.statement->node, st);
		if (parsed.statement->node->type == QueryNodeType::SELECT_NODE &&
		    parsed.statement->node->Cast<SelectNode>().from_table) {
			CollectTableRefNames(*parsed.statement->node->Cast<SelectNode>().from_table, result.tables);
		}
	}

	result.sql = parsed.statement->ToString();
	result.has_sql = true;

	// Bind-verify without executing
	auto verified_stmt = VerifyDecideSqlBind(context, result.sql, result.bind_error);
	if (!verified_stmt) {
		result.bind_ok = false;
		result.status = "bind_error";
		result.decisions_json = BuildDecisionsJson(result, literals, batch, batch_answers);
		return result;
	}
	result.bind_ok = true;

	// Final intent verification
	if (options.verify) {
		DecideQuestion vq;
		vq.id = "verify_sql";
		vq.kind = "noul";
		vq.instruction = "The compiled SQL query and resolved bindings match the user's question.";
		std::ostringstream vs;
		vs << "User question: " << options.prompt << "\n";
		if (!result.tables.empty()) {
			vs << "Selected tables: ";
			for (idx_t i = 0; i < result.tables.size(); i++) {
				if (i > 0) {
					vs << ", ";
				}
				vs << result.tables[i];
			}
			vs << "\n";
		}
		bool wrote_binding = false;
		for (const auto &kv : result.slots) {
			if (kv.second.empty() || StringUtil::StartsWith(kv.first, "__anofox_slot_") || IsNoneLiteral(kv.second)) {
				continue;
			}
			vs << (wrote_binding ? ", " : "Resolved bindings: ") << kv.first << "=" << kv.second;
			wrote_binding = true;
		}
		if (wrote_binding) {
			vs << "\n";
		}
		vs << "Compiled SQL: " << result.sql;
		auto vans = DecideEvaluate(context, entry, vs.str(), {vq}, "decide_sql", options.local_only);
		batch.push_back(std::move(vq));
		batch_answers.push_back(vans[0]);
		if (vans[0].probability < 0.5) {
			result.status = "fallback_recommended";
			result.decisions_json = BuildDecisionsJson(result, literals, batch, batch_answers);
			return result;
		}
	}

	if (result.confidence < options.min_confidence) {
		result.status = "low_confidence";
	} else {
		result.status = "ok";
	}
	result.decisions_json = BuildDecisionsJson(result, literals, batch, batch_answers);
	return result;
}

} // namespace anofox
} // namespace duckdb
