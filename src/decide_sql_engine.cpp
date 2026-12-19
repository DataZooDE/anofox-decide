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
auto GetFnChildrenImpl(const FN &fn, long) -> decltype(fn.children) {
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
auto GetFnChildrenMutImpl(FN &fn, long) -> decltype(fn.children) {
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

inline unique_ptr<ParsedExpression> TakeFnArgExprImpl(FunctionArgument &arg, int) {
	return std::move(arg.GetExpressionMutable());
}
inline unique_ptr<ParsedExpression> TakeFnArgExprImpl(unique_ptr<ParsedExpression> &arg, long) {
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
auto GetColumnNamesImpl(const CR &cr, long) -> decltype(cr.column_names) {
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
auto GetConjChildrenMutImpl(CONJ &c, long) -> decltype(c.children) {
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

unique_ptr<ParsedExpression> ParseSingleExpression(ClientContext &context, const string &expr_sql) {
	Parser parser(context);
	parser.ParseQuery("SELECT " + expr_sql);
	if (parser.statements.size() != 1 || parser.statements[0]->type != StatementType::SELECT_STATEMENT) {
		return nullptr;
	}
	auto &stmt = parser.statements[0]->Cast<SelectStatement>();
	if (!stmt.node || stmt.node->type != QueryNodeType::SELECT_NODE) {
		return nullptr;
	}
	auto &snode = stmt.node->Cast<SelectNode>();
	if (snode.select_list.size() != 1) {
		return nullptr;
	}
	return std::move(snode.select_list[0]);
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
	Parser parser(context);
	parser.ParseQuery(subquery_sql);
	if (parser.statements.size() != 1 || parser.statements[0]->type != StatementType::SELECT_STATEMENT) {
		throw InvalidInputException("decide_sql: SUBQUERY_OPTIONS must be a single SELECT statement: %s", subquery_sql);
	}
	Connection conn(*context.db);
	auto res = conn.Query(subquery_sql);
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
		auto children = GetFnChildren(fn);
		if (fname == SENTINEL_OPT_WHERE || fname == SENTINEL_OPT_AND || fname == SENTINEL_OPT_LIMIT) {
			string opt_id = "__anofox_slot_" + std::to_string(walk_idx++);
			for (const auto &c : children) {
				TagParentOptional(*ExprPtrOf(c), opt_id, child_to_opt, walk_idx);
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
	case TableReferenceType::JOIN: {
		const auto &jr = ref.Cast<JoinRef>();
		if (jr.left) {
			TagParentOptionalTableRef(*jr.left, child_to_opt, walk_idx);
		}
		string opt_id;
		if (jr.condition && jr.condition->GetExpressionType() == ExpressionType::FUNCTION) {
			const auto &fn = jr.condition->Cast<FunctionExpression>();
			const auto fname = StringUtil::Lower(GetFnName(fn));
			if (fname == SENTINEL_OPT_JOIN || fname == SENTINEL_OPT_JOIN_USING) {
				opt_id = "__anofox_slot_" + std::to_string(walk_idx++);
			}
		}
		if (jr.right) {
			TagParentOptionalTableRef(*jr.right, child_to_opt, walk_idx);
		}
		if (jr.condition && opt_id.empty()) {
			TagParentOptional(*jr.condition, "", child_to_opt, walk_idx);
		}
		break;
	}
	default:
		break;
	}
}

void ComputeParentOptionals(const SelectNode &node, unordered_map<string, string> &child_to_opt, idx_t &walk_idx) {
	if (node.from_table) {
		TagParentOptionalTableRef(*node.from_table, child_to_opt, walk_idx);
	}
	for (const auto &expr : node.select_list) {
		if (expr) {
			TagParentOptional(*expr, "", child_to_opt, walk_idx);
		}
	}
	if (node.where_clause) {
		TagParentOptional(*node.where_clause, "", child_to_opt, walk_idx);
	}
	if (node.having) {
		TagParentOptional(*node.having, "", child_to_opt, walk_idx);
	}
	if (node.qualify) {
		TagParentOptional(*node.qualify, "", child_to_opt, walk_idx);
	}
	for (const auto &mod : node.modifiers) {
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
				auto bt = make_uniq<BaseTableRef>();
				SetBaseTableName(*bt, chosen_table);
				bt->alias = ref->alias;
				return bt;
			}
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

void SpecializeSelectNode(SelectNode &node, SpecializerState &st) {
	// Traversal order MUST match CollectSlotsFromQueryNode in decide_peg_dialect.cpp:
	// 1. FROM / JOINs (populates st.pruned_aliases for pruned OPTIONAL_JOINs first!)
	if (node.from_table) {
		node.from_table = SpecializeTableRef(std::move(node.from_table), st);
	}

	// 2. SELECT list
	vector<unique_ptr<ParsedExpression>> new_select;
	unordered_set<string> surviving_aliases;
	for (auto &expr : node.select_list) {
		st.drop_current_item = false;
		auto spec = SpecializeExpr(std::move(expr), st);
		if (!st.drop_current_item && spec && !ReferencesAnyAlias(*spec, st.pruned_aliases)) {
			auto al = GetExprAlias(*spec);
			if (!al.empty()) {
				surviving_aliases.insert(StringUtil::Lower(al));
			}
			new_select.push_back(std::move(spec));
		}
	}
	node.select_list = std::move(new_select);
	if (node.select_list.empty()) {
		node.select_list.push_back(make_uniq<StarExpression>());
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
	}

	// 5. QUALIFY
	if (node.qualify) {
		node.qualify = SpecializeExpr(std::move(node.qualify), st);
	}

	// 6. Modifiers (ORDER BY, LIMIT)
	vector<unique_ptr<ResultModifier>> new_mods;
	for (auto &mod : node.modifiers) {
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
					// If ORDER BY references an unqualified alias that was dropped (e.g. NONE), skip it
					if (ord.expression->GetExpressionClass() == ExpressionClass::COLUMN_REF) {
						auto names = GetColumnNameStrings(ord.expression->Cast<ColumnRefExpression>());
						if (names.size() == 1 && !surviving_aliases.empty() &&
						    !surviving_aliases.count(StringUtil::Lower(names[0]))) {
							// Could be a table column, so keep unless we know it was a dropped alias.
							// To be safe, keep table columns; only drop if it's clearly orphaned.
						}
					}
					new_orders.push_back(std::move(ord));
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
			if (lm.limit) {
				new_mods.push_back(std::move(mod));
			}
		} else {
			new_mods.push_back(std::move(mod));
		}
	}
	node.modifiers = std::move(new_mods);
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

} // namespace

unique_ptr<SelectStatement> VerifyDecideSqlBind(ClientContext &context, const string &sql, string &error_out) {
	try {
		Parser parser(context);
		parser.ParseQuery(sql);
		if (parser.statements.size() != 1 || parser.statements[0]->type != StatementType::SELECT_STATEMENT) {
			error_out = "Expected a single SELECT statement";
			return nullptr;
		}
		auto stmt = unique_ptr_cast<SQLStatement, SelectStatement>(std::move(parser.statements[0]));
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
	double stage1_conf = 1.0;

	if (options.template_sql.has_value() && !options.template_sql->empty()) {
		template_sql = *options.template_sql;
	} else {
		// Stage 1: Introspect catalog and select primary relation
		vector<string> skipped_notes;
		vector<DecideSqlRelation> relations;
		auto introspect = [&]() {
			relations = DecideIntrospectCatalog(context, options.scope, &skipped_notes);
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
	}

	// Parse template into sentinel AST + slot descriptors
	auto parsed = ParseDecideTemplate(context, template_sql);
	auto literals = DecideExtractPromptLiterals(options.prompt, options.reference_date_iso);

	// Map child slots to their enclosing optional clause (if any)
	unordered_map<string, string> child_to_opt;
	if (parsed.statement->node && parsed.statement->node->type == QueryNodeType::SELECT_NODE) {
		idx_t walk_idx = 0;
		ComputeParentOptionals(parsed.statement->node->Cast<SelectNode>(), child_to_opt, walk_idx);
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
					string iso = DateSlotBoundIso(s.slot_name, literals.date_spans[0], date_slot_idx > 0);
					ResolvedSlotValue rv;
					rv.chosen_str = iso;
					rv.expr_override = MakeDateConstant(iso);
					resolved[s.sentinel_id] = std::move(rv);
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
				} else if (literals.numbers.size() == 1) {
					ResolvedSlotValue rv;
					rv.chosen_str = literals.numbers[0].raw;
					rv.expr_override = MakeNumberConstant(literals.numbers[0]);
					resolved[s.sentinel_id] = std::move(rv);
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
		bool add = false;

		switch (s.kind) {
		case DecideSlotKind::OPTIONAL_JOIN:
			q.kind = "noul";
			q.instruction = "Does the question require joining: " + s.clause_sql + "?";
			add = true;
			break;
		case DecideSlotKind::OPTIONAL_WHERE:
		case DecideSlotKind::OPTIONAL_AND:
			q.kind = "noul";
			q.instruction = "Does the question require filtering by: " + s.clause_sql + "?";
			add = true;
			break;
		case DecideSlotKind::OPTIONAL_LIMIT:
			q.kind = "noul";
			q.instruction = "Does the question ask for a row limit (" + s.clause_sql + ")?";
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
				q.kind = "choice";
				q.instruction = "Choose best option for slot '" + (s.slot_name.empty() ? s.sentinel_id : s.slot_name) + "'";
				q.options = s.options;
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
				q.instruction = "Choose value for filter '" + (s.slot_name.empty() ? s.sentinel_id : s.slot_name) + "'";
				idx_t limit = std::min<idx_t>(m.subquery_options.size(), 24);
				for (idx_t k = 0; k < limit; k++) {
					q.options.push_back(m.subquery_options[k]);
				}
				add = true;
			}
			break;
		case DecideSlotKind::TYPED_LITERAL:
			if (s.typed_kind == "BOOL") {
				q.kind = "noul";
				q.instruction = "Should boolean parameter '" + s.slot_name + "' be true?";
				add = true;
			} else if (s.typed_kind == "NUMBER" && literals.numbers.size() >= 2) {
				q.kind = "choice";
				q.instruction = "Which number from the prompt belongs in '" + s.slot_name + "'?";
				for (const auto &n : literals.numbers) {
					q.options.push_back(n.raw + (n.context_hint.empty() ? "" : " (" + n.context_hint + ")"));
				}
				add = true;
			} else if (s.typed_kind == "DATE" && literals.date_spans.size() >= 2) {
				q.kind = "choice";
				q.instruction = "Which date span from the prompt belongs in '" + s.slot_name + "'?";
				for (const auto &d : literals.date_spans) {
					q.options.push_back(d.from_iso + " .. " + d.to_iso + " (" + d.label + ")");
				}
				add = true;
			} else if (s.typed_kind == "TEXT" && literals.strings.size() >= 2) {
				q.kind = "choice";
				q.instruction = "Which text value from the prompt belongs in '" + s.slot_name + "'?";
				for (const auto &sv : literals.strings) {
					q.options.push_back(sv.value);
				}
				add = true;
			}
			break;
		}
		if (add) {
			batch.push_back(std::move(q));
			batch_meta_idx.push_back(i);
		}
	}

	vector<DecideAnswer> batch_answers;
	double prob_sum = stage1_conf;
	idx_t prob_count = (options.template_sql.has_value() ? 0 : 1);
	if (prob_count == 0) {
		prob_sum = 0.0;
	}

	if (!batch.empty()) {
		std::ostringstream state_os;
		state_os << "Natural language question: " << options.prompt << "\n";
		if (!literals.suggested_grain.empty()) {
			state_os << "Suggested time grain: " << literals.suggested_grain << "\n";
		}
		state_os << "SQL Template:\n" << template_sql;

		batch_answers = DecideEvaluate(context, entry, state_os.str(), batch, "decide_sql", options.local_only);
		for (idx_t i = 0; i < batch.size() && i < batch_answers.size(); i++) {
			const auto &m = metas[batch_meta_idx[i]];
			const auto &s = m.slot;
			const auto &ans = batch_answers[i];
			ResolvedSlotValue rv;
			rv.probability = ans.probability;
			if (batch[i].kind == "noul") {
				rv.bool_val = (ans.probability >= 0.5);
				rv.chosen_str = rv.bool_val ? "true" : "false";
				prob_sum += rv.bool_val ? ans.probability : (1.0 - ans.probability);
			} else {
				rv.chosen_str = ans.choice;
				prob_sum += ans.probability;
				if (s.kind == DecideSlotKind::TYPED_LITERAL && s.typed_kind == "NUMBER") {
					// Match back to DecideNumberCandidate
					for (const auto &n : literals.numbers) {
						string label = n.raw + (n.context_hint.empty() ? "" : " (" + n.context_hint + ")");
						if (label == ans.choice || n.raw == ans.choice) {
							rv.chosen_str = n.raw;
							rv.expr_override = MakeNumberConstant(n);
							break;
						}
					}
				} else if (s.kind == DecideSlotKind::TYPED_LITERAL && s.typed_kind == "DATE") {
					for (const auto &d : literals.date_spans) {
						string label = d.from_iso + " .. " + d.to_iso + " (" + d.label + ")";
						if (label == ans.choice) {
							string iso = DateSlotBoundIso(s.slot_name, d, false);
							rv.chosen_str = iso;
							rv.expr_override = MakeDateConstant(iso);
							break;
						}
					}
				} else if (s.kind == DecideSlotKind::TYPED_LITERAL && s.typed_kind == "TEXT") {
					rv.expr_override = duckdb_compat::ParsedConstant(Value(ans.choice));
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
	if (parsed.statement->node && parsed.statement->node->type == QueryNodeType::SELECT_NODE) {
		SpecializeSelectNode(parsed.statement->node->Cast<SelectNode>(), st);
		if (parsed.statement->node->Cast<SelectNode>().from_table) {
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
		vq.instruction = "Does this SQL query accurately answer the user's question?";
		string vstate = "Question: " + options.prompt + "\nSQL:\n" + result.sql;
		auto vans = DecideEvaluate(context, entry, vstate, {vq}, "decide_sql", options.local_only);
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
