#include "decide_sql_engine.hpp"

#include "decide_ast_compat.hpp"
#include "decide_peg_dialect.hpp"
#include "decide_provider.hpp"
#include "decide_remote.hpp"
#include "decide_source.hpp"
#include "decide_sql_literals.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/main/client_context.hpp"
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
#include <cctype>
#include <cmath>
#include <set>
#include <sstream>
#include <tuple>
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

constexpr idx_t SUBQUERY_OPTIONS_LIMIT = 100;

string ExtractStringArg(const ParsedExpression &expr) {
	if (expr.GetExpressionType() == ExpressionType::VALUE_CONSTANT) {
		return GetConstString(expr.Cast<ConstantExpression>());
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

struct SubqueryOptions {
	//! Distinct non-NULL, non-empty values in ascending order, at most SUBQUERY_OPTIONS_LIMIT.
	vector<string> options;
	//! The subquery has more distinct values than `options` holds.
	bool truncated = false;
};

//! Runs the option query of a `?slot(SELECT ...)`. Throws when it is not a single SELECT or fails: an empty result
//! means "no such value" and may prune the enclosing optional clause, so a failure must never look like one.
SubqueryOptions ExecuteSubqueryOptions(ClientContext &context, const string &subquery_sql) {
	// Verify single SELECT_STATEMENT before executing
	auto stmts = duckdb_compat::ParseStatements(context, subquery_sql);
	if (stmts.size() != 1 || stmts[0]->type != StatementType::SELECT_STATEMENT) {
		throw InvalidInputException("decide_sql: SUBQUERY_OPTIONS must be a single SELECT statement: %s", subquery_sql);
	}
	// NULL and '' are filtered in SQL, so that they do not count towards the limit.
	const string bounded_sql = "SELECT DISTINCT __anofox_v FROM (" + stmts[0]->ToString() +
	                           ") AS __anofox_opts(__anofox_v) WHERE __anofox_v IS NOT NULL AND "
	                           "CAST(__anofox_v AS VARCHAR) <> '' ORDER BY 1 LIMIT " +
	                           std::to_string(SUBQUERY_OPTIONS_LIMIT + 1);
	auto res = DecideReadSession(context).Query(bounded_sql);
	if (res->HasError()) {
		res->ThrowError();
	}
	SubqueryOptions out;
	unordered_set<string> seen;
	for (const auto &row : duckdb_compat::FetchRows(*res)) {
		auto s = row[0].ToString();
		if (!seen.insert(s).second) {
			continue;
		}
		if (out.options.size() == SUBQUERY_OPTIONS_LIMIT) {
			out.truncated = true;
			break;
		}
		out.options.push_back(std::move(s));
	}
	return out;
}

struct ResolvedSlotValue {
	bool active = true;
	bool bool_val = true;
	string chosen_str;
	unique_ptr<ParsedExpression> expr_override;
	double probability = 1.0;
	//! DATE slot for the missing bound of an open-ended span ("since X"); holds the bound that is known.
	string open_bound_known_iso;
};

struct SlotMeta {
	DecideTemplateSlot slot;
	SubqueryOptions subquery;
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
			if (auto *cte_node = GetCteNodeMut(const_cast<CommonTableExpressionInfo &>(*cte.second))) {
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
	bool rewrite_synthesized_count_to_star = false;
	unordered_set<string> pruned_aliases;
	idx_t slot_counter = 0;
	bool drop_current_item = false;
	//! Set when the template cannot be specialized into a query that means what was asked.
	string error_message;
	//! The known bound of an open-ended date span whose other bound was left out of the query.
	string open_span_known_iso;

	string NextId() {
		return "__anofox_slot_" + std::to_string(slot_counter++);
	}
};

unique_ptr<ParsedExpression> SpecializeExpr(unique_ptr<ParsedExpression> expr, SpecializerState &st);

//! Walks a clause that is not part of the query, only to keep the slot ids in step.
void DiscardExpr(unique_ptr<ParsedExpression> expr, SpecializerState &st) {
	const bool drop = st.drop_current_item;
	const string open_iso = st.open_span_known_iso;
	SpecializeExpr(std::move(expr), st);
	st.drop_current_item = drop;
	st.open_span_known_iso = open_iso;
}

//! Specializes every child in place. False when one of them was dropped; `expr` is incomplete then and must be
//! dropped as well (a NULL operand is an internal error in the binder).
bool SpecializeChildren(ParsedExpression &expr, SpecializerState &st) {
	bool complete = true;
	ParsedExpressionIterator::EnumerateChildren(expr, [&](unique_ptr<ParsedExpression> &child) {
		if (!child) {
			return;
		}
		child = SpecializeExpr(std::move(child), st);
		if (!child) {
			complete = false;
			child = duckdb_compat::ParsedConstant(Value());
		}
	});
	return complete;
}

//! `x BETWEEN from AND to` with an open-ended span keeps the comparison with the bound that is known.
unique_ptr<ParsedExpression> SpecializeBetween(unique_ptr<ParsedExpression> expr, SpecializerState &st) {
	vector<unique_ptr<ParsedExpression>> parts;
	vector<bool> open;
	ParsedExpressionIterator::EnumerateChildren(*expr, [&](unique_ptr<ParsedExpression> &child) {
		string known_iso;
		std::swap(known_iso, st.open_span_known_iso);
		parts.push_back(SpecializeExpr(std::move(child), st));
		open.push_back(!st.open_span_known_iso.empty());
		if (!open.back()) {
			std::swap(known_iso, st.open_span_known_iso);
		}
		child = duckdb_compat::ParsedConstant(Value());
	});
	if (parts.size() != 3 || !parts[0]) {
		return nullptr;
	}
	unique_ptr<ParsedExpression> res;
	if (parts[1] && parts[2]) {
		res = make_uniq<BetweenExpression>(std::move(parts[0]), std::move(parts[1]), std::move(parts[2]));
	} else if (parts[1] && open[2]) {
		res = make_uniq<ComparisonExpression>(ExpressionType::COMPARE_GREATERTHANOREQUALTO, std::move(parts[0]),
		                                      std::move(parts[1]));
	} else if (parts[2] && open[1]) {
		res = make_uniq<ComparisonExpression>(ExpressionType::COMPARE_LESSTHANOREQUALTO, std::move(parts[0]),
		                                      std::move(parts[2]));
	} else {
		return nullptr;
	}
	const string alias = GetExprAlias(*expr);
	if (!alias.empty()) {
		SetExprAlias(*res, alias);
	}
	return res;
}

//! Returns nullptr when the expression is not part of the query. The caller drops the term it belongs to: the
//! branch of an AND, otherwise the whole enclosing expression.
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
					DiscardExpr(std::move(c), st);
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
					DiscardExpr(std::move(c), st);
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
			const bool count_star = st.rewrite_synthesized_count_to_star && StringUtil::CIEquals(chosen_fn, "COUNT") &&
			                        orig_alias == "metric_value" && !IsFnDistinct(fn);
			vector<unique_ptr<ParsedExpression>> new_args;
			bool complete = true;
			for (idx_t i = 2; i < children.size(); i++) {
				if (count_star) {
					DiscardExpr(std::move(children[i]), st);
					continue;
				}
				auto arg = SpecializeExpr(std::move(children[i]), st);
				if (arg) {
					new_args.push_back(std::move(arg));
				} else {
					complete = false;
				}
			}
			if (!complete) {
				return nullptr;
			}
			if (count_star) {
				new_args.push_back(make_uniq<StarExpression>());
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
			if (it != st.resolved.end() && !it->second.open_bound_known_iso.empty()) {
				st.open_span_known_iso = it->second.open_bound_known_iso;
				return nullptr;
			}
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
		for (auto &child : GetConjChildrenMut(conj)) {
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
	if (expr->GetExpressionClass() == ExpressionClass::BETWEEN) {
		return SpecializeBetween(std::move(expr), st);
	}

	if (!SpecializeChildren(*expr, st)) {
		return nullptr;
	}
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
			// Only a sentinel gives up its arguments: any other function (`ON a.name LIKE b.pat`) is the condition.
			if (fname == SENTINEL_OPT_JOIN && !GetFnChildPtrs(fn).empty()) {
				is_opt_join = true;
				real_cond = std::move(TakeFnChildExprs(fn)[0]);
			} else if (fname == SENTINEL_OPT_JOIN_USING) {
				is_opt_join = true;
				is_using = true;
				for (const auto *c : GetFnChildPtrs(fn)) {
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
					DiscardExpr(std::move(real_cond), st);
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
				if (!jr.condition) {
					// Nothing left to join on: the optional join goes, never a cross product.
					if (jr.right) {
						RecordPrunedAliases(*jr.right, st.pruned_aliases);
					}
					return std::move(jr.left);
				}
			}
			return ref;
		}
		jr.right = SpecializeTableRef(std::move(jr.right), st);
		if (jr.condition) {
			jr.condition = SpecializeExpr(std::move(jr.condition), st);
			if (!jr.condition && st.error_message.empty()) {
				st.error_message = "The condition of a JOIN was pruned; cannot join without it (use JOIN? ... ON to make "
				                   "the join optional)";
			}
		}
		return ref;
	}
	default:
		return ref;
	}
}

void SpecializeQueryNode(QueryNode &qnode, SpecializerState &st) {
	// Aliases belong to one query node: what this one prunes means nothing to its CTEs, its siblings or the outer query.
	const unordered_set<string> outer_pruned_aliases = std::move(st.pruned_aliases);
	st.pruned_aliases.clear();
	for (auto &cte : qnode.cte_map.map) {
		if (cte.second) {
			if (auto *cte_node = GetCteNodeMut(*cte.second)) {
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
		if (node.select_list.empty() && st.error_message.empty()) {
			st.error_message = "All projected columns were pruned; cannot emit SELECT *";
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
	st.pruned_aliases = outer_pruned_aliases;
}

struct Stage1Audit {
	bool has_routing = false;
	string routing_selected;
	vector<pair<string, double>> routing_candidates;

	bool has_parts = false;
	string root_part;
	vector<string> selected_parts;
	vector<string> bridge_parts;
	struct PartEntry {
		string name;
		double probability = 0.0;
		string status; // "selected", "bridge", "pruned"
	};
	vector<PartEntry> part_entries;
	struct JoinEntry {
		string from_part;
		string to_part;
		string join_type;
		string on_sql;
		string source;
	};
	vector<JoinEntry> join_entries;
};

string BuildDecisionsJson(const DecideSqlResult &res, const DecidePromptLiterals &literals,
                          const vector<DecideQuestion> &questions, const vector<DecideAnswer> &answers,
                          const Stage1Audit *stage1_audit = nullptr) {
	auto *doc = duckdb_yyjson::yyjson_mut_doc_new(nullptr);
	auto *root = duckdb_yyjson::yyjson_mut_obj(doc);
	duckdb_yyjson::yyjson_mut_doc_set_root(doc, root);

	duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, root, "status", res.status.c_str());
	duckdb_yyjson::yyjson_mut_obj_add_real(doc, root, "confidence", res.confidence);
	if (!res.bind_error.empty()) {
		duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, root, "bind_error", res.bind_error.c_str());
	}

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

	if (stage1_audit && stage1_audit->has_routing) {
		auto *rt_obj = duckdb_yyjson::yyjson_mut_obj(doc);
		duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, rt_obj, "selected", stage1_audit->routing_selected.c_str());
		auto *cand_arr = duckdb_yyjson::yyjson_mut_arr(doc);
		for (const auto &c : stage1_audit->routing_candidates) {
			auto *co = duckdb_yyjson::yyjson_mut_obj(doc);
			duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, co, "name", c.first.c_str());
			duckdb_yyjson::yyjson_mut_obj_add_real(doc, co, "probability", c.second);
			duckdb_yyjson::yyjson_mut_arr_append(cand_arr, co);
		}
		duckdb_yyjson::yyjson_mut_obj_add_val(doc, rt_obj, "candidates", cand_arr);
		duckdb_yyjson::yyjson_mut_obj_add_val(doc, root, "routing", rt_obj);
	}

	if (stage1_audit && stage1_audit->has_parts) {
		auto *pt_obj = duckdb_yyjson::yyjson_mut_obj(doc);
		if (!stage1_audit->root_part.empty()) {
			duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, pt_obj, "root_part", stage1_audit->root_part.c_str());
		}
		auto *sel_arr = duckdb_yyjson::yyjson_mut_arr(doc);
		for (const auto &s : stage1_audit->selected_parts) {
			duckdb_yyjson::yyjson_mut_arr_append(sel_arr, duckdb_yyjson::yyjson_mut_strcpy(doc, s.c_str()));
		}
		duckdb_yyjson::yyjson_mut_obj_add_val(doc, pt_obj, "selected", sel_arr);

		auto *br_arr = duckdb_yyjson::yyjson_mut_arr(doc);
		for (const auto &b : stage1_audit->bridge_parts) {
			duckdb_yyjson::yyjson_mut_arr_append(br_arr, duckdb_yyjson::yyjson_mut_strcpy(doc, b.c_str()));
		}
		duckdb_yyjson::yyjson_mut_obj_add_val(doc, pt_obj, "bridge", br_arr);

		auto *cand_arr = duckdb_yyjson::yyjson_mut_arr(doc);
		for (const auto &pe : stage1_audit->part_entries) {
			auto *po = duckdb_yyjson::yyjson_mut_obj(doc);
			duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, po, "name", pe.name.c_str());
			duckdb_yyjson::yyjson_mut_obj_add_real(doc, po, "probability", pe.probability);
			duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, po, "status", pe.status.c_str());
			duckdb_yyjson::yyjson_mut_arr_append(cand_arr, po);
		}
		duckdb_yyjson::yyjson_mut_obj_add_val(doc, pt_obj, "candidates", cand_arr);

		auto *jn_arr = duckdb_yyjson::yyjson_mut_arr(doc);
		for (const auto &je : stage1_audit->join_entries) {
			auto *jo = duckdb_yyjson::yyjson_mut_obj(doc);
			duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, jo, "from", je.from_part.c_str());
			duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, jo, "to", je.to_part.c_str());
			duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, jo, "join_type", je.join_type.c_str());
			duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, jo, "on", je.on_sql.c_str());
			duckdb_yyjson::yyjson_mut_obj_add_strcpy(doc, jo, "source", je.source.c_str());
			duckdb_yyjson::yyjson_mut_arr_append(jn_arr, jo);
		}
		duckdb_yyjson::yyjson_mut_obj_add_val(doc, pt_obj, "joins", jn_arr);
		duckdb_yyjson::yyjson_mut_obj_add_val(doc, root, "parts", pt_obj);
	}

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

string SplitIdentifierToWords(const string &ident) {
	string words;
	for (size_t i = 0; i < ident.size(); ++i) {
		char c = ident[i];
		if (c == '_' || c == '-' || c == ' ') {
			if (!words.empty() && words.back() != ' ') {
				words.push_back(' ');
			}
			continue;
		}
		if (i > 0 && std::isupper(static_cast<unsigned char>(c))) {
			char prev = ident[i - 1];
			bool prev_lower = std::islower(static_cast<unsigned char>(prev)) != 0;
			bool next_lower = (i + 1 < ident.size() && std::islower(static_cast<unsigned char>(ident[i + 1])) != 0);
			if ((prev_lower || (std::isupper(static_cast<unsigned char>(prev)) && next_lower)) && !words.empty() &&
			    words.back() != ' ') {
				words.push_back(' ');
			}
		}
		words.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
	}
	return words;
}

string SingularizeWord(const string &w) {
	if (w.size() >= 5 && StringUtil::EndsWith(w, "ies")) {
		return w.substr(0, w.size() - 3) + "y";
	}
	if (w.size() >= 4 && w.back() == 's' && !StringUtil::EndsWith(w, "ss") && !StringUtil::EndsWith(w, "us")) {
		return w.substr(0, w.size() - 1);
	}
	return w;
}

vector<string> TokenizePromptWords(const string &text) {
	vector<string> out;
	string cur;
	for (char c : text) {
		unsigned char uc = static_cast<unsigned char>(c);
		if (std::isalnum(uc) || uc >= 0x80) {
			cur.push_back(uc < 0x80 ? static_cast<char>(std::tolower(uc)) : c);
		} else if (!cur.empty()) {
			out.push_back(std::move(cur));
			cur.clear();
		}
	}
	if (!cur.empty()) {
		out.push_back(std::move(cur));
	}
	return out;
}

//! The bound of `span` that a DATE slot asks for, by the last word of its name that names one: `customer_from` is a
//! lower bound although "customer" contains "to". Empty when the span is open at that end.
string DateSlotBoundIso(const string &slot_name, const DecideDateSpan &span, bool is_second_date) {
	static const unordered_set<string> kUpper = {"to", "end", "before", "until", "max"};
	static const unordered_set<string> kLower = {"from", "start", "after", "since", "min"};
	const auto toks = TokenizePromptWords(SplitIdentifierToWords(slot_name));
	for (auto it = toks.rbegin(); it != toks.rend(); ++it) {
		// startdate, dateto, from1
		string tok = *it;
		while (!tok.empty() && std::isdigit(static_cast<unsigned char>(tok.back()))) {
			tok.pop_back();
		}
		if (tok.size() > 4 && StringUtil::EndsWith(tok, "date")) {
			tok = tok.substr(0, tok.size() - 4);
		} else if (tok.size() > 4 && StringUtil::StartsWith(tok, "date")) {
			tok = tok.substr(4);
		}
		if (kUpper.count(tok)) {
			return span.to_iso;
		}
		if (kLower.count(tok)) {
			return span.from_iso;
		}
	}
	return is_second_date ? span.to_iso : span.from_iso;
}

//! Binds a DATE slot to its bound of `span`. The missing end of an open span stays unbound; the specializer then
//! drops just that comparison instead of the whole clause.
ResolvedSlotValue ResolveDateSlot(const string &slot_name, const DecideDateSpan &span, bool is_second_date) {
	ResolvedSlotValue rv;
	const string iso = DateSlotBoundIso(slot_name, span, is_second_date);
	if (iso.empty()) {
		rv.open_bound_known_iso = span.from_iso.empty() ? span.to_iso : span.from_iso;
	} else {
		rv.chosen_str = iso;
		rv.expr_override = MakeDateConstant(iso);
	}
	return rv;
}

string DateSpanOptionLabel(const DecideDateSpan &d) {
	return d.from_iso + " .. " + (d.to_iso.empty() ? string("open") : d.to_iso) + " (" + d.label + ")";
}

bool IsSingleQuotedSqlLiteral(const string &s) {
	return s.size() >= 2 && s.front() == '\'' && s.back() == '\'';
}

string UnquoteSqlStringLiteral(const string &s) {
	if (!IsSingleQuotedSqlLiteral(s)) {
		return s;
	}
	return StringUtil::Replace(s.substr(1, s.size() - 2), "''", "'");
}

enum class LiteralMatchKind { NONE, POSITIVE, NEGATED };

LiteralMatchKind MatchPromptLiteralValue(const string &prompt, const string &raw_sql_literal) {
	const string val = StringUtil::Lower(UnquoteSqlStringLiteral(raw_sql_literal));
	if (val.empty()) {
		return LiteralMatchKind::NONE;
	}
	const string lp = StringUtil::Lower(prompt);
	auto is_word = [](char c) {
		unsigned char uc = static_cast<unsigned char>(c);
		return std::isalnum(uc) != 0 || uc >= 0x80;
	};
	static const unordered_set<string> kNegWords = {"excluding", "exclude", "except",  "without", "not",
	                                                "non",       "no",      "besides", "outside", "never"};
	bool saw_positive = false;
	bool saw_negated = false;
	size_t pos = 0;
	while ((pos = lp.find(val, pos)) != string::npos) {
		bool left_ok = (pos == 0) || !is_word(lp[pos - 1]);
		bool right_ok = (pos + val.size() >= lp.size()) || !is_word(lp[pos + val.size()]);
		if (left_ok && right_ok) {
			string prefix = lp.substr(0, pos);
			bool neg = false;
			if (prefix.find("!=") != string::npos || prefix.find("<>") != string::npos) {
				// Only count != / <> if immediately preceding
				string trimmed = prefix;
				StringUtil::Trim(trimmed);
				if (StringUtil::EndsWith(trimmed, "!=") || StringUtil::EndsWith(trimmed, "<>")) {
					neg = true;
				}
			}
			if (!neg) {
				auto prev_toks = TokenizePromptWords(prefix);
				size_t check_n = std::min<size_t>(prev_toks.size(), 3);
				for (size_t k = 0; k < check_n; ++k) {
					const string &pw = prev_toks[prev_toks.size() - 1 - k];
					if (kNegWords.count(pw)) {
						neg = true;
						break;
					}
					if (pw == "than" && prev_toks.size() >= k + 2 && prev_toks[prev_toks.size() - 2 - k] == "other") {
						neg = true;
						break;
					}
				}
			}
			if (neg) {
				saw_negated = true;
			} else {
				saw_positive = true;
			}
		}
		pos += 1;
	}
	if (saw_negated) {
		return LiteralMatchKind::NEGATED;
	}
	return saw_positive ? LiteralMatchKind::POSITIVE : LiteralMatchKind::NONE;
}

vector<string> ExtractBoolColumnRootTokens(const string &slot_name) {
	string base = StringUtil::Lower(slot_name);
	if (StringUtil::StartsWith(base, "filter_")) {
		base = base.substr(7);
	}
	static const char *const kBoolPrefixes[] = {"is_", "has_", "was_", "can_"};
	for (const char *pfx : kBoolPrefixes) {
		if (StringUtil::StartsWith(base, pfx)) {
			base = base.substr(std::char_traits<char>::length(pfx));
			break;
		}
	}
	return TokenizePromptWords(SplitIdentifierToWords(base));
}

// Match a boolean column root token `ct` against a prompt token `pt` using exact/singular
// match plus forward-only English derivational morphology (e.g. fraud->fraudulent, prod->production,
// refund->refunded). Never matches superlatives/comparatives (late->latest/later) or reverse prefixes
// (overdue->over, production->product).
bool BoolTokenMatchesPromptToken(const string &ct, const string &pt) {
	if (ct.size() < 2 || pt.size() < 2) {
		return false;
	}
	if (pt == ct || SingularizeWord(pt) == SingularizeWord(ct)) {
		return true;
	}
	if (ct.size() < 4 || pt.size() <= ct.size()) {
		return false;
	}
	static const unordered_set<string> kDerivSuffixes = {
	    "s",   "es",   "ed",   "ing",  "ion",  "tion", "ation", "uction", "ulent",
	    "al",  "ive",  "ly",   "able", "ible", "ity",  "ment",  "ness"};
	if (StringUtil::StartsWith(pt, ct)) {
		string suf = pt.substr(ct.size());
		if (kDerivSuffixes.count(suf)) {
			return true;
		}
	}
	// Handle silent-'e' stem (e.g. active -> activated, escalate -> escalation)
	if (ct.back() == 'e' && ct.size() >= 5) {
		string stem = ct.substr(0, ct.size() - 1);
		if (StringUtil::StartsWith(pt, stem)) {
			string suf = pt.substr(stem.size());
			if (kDerivSuffixes.count(suf)) {
				return true;
			}
		}
	}
	return false;
}

bool PromptMentionsBoolColumn(const string &prompt, const string &slot_name) {
	auto col_toks = ExtractBoolColumnRootTokens(slot_name);
	auto prompt_toks = TokenizePromptWords(prompt);
	for (const auto &ct : col_toks) {
		for (const auto &pt : prompt_toks) {
			if (BoolTokenMatchesPromptToken(ct, pt)) {
				return true;
			}
		}
	}
	return false;
}

bool PromptHasNegatedBoolCue(const string &prompt, const string &slot_name) {
	auto col_toks = ExtractBoolColumnRootTokens(slot_name);
	auto prompt_toks = TokenizePromptWords(prompt);
	for (size_t i = 0; i < prompt_toks.size(); ++i) {
		const auto &pt = prompt_toks[i];
		bool hit = false;
		for (const auto &ct : col_toks) {
			if (BoolTokenMatchesPromptToken(ct, pt)) {
				hit = true;
				break;
			}
		}
		if (hit && i > 0) {
			const auto &prev = prompt_toks[i - 1];
			if (prev == "not" || prev == "non" || prev == "no" || prev == "without" || prev == "never" ||
			    prev == "excluding" || prev == "except") {
				return true;
			}
		}
	}
	return false;
}

string PromptOutsideMetricPhrase(const string &prompt, const string &metric_phrase) {
	if (metric_phrase.empty()) {
		return prompt;
	}
	auto ptoks = TokenizePromptWords(prompt);
	auto mtoks = TokenizePromptWords(metric_phrase);
	if (mtoks.empty() || mtoks.size() >= ptoks.size()) {
		return "";
	}
	// Find first contiguous (modulo articles) occurrence of mtoks in ptoks and drop it
	size_t match_start = ptoks.size();
	size_t match_end = ptoks.size();
	for (size_t i = 0; i < ptoks.size(); ++i) {
		size_t pi = i;
		size_t mi = 0;
		while (pi < ptoks.size() && mi < mtoks.size()) {
			if (ptoks[pi] == mtoks[mi]) {
				++pi;
				++mi;
			} else if (ptoks[pi] == "the" || ptoks[pi] == "a" || ptoks[pi] == "an") {
				++pi;
			} else {
				break;
			}
		}
		if (mi == mtoks.size()) {
			match_start = i;
			match_end = pi;
			break;
		}
	}
	if (match_start == ptoks.size()) {
		return prompt;
	}
	string out;
	for (size_t i = 0; i < ptoks.size(); ++i) {
		if (i >= match_start && i < match_end) {
			continue;
		}
		if (!out.empty()) {
			out.push_back(' ');
		}
		out += ptoks[i];
	}
	return out;
}

bool PromptHasTemporalGroupingCue(const string &prompt, const DecidePromptLiterals &literals) {
	string masked = prompt;
	for (const auto &sp : literals.date_spans) {
		if (!sp.raw_match.empty()) {
			masked = StringUtil::Replace(masked, sp.raw_match, " ");
		}
	}
	auto toks = TokenizePromptWords(masked);
	static const unordered_set<string> kTimeGroupWords = {
	    "day",      "days",      "daily",    "week",   "weeks",    "weekly",  "month",     "months",
	    "monthly",  "quarter",   "quarters", "quarterly", "year",  "years",   "yearly",    "annual",
	    "annually", "date",      "dates",    "time",   "trend",    "trends",  "timeline",  "series",
	    "history",  "historical", "period",  "periods"};
	for (const auto &t : toks) {
		if (kTimeGroupWords.count(t)) {
			return true;
		}
	}
	return false;
}

bool NumberHasThresholdCue(const DecideNumberCandidate &n) {
	auto toks = TokenizePromptWords(n.context_hint);
	static const unordered_set<string> kThresh = {"over", "above", "greater", "more", "least", "min", "minimum", "exceeding", "beyond"};
	for (const auto &t : toks) {
		if (kThresh.count(t)) {
			return true;
		}
	}
	return n.context_hint.find(">=") != string::npos || n.context_hint.find('>') != string::npos;
}

string ExtractTableAliasPrefix(const string &raw_opt) {
	auto dot = raw_opt.find('.');
	if (dot == string::npos) {
		return "";
	}
	return StringUtil::Lower(StripOuterQuotes(raw_opt.substr(0, dot)));
}

// Convert "t0.\"VendorID\"" or "t1.\"region\"" into a clean human-readable label
// like "VendorID (vendor id)" or "suppliers.region (supplier region)" so NLI / decision models
// match natural language words ("passengers", "vendor", "supplier region") reliably.
string HumanizeColumnOption(const string &raw_opt, const unordered_map<string, string> &col_comments,
                            const unordered_map<string, string> &alias_to_table) {
	if (IsNoneLiteral(raw_opt)) {
		return "NONE (none / omit)";
	}
	string alias = ExtractTableAliasPrefix(raw_opt);
	string col = raw_opt;
	auto dot = col.rfind('.');
	if (dot != string::npos) {
		col = col.substr(dot + 1);
	}
	col = StripOuterQuotes(col);
	string words = SplitIdentifierToWords(col);
	string table_prefix;
	if (!alias.empty() && alias != "t0") {
		auto ait = alias_to_table.find(alias);
		if (ait != alias_to_table.end() && !ait->second.empty()) {
			string twords = SplitIdentifierToWords(ait->second);
			string tsing = SingularizeWord(twords);
			if (!tsing.empty() && words.find(tsing) == string::npos) {
				table_prefix = tsing + " ";
			}
		}
	}
	string full_words = table_prefix + words;
	string label = col;
	if (!full_words.empty() && !StringUtil::CIEquals(full_words, col)) {
		label += " (" + full_words + ")";
	}
	auto cit = col_comments.find(StringUtil::Lower(col));
	if (cit != col_comments.end() && !cit->second.empty()) {
		label += " - " + cit->second;
	}
	return label;
}

string SanitizeForNliPrompt(const string &raw, size_t max_len = 40) {
	string out;
	out.reserve(std::min(raw.size(), max_len));
	for (char c : raw) {
		unsigned char uc = static_cast<unsigned char>(c);
		if (uc < 0x20 || uc == 0x7f) {
			if (!out.empty() && out.back() != ' ') {
				out.push_back(' ');
			}
		} else {
			out.push_back(c);
		}
		if (out.size() >= max_len) {
			break;
		}
	}
	StringUtil::Trim(out);
	return out;
}

string ReplaceSentinelCallsInClause(const string &sql, const string &fn_name, const vector<SlotMeta> &metas,
                                    const unordered_map<string, ResolvedSlotValue> &resolved) {
	string out = sql;
	size_t search_pos = 0;
	const string needle = fn_name + "(";
	while ((search_pos = out.find(needle, search_pos)) != string::npos) {
		size_t open_paren = search_pos + fn_name.size();
		int depth = 0;
		bool in_sq = false;
		size_t end_pos = open_paren;
		for (; end_pos < out.size(); ++end_pos) {
			char c = out[end_pos];
			if (c == '\'') {
				if (in_sq && end_pos + 1 < out.size() && out[end_pos + 1] == '\'') {
					++end_pos;
					continue;
				}
				in_sq = !in_sq;
			} else if (!in_sq) {
				if (c == '(') {
					++depth;
				} else if (c == ')') {
					--depth;
					if (depth == 0) {
						++end_pos;
						break;
					}
				}
			}
		}
		if (depth != 0) {
			break;
		}
		string inner = out.substr(open_paren + 1, end_pos - open_paren - 2);
		string slot_name;
		if (!inner.empty() && inner[0] == '\'') {
			auto q2 = inner.find('\'', 1);
			if (q2 != string::npos) {
				slot_name = inner.substr(1, q2 - 1);
			}
		}
		string repl;
		for (const auto &m : metas) {
			if (!slot_name.empty() && StringUtil::CIEquals(m.slot.slot_name, slot_name)) {
				auto rit = resolved.find(m.slot.sentinel_id);
				if (rit != resolved.end() && !rit->second.chosen_str.empty()) {
					repl = SanitizeForNliPrompt(rit->second.chosen_str, 40);
					break;
				}
			}
		}
		if (repl.empty()) {
			if (StringUtil::CIEquals(slot_name, "filter_metric") || StringUtil::CIEquals(slot_name, "metric")) {
				repl = "a numeric metric";
			} else if (!slot_name.empty()) {
				string clean = slot_name;
				if (StringUtil::StartsWith(StringUtil::Lower(clean), "filter_")) {
					clean = clean.substr(7);
				}
				repl = SplitIdentifierToWords(clean);
			} else {
				repl = "value";
			}
		}
		out.replace(search_pos, end_pos - search_pos, repl);
		search_pos += repl.size();
	}
	return out;
}

string HumanizeClauseSql(const string &clause_sql, const vector<SlotMeta> &metas,
                         const unordered_map<string, ResolvedSlotValue> &resolved) {
	string out = ReplaceSentinelCallsInClause(clause_sql, SENTINEL_SLOT_TYPED, metas, resolved);
	out = ReplaceSentinelCallsInClause(out, SENTINEL_SLOT_EXPR, metas, resolved);
	out = ReplaceSentinelCallsInClause(out, SENTINEL_SLOT_SUBQUERY, metas, resolved);
	// Strip synthetic t0./t1./t2. table aliases and double quotes for cleaner NLI comprehension
	for (int i = 0; i < 6; ++i) {
		out = StringUtil::Replace(out, "t" + std::to_string(i) + ".", "");
	}
	out = StringUtil::Replace(out, "\"", "");
	StringUtil::Trim(out);
	if (out.size() >= 2 && out.front() == '(' && out.back() == ')') {
		out = out.substr(1, out.size() - 2);
	}
	return out;
}

bool EditDistanceAtMostOne(const string &a, const string &b) {
	if (a.size() < 5 || b.size() < 5) {
		return false;
	}
	if (a.size() > b.size() + 1 || b.size() > a.size() + 1) {
		return false;
	}
	size_t i = 0, j = 0;
	int diffs = 0;
	while (i < a.size() && j < b.size()) {
		if (a[i] == b[j]) {
			++i;
			++j;
		} else {
			if (++diffs > 1) {
				return false;
			}
			if (a.size() > b.size()) {
				++i;
			} else if (b.size() > a.size()) {
				++j;
			} else {
				++i;
				++j;
			}
		}
	}
	if (i < a.size() || j < b.size()) {
		++diffs;
	}
	return diffs <= 1;
}

struct PromptClauseCues {
	string grouping_phrase;
	string metric_phrase;
};

bool IsClauseStopWord(const string &w) {
	static const unordered_set<string> kStop = {"in",    "for",     "from",   "over",  "above",  "under",  "below",
	                                            "where", "with",    "during", "since", "between", "on",    "to",
	                                            "and",   "has",     "have",   "is",    "are",    "that",   "who",
	                                            "by",    "per",     "each",   "than",  "at",     "last",   "past",
	                                            "this",  "next"};
	return kStop.count(w) > 0;
}

bool IsGenericQueryWord(const string &w) {
	static const unordered_set<string> kGen = {
	    "the",       "a",        "an",       "of",       "show",    "get",       "list",     "find",     "give",
	    "what",      "which",    "total",    "sum",      "average", "avg",       "mean",     "count",    "how",
	    "many",      "number",   "min",      "minimum",  "max",     "maximum",   "highest",  "lowest",   "top",
	    "bottom",    "first",    "best",     "worst",    "monthly", "quarterly", "daily",    "weekly",   "yearly",
	    "annual",    "annually", "flag",     "data",     "results", "values",    "visualise", "visualize", "plot",
	    "chart",     "graph",    "me",       "all",      "rows",    "records"};
	return kGen.count(w) > 0;
}

bool IsAllDigits(const string &w) {
	if (w.empty()) {
		return false;
	}
	for (char c : w) {
		if (!std::isdigit(static_cast<unsigned char>(c))) {
			return false;
		}
	}
	return true;
}

PromptClauseCues ExtractPromptClauseCues(const string &prompt) {
	PromptClauseCues cues;
	auto toks = TokenizePromptWords(prompt);
	auto join_slice = [&](size_t s, size_t e) {
		string out;
		for (size_t k = s; k < e && k < toks.size(); ++k) {
			if (toks[k] == "the" || toks[k] == "a" || toks[k] == "an") {
				continue;
			}
			if (!out.empty()) {
				out.push_back(' ');
			}
			out += toks[k];
		}
		return out;
	};

	// Pattern 1: "top/bottom/first N <dim phrase> by <metric phrase>"
	for (size_t i = 0; i + 3 < toks.size(); ++i) {
		if ((toks[i] == "top" || toks[i] == "bottom" || toks[i] == "first") && IsAllDigits(toks[i + 1])) {
			size_t by_pos = i + 2;
			while (by_pos < toks.size() && toks[by_pos] != "by" && !IsClauseStopWord(toks[by_pos])) {
				++by_pos;
			}
			if (by_pos > i + 2 && by_pos < toks.size() && toks[by_pos] == "by") {
				cues.grouping_phrase = join_slice(i + 2, by_pos);
				size_t mend = by_pos + 1;
				while (mend < toks.size() && !IsClauseStopWord(toks[mend])) {
					++mend;
				}
				cues.metric_phrase = join_slice(by_pos + 1, mend);
				return cues;
			}
		}
	}

	// Pattern 2: "which <dim phrase> <verb...> <metric phrase>"
	if (toks.size() >= 3 && toks[0] == "which") {
		size_t dend = 1;
		while (dend < toks.size() && !IsClauseStopWord(toks[dend])) {
			++dend;
		}
		if (dend > 1) {
			cues.grouping_phrase = join_slice(1, dend);
			size_t mstart = dend;
			while (mstart < toks.size() &&
			       (IsClauseStopWord(toks[mstart]) || toks[mstart] == "the" || toks[mstart] == "a")) {
				++mstart;
			}
			size_t mend = mstart;
			while (mend < toks.size() && !IsClauseStopWord(toks[mend])) {
				++mend;
			}
			cues.metric_phrase = join_slice(mstart, mend);
			return cues;
		}
	}

	// Pattern 3: "<metric phrase> by/per/each <dim phrase>"
	for (size_t i = 0; i + 1 < toks.size(); ++i) {
		if (toks[i] == "by" || toks[i] == "per" || toks[i] == "each") {
			// Skip time-grain phrases like "by month" / "per day"
			const string &nxt = toks[i + 1];
			if (nxt == "day" || nxt == "week" || nxt == "month" || nxt == "quarter" || nxt == "year") {
				continue;
			}
			size_t dend = i + 1;
			while (dend < toks.size() && !IsClauseStopWord(toks[dend])) {
				++dend;
			}
			if (dend > i + 1) {
				cues.grouping_phrase = join_slice(i + 1, dend);
				cues.metric_phrase = join_slice(0, i);
				return cues;
			}
		}
	}

	cues.metric_phrase = join_slice(0, toks.size());
	return cues;
}

double ScoreColumnLexicalMatch(const string &phrase, const string &raw_opt,
                               const unordered_map<string, string> &alias_to_table,
                               const unordered_map<string, string> &col_comments) {
	if (phrase.empty() || IsNoneLiteral(raw_opt)) {
		return 0.0;
	}
	auto ptoks_all = TokenizePromptWords(phrase);
	vector<string> ptoks;
	for (const auto &t : ptoks_all) {
		if (!IsGenericQueryWord(t) && !IsAllDigits(t) && t.size() >= 2) {
			ptoks.push_back(t);
		}
	}
	if (ptoks.empty()) {
		return 0.0;
	}

	string alias = ExtractTableAliasPrefix(raw_opt);
	string col = raw_opt;
	auto dot = col.rfind('.');
	if (dot != string::npos) {
		col = col.substr(dot + 1);
	}
	col = StripOuterQuotes(col);
	auto col_toks = TokenizePromptWords(SplitIdentifierToWords(col));
	vector<string> tbl_toks;
	if (!alias.empty() && alias != "t0") {
		auto ait = alias_to_table.find(alias);
		if (ait != alias_to_table.end() && !ait->second.empty()) {
			tbl_toks = TokenizePromptWords(SplitIdentifierToWords(ait->second));
		}
	}

	vector<string> target_toks = col_toks;
	for (const auto &tt : tbl_toks) {
		target_toks.push_back(tt);
	}

	double score = 0.0;
	size_t matched_target = 0;
	unordered_set<size_t> used_target;
	for (const auto &pt : ptoks) {
		const string pt_s = SingularizeWord(pt);
		double best_w = 0.0;
		size_t best_idx = target_toks.size();
		for (size_t k = 0; k < target_toks.size(); ++k) {
			const string &ct = target_toks[k];
			if (ct.size() < 2) {
				continue;
			}
			const string ct_s = SingularizeWord(ct);
			double w = 0.0;
			if (pt == ct || pt_s == ct_s) {
				w = 3.0;
			} else if (ct.size() >= 4 && pt.size() >= 4 &&
			           (StringUtil::StartsWith(pt, ct) || StringUtil::StartsWith(ct, pt))) {
				w = 2.0;
			} else if (EditDistanceAtMostOne(pt_s, ct_s)) {
				w = 2.0;
			}
			if (w > best_w) {
				best_w = w;
				best_idx = k;
			}
		}
		if (best_w > 0.0) {
			score += best_w;
			if (best_idx < col_toks.size() && used_target.insert(best_idx).second) {
				matched_target++;
			}
		}
	}

	// Bonus for exact normalized identifier match (e.g. "ship_country" or "team" == col)
	if (StringUtil::CIEquals(col, phrase) || StringUtil::CIEquals(SplitIdentifierToWords(col), phrase)) {
		score += 2.0;
	}
	// Slight specificity penalty for extra unmatched tokens inside the column name (prefers "team" over "team_pred")
	if (score > 0.0 && col_toks.size() > matched_target) {
		score -= 0.35 * static_cast<double>(col_toks.size() - matched_target);
	}
	// Weak bonus for column comment matches if name didn't match strongly
	auto cit = col_comments.find(StringUtil::Lower(col));
	if (cit != col_comments.end() && !cit->second.empty()) {
		auto cmt_toks = TokenizePromptWords(cit->second);
		for (const auto &pt : ptoks) {
			const string pt_s = SingularizeWord(pt);
			for (const auto &ct : cmt_toks) {
				if (ct.size() >= 3 && (pt == ct || pt_s == SingularizeWord(ct))) {
					score += 0.6;
					break;
				}
			}
		}
	}
	return std::max(0.0, score);
}

double ScoreAggLexicalPrior(const string &prompt, const string &raw_agg_opt, bool has_grouping,
                            bool has_numeric_metric_match = true) {
	const string u = StringUtil::Upper(raw_agg_opt);
	const string lp = StringUtil::Lower(prompt);
	auto toks = TokenizePromptWords(prompt);
	auto has_word = [&](const string &w) {
		for (const auto &t : toks) {
			if (t == w) {
				return true;
			}
		}
		return false;
	};
	bool explicit_avg = has_word("average") || has_word("avg") || has_word("mean");
	bool explicit_sum = has_word("total") || has_word("sum");
	bool explicit_count = has_word("count") || lp.find("how many") != string::npos ||
	                      (lp.find("number of") != string::npos && !explicit_avg && !explicit_sum);
	bool explicit_max = has_word("maximum") || has_word("max");
	bool explicit_min = has_word("minimum") || has_word("min");

	if (explicit_avg) {
		return (u == "AVG") ? 3.5 : 0.0;
	}
	if (explicit_count) {
		return (u == "COUNT") ? 3.5 : 0.0;
	}
	if (explicit_sum) {
		return (u == "SUM") ? 3.5 : 0.0;
	}
	if (explicit_max) {
		return (u == "MAX") ? 3.5 : 0.0;
	}
	if (explicit_min) {
		return (u == "MIN") ? 3.5 : 0.0;
	}
	// Unqualified additive BI phrasing ("Monthly revenue by channel", "Monthly revenue in Q1 2025")
	// vs pure entity-count phrasing ("Top 2 customers by late shipments" where no numeric column matched).
	bool has_period_word = has_word("monthly") || has_word("weekly") || has_word("daily") || has_word("quarterly") ||
	                       has_word("yearly");
	if ((has_grouping || has_period_word) && !has_numeric_metric_match && u == "COUNT") {
		return 9.0;
	}
	if ((has_grouping || has_period_word) && has_numeric_metric_match && u == "SUM") {
		return 2.2;
	}
	return 0.0;
}

double ScoreOrderDirectionPrior(const string &prompt, const string &raw_dir_opt) {
	const string u = StringUtil::Upper(raw_dir_opt);
	auto toks = TokenizePromptWords(prompt);
	bool want_asc = false;
	bool want_desc = false;
	for (const auto &t : toks) {
		if (t == "lowest" || t == "smallest" || t == "bottom" || t == "cheapest" || t == "fewest" || t == "asc" ||
		    t == "ascending" || t == "least" || t == "minimum" || t == "min") {
			want_asc = true;
		} else if (t == "highest" || t == "largest" || t == "top" || t == "most" || t == "best" || t == "biggest" ||
		           t == "desc" || t == "descending" || t == "maximum" || t == "max") {
			want_desc = true;
		}
	}
	if (want_asc && !want_desc) {
		return (u == "ASC") ? 3.0 : 0.0;
	}
	if (want_desc && !want_asc) {
		return (u == "DESC") ? 3.0 : 0.0;
	}
	// Standard BI default: sort metric descending when no ascending cue is present
	if (!want_asc && u == "DESC") {
		return 0.8;
	}
	return 0.0;
}

double ScoreRelationLexicalMatch(const string &prompt, const PromptClauseCues &cues, const DecideSqlRelation &rel,
                                 const vector<DecideSqlRelation> &all_rels) {
	auto ptoks_all = TokenizePromptWords(prompt);
	vector<string> ptoks;
	for (const auto &t : ptoks_all) {
		if (!IsGenericQueryWord(t) && !IsAllDigits(t) && t.size() >= 3) {
			ptoks.push_back(t);
		}
	}
	if (ptoks.empty()) {
		return 0.0;
	}
	double score = 0.0;
	auto mtoks = TokenizePromptWords(cues.metric_phrase);
	// Match relation name tokens
	auto rtoks = TokenizePromptWords(SplitIdentifierToWords(rel.name));
	for (const auto &rt : rtoks) {
		const string rt_s = SingularizeWord(rt);
		for (const auto &pt : ptoks) {
			if (pt == rt || SingularizeWord(pt) == rt_s) {
				score += 1.5;
				break;
			}
		}
	}
	// Match numeric & boolean columns strongly against metric_phrase (identifies fact tables holding the measure!)
	for (const auto &col : rel.columns) {
		if (col.is_pk) {
			continue;
		}
		auto ctoks = TokenizePromptWords(SplitIdentifierToWords(col.name));
		double weight = (col.category == "numeric" || col.category == "boolean") ? 2.0 : 0.8;
		for (const auto &ct : ctoks) {
			if (ct.size() < 3) {
				continue;
			}
			const string ct_s = SingularizeWord(ct);
			for (const auto &mt : mtoks) {
				if (IsGenericQueryWord(mt) || mt.size() < 3) {
					continue;
				}
				if (mt == ct || SingularizeWord(mt) == ct_s) {
					score += weight;
					break;
				}
			}
		}
	}
	// Outgoing FK fact-table bonus when the relation already matched at least one content token
	if (score > 0.0) {
		for (const auto &fk : rel.foreign_keys) {
			if (StringUtil::CIEquals(fk.from_relation, rel.qualified_sql)) {
				for (const auto &other : all_rels) {
					if (!StringUtil::CIEquals(other.qualified_sql, rel.qualified_sql) &&
					    StringUtil::CIEquals(other.qualified_sql, fk.to_relation)) {
						score += 1.5;
						break;
					}
				}
			}
		}
	}
	return score;
}

void FuseChoiceDistributionWithPrior(DecideAnswer &ans, const vector<string> &disp_opts, const vector<double> &priors,
                                     double lambda) {
	if (disp_opts.size() != priors.size() || disp_opts.size() < 2) {
		return;
	}
	double max_prior = 0.0;
	for (double p : priors) {
		max_prior = std::max(max_prior, p);
	}
	if (max_prior <= 0.0) {
		return;
	}
	unordered_map<string, double> model_p;
	for (const auto &kv : ans.distribution) {
		model_p[StringUtil::Lower(kv.first)] = kv.second;
	}
	vector<double> logits(disp_opts.size(), 0.0);
	double max_logit = -1e30;
	for (size_t k = 0; k < disp_opts.size(); ++k) {
		auto it = model_p.find(StringUtil::Lower(disp_opts[k]));
		double p = (it != model_p.end()) ? it->second : (1.0 / static_cast<double>(disp_opts.size()));
		p = std::max(p, 1e-4);
		logits[k] = std::log(p) + lambda * priors[k];
		max_logit = std::max(max_logit, logits[k]);
	}
	double sum_exp = 0.0;
	vector<double> probs(disp_opts.size(), 0.0);
	for (size_t k = 0; k < disp_opts.size(); ++k) {
		probs[k] = std::exp(logits[k] - max_logit);
		sum_exp += probs[k];
	}
	ans.distribution.clear();
	size_t best_k = 0;
	for (size_t k = 0; k < disp_opts.size(); ++k) {
		probs[k] /= sum_exp;
		ans.distribution.emplace_back(disp_opts[k], probs[k]);
		if (probs[k] > probs[best_k]) {
			best_k = k;
		}
	}
	ans.choice = disp_opts[best_k];
	ans.probability = probs[best_k];
}

double ScoreNamedTemplateLexicalMatch(const string &prompt, const PromptClauseCues &cues,
                                      const DecideSqlNamedTemplate &tpl) {
	auto ptoks_all = TokenizePromptWords(prompt);
	vector<string> ptoks;
	for (const auto &t : ptoks_all) {
		if (!IsGenericQueryWord(t) && !IsAllDigits(t) && t.size() >= 3) {
			ptoks.push_back(t);
		}
	}
	if (ptoks.empty()) {
		return 0.0;
	}
	double score = 0.0;
	auto match_tokens = [&](const vector<string> &cand_toks, double weight) {
		for (const auto &ct : cand_toks) {
			if (ct.size() < 3 || IsGenericQueryWord(ct)) {
				continue;
			}
			const string ct_s = SingularizeWord(ct);
			for (const auto &pt : ptoks) {
				if (pt == ct || SingularizeWord(pt) == ct_s) {
					score += weight;
					break;
				}
			}
		}
	};
	match_tokens(TokenizePromptWords(SplitIdentifierToWords(tpl.name)), 1.5);
	if (!tpl.description.empty()) {
		match_tokens(TokenizePromptWords(tpl.description), 1.4);
	}
	match_tokens(TokenizePromptWords(SplitIdentifierToWords(tpl.sql)), 0.5);
	auto mtoks = TokenizePromptWords(cues.metric_phrase);
	if (!mtoks.empty()) {
		auto desc_toks = TokenizePromptWords(SplitIdentifierToWords(tpl.name + " " + tpl.description));
		for (const auto &dt : desc_toks) {
			if (dt.size() < 3) {
				continue;
			}
			const string dt_s = SingularizeWord(dt);
			for (const auto &mt : mtoks) {
				if (!IsGenericQueryWord(mt) && mt.size() >= 3 && (mt == dt || SingularizeWord(mt) == dt_s)) {
					score += 1.2;
					break;
				}
			}
		}
	}
	return score;
}

struct PartLexicalSignal {
	double binary_score = 0.0;
	double primary_score = 0.0;
	bool sample_hit = false;
};

PartLexicalSignal ScorePartLexicalMatch(const string &prompt, const PromptClauseCues &cues,
                                        const DecideSqlPartMeta &meta) {
	PartLexicalSignal sig;
	auto ptoks_all = TokenizePromptWords(prompt);
	vector<string> ptoks;
	for (const auto &t : ptoks_all) {
		if (!IsGenericQueryWord(t) && !IsAllDigits(t) && t.size() >= 3) {
			ptoks.push_back(t);
		}
	}
	if (ptoks.empty()) {
		return sig;
	}
	const string lower_prompt = StringUtil::Lower(prompt);
	auto mtoks = TokenizePromptWords(cues.metric_phrase);

	auto match_against = [&](const vector<string> &cand_toks, double weight, double &target_score) {
		for (const auto &ct : cand_toks) {
			if (ct.size() < 3 || IsGenericQueryWord(ct)) {
				continue;
			}
			const string ct_s = SingularizeWord(ct);
			for (const auto &pt : ptoks) {
				if (pt == ct || SingularizeWord(pt) == ct_s) {
					target_score += weight;
					break;
				}
			}
		}
	};

	// 1. Part name & base tables
	match_against(TokenizePromptWords(SplitIdentifierToWords(meta.name)), 1.4, sig.binary_score);
	match_against(TokenizePromptWords(SplitIdentifierToWords(meta.name)), 1.2, sig.primary_score);
	for (const auto &bt : meta.base_tables) {
		if (!StringUtil::CIEquals(bt, meta.name)) {
			match_against(TokenizePromptWords(SplitIdentifierToWords(bt)), 1.0, sig.binary_score);
		}
	}
	// 2. Description tokens
	if (!meta.description.empty()) {
		match_against(TokenizePromptWords(meta.description), 0.7, sig.binary_score);
	}
	// 3. Exposed columns & sample values
	for (const auto &col : meta.columns) {
		const string lo_cname = StringUtil::Lower(col.name);
		if (col.is_pk || lo_cname == "id" || StringUtil::EndsWith(lo_cname, "_id")) {
			continue;
		}
		auto ctoks = TokenizePromptWords(SplitIdentifierToWords(col.name));
		const double w = (col.category == "numeric" || col.category == "boolean" || col.category == "temporal") ? 1.3 : 0.9;
		match_against(ctoks, w, sig.binary_score);

		// Primary metric match against numeric/boolean columns
		if (col.category == "numeric" || col.category == "boolean") {
			for (const auto &ct : ctoks) {
				if (ct.size() < 3) {
					continue;
				}
				const string ct_s = SingularizeWord(ct);
				for (const auto &mt : mtoks) {
					if (!IsGenericQueryWord(mt) && mt.size() >= 3 && (mt == ct || SingularizeWord(mt) == ct_s)) {
						sig.primary_score += 2.0;
						break;
					}
				}
			}
		}

		// Exact/whole-token sample value match (e.g. 'Electronics', 'UPS', 'Germany')
		for (const auto &sv : col.sample_values) {
			string lo_sv = StringUtil::Lower(sv);
			StringUtil::Trim(lo_sv);
			if (lo_sv.size() < 3) {
				continue;
			}
			auto pos = lower_prompt.find(lo_sv);
			if (pos != string::npos) {
				bool left_ok = (pos == 0 || !std::isalnum(static_cast<unsigned char>(lower_prompt[pos - 1])));
				size_t end_pos = pos + lo_sv.size();
				bool right_ok = (end_pos >= lower_prompt.size() ||
				                 !std::isalnum(static_cast<unsigned char>(lower_prompt[end_pos])));
				if (left_ok && right_ok) {
					sig.binary_score += 1.8;
					sig.sample_hit = true;
					break;
				}
			}
		}
	}
	if (sig.primary_score > 0.0 && !meta.fk_columns.empty()) {
		sig.primary_score += 1.0;
	}
	return sig;
}

double FuseBinaryProbabilityWithLexical(double model_p, const PartLexicalSignal &sig) {
	if (sig.binary_score <= 0.0) {
		return model_p;
	}
	const double min_p = sig.sample_hit ? 0.04 : 0.10;
	if (model_p < min_p) {
		return model_p;
	}
	double clamped = std::max(1e-4, std::min(1.0 - 1e-4, model_p));
	double logit = std::log(clamped / (1.0 - clamped)) + 0.70 * std::min(sig.binary_score, 2.5);
	return 1.0 / (1.0 + std::exp(-logit));
}

string BuildPartOptionSummary(const DecideSqlPartMeta &meta) {
	std::ostringstream os;
	os << meta.name;
	if (!meta.description.empty()) {
		os << " — " << meta.description;
	}
	vector<string> col_names;
	for (const auto &c : meta.columns) {
		if (!c.is_pk) {
			col_names.push_back(c.name);
			if (col_names.size() >= 6) {
				break;
			}
		}
	}
	if (!col_names.empty()) {
		os << " (columns: " << StringUtil::Join(col_names, ", ") << ")";
	}
	return os.str();
}

void BuildSemanticChoiceQuestion(const DecideTemplateSlot &s, const unordered_map<string, string> &col_comments,
                                 const unordered_map<string, string> &alias_to_table, DecideQuestion &q,
                                 vector<string> &raw_opts_out) {
	raw_opts_out = s.options;
	q.kind = "choice";
	q.options.clear();
	const string sname = StringUtil::Lower(s.slot_name);

	if (s.kind == DecideSlotKind::CALL_CHOICE) {
		q.instruction = "Which SQL aggregation function should compute the metric?";
		for (const auto &opt : s.options) {
			const string u = StringUtil::Upper(opt);
			if (u == "SUM") {
				q.options.push_back("sum / total");
			} else if (u == "AVG") {
				q.options.push_back("average / mean");
			} else if (u == "MIN") {
				q.options.push_back("minimum");
			} else if (u == "MAX") {
				q.options.push_back("maximum");
			} else if (u == "COUNT") {
				q.options.push_back("count / how many");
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
			                                       : HumanizeColumnOption(opt, col_comments, alias_to_table));
		}
		return;
	}

	if (sname == "metric" || sname == "filter_metric") {
		q.instruction = (sname == "metric") ? "Which numeric column does the user want to measure?"
		                                    : "Which numeric column does the user filter on?";
		for (const auto &opt : s.options) {
			q.options.push_back(HumanizeColumnOption(opt, col_comments, alias_to_table));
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

//! The options of a `?slot(SELECT ...)` that the prompt names literally. Short, generic and purely numeric values only
//! count when it is clear that the prompt does not use them as ordinary words ("in", "first 3").
vector<string> MatchSubqueryOptions(const string &prompt, const vector<string> &options,
                                    const DecidePromptLiterals &literals) {
	vector<string> hits;
	for (const auto &opt : options) {
		const string quoted = "'" + StringUtil::Replace(opt, "'", "''") + "'";
		if (MatchPromptLiteralValue(prompt, quoted) != LiteralMatchKind::POSITIVE) {
			continue;
		}
		const string lower = StringUtil::Lower(opt);
		if (IsAllDigits(opt)) {
			// A number that is neither a row limit nor part of a date, or a quoted one.
			bool is_value = false;
			for (const auto &n : literals.numbers) {
				is_value = is_value || (n.raw == opt && !n.looks_like_limit);
			}
			for (const auto &str : literals.strings) {
				is_value = is_value || str.value == opt;
			}
			if (!is_value) {
				continue;
			}
		} else if (opt.size() < 3 || IsGenericQueryWord(lower) || IsClauseStopWord(lower)) {
			// 'US' in "orders in US", but not in "tell us"
			if (opt == lower || prompt.find(opt) == string::npos) {
				continue;
			}
		}
		hits.push_back(opt);
	}
	// "New York City" also contains the value 'New York': the longer value is the one that was named, unless the shorter
	// one occurs elsewhere as well.
	vector<string> named;
	for (const auto &hit : hits) {
		string rest = StringUtil::Lower(prompt);
		for (const auto &other : hits) {
			if (other.size() > hit.size() &&
			    StringUtil::Lower(other).find(StringUtil::Lower(hit)) != string::npos) {
				rest = StringUtil::Replace(rest, StringUtil::Lower(other), " ");
			}
		}
		const string quoted = "'" + StringUtil::Replace(hit, "'", "''") + "'";
		if (MatchPromptLiteralValue(rest, quoted) != LiteralMatchKind::NONE) {
			named.push_back(hit);
		}
	}
	return named;
}

//! The entries of `values` at `indices`.
template <class T>
vector<T> PickIndices(const vector<T> &values, const vector<idx_t> &indices) {
	vector<T> out;
	out.reserve(indices.size());
	for (auto idx : indices) {
		out.push_back(values[idx]);
	}
	return out;
}

//! Fuses the answer for a group of `options` with the lexical priors of its members.
std::function<void(DecideAnswer &, const vector<idx_t> &)> FusePriors(const vector<string> &options,
                                                                      const vector<double> &priors, double lambda) {
	return [&options, &priors, lambda](DecideAnswer &answer, const vector<idx_t> &group) {
		FuseChoiceDistributionWithPrior(answer, PickIndices(options, group), PickIndices(priors, group), lambda);
	};
}

double MaxPrior(const vector<double> &priors, const vector<idx_t> &indices) {
	double out = 0.0;
	for (auto idx : indices) {
		out = std::max(out, priors[idx]);
	}
	return out;
}

} // namespace

unique_ptr<SelectStatement> VerifyDecideSqlBind(ClientContext &context, const string &sql, string &error_out,
                                                vector<string> *col_names_out, vector<LogicalType> *col_types_out) {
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
			auto bound = binder->Bind(*static_cast<SQLStatement *>(copy.get()));
			if (col_names_out) {
				*col_names_out = duckdb_compat::Strs(bound.names);
			}
			if (col_types_out) {
				*col_types_out = bound.types;
			}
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
	unordered_map<string, string> col_comments;
	unordered_map<string, string> alias_to_table;
	double stage1_conf = 1.0;
	Stage1Audit stage1_audit;
	const bool is_stub_model = StringUtil::CIEquals(entry.provider, "stub");
	const PromptClauseCues clause_cues = ExtractPromptClauseCues(options.prompt);
	const auto literals = DecideExtractPromptLiterals(options.prompt, options.reference_date_iso);

	if (options.template_sql.has_value() && !options.template_sql->empty()) {
		template_sql = *options.template_sql;
	} else if (!options.templates.empty()) {
		// Stage 1a: CHOOSE(...) 1-of-N template routing
		for (const auto &tpl : options.templates) {
			try {
				auto check = ParseDecideTemplate(context, tpl.sql);
				(void)check;
			} catch (std::exception &ex) {
				result.status = "bind_error";
				result.bind_ok = false;
				result.has_sql = false;
				result.bind_error = "Invalid SQL in template '" + tpl.name + "': " + ex.what();
				result.decisions_json = "{\"status\":\"bind_error\",\"decisions\":[]}";
				return result;
			}
		}

		idx_t winner_idx = 0;
		stage1_audit.has_routing = true;
		if (options.templates.size() == 1) {
			stage1_audit.routing_candidates.emplace_back(options.templates[0].name, 1.0);
		} else {
			vector<double> priors(options.templates.size(), 0.0);
			DecideTournament t;
			t.entry = entry;
			t.local_only = options.local_only;
			t.question_id = "template_choose";
			t.instruction = "Which SQL query template best answers the user's question?";
			for (idx_t i = 0; i < options.templates.size(); i++) {
				const auto &tpl = options.templates[i];
				t.options.push_back(tpl.description.empty() ? tpl.name : tpl.name + " — " + tpl.description);
				if (!is_stub_model) {
					priors[i] = ScoreNamedTemplateLexicalMatch(options.prompt, clause_cues, tpl);
				}
			}
			const auto labels = t.options;
			t.state_of = [&](const vector<idx_t> &group) {
				string state = "Question: " + options.prompt + "\n\nCandidate SQL templates:\n";
				for (auto idx : group) {
					state += "- " + labels[idx] + "\n";
				}
				return state;
			};
			if (!is_stub_model) {
				t.adjust = FusePriors(labels, priors, 1.0);
			}
			const auto routed = DecideRunTournaments(context, {t}, "decide_sql")[0];
			const auto &final_ans = routed.answer;
			if (routed.winner == DConstants::INVALID_INDEX) {
				result.status = "needs_clarification";
				result.has_sql = false;
				result.has_clarification = true;
				result.confidence = std::isfinite(final_ans.probability) ? final_ans.probability : 0.0;
				result.clarification =
				    (routed.refused ? string("The model declined to choose a template")
				                    : "Model returned an unrecognized template choice '" + final_ans.choice + "'") +
				    ". Please clarify your request or pass template := ...";
				result.decisions_json = BuildDecisionsJson(result, literals, {}, {}, &stage1_audit);
				return result;
			}
			winner_idx = routed.winner;
			const double final_max_prior = MaxPrior(priors, routed.finalists);

			vector<pair<string, double>> ranked;
			for (auto idx : routed.finalists) {
				double p = 0.0;
				for (const auto &kv : final_ans.distribution) {
					if (StringUtil::CIEquals(kv.first, labels[idx])) {
						p = kv.second;
						break;
					}
				}
				ranked.emplace_back(options.templates[idx].name, p);
			}
			std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
			stage1_audit.routing_candidates = ranked;

			double top1 = ranked.empty() ? final_ans.probability : ranked[0].second;
			double top2 = ranked.size() >= 2 ? ranked[1].second : 0.0;
			stage1_conf = top1;
			const double stage1_min_top1 = (!is_stub_model && final_max_prior <= 0.0) ? 0.65 : 0.40;
			if (top1 - top2 < 0.08 || top1 < stage1_min_top1) {
				result.status = "needs_clarification";
				result.has_sql = false;
				result.has_clarification = true;
				result.confidence = top1;
				std::ostringstream clar;
				clar << "Multiple templates could answer this question: ";
				for (idx_t i = 0; i < std::min<idx_t>(ranked.size(), 3); i++) {
					if (i > 0) {
						clar << ", ";
					}
					clar << "'" << ranked[i].first << "' (" << StringUtil::Format("%.2f", ranked[i].second) << ")";
				}
				clar << ". Please clarify your request or pass template := ...";
				result.clarification = clar.str();
				result.decisions_json = BuildDecisionsJson(result, literals, {}, {}, &stage1_audit);
				return result;
			}
		}

		const auto &winner = options.templates[winner_idx];
		stage1_audit.routing_selected = winner.name;
		result.slots.emplace_back("__template__", winner.name);
		template_sql = winner.sql;
	} else if (!options.parts.empty()) {
		// Stage 1b: PARTS(...) / COMBINE(...) multi-part composition
		vector<DecideSqlRelation> relations;
		DecideSqlScope introspect_scope = options.scope;
		introspect_scope.sample_values = false;
		auto introspect = [&]() {
			relations = DecideIntrospectCatalog(context, introspect_scope);
		};
		if (context.transaction.HasActiveTransaction()) {
			introspect();
		} else {
			context.RunFunctionInTransaction(introspect);
		}

		const bool do_sample = options.sample_values_explicit ? options.scope.sample_values : true;
		vector<DecideSqlPartMeta> parts_meta;
		parts_meta.reserve(options.parts.size());
		for (const auto &part : options.parts) {
			auto meta = AnalyzeTemplatePart(context, part, relations, do_sample, options.scope.sample_limit);
			if (!meta.valid) {
				result.status = "bind_error";
				result.bind_ok = false;
				result.has_sql = false;
				result.bind_error = "Invalid template part '" + part.name + "': " + meta.error_message;
				result.decisions_json = "{\"status\":\"bind_error\",\"decisions\":[]}";
				return result;
			}
			parts_meta.push_back(std::move(meta));
		}

		std::ostringstream state_os;
		state_os << "Question: " << options.prompt << "\n\nAvailable SQL parts:\n";
		vector<DecideQuestion> part_qs;
		vector<string> primary_opts;
		for (const auto &meta : parts_meta) {
			const string summary = BuildPartOptionSummary(meta);
			state_os << "- " << summary << "\n";
			DecideQuestion bq;
			bq.id = "part_" + meta.name;
			bq.kind = "noul";
			bq.instruction = "The user's question asks about or filters on " + meta.name +
			                 (meta.description.empty() ? "" : (" (" + meta.description + ")")) + ".";
			part_qs.push_back(std::move(bq));
			primary_opts.push_back(summary);
		}
		vector<PartLexicalSignal> lex_sigs(parts_meta.size());
		vector<double> primary_priors(parts_meta.size(), 0.0);
		if (!is_stub_model) {
			for (idx_t i = 0; i < parts_meta.size(); i++) {
				lex_sigs[i] = ScorePartLexicalMatch(options.prompt, clause_cues, parts_meta[i]);
				primary_priors[i] = lex_sigs[i].primary_score;
			}
		}

		// The primary part is one more question of the same request, over the finalists when there are too many parts.
		DecideTournament primary;
		primary.entry = entry;
		primary.local_only = options.local_only;
		primary.question_id = "primary_part";
		primary.instruction = "Which part holds the main metric or entity the user is asking about?";
		primary.state = state_os.str();
		primary.options = primary_opts;
		if (!is_stub_model) {
			primary.adjust = FusePriors(primary_opts, primary_priors, 0.8);
		}
		const auto primary_shortlist = DecideShortlistOptions(context, {primary}, "decide_sql")[0];
		DecideQuestion pq;
		pq.id = primary.question_id;
		pq.kind = "choice";
		pq.instruction = primary.instruction;
		pq.options = PickIndices(primary_opts, primary_shortlist.finalists);
		const bool ask_primary = !primary_shortlist.failed && pq.options.size() >= 2;
		if (ask_primary) {
			part_qs.push_back(pq);
		}

		auto part_answers =
		    DecideEvaluate(context, entry, state_os.str(), part_qs, "decide_sql", options.local_only);
		if (!ask_primary) {
			DecideAnswer known = primary_shortlist.answer;
			if (!primary_shortlist.failed) { // a single part needs no question
				known.id = pq.id;
				known.kind = pq.kind;
				known.model = entry.id;
				known.choice = primary_opts[0];
				known.probability = 1.0;
				known.distribution.emplace_back(primary_opts[0], 1.0);
			}
			part_qs.push_back(std::move(pq));
			part_answers.push_back(std::move(known));
		}

		vector<double> bin_probs(parts_meta.size(), 0.0);
		double max_bin_p = 0.0;
		for (idx_t i = 0; i < parts_meta.size(); i++) {
			double raw_p = part_answers[i].probability;
			if (!is_stub_model) {
				bin_probs[i] = FuseBinaryProbabilityWithLexical(raw_p, lex_sigs[i]);
			} else {
				bin_probs[i] = raw_p;
			}
			max_bin_p = std::max(max_bin_p, bin_probs[i]);
		}

		DecideAnswer primary_ans = part_answers[parts_meta.size()];
		if (ask_primary && primary.adjust) {
			primary.adjust(primary_ans, primary_shortlist.finalists);
		}

		idx_t primary_idx = DConstants::INVALID_INDEX;
		for (idx_t i = 0; i < primary_opts.size(); i++) {
			if (StringUtil::CIEquals(primary_opts[i], primary_ans.choice)) {
				primary_idx = i;
				break;
			}
		}
		if (primary_idx == DConstants::INVALID_INDEX) {
			stage1_audit.has_parts = true;
			for (idx_t i = 0; i < parts_meta.size(); i++) {
				stage1_audit.part_entries.push_back({parts_meta[i].name, bin_probs[i], "pruned"});
			}
			result.status = "needs_clarification";
			result.has_sql = false;
			result.has_clarification = true;
			result.confidence = max_bin_p;
			result.clarification = "Model returned an unrecognized primary part choice '" + primary_ans.choice +
			                       "'. Please clarify your request.";
			result.decisions_json = BuildDecisionsJson(result, literals, part_qs, part_answers, &stage1_audit);
			return result;
		}

		vector<idx_t> selected_indices;
		unordered_set<idx_t> selected_set;
		bool any_part_lex = false;
		for (idx_t i = 0; i < parts_meta.size(); i++) {
			if (lex_sigs[i].binary_score > 0.0) {
				any_part_lex = true;
				break;
			}
		}
		for (idx_t i = 0; i < parts_meta.size(); i++) {
			double eff_thresh = options.part_threshold;
			if (!is_stub_model && any_part_lex && lex_sigs[i].binary_score <= 0.0 && i != primary_idx) {
				eff_thresh = std::max(eff_thresh, 0.995);
			}
			if (bin_probs[i] >= eff_thresh) {
				selected_indices.push_back(i);
				selected_set.insert(i);
			}
		}
		if (selected_indices.empty()) {
			if (primary_ans.probability >= options.min_confidence && bin_probs[primary_idx] >= 0.35) {
				selected_indices.push_back(primary_idx);
				selected_set.insert(primary_idx);
			} else {
				stage1_audit.has_parts = true;
				for (idx_t i = 0; i < parts_meta.size(); i++) {
					stage1_audit.part_entries.push_back({parts_meta[i].name, bin_probs[i], "pruned"});
				}
				result.status = "needs_clarification";
				result.has_sql = false;
				result.has_clarification = true;
				result.confidence = max_bin_p;
				result.clarification =
				    "No template parts matched this question confidently. Please rephrase using the available "
				    "entities or lower part_threshold.";
				result.decisions_json = BuildDecisionsJson(result, literals, part_qs, part_answers, &stage1_audit);
				return result;
			}
		} else if (!selected_set.count(primary_idx)) {
			if (primary_ans.probability >= options.min_confidence && bin_probs[primary_idx] >= 0.45) {
				selected_indices.push_back(primary_idx);
				selected_set.insert(primary_idx);
			} else {
				// Pick the highest-probability selected part as primary_idx
				primary_idx = selected_indices[0];
				for (idx_t idx : selected_indices) {
					if (bin_probs[idx] > bin_probs[primary_idx]) {
						primary_idx = idx;
					}
				}
			}
		}

		auto edges = BuildPartJoinGraph(parts_meta, relations);
		auto plan =
		    ComposeTemplateParts(context, parts_meta, edges, selected_indices, primary_idx, options.combine_sql);

		stage1_audit.has_parts = true;
		stage1_audit.root_part = plan.root_part;
		stage1_audit.selected_parts = plan.selected_parts;
		stage1_audit.bridge_parts = plan.bridge_parts;
		unordered_set<string> bridge_set(plan.bridge_parts.begin(), plan.bridge_parts.end());
		unordered_set<string> sel_name_set(plan.selected_parts.begin(), plan.selected_parts.end());
		for (idx_t i = 0; i < parts_meta.size(); i++) {
			string st = "pruned";
			if (sel_name_set.count(parts_meta[i].name)) {
				st = "selected";
			} else if (bridge_set.count(parts_meta[i].name)) {
				st = "bridge";
			}
			stage1_audit.part_entries.push_back({parts_meta[i].name, bin_probs[i], st});
		}
		for (const auto &je : plan.ordered_joins) {
			stage1_audit.join_entries.push_back({je.from_part, je.to_part, je.join_type, je.on_sql, je.source});
		}

		if (!plan.connected) {
			result.status = "needs_clarification";
			result.has_sql = false;
			result.has_clarification = true;
			result.confidence = max_bin_p;
			result.clarification = "Selected parts (" + StringUtil::Join(plan.disconnected_parts, ", ") +
			                       ") are disconnected and cannot be joined without a CROSS JOIN. Add an explicit "
			                       "ON(...) clause or clarify which entity to query.";
			result.decisions_json = BuildDecisionsJson(result, literals, part_qs, part_answers, &stage1_audit);
			return result;
		}
		if (plan.chasm_trap) {
			result.status = "needs_clarification";
			result.has_sql = false;
			result.has_clarification = true;
			result.confidence = max_bin_p;
			result.clarification = plan.chasm_detail.empty()
			                           ? "Selected parts form an N:1:M chasm trap that would multiply rows."
			                           : plan.chasm_detail;
			result.decisions_json = BuildDecisionsJson(result, literals, part_qs, part_answers, &stage1_audit);
			return result;
		}

		double sum_sel_p = 0.0;
		for (idx_t idx : selected_indices) {
			sum_sel_p += bin_probs[idx];
		}
		stage1_conf = sum_sel_p / static_cast<double>(selected_indices.size());

		result.slots.emplace_back("__parts__", StringUtil::Join(plan.selected_parts, ","));
		if (!plan.bridge_parts.empty()) {
			result.slots.emplace_back("__bridge_parts__", StringUtil::Join(plan.bridge_parts, ","));
		}
		template_sql = plan.composed_template_sql;
		alias_to_table = plan.alias_to_table;
		col_comments = plan.col_comments;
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
			vector<double> rel_priors(relations.size(), 0.0);
			DecideTournament t;
			t.entry = entry;
			t.local_only = options.local_only;
			t.question_id = "table_select";
			t.instruction = "Which table best answers the question?";
			for (idx_t i = 0; i < relations.size(); i++) {
				t.options.push_back(relations[i].display_name);
				if (!is_stub_model) {
					rel_priors[i] = ScoreRelationLexicalMatch(options.prompt, clause_cues, relations[i], relations);
				}
			}
			const auto rel_names = t.options;
			t.state_of = [&](const vector<idx_t> &group) {
				string state = "Question: " + options.prompt + "\n\nCandidate tables:\n";
				for (auto idx : group) {
					state += "- " + relations[idx].OptionDescription() + "\n";
				}
				return state;
			};
			if (!is_stub_model) {
				t.adjust = FusePriors(rel_names, rel_priors, 0.8);
			}
			const auto selected = DecideRunTournaments(context, {t}, "decide_sql")[0];
			const auto &final_ans = selected.answer;
			if (selected.winner == DConstants::INVALID_INDEX) {
				result.status = "needs_clarification";
				result.has_sql = false;
				result.has_clarification = true;
				result.confidence = std::isfinite(final_ans.probability) ? final_ans.probability : 0.0;
				result.clarification =
				    (selected.refused ? string("The model declined to choose a table")
				                      : "Model returned an unrecognized table choice '" + final_ans.choice + "'") +
				    ". Please specify the table name or pass template := ...";
				result.decisions_json = "{\"status\":\"needs_clarification\",\"decisions\":[]}";
				return result;
			}
			winner_idx = selected.winner;
			const double final_max_rel_prior = MaxPrior(rel_priors, selected.finalists);

			// Near-tie & vague-prompt detection on Stage 1:
			// when zero table/column tokens match the prompt, require higher model confidence (>= 0.65)
			// rather than guessing an arbitrary table out of a multi-table catalog.
			vector<pair<string, double>> dist = final_ans.distribution;
			std::sort(dist.begin(), dist.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
			double top1 = dist.empty() ? final_ans.probability : dist[0].second;
			double top2 = dist.size() >= 2 ? dist[1].second : 0.0;
			stage1_conf = top1;
			const double stage1_min_top1 = (!is_stub_model && final_max_rel_prior <= 0.0) ? 0.65 : 0.40;
			if (top1 - top2 < 0.08 || top1 < stage1_min_top1) {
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

		const bool do_sample = options.sample_values_explicit ? options.scope.sample_values : true;
		if (do_sample) {
			DecidePopulateSampleValues(context, winner, options.scope.sample_limit);
			for (auto &nb : fk_neighbors) {
				DecidePopulateSampleValues(context, nb, options.scope.sample_limit);
			}
		}

		template_sql = SynthesizeTablePegTemplate(winner, fk_neighbors, options.scope);
		alias_to_table["t0"] = winner.name;
		for (const auto &col : winner.columns) {
			if (!col.comment.empty()) {
				col_comments[StringUtil::Lower(col.name)] = col.comment;
			}
		}
		auto has_fk_edge = [](const DecideSqlRelation &a, const DecideSqlRelation &b) {
			auto check = [&](const vector<DecideSqlForeignKey> &edges) {
				for (const auto &fk : edges) {
					bool fwd = StringUtil::CIEquals(fk.from_relation, a.qualified_sql) &&
					           StringUtil::CIEquals(fk.to_relation, b.qualified_sql);
					bool rev = StringUtil::CIEquals(fk.from_relation, b.qualified_sql) &&
					           StringUtil::CIEquals(fk.to_relation, a.qualified_sql);
					if ((fwd || rev) && !fk.from_columns.empty() && !fk.to_columns.empty()) {
						return true;
					}
				}
				return false;
			};
			return check(a.foreign_keys) || check(b.foreign_keys);
		};
		idx_t nb_alias_idx = 1;
		for (const auto &nb : fk_neighbors) {
			if (!StringUtil::CIEquals(nb.qualified_sql, winner.qualified_sql) && has_fk_edge(winner, nb)) {
				alias_to_table["t" + std::to_string(nb_alias_idx++)] = nb.name;
			}
			for (const auto &col : nb.columns) {
				if (!col.comment.empty()) {
					col_comments[StringUtil::Lower(col.name)] = col.comment;
				}
			}
		}
	}

	// Parse template into sentinel AST + slot descriptors
	auto parsed = ParseDecideTemplate(context, template_sql);
	for (const auto &slot : parsed.slots) {
		if (slot.kind == DecideSlotKind::CHOICE_WILDCARD) {
			result.status = "bind_error";
			result.bind_ok = false;
			result.has_sql = false;
			result.bind_error =
			    "Wildcard slot ?" + slot.slot_name + "[*] is only supported inside PARTS (...) COMBINE (...)";
			result.decisions_json = BuildDecisionsJson(result, literals, {}, {}, &stage1_audit);
			return result;
		}
	}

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
			try {
				m.subquery = ExecuteSubqueryOptions(context, slot.subquery_sql);
			} catch (const InterruptException &) {
				throw;
			} catch (const std::exception &ex) {
				result.status = "bind_error";
				result.bind_ok = false;
				result.has_sql = false;
				result.bind_error = "Option query of slot '" +
				                    (slot.slot_name.empty() ? slot.sentinel_id : slot.slot_name) +
				                    "' failed: " + ErrorData(ex).Message();
				result.decisions_json = BuildDecisionsJson(result, literals, {}, {}, &stage1_audit);
				return result;
			}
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

	// Collect root tokens of numeric measure columns in ?metric[...] so a boolean filter whose name
	// overlaps a measure column (e.g. `refund` vs `p_refund` in "Average refund probability by team")
	// only matches outside the metric phrase rather than spuriously injecting WHERE refund = true.
	unordered_set<string> metric_col_tokens;
	for (const auto &m : metas) {
		if (m.slot.kind == DecideSlotKind::CHOICE_EXPR && StringUtil::CIEquals(m.slot.slot_name, "metric")) {
			for (const auto &opt : m.slot.options) {
				auto dot = opt.rfind('.');
				string col = StripOuterQuotes((dot != string::npos) ? opt.substr(dot + 1) : opt);
				for (const auto &ct : TokenizePromptWords(SplitIdentifierToWords(col))) {
					if (ct.size() >= 3) {
						metric_col_tokens.insert(SingularizeWord(ct));
					}
				}
			}
		}
	}
	const string prompt_outside_metric = PromptOutsideMetricPhrase(options.prompt, clause_cues.metric_phrase);

	for (auto &m : metas) {
		const auto &s = m.slot;
		if (s.kind == DecideSlotKind::SUBQUERY_OPTIONS && m.subquery.options.empty()) {
			mark_parent_false(m);
		} else if (s.kind == DecideSlotKind::SUBQUERY_OPTIONS) {
			const auto named = MatchSubqueryOptions(options.prompt, m.subquery.options, literals);
			if (named.size() == 1) {
				ResolvedSlotValue rv;
				rv.chosen_str = named[0];
				resolved[s.sentinel_id] = std::move(rv);
				if (!is_stub_model && !m.parent_optional_id.empty() && !resolved.count(m.parent_optional_id)) {
					ResolvedSlotValue prv;
					prv.chosen_str = "true";
					resolved[m.parent_optional_id] = std::move(prv);
				}
			} else if (named.size() >= 2) {
				// The prompt names several values: the model chooses among those.
				m.subquery.options = named;
				m.subquery.truncated = false;
			}
		} else if (s.kind == DecideSlotKind::CHOICE_EXPR) {
			const string sname = StringUtil::Lower(s.slot_name);
			// Synthesized categorical string filter (?filter_<col>['v1', 'v2', ...]):
			// prune optional predicate when zero positive sample literals appear in the prompt (or negated);
			// pre-resolve child literal when a unique positive sample literal appears in the prompt;
			// only auto-activate parent optional when the literal is >= 3 chars and not a generic query word.
			if (!m.parent_optional_id.empty() && StringUtil::StartsWith(sname, "filter_") && !s.options.empty()) {
				bool all_quoted = true;
				for (const auto &opt : s.options) {
					if (!IsSingleQuotedSqlLiteral(opt)) {
						all_quoted = false;
						break;
					}
				}
				if (all_quoted) {
					vector<string> matched_opts;
					for (const auto &opt : s.options) {
						if (MatchPromptLiteralValue(options.prompt, opt) == LiteralMatchKind::POSITIVE) {
							matched_opts.push_back(opt);
						}
					}
					if (matched_opts.empty()) {
						mark_parent_false(m);
					} else if (matched_opts.size() == 1) {
						ResolvedSlotValue rv;
						rv.chosen_str = matched_opts[0];
						resolved[s.sentinel_id] = std::move(rv);
						const string unq = StringUtil::Lower(UnquoteSqlStringLiteral(matched_opts[0]));
						if (!is_stub_model && unq.size() >= 3 && !IsGenericQueryWord(unq) &&
						    !resolved.count(m.parent_optional_id)) {
							ResolvedSlotValue prv;
							prv.active = true;
							prv.bool_val = true;
							prv.chosen_str = "true";
							resolved[m.parent_optional_id] = std::move(prv);
						}
					}
				}
			}
			// Time-period slot (?period[NONE, date_trunc(...)]): honor explicit suggested_grain or omit when no
			// temporal-grouping cue exists outside consumed date-filter spans.
			bool looks_like_period = (sname == "period");
			if (!looks_like_period) {
				for (const auto &opt : s.options) {
					if (StringUtil::Lower(opt).find("date_trunc(") != string::npos) {
						looks_like_period = true;
						break;
					}
				}
			}
			if (looks_like_period && s.allow_none && !resolved.count(s.sentinel_id)) {
				if (!literals.suggested_grain.empty()) {
					const string grain_needle = "'" + StringUtil::Lower(literals.suggested_grain) + "'";
					string grain_match;
					for (const auto &opt : s.options) {
						if (StringUtil::Lower(opt).find(grain_needle) != string::npos) {
							grain_match = opt;
							break;
						}
					}
					if (!grain_match.empty()) {
						ResolvedSlotValue rv;
						rv.chosen_str = grain_match;
						resolved[s.sentinel_id] = std::move(rv);
					}
				} else if (!PromptHasTemporalGroupingCue(options.prompt, literals)) {
					for (const auto &opt : s.options) {
						if (IsNoneLiteral(opt)) {
							ResolvedSlotValue rv;
							rv.chosen_str = opt;
							resolved[s.sentinel_id] = std::move(rv);
							break;
						}
					}
				}
			}
		} else if (s.kind == DecideSlotKind::TYPED_LITERAL) {
			if (s.typed_kind == "BOOL") {
				const string sname = StringUtil::Lower(s.slot_name);
				// If the boolean root token overlaps a numeric measure column (e.g. `refund` vs `p_refund`),
				// only treat mentions outside the metric phrase as boolean filter intent.
				bool overlaps_metric = false;
				for (const auto &bt : ExtractBoolColumnRootTokens(sname)) {
					if (bt.size() >= 3 && metric_col_tokens.count(SingularizeWord(bt))) {
						overlaps_metric = true;
						break;
					}
				}
				const string &bool_search_text = overlaps_metric ? prompt_outside_metric : options.prompt;
				if (!m.parent_optional_id.empty() && StringUtil::StartsWith(sname, "filter_")) {
					if (!PromptMentionsBoolColumn(bool_search_text, sname)) {
						mark_parent_false(m);
					} else {
						bool bval = !PromptHasNegatedBoolCue(bool_search_text, sname);
						ResolvedSlotValue rv;
						rv.bool_val = bval;
						rv.chosen_str = bval ? "true" : "false";
						rv.expr_override = duckdb_compat::ParsedConstant(Value::BOOLEAN(bval));
						resolved[s.sentinel_id] = std::move(rv);
						if (!is_stub_model && !resolved.count(m.parent_optional_id)) {
							ResolvedSlotValue prv;
							prv.active = true;
							prv.bool_val = true;
							prv.chosen_str = "true";
							resolved[m.parent_optional_id] = std::move(prv);
						}
					}
				} else if (!is_stub_model && !m.parent_optional_id.empty() &&
				           PromptMentionsBoolColumn(bool_search_text, sname)) {
					bool bval = !PromptHasNegatedBoolCue(bool_search_text, sname);
					ResolvedSlotValue rv;
					rv.bool_val = bval;
					rv.chosen_str = bval ? "true" : "false";
					rv.expr_override = duckdb_compat::ParsedConstant(Value::BOOLEAN(bval));
					resolved[s.sentinel_id] = std::move(rv);
					if (!resolved.count(m.parent_optional_id)) {
						ResolvedSlotValue prv;
						prv.active = true;
						prv.bool_val = true;
						prv.chosen_str = "true";
						resolved[m.parent_optional_id] = std::move(prv);
					}
				} else if (!is_stub_model && !options.parts.empty() && !m.parent_optional_id.empty()) {
					mark_parent_false(m);
				}
			} else if (s.typed_kind == "DATE") {
				if (literals.date_spans.empty()) {
					mark_parent_false(m);
				} else if (literals.date_spans.size() == 1) {
					resolved[s.sentinel_id] =
					    ResolveDateSlot(s.slot_name, literals.date_spans[0], date_slot_idx > 0);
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

	// Deduplicate synthesized string filters when the exact same literal value matched multiple columns
	// on the same table (e.g. 'billing' present in both `team` and `team_pred`): prefer the cleaner/shorter
	// primary column unless the prompt explicitly mentions the secondary column name.
	if (!is_stub_model) {
		unordered_map<string, vector<idx_t>> lit_to_filter_metas;
		for (idx_t i = 0; i < metas.size(); ++i) {
			const auto &m = metas[i];
			const string sname = StringUtil::Lower(m.slot.slot_name);
			if (m.slot.kind == DecideSlotKind::CHOICE_EXPR && !m.parent_optional_id.empty() &&
			    StringUtil::StartsWith(sname, "filter_")) {
				auto it = resolved.find(m.slot.sentinel_id);
				if (it != resolved.end() && IsSingleQuotedSqlLiteral(it->second.chosen_str)) {
					lit_to_filter_metas[StringUtil::Lower(it->second.chosen_str)].push_back(i);
				}
			}
		}
		for (const auto &kv : lit_to_filter_metas) {
			if (kv.second.size() < 2) {
				continue;
			}
			// Score each competing filter column: prefer explicitly mentioned column name, then shorter/fewer-token name
			idx_t best_idx = kv.second[0];
			auto col_rank = [&](idx_t midx) {
				string cname = StringUtil::Lower(metas[midx].slot.slot_name);
				if (StringUtil::StartsWith(cname, "filter_")) {
					cname = cname.substr(7);
				}
				auto ctoks = TokenizePromptWords(SplitIdentifierToWords(cname));
				auto ptoks = TokenizePromptWords(options.prompt);
				int mentioned = 0;
				for (const auto &ct : ctoks) {
					for (const auto &pt : ptoks) {
						if (ct.size() >= 3 && (pt == ct || SingularizeWord(pt) == SingularizeWord(ct))) {
							mentioned++;
							break;
						}
					}
				}
				// Higher is better: explicit mention, then fewer tokens (e.g. `team` over `team_pred`), then shorter name
				return std::make_tuple(mentioned, -static_cast<int>(ctoks.size()), -static_cast<int>(cname.size()));
			};
			auto best_rank = col_rank(best_idx);
			for (size_t k = 1; k < kv.second.size(); ++k) {
				auto r = col_rank(kv.second[k]);
				if (r > best_rank) {
					best_rank = r;
					best_idx = kv.second[k];
				}
			}
			for (idx_t midx : kv.second) {
				if (midx != best_idx) {
					const string &par_id = metas[midx].parent_optional_id;
					bool shared_with_active_sibling = false;
					for (idx_t j = 0; j < metas.size(); ++j) {
						if (j != midx && metas[j].parent_optional_id == par_id && !metas[j].force_false) {
							shared_with_active_sibling = true;
							break;
						}
					}
					if (!shared_with_active_sibling) {
						mark_parent_false(metas[midx]);
						resolved.erase(par_id);
					}
				}
			}
		}
	}

	// Deterministic activation for unambiguous single optional clauses backed by explicit prompt literals:
	// - single date-range optional clause when exactly 1 date span was extracted (e.g. "in 2025", "from March to May 2025")
	// - single LIMIT? ?top_n:NUMBER optional clause when an explicit limit cue ("top 3", "limit 5") matched
	// - single numeric threshold optional clause when a threshold cue ("over 500", ">= 5") matched
	{
		vector<string> active_date_opts;
		vector<string> active_limit_opts;
		vector<string> active_thresh_opts;
		unordered_set<string> seen_date_opt, seen_limit_opt, seen_thresh_opt;
		for (const auto &m : metas) {
			if (m.parent_optional_id.empty()) {
				continue;
			}
			auto pit = id_to_meta.find(m.parent_optional_id);
			if (pit == id_to_meta.end() || metas[pit->second].force_false) {
				continue;
			}
			const auto &ps = metas[pit->second].slot;
			if (m.slot.kind == DecideSlotKind::TYPED_LITERAL && m.slot.typed_kind == "DATE" &&
			    literals.date_spans.size() == 1 && resolved.count(m.slot.sentinel_id)) {
				if (seen_date_opt.insert(ps.sentinel_id).second) {
					active_date_opts.push_back(ps.sentinel_id);
				}
			} else if (m.slot.kind == DecideSlotKind::TYPED_LITERAL && m.slot.typed_kind == "NUMBER" &&
			           ps.kind == DecideSlotKind::OPTIONAL_LIMIT && has_limit_num) {
				if (seen_limit_opt.insert(ps.sentinel_id).second) {
					active_limit_opts.push_back(ps.sentinel_id);
				}
			} else if (m.slot.kind == DecideSlotKind::TYPED_LITERAL && m.slot.typed_kind == "NUMBER" &&
			           (ps.kind == DecideSlotKind::OPTIONAL_WHERE || ps.kind == DecideSlotKind::OPTIONAL_AND) &&
			           has_filter_num) {
				bool has_thresh_cue = false;
				for (const auto &n : literals.numbers) {
					if (!n.looks_like_limit && NumberHasThresholdCue(n)) {
						has_thresh_cue = true;
						break;
					}
				}
				if (has_thresh_cue && seen_thresh_opt.insert(ps.sentinel_id).second) {
					active_thresh_opts.push_back(ps.sentinel_id);
				}
			}
		}
		auto activate_opt = [&](const string &opt_id) {
			if (!resolved.count(opt_id)) {
				ResolvedSlotValue rv;
				rv.active = true;
				rv.bool_val = true;
				rv.chosen_str = "true";
				resolved[opt_id] = std::move(rv);
			}
		};
		if (active_date_opts.size() == 1) {
			activate_opt(active_date_opts[0]);
		}
		if (active_limit_opts.size() == 1) {
			activate_opt(active_limit_opts[0]);
		}
		if (active_thresh_opts.size() == 1) {
			activate_opt(active_thresh_opts[0]);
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
				BuildSemanticChoiceQuestion(s, col_comments, alias_to_table, q, raw_opts);
				add = true;
			}
			break;
		case DecideSlotKind::SUBQUERY_OPTIONS:
			if (m.subquery.truncated) {
				const string slot_label = s.slot_name.empty() ? s.sentinel_id : s.slot_name;
				result.status = "needs_clarification";
				result.has_sql = false;
				result.has_clarification = true;
				result.confidence = 0.0;
				result.clarification = "Slot '" + slot_label + "' has more than " +
				                       std::to_string(SUBQUERY_OPTIONS_LIMIT) +
				                       " possible values and the request names none of the first " +
				                       std::to_string(SUBQUERY_OPTIONS_LIMIT) +
				                       ". Please name the exact value, or narrow the option query of the slot.";
				result.decisions_json = BuildDecisionsJson(result, literals, {}, {}, &stage1_audit);
				return result;
			}
			if (m.subquery.options.size() == 1) {
				ResolvedSlotValue rv;
				rv.chosen_str = m.subquery.options[0];
				resolved[s.sentinel_id] = std::move(rv);
			} else if (m.subquery.options.size() >= 2) {
				q.kind = "choice";
				q.instruction = "Which filter value for '" + (s.slot_name.empty() ? s.sentinel_id : s.slot_name) +
				                "' matches the user's request?";
				q.options = m.subquery.options;
				raw_opts = q.options;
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
					string lbl = DateSpanOptionLabel(d);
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

		// Generalizable Bayesian schema-linking priors of the choice slots, for non-stub decision models
		struct SlotPriors {
			vector<double> priors;
			double lambda = 0.0; // 0: no fusion
			double max_col_lex = 0.0;
		};
		auto slot_priors = [&](const DecideTemplateSlot &s, const vector<string> &raw_opts) {
			const string sname = StringUtil::Lower(s.slot_name);
			SlotPriors out;
			out.priors.resize(raw_opts.size(), 0.0);
			if (s.kind == DecideSlotKind::CHOICE_EXPR && sname == "dim" &&
			    !clause_cues.grouping_phrase.empty()) {
				for (size_t k = 0; k < raw_opts.size(); ++k) {
					out.priors[k] = ScoreColumnLexicalMatch(clause_cues.grouping_phrase, raw_opts[k], alias_to_table,
					                                        col_comments);
					out.max_col_lex = std::max(out.max_col_lex, out.priors[k]);
				}
				if (out.max_col_lex >= 2.0) {
					for (size_t k = 0; k < raw_opts.size(); ++k) {
						if (IsNoneLiteral(raw_opts[k])) {
							out.priors[k] = -2.5;
						}
					}
				}
				out.lambda = 1.25;
			} else if (s.kind == DecideSlotKind::CHOICE_EXPR && sname == "dim" &&
			           clause_cues.grouping_phrase.empty() && s.allow_none) {
				const string lp = StringUtil::Lower(options.prompt);
				if (lp.find(" each ") == string::npos && lp.find(" every ") == string::npos &&
				    lp.find("breakdown") == string::npos) {
					for (size_t k = 0; k < raw_opts.size(); ++k) {
						if (IsNoneLiteral(raw_opts[k])) {
							out.priors[k] = 2.5;
						}
					}
					out.lambda = 1.0;
				}
			} else if (s.kind == DecideSlotKind::CHOICE_EXPR &&
			           (sname == "metric" || sname == "filter_metric") &&
			           !clause_cues.metric_phrase.empty()) {
				for (size_t k = 0; k < raw_opts.size(); ++k) {
					out.priors[k] = ScoreColumnLexicalMatch(clause_cues.metric_phrase, raw_opts[k], alias_to_table,
					                                        col_comments);
					out.max_col_lex = std::max(out.max_col_lex, out.priors[k]);
				}
				out.lambda = 1.15;
			} else if (s.kind == DecideSlotKind::CALL_CHOICE) {
				bool has_num_match = true;
				if (!options.parts.empty()) {
					has_num_match = false;
					for (const auto &m_slot : metas) {
						if (m_slot.slot.kind == DecideSlotKind::CHOICE_EXPR &&
						    StringUtil::CIEquals(m_slot.slot.slot_name, "metric")) {
							for (const auto &mopt : m_slot.slot.options) {
								if (ScoreColumnLexicalMatch(clause_cues.metric_phrase, mopt, alias_to_table,
								                            col_comments) > 0.0) {
									has_num_match = true;
									break;
								}
							}
						}
					}
				}
				for (size_t k = 0; k < raw_opts.size(); ++k) {
					out.priors[k] = ScoreAggLexicalPrior(options.prompt, raw_opts[k],
					                                     !clause_cues.grouping_phrase.empty(), has_num_match);
				}
				out.lambda = 1.0;
			} else if (s.kind == DecideSlotKind::ORDER_DIRECTION) {
				for (size_t k = 0; k < raw_opts.size(); ++k) {
					out.priors[k] = ScoreOrderDirectionPrior(options.prompt, raw_opts[k]);
				}
				out.lambda = 1.0;
			}
			return out;
		};
		vector<SlotPriors> batch_priors(batch.size());
		vector<DecideTournament> oversized;
		vector<idx_t> oversized_idx;
		const idx_t max_options = DecideMaxOptions(entry);
		for (idx_t i = 0; i < batch.size(); i++) {
			if (batch[i].kind != "choice") {
				continue;
			}
			if (!is_stub_model && batch[i].options.size() == batch_raw_options[i].size() &&
			    batch[i].options.size() >= 2) {
				batch_priors[i] = slot_priors(metas[batch_meta_idx[i]].slot, batch_raw_options[i]);
			}
			if (batch[i].options.size() > max_options) {
				DecideTournament t;
				t.entry = entry;
				t.local_only = options.local_only;
				t.question_id = batch[i].id;
				t.instruction = batch[i].instruction;
				t.state = state_os.str();
				t.options = batch[i].options;
				if (batch_priors[i].lambda > 0.0) {
					t.adjust = FusePriors(batch[i].options, batch_priors[i].priors, batch_priors[i].lambda);
				}
				oversized.push_back(std::move(t));
				oversized_idx.push_back(i);
			}
		}
		// Slots with more options than one question may carry: only the finalists join the request below.
		const auto shortlists = DecideShortlistOptions(context, oversized, "decide_sql");
		for (idx_t k = 0; k < shortlists.size(); k++) {
			const idx_t i = oversized_idx[k];
			const auto &finalists = shortlists[k].finalists;
			if (shortlists[k].failed) {
				const auto &slot = metas[batch_meta_idx[i]].slot;
				throw InvalidInputException(
				    "decide_sql: model %s for slot '%s' (not in declared options)",
				    shortlists[k].refused ? string("declined to choose")
				                          : "returned invalid choice '" + shortlists[k].answer.choice + "'",
				    slot.slot_name.empty() ? slot.sentinel_id : slot.slot_name);
			}
			batch[i].options = PickIndices(batch[i].options, finalists);
			batch_raw_options[i] = PickIndices(batch_raw_options[i], finalists);
			if (!batch_priors[i].priors.empty()) {
				batch_priors[i].priors = PickIndices(batch_priors[i].priors, finalists);
			}
		}

		batch_answers = DecideEvaluate(context, entry, state_os.str(), batch, "decide_sql", options.local_only);
		bool agg_resolved_to_count = false;
		for (idx_t i = 0; i < batch.size() && i < batch_answers.size(); i++) {
			const auto &m = metas[batch_meta_idx[i]];
			const auto &s = m.slot;
			DecideAnswer ans = batch_answers[i];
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
				const auto &disp_opts = batch[i].options;
				const auto &raw_opts = batch_raw_options[i];
				const string sname = StringUtil::Lower(s.slot_name);

				const double max_col_lex = batch_priors[i].max_col_lex;
				if (batch_priors[i].lambda > 0.0) {
					FuseChoiceDistributionWithPrior(ans, disp_opts, batch_priors[i].priors, batch_priors[i].lambda);
					batch_answers[i] = ans;
					rv.probability = ans.probability;
				}

				// Strictly map model choice back to declared raw SQL option (security: never trust arbitrary strings)
				string validated_choice;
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

				// Safety check: if the prompt explicitly asked to group "by <X>" and ZERO schema columns matched <X>,
				// verify via a focused synonym check that the chosen column genuinely corresponds to <X> rather than
				// silently dropping or hallucinating an unrelated column.
				if (!is_stub_model && s.kind == DecideSlotKind::CHOICE_EXPR && sname == "dim" &&
				    !clause_cues.grouping_phrase.empty() && max_col_lex <= 0.0 && options.min_confidence > 0.0) {
					bool has_content_tok = false;
					for (const auto &t : TokenizePromptWords(clause_cues.grouping_phrase)) {
						if (!IsGenericQueryWord(t) && !IsAllDigits(t) && t.size() >= 2) {
							has_content_tok = true;
							break;
						}
					}
					if (has_content_tok) {
						bool reject_unmatched = IsNoneLiteral(validated_choice);
						double reject_conf = ans.probability;
						if (!reject_unmatched) {
							DecideQuestion syn_q;
							syn_q.id = "verify_dim_match";
							syn_q.kind = "noul";
							const string hcol = HumanizeColumnOption(validated_choice, col_comments, alias_to_table);
							syn_q.instruction = "This refers to " + hcol + ".";
							auto syn_ans = DecideEvaluate(context, entry, clause_cues.grouping_phrase, {syn_q},
							                              "decide_sql", options.local_only);
							if (!syn_ans.empty() && syn_ans[0].probability < 0.55) {
								reject_unmatched = true;
								reject_conf = syn_ans[0].probability;
							}
						}
						if (reject_unmatched) {
							result.status = "needs_clarification";
							result.has_sql = false;
							result.has_clarification = true;
							result.confidence = reject_conf;
							result.clarification = "Requested grouping '" + clause_cues.grouping_phrase +
							                       "' did not match any column in the selected table. Please clarify.";
							result.decisions_json = BuildDecisionsJson(result, literals, batch, batch_answers, &stage1_audit);
							return result;
						}
					}
				}

				if (s.kind == DecideSlotKind::CALL_CHOICE && StringUtil::CIEquals(validated_choice, "COUNT")) {
					agg_resolved_to_count = true;
				}

				// Stage 2 near-tie detection on active required multi-option slots
				// (skip ?metric only on zero-template synthesized queries where COUNT(?metric) -> COUNT(*))
				const bool skip_metric_under_count =
				    !options.template_sql.has_value() && agg_resolved_to_count &&
				    s.kind == DecideSlotKind::CHOICE_EXPR && StringUtil::CIEquals(s.slot_name, "metric");
				bool is_required_choice =
				    !skip_metric_under_count &&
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
						result.decisions_json = BuildDecisionsJson(result, literals, batch, batch_answers, &stage1_audit);
						return result;
					}
				}

				rv.chosen_str = validated_choice;
				if (!skip_metric_under_count) {
					prob_sum += ans.probability;
				}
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
						if (DateSpanOptionLabel(d) == validated_choice) {
							const double p = rv.probability;
							rv = ResolveDateSlot(s.slot_name, d, false);
							rv.probability = p;
							break;
						}
					}
				} else if (s.kind == DecideSlotKind::TYPED_LITERAL && s.typed_kind == "TEXT") {
					rv.expr_override = duckdb_compat::ParsedConstant(Value(validated_choice));
				}
			}
			if (!(!options.template_sql.has_value() && agg_resolved_to_count &&
			      s.kind == DecideSlotKind::CHOICE_EXPR && StringUtil::CIEquals(s.slot_name, "metric"))) {
				prob_count++;
			}
			resolved[s.sentinel_id] = std::move(rv);
		}
	}

	// Relational consistency hygiene on synthesized queries:
	// 1. If ?dim chose a boolean column C, deactivate any synthesized boolean equality filter on C (avoid GROUP BY C + WHERE C = true).
	// 2. If ?dim or an active filter references a joined alias (t1, t2, ...), ensure that OPTIONAL_JOIN is kept.
	if (!options.template_sql.has_value()) {
		string chosen_dim_col;
		unordered_set<string> referenced_join_aliases;
		for (const auto &m : metas) {
			auto it = resolved.find(m.slot.sentinel_id);
			if (it == resolved.end()) {
				continue;
			}
			if (m.slot.kind == DecideSlotKind::CHOICE_EXPR && StringUtil::CIEquals(m.slot.slot_name, "dim") &&
			    !IsNoneLiteral(it->second.chosen_str)) {
				auto dot = it->second.chosen_str.rfind('.');
				string col = (dot != string::npos) ? it->second.chosen_str.substr(dot + 1) : it->second.chosen_str;
				chosen_dim_col = StringUtil::Lower(StripOuterQuotes(col));
				string al = ExtractTableAliasPrefix(it->second.chosen_str);
				if (!al.empty() && al != "t0") {
					referenced_join_aliases.insert(al);
				}
			}
			if ((m.slot.kind == DecideSlotKind::OPTIONAL_WHERE || m.slot.kind == DecideSlotKind::OPTIONAL_AND) &&
			    it->second.bool_val) {
				for (const auto &kv : alias_to_table) {
					if (kv.first != "t0" &&
					    StringUtil::Lower(m.slot.clause_sql).find(kv.first + ".") != string::npos) {
						referenced_join_aliases.insert(kv.first);
					}
				}
			}
		}
		if (!chosen_dim_col.empty()) {
			for (const auto &m : metas) {
				if (m.slot.kind == DecideSlotKind::TYPED_LITERAL && m.slot.typed_kind == "BOOL" &&
				    !m.parent_optional_id.empty()) {
					string sname = StringUtil::Lower(m.slot.slot_name);
					if (StringUtil::StartsWith(sname, "filter_")) {
						sname = sname.substr(7);
					}
					if (sname == chosen_dim_col) {
						auto pit = resolved.find(m.parent_optional_id);
						if (pit != resolved.end()) {
							pit->second.bool_val = false;
							pit->second.active = false;
							pit->second.chosen_str = "false";
						}
					}
				}
			}
		}
		if (!referenced_join_aliases.empty()) {
			for (const auto &m : metas) {
				if (m.slot.kind != DecideSlotKind::OPTIONAL_JOIN) {
					continue;
				}
				auto it = resolved.find(m.slot.sentinel_id);
				if (it != resolved.end() && !it->second.bool_val) {
					string lclause = StringUtil::Lower(m.slot.clause_sql);
					for (const auto &al : referenced_join_aliases) {
						if (lclause.find("as " + al) != string::npos || lclause.find(al + ".") != string::npos) {
							it->second.bool_val = true;
							it->second.active = true;
							it->second.chosen_str = "true";
							break;
						}
					}
				}
			}
		}
	}

	result.confidence = prob_count > 0 ? (prob_sum / static_cast<double>(prob_count)) : 1.0;

	// Record slot bindings for inspection
	bool is_synthesized_count = false;
	if (!options.template_sql.has_value()) {
		for (const auto &m : metas) {
			if (m.slot.kind == DecideSlotKind::CALL_CHOICE) {
				auto it = resolved.find(m.slot.sentinel_id);
				if (it != resolved.end() && StringUtil::CIEquals(it->second.chosen_str, "COUNT")) {
					is_synthesized_count = true;
				}
			}
		}
	}
	for (const auto &m : metas) {
		if (!m.parent_optional_id.empty()) {
			auto pit = resolved.find(m.parent_optional_id);
			if (pit != resolved.end() && !pit->second.bool_val) {
				continue;
			}
		}
		auto it = resolved.find(m.slot.sentinel_id);
		if (it != resolved.end()) {
			if (is_synthesized_count && m.slot.kind == DecideSlotKind::CHOICE_EXPR &&
			    StringUtil::CIEquals(m.slot.slot_name, "metric")) {
				continue;
			}
			if (!it->second.open_bound_known_iso.empty()) {
				continue; // not in the query
			}
			string key = m.slot.slot_name.empty() ? m.slot.sentinel_id : m.slot.slot_name;
			result.slots.emplace_back(key, it->second.chosen_str);
		}
	}

	// Specialize the SelectStatement AST
	SpecializerState st {context, resolved, !options.template_sql.has_value()};
	if (parsed.statement->node) {
		SpecializeQueryNode(*parsed.statement->node, st);
		if (!st.error_message.empty()) {
			result.status = "bind_error";
			result.bind_ok = false;
			result.has_sql = false;
			result.bind_error = st.error_message;
			result.decisions_json = BuildDecisionsJson(result, literals, batch, batch_answers, &stage1_audit);
			return result;
		}
		if (parsed.statement->node->type == QueryNodeType::SELECT_NODE &&
		    parsed.statement->node->Cast<SelectNode>().from_table) {
			CollectTableRefNames(*parsed.statement->node->Cast<SelectNode>().from_table, result.tables);
		}
	}

	result.sql = parsed.statement->ToString();
	if (!st.open_span_known_iso.empty() && result.sql.find(st.open_span_known_iso) == string::npos) {
		// The template only compares with the missing end of the span, e.g. `d <= ?to:DATE` for "since January".
		result.sql.clear();
		result.status = "needs_clarification";
		result.has_clarification = true;
		result.clarification = "The request has an open-ended date range (" + st.open_span_known_iso +
		                       "), but the template has no slot for that bound. Please give both dates.";
		result.decisions_json = BuildDecisionsJson(result, literals, batch, batch_answers, &stage1_audit);
		return result;
	}
	result.has_sql = true;

	// Bind-verify without executing
	auto verified_stmt = VerifyDecideSqlBind(context, result.sql, result.bind_error);
	if (!verified_stmt) {
		result.bind_ok = false;
		result.status = "bind_error";
		result.decisions_json = BuildDecisionsJson(result, literals, batch, batch_answers, &stage1_audit);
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
			result.decisions_json = BuildDecisionsJson(result, literals, batch, batch_answers, &stage1_audit);
			return result;
		}
	}

	if (result.confidence < options.min_confidence) {
		result.status = "low_confidence";
	} else {
		result.status = "ok";
	}
	result.decisions_json = BuildDecisionsJson(result, literals, batch, batch_answers, &stage1_audit);
	return result;
}

} // namespace anofox
} // namespace duckdb
