#include "decide_peg_dialect.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/main/extension_callback_manager.hpp"
#include "duckdb/parser/expression/columnref_expression.hpp"
#include "duckdb/parser/expression/comparison_expression.hpp"
#include "duckdb/parser/expression/conjunction_expression.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/expression/function_expression.hpp"
#include "duckdb/parser/expression/star_expression.hpp"
#include "duckdb/parser/expression/subquery_expression.hpp"
#include "duckdb/parser/parsed_expression_iterator.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/query_node/select_node.hpp"
#include "duckdb/parser/query_node/set_operation_node.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb/parser/tableref/basetableref.hpp"
#include "duckdb/parser/tableref/joinref.hpp"
#include "duckdb/parser/tableref/subqueryref.hpp"
#include "duckdb/parser/tableref/table_function_ref.hpp"
#include "duckdb_compat.hpp"

#include <cctype>
#include <type_traits>

#if defined(__has_include)
#if __has_include("duckdb/parser/peg/dialect_extension.hpp")
#define ANOFOX_HAS_PEG_DIALECT_HEADERS 1
#include "duckdb/parser/peg/dialect_extension.hpp"
#include "duckdb/parser/peg/parsed_grammar.hpp"
#include "duckdb/parser/peg/tokenizer/tokenizer.hpp"
#include "duckdb/parser/peg/transformer/peg_transformer.hpp"
#else
#define ANOFOX_HAS_PEG_DIALECT_HEADERS 0
#endif
#else
#define ANOFOX_HAS_PEG_DIALECT_HEADERS 0
#endif

namespace duckdb {
namespace anofox {

namespace {

// Sentinel function names shared between the DuckDB 2.0 PEG DialectExtension and the 1.5.6 token desugarer.
constexpr const char *SENTINEL_SLOT_EXPR = "__anofox_slot_expr";
constexpr const char *SENTINEL_SLOT_WILDCARD = "__anofox_slot_wildcard";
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
constexpr const char *SENTINEL_INLINE_DECIDE = "__anofox_inline_decide";
constexpr const char *SENTINEL_SEMANTIC_JOIN = "__anofox_semantic_join";

// Shape-based SFINAE helpers for 1.5.6 vs 2.0 AST accessors
template <class ID>
auto IdToStringImpl(const ID &id, int) -> decltype(id.GetIdentifierName()) {
	return id.GetIdentifierName();
}
inline const string &IdToStringImpl(const string &id, long) {
	return id;
}
template <class ID>
string IdToString(const ID &id) {
	return IdToStringImpl(id, 0);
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

template <class QN>
auto QualifiedNameToStringImpl(const QN &q, int) -> decltype((void)q.Name().GetIdentifierName(), string()) {
	string full;
	if (!q.Catalog().empty()) {
		full += q.Catalog().GetIdentifierName() + ".";
	}
	if (!q.Schema().empty()) {
		full += q.Schema().GetIdentifierName() + ".";
	}
	full += q.Name().GetIdentifierName();
	return full;
}
template <class QN>
auto QualifiedNameToStringImpl(const QN &q, long) -> decltype(q.name) {
	string full;
	if (!q.catalog.empty()) {
		full += q.catalog + ".";
	}
	if (!q.schema.empty()) {
		full += q.schema + ".";
	}
	full += q.name;
	return full;
}
string QualifiedNameToString(const QualifiedName &q) {
	return QualifiedNameToStringImpl(q, 0);
}

template <class SUBQ>
auto GetSubqueryStmtImpl(const SUBQ &s, int) -> decltype(s.Subquery().get()) {
	return s.Subquery().get();
}
template <class SUBQ>
auto GetSubqueryStmtImpl(const SUBQ &s, long) -> decltype(s.subquery.get()) {
	return s.subquery.get();
}

template <class SUBQ>
auto SetSubqueryStmtImpl(SUBQ &s, unique_ptr<SelectStatement> stmt, int)
    -> decltype(s.SubqueryMutable() = std::move(stmt), s.GetSubqueryTypeMutable() = SubqueryType::SCALAR, void()) {
	s.SubqueryMutable() = std::move(stmt);
	s.GetSubqueryTypeMutable() = SubqueryType::SCALAR;
}
template <class SUBQ>
auto SetSubqueryStmtImpl(SUBQ &s, unique_ptr<SelectStatement> stmt, long)
    -> decltype(s.subquery = std::move(stmt), s.subquery_type = SubqueryType::SCALAR, void()) {
	s.subquery = std::move(stmt);
	s.subquery_type = SubqueryType::SCALAR;
}

template <class CTE>
auto GetCteNodeImpl(const CTE &cte, int) -> decltype(cte.query_node.get()) {
	return cte.query_node.get();
}
template <class CTE>
auto GetCteNodeImpl(const CTE &cte, long) -> decltype(cte.query->node.get()) {
	return cte.query ? cte.query->node.get() : nullptr;
}

template <class C>
auto ExtractConstStringImpl(const C &c, int) -> decltype(c.GetLiteral().ToValue().ToString()) {
	auto v = c.GetLiteral().ToValue();
	return v.IsNull() ? string() : v.ToString();
}
template <class C>
auto ExtractConstStringImpl(const C &c, long) -> decltype(c.value.ToString()) {
	return c.value.IsNull() ? string() : c.value.ToString();
}

string ExtractStringArg(const ParsedExpression &expr) {
	if (expr.GetExpressionType() == ExpressionType::VALUE_CONSTANT) {
		return ExtractConstStringImpl(expr.Cast<ConstantExpression>(), 0);
	}
	return expr.ToString();
}

vector<string> SplitCommaOptions(const string &joined) {
	vector<string> out;
	idx_t start = 0;
	while (start <= joined.size()) {
		auto comma = joined.find(',', start);
		if (comma == string::npos) {
			auto item = joined.substr(start);
			StringUtil::Trim(item);
			if (!item.empty()) {
				out.push_back(std::move(item));
			}
			break;
		}
		auto item = joined.substr(start, comma - start);
		StringUtil::Trim(item);
		if (!item.empty()) {
			out.push_back(std::move(item));
		}
		start = comma + 1;
	}
	return out;
}

string JoinOptionsComma(const vector<string> &items) {
	string out;
	for (idx_t i = 0; i < items.size(); i++) {
		if (i > 0) {
			out += ",";
		}
		out += items[i];
	}
	return out;
}

string EscapeSqlStringLiteral(const string &s) {
	string out = "'";
	for (char c : s) {
		if (c == '\'') {
			out += "''";
		} else {
			out += c;
		}
	}
	out += "'";
	return out;
}

bool IsIdentStart(char c) {
	return std::isalpha(static_cast<unsigned char>(c)) || c == '_';
}

bool IsIdentChar(char c) {
	return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

// --- Slot Extraction from Sentinel AST ----------------------------------------------------------

void CollectSlotsFromExpression(const ParsedExpression &expr, vector<DecideTemplateSlot> &slots);
void CollectSlotsFromTableRef(const TableRef &ref, vector<DecideTemplateSlot> &slots);
void CollectSlotsFromQueryNode(const QueryNode &node, vector<DecideTemplateSlot> &slots);

void CollectSlotsFromExpression(const ParsedExpression &expr, vector<DecideTemplateSlot> &slots) {
	if (expr.GetExpressionType() == ExpressionType::FUNCTION) {
		const auto &fn = expr.Cast<FunctionExpression>();
		const auto fname = StringUtil::Lower(GetFnName(fn));
		const auto children = GetFnChildPtrs(fn);
		if (fname == SENTINEL_SLOT_WILDCARD && children.size() >= 1) {
			DecideTemplateSlot slot;
			slot.kind = DecideSlotKind::CHOICE_WILDCARD;
			slot.slot_name = ExtractStringArg(*children[0]);
			slot.sentinel_id = "__anofox_slot_" + std::to_string(slots.size());
			slots.push_back(std::move(slot));
			return;
		} else if (fname == SENTINEL_SLOT_EXPR && children.size() >= 2) {
			DecideTemplateSlot slot;
			slot.kind = DecideSlotKind::CHOICE_EXPR;
			slot.slot_name = ExtractStringArg(*children[0]);
			slot.sentinel_id = "__anofox_slot_" + std::to_string(slots.size());
			for (idx_t i = 1; i < children.size(); i++) {
				auto opt_str = children[i]->ToString();
				if (StringUtil::CIEquals(opt_str, "NONE") || StringUtil::CIEquals(opt_str, "\"NONE\"")) {
					slot.allow_none = true;
				}
				slot.options.push_back(std::move(opt_str));
			}
			slots.push_back(std::move(slot));
		} else if (fname == SENTINEL_SLOT_CALL && children.size() >= 2) {
			DecideTemplateSlot slot;
			slot.kind = DecideSlotKind::CALL_CHOICE;
			slot.slot_name = ExtractStringArg(*children[0]);
			slot.sentinel_id = "__anofox_slot_" + std::to_string(slots.size());
			slot.options = SplitCommaOptions(ExtractStringArg(*children[1]));
			slots.push_back(std::move(slot));
		} else if (fname == SENTINEL_SLOT_SUBQUERY && children.size() >= 2) {
			DecideTemplateSlot slot;
			slot.kind = DecideSlotKind::SUBQUERY_OPTIONS;
			slot.slot_name = ExtractStringArg(*children[0]);
			slot.sentinel_id = "__anofox_slot_" + std::to_string(slots.size());
			if (children[1]->GetExpressionClass() == ExpressionClass::SUBQUERY) {
				const auto &subq = children[1]->Cast<SubqueryExpression>();
				if (auto *subq_stmt = GetSubqueryStmtImpl(subq, 0)) {
					slot.subquery_sql = subq_stmt->ToString();
				}
			} else {
				slot.subquery_sql = children[1]->ToString();
			}
			slots.push_back(std::move(slot));
			// Do not recurse into the option-list subquery as template slots unless needed.
			return;
		} else if (fname == SENTINEL_SLOT_TYPED && children.size() >= 2) {
			DecideTemplateSlot slot;
			slot.kind = DecideSlotKind::TYPED_LITERAL;
			slot.slot_name = ExtractStringArg(*children[0]);
			slot.sentinel_id = "__anofox_slot_" + std::to_string(slots.size());
			slot.typed_kind = StringUtil::Upper(ExtractStringArg(*children[1]));
			slots.push_back(std::move(slot));
			return;
		} else if (fname == SENTINEL_SLOT_ORDER && children.size() >= 3) {
			DecideTemplateSlot slot;
			slot.kind = DecideSlotKind::ORDER_DIRECTION;
			slot.slot_name = ExtractStringArg(*children[0]);
			slot.sentinel_id = "__anofox_slot_" + std::to_string(slots.size());
			slot.options = SplitCommaOptions(ExtractStringArg(*children[1]));
			slots.push_back(std::move(slot));
		} else if (fname == SENTINEL_OPT_WHERE && children.size() >= 1) {
			DecideTemplateSlot slot;
			slot.kind = DecideSlotKind::OPTIONAL_WHERE;
			slot.sentinel_id = "__anofox_slot_" + std::to_string(slots.size());
			slot.clause_sql = children[0]->ToString();
			slots.push_back(std::move(slot));
		} else if (fname == SENTINEL_OPT_AND && children.size() >= 1) {
			DecideTemplateSlot slot;
			slot.kind = DecideSlotKind::OPTIONAL_AND;
			slot.sentinel_id = "__anofox_slot_" + std::to_string(slots.size());
			slot.clause_sql = children[0]->ToString();
			slots.push_back(std::move(slot));
		} else if (fname == SENTINEL_OPT_LIMIT && children.size() >= 1) {
			DecideTemplateSlot slot;
			slot.kind = DecideSlotKind::OPTIONAL_LIMIT;
			slot.sentinel_id = "__anofox_slot_" + std::to_string(slots.size());
			slot.clause_sql = children[0]->ToString();
			slots.push_back(std::move(slot));
		}
	}

	ParsedExpressionIterator::EnumerateChildren(
	    expr, [&](const ParsedExpression &child) { CollectSlotsFromExpression(child, slots); });
}

void CollectSlotsFromTableRef(const TableRef &ref, vector<DecideTemplateSlot> &slots) {
	switch (ref.type) {
	case TableReferenceType::TABLE_FUNCTION: {
		const auto &tf = ref.Cast<TableFunctionRef>();
		if (tf.function && tf.function->GetExpressionType() == ExpressionType::FUNCTION) {
			const auto &fn = tf.function->Cast<FunctionExpression>();
			const auto children = GetFnChildPtrs(fn);
			if (StringUtil::Lower(GetFnName(fn)) == SENTINEL_SLOT_TABLE && children.size() >= 2) {
				DecideTemplateSlot slot;
				slot.kind = DecideSlotKind::TABLE_CHOICE;
				slot.slot_name = ExtractStringArg(*children[0]);
				slot.sentinel_id = "__anofox_slot_" + std::to_string(slots.size());
				for (idx_t i = 1; i < children.size(); i++) {
					slot.options.push_back(ExtractStringArg(*children[i]));
				}
				slots.push_back(std::move(slot));
			}
		}
		break;
	}
	case TableReferenceType::JOIN: {
		const auto &jr = ref.Cast<JoinRef>();
		if (jr.left) {
			CollectSlotsFromTableRef(*jr.left, slots);
		}
		bool is_opt_join = false;
		string join_clause_desc;
		if (jr.condition && jr.condition->GetExpressionType() == ExpressionType::FUNCTION) {
			const auto &fn = jr.condition->Cast<FunctionExpression>();
			const auto fname = StringUtil::Lower(GetFnName(fn));
			const auto children = GetFnChildPtrs(fn);
			if (fname == SENTINEL_OPT_JOIN && !children.empty()) {
				is_opt_join = true;
				join_clause_desc = children[0]->ToString();
			} else if (fname == SENTINEL_OPT_JOIN_USING) {
				is_opt_join = true;
				for (idx_t i = 0; i < children.size(); i++) {
					if (i > 0) {
						join_clause_desc += ", ";
					}
					join_clause_desc += ExtractStringArg(*children[i]);
				}
			}
		}
		if (is_opt_join) {
			DecideTemplateSlot slot;
			slot.kind = DecideSlotKind::OPTIONAL_JOIN;
			slot.sentinel_id = "__anofox_slot_" + std::to_string(slots.size());
			slot.join_type = duckdb::JoinTypeToString(jr.type);
			slot.clause_sql = (jr.right ? jr.right->ToString() : string()) + " (" + join_clause_desc + ")";
			slots.push_back(std::move(slot));
		}
		if (jr.right) {
			CollectSlotsFromTableRef(*jr.right, slots);
		}
		if (jr.condition && !is_opt_join) {
			CollectSlotsFromExpression(*jr.condition, slots);
		} else if (jr.condition && is_opt_join) {
			const auto &fn = jr.condition->Cast<FunctionExpression>();
			for (const auto *child : GetFnChildPtrs(fn)) {
				CollectSlotsFromExpression(*child, slots);
			}
		}
		break;
	}
	case TableReferenceType::SUBQUERY: {
		const auto &sr = ref.Cast<SubqueryRef>();
		if (sr.subquery && sr.subquery->node) {
			CollectSlotsFromQueryNode(*sr.subquery->node, slots);
		}
		break;
	}
	default:
		break;
	}
}

void CollectSlotsFromQueryNode(const QueryNode &node, vector<DecideTemplateSlot> &slots) {
	for (const auto &cte : node.cte_map.map) {
		if (cte.second) {
			if (auto *cte_node = GetCteNodeImpl(*cte.second, 0)) {
				CollectSlotsFromQueryNode(*cte_node, slots);
			}
		}
	}
	if (node.type == QueryNodeType::SELECT_NODE) {
		const auto &sel = node.Cast<SelectNode>();
		if (sel.from_table) {
			CollectSlotsFromTableRef(*sel.from_table, slots);
		}
		for (const auto &expr : sel.select_list) {
			if (expr) {
				CollectSlotsFromExpression(*expr, slots);
			}
		}
		if (sel.where_clause) {
			CollectSlotsFromExpression(*sel.where_clause, slots);
		}
		if (sel.having) {
			CollectSlotsFromExpression(*sel.having, slots);
		}
		if (sel.qualify) {
			CollectSlotsFromExpression(*sel.qualify, slots);
		}
	} else if (node.type == QueryNodeType::SET_OPERATION_NODE) {
		const auto &setop = node.Cast<SetOperationNode>();
		for (const auto &child : setop.children) {
			if (child) {
				CollectSlotsFromQueryNode(*child, slots);
			}
		}
	}
	for (const auto &mod : node.modifiers) {
		if (!mod) {
			continue;
		}
		if (mod->type == ResultModifierType::ORDER_MODIFIER) {
			const auto &ord = mod->Cast<OrderModifier>();
			for (const auto &o : ord.orders) {
				if (o.expression) {
					CollectSlotsFromExpression(*o.expression, slots);
				}
			}
		} else if (mod->type == ResultModifierType::LIMIT_MODIFIER) {
			const auto &lim = mod->Cast<LimitModifier>();
			if (lim.limit) {
				CollectSlotsFromExpression(*lim.limit, slots);
			}
			if (lim.offset) {
				CollectSlotsFromExpression(*lim.offset, slots);
			}
		}
	}
}

// --- DuckDB 2.0 PEG DialectExtension & Shape-Based SFINAE ---------------------------------------

#if ANOFOX_HAS_PEG_DIALECT_HEADERS

static arena_ptr<TransformResultValue> TransformDecideWithOptionExpr(PEGTransformer &transformer,
                                                                     ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto name_id = transformer.Transform<Identifier>(list_pr, 0);
	auto val_expr = transformer.Transform<unique_ptr<ParsedExpression>>(list_pr, 2);
	val_expr->SetAlias(name_id);
	FunctionArgument arg(name_id, std::move(val_expr));
	return transformer.MakeResult<FunctionArgument>(std::move(arg));
}

static arena_ptr<TransformProcess> TransformDecideWithOptionProcess(PEGTransformer &transformer,
                                                                    ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result, TransformDecideWithOptionExpr);
}

static FunctionArgument MakeNamedStringArg(const char *field_name, const string &value) {
	auto expr = ConstantExpression::String(value);
	expr->SetAlias(Identifier(field_name));
	return FunctionArgument(Identifier(field_name), std::move(expr));
}

static arena_ptr<TransformResultValue> TransformDecideChoiceEntryExpr(PEGTransformer &transformer,
                                                                      ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto name_id = transformer.Transform<Identifier>(list_pr, 0);
	string description;
	if (list_pr.Child<OptionalParseResult>(1).HasResult()) {
		description = transformer.Transform<string>(list_pr.Child<OptionalParseResult>(1).GetResult());
	}
	auto &stmt_pr = PEGTransformerFactory::ExtractResultFromParens(list_pr.GetChild(3));
	auto inner_stmt = transformer.Transform<unique_ptr<SelectStatement>>(stmt_pr);

	vector<FunctionArgument> struct_args;
	struct_args.push_back(MakeNamedStringArg("name", name_id.GetIdentifierName()));
	struct_args.push_back(MakeNamedStringArg("description", description));
	struct_args.push_back(MakeNamedStringArg("sql", inner_stmt->ToString()));
	auto struct_expr = make_uniq<FunctionExpression>(Identifier("struct_pack"), std::move(struct_args));
	return transformer.MakeResult<unique_ptr<ParsedExpression>>(unique_ptr<ParsedExpression>(std::move(struct_expr)));
}

static arena_ptr<TransformProcess> TransformDecideChoiceEntryProcess(PEGTransformer &transformer,
                                                                     ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideChoiceEntryExpr);
}

static arena_ptr<TransformResultValue> TransformDecideChooseBlockExpr(PEGTransformer &transformer,
                                                                      ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto &inner_list = PEGTransformerFactory::ExtractResultFromParens(list_pr.GetChild(1));
	auto entry_prs = PEGTransformerFactory::ExtractParseResultsFromList(inner_list);

	vector<unique_ptr<ParsedExpression>> items;
	items.reserve(entry_prs.size());
	for (auto &entry_pr : entry_prs) {
		items.push_back(transformer.Transform<unique_ptr<ParsedExpression>>(entry_pr.get()));
	}
	auto list_expr = make_uniq<FunctionExpression>(Identifier("list_value"), std::move(items));
	list_expr->SetAlias(Identifier("templates"));
	FunctionArgument arg(Identifier("templates"), std::move(list_expr));
	return transformer.MakeResult<FunctionArgument>(std::move(arg));
}

static arena_ptr<TransformProcess> TransformDecideChooseBlockProcess(PEGTransformer &transformer,
                                                                     ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideChooseBlockExpr);
}

static arena_ptr<TransformResultValue> TransformDecidePartEntryExpr(PEGTransformer &transformer,
                                                                    ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto name_id = transformer.Transform<Identifier>(list_pr, 0);
	string description;
	if (list_pr.Child<OptionalParseResult>(1).HasResult()) {
		description = transformer.Transform<string>(list_pr.Child<OptionalParseResult>(1).GetResult());
	}
	string join_on;
	if (list_pr.Child<OptionalParseResult>(2).HasResult()) {
		auto &on_list = list_pr.Child<OptionalParseResult>(2).GetResult().Cast<ListParseResult>();
		auto &on_expr_pr = PEGTransformerFactory::ExtractResultFromParens(on_list.GetChild(1));
		auto on_expr = transformer.Transform<unique_ptr<ParsedExpression>>(on_expr_pr);
		join_on = on_expr->ToString();
	}
	auto &stmt_pr = PEGTransformerFactory::ExtractResultFromParens(list_pr.GetChild(4));
	auto inner_stmt = transformer.Transform<unique_ptr<SelectStatement>>(stmt_pr);

	vector<FunctionArgument> struct_args;
	struct_args.push_back(MakeNamedStringArg("name", name_id.GetIdentifierName()));
	struct_args.push_back(MakeNamedStringArg("description", description));
	struct_args.push_back(MakeNamedStringArg("on", join_on));
	struct_args.push_back(MakeNamedStringArg("sql", inner_stmt->ToString()));
	auto struct_expr = make_uniq<FunctionExpression>(Identifier("struct_pack"), std::move(struct_args));
	return transformer.MakeResult<unique_ptr<ParsedExpression>>(unique_ptr<ParsedExpression>(std::move(struct_expr)));
}

static arena_ptr<TransformProcess> TransformDecidePartEntryProcess(PEGTransformer &transformer,
                                                                   ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result, TransformDecidePartEntryExpr);
}

static arena_ptr<TransformResultValue> TransformDecidePartsBlockExpr(PEGTransformer &transformer,
                                                                     ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto &inner_list = PEGTransformerFactory::ExtractResultFromParens(list_pr.GetChild(1));
	auto entry_prs = PEGTransformerFactory::ExtractParseResultsFromList(inner_list);

	vector<unique_ptr<ParsedExpression>> items;
	items.reserve(entry_prs.size());
	for (auto &entry_pr : entry_prs) {
		items.push_back(transformer.Transform<unique_ptr<ParsedExpression>>(entry_pr.get()));
	}
	auto list_expr = make_uniq<FunctionExpression>(Identifier("list_value"), std::move(items));
	list_expr->SetAlias(Identifier("parts"));
	FunctionArgument arg(Identifier("parts"), std::move(list_expr));
	return transformer.MakeResult<FunctionArgument>(std::move(arg));
}

static arena_ptr<TransformProcess> TransformDecidePartsBlockProcess(PEGTransformer &transformer,
                                                                    ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecidePartsBlockExpr);
}

static arena_ptr<TransformResultValue> TransformDecideCombineBlockExpr(PEGTransformer &transformer,
                                                                       ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto &stmt_pr = PEGTransformerFactory::ExtractResultFromParens(list_pr.GetChild(1));
	auto combine_stmt = transformer.Transform<unique_ptr<SelectStatement>>(stmt_pr);
	return transformer.MakeResult<FunctionArgument>(MakeNamedStringArg("combine", combine_stmt->ToString()));
}

static arena_ptr<TransformProcess> TransformDecideCombineBlockProcess(PEGTransformer &transformer,
                                                                      ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideCombineBlockExpr);
}

static arena_ptr<TransformResultValue> TransformDecideChooseAtomExpr(PEGTransformer &transformer,
                                                                     ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	const bool is_sql = list_pr.Child<OptionalParseResult>(1).HasResult();
	const string prompt = transformer.Transform<string>(list_pr, 2);

	vector<FunctionArgument> fn_args;
	fn_args.emplace_back(ConstantExpression::String(prompt));

	auto &with_opt = list_pr.Child<OptionalParseResult>(3);
	if (with_opt.HasResult()) {
		auto &with_list = with_opt.GetResult().Cast<ListParseResult>();
		auto &inner_list = PEGTransformerFactory::ExtractResultFromParens(with_list.GetChild(1));
		auto opt_prs = PEGTransformerFactory::ExtractParseResultsFromList(inner_list);
		for (auto &opt_pr : opt_prs) {
			fn_args.push_back(transformer.Transform<FunctionArgument>(opt_pr.get()));
		}
	}

	fn_args.push_back(transformer.Transform<FunctionArgument>(list_pr.GetChild(4)));

	auto tf_ref = make_uniq<TableFunctionRef>();
	tf_ref->function = make_uniq<FunctionExpression>(Identifier(is_sql ? "anofox_decide_sql" : "anofox_decide_query"),
	                                                 std::move(fn_args));

	auto select_node = make_uniq<SelectNode>();
	select_node->select_list.push_back(make_uniq<StarExpression>());
	select_node->from_table = std::move(tf_ref);

	auto stmt = make_uniq<SelectStatement>();
	stmt->node = std::move(select_node);
	return transformer.MakeResult<unique_ptr<SelectStatement>>(std::move(stmt));
}

static arena_ptr<TransformProcess> TransformDecideChooseAtomProcess(PEGTransformer &transformer,
                                                                    ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result, TransformDecideChooseAtomExpr);
}

static arena_ptr<TransformResultValue> TransformDecidePartsAtomExpr(PEGTransformer &transformer,
                                                                    ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	const bool is_sql = list_pr.Child<OptionalParseResult>(1).HasResult();
	const string prompt = transformer.Transform<string>(list_pr, 2);

	vector<FunctionArgument> fn_args;
	fn_args.emplace_back(ConstantExpression::String(prompt));

	auto &with_opt = list_pr.Child<OptionalParseResult>(3);
	if (with_opt.HasResult()) {
		auto &with_list = with_opt.GetResult().Cast<ListParseResult>();
		auto &inner_list = PEGTransformerFactory::ExtractResultFromParens(with_list.GetChild(1));
		auto opt_prs = PEGTransformerFactory::ExtractParseResultsFromList(inner_list);
		for (auto &opt_pr : opt_prs) {
			fn_args.push_back(transformer.Transform<FunctionArgument>(opt_pr.get()));
		}
	}

	fn_args.push_back(transformer.Transform<FunctionArgument>(list_pr.GetChild(4)));
	auto &combine_opt = list_pr.Child<OptionalParseResult>(5);
	if (combine_opt.HasResult()) {
		fn_args.push_back(transformer.Transform<FunctionArgument>(combine_opt.GetResult()));
	}

	auto tf_ref = make_uniq<TableFunctionRef>();
	tf_ref->function = make_uniq<FunctionExpression>(Identifier(is_sql ? "anofox_decide_sql" : "anofox_decide_query"),
	                                                 std::move(fn_args));

	auto select_node = make_uniq<SelectNode>();
	select_node->select_list.push_back(make_uniq<StarExpression>());
	select_node->from_table = std::move(tf_ref);

	auto stmt = make_uniq<SelectStatement>();
	stmt->node = std::move(select_node);
	return transformer.MakeResult<unique_ptr<SelectStatement>>(std::move(stmt));
}

static arena_ptr<TransformProcess> TransformDecidePartsAtomProcess(PEGTransformer &transformer,
                                                                   ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result, TransformDecidePartsAtomExpr);
}

static arena_ptr<TransformResultValue> TransformDecideSelectAtomExpr(PEGTransformer &transformer,
                                                                     ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	const bool is_sql = list_pr.Child<OptionalParseResult>(1).HasResult();
	const string prompt = transformer.Transform<string>(list_pr, 2);

	vector<FunctionArgument> fn_args;
	fn_args.emplace_back(ConstantExpression::String(prompt));

	auto &with_opt = list_pr.Child<OptionalParseResult>(3);
	if (with_opt.HasResult()) {
		auto &with_list = with_opt.GetResult().Cast<ListParseResult>();
		auto &inner_list = PEGTransformerFactory::ExtractResultFromParens(with_list.GetChild(1));
		auto opt_prs = PEGTransformerFactory::ExtractParseResultsFromList(inner_list);
		for (auto &opt_pr : opt_prs) {
			fn_args.push_back(transformer.Transform<FunctionArgument>(opt_pr.get()));
		}
	}

	auto &tmpl_opt = list_pr.Child<OptionalParseResult>(4);
	if (tmpl_opt.HasResult()) {
		auto tmpl_stmt = transformer.Transform<unique_ptr<SelectStatement>>(tmpl_opt.GetResult());
		fn_args.push_back(MakeNamedStringArg("template", tmpl_stmt->ToString()));
	}

	auto tf_ref = make_uniq<TableFunctionRef>();
	tf_ref->function = make_uniq<FunctionExpression>(Identifier(is_sql ? "anofox_decide_sql" : "anofox_decide_query"),
	                                                 std::move(fn_args));

	auto select_node = make_uniq<SelectNode>();
	select_node->select_list.push_back(make_uniq<StarExpression>());
	select_node->from_table = std::move(tf_ref);

	auto stmt = make_uniq<SelectStatement>();
	stmt->node = std::move(select_node);
	return transformer.MakeResult<unique_ptr<SelectStatement>>(std::move(stmt));
}

static arena_ptr<TransformProcess> TransformDecideSelectAtomProcess(PEGTransformer &transformer,
                                                                    ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result, TransformDecideSelectAtomExpr);
}

static bool ContainsInlineDecideInNode(const QueryNode *node);

static bool ContainsInlineDecideInExpr(const ParsedExpression *expr) {
	if (!expr) {
		return false;
	}
	if (expr->GetExpressionType() == ExpressionType::FUNCTION) {
		const auto &fn = expr->Cast<FunctionExpression>();
		if (StringUtil::CIEquals(GetFnName(fn), SENTINEL_INLINE_DECIDE)) {
			return true;
		}
	}
	if (expr->GetExpressionType() == ExpressionType::SUBQUERY) {
		const auto *sub = GetSubqueryStmtImpl(expr->Cast<SubqueryExpression>(), 0);
		if (sub && ContainsInlineDecideInNode(sub->node.get())) {
			return true;
		}
	}
	bool found = false;
	ParsedExpressionIterator::EnumerateChildren(*expr, [&](const ParsedExpression &child) {
		if (!found && ContainsInlineDecideInExpr(&child)) {
			found = true;
		}
	});
	return found;
}

static bool ContainsInlineDecideInTableRef(const TableRef *ref) {
	if (!ref) {
		return false;
	}
	if (ref->type == TableReferenceType::SUBQUERY) {
		const auto &sr = ref->Cast<SubqueryRef>();
		return sr.subquery && ContainsInlineDecideInNode(sr.subquery->node.get());
	}
	if (ref->type == TableReferenceType::JOIN) {
		const auto &jr = ref->Cast<JoinRef>();
		return ContainsInlineDecideInTableRef(jr.left.get()) || ContainsInlineDecideInTableRef(jr.right.get());
	}
	return false;
}

static bool ContainsInlineDecideInNode(const QueryNode *node) {
	if (!node) {
		return false;
	}
	for (const auto &cte : node->cte_map.map) {
		if (cte.second) {
			const auto *qnode = GetCteNodeImpl(*cte.second, 0);
			if (ContainsInlineDecideInNode(qnode)) {
				return true;
			}
		}
	}
	if (node->type == QueryNodeType::SELECT_NODE) {
		const auto &sn = node->Cast<SelectNode>();
		if (ContainsInlineDecideInTableRef(sn.from_table.get())) {
			return true;
		}
		for (const auto &e : sn.select_list) {
			if (ContainsInlineDecideInExpr(e.get())) {
				return true;
			}
		}
		if (ContainsInlineDecideInExpr(sn.where_clause.get()) || ContainsInlineDecideInExpr(sn.having.get()) ||
		    ContainsInlineDecideInExpr(sn.qualify.get())) {
			return true;
		}
		for (const auto &g : sn.groups.group_expressions) {
			if (ContainsInlineDecideInExpr(g.get())) {
				return true;
			}
		}
		for (const auto &mod : sn.modifiers) {
			if (mod->type == ResultModifierType::ORDER_MODIFIER) {
				const auto &om = mod->Cast<OrderModifier>();
				for (const auto &o : om.orders) {
					if (ContainsInlineDecideInExpr(o.expression.get())) {
						return true;
					}
				}
			}
		}
	} else if (node->type == QueryNodeType::SET_OPERATION_NODE) {
		const auto &setop = node->Cast<SetOperationNode>();
		for (const auto &ch : setop.children) {
			if (ContainsInlineDecideInNode(ch.get())) {
				return true;
			}
		}
		return false;
	}
	return false;
}

static string ExtractSemanticJoinSource(const TableRef &tr) {
	if (tr.type == TableReferenceType::BASE_TABLE) {
		const auto &btr = tr.Cast<BaseTableRef>();
		return QualifiedNameToString(btr.GetQualifiedName());
	}
	if (tr.type == TableReferenceType::SUBQUERY) {
		const auto &sr = tr.Cast<SubqueryRef>();
		if (sr.subquery) {
			return sr.subquery->ToString();
		}
	}
	return "SELECT * FROM " + tr.ToString();
}

static const ParsedExpression &PegDerefExpr(const ParsedExpression &e) {
	return e;
}
static const ParsedExpression &PegDerefExpr(const unique_ptr<ParsedExpression> &e) {
	return *e;
}

static void RewriteSemanticJoinsInNode(QueryNode *node);

static void RewriteSemanticJoinsInTableRef(unique_ptr<TableRef> &ref) {
	if (!ref) {
		return;
	}
	if (ref->type == TableReferenceType::JOIN) {
		auto &jr = ref->Cast<JoinRef>();
		RewriteSemanticJoinsInTableRef(jr.left);
		RewriteSemanticJoinsInTableRef(jr.right);
		if (jr.condition && jr.condition->GetExpressionType() == ExpressionType::FUNCTION) {
			auto &fn = jr.condition->Cast<FunctionExpression>();
			if (GetFnName(fn) == SENTINEL_SEMANTIC_JOIN && jr.left && jr.right) {
				const string left_src = ExtractSemanticJoinSource(*jr.left);
				const string right_src = ExtractSemanticJoinSource(*jr.right);

				vector<FunctionArgument> tf_args;
				tf_args.emplace_back(ConstantExpression::String(left_src));
				tf_args.emplace_back(ConstantExpression::String(right_src));

				idx_t i = 0;
				for (const auto &ch_raw : GetFnChildren(fn)) {
					const auto &ch = PegDerefExpr(ch_raw);
					auto cp = ch.Copy();
					const string alias = duckdb_compat::Str(cp->GetAlias());
					if (i > 0 && !alias.empty()) {
						tf_args.emplace_back(Identifier(alias), std::move(cp));
					} else {
						tf_args.emplace_back(std::move(cp));
					}
					i++;
				}

				auto tf_ref = make_uniq<TableFunctionRef>();
				tf_ref->function =
				    make_uniq<FunctionExpression>(Identifier("anofox_decide_join"), std::move(tf_args));
				ref = std::move(tf_ref);
				return;
			}
		}
	} else if (ref->type == TableReferenceType::SUBQUERY) {
		auto &sr = ref->Cast<SubqueryRef>();
		if (sr.subquery && sr.subquery->node) {
			RewriteSemanticJoinsInNode(sr.subquery->node.get());
		}
	} else if (ref->type == TableReferenceType::PIVOT) {
		auto &pr = ref->Cast<PivotRef>();
		RewriteSemanticJoinsInTableRef(pr.source);
	}
}

static void RewriteSemanticJoinsInNode(QueryNode *node) {
	if (!node) {
		return;
	}
	for (auto &kv : node->cte_map.map) {
		if (kv.second) {
			if (auto *cte_node = const_cast<QueryNode *>(GetCteNodeImpl(*kv.second, 0))) {
				RewriteSemanticJoinsInNode(cte_node);
			}
		}
	}
	if (node->type == QueryNodeType::SELECT_NODE) {
		auto &sn = node->Cast<SelectNode>();
		RewriteSemanticJoinsInTableRef(sn.from_table);
	} else if (node->type == QueryNodeType::SET_OPERATION_NODE) {
		auto &setop = node->Cast<SetOperationNode>();
		for (auto &ch : setop.children) {
			RewriteSemanticJoinsInNode(ch.get());
		}
	}
}

static void RewriteSemanticJoinsInStatement(SelectStatement &stmt) {
	if (stmt.node) {
		RewriteSemanticJoinsInNode(stmt.node.get());
	}
}

static arena_ptr<TransformResultValue> TransformDecideCompileSelectAtomExpr(PEGTransformer &transformer,
                                                                             ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto &inner_pr = PEGTransformerFactory::ExtractResultFromParens(list_pr.GetChild(2));
	auto inner_stmt = transformer.Transform<unique_ptr<SelectStatement>>(inner_pr);
	if (inner_stmt) {
		RewriteSemanticJoinsInStatement(*inner_stmt);
	}

	vector<FunctionArgument> fn_args;
	fn_args.emplace_back(ConstantExpression::String(inner_stmt->ToString()));

	auto tf_ref = make_uniq<TableFunctionRef>();
	tf_ref->function = make_uniq<FunctionExpression>(Identifier("anofox_decide_compile_sql"), std::move(fn_args));

	auto select_node = make_uniq<SelectNode>();
	select_node->select_list.push_back(make_uniq<StarExpression>());
	select_node->from_table = std::move(tf_ref);

	auto stmt = make_uniq<SelectStatement>();
	stmt->node = std::move(select_node);
	return transformer.MakeResult<unique_ptr<SelectStatement>>(std::move(stmt));
}

static arena_ptr<TransformProcess> TransformDecideCompileSelectAtomProcess(PEGTransformer &transformer,
                                                                           ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideCompileSelectAtomExpr);
}

static arena_ptr<TransformResultValue> BuildDecideCheckSelectAtom(PEGTransformer &transformer, ListParseResult &list_pr,
                                                                 const string &source_str) {
	const bool is_summary = list_pr.Child<OptionalParseResult>(2).HasResult();
	const bool is_sql = list_pr.Child<OptionalParseResult>(3).HasResult();

	vector<FunctionArgument> fn_args;
	fn_args.emplace_back(ConstantExpression::String(source_str));

	auto &rules_opt = list_pr.Child<OptionalParseResult>(7);
	if (rules_opt.HasResult()) {
		auto &inner_list = PEGTransformerFactory::ExtractResultFromParens(rules_opt.GetResult());
		auto entry_prs = PEGTransformerFactory::ExtractParseResultsFromList(inner_list);
		vector<unique_ptr<ParsedExpression>> items;
		items.reserve(entry_prs.size());
		for (auto &entry_pr : entry_prs) {
			items.push_back(transformer.Transform<unique_ptr<ParsedExpression>>(entry_pr.get()));
		}
		fn_args.emplace_back(
		    unique_ptr<ParsedExpression>(make_uniq<FunctionExpression>(Identifier("list_value"), std::move(items))));
	}

	auto &with_opt = list_pr.Child<OptionalParseResult>(6);
	if (with_opt.HasResult()) {
		auto &with_list = with_opt.GetResult().Cast<ListParseResult>();
		auto &inner_list = PEGTransformerFactory::ExtractResultFromParens(with_list.GetChild(1));
		auto opt_prs = PEGTransformerFactory::ExtractParseResultsFromList(inner_list);
		for (auto &opt_pr : opt_prs) {
			fn_args.push_back(transformer.Transform<FunctionArgument>(opt_pr.get()));
		}
	}

	auto tf_ref = make_uniq<TableFunctionRef>();
	tf_ref->function = make_uniq<FunctionExpression>(
	    Identifier(is_summary ? "anofox_decide_check_summary" : "anofox_decide_check"), std::move(fn_args));

	auto select_node = make_uniq<SelectNode>();
	select_node->select_list.push_back(make_uniq<StarExpression>());
	select_node->from_table = std::move(tf_ref);

	auto check_stmt = make_uniq<SelectStatement>();
	check_stmt->node = std::move(select_node);

	if (!is_sql) {
		return transformer.MakeResult<unique_ptr<SelectStatement>>(std::move(check_stmt));
	}

	vector<FunctionArgument> compile_args;
	compile_args.emplace_back(ConstantExpression::String(check_stmt->ToString()));

	auto compile_tf = make_uniq<TableFunctionRef>();
	compile_tf->function =
	    make_uniq<FunctionExpression>(Identifier("anofox_decide_compile_sql"), std::move(compile_args));

	auto compile_node = make_uniq<SelectNode>();
	compile_node->select_list.push_back(make_uniq<StarExpression>());
	compile_node->from_table = std::move(compile_tf);

	auto compile_stmt = make_uniq<SelectStatement>();
	compile_stmt->node = std::move(compile_node);
	return transformer.MakeResult<unique_ptr<SelectStatement>>(std::move(compile_stmt));
}

static arena_ptr<TransformResultValue> TransformDecideCheckSelectAtomTableExpr(PEGTransformer &transformer,
                                                                                ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto qname = transformer.Transform<QualifiedName>(list_pr, 5);
	return BuildDecideCheckSelectAtom(transformer, list_pr, QualifiedNameToString(qname));
}

static arena_ptr<TransformProcess> TransformDecideCheckSelectAtomTableProcess(PEGTransformer &transformer,
                                                                               ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideCheckSelectAtomTableExpr);
}

static arena_ptr<TransformResultValue> TransformDecideCheckSelectAtomSqlExpr(PEGTransformer &transformer,
                                                                              ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	const string source_str = transformer.Transform<string>(list_pr, 5);
	return BuildDecideCheckSelectAtom(transformer, list_pr, source_str);
}

static arena_ptr<TransformProcess> TransformDecideCheckSelectAtomSqlProcess(PEGTransformer &transformer,
                                                                             ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideCheckSelectAtomSqlExpr);
}

static arena_ptr<TransformResultValue> TransformDecideCheckSelectAtomSubqueryExpr(PEGTransformer &transformer,
                                                                                   ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto &inner_pr = PEGTransformerFactory::ExtractResultFromParens(list_pr.GetChild(5));
	auto inner_stmt = transformer.Transform<unique_ptr<SelectStatement>>(inner_pr);
	return BuildDecideCheckSelectAtom(transformer, list_pr, inner_stmt->ToString());
}

static arena_ptr<TransformProcess> TransformDecideCheckSelectAtomSubqueryProcess(PEGTransformer &transformer,
                                                                                  ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideCheckSelectAtomSubqueryExpr);
}

static arena_ptr<TransformResultValue> BuildDecideMapSelectAtom(PEGTransformer &transformer, ListParseResult &list_pr,
                                                                const string &source_str) {
	const bool is_sql = list_pr.Child<OptionalParseResult>(2).HasResult();
	auto target_qname = transformer.Transform<QualifiedName>(list_pr, 6);

	vector<FunctionArgument> fn_args;
	fn_args.emplace_back(ConstantExpression::String(source_str));
	fn_args.emplace_back(ConstantExpression::String(QualifiedNameToString(target_qname)));

	auto &with_opt = list_pr.Child<OptionalParseResult>(7);
	if (with_opt.HasResult()) {
		auto &with_list = with_opt.GetResult().Cast<ListParseResult>();
		auto &inner_list = PEGTransformerFactory::ExtractResultFromParens(with_list.GetChild(1));
		auto opt_prs = PEGTransformerFactory::ExtractParseResultsFromList(inner_list);
		for (auto &opt_pr : opt_prs) {
			fn_args.push_back(transformer.Transform<FunctionArgument>(opt_pr.get()));
		}
	}

	auto tf_ref = make_uniq<TableFunctionRef>();
	tf_ref->function = make_uniq<FunctionExpression>(
	    Identifier(is_sql ? "anofox_decide_map_columns" : "anofox_decide_map"), std::move(fn_args));

	auto select_node = make_uniq<SelectNode>();
	select_node->select_list.push_back(make_uniq<StarExpression>());
	select_node->from_table = std::move(tf_ref);

	auto map_stmt = make_uniq<SelectStatement>();
	map_stmt->node = std::move(select_node);
	return transformer.MakeResult<unique_ptr<SelectStatement>>(std::move(map_stmt));
}

static arena_ptr<TransformResultValue> TransformDecideMapSelectAtomTableExpr(PEGTransformer &transformer,
                                                                               ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto qname = transformer.Transform<QualifiedName>(list_pr, 4);
	return BuildDecideMapSelectAtom(transformer, list_pr, QualifiedNameToString(qname));
}

static arena_ptr<TransformProcess> TransformDecideMapSelectAtomTableProcess(PEGTransformer &transformer,
                                                                              ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideMapSelectAtomTableExpr);
}

static arena_ptr<TransformResultValue> TransformDecideMapSelectAtomSqlExpr(PEGTransformer &transformer,
                                                                             ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	const string source_str = transformer.Transform<string>(list_pr, 4);
	return BuildDecideMapSelectAtom(transformer, list_pr, source_str);
}

static arena_ptr<TransformProcess> TransformDecideMapSelectAtomSqlProcess(PEGTransformer &transformer,
                                                                            ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideMapSelectAtomSqlExpr);
}

static arena_ptr<TransformResultValue> TransformDecideMapSelectAtomSubqueryExpr(PEGTransformer &transformer,
                                                                                  ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto &inner_pr = PEGTransformerFactory::ExtractResultFromParens(list_pr.GetChild(4));
	auto inner_stmt = transformer.Transform<unique_ptr<SelectStatement>>(inner_pr);
	return BuildDecideMapSelectAtom(transformer, list_pr, inner_stmt->ToString());
}

static arena_ptr<TransformProcess> TransformDecideMapSelectAtomSubqueryProcess(PEGTransformer &transformer,
                                                                                 ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideMapSelectAtomSubqueryExpr);
}

static arena_ptr<TransformResultValue> BuildDecidePlotSelectAtom(PEGTransformer &transformer, ListParseResult &list_pr,
                                                                 const string *source_str, idx_t with_idx,
                                                                 idx_t tmpl_idx) {
	const bool is_sql = list_pr.Child<OptionalParseResult>(2).HasResult();
	const string prompt = transformer.Transform<string>(list_pr, 3);

	vector<FunctionArgument> fn_args;
	fn_args.emplace_back(ConstantExpression::String(prompt));
	if (source_str != nullptr) {
		fn_args.push_back(MakeNamedStringArg("source", *source_str));
	}

	auto &with_opt = list_pr.Child<OptionalParseResult>(with_idx);
	if (with_opt.HasResult()) {
		auto &with_list = with_opt.GetResult().Cast<ListParseResult>();
		auto &inner_list = PEGTransformerFactory::ExtractResultFromParens(with_list.GetChild(1));
		auto opt_prs = PEGTransformerFactory::ExtractParseResultsFromList(inner_list);
		for (auto &opt_pr : opt_prs) {
			fn_args.push_back(transformer.Transform<FunctionArgument>(opt_pr.get()));
		}
	}

	auto &tmpl_opt = list_pr.Child<OptionalParseResult>(tmpl_idx);
	if (tmpl_opt.HasResult()) {
		auto tmpl_stmt = transformer.Transform<unique_ptr<SelectStatement>>(tmpl_opt.GetResult());
		fn_args.push_back(MakeNamedStringArg("template", tmpl_stmt->ToString()));
	}

	auto tf_ref = make_uniq<TableFunctionRef>();
	tf_ref->function = make_uniq<FunctionExpression>(
	    Identifier(is_sql ? "anofox_decide_plot" : "anofox_decide_plot_query"), std::move(fn_args));

	auto select_node = make_uniq<SelectNode>();
	select_node->select_list.push_back(make_uniq<StarExpression>());
	select_node->from_table = std::move(tf_ref);

	auto stmt = make_uniq<SelectStatement>();
	stmt->node = std::move(select_node);
	return transformer.MakeResult<unique_ptr<SelectStatement>>(std::move(stmt));
}

static arena_ptr<TransformResultValue> TransformDecidePlotSelectAtomNoFromExpr(PEGTransformer &transformer,
                                                                               ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	return BuildDecidePlotSelectAtom(transformer, list_pr, nullptr, 4, 5);
}

static arena_ptr<TransformProcess> TransformDecidePlotSelectAtomNoFromProcess(PEGTransformer &transformer,
                                                                              ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecidePlotSelectAtomNoFromExpr);
}

static arena_ptr<TransformResultValue> TransformDecidePlotSelectAtomTableExpr(PEGTransformer &transformer,
                                                                              ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto qname = transformer.Transform<QualifiedName>(list_pr, 5);
	const string src = QualifiedNameToString(qname);
	return BuildDecidePlotSelectAtom(transformer, list_pr, &src, 6, 7);
}

static arena_ptr<TransformProcess> TransformDecidePlotSelectAtomTableProcess(PEGTransformer &transformer,
                                                                             ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecidePlotSelectAtomTableExpr);
}

static arena_ptr<TransformResultValue> TransformDecidePlotSelectAtomSqlExpr(PEGTransformer &transformer,
                                                                            ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	const string src = transformer.Transform<string>(list_pr, 5);
	return BuildDecidePlotSelectAtom(transformer, list_pr, &src, 6, 7);
}

static arena_ptr<TransformProcess> TransformDecidePlotSelectAtomSqlProcess(PEGTransformer &transformer,
                                                                           ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecidePlotSelectAtomSqlExpr);
}

static arena_ptr<TransformResultValue> TransformDecidePlotSelectAtomSubqueryExpr(PEGTransformer &transformer,
                                                                                 ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto &inner_pr = PEGTransformerFactory::ExtractResultFromParens(list_pr.GetChild(5));
	auto inner_stmt = transformer.Transform<unique_ptr<SelectStatement>>(inner_pr);
	const string src = inner_stmt->ToString();
	return BuildDecidePlotSelectAtom(transformer, list_pr, &src, 6, 7);
}

static arena_ptr<TransformProcess> TransformDecidePlotSelectAtomSubqueryProcess(PEGTransformer &transformer,
                                                                                ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecidePlotSelectAtomSubqueryExpr);
}

static arena_ptr<TransformResultValue> TransformDecideCheckRuleEntryExpr(PEGTransformer &transformer,
                                                                         ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto name_id = transformer.Transform<Identifier>(list_pr, 0);
	const string rule_text = transformer.Transform<string>(list_pr, 1);

	vector<FunctionArgument> struct_args;
	struct_args.push_back(MakeNamedStringArg("name", name_id.GetIdentifierName()));
	struct_args.push_back(MakeNamedStringArg("rule", rule_text));

	auto &opts_opt = list_pr.Child<OptionalParseResult>(2);
	if (opts_opt.HasResult()) {
		auto &inner_list = PEGTransformerFactory::ExtractResultFromParens(opts_opt.GetResult());
		auto opt_prs = PEGTransformerFactory::ExtractParseResultsFromList(inner_list);
		for (auto &opt_pr : opt_prs) {
			struct_args.push_back(transformer.Transform<FunctionArgument>(opt_pr.get()));
		}
	}

	auto struct_expr = make_uniq<FunctionExpression>(Identifier("struct_pack"), std::move(struct_args));
	return transformer.MakeResult<unique_ptr<ParsedExpression>>(unique_ptr<ParsedExpression>(std::move(struct_expr)));
}

static arena_ptr<TransformProcess> TransformDecideCheckRuleEntryProcess(PEGTransformer &transformer,
                                                                        ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideCheckRuleEntryExpr);
}



static arena_ptr<TransformResultValue> TransformDecideTopSelectStatementExpr(PEGTransformer &transformer,
                                                                             ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto stmt = transformer.Transform<unique_ptr<SelectStatement>>(list_pr, 0);
	if (stmt) {
		RewriteSemanticJoinsInStatement(*stmt);
	}
	if (stmt && stmt->node && ContainsInlineDecideInNode(stmt->node.get())) {
		vector<FunctionArgument> fn_args;
		fn_args.emplace_back(ConstantExpression::String(stmt->ToString()));

		auto tf_ref = make_uniq<TableFunctionRef>();
		tf_ref->function =
		    make_uniq<FunctionExpression>(Identifier("anofox_decide_compile_query"), std::move(fn_args));

		auto select_node = make_uniq<SelectNode>();
		select_node->select_list.push_back(make_uniq<StarExpression>());
		select_node->from_table = std::move(tf_ref);

		auto wrapped = make_uniq<SelectStatement>();
		wrapped->node = std::move(select_node);
		return transformer.MakeResult<unique_ptr<SQLStatement>>(unique_ptr<SQLStatement>(std::move(wrapped)));
	}
	return transformer.MakeResult<unique_ptr<SQLStatement>>(unique_ptr<SQLStatement>(std::move(stmt)));
}

static arena_ptr<TransformProcess> TransformDecideTopSelectStatementProcess(PEGTransformer &transformer,
                                                                              ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideTopSelectStatementExpr);
}

static void AppendDecideWithOptions(PEGTransformer &transformer, OptionalParseResult &with_opt,
                                    vector<FunctionArgument> &fn_args) {
	if (!with_opt.HasResult()) {
		return;
	}
	auto &with_list = with_opt.GetResult().Cast<ListParseResult>();
	auto &inner_list = PEGTransformerFactory::ExtractResultFromParens(with_list.GetChild(1));
	auto opt_prs = PEGTransformerFactory::ExtractParseResultsFromList(inner_list);
	for (auto &opt_pr : opt_prs) {
		fn_args.push_back(transformer.Transform<FunctionArgument>(opt_pr.get()));
	}
}

static unique_ptr<ParsedExpression> TransformDecideOnExpr(PEGTransformer &transformer, OptionalParseResult &on_opt) {
	if (!on_opt.HasResult()) {
		return duckdb_compat::ParsedConstant(Value());
	}
	auto &on_list = on_opt.GetResult().Cast<ListParseResult>();
	return transformer.Transform<unique_ptr<ParsedExpression>>(on_list, 1);
}

static arena_ptr<TransformResultValue> TransformDecideExprBinaryExpr(PEGTransformer &transformer,
                                                                     ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	const string prompt = transformer.Transform<string>(list_pr, 1);
	auto on_expr = TransformDecideOnExpr(transformer, list_pr.Child<OptionalParseResult>(2));

	vector<FunctionArgument> fn_args;
	fn_args.emplace_back(ConstantExpression::String("binary"));
	fn_args.emplace_back(ConstantExpression::String(prompt));
	fn_args.emplace_back(std::move(on_expr));
	fn_args.emplace_back(duckdb_compat::ParsedConstant(Value()));
	AppendDecideWithOptions(transformer, list_pr.Child<OptionalParseResult>(3), fn_args);

	auto fn = make_uniq<FunctionExpression>(Identifier(SENTINEL_INLINE_DECIDE), std::move(fn_args));
	return transformer.MakeResult<unique_ptr<ParsedExpression>>(unique_ptr<ParsedExpression>(std::move(fn)));
}

static arena_ptr<TransformProcess> TransformDecideExprBinaryProcess(PEGTransformer &transformer,
                                                                    ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result, TransformDecideExprBinaryExpr);
}

static arena_ptr<TransformResultValue> TransformDecideExprChoiceOrScore(PEGTransformer &transformer,
                                                                        ParseResult &parse_result, const char *kind) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	const string prompt = transformer.Transform<string>(list_pr, 2);
	auto on_expr = TransformDecideOnExpr(transformer, list_pr.Child<OptionalParseResult>(3));

	auto opt_prs = PEGTransformerFactory::ExtractParseResultsFromList(list_pr.GetChild(5));
	vector<unique_ptr<ParsedExpression>> list_elems;
	for (auto &op : opt_prs) {
		list_elems.push_back(transformer.Transform<unique_ptr<ParsedExpression>>(op.get()));
	}
	auto opts_list_expr = make_uniq<FunctionExpression>(Identifier("list_value"), std::move(list_elems));

	vector<FunctionArgument> fn_args;
	fn_args.emplace_back(ConstantExpression::String(kind));
	fn_args.emplace_back(ConstantExpression::String(prompt));
	fn_args.emplace_back(std::move(on_expr));
	fn_args.emplace_back(std::move(opts_list_expr));
	AppendDecideWithOptions(transformer, list_pr.Child<OptionalParseResult>(7), fn_args);

	auto fn = make_uniq<FunctionExpression>(Identifier(SENTINEL_INLINE_DECIDE), std::move(fn_args));
	return transformer.MakeResult<unique_ptr<ParsedExpression>>(unique_ptr<ParsedExpression>(std::move(fn)));
}

static arena_ptr<TransformResultValue> TransformDecideExprChoiceExpr(PEGTransformer &transformer,
                                                                     ParseResult &parse_result) {
	return TransformDecideExprChoiceOrScore(transformer, parse_result, "choice");
}

static arena_ptr<TransformProcess> TransformDecideExprChoiceProcess(PEGTransformer &transformer,
                                                                    ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result, TransformDecideExprChoiceExpr);
}

static arena_ptr<TransformResultValue> TransformDecideExprScoreExpr(PEGTransformer &transformer,
                                                                    ParseResult &parse_result) {
	return TransformDecideExprChoiceOrScore(transformer, parse_result, "score");
}

static arena_ptr<TransformProcess> TransformDecideExprScoreProcess(PEGTransformer &transformer,
                                                                   ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result, TransformDecideExprScoreExpr);
}

static arena_ptr<TransformResultValue> TransformDecideTableSlotRefExpr(PEGTransformer &transformer,
                                                                       ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	optional<Identifier> alias_colon;
	if (list_pr.Child<OptionalParseResult>(0).HasResult()) {
		alias_colon = transformer.Transform<Identifier>(list_pr.Child<OptionalParseResult>(0).GetResult());
	}
	optional<Identifier> slot_id;
	if (list_pr.Child<OptionalParseResult>(2).HasResult()) {
		slot_id = transformer.Transform<Identifier>(list_pr.Child<OptionalParseResult>(2).GetResult());
	}
	const string slot_name = slot_id ? slot_id->GetIdentifierName() : string();

	auto table_prs = PEGTransformerFactory::ExtractParseResultsFromList(list_pr.GetChild(4));
	vector<unique_ptr<ParsedExpression>> fn_args;
	fn_args.push_back(ConstantExpression::String(slot_name));
	for (auto &tbl_pr : table_prs) {
		auto base_tbl = transformer.Transform<unique_ptr<BaseTableRef>>(tbl_pr.get());
		fn_args.push_back(ConstantExpression::String(base_tbl->ToString()));
	}

	optional<TableAlias> table_alias;
	if (list_pr.Child<OptionalParseResult>(6).HasResult()) {
		table_alias = transformer.Transform<TableAlias>(list_pr.Child<OptionalParseResult>(6).GetResult());
	}
	if (alias_colon && table_alias) {
		throw ParserException("Table reference cannot have two aliases");
	}

	auto tf_ref = make_uniq<TableFunctionRef>();
	tf_ref->function = make_uniq<FunctionExpression>(Identifier(SENTINEL_SLOT_TABLE), std::move(fn_args));
	if (alias_colon) {
		tf_ref->alias = *alias_colon;
	}
	if (table_alias) {
		tf_ref->alias = table_alias->name;
		tf_ref->column_name_alias = table_alias->column_name_alias;
	}
	return transformer.MakeResult<unique_ptr<TableRef>>(unique_ptr<TableRef>(std::move(tf_ref)));
}

static arena_ptr<TransformProcess> TransformDecideTableSlotRefProcess(PEGTransformer &transformer,
                                                                      ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideTableSlotRefExpr);
}

static arena_ptr<TransformResultValue> TransformDecideSemanticJoinExpr(PEGTransformer &transformer,
                                                                       ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto right_ref = transformer.Transform<unique_ptr<TableRef>>(list_pr, 1);
	const string criterion = transformer.Transform<string>(list_pr, 3);

	vector<unique_ptr<ParsedExpression>> args;
	args.push_back(ConstantExpression::String(criterion));

	auto &with_opt = list_pr.Child<OptionalParseResult>(4);
	if (with_opt.HasResult()) {
		auto &with_list = with_opt.GetResult().Cast<ListParseResult>();
		auto &inner_list = PEGTransformerFactory::ExtractResultFromParens(with_list.GetChild(1));
		auto opt_prs = PEGTransformerFactory::ExtractParseResultsFromList(inner_list);
		for (auto &opt_pr : opt_prs) {
			auto fa = transformer.Transform<FunctionArgument>(opt_pr.get());
			auto expr = std::move(fa.GetExpressionMutable());
			if (fa.HasName()) {
				expr->SetAlias(fa.GetName());
			}
			args.push_back(std::move(expr));
		}
	}

	auto result = make_uniq<JoinRef>();
	result->type = JoinType::INNER;
	result->right = std::move(right_ref);
	result->condition = make_uniq<FunctionExpression>(Identifier(SENTINEL_SEMANTIC_JOIN), std::move(args));
	return transformer.MakeResult<unique_ptr<TableRef>>(unique_ptr<TableRef>(std::move(result)));
}

static arena_ptr<TransformProcess> TransformDecideSemanticJoinProcess(PEGTransformer &transformer,
                                                                      ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideSemanticJoinExpr);
}

static arena_ptr<TransformResultValue> TransformDecideOptionalJoinExpr(PEGTransformer &transformer,
                                                                       ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	bool asof = false;
	transformer.TransformOptional(list_pr, 0, asof);
	JoinType join_type = JoinType::INNER;
	transformer.TransformOptional(list_pr, 1, join_type);
	auto table_ref = transformer.Transform<unique_ptr<TableRef>>(list_pr, 4);
	auto join_qualifier = transformer.Transform<JoinQualifier>(list_pr, 5);

	auto result = make_uniq<JoinRef>();
	if (asof) {
		result->ref_type = JoinRefType::ASOF;
	}
	result->type = join_type;
	result->right = std::move(table_ref);

	if (join_qualifier.on_clause) {
		vector<unique_ptr<ParsedExpression>> args;
		args.push_back(std::move(join_qualifier.on_clause));
		result->condition = make_uniq<FunctionExpression>(Identifier(SENTINEL_OPT_JOIN), std::move(args));
	} else if (!join_qualifier.using_columns.empty()) {
		vector<unique_ptr<ParsedExpression>> args;
		for (const auto &col : join_qualifier.using_columns) {
			args.push_back(ConstantExpression::String(IdToString(col)));
		}
		result->condition = make_uniq<FunctionExpression>(Identifier(SENTINEL_OPT_JOIN_USING), std::move(args));
	} else {
		throw InternalException("Invalid join qualifier found in JOIN?");
	}
	return transformer.MakeResult<unique_ptr<TableRef>>(unique_ptr<TableRef>(std::move(result)));
}

static arena_ptr<TransformProcess> TransformDecideOptionalJoinProcess(PEGTransformer &transformer,
                                                                      ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideOptionalJoinExpr);
}

static arena_ptr<TransformResultValue> TransformDecideSlotCallExpr(PEGTransformer &transformer,
                                                                   ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	optional<Identifier> slot_id;
	if (list_pr.Child<OptionalParseResult>(1).HasResult()) {
		slot_id = transformer.Transform<Identifier>(list_pr.Child<OptionalParseResult>(1).GetResult());
	}
	const string slot_name = slot_id ? slot_id->GetIdentifierName() : string();

	auto qname_prs = PEGTransformerFactory::ExtractParseResultsFromList(list_pr.GetChild(3));
	vector<string> fn_names;
	for (auto &qn_pr : qname_prs) {
		auto qname = transformer.Transform<QualifiedName>(qn_pr.get());
		fn_names.push_back(QualifiedNameToString(qname));
	}

	auto method_args = transformer.Transform<MethodArguments>(list_pr, 5);
	vector<unique_ptr<ParsedExpression>> fn_args;
	fn_args.push_back(ConstantExpression::String(slot_name));
	fn_args.push_back(ConstantExpression::String(JoinOptionsComma(fn_names)));

	for (auto &fa : method_args.arguments) {
		if (fa.GetName().empty()) {
			fn_args.push_back(std::move(fa.GetExpressionMutable()));
		} else {
			fn_args.push_back(make_uniq<ComparisonExpression>(ExpressionType::COMPARE_EQUAL,
			                                                  make_uniq<ColumnRefExpression>(fa.GetName()),
			                                                  std::move(fa.GetExpressionMutable())));
		}
	}

	auto result = make_uniq<FunctionExpression>(Identifier(SENTINEL_SLOT_CALL), std::move(fn_args));
	return transformer.MakeResult<unique_ptr<ParsedExpression>>(unique_ptr<ParsedExpression>(std::move(result)));
}

static arena_ptr<TransformProcess> TransformDecideSlotCallProcess(PEGTransformer &transformer,
                                                                  ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result, TransformDecideSlotCallExpr);
}

static arena_ptr<TransformResultValue> TransformDecideSlotWildcardExpr(PEGTransformer &transformer,
                                                                       ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	optional<Identifier> slot_id;
	if (list_pr.Child<OptionalParseResult>(1).HasResult()) {
		slot_id = transformer.Transform<Identifier>(list_pr.Child<OptionalParseResult>(1).GetResult());
	}
	const string slot_name = slot_id ? slot_id->GetIdentifierName() : string();

	vector<unique_ptr<ParsedExpression>> args;
	args.push_back(ConstantExpression::String(slot_name));
	auto result = make_uniq<FunctionExpression>(Identifier(SENTINEL_SLOT_WILDCARD), std::move(args));
	return transformer.MakeResult<unique_ptr<ParsedExpression>>(unique_ptr<ParsedExpression>(std::move(result)));
}

static arena_ptr<TransformProcess> TransformDecideSlotWildcardProcess(PEGTransformer &transformer,
                                                                          ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideSlotWildcardExpr);
}

static arena_ptr<TransformResultValue> TransformDecideSlotChoiceExpr(PEGTransformer &transformer,
                                                                         ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	optional<Identifier> slot_id;
	if (list_pr.Child<OptionalParseResult>(1).HasResult()) {
		slot_id = transformer.Transform<Identifier>(list_pr.Child<OptionalParseResult>(1).GetResult());
	}
	const string slot_name = slot_id ? slot_id->GetIdentifierName() : string();

	auto expr_prs = PEGTransformerFactory::ExtractParseResultsFromList(list_pr.GetChild(3));
	vector<unique_ptr<ParsedExpression>> items;
	items.reserve(expr_prs.size() + 1);
	items.push_back(ConstantExpression::String(slot_name));
	for (auto &e_pr : expr_prs) {
		items.push_back(transformer.Transform<unique_ptr<ParsedExpression>>(e_pr.get()));
	}
	auto result = make_uniq<FunctionExpression>(Identifier(SENTINEL_SLOT_EXPR), std::move(items));
	return transformer.MakeResult<unique_ptr<ParsedExpression>>(unique_ptr<ParsedExpression>(std::move(result)));
}

static arena_ptr<TransformProcess> TransformDecideSlotChoiceProcess(PEGTransformer &transformer,
                                                                    ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideSlotChoiceExpr);
}

static arena_ptr<TransformResultValue> TransformDecideSlotSubqueryExpr(PEGTransformer &transformer,
                                                                       ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	optional<Identifier> slot_id;
	if (list_pr.Child<OptionalParseResult>(1).HasResult()) {
		slot_id = transformer.Transform<Identifier>(list_pr.Child<OptionalParseResult>(1).GetResult());
	}
	const string slot_name = slot_id ? slot_id->GetIdentifierName() : string();

	auto select_stmt = transformer.Transform<unique_ptr<SelectStatement>>(list_pr, 3);
	auto subq = make_uniq<SubqueryExpression>();
	SetSubqueryStmtImpl(*subq, std::move(select_stmt), 0);
	vector<unique_ptr<ParsedExpression>> args;
	args.push_back(ConstantExpression::String(slot_name));
	args.push_back(std::move(subq));
	auto result = make_uniq<FunctionExpression>(Identifier(SENTINEL_SLOT_SUBQUERY), std::move(args));
	return transformer.MakeResult<unique_ptr<ParsedExpression>>(unique_ptr<ParsedExpression>(std::move(result)));
}

static arena_ptr<TransformProcess> TransformDecideSlotSubqueryProcess(PEGTransformer &transformer,
                                                                      ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideSlotSubqueryExpr);
}

static arena_ptr<TransformResultValue> TransformDecideSlotTypedExpr(PEGTransformer &transformer,
                                                                    ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	optional<Identifier> slot_id;
	if (list_pr.Child<OptionalParseResult>(1).HasResult()) {
		slot_id = transformer.Transform<Identifier>(list_pr.Child<OptionalParseResult>(1).GetResult());
	}
	const string slot_name = slot_id ? slot_id->GetIdentifierName() : string();
	auto type_id = transformer.Transform<Identifier>(list_pr, 3);
	vector<unique_ptr<ParsedExpression>> args;
	args.push_back(ConstantExpression::String(slot_name));
	args.push_back(ConstantExpression::String(StringUtil::Upper(type_id.GetIdentifierName())));
	auto result = make_uniq<FunctionExpression>(Identifier(SENTINEL_SLOT_TYPED), std::move(args));
	return transformer.MakeResult<unique_ptr<ParsedExpression>>(unique_ptr<ParsedExpression>(std::move(result)));
}

static arena_ptr<TransformProcess> TransformDecideSlotTypedProcess(PEGTransformer &transformer,
                                                                   ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result, TransformDecideSlotTypedExpr);
}

static arena_ptr<TransformResultValue> TransformDecideOptionalAndTailExpr(PEGTransformer &transformer,
                                                                         ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto expr = transformer.Transform<unique_ptr<ParsedExpression>>(list_pr, 1);
	vector<unique_ptr<ParsedExpression>> args;
	args.push_back(std::move(expr));
	auto result = make_uniq<FunctionExpression>(Identifier(SENTINEL_OPT_AND), std::move(args));
	return transformer.MakeResult<unique_ptr<ParsedExpression>>(unique_ptr<ParsedExpression>(std::move(result)));
}

static arena_ptr<TransformProcess> TransformDecideOptionalAndTailProcess(PEGTransformer &transformer,
                                                                         ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideOptionalAndTailExpr);
}

static arena_ptr<TransformResultValue> TransformDecideWhereClauseExpr(PEGTransformer &transformer,
                                                                      ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto kw_len = list_pr.GetChild(0).GetLength();
	const bool is_opt_where = kw_len.IsValid() && kw_len.GetIndex() == 6; // "WHERE?" vs "WHERE"
	auto first = transformer.Transform<unique_ptr<ParsedExpression>>(list_pr, 1);
	if (is_opt_where) {
		vector<unique_ptr<ParsedExpression>> w_args;
		w_args.push_back(std::move(first));
		first = make_uniq<FunctionExpression>(Identifier(SENTINEL_OPT_WHERE), std::move(w_args));
	}
	auto &tails_opt = list_pr.Child<OptionalParseResult>(2);
	if (!tails_opt.HasResult()) {
		return transformer.MakeResult<unique_ptr<ParsedExpression>>(std::move(first));
	}
	vector<unique_ptr<ParsedExpression>> children;
	children.push_back(std::move(first));
	for (auto &t_pr : tails_opt.GetResult().Cast<RepeatParseResult>().GetChildren()) {
		children.push_back(transformer.Transform<unique_ptr<ParsedExpression>>(t_pr.get()));
	}
	auto res = make_uniq<ConjunctionExpression>(ExpressionType::CONJUNCTION_AND, std::move(children));
	return transformer.MakeResult<unique_ptr<ParsedExpression>>(unique_ptr<ParsedExpression>(std::move(res)));
}

static arena_ptr<TransformProcess> TransformDecideWhereClauseProcess(PEGTransformer &transformer,
                                                                     ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideWhereClauseExpr);
}

static arena_ptr<TransformResultValue> TransformDecideOrderByClauseExpr(PEGTransformer &transformer,
                                                                        ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto expr = transformer.Transform<unique_ptr<ParsedExpression>>(list_pr, 0);

	auto &slot_opt = list_pr.Child<OptionalParseResult>(1);
	OrderType desc_or_asc = OrderType::ORDER_DEFAULT;
	transformer.TransformOptional(list_pr, 2, desc_or_asc);
	OrderByNullType nulls = OrderByNullType::ORDER_DEFAULT;
	transformer.TransformOptional(list_pr, 3, nulls);

	if (slot_opt.HasResult()) {
		auto &slot_list = slot_opt.GetResult().Cast<ListParseResult>();
		optional<Identifier> slot_id;
		if (slot_list.Child<OptionalParseResult>(1).HasResult()) {
			slot_id = transformer.Transform<Identifier>(slot_list.Child<OptionalParseResult>(1).GetResult());
		}
		const string slot_name = slot_id ? slot_id->GetIdentifierName() : string();
		auto dir_prs = PEGTransformerFactory::ExtractParseResultsFromList(slot_list.GetChild(3));
		vector<string> dirs;
		for (auto &d_pr : dir_prs) {
			auto ot = transformer.Transform<OrderType>(d_pr.get());
			dirs.push_back(ot == OrderType::DESCENDING ? "DESC" : "ASC");
		}
		vector<unique_ptr<ParsedExpression>> args;
		args.push_back(ConstantExpression::String(slot_name));
		args.push_back(ConstantExpression::String(JoinOptionsComma(dirs)));
		args.push_back(std::move(expr));
		expr = make_uniq<FunctionExpression>(Identifier(SENTINEL_SLOT_ORDER), std::move(args));
	}
	return transformer.MakeResult<OrderByNode>(OrderByNode(desc_or_asc, nulls, std::move(expr)));
}

static arena_ptr<TransformProcess> TransformDecideOrderByClauseProcess(PEGTransformer &transformer,
                                                                       ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideOrderByClauseExpr);
}

static arena_ptr<TransformResultValue> TransformDecideLimitClauseExpr(PEGTransformer &transformer,
                                                                      ParseResult &parse_result) {
	auto &list_pr = parse_result.Cast<ListParseResult>();
	auto kw_len = list_pr.GetChild(0).GetLength();
	const bool is_opt_limit = kw_len.IsValid() && kw_len.GetIndex() == 6; // "LIMIT?" vs "LIMIT"
	auto limit_val = transformer.Transform<LimitPercentResult>(list_pr, 1);
	if (is_opt_limit) {
		vector<unique_ptr<ParsedExpression>> args;
		args.push_back(std::move(limit_val.expression));
		limit_val.expression = make_uniq<FunctionExpression>(Identifier(SENTINEL_OPT_LIMIT), std::move(args));
	}
	return transformer.MakeResult<LimitPercentResult>(std::move(limit_val));
}

static arena_ptr<TransformProcess> TransformDecideLimitClauseProcess(PEGTransformer &transformer,
                                                                     ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result,
	                                                         TransformDecideLimitClauseExpr);
}

class DecideTokenizer final : public Tokenizer {
public:
	explicit DecideTokenizer(const PEGKeywordHelper &keyword_helper) : Tokenizer(keyword_helper) {
	}

	bool TokenizeInput(TokenizerBehavior &behavior) const override {
		bool ok = Tokenizer::TokenizeInput(behavior);
		auto &tokens = behavior.tokens;
		if (tokens.size() < 2) {
			return ok;
		}
		vector<MatcherToken> merged;
		merged.reserve(tokens.size());
		for (idx_t i = 0; i < tokens.size(); i++) {
			if (i + 1 < tokens.size() && tokens[i + 1].text == "?" &&
			    tokens[i].offset + tokens[i].length == tokens[i + 1].offset) {
				// Prefix merged tokens with '?' so IdentifierMatcher::IsIdentifier rejects them
				// and unaliased `FROM tbl WHERE? ...` / `FROM tbl LIMIT? ...` never eats them as TableAlias.
				if (StringUtil::CIEquals(tokens[i].text, "AND")) {
					merged.emplace_back("?AND", tokens[i].offset, TokenType::OPERATOR);
					i++;
					continue;
				}
				if (StringUtil::CIEquals(tokens[i].text, "WHERE")) {
					merged.emplace_back("?WHERE", tokens[i].offset, TokenType::OPERATOR);
					i++;
					continue;
				}
				if (StringUtil::CIEquals(tokens[i].text, "LIMIT")) {
					merged.emplace_back("?LIMIT", tokens[i].offset, TokenType::OPERATOR);
					i++;
					continue;
				}
			}
			if (i + 1 < tokens.size() && StringUtil::CIEquals(tokens[i].text, "DECIDE") &&
			    StringUtil::CIEquals(tokens[i + 1].text, "JOIN")) {
				bool prev_blocks = false;
				if (!merged.empty()) {
					const auto &prev = merged.back().text;
					if (StringUtil::CIEquals(prev, "AS") || StringUtil::CIEquals(prev, "FROM") ||
					    prev == "," || StringUtil::CIEquals(prev, "JOIN") || StringUtil::CIEquals(prev, "USING")) {
						prev_blocks = true;
					}
				}
				bool has_on_string = false;
				if (!prev_blocks && i + 2 < tokens.size()) {
					idx_t k = i + 2;
					if (tokens[k].text == "(") {
						int depth = 0;
						while (k < tokens.size()) {
							if (tokens[k].text == "(") {
								depth++;
							} else if (tokens[k].text == ")") {
								depth--;
								if (depth == 0) {
									k++;
									break;
								}
							}
							k++;
						}
					} else {
						k++;
						while (k + 1 < tokens.size() && tokens[k].text == ".") {
							k += 2;
						}
					}
					if (k < tokens.size() && StringUtil::CIEquals(tokens[k].text, "AS")) {
						k++;
						if (k < tokens.size()) {
							k++;
						}
					} else if (k < tokens.size() && !StringUtil::CIEquals(tokens[k].text, "ON") &&
					           tokens[k].type != TokenType::KEYWORD) {
						k++;
					}
					if (k + 1 < tokens.size() && StringUtil::CIEquals(tokens[k].text, "ON") &&
					    tokens[k + 1].type == TokenType::STRING_LITERAL) {
						has_on_string = true;
					}
				}
				if (has_on_string) {
					merged.emplace_back("?DECIDE_JOIN", tokens[i].offset, TokenType::OPERATOR);
					i++;
					continue;
				}
			}
			merged.push_back(std::move(tokens[i]));
		}
		tokens = std::move(merged);
		return ok;
	}
};

class DecideDialectExtension final : public DialectExtension {
public:
	DecideDialectExtension() : DialectExtension("decide") {
	}

	unique_ptr<Tokenizer> CreateTokenizer(CreateTokenizerInput &input) override {
		return make_uniq<DecideTokenizer>(input.keyword_helper);
	}

	void ApplyGrammarChanges(GrammarChangesInput &input) override {
		auto &g = input.parsed_grammar;

		// 1. DECIDE / DECIDE SQL SelectAtom
		g.AddRule("DecideSqlFlag <- 'SQL'");
		g.AddRule("DecideWithOption <- ColLabelOrString ('=' / ':=') Expression", TransformDecideWithOptionProcess);
		g.AddRule("DecideWithOptions <- 'WITH' Parens(List(DecideWithOption))");
		g.AddRule("DecideChoiceEntry <- ColLabel StringLiteral? ':' Parens(SelectStatementInternal)",
		          TransformDecideChoiceEntryProcess);
		g.AddRule("DecideChooseBlock <- 'CHOOSE' Parens(List(DecideChoiceEntry))", TransformDecideChooseBlockProcess);
		g.AddRule("DecidePartOnClause <- 'ON' Parens(Expression)");
		g.AddRule("DecidePartEntry <- ColLabel StringLiteral? DecidePartOnClause? ':' Parens(SelectStatementInternal)",
		          TransformDecidePartEntryProcess);
		g.AddRule("DecidePartsBlock <- 'PARTS' Parens(List(DecidePartEntry))", TransformDecidePartsBlockProcess);
		g.AddRule("DecideCombineBlock <- 'COMBINE' Parens(SelectStatementInternal)",
		          TransformDecideCombineBlockProcess);
		g.AddRule("DecideChooseAtom <- 'DECIDE' DecideSqlFlag? StringLiteral DecideWithOptions? DecideChooseBlock",
		          TransformDecideChooseAtomProcess);
		g.AddRule("DecidePartsAtom <- 'DECIDE' DecideSqlFlag? StringLiteral DecideWithOptions? DecidePartsBlock DecideCombineBlock?",
		          TransformDecidePartsAtomProcess);
		g.AddRule("DecideCompileSelectAtom <- 'DECIDE' 'SQL' Parens(SelectStatementInternal)",
		          TransformDecideCompileSelectAtomProcess);
		g.AddRule("DecideSelectAtom <- 'DECIDE' DecideSqlFlag? StringLiteral DecideWithOptions? SelectStatementInternal?",
		          TransformDecideSelectAtomProcess);
		g.PrependChoice("SelectAtom", "DecideSelectAtom");
		g.PrependChoice("SelectAtom", "DecideCompileSelectAtom");
		g.PrependChoice("SelectAtom", "DecidePartsAtom");
		g.PrependChoice("SelectAtom", "DecideChooseAtom");
		g.AddRule("DecideCheckSummaryFlag <- 'SUMMARY'");
		g.AddRule("DecideCheckRuleOpt <- ColLabel ('=' / ':=') Expression", TransformDecideWithOptionProcess);
		g.AddRule("DecideCheckRuleEntry <- ColLabel StringLiteral Parens(List(DecideCheckRuleOpt))?",
		          TransformDecideCheckRuleEntryProcess);
		g.AddRule("DecideCheckSelectAtomTable <- 'DECIDE' 'CHECK' DecideCheckSummaryFlag? DecideSqlFlag? 'ON' "
		          "QualifiedName DecideWithOptions? Parens(List(DecideCheckRuleEntry))?",
		          TransformDecideCheckSelectAtomTableProcess);
		g.AddRule("DecideCheckSelectAtomSql <- 'DECIDE' 'CHECK' DecideCheckSummaryFlag? DecideSqlFlag? 'ON' "
		          "StringLiteral DecideWithOptions? Parens(List(DecideCheckRuleEntry))?",
		          TransformDecideCheckSelectAtomSqlProcess);
		g.AddRule("DecideCheckSelectAtomSubquery <- 'DECIDE' 'CHECK' DecideCheckSummaryFlag? DecideSqlFlag? 'ON' "
		          "Parens(SelectStatementInternal) DecideWithOptions? Parens(List(DecideCheckRuleEntry))?",
		          TransformDecideCheckSelectAtomSubqueryProcess);
		g.PrependChoice("SelectAtom", "DecideCheckSelectAtomSubquery");
		g.PrependChoice("SelectAtom", "DecideCheckSelectAtomSql");
		g.PrependChoice("SelectAtom", "DecideCheckSelectAtomTable");
		g.AddRule("DecideMapSelectAtomTable <- 'DECIDE' 'MAP' DecideSqlFlag? 'FROM' "
		          "QualifiedName 'INTO' QualifiedName DecideWithOptions?",
		          TransformDecideMapSelectAtomTableProcess);
		g.AddRule("DecideMapSelectAtomSql <- 'DECIDE' 'MAP' DecideSqlFlag? 'FROM' "
		          "StringLiteral 'INTO' QualifiedName DecideWithOptions?",
		          TransformDecideMapSelectAtomSqlProcess);
		g.AddRule("DecideMapSelectAtomSubquery <- 'DECIDE' 'MAP' DecideSqlFlag? 'FROM' "
		          "Parens(SelectStatementInternal) 'INTO' QualifiedName DecideWithOptions?",
		          TransformDecideMapSelectAtomSubqueryProcess);
		g.PrependChoice("SelectAtom", "DecideMapSelectAtomSubquery");
		g.PrependChoice("SelectAtom", "DecideMapSelectAtomSql");
		g.PrependChoice("SelectAtom", "DecideMapSelectAtomTable");
		g.AddRule("DecidePlotSelectAtomNoFrom <- 'DECIDE' 'PLOT' DecideSqlFlag? StringLiteral "
		          "DecideWithOptions? SelectStatementInternal?",
		          TransformDecidePlotSelectAtomNoFromProcess);
		g.AddRule("DecidePlotSelectAtomTable <- 'DECIDE' 'PLOT' DecideSqlFlag? StringLiteral 'FROM' "
		          "QualifiedName DecideWithOptions? SelectStatementInternal?",
		          TransformDecidePlotSelectAtomTableProcess);
		g.AddRule("DecidePlotSelectAtomSql <- 'DECIDE' 'PLOT' DecideSqlFlag? StringLiteral 'FROM' "
		          "StringLiteral DecideWithOptions? SelectStatementInternal?",
		          TransformDecidePlotSelectAtomSqlProcess);
		g.AddRule("DecidePlotSelectAtomSubquery <- 'DECIDE' 'PLOT' DecideSqlFlag? StringLiteral 'FROM' "
		          "Parens(SelectStatementInternal) DecideWithOptions? SelectStatementInternal?",
		          TransformDecidePlotSelectAtomSubqueryProcess);
		g.PrependChoice("SelectAtom", "DecidePlotSelectAtomNoFrom");
		g.PrependChoice("SelectAtom", "DecidePlotSelectAtomSubquery");
		g.PrependChoice("SelectAtom", "DecidePlotSelectAtomSql");
		g.PrependChoice("SelectAtom", "DecidePlotSelectAtomTable");
		g.AddRule("DecideEmptyOpt <- 'NO_SUCH_DECIDE_KW'?");
		g.ReplaceRule("SelectStatement <- SelectStatementInternal DecideEmptyOpt",
		              TransformDecideTopSelectStatementProcess);
		g.ReplaceRule("ExplainSelectStatement <- SelectStatementInternal DecideEmptyOpt",
		              TransformDecideTopSelectStatementProcess);

		// 2. Table choice in FROM / JOIN
		g.AddRule("DecideTableSlotRef <- TableAliasColon? '?' ColLabel? '[' List(BaseTableName) ']' TableAlias?",
		          TransformDecideTableSlotRefProcess);
		g.PrependChoice("InnerTableRef", "DecideTableSlotRef");

		// 3. Optional JOINs & Semantic DECIDE JOIN
		g.AddRule("DecideSemanticJoin <- '?DECIDE_JOIN' InnerTableRef 'ON' StringLiteral DecideWithOptions?",
		          TransformDecideSemanticJoinProcess);
		g.PrependChoice("JoinClause", "DecideSemanticJoin");
		g.AddRule("DecideOptionalJoin <- Asof? JoinType? 'JOIN' '?' TableRef JoinQualifier",
		          TransformDecideOptionalJoinProcess);
		g.PrependChoice("JoinClause", "DecideOptionalJoin");

		// 4. Function & Expression slots (before Parameter so plain '?' still works)
		g.AddRule("DecideSlotCall <- '?' ColLabel? '[' List(QualifiedName) ']' FunctionExpressionArguments",
		          TransformDecideSlotCallProcess);
		g.AddRule("DecideSlotWildcard <- '?' ColLabel? '[' '*' ']'", TransformDecideSlotWildcardProcess);
		g.AddRule("DecideSlotChoiceExpr <- '?' ColLabel? '[' List(Expression) ']'", TransformDecideSlotChoiceProcess);
		g.AddRule("DecideSlotSubqueryExpr <- '?' ColLabel? '(' SelectStatementInternal ')'",
		          TransformDecideSlotSubqueryProcess);
		g.AddRule("DecideSlotTypedExpr <- '?' ColLabel? ':' ColLabel", TransformDecideSlotTypedProcess);
		g.PrependChoice("SingleExpression", "DecideSlotTypedExpr");
		g.PrependChoice("SingleExpression", "DecideSlotSubqueryExpr");
		g.PrependChoice("SingleExpression", "DecideSlotChoiceExpr");
		g.PrependChoice("SingleExpression", "DecideSlotWildcard");
		g.PrependChoice("SingleExpression", "DecideSlotCall");

		// 4b. Inline DECIDE expressions (WHERE DECIDE '...', DECIDE CHOICE, DECIDE SCORE)
		g.AddRule("DecideExprOn <- 'ON' SingleExpression");
		g.AddRule("DecideExprBinary <- 'DECIDE' StringLiteral DecideExprOn? DecideWithOptions?",
		          TransformDecideExprBinaryProcess);
		g.AddRule("DecideExprChoice <- 'DECIDE' 'CHOICE' StringLiteral DecideExprOn? '[' List(Expression) ']' DecideWithOptions?",
		          TransformDecideExprChoiceProcess);
		g.AddRule("DecideExprScore <- 'DECIDE' 'SCORE' StringLiteral DecideExprOn? '[' List(Expression) ']' DecideWithOptions?",
		          TransformDecideExprScoreProcess);
		g.PrependChoice("SingleExpression", "DecideExprBinary");
		g.PrependChoice("SingleExpression", "DecideExprChoice");
		g.PrependChoice("SingleExpression", "DecideExprScore");

		// 5. Optional WHERE / AND predicates (single sequence rule, zero choice ambiguity)
		g.AddRule("DecideOptionalAndTail <- '?AND' Expression", TransformDecideOptionalAndTailProcess);
		g.AddRule("DecideWhereKw <- '?WHERE' / 'WHERE'");
		g.ReplaceRule("WhereClause <- DecideWhereKw Expression DecideOptionalAndTail*",
		              TransformDecideWhereClauseProcess);

		// 6. Order direction slot & Optional LIMIT (single sequence rules)
		g.AddRule("DecideOrderSlot <- '?' ColLabel? '[' List(DescOrAsc) ']'");
		g.ReplaceRule("OrderByExpression <- Expression DecideOrderSlot? DescOrAsc? NullsFirstOrLast?",
		              TransformDecideOrderByClauseProcess);
		g.AddRule("DecideLimitKw <- '?LIMIT' / 'LIMIT'");
		g.ReplaceRule("LimitClause <- DecideLimitKw LimitValue", TransformDecideLimitClauseProcess);
	}
};

// Shape-based SFINAE helpers (zero version #ifs at call sites).
template <class EXT = DialectExtension>
auto RegisterDialectImpl(DatabaseInstance &db, int)
    -> decltype(EXT::Register(std::declval<DBConfig &>(), std::declval<shared_ptr<EXT>>()), bool()) {
	auto &config = DBConfig::GetConfig(db);
	EXT::Register(config, make_shared_ptr<DecideDialectExtension>());
	return true;
}

template <class EXT = DialectExtension>
bool RegisterDialectImpl(DatabaseInstance &, long) {
	return false;
}

template <class CB = ExtensionCallbackManager>
auto ParseTemplateWithPegImpl(ClientContext &context, const string &template_sql, int)
    -> decltype(CB::Get(context).GetDialectExtension("decide")->GetCompiledGrammar(context),
                unique_ptr<SelectStatement>()) {
	auto dialect = CB::Get(context).GetDialectExtension("decide");
	if (!dialect) {
		return nullptr;
	}
	auto grammar = dialect->GetCompiledGrammar(context);
	if (!grammar) {
		return nullptr;
	}
	ParserOptions options = ParserOptions::Builtin();
	options.compiled_grammar = std::move(grammar);
	options.context = context;
	Parser parser(options);
	parser.ParseQuery(template_sql);
	if (parser.statements.size() != 1 || parser.statements[0]->type != StatementType::SELECT_STATEMENT) {
		throw InvalidInputException("DECIDE template must be a single SELECT statement");
	}
	return unique_ptr_cast<SQLStatement, SelectStatement>(std::move(parser.statements[0]));
}

template <class CB = ExtensionCallbackManager>
unique_ptr<SelectStatement> ParseTemplateWithPegImpl(ClientContext &, const string &, long) {
	return nullptr;
}

#endif // ANOFOX_HAS_PEG_DIALECT_HEADERS

// --- Token Desugarer (DuckDB 1.5.6 fallback & parity-tested on 2.0+) ----------------------------

struct SqlToken {
	enum class Kind { WORD, STRING, QUOTED_IDENT, COMMENT, PUNCT, SPACE };
	Kind kind;
	string text;
	string upper;
};

vector<SqlToken> TokenizeSql(const string &sql) {
	vector<SqlToken> tokens;
	idx_t i = 0;
	const idx_t n = sql.size();
	while (i < n) {
		char c = sql[i];
		if (std::isspace(static_cast<unsigned char>(c))) {
			idx_t start = i;
			while (i < n && std::isspace(static_cast<unsigned char>(sql[i]))) {
				i++;
			}
			tokens.push_back({SqlToken::Kind::SPACE, sql.substr(start, i - start), ""});
		} else if (c == '-' && i + 1 < n && sql[i + 1] == '-') {
			idx_t start = i;
			while (i < n && sql[i] != '\n') {
				i++;
			}
			tokens.push_back({SqlToken::Kind::COMMENT, sql.substr(start, i - start), ""});
		} else if (c == '/' && i + 1 < n && sql[i + 1] == '*') {
			idx_t start = i;
			i += 2;
			while (i + 1 < n && !(sql[i] == '*' && sql[i + 1] == '/')) {
				i++;
			}
			if (i + 1 < n) {
				i += 2;
			}
			tokens.push_back({SqlToken::Kind::COMMENT, sql.substr(start, i - start), ""});
		} else if (c == '\'' || c == '"') {
			char q = c;
			idx_t start = i++;
			while (i < n) {
				if (sql[i] == q) {
					if (i + 1 < n && sql[i + 1] == q) {
						i += 2;
						continue;
					}
					i++;
					break;
				}
				i++;
			}
			auto txt = sql.substr(start, i - start);
			tokens.push_back({q == '\'' ? SqlToken::Kind::STRING : SqlToken::Kind::QUOTED_IDENT, txt, ""});
		} else if (IsIdentStart(c)) {
			idx_t start = i++;
			while (i < n && IsIdentChar(sql[i])) {
				i++;
			}
			auto txt = sql.substr(start, i - start);
			tokens.push_back({SqlToken::Kind::WORD, txt, StringUtil::Upper(txt)});
		} else {
			tokens.push_back({SqlToken::Kind::PUNCT, sql.substr(i, 1), sql.substr(i, 1)});
			i++;
		}
	}
	return tokens;
}

idx_t NextSig(const vector<SqlToken> &toks, idx_t i) {
	while (i < toks.size() && (toks[i].kind == SqlToken::Kind::SPACE || toks[i].kind == SqlToken::Kind::COMMENT)) {
		i++;
	}
	return i;
}

idx_t FindMatchingBracket(const vector<SqlToken> &toks, idx_t open_idx, const string &open_ch, const string &close_ch) {
	int depth = 0;
	for (idx_t i = open_idx; i < toks.size(); i++) {
		if (toks[i].kind == SqlToken::Kind::PUNCT) {
			if (toks[i].text == open_ch) {
				depth++;
			} else if (toks[i].text == close_ch) {
				depth--;
				if (depth == 0) {
					return i;
				}
			}
		}
	}
	throw ParserException("Unbalanced '%s' in DECIDE template", open_ch);
}

bool IsClauseBoundaryWord(const string &upper) {
	return upper == "GROUP" || upper == "HAVING" || upper == "QUALIFY" || upper == "WINDOW" || upper == "ORDER" ||
	       upper == "LIMIT" || upper == "OFFSET" || upper == "FETCH" || upper == "UNION" || upper == "INTERSECT" ||
	       upper == "EXCEPT";
}

string JoinTokensRange(const vector<SqlToken> &toks, idx_t start, idx_t end) {
	string out;
	for (idx_t i = start; i < end && i < toks.size(); i++) {
		out += toks[i].text;
	}
	return out;
}

// Forward declaration for recursive desugaring inside subqueries / parens
string DesugarTokens(const vector<SqlToken> &toks);

vector<string> SplitTopLevelComma(const vector<SqlToken> &toks, idx_t start, idx_t end) {
	vector<string> parts;
	int paren = 0;
	int bracket = 0;
	idx_t cur = start;
	for (idx_t i = start; i < end; i++) {
		if (toks[i].kind == SqlToken::Kind::PUNCT) {
			if (toks[i].text == "(") {
				paren++;
			} else if (toks[i].text == ")") {
				paren--;
			} else if (toks[i].text == "[") {
				bracket++;
			} else if (toks[i].text == "]") {
				bracket--;
			} else if (toks[i].text == "," && paren == 0 && bracket == 0) {
				auto s = JoinTokensRange(toks, cur, i);
				StringUtil::Trim(s);
				parts.push_back(std::move(s));
				cur = i + 1;
			}
		}
	}
	auto tail = JoinTokensRange(toks, cur, end);
	StringUtil::Trim(tail);
	if (!tail.empty()) {
		parts.push_back(std::move(tail));
	}
	return parts;
}

bool IsJoinModifierWord(const string &u) {
	return u == "LEFT" || u == "RIGHT" || u == "FULL" || u == "INNER" || u == "OUTER" || u == "SEMI" || u == "ANTI" ||
	       u == "ASOF" || u == "NATURAL" || u == "CROSS" || u == "POSITIONAL";
}

bool IsOrderDirectionToken(const string &s) {
	const auto u = StringUtil::Upper(s);
	return u == "ASC" || u == "DESC" || u == "ASCENDING" || u == "DESCENDING";
}

string DesugarTokens(const vector<SqlToken> &toks) {
	string out;
	const idx_t n = toks.size();
	idx_t i = 0;
	bool in_from_table_pos = false;
	bool in_order_by = false;
	int order_paren_depth = 0;
	idx_t order_expr_start_out = 0;

	while (i < n) {
		if (toks[i].kind == SqlToken::Kind::SPACE || toks[i].kind == SqlToken::Kind::COMMENT) {
			out += toks[i].text;
			i++;
			continue;
		}

		// 0. Inline DECIDE expressions & DECIDE SQL (...) for 1.5.6 token-desugarer parity
		if (toks[i].kind == SqlToken::Kind::WORD && toks[i].upper == "DECIDE") {
			idx_t k1 = NextSig(toks, i + 1);
			if (k1 < n && toks[k1].kind == SqlToken::Kind::WORD && toks[k1].upper == "SQL") {
				idx_t k2 = NextSig(toks, k1 + 1);
				if (k2 < n && toks[k2].kind == SqlToken::Kind::PUNCT && toks[k2].text == "(") {
					idx_t rp = FindMatchingBracket(toks, k2, "(", ")");
					vector<SqlToken> sub_toks(toks.begin() + static_cast<std::ptrdiff_t>(k2 + 1),
					                          toks.begin() + static_cast<std::ptrdiff_t>(rp));
					auto inner_sql = DesugarTokens(sub_toks);
					StringUtil::Trim(inner_sql);
					out += "SELECT * FROM anofox_decide_compile_sql(" + EscapeSqlStringLiteral(inner_sql) + ")";
					i = rp + 1;
					continue;
				}
			}
			bool is_stmt_start = true;
			for (idx_t p = 0; p < i; p++) {
				if (toks[p].kind != SqlToken::Kind::SPACE && toks[p].kind != SqlToken::Kind::COMMENT) {
					is_stmt_start = false;
					break;
				}
			}
			bool is_choice_or_score = k1 < n && toks[k1].kind == SqlToken::Kind::WORD &&
			                          (toks[k1].upper == "CHOICE" || toks[k1].upper == "SCORE");
			bool is_inline_binary = !is_stmt_start && k1 < n && toks[k1].kind == SqlToken::Kind::STRING;
			if (is_choice_or_score || is_inline_binary) {
				string kind = "binary";
				idx_t prompt_idx = k1;
				if (is_choice_or_score) {
					kind = StringUtil::Lower(toks[k1].text);
					prompt_idx = NextSig(toks, k1 + 1);
				}
				if (prompt_idx < n && toks[prompt_idx].kind == SqlToken::Kind::STRING) {
					string prompt_lit = toks[prompt_idx].text;
					idx_t cur = NextSig(toks, prompt_idx + 1);
					string on_sql = "NULL";
					if (cur < n && toks[cur].kind == SqlToken::Kind::WORD && toks[cur].upper == "ON") {
						idx_t on_start = NextSig(toks, cur + 1);
						if (on_start < n) {
							if (toks[on_start].kind == SqlToken::Kind::PUNCT && toks[on_start].text == "(") {
								idx_t rp = FindMatchingBracket(toks, on_start, "(", ")");
								vector<SqlToken> sub(toks.begin() + static_cast<std::ptrdiff_t>(on_start),
								                     toks.begin() + static_cast<std::ptrdiff_t>(rp + 1));
								on_sql = DesugarTokens(sub);
								cur = NextSig(toks, rp + 1);
							} else {
								idx_t on_end = on_start + 1;
								while (on_end < n) {
									if (toks[on_end].kind == SqlToken::Kind::PUNCT && toks[on_end].text == ".") {
										idx_t next_part = NextSig(toks, on_end + 1);
										if (next_part < n) {
											on_end = next_part + 1;
											continue;
										}
									}
									if (toks[on_end].kind == SqlToken::Kind::PUNCT && toks[on_end].text == "(") {
										idx_t rp = FindMatchingBracket(toks, on_end, "(", ")");
										on_end = rp + 1;
										continue;
									}
									break;
								}
								vector<SqlToken> sub(toks.begin() + static_cast<std::ptrdiff_t>(on_start),
								                     toks.begin() + static_cast<std::ptrdiff_t>(on_end));
								on_sql = DesugarTokens(sub);
								StringUtil::Trim(on_sql);
								cur = NextSig(toks, on_end);
							}
						}
					}
					string opts_sql = "NULL";
					if (is_choice_or_score && cur < n && toks[cur].kind == SqlToken::Kind::PUNCT &&
					    toks[cur].text == "[") {
						idx_t rb = FindMatchingBracket(toks, cur, "[", "]");
						vector<SqlToken> inner(toks.begin() + static_cast<std::ptrdiff_t>(cur + 1),
						                       toks.begin() + static_cast<std::ptrdiff_t>(rb));
						string inner_s = DesugarTokens(inner);
						StringUtil::Trim(inner_s);
						opts_sql = "list_value(" + inner_s + ")";
						cur = NextSig(toks, rb + 1);
					}
					string with_args_sql;
					if (cur < n && toks[cur].kind == SqlToken::Kind::WORD && toks[cur].upper == "WITH") {
						idx_t lp = NextSig(toks, cur + 1);
						if (lp < n && toks[lp].kind == SqlToken::Kind::PUNCT && toks[lp].text == "(") {
							idx_t rp = FindMatchingBracket(toks, lp, "(", ")");
							vector<SqlToken> w_toks(toks.begin() + static_cast<std::ptrdiff_t>(lp + 1),
							                        toks.begin() + static_cast<std::ptrdiff_t>(rp));
							int paren_d = 0;
							int bracket_d = 0;
							for (idx_t wi = 0; wi < w_toks.size(); wi++) {
								if (w_toks[wi].kind == SqlToken::Kind::PUNCT) {
									if (w_toks[wi].text == "(") {
										paren_d++;
									} else if (w_toks[wi].text == ")" && paren_d > 0) {
										paren_d--;
									} else if (w_toks[wi].text == "[") {
										bracket_d++;
									} else if (w_toks[wi].text == "]" && bracket_d > 0) {
										bracket_d--;
									} else if (paren_d == 0 && bracket_d == 0 && w_toks[wi].text == "=") {
										bool prev_op = (wi > 0 && w_toks[wi - 1].kind == SqlToken::Kind::PUNCT &&
										                (w_toks[wi - 1].text == ":" || w_toks[wi - 1].text == "<" ||
										                 w_toks[wi - 1].text == ">" || w_toks[wi - 1].text == "!" ||
										                 w_toks[wi - 1].text == "="));
										bool next_eq = (wi + 1 < w_toks.size() && w_toks[wi + 1].kind == SqlToken::Kind::PUNCT &&
										                w_toks[wi + 1].text == "=");
										if (!prev_op && !next_eq) {
											w_toks[wi].text = ":=";
										}
									}
								}
							}
							string w_str = DesugarTokens(w_toks);
							StringUtil::Trim(w_str);
							if (!w_str.empty()) {
								with_args_sql = ", " + w_str;
							}
							cur = NextSig(toks, rp + 1);
						}
					}
					out += string(SENTINEL_INLINE_DECIDE) + "(" + EscapeSqlStringLiteral(kind) + ", " + prompt_lit +
					       ", " + on_sql + ", " + opts_sql + with_args_sql + ")";
					i = cur;
					continue;
				}
			}
		}

		// Track parentheses while in ORDER BY so coalesce(a, b) and subqueries work cleanly
		if (in_order_by && toks[i].kind == SqlToken::Kind::PUNCT) {
			if (toks[i].text == "(") {
				order_paren_depth++;
				out += "(";
				i++;
				continue;
			}
			if (toks[i].text == ")") {
				if (order_paren_depth == 0) {
					in_order_by = false;
				} else {
					order_paren_depth--;
					out += ")";
					i++;
					continue;
				}
			}
			if (toks[i].text == "," && order_paren_depth == 0) {
				out += ",";
				i++;
				while (i < n && toks[i].kind == SqlToken::Kind::SPACE) {
					out += toks[i++].text;
				}
				order_expr_start_out = out.size();
				continue;
			}
			if (toks[i].text == ";") {
				in_order_by = false;
			}
		}

		// Track ORDER BY expression start for `?dir[DESC, ASC]`
		if (toks[i].kind == SqlToken::Kind::WORD && toks[i].upper == "ORDER") {
			idx_t j = NextSig(toks, i + 1);
			if (j < n && toks[j].kind == SqlToken::Kind::WORD && toks[j].upper == "BY") {
				in_order_by = true;
				order_paren_depth = 0;
				in_from_table_pos = false;
				out += JoinTokensRange(toks, i, j + 1);
				i = j + 1;
				while (i < n && toks[i].kind == SqlToken::Kind::SPACE) {
					out += toks[i++].text;
				}
				order_expr_start_out = out.size();
				continue;
			}
		}
		if (in_order_by && order_paren_depth == 0 && toks[i].kind == SqlToken::Kind::WORD &&
		    (toks[i].upper == "LIMIT" || toks[i].upper == "OFFSET" || toks[i].upper == "FETCH" ||
		     toks[i].upper == "UNION" || toks[i].upper == "INTERSECT" || toks[i].upper == "EXCEPT")) {
			in_order_by = false;
		}

		// Track FROM / JOIN ?tbl[...] context
		if (toks[i].kind == SqlToken::Kind::WORD && toks[i].upper == "FROM") {
			in_from_table_pos = true;
			out += toks[i].text;
			i++;
			continue;
		}
		if (toks[i].kind == SqlToken::Kind::WORD && toks[i].upper == "JOIN") {
			idx_t q = i + 1;
			if (!(q < n && toks[q].kind == SqlToken::Kind::PUNCT && toks[q].text == "?")) {
				in_from_table_pos = true;
				out += toks[i].text;
				i++;
				continue;
			}
		}
		if (in_from_table_pos && toks[i].kind == SqlToken::Kind::WORD &&
		    (toks[i].upper == "ON" || toks[i].upper == "USING" || toks[i].upper == "WHERE" ||
		     toks[i].upper == "SELECT" || IsClauseBoundaryWord(toks[i].upper))) {
			in_from_table_pos = false;
		}
		if (in_from_table_pos && toks[i].kind == SqlToken::Kind::PUNCT &&
		    (toks[i].text == ")" || toks[i].text == ";")) {
			in_from_table_pos = false;
		}

		// 1. Optional JOIN: JOIN? ...
		if (toks[i].kind == SqlToken::Kind::WORD && toks[i].upper == "JOIN") {
			idx_t q = i + 1;
			if (q < n && toks[q].kind == SqlToken::Kind::PUNCT && toks[q].text == "?") {
				in_from_table_pos = false;
				out += toks[i].text; // "JOIN"
				i = q + 1;
				// Scan until USING (...) or ON <expr>
				while (i < n) {
					if (toks[i].kind == SqlToken::Kind::WORD && toks[i].upper == "USING") {
						idx_t lp = NextSig(toks, i + 1);
						if (lp < n && toks[lp].text == "(") {
							idx_t rp = FindMatchingBracket(toks, lp, "(", ")");
							auto cols = SplitTopLevelComma(toks, lp + 1, rp);
							out += "ON " + string(SENTINEL_OPT_JOIN_USING) + "(";
							for (idx_t c = 0; c < cols.size(); c++) {
								if (c > 0) {
									out += ", ";
								}
								out += EscapeSqlStringLiteral(cols[c]);
							}
							out += ")";
							i = rp + 1;
							break;
						}
					} else if (toks[i].kind == SqlToken::Kind::WORD && toks[i].upper == "ON") {
						out += "ON " + string(SENTINEL_OPT_JOIN) + "(";
						idx_t cond_start = i + 1;
						idx_t cond_end = cond_start;
						int paren = 0;
						while (cond_end < n) {
							if (toks[cond_end].kind == SqlToken::Kind::PUNCT) {
								if (toks[cond_end].text == "(") {
									paren++;
								} else if (toks[cond_end].text == ")") {
									if (paren == 0) {
										break;
									}
									paren--;
								} else if (toks[cond_end].text == ";" && paren == 0) {
									break;
								}
							} else if (toks[cond_end].kind == SqlToken::Kind::WORD && paren == 0) {
								const auto &u = toks[cond_end].upper;
								if (u == "JOIN" || IsJoinModifierWord(u) || u == "WHERE" || u == "SELECT" ||
								    IsClauseBoundaryWord(u)) {
									break;
								}
							}
							cond_end++;
						}
						vector<SqlToken> sub(toks.begin() + static_cast<std::ptrdiff_t>(cond_start),
						                     toks.begin() + static_cast<std::ptrdiff_t>(cond_end));
						auto cond_sql = DesugarTokens(sub);
						StringUtil::Trim(cond_sql);
						out += cond_sql + ") ";
						i = cond_end;
						break;
					}
					out += toks[i].text;
					i++;
				}
				continue;
			}
		}

		// 2. WHERE? <expr> and AND? <expr>
		if (toks[i].kind == SqlToken::Kind::WORD && (toks[i].upper == "WHERE" || toks[i].upper == "AND")) {
			idx_t q = i + 1;
			if (q < n && toks[q].kind == SqlToken::Kind::PUNCT && toks[q].text == "?") {
				const bool is_where = (toks[i].upper == "WHERE");
				out += toks[i].text + " ";
				i = q + 1;
				while (i < n && toks[i].kind == SqlToken::Kind::SPACE) {
					i++;
				}
				idx_t expr_end = i;
				int paren = 0;
				while (expr_end < n) {
					if (toks[expr_end].kind == SqlToken::Kind::PUNCT) {
						if (toks[expr_end].text == "(") {
							paren++;
						} else if (toks[expr_end].text == ")") {
							if (paren == 0) {
								break;
							}
							paren--;
						} else if (toks[expr_end].text == ";" && paren == 0) {
							break;
						}
					} else if (toks[expr_end].kind == SqlToken::Kind::WORD && paren == 0) {
						if (IsClauseBoundaryWord(toks[expr_end].upper)) {
							break;
						}
						if (toks[expr_end].upper == "AND") {
							idx_t nq = expr_end + 1;
							if (nq < n && toks[nq].kind == SqlToken::Kind::PUNCT && toks[nq].text == "?") {
								break;
							}
						}
					}
					expr_end++;
				}
				vector<SqlToken> sub(toks.begin() + static_cast<std::ptrdiff_t>(i),
				                     toks.begin() + static_cast<std::ptrdiff_t>(expr_end));
				auto expr_sql = DesugarTokens(sub);
				StringUtil::Trim(expr_sql);
				out += string(is_where ? SENTINEL_OPT_WHERE : SENTINEL_OPT_AND) + "(" + expr_sql + ") ";
				i = expr_end;
				continue;
			}
		}

		// 3. LIMIT? <expr>
		if (toks[i].kind == SqlToken::Kind::WORD && toks[i].upper == "LIMIT") {
			idx_t q = i + 1;
			if (q < n && toks[q].kind == SqlToken::Kind::PUNCT && toks[q].text == "?") {
				out += toks[i].text + " ";
				i = q + 1;
				while (i < n && toks[i].kind == SqlToken::Kind::SPACE) {
					i++;
				}
				idx_t expr_end = i;
				int paren = 0;
				while (expr_end < n) {
					if (toks[expr_end].kind == SqlToken::Kind::PUNCT) {
						if (toks[expr_end].text == "(") {
							paren++;
						} else if (toks[expr_end].text == ")") {
							if (paren == 0) {
								break;
							}
							paren--;
						} else if (toks[expr_end].text == ";" && paren == 0) {
							break;
						}
					} else if (toks[expr_end].kind == SqlToken::Kind::WORD && paren == 0 &&
					           (toks[expr_end].upper == "OFFSET" || toks[expr_end].upper == "UNION" ||
					            toks[expr_end].upper == "INTERSECT" || toks[expr_end].upper == "EXCEPT")) {
						break;
					}
					expr_end++;
				}
				vector<SqlToken> sub(toks.begin() + static_cast<std::ptrdiff_t>(i),
				                     toks.begin() + static_cast<std::ptrdiff_t>(expr_end));
				auto expr_sql = DesugarTokens(sub);
				StringUtil::Trim(expr_sql);
				out += string(SENTINEL_OPT_LIMIT) + "(" + expr_sql + ")";
				i = expr_end;
				continue;
			}
		}

		// 4. '?' slots: ?name[...](...), ?name[...], ?name(...), ?name:TYPE, or plain '?'
		if (toks[i].kind == SqlToken::Kind::PUNCT && toks[i].text == "?") {
			idx_t cur = i + 1;
			string slot_name;
			if (cur < n && toks[cur].kind == SqlToken::Kind::WORD) {
				slot_name = toks[cur].text;
				cur++;
			}
			// Must be immediately followed (ignoring space? no, directly `[` `(` `:`)
			if (cur < n && toks[cur].kind == SqlToken::Kind::PUNCT && toks[cur].text == "[") {
				idx_t rb = FindMatchingBracket(toks, cur, "[", "]");
				auto items = SplitTopLevelComma(toks, cur + 1, rb);
				idx_t after_rb = NextSig(toks, rb + 1);
				if (!in_from_table_pos && items.size() == 1 && items[0] == "*") {
					out += string(SENTINEL_SLOT_WILDCARD) + "(" + EscapeSqlStringLiteral(slot_name) + ")";
					i = rb + 1;
					continue;
				}
				if (in_order_by && order_paren_depth == 0) {
					string order_expr = out.substr(order_expr_start_out);
					StringUtil::Trim(order_expr);
					bool all_dirs = !items.empty();
					for (const auto &d : items) {
						if (!IsOrderDirectionToken(d)) {
							all_dirs = false;
							break;
						}
					}
					if (!order_expr.empty() && all_dirs) {
						out.resize(order_expr_start_out);
						vector<string> norm_dirs;
						for (auto &d : items) {
							auto du = StringUtil::Upper(d);
							norm_dirs.push_back((du == "DESC" || du == "DESCENDING") ? "DESC" : "ASC");
						}
						out += string(SENTINEL_SLOT_ORDER) + "(" + EscapeSqlStringLiteral(slot_name) + ", " +
						       EscapeSqlStringLiteral(JoinOptionsComma(norm_dirs)) + ", " + order_expr + ")";
						i = rb + 1;
						continue;
					}
				}
				if (in_from_table_pos) {
					out += string(SENTINEL_SLOT_TABLE) + "(" + EscapeSqlStringLiteral(slot_name);
					for (const auto &tbl : items) {
						out += ", " + EscapeSqlStringLiteral(tbl);
					}
					out += ")";
					in_from_table_pos = false;
					i = rb + 1;
					continue;
				}
				if (after_rb < n && toks[after_rb].kind == SqlToken::Kind::PUNCT && toks[after_rb].text == "(") {
					idx_t rp = FindMatchingBracket(toks, after_rb, "(", ")");
					vector<SqlToken> arg_toks(toks.begin() + static_cast<std::ptrdiff_t>(after_rb + 1),
					                          toks.begin() + static_cast<std::ptrdiff_t>(rp));
					auto args_sql = DesugarTokens(arg_toks);
					StringUtil::Trim(args_sql);
					out += string(SENTINEL_SLOT_CALL) + "(" + EscapeSqlStringLiteral(slot_name) + ", " +
					       EscapeSqlStringLiteral(JoinOptionsComma(items));
					if (!args_sql.empty()) {
						out += ", " + args_sql;
					}
					out += ")";
					i = rp + 1;
					continue;
				}
				// Choice expression ?name[a, b, NONE]
				out += string(SENTINEL_SLOT_EXPR) + "(" + EscapeSqlStringLiteral(slot_name);
				for (const auto &it : items) {
					out += ", " + it;
				}
				out += ")";
				i = rb + 1;
				continue;
			}
			if (cur < n && toks[cur].kind == SqlToken::Kind::PUNCT && toks[cur].text == "(") {
				idx_t rp = FindMatchingBracket(toks, cur, "(", ")");
				vector<SqlToken> sub_toks(toks.begin() + static_cast<std::ptrdiff_t>(cur + 1),
				                          toks.begin() + static_cast<std::ptrdiff_t>(rp));
				auto sub_sql = DesugarTokens(sub_toks);
				StringUtil::Trim(sub_sql);
				out += string(SENTINEL_SLOT_SUBQUERY) + "(" + EscapeSqlStringLiteral(slot_name) + ", (" + sub_sql +
				       "))";
				i = rp + 1;
				continue;
			}
			if (cur < n && toks[cur].kind == SqlToken::Kind::PUNCT && toks[cur].text == ":") {
				idx_t t_idx = cur + 1;
				if (t_idx < n && toks[t_idx].kind == SqlToken::Kind::WORD) {
					out += string(SENTINEL_SLOT_TYPED) + "(" + EscapeSqlStringLiteral(slot_name) + ", " +
					       EscapeSqlStringLiteral(toks[t_idx].upper) + ")";
					i = t_idx + 1;
					continue;
				}
			}
			// Plain '?' prepared parameter: leave untouched!
			out += "?";
			i++;
			continue;
		}

		out += toks[i].text;
		i++;
	}
	return out;
}

} // namespace

void RegisterDecidePegDialect(DatabaseInstance &db) {
#if ANOFOX_HAS_PEG_DIALECT_HEADERS
	try {
		(void)RegisterDialectImpl(db, 0);
	} catch (InvalidInputException &ex) {
		if (string(ex.what()).find("already registered") == string::npos) {
			throw;
		}
	}
#else
	(void)db;
#endif
}

void RegisterDecidePegDialect(ExtensionLoader &loader) {
	RegisterDecidePegDialect(loader.GetDatabaseInstance());
}

bool HasDecidePegDialectSupport() {
#if ANOFOX_HAS_PEG_DIALECT_HEADERS
	return true;
#else
	return false;
#endif
}

string DesugarDecideTemplateToSql(const string &template_sql) {
	auto toks = TokenizeSql(template_sql);
	return DesugarTokens(toks);
}

DecideParsedTemplate ParseDecideTemplateViaDesugarer(ClientContext &context, const string &template_sql) {
	DecideParsedTemplate result;
	result.used_peg_dialect = false;
	const string desugared_sql = DesugarDecideTemplateToSql(template_sql);
	auto stmts = duckdb_compat::ParseStatements(context, desugared_sql);
	if (stmts.size() != 1 || stmts[0]->type != StatementType::SELECT_STATEMENT) {
		throw InvalidInputException("DECIDE template must be a single SELECT statement");
	}
	result.statement = unique_ptr_cast<SQLStatement, SelectStatement>(std::move(stmts[0]));
	result.slots = ExtractDecideTemplateSlots(*result.statement);
	return result;
}

DecideParsedTemplate ParseDecideTemplate(ClientContext &context, const string &template_sql) {
#if ANOFOX_HAS_PEG_DIALECT_HEADERS
	auto stmt = ParseTemplateWithPegImpl(context, template_sql, 0);
	if (stmt) {
		DecideParsedTemplate result;
		result.used_peg_dialect = true;
		result.slots = ExtractDecideTemplateSlots(*stmt);
		result.statement = std::move(stmt);
		return result;
	}
#endif
	return ParseDecideTemplateViaDesugarer(context, template_sql);
}

vector<DecideTemplateSlot> ExtractDecideTemplateSlots(const SelectStatement &statement) {
	vector<DecideTemplateSlot> slots;
	if (statement.node) {
		CollectSlotsFromQueryNode(*statement.node, slots);
	}
	return slots;
}

} // namespace anofox
} // namespace duckdb
