#include "decide_inline_compile.hpp"
#include "decide_ast_compat.hpp"
#include "decide_check.hpp"
#include "decide_join.hpp"

#include "decide_peg_dialect.hpp"
#include "decide_provider.hpp"
#include "decide_remote.hpp"
#include "decide_source.hpp"
#include "decide_sql_catalog.hpp"
#include "decide_sql_literals.hpp"
#include "decide_stats.hpp"
#include "decide_trim.hpp"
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
#include <cstring>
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

inline unique_ptr<ParsedExpression> MakeStringConstExpr(const string &s) {
	return duckdb_compat::ParsedConstant(Value(s));
}

//! Keeps the alias the expression already has when there is none to carry over.
void CarryExprAlias(ParsedExpression &e, const string &alias) {
	if (!alias.empty()) {
		SetExprAlias(e, alias);
	}
}

string ExtractConstStringOrEmpty(const ParsedExpression *expr) {
	if (!expr || expr->GetExpressionType() != ExpressionType::VALUE_CONSTANT) {
		return string();
	}
	auto v = GetConstValue(expr->Cast<ConstantExpression>());
	return v.IsNull() ? string() : v.ToString();
}

bool IsNullConstant(const ParsedExpression *expr) {
	if (!expr || expr->GetExpressionType() != ExpressionType::VALUE_CONSTANT) {
		return false;
	}
	return GetConstValue(expr->Cast<ConstantExpression>()).IsNull();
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
	DecideTrim(out);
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
		return make_uniq<ColumnRefExpression>(duckdb_compat::IdentifierType(col_name));
	}
	return make_uniq<ColumnRefExpression>(duckdb_compat::IdentifierType(col_name),
	                                      duckdb_compat::IdentifierType(qualifier));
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

//! Half-open byte range of a prompt.
struct PromptSpan {
	size_t start = 0;
	size_t end = 0;
};

struct StructuredCandidate {
	string col_key; // qualifier.column
	string sql_expr;
	string human_desc;
	//! The prompt literal (number, date span, string value) the predicate is about. Each goes to one column only.
	string literal_key;
	//! What the predicate accounts for in the prompt.
	vector<PromptSpan> spans;
	//! The predicate names one value or range of the column, so two of them on one column are alternatives (OR).
	bool is_alternative = false;
	//! "under 100 or over 500": the literal before this one is joined to it by "or".
	bool or_previous = false;
	idx_t col_idx = 0;
};

struct SelectNodeContext {
	idx_t node_id = 0;
	vector<FromRelationBinding> bindings;
	vector<ColumnCandidate> columns;
};

bool ContainsInlineSentinelInNode(const QueryNode *node);

bool ContainsInlineSentinelInExpr(const ParsedExpression *expr) {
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
		auto &sub_expr = const_cast<SubqueryExpression &>(expr->Cast<SubqueryExpression>());
		auto *sub_stmt = GetSubqueryStmtMut(sub_expr);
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
		ForEachSetOpChild(setop, [&](const QueryNode *ch) {
			if (!found && ContainsInlineSentinelInNode(ch)) {
				found = true;
			}
		});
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
	for (const auto &c : GetFnChildren(fn)) {
		arg_aliases.push_back(GetExprAlias(c));
	}
	auto children = TakeFnChildExprs(fn);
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
				auto list_children = TakeFnChildExprs(list_fn);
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
			alias = GetExprAlias(*val_expr);
		}
		const auto key = StringUtil::Lower(alias);
		if (key == "model" && val_expr) {
			out.model_override = ExtractConstStringOrEmpty(val_expr.get());
		} else if (key == "local_only" && val_expr && val_expr->GetExpressionType() == ExpressionType::VALUE_CONSTANT) {
			auto v = GetConstValue(val_expr->Cast<ConstantExpression>());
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
		if (StringUtil::CIEquals(GetFnName(fn), SENTINEL_INLINE_DECIDE)) {
			HolePosition pos = HolePosition::SCORING_EXPR;
			if (in_predicate_root && !in_comparison_or_func) {
				pos = HolePosition::STANDALONE_PREDICATE;
			} else if (!in_predicate_root && !in_comparison_or_func) {
				pos = HolePosition::PROJECTION_OR_GROUP_INTENT;
			}
			InlineDecideHole hole;
			idx_t hid = holes.size();
			ExtractInlineHoleFromFunction(fn, hid, node_id, pos, hole);
			const string alias = GetExprAlias(*expr);
			holes.push_back(std::move(hole));
			auto placeholder = make_uniq<FunctionExpression>(
			    duckdb_compat::IdentifierType(HOLE_PLACEHOLDER_PREFIX + std::to_string(hid)),
			    vector<unique_ptr<ParsedExpression>> {});
			CarryExprAlias(*placeholder, alias);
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
		const auto written = GetBaseTableParts(bt);
		const string &tbl_name = written.name;
		const string tbl_alias = GetTableAlias(bt);
		// Check CTEs first
		auto cte_it = cte_rels.find(StringUtil::Lower(tbl_name));
		if (cte_it != cte_rels.end() && written.schema.empty() && written.catalog.empty()) {
			FromRelationBinding b;
			b.qualifier = tbl_alias.empty() ? tbl_name : tbl_alias;
			b.relation = cte_it->second;
			bindings.push_back(std::move(b));
			if (seen_tables.insert(StringUtil::Lower(tbl_name)).second) {
				referenced_tables.push_back(tbl_name);
			}
			return;
		}

		// The relation the compiled SQL is going to read, resolved the way the binder does it.
		DecideSqlRelation rel;
		if (!LookupDecideCatalogRelation(context, written.catalog, written.schema, written.name, rel)) {
			throw InvalidInputException("decide_compile_sql: table or view '%s' not found in catalog",
			                            bt.ToString());
		}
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
		const string sub_alias = GetTableAlias(sr);
		DecideSqlRelation sub_rel;
		sub_rel.name = sub_alias.empty() ? "subquery" : sub_alias;
		sub_rel.display_name = sub_rel.name;
		sub_rel.qualified_sql = QuoteIdentIfNeeded(sub_rel.name);
		sub_rel.is_view = true;
		if (sr.subquery && sr.subquery->node && sr.subquery->node->type == QueryNodeType::SELECT_NODE) {
			const auto &sub_sn = sr.subquery->node->Cast<SelectNode>();
			for (const auto &expr : sub_sn.select_list) {
				DecideSqlColumn col;
				const string ealias = GetExprAlias(*expr);
				col.name = ealias.empty() ? IdToStr(expr->GetName()) : ealias;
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

//! A word (letters, digits, '_', apostrophes, any non-ASCII letter), a comparison symbol or another character.
struct PromptToken {
	string lower;
	PromptSpan span;
	bool is_word = false;
};

vector<PromptToken> TokenizePrompt(const string &prompt) {
	vector<PromptToken> out;
	static const char *const kCurrency[] = {"$", "\xE2\x82\xAC", "\xC2\xA3", "\xC2\xA5"}; // $ € £ ¥
	size_t i = 0;
	while (i < prompt.size()) {
		const unsigned char c = static_cast<unsigned char>(prompt[i]);
		if (std::isspace(c)) {
			i++;
			continue;
		}
		PromptToken tok;
		tok.span.start = i;
		for (const char *cur : kCurrency) {
			if (prompt.compare(i, strlen(cur), cur) == 0) {
				i += strlen(cur);
				break;
			}
		}
		if (i == tok.span.start) {
			auto is_word_char = [&](size_t k) {
				const unsigned char ch = static_cast<unsigned char>(prompt[k]);
				if (ch == 0xC2 || ch == 0xE2) {
					for (const char *cur : kCurrency) {
						if (prompt.compare(k, strlen(cur), cur) == 0) {
							return false;
						}
					}
				}
				return std::isalnum(ch) || ch == '_' || ch >= 0x80 ||
				       (ch == '\'' && k > tok.span.start && k + 1 < prompt.size() &&
				        std::isalnum(static_cast<unsigned char>(prompt[k + 1])));
			};
			if (is_word_char(i)) {
				tok.is_word = true;
				while (i < prompt.size() && is_word_char(i)) {
					i++;
				}
			} else {
				i++;
				if ((c == '<' || c == '>' || c == '!' || c == '=') && i < prompt.size() &&
				    (prompt[i] == '=' || (c == '<' && prompt[i] == '>'))) {
					i++;
				}
			}
		}
		tok.span.end = i;
		tok.lower = StringUtil::Lower(prompt.substr(tok.span.start, i - tok.span.start));
		out.push_back(std::move(tok));
	}
	return out;
}

bool IsPromptFillerWord(const string &w) {
	static const unordered_set<string> kFiller = {
	    "a",      "all",     "an",      "and",    "any",    "are",     "at",     "be",     "been",   "being", "but",
	    "by",     "did",     "do",      "does",   "each",   "entries", "entry",  "every",  "filter", "find",  "for",
	    "from",   "get",     "give",    "had",    "has",    "have",    "having", "in",     "is",     "item",  "items",
	    "its",    "it",      "list",    "me",     "of",     "on",      "only",   "or",     "order",  "orders", "record",
	    "records", "row",    "rows",    "show",   "than",   "that",    "the",    "their",  "them",   "these", "they",
	    "this",   "those",   "ticket",  "tickets", "account", "accounts", "to",  "was",    "were",   "where", "which",
	    "who",    "whose",   "with",    "within", "ones",   "there",
	    // aggregates say nothing about a single row
	    "total",  "sum",     "average", "avg",    "count",  "number"};
	return kFiller.count(w) > 0;
}

string NegateOperator(const string &op) {
	if (op == ">") {
		return "<=";
	}
	if (op == ">=") {
		return "<";
	}
	if (op == "<") {
		return ">=";
	}
	if (op == "<=") {
		return ">";
	}
	return "<>";
}

struct NumericComparison {
	string op = "=";
	//! The number with its comparison words and currency symbol.
	vector<PromptSpan> spans;
};

//! Reads the comparison from the whole words next to the number: "more than 500", "minimum of $500", "500 or less".
NumericComparison ParseNumericComparison(const vector<PromptToken> &toks, const DecideNumberCandidate &num) {
	NumericComparison res;
	res.spans.push_back({num.position, num.position + num.raw.size()});
	auto &span = res.spans[0];
	idx_t first = 0;
	while (first < toks.size() && toks[first].span.end <= num.position) {
		first++;
	}
	// The minus sign of a negative number is part of the literal.
	idx_t next = first;
	while (next < toks.size() && toks[next].span.start < span.end) {
		next++;
	}

	static const vector<pair<vector<string>, string>> kBefore = {
	    {{"more", "than"}, ">"},     {{"greater", "than"}, ">"}, {{"higher", "than"}, ">"}, {{"larger", "than"}, ">"},
	    {{"less", "than"}, "<"},     {{"fewer", "than"}, "<"},   {{"lower", "than"}, "<"},  {{"smaller", "than"}, "<"},
	    {{"at", "least"}, ">="},     {{"at", "most"}, "<="},     {{"over"}, ">"},           {{"above"}, ">"},
	    {{"exceed"}, ">"},           {{"exceeds"}, ">"},         {{"exceeding"}, ">"},      {{"exceeded"}, ">"},
	    {{"under"}, "<"},            {{"below"}, "<"},           {{"minimum"}, ">="},       {{"min"}, ">="},
	    {{"maximum"}, "<="},         {{"max"}, "<="},            {{">="}, ">="},            {{"<="}, "<="},
	    {{">"}, ">"},                {{"<"}, "<"},               {{"!="}, "<>"},            {{"<>"}, "<>"},
	    {{"equal", "to"}, "="},      {{"equals"}, "="},          {{"="}, "="},              {{"=="}, "="}};
	static const unordered_map<string, string> kOrEqual = {{"greater", ">="}, {"more", ">="},  {"higher", ">="},
	                                                       {"larger", ">="},  {"less", "<="},  {"fewer", "<="},
	                                                       {"lower", "<="},   {"smaller", "<="}};
	static const unordered_map<string, string> kLimitWords = {
	    {"minimum", ">="}, {"min", ">="}, {"maximum", "<="}, {"max", "<="}};
	static const unordered_set<string> kSkip = {"$",   "\xE2\x82\xAC", "\xC2\xA3", "\xC2\xA5", "eur",
	                                            "usd", "gbp",          "of",       "the",      "a",
	                                            "is"};
	static const unordered_set<string> kNegators = {"not", "no", "never", "doesn't", "don't", "isn't", "aren't"};
	idx_t before = first;
	while (before > 0 && kSkip.count(toks[before - 1].lower)) {
		before--;
	}
	auto word_before = [&](idx_t distance) {
		return before >= distance ? toks[before - distance].lower : string();
	};
	bool found = false;
	// "greater than or equal to 500"
	if (word_before(1) == "to" && word_before(2) == "equal" && word_before(3) == "or") {
		const idx_t word = word_before(4) == "than" ? 5 : 4;
		auto it = kOrEqual.find(word_before(word));
		if (it != kOrEqual.end()) {
			res.op = it->second;
			before -= word;
			found = true;
		}
	}
	for (const auto &entry : kBefore) {
		const auto &words = entry.first;
		if (found || before < words.size()) {
			continue;
		}
		const idx_t start = before - words.size();
		bool match = true;
		for (idx_t k = 0; k < words.size(); k++) {
			match = match && toks[start + k].lower == words[k];
		}
		if (match) {
			res.op = entry.second;
			before = start;
			found = true;
		}
	}
	// "minimum amount 500"
	if (!found && before >= 2 && toks[before - 1].is_word && !IsPromptFillerWord(toks[before - 1].lower)) {
		auto it = kLimitWords.find(toks[before - 2].lower);
		if (it != kLimitWords.end()) {
			res.op = it->second;
			res.spans.push_back(toks[before - 2].span);
			return res;
		}
	}
	if (before > 0 && kNegators.count(toks[before - 1].lower) && (found || toks[before - 1].lower != "no")) {
		res.op = NegateOperator(res.op);
		before--;
		found = true;
	}
	if (found) {
		span.start = toks[before].span.start;
		return res;
	}

	// "500 or more", "500 and above"
	while (next < toks.size() && kSkip.count(toks[next].lower)) {
		next++;
	}
	if (next + 1 < toks.size() && (toks[next].lower == "or" || toks[next].lower == "and")) {
		static const unordered_set<string> kMore = {"more", "above", "higher", "greater", "over", "up"};
		static const unordered_set<string> kLess = {"less", "below", "lower", "fewer", "under"};
		const string &word = toks[next + 1].lower;
		// "... or more than 900" belongs to the next number.
		const bool own = next + 2 >= toks.size() || (toks[next + 2].lower != "than" && !isdigit(toks[next + 2].lower[0]) &&
		                                            !kSkip.count(toks[next + 2].lower));
		if (own && (kMore.count(word) || kLess.count(word))) {
			res.op = kMore.count(word) ? ">=" : "<=";
			span.end = toks[next + 1].span.end;
		}
	}
	return res;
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
	if (op == "<>") {
		return "is not";
	}
	return "equals";
}

//! Every whole-word occurrence of `needle`.
vector<PromptSpan> FindTokenCaseInsensitive(const string &haystack_lower, const string &needle) {
	vector<PromptSpan> out;
	if (needle.empty()) {
		return out;
	}
	const string needle_lower = StringUtil::Lower(needle);
	auto pos = haystack_lower.find(needle_lower);
	while (pos != string::npos) {
		bool left_ok = (pos == 0) || !std::isalnum(static_cast<unsigned char>(haystack_lower[pos - 1]));
		size_t end = pos + needle_lower.size();
		bool right_ok = (end == haystack_lower.size()) || !std::isalnum(static_cast<unsigned char>(haystack_lower[end]));
		if (left_ok && right_ok) {
			out.push_back({pos, end});
		}
		pos = haystack_lower.find(needle_lower, pos + 1);
	}
	return out;
}

bool ContainsTokenCaseInsensitive(const string &haystack_lower, const string &needle) {
	return !FindTokenCaseInsensitive(haystack_lower, needle).empty();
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

//! A number of the prompt, or two that form a range ("between 100 and 500").
struct NumericCondition {
	string literal_key;
	string op; // empty for a range
	string value;
	string upper;
	vector<PromptSpan> spans;
	bool or_previous = false;
};

vector<NumericCondition> ParseNumericConditions(const string &prompt, const vector<DecideNumberCandidate> &numbers) {
	const auto toks = TokenizePrompt(prompt);
	auto words_between = [&](size_t from, size_t to) {
		vector<string> out;
		for (const auto &t : toks) {
			if (t.is_word && t.span.start >= from && t.span.end <= to) {
				out.push_back(t.lower);
			}
		}
		return out;
	};
	vector<NumericCondition> out;
	for (idx_t i = 0; i < numbers.size(); i++) {
		const auto &num = numbers[i];
		if (num.looks_like_limit) {
			continue;
		}
		NumericCondition cond;
		cond.literal_key = "num:" + std::to_string(num.position);
		cond.value = StripCommasFromNumericLiteral(num.raw);
		if (i + 1 < numbers.size()) {
			const auto &hi = numbers[i + 1];
			const auto lead = words_between(0, num.position);
			const auto gap = words_between(num.position + num.raw.size(), hi.position);
			if (!lead.empty() && gap.size() == 1 && num.value <= hi.value &&
			    ((lead.back() == "between" && gap[0] == "and") || (lead.back() == "from" && gap[0] == "to"))) {
				cond.upper = StripCommasFromNumericLiteral(hi.raw);
				cond.spans.push_back({num.position, hi.position + hi.raw.size()});
				out.push_back(std::move(cond));
				i++;
				continue;
			}
		}
		const auto cmp = ParseNumericComparison(toks, num);
		cond.op = cmp.op;
		cond.spans = cmp.spans;
		if (!out.empty()) {
			const auto gap = words_between(out.back().spans[0].end, cond.spans[0].start);
			cond.or_previous = gap.size() == 1 && gap[0] == "or";
		}
		out.push_back(std::move(cond));
	}
	return out;
}

void SetDatePredicate(StructuredCandidate &sc, const ColumnCandidate &col, const string &label,
                      const DecideDateSpan &span) {
	const string &qual_col = col.qualified_sql;
	const string from = "DATE " + EscapeSqlLiteral(span.from_iso);
	if (span.to_iso.empty()) {
		sc.sql_expr = qual_col + " >= " + from;
		sc.human_desc = label + " is on or after " + span.from_iso;
		return;
	}
	sc.is_alternative = true;
	const string to = "DATE " + EscapeSqlLiteral(span.to_iso);
	const bool one_day = span.from_iso == span.to_iso;
	sc.human_desc = one_day ? label + " is " + span.from_iso
	                        : label + " is between " + span.from_iso + " and " + span.to_iso;
	if (StringUtil::StartsWith(StringUtil::Upper(col.column.type_name), "TIMESTAMP")) {
		// A DATE means midnight: include the whole last day.
		sc.sql_expr = "(" + qual_col + " >= " + from + " AND " + qual_col + " < " + to + " + INTERVAL 1 DAY)";
	} else if (one_day) {
		sc.sql_expr = qual_col + " = " + from;
	} else {
		sc.sql_expr = qual_col + " BETWEEN " + from + " AND " + to;
	}
}

vector<StructuredCandidate> BuildStructuredCandidates(const InlineDecideHole &hole, const SelectNodeContext &nctx,
                                                      const string &reference_date_iso) {
	vector<StructuredCandidate> out;
	auto literals = DecideExtractPromptLiterals(hole.prompt, reference_date_iso);
	const string prompt_lower = StringUtil::Lower(hole.prompt);
	const auto numeric_conditions = ParseNumericConditions(hole.prompt, literals.numbers);

	for (idx_t col_idx = 0; col_idx < nctx.columns.size(); col_idx++) {
		const auto &col = nctx.columns[col_idx];
		const string qual_col = col.qualified_sql;
		const string col_label = col.column.comment.empty() ? col.column.name : (col.column.name + " (" + col.column.comment + ")");

		if (col.column.category == "temporal") {
			for (idx_t di = 0; di < literals.date_spans.size(); di++) {
				if (out.size() >= MAX_STRUCTURED_CANDIDATES_PER_HOLE) {
					break;
				}
				const auto &span = literals.date_spans[di];
				StructuredCandidate sc;
				sc.col_key = qual_col;
				sc.col_idx = col_idx;
				sc.literal_key = "date:" + std::to_string(di);
				sc.spans = FindTokenCaseInsensitive(prompt_lower, span.raw_match);
				SetDatePredicate(sc, col, col_label, span);
				out.push_back(std::move(sc));
			}
		} else if (col.column.category == "numeric") {
			for (const auto &cond : numeric_conditions) {
				if (out.size() >= MAX_STRUCTURED_CANDIDATES_PER_HOLE) {
					break;
				}
				StructuredCandidate sc;
				sc.col_key = qual_col;
				sc.col_idx = col_idx;
				sc.literal_key = cond.literal_key;
				sc.spans = cond.spans;
				sc.or_previous = cond.or_previous;
				if (cond.op.empty()) {
					sc.sql_expr = qual_col + " BETWEEN " + cond.value + " AND " + cond.upper;
					sc.human_desc = col_label + " is between " + cond.value + " and " + cond.upper;
				} else {
					sc.sql_expr = qual_col + " " + cond.op + " " + cond.value;
					sc.human_desc = col_label + " " + OperatorToWords(cond.op) + " " + cond.value;
				}
				sc.is_alternative = cond.op.empty() || cond.op == "=";
				out.push_back(std::move(sc));
			}
		} else if (col.column.category == "boolean") {
			if (out.size() + 2 <= MAX_STRUCTURED_CANDIDATES_PER_HOLE &&
			    (ContainsTokenCaseInsensitive(prompt_lower, col.column.name) ||
			     prompt_lower.find("true") != string::npos || prompt_lower.find("false") != string::npos ||
			     prompt_lower.find("not ") != string::npos || prompt_lower.find("is ") != string::npos)) {
				StructuredCandidate sc_true;
				sc_true.col_key = qual_col;
				sc_true.col_idx = col_idx;
				sc_true.literal_key = "bool:" + qual_col;
				for (const char *word : {"true", "is"}) {
					for (const auto &span : FindTokenCaseInsensitive(prompt_lower, word)) {
						sc_true.spans.push_back(span);
					}
				}
				sc_true.sql_expr = qual_col + " = TRUE";
				sc_true.human_desc = col_label + " is true";
				out.push_back(std::move(sc_true));

				StructuredCandidate sc_false;
				sc_false.col_key = qual_col;
				sc_false.col_idx = col_idx;
				sc_false.literal_key = "bool:" + qual_col;
				for (const char *word : {"false", "not", "is"}) {
					for (const auto &span : FindTokenCaseInsensitive(prompt_lower, word)) {
						sc_false.spans.push_back(span);
					}
				}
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
					sc.col_idx = col_idx;
					sc.literal_key = "str:" + StringUtil::Lower(raw_val);
					sc.spans = FindTokenCaseInsensitive(prompt_lower, raw_val);
					if (sc.spans.empty()) {
						sc.spans = FindTokenCaseInsensitive(prompt_lower, clean_q);
					}
					sc.is_alternative = true;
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

//! Crude stem that maps shipped/shipping/ships to ship and prices/priced to pric.
string StemWord(string w) {
	auto strip = [&](const char *suffix, size_t min_rest) {
		const size_t n = strlen(suffix);
		if (w.size() >= n + min_rest && StringUtil::EndsWith(w, suffix)) {
			w.resize(w.size() - n);
			return true;
		}
		return false;
	};
	if (w.size() > 4 && StringUtil::EndsWith(w, "ies")) {
		w.resize(w.size() - 3);
		w += "y";
	} else if (!StringUtil::EndsWith(w, "ss")) {
		strip("s", 3);
	}
	if (strip("ing", 3) || strip("ed", 3)) {
		if (w.size() >= 4 && w[w.size() - 1] == w[w.size() - 2]) {
			w.pop_back();
		}
	}
	strip("e", 3);
	return w;
}

void AddIdentifierStems(const string &ident, unordered_set<string> &stems) {
	string spaced;
	for (size_t i = 0; i < ident.size(); i++) {
		if (i > 0 && std::isupper(static_cast<unsigned char>(ident[i])) &&
		    std::islower(static_cast<unsigned char>(ident[i - 1]))) {
			spaced += ' ';
		}
		spaced += ident[i] == '_' ? ' ' : ident[i];
	}
	for (const auto &tok : TokenizePrompt(spaced)) {
		if (tok.is_word) {
			stems.insert(StemWord(tok.lower));
		}
	}
	stems.insert(StringUtil::Lower(ident));
}

//! Words that only name the kind of literal a predicate was built from.
bool IsLiteralKindWord(const string &w, bool has_number, bool has_date) {
	static const unordered_set<string> kNumber = {"amount", "amounts", "value",    "values", "between",
	                                              "range",  "quantity", "equals", "exactly"};
	static const unordered_set<string> kDate = {"date", "dated",   "dates",  "day",    "during", "since",
	                                            "time", "between", "month",  "period", "year"};
	return (has_number && kNumber.count(w)) || (has_date && kDate.count(w));
}

//! The part of the prompt that `chosen` does not account for, e.g. "angry tone" of "angry tone and amount over 500".
//! Empty when only connecting words are left. `separable` is false when the prompt is not a conjunction of the chosen
//! predicates and the rest ("angry tone or amount over 500"); the model then has to judge all of it.
string UnconsumedPromptText(const string &prompt, const SelectNodeContext &nctx,
                            const vector<const StructuredCandidate *> &chosen, bool &separable) {
	separable = true;
	unordered_set<string> known;
	bool has_number = false;
	bool has_date = false;
	for (const auto &b : nctx.bindings) {
		AddIdentifierStems(b.relation.name, known);
		AddIdentifierStems(b.qualifier, known);
	}
	for (const auto *sc : chosen) {
		const auto &col = nctx.columns[sc->col_idx].column;
		AddIdentifierStems(col.name, known);
		for (const auto &tok : TokenizePrompt(col.comment)) {
			if (tok.is_word) {
				known.insert(StemWord(tok.lower));
			}
		}
		has_number = has_number || StringUtil::StartsWith(sc->literal_key, "num:");
		has_date = has_date || StringUtil::StartsWith(sc->literal_key, "date:");
	}

	// The bare name of another number or date column is no condition either ("amount since January").
	for (const auto &cc : nctx.columns) {
		if (cc.column.category == "numeric" || cc.column.category == "temporal") {
			known.insert(StringUtil::Lower(cc.column.name));
		}
	}

	enum class Kind : uint8_t { CONSUMED, FILLER, MEANINGFUL };
	const auto toks = TokenizePrompt(prompt);
	vector<Kind> kinds;
	idx_t first = toks.size();
	idx_t last = 0;
	for (idx_t i = 0; i < toks.size(); i++) {
		const auto &tok = toks[i];
		Kind kind = tok.is_word && !IsPromptFillerWord(tok.lower) ? Kind::MEANINGFUL : Kind::FILLER;
		for (const auto *sc : chosen) {
			for (const auto &span : sc->spans) {
				if (tok.span.start < span.end && span.start < tok.span.end) {
					kind = Kind::CONSUMED;
				}
			}
		}
		if (kind == Kind::MEANINGFUL && (known.count(StemWord(tok.lower)) || known.count(tok.lower) ||
		                                 IsLiteralKindWord(tok.lower, has_number, has_date))) {
			kind = Kind::CONSUMED;
		}
		if (kind == Kind::MEANINGFUL) {
			first = std::min(first, i);
			last = i;
		}
		kinds.push_back(kind);
	}

	// An "or" between two conditions that are not on the same column cannot be split into an AND of parts.
	auto side_of = [&](idx_t i, int step) -> string {
		for (int64_t k = static_cast<int64_t>(i) + step; k >= 0 && k < static_cast<int64_t>(toks.size()); k += step) {
			if (kinds[k] == Kind::MEANINGFUL) {
				return "semantic";
			}
			for (const auto *sc : chosen) {
				for (const auto &span : sc->spans) {
					if (toks[k].span.start < span.end && span.start < toks[k].span.end) {
						return sc->col_key;
					}
				}
			}
		}
		return string();
	};
	for (idx_t i = 0; i < toks.size(); i++) {
		if (toks[i].lower != "or" || kinds[i] != Kind::FILLER) {
			continue;
		}
		const string left = side_of(i, -1);
		const string right = side_of(i, 1);
		if (!left.empty() && !right.empty() && left != right) {
			separable = false;
			return prompt;
		}
	}
	string out;
	idx_t prev = toks.size();
	for (idx_t i = first; i < toks.size() && i <= last; i++) {
		if (kinds[i] == Kind::CONSUMED) {
			continue;
		}
		// Keep the original spacing and punctuation inside a run; "and <consumed> and" collapses to one "and".
		if (prev != toks.size() && prev + 1 != i) {
			if (kinds[i] == Kind::FILLER && kinds[prev] == Kind::FILLER) {
				continue;
			}
			out += ' ';
		} else if (prev != toks.size()) {
			out += prompt.substr(toks[prev].span.end, toks[i].span.start - toks[prev].span.end);
		}
		out += prompt.substr(toks[i].span.start, toks[i].span.end - toks[i].span.start);
		prev = i;
	}
	return out;
}

//! Picks one column for each literal: the one the model is most sure of, then the one the prompt mentions, then one that
//! is not a key. Returns indices into `candidates` in their order.
vector<idx_t> SelectStructuredCandidates(const string &prompt, const SelectNodeContext &nctx,
                                         const vector<StructuredCandidate> &candidates,
                                         const vector<DecideAnswer> &answers, double threshold) {
	const auto toks = TokenizePrompt(prompt);
	// Higher is better: a column named close to the literal, any named column, a column that is not a key.
	auto preference = [&](const StructuredCandidate &sc) {
		const auto &col = nctx.columns[sc.col_idx].column;
		unordered_set<string> stems;
		AddIdentifierStems(col.name, stems);
		double nearness = 0.0;
		for (const auto &tok : toks) {
			if (!tok.is_word || (!stems.count(StemWord(tok.lower)) && !stems.count(tok.lower))) {
				continue;
			}
			for (const auto &span : sc.spans) {
				const size_t gap = tok.span.end <= span.start   ? span.start - tok.span.end
				                   : span.end <= tok.span.start ? tok.span.start - span.end
				                                                : 0;
				nearness = std::max(nearness, 1.0 + 1.0 / (1.0 + static_cast<double>(gap)));
			}
		}
		const string lower = StringUtil::Lower(col.name);
		const bool is_key = col.is_pk || lower == "id" || StringUtil::EndsWith(lower, "_id");
		return nearness > 0.0 ? 1.0 + nearness : (is_key ? 0.0 : 1.0);
	};
	unordered_map<string, idx_t> best;
	for (idx_t i = 0; i < candidates.size() && i < answers.size(); i++) {
		const double p = answers[i].probability;
		if (!std::isfinite(p) || p < threshold) {
			continue;
		}
		auto it = best.find(candidates[i].literal_key);
		if (it == best.end()) {
			best[candidates[i].literal_key] = i;
			continue;
		}
		const double best_p = answers[it->second].probability;
		if (p > best_p || (p == best_p && preference(candidates[i]) > preference(candidates[it->second]))) {
			it->second = i;
		}
	}
	vector<idx_t> chosen;
	for (const auto &kv : best) {
		chosen.push_back(kv.second);
	}
	std::sort(chosen.begin(), chosen.end());
	// 'New York' inside "New York City" is not a literal of its own when the longer value was chosen too.
	auto is_shadowed = [&](const StructuredCandidate &sc) {
		if (sc.spans.empty() || !StringUtil::StartsWith(sc.literal_key, "str:")) {
			return false;
		}
		for (const auto &span : sc.spans) {
			bool inside = false;
			for (idx_t other : chosen) {
				if (!StringUtil::StartsWith(candidates[other].literal_key, "str:")) {
					continue;
				}
				for (const auto &o : candidates[other].spans) {
					inside = inside || (o.start <= span.start && span.end <= o.end &&
					                    o.end - o.start > span.end - span.start);
				}
			}
			if (!inside) {
				return false;
			}
		}
		return true;
	};
	vector<idx_t> out;
	for (idx_t i : chosen) {
		if (!is_shadowed(candidates[i])) {
			out.push_back(i);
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
	return make_uniq<FunctionExpression>(duckdb_compat::IdentifierType("anofox_decide_row_state"), std::move(args));
}

unique_ptr<ParsedExpression> BuildCompiledScoringExpr(const InlineDecideHole &hole,
                                                      unique_ptr<ParsedExpression> target_expr,
                                                      const string &explicit_model, bool local_only,
                                                      const string &prompt) {
	vector<unique_ptr<ParsedExpression>> args;
	args.push_back(std::move(target_expr));
	args.push_back(MakeStringConstExpr(prompt));
	if (hole.kind != "binary") {
		vector<unique_ptr<ParsedExpression>> list_elems;
		for (const auto &oe : hole.option_exprs) {
			list_elems.push_back(oe->Copy());
		}
		args.push_back(
		    make_uniq<FunctionExpression>(duckdb_compat::IdentifierType("list_value"), std::move(list_elems)));
	}
	if (!explicit_model.empty()) {
		auto m_arg = MakeStringConstExpr(explicit_model);
		CarryExprAlias(*m_arg, "model");
		args.push_back(std::move(m_arg));
	}
	if (local_only) {
		auto lo_arg = duckdb_compat::ParsedConstant(Value::BOOLEAN(true));
		CarryExprAlias(*lo_arg, "local_only");
		args.push_back(std::move(lo_arg));
	}
	const char *fn_name = hole.kind == "binary" ? "anofox_decide_probability"
	                                            : (hole.kind == "choice" ? "anofox_decide_choice" : "anofox_decide_score");
	return make_uniq<FunctionExpression>(duckdb_compat::IdentifierType(fn_name), std::move(args));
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
		const auto fname = GetFnName(fn);
		auto it = replacements.find(fname);
		if (it != replacements.end()) {
			const string alias = GetExprAlias(*expr);
			expr = it->second->Copy();
			CarryExprAlias(*expr, alias);
			return;
		}
	}
	if (expr->GetExpressionType() == ExpressionType::SUBQUERY) {
		auto &sub_expr = expr->Cast<SubqueryExpression>();
		auto *sub_stmt = GetSubqueryStmtMut(sub_expr);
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
			auto *cte_qnode = GetCteNodeMut(*cte_entry.second);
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
		ForEachSetOpChildMut(setop, [&](QueryNode *ch) { ReplaceHolePlaceholdersInNode(ch, replacements); });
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
			auto *cte_qnode = GetCteNodeMut(*cte_entry.second);
			if (cte_qnode) {
				WalkAndCollectSelectNodes(context, cte_qnode, options, cte_rels, node_contexts, holes,
				                          referenced_tables, seen_tables);
				// Build lightweight CTE relation metadata for column resolution
				const string cte_name = IdToStr(cte_entry.first);
				DecideSqlRelation cte_rel;
				cte_rel.name = cte_name;
				cte_rel.display_name = cte_name;
				cte_rel.qualified_sql = QuoteIdentIfNeeded(cte_name);
				cte_rel.is_view = true;
				if (cte_qnode->type == QueryNodeType::SELECT_NODE) {
					const auto &sn = cte_qnode->Cast<SelectNode>();
					for (const auto &expr : sn.select_list) {
						DecideSqlColumn col;
						const string ealias = GetExprAlias(*expr);
						col.name = ealias.empty() ? IdToStr(expr->GetName()) : ealias;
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
		ForEachSetOpChildMut(setop, [&](QueryNode *ch) {
			WalkAndCollectSelectNodes(context, ch, options, cte_rels, node_contexts, holes, referenced_tables,
			                          seen_tables);
		});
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
			auto *sub_stmt = GetSubqueryStmtMut(sub_expr);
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
	DecideTrim(sql);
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
						if (StringUtil::CIEquals(GetFnName(tfn), "anofox_decide_compile_query")) {
							auto targs = TakeFnChildExprs(tfn);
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
		//! The answer to the column choice; its question is one of `col_tournaments` when there is more than one option.
		DecideAnswer col_choice_answer;
		vector<string> col_choice_options;
		vector<idx_t> col_choice_indices;
		bool allow_multi_col = false;
	};

	vector<HoleBatchPlan> plans(holes.size());
	vector<DecideBatchRequest> batch_requests;
	vector<DecideTournament> col_tournaments;
	vector<idx_t> col_tournament_holes;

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

			if (plan.col_choice_options.size() == 1) {
				plan.col_choice_answer.choice = plan.col_choice_options[0];
				plan.col_choice_answer.probability = 1.0;
			} else if (!plan.col_choice_options.empty()) {
				DecideTournament t;
				t.entry = entry;
				t.local_only = local_only;
				t.question_id = "col_" + std::to_string(hi);
				t.instruction = "Which column or row representation best evaluates: " + hole.prompt;
				t.state = hole.prompt;
				t.options = plan.col_choice_options;
				col_tournaments.push_back(std::move(t));
				col_tournament_holes.push_back(hi);
			}
		}
	}

	// Column choices with more options than one question may carry are cut down to their finalists first; the final
	// questions then share one batch with the structured predicates.
	const auto shortlists = DecideShortlistOptions(context, col_tournaments, "decide_compile_sql");
	const idx_t structured_requests = batch_requests.size();
	vector<idx_t> final_holes;
	for (idx_t t = 0; t < col_tournaments.size(); t++) {
		if (shortlists[t].failed) {
			plans[col_tournament_holes[t]].col_choice_answer = shortlists[t].answer;
			continue;
		}
		DecideBatchRequest req;
		req.entry = col_tournaments[t].entry;
		req.state = col_tournaments[t].state;
		req.local_only = col_tournaments[t].local_only;
		DecideQuestion q;
		q.id = col_tournaments[t].question_id;
		q.kind = "choice";
		q.instruction = col_tournaments[t].instruction;
		for (auto oi : shortlists[t].finalists) {
			q.options.push_back(col_tournaments[t].options[oi]);
		}
		req.questions.push_back(std::move(q));
		batch_requests.push_back(std::move(req));
		final_holes.push_back(col_tournament_holes[t]);
	}
	auto batch_answers = DecideEvaluateBatch(context, batch_requests, "decide_compile_sql");
	for (idx_t f = 0; f < final_holes.size(); f++) {
		plans[final_holes[f]].col_choice_answer = batch_answers[structured_requests + f][0];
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
				const auto &ans = plan.col_choice_answer;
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
				unique_ptr<ParsedExpression> combined;
				// The model scores what the structured predicates leave over: everything when there are none.
				string semantic_prompt = hole.prompt;
				bool needs_whole_row = false;
				if (plan.structured_req_count > 0) {
					const auto &ans_vec = batch_answers[plan.structured_req_start];
					const double struct_thresh = std::max(0.5, options.min_confidence - 0.10);
					vector<const StructuredCandidate *> chosen;
					vector<string> conjuncts;
					double struct_conf = 1.0;
					// Two values of one column are alternatives: "Germany or Austria", "in January and March".
					unordered_map<string, idx_t> alternatives;
					unordered_map<string, idx_t> last_conjunct;
					for (idx_t si : SelectStructuredCandidates(hole.prompt, nctx, plan.structured_candidates, ans_vec,
					                                           struct_thresh)) {
						const auto &sc = plan.structured_candidates[si];
						chosen.push_back(&sc);
						struct_conf = std::min(struct_conf, ans_vec[si].probability);
						idx_t join_to = DConstants::INVALID_INDEX;
						if (sc.or_previous && last_conjunct.count(sc.col_key)) {
							join_to = last_conjunct[sc.col_key];
						} else if (sc.is_alternative && alternatives.count(sc.col_key)) {
							join_to = alternatives[sc.col_key];
						}
						if (join_to != DConstants::INVALID_INDEX) {
							conjuncts[join_to] += " OR " + sc.sql_expr;
							continue;
						}
						last_conjunct[sc.col_key] = conjuncts.size();
						if (sc.is_alternative) {
							alternatives[sc.col_key] = conjuncts.size();
						}
						conjuncts.push_back(sc.sql_expr);
					}
					bool separable = false;
					if (!chosen.empty()) {
						semantic_prompt = UnconsumedPromptText(hole.prompt, nctx, chosen, separable);
					}
					needs_whole_row = !chosen.empty() && !separable;
					if (separable) {
						min_conf = std::min(min_conf, struct_conf);
						combined = ParseSingleExpressionSql("(" + StringUtil::Join(conjuncts, ") AND (") + ")");
						const string pred_sql = combined->ToString();
						result.slots.emplace_back("where_structured_" + std::to_string(hi), pred_sql);
						decision_entries.push_back("structured_where:" + pred_sql);
					}
				}
				if (!semantic_prompt.empty()) {
					string chosen_label;
					double col_p = 1.0;
					unique_ptr<ParsedExpression> target_expr;
					if (needs_whole_row) {
						chosen_label = "anofox_decide_row_state(...)";
						target_expr = BuildRowStateExpression(nctx);
					} else {
						target_expr = pick_column_expr(chosen_label, col_p);
					}
					auto prob_call = BuildCompiledScoringExpr(hole, std::move(target_expr), explicit_model, local_only,
					                                          semantic_prompt);
					unique_ptr<ParsedExpression> cmp = make_uniq<ComparisonExpression>(
					    ExpressionType::COMPARE_GREATERTHANOREQUALTO, std::move(prob_call),
					    duckdb_compat::ParsedConstant(Value::DOUBLE(0.5)));
					result.slots.emplace_back("where_semantic_" + std::to_string(hi), chosen_label);
					decision_entries.push_back("semantic_where:" + chosen_label);
					min_conf = std::min(min_conf, col_p);
					combined = combined ? make_uniq<ConjunctionExpression>(ExpressionType::CONJUNCTION_AND,
					                                                       std::move(combined), std::move(cmp))
					                    : std::move(cmp);
				}
				replacements[placeholder_key] = std::move(combined);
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
				auto compiled_fn = BuildCompiledScoringExpr(hole, std::move(target_expr), explicit_model, local_only,
				                                            hole.prompt);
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
