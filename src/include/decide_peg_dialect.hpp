#pragma once

#include "duckdb/common/common.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/parser/statement/select_statement.hpp"

#include <string>
#include <vector>

namespace duckdb {
class ClientContext;

namespace anofox {

//! Kind of decision slot or optional clause in a DECIDE SQL template.
enum class DecideSlotKind : uint8_t {
	CHOICE_EXPR,      // ?name['a', 'b', NONE] or ?['a', 'b']
	CHOICE_WILDCARD,  // ?dim[*], ?metric[*], ?period[*], ?[*]
	CALL_CHOICE,      // ?agg[SUM, AVG, MAX, COUNT](expr)
	SUBQUERY_OPTIONS, // ?dept(SELECT DISTINCT name FROM departments)
	TYPED_LITERAL,    // ?from:DATE, ?min_amt:NUMBER, ?q:TEXT, ?flag:BOOL
	TABLE_CHOICE,     // FROM ?tbl[card_spend, invoices] AS s
	OPTIONAL_JOIN,    // JOIN? ... / LEFT JOIN? ...
	OPTIONAL_WHERE,   // WHERE? expr
	OPTIONAL_AND,     // AND? expr
	ORDER_DIRECTION,  // ORDER BY x ?dir[DESC, ASC]
	OPTIONAL_LIMIT    // LIMIT? expr
};

//! Structured descriptor for a single decision hole or optional clause extracted from a template AST.
struct DecideTemplateSlot {
	DecideSlotKind kind;
	//! Slot name (empty if unnamed, or auto-assigned by caller)
	string slot_name;
	//! Deterministic sentinel identifier linking AST node <-> slot descriptor
	string sentinel_id;
	//! Uppercase type tag for TYPED_LITERAL ("DATE", "NUMBER", "TEXT", "BOOL")
	string typed_kind;
	//! Candidate options for CHOICE_EXPR / CALL_CHOICE / TABLE_CHOICE / ORDER_DIRECTION
	vector<string> options;
	//! True if NONE is one of the candidate options in CHOICE_EXPR
	bool allow_none = false;
	//! Inner SELECT SQL for SUBQUERY_OPTIONS
	string subquery_sql;
	//! Clause SQL / expression summary for OPTIONAL_JOIN / OPTIONAL_WHERE / OPTIONAL_AND / OPTIONAL_LIMIT
	string clause_sql;
	//! Join type string for OPTIONAL_JOIN ("INNER", "LEFT", etc.)
	string join_type;
};

//! Result of parsing a DECIDE SQL template into a sentinel DuckDB AST + extracted slot descriptors.
struct DecideParsedTemplate {
	unique_ptr<SelectStatement> statement;
	vector<DecideTemplateSlot> slots;
	bool used_peg_dialect = false;
};

//! Register the "decide" PEG DialectExtension on DuckDB 2.0+ (no-op on DuckDB 1.x).
void RegisterDecidePegDialect(ExtensionLoader &loader);
void RegisterDecidePegDialect(DatabaseInstance &db);

//! Returns true if the current build has DuckDB 2.0 PEG DialectExtension support.
bool HasDecidePegDialectSupport();

//! Parse a DECIDE SQL template into a sentinel SelectStatement + extracted slot descriptors.
//! On DuckDB 2.0+, uses the compiled "decide" PEG grammar directly (even if current_dialect is unset).
//! On DuckDB 1.x (or when PEG dialect is unavailable), uses the token-desugarer fallback.
DecideParsedTemplate ParseDecideTemplate(ClientContext &context, const string &template_sql);

//! Token-level desugarer fallback (used on DuckDB 1.5.6 and testable directly on DuckDB 2.0+).
//! Rewrites DECIDE template syntax into standard SQL containing __anofox_slot_* / __anofox_opt_* sentinels.
string DesugarDecideTemplateToSql(const string &template_sql);

//! Parse a DECIDE SQL template explicitly via the token desugarer + standard DuckDB Parser.
DecideParsedTemplate ParseDecideTemplateViaDesugarer(ClientContext &context, const string &template_sql);

//! Extract ordered slot descriptors from an already-parsed sentinel SelectStatement.
vector<DecideTemplateSlot> ExtractDecideTemplateSlots(const SelectStatement &statement);

} // namespace anofox
} // namespace duckdb
