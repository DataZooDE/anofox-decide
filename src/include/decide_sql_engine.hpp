#pragma once

#include "decide_sql_catalog.hpp"
#include "decide_sql_compose.hpp"
#include "duckdb/common/common.hpp"
#include "duckdb/common/optional_ptr.hpp"
#include "duckdb/parser/statement/select_statement.hpp"

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
class ClientContext;

namespace anofox {

//! Configuration options for ExecuteDecideSql.
struct DecideSqlOptions {
	string prompt;
	std::optional<string> template_sql;
	string model;
	bool local_only = false;
	DecideSqlScope scope;
	bool sample_values_explicit = false;
	double min_confidence = 0.65;
	string reference_date_iso;
	bool verify = true;
	vector<DecideSqlNamedTemplate> templates;
	vector<DecideSqlTemplatePart> parts;
	std::optional<string> combine_sql;
	double part_threshold = 0.55;
};

//! Output of ExecuteDecideSql (also surfaced as the row schema of anofox_decide_sql).
struct DecideSqlResult {
	string sql;
	bool has_sql = false;
	//! One of: "ok", "needs_clarification", "low_confidence", "bind_error", "fallback_recommended"
	string status;
	double confidence = 0.0;
	string clarification;
	bool has_clarification = false;
	vector<pair<string, string>> slots;
	vector<string> tables;
	bool bind_ok = false;
	string decisions_json;
	string bind_error;
};

//! Run the full DECIDE SQL pipeline:
//! - If template_sql is unset: introspect catalog, select primary relation (with near-tie detection),
//!   optionally sample values on winner + FK neighbors, and synthesize a PEG template.
//! - Parse template (PEG dialect on 2.0+ or desugarer on 1.x), extract prompt literals, execute any
//!   SUBQUERY_OPTIONS on a read-only connection, batch all binary/choice decisions via DecideEvaluate,
//!   specialize the SelectStatement AST, verify bind against live catalog without executing, and
//!   optionally run final intent verification.
DecideSqlResult ExecuteDecideSql(ClientContext &context, const DecideSqlOptions &options);

//! Verify that `sql` is a single SELECT_STATEMENT and binds cleanly against the live catalog
//! without executing it. Returns the parsed SelectStatement on success, or sets `error_out` and
//! returns nullptr. `col_names_out` / `col_types_out` receive the bound result columns, so that a
//! caller that needs the schema does not have to bind the statement a second time.
unique_ptr<SelectStatement> VerifyDecideSqlBind(ClientContext &context, const string &sql, string &error_out,
                                                vector<string> *col_names_out = nullptr,
                                                vector<LogicalType> *col_types_out = nullptr);

} // namespace anofox
} // namespace duckdb
