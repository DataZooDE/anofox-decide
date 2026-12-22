#pragma once

#include "decide_sql_catalog.hpp"
#include "duckdb.hpp"
#include "duckdb/common/string.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/query_result.hpp"

namespace duckdb {
class SelectStatement;

namespace anofox {

//! A read-only connection to the caller's database for reading user-supplied sources.
//!
//! A table function cannot scan another relation on its own (locked) context, so the sources are
//! read on a second connection. That connection starts with global defaults, which used to make it
//! a different session from the one the user configured. This class carries over what changes the
//! meaning or the safety of the query: the schema search path, TimeZone, and every
//! anofox_decide_* setting -- a session-level `anofox_decide_allow_remote = false` also binds the
//! model calls nested inside a source. TEMP objects, uncommitted changes and SET VARIABLE values of
//! the calling session stay invisible.
class DecideReadSession {
public:
	//! Throws InvalidInputException when the session state cannot be carried over completely.
	explicit DecideReadSession(ClientContext &outer_context);

	//! Runs a single SELECT inside its own BEGIN TRANSACTION READ ONLY ... COMMIT and returns the
	//! complete result, which stays readable after this session is gone. A failed query comes back as
	//! a result with HasError(); the transaction is over either way. An interrupt of the calling
	//! query cancels this one and is rethrown as InterruptException. `row_count_out` is only
	//! meaningful for a successful result.
	unique_ptr<QueryResult> Query(const string &sql, idx_t *row_count_out = nullptr);

	//! Query() for callers that index into the result by positions computed at bind time. Throws
	//! InvalidInputException if the query fails or its columns are no longer the expected ones.
	//! `role` names the argument in error messages.
	unique_ptr<QueryResult> QueryValidated(const string &sql, const vector<string> &expected_names,
	                                       const vector<LogicalType> &expected_types, const string &fn_name,
	                                       idx_t *row_count_out = nullptr, const string &role = "source");

private:
	ClientContext &outer;
	unique_ptr<Connection> conn;
};

//! A source argument resolved against the calling session.
struct DecideResolvedSource {
	//! Statement that reads the source. A relation is fully qualified in it, so the schema that the
	//! name resolved to is the one that gets read.
	string source_sql;
	//! The same as a FROM operand: "cat"."schema"."name", read_csv('...') or (SELECT ...).
	string from_sql;
	//! Columns of DecideSourceScanSql(source_sql).
	vector<string> col_names;
	vector<LogicalType> col_types;
	//! Set for a user table or view given by name.
	bool has_rel = false;
	DecideSqlRelation rel;
	//! The argument was a relation name (as opposed to a SELECT statement or a file path).
	bool is_relation_name = false;
};

//! Resolves a table/view name, a single SELECT statement or -- with `allow_file_paths` -- a
//! .csv/.parquet/.json/.jsonl/.ndjson path. Names resolve exactly as they would in the caller's own
//! SQL (USE, SET schema, search_path, TEMP first). Throws InvalidInputException with a Fix: hint
//! for anything invalid and for sources that read a TEMP table or view.
DecideResolvedSource ResolveDecideSource(ClientContext &context, const string &raw_source, const string &fn_name,
                                         const string &role = "source", bool allow_file_paths = false);

//! The query to run for a resolved source. Everything that uses DecideResolvedSource::col_names
//! must read through this one shape: the subquery wrapper is what makes duplicate names unique.
string DecideSourceScanSql(const string &source_sql, optional_idx limit = optional_idx());

//! Splits a one- to three-part relation name with optional "quoted" parts. False for anything else:
//! SQL text, unterminated quotes, empty parts.
bool ParseDecideRelationParts(const string &raw, vector<string> &parts_out);

//! The one table or view that catalog.schema.name (empty parts = not written) means in the
//! calling session. False when there is none, or when it is a system entry. Throws when the name is
//! ambiguous. A TEMP relation is returned with catalog "temp".
bool LookupDecideCatalogRelation(ClientContext &context, const string &catalog, const string &schema,
                                 const string &name, DecideSqlRelation &rel_out);
//! The same for a name split by ParseDecideRelationParts.
bool LookupDecideCatalogRelation(ClientContext &context, const vector<string> &name_parts, DecideSqlRelation &rel_out);

//! Throws the TEMP error of ResolveDecideSource if `stmt` reads a TEMP table or view.
void DecideRejectTempReferences(ClientContext &context, SelectStatement &stmt, const string &fn_name);

} // namespace anofox
} // namespace duckdb
