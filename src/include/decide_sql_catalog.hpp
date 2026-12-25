#pragma once

#include "duckdb.hpp"
#include "duckdb/common/string.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/unordered_map.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/main/extension/extension_loader.hpp"

namespace duckdb {
namespace anofox {

//! Metadata for a single column discovered in DuckDB's catalog.
struct DecideSqlColumn {
	string name;
	string type_name;
	//! One of: "numeric", "temporal", "boolean", "string", "other"
	string category;
	string comment;
	//! Member of the PRIMARY KEY, which may have more columns.
	bool is_pk = false;
	bool is_not_null = false;
	//! Unique on its own: the only column of a PRIMARY KEY or UNIQUE constraint.
	bool is_unique = false;
	bool has_default = false;
	string default_sql;
	vector<string> enum_values;
	//! Complete distinct values; a value over 256 bytes is never listed, only flagged.
	vector<string> sample_values;
	//! Sampling saw values too long to list, i.e. the column holds prose.
	bool has_long_values = false;
};

//! Foreign-key edge between two catalog relations.
struct DecideSqlForeignKey {
	string from_relation;
	vector<string> from_columns;
	string to_relation;
	vector<string> to_columns;
};

//! Metadata for a table or view discovered in DuckDB's catalog.
struct DecideSqlRelation {
	string catalog;
	string schema;
	string name;
	//! Quoted SQL identifier: "cat"."sch"."tbl" (or "sch"."tbl" / "tbl")
	string qualified_sql;
	string display_name;
	bool is_view = false;
	string comment;
	string schema_comment;
	vector<string> check_constraints;
	unordered_map<string, string> tags;
	vector<DecideSqlColumn> columns;
	vector<DecideSqlForeignKey> foreign_keys;

	//! Human-readable summary for Stage 1 table selection and diagnostics.
	string OptionDescription() const;
};

//! Scope filters and sampling options for catalog introspection.
struct DecideSqlScope {
	string catalog;
	string schema;
	vector<string> tables;
	bool sample_values = false;
	idx_t sample_limit = 25;
};

//! Introspects all accessible tables and views via Catalog::GetAllSchemas(context).
//! Skips "system" catalog, "information_schema"/"pg_catalog" schemas, and internal entries.
//! Catches per-schema and per-entry exceptions into skipped_notes (if non-null).
vector<DecideSqlRelation> DecideIntrospectCatalog(ClientContext &context, const DecideSqlScope &scope,
                                                  vector<string> *skipped_notes = nullptr);

//! Describes the single table/view `entry` (needs an active transaction; binds views, so it can throw).
//! Returns false for entries that introspection hides: internal ones and anything that is not a table or view.
bool DecideDescribeCatalogEntry(ClientContext &context, CatalogEntry &entry, DecideSqlRelation &rel_out);

//! Populates sample_values on string/enum columns of `rel` with one bounded read-only scan.
//! Best-effort: read errors leave the samples empty; only an interrupt of `context` is thrown.
void DecidePopulateSampleValues(ClientContext &context, DecideSqlRelation &rel, idx_t limit);

//! Synthesizes a human-readable PEG SQL template for `primary` and its `fk_neighbors`.
string SynthesizeTablePegTemplate(const DecideSqlRelation &primary, const vector<DecideSqlRelation> &fk_neighbors,
                                  const DecideSqlScope &scope);

//! Registers `anofox_decide_catalog` / `decide_catalog` read-only introspection table function.
void RegisterDecideCatalogMetadata(ExtensionLoader &loader);

} // namespace anofox
} // namespace duckdb
