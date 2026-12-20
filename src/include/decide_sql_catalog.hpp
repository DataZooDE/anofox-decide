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
	bool is_pk = false;
	bool is_not_null = false;
	bool is_unique = false;
	bool has_default = false;
	string default_sql;
	vector<string> enum_values;
	vector<string> sample_values;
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

//! Populates sample_values on string/enum columns of `rel` using a separate Connection(*context.db).
void DecidePopulateSampleValues(ClientContext &context, DecideSqlRelation &rel, idx_t limit);

//! Synthesizes a human-readable PEG SQL template for `primary` and its `fk_neighbors`.
string SynthesizeTablePegTemplate(const DecideSqlRelation &primary, const vector<DecideSqlRelation> &fk_neighbors,
                                  const DecideSqlScope &scope);

//! Registers `anofox_decide_catalog` / `decide_catalog` read-only introspection table function.
void RegisterDecideCatalogMetadata(ExtensionLoader &loader);

} // namespace anofox
} // namespace duckdb
