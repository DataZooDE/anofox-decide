#pragma once

#include "decide_sql_catalog.hpp"
#include "duckdb/common/common.hpp"
#include "duckdb/common/string.hpp"
#include "duckdb/common/unordered_map.hpp"
#include "duckdb/common/vector.hpp"

#include <optional>
#include <utility>

namespace duckdb {
class ClientContext;

namespace anofox {

//! Named complete SQL template for CHOOSE(...) routing.
struct DecideSqlNamedTemplate {
	string name;
	string description;
	string sql;
};

//! Modular SQL-first template part for PARTS(...) composition.
struct DecideSqlTemplatePart {
	string name;
	string description;
	//! Optional explicit join predicate, e.g. "orders.product_id = products.product_id"
	string join_on;
	string sql;
};

//! Analyzed metadata for a single template part.
struct DecideSqlPartMeta {
	string name;
	string description;
	string join_on;
	string sql;
	string cte_name;
	//! Base table names / qualified names referenced in the part's FROM clause
	vector<string> base_tables;
	//! Matched catalog relation's qualified_sql (if unambiguous single/primary base table)
	string primary_relation_qualified;
	//! Exposed output columns with types, categories, comments, sample_values, and is_pk
	vector<DecideSqlColumn> columns;
	//! Exposed or base-table columns that are foreign keys
	vector<string> fk_columns;
	//! True if the part contains WHERE? or AND? optional filter slots
	bool has_optional_filters = false;
	//! False if part.sql or part.join_on failed single-SELECT / read-only validation
	bool valid = true;
	string error_message;
};

//! Directed/undirected join edge between two template parts.
struct DecideSqlPartEdge {
	string from_part;
	string to_part;
	string join_condition_sql;
	//! One of: "explicit_on", "catalog_fk", "shared_key"
	string source;
	//! True when from_part is the N (child) side and to_part is the 1 (parent) side (N:1).
	bool from_is_child_many = false;
	//! Join key column pairs (from_col, to_col) for catalog_fk / shared_key edges
	vector<pair<string, string>> key_pairs;
};

//! A single ordered join step in the composed FROM tree.
struct DecideSqlOrderedJoin {
	string from_part;
	string to_part;
	string join_type; // "INNER" or "LEFT"
	string on_sql;
	string source;
	bool is_fanout_safe = true;
};

//! Output plan from ComposeTemplateParts.
struct DecideSqlComposePlan {
	bool connected = true;
	vector<string> disconnected_parts;
	//! Two parts fan out from a shared parent (N:1:M): the composed SQL must not be run.
	bool chasm_trap = false;
	string chasm_detail;
	string root_part;
	vector<string> selected_parts;
	vector<string> bridge_parts;
	vector<DecideSqlOrderedJoin> ordered_joins;
	string composed_template_sql;
	unordered_map<string, string> alias_to_table;
	unordered_map<string, string> col_comments;
	unordered_map<string, vector<string>> col_samples;
	vector<string> referenced_tables;
};

//! Validate and analyze a single DecideSqlTemplatePart against catalog_relations.
DecideSqlPartMeta AnalyzeTemplatePart(ClientContext &context, const DecideSqlTemplatePart &part,
                                      const vector<DecideSqlRelation> &catalog_relations,
                                      bool populate_samples = false, idx_t sample_limit = 25);

//! Construct the join graph over analyzed parts using precedence:
//! (1) explicit part.join_on, (2) live catalog ForeignKeyConstraints, (3) conservative PK-to-*_id fallback.
vector<DecideSqlPartEdge> BuildPartJoinGraph(const vector<DecideSqlPartMeta> &parts_meta,
                                             const vector<DecideSqlRelation> &catalog_relations);

//! Resolve minimal Steiner bridging, N:1 anti-fan-out rooting, chasm-trap safety, and compose the
//! final PEG SQL template (either expanding combine_sql or auto-synthesizing the outer SELECT).
DecideSqlComposePlan ComposeTemplateParts(ClientContext &context, const vector<DecideSqlPartMeta> &parts_meta,
                                          const vector<DecideSqlPartEdge> &edges,
                                          const vector<idx_t> &selected_indices, idx_t primary_index,
                                          const std::optional<string> &combine_sql);

} // namespace anofox
} // namespace duckdb
