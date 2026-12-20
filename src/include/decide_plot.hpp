#pragma once

#include "duckdb/common/common.hpp"
#include "duckdb/main/extension/extension_loader.hpp"

#include <utility>
#include <vector>

namespace duckdb {
class ClientContext;

namespace anofox {

struct DecidePlotColumnProfile {
	string name;
	string type_name;
	//! One of: "temporal", "numeric", "categorical", "boolean"
	string category;
	string comment;
	idx_t non_null_count = 0;
	idx_t distinct_count = 0;
};

struct DecidePlotSchemaProfile {
	idx_t row_count = 0;
	vector<DecidePlotColumnProfile> columns;
	string table_comment;
};

struct DecidePlotChoice {
	string chart_type; // BARCHART, BARCHART_STACKED, LINECHART, SCATTER, HEATMAP, BOXPLOT, KPI, TABLE
	string x_col;
	string y_col;
	string category_col; // empty or "NONE" if none
	string title;
	bool emit_percent_yformat = false;
};

struct DecidePlotAssembled {
	string plot_sql;
	string uncasted_sql;
	vector<pair<string, string>> encodings;
};

//! Registers `anofox_decide_plot` / `decide_plot` and `anofox_decide_plot_query` / `decide_plot_query`.
void RegisterDecidePlot(ExtensionLoader &loader);

//! Returns the schema-constrained whitelist of valid anofox-visualization chart types.
vector<string> DecidePlotAllowedChartTypes(const DecidePlotSchemaProfile &profile);

//! Assembles properly escaped `::ROLE` SQL and uncasted verification SQL for a chart choice.
DecidePlotAssembled DecidePlotAssembleSql(const string &data_sql, const DecidePlotChoice &choice);

//! Probes DuckDB's live TypeCatalogEntry for anofox-visualization role types (XAXIS, BARCHART, TITLE).
bool DecidePlotHasVisualizationTypes(ClientContext &context);

} // namespace anofox
} // namespace duckdb
