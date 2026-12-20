#pragma once

#include "duckdb/common/string.hpp"
#include "duckdb/main/extension/extension_loader.hpp"

namespace duckdb {
class TableFunction;
struct TableFunctionBindInput;

namespace anofox {

struct DecideSqlOptions;
struct DecideEvalStats;

//! Register anofox_decide_sql / decide_sql, anofox_decide_query / decide_query, and
//! anofox_decide_sql_template / decide_sql_template.
void RegisterDecideSql(ExtensionLoader &loader);

//! Shared named-parameter registration and parsing for decide_sql / decide_query / decide_plot.
void AddDecideSqlNamedParams(TableFunction &tf);
DecideSqlOptions ParseDecideSqlOptions(TableFunctionBindInput &input, const char *func_name);
string EmbedMetricsInDecisionsJson(const string &decisions_json, const DecideEvalStats &stats);

} // namespace anofox
} // namespace duckdb
