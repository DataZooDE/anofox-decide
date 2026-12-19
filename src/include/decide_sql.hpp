#pragma once

#include "duckdb/main/extension/extension_loader.hpp"

namespace duckdb {
namespace anofox {

//! Register anofox_decide_sql / decide_sql, anofox_decide_query / decide_query, and
//! anofox_decide_sql_template / decide_sql_template.
void RegisterDecideSql(ExtensionLoader &loader);

} // namespace anofox
} // namespace duckdb
