#pragma once

#include "duckdb/common/common.hpp"
#include "duckdb/main/extension/extension_loader.hpp"

#include <string>
#include <vector>

namespace duckdb {
class ClientContext;

namespace anofox {

//! Registers `anofox_decide_join` and `decide_join`.
void RegisterDecideJoin(ExtensionLoader &loader);

//! If `raw_sql` is a `SELECT ... FROM anofox_decide_join(...)` call, resolves
//! auto-discovered `left_id_col`, `right_id_col`, `left_cols`, and `right_cols`
//! from the live DuckDB catalog into a concrete portable SQL statement with
//! 0 model calls. Returns true if `raw_sql` matched and was resolved.
bool TryResolveDecideJoinSql(ClientContext &context, const string &raw_sql, string &resolved_sql_out,
                             vector<string> &tables_out, string &error_out);

} // namespace anofox
} // namespace duckdb
