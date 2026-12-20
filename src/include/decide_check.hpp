#pragma once

#include "duckdb/common/common.hpp"
#include "duckdb/main/extension/extension_loader.hpp"

#include <string>
#include <vector>

namespace duckdb {
class ClientContext;

namespace anofox {

//! Registers `anofox_decide_check` / `decide_check` and
//! `anofox_decide_check_summary` / `decide_check_summary`.
void RegisterDecideCheck(ExtensionLoader &loader);

//! If `raw_sql` is a `SELECT * FROM anofox_decide_check[_summary](...)` call
//! without explicit rules (catalog-comment mode), resolves the catalog-comment
//! rules and auto-detected `id_col` into a concrete portable SQL statement
//! with 0 model calls. Returns true if `raw_sql` matched and was resolved.
bool TryResolveDecideCheckSql(ClientContext &context, const string &raw_sql, string &resolved_sql_out,
                              vector<string> &tables_out, string &error_out);

} // namespace anofox
} // namespace duckdb
