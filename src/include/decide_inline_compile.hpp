#pragma once

#include "decide_sql_engine.hpp"
#include "duckdb/common/common.hpp"

namespace duckdb {
class ClientContext;

namespace anofox {

//! Compile a SELECT statement containing inline `DECIDE '...'`, `DECIDE CHOICE`, or `DECIDE SCORE`
//! expressions (or `__anofox_inline_decide(...)` sentinels) against the live DuckDB catalog.
//! - Resolves each enclosing SelectNode's FROM tables/views/CTEs via DecideIntrospectCatalog.
//! - Batches compile-time structured-predicate and column-choice decisions in a single DecideEvaluate call.
//! - Replaces structured `WHERE DECIDE '...'` filters with pure SQL predicates (0 per-row model calls),
//!   and semantic `DECIDE` expressions with concrete target columns (`anofox_decide_probability(tbl.col, ...)`).
//! - Verifies the compiled SQL via VerifyDecideSqlBind without executing the data query.
DecideSqlResult CompileInlineDecideSql(ClientContext &context, const DecideSqlOptions &options);

} // namespace anofox
} // namespace duckdb
