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

//! A left row and a right row that may be matched to each other. Weights are >= 0.
struct DecideAssignmentEdge {
	idx_t left;
	idx_t right;
	double weight;
};

//! Indices of the edges that form the 1:1 assignment with the largest total weight. A (left, right)
//! pair may occur only once in `edges`. Every connected component is solved on its own; one with L
//! left and R right rows takes L * (R + L) matrix cells, and more than `max_cells` of them throw
//! InvalidInputException. With a `context`, an interrupt throws InterruptException.
vector<idx_t> SolveDecideOneToOne(const vector<DecideAssignmentEdge> &edges, uint64_t max_cells,
                                  ClientContext *context = nullptr);

} // namespace anofox
} // namespace duckdb
