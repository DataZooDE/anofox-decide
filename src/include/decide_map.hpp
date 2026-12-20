#pragma once

#include "decide_sql_catalog.hpp"
#include "duckdb/common/common.hpp"
#include "duckdb/main/extension/extension_loader.hpp"

#include <vector>

namespace duckdb {
namespace anofox {

//! Registers `anofox_decide_map_columns` / `decide_map_columns` and
//! `anofox_decide_map` / `decide_map`.
void RegisterDecideMap(ExtensionLoader &loader);

//! Applies generalizable type + ENUM-overlap log-prior to raw choice probabilities
//! `raw_probs` (length N + 1, where index N is NONE) for `src_col` against `targets`.
vector<double> ApplyMapTypeEnumPrior(const DecideSqlColumn &src_col, const vector<DecideSqlColumn> &targets,
                                     const vector<double> &raw_probs);

//! Solves exact Kuhn-Munkres (Hungarian) maximum-weight 1-to-1 bipartite matching
//! over `probs` of shape M x (N + 1), where column N is the per-source NONE probability.
//! Returns a vector of length M: target index in [0, N-1], or -1 for NONE.
vector<int> SolveHungarianMapAssignment(const vector<vector<double>> &probs);

} // namespace anofox
} // namespace duckdb
