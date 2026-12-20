#pragma once

#include "duckdb/main/extension/extension_loader.hpp"

namespace duckdb {
namespace anofox {

//! Registers `anofox_decide_classify_tree` and `decide_classify_tree` table functions.
void RegisterDecideTaxonomy(ExtensionLoader &loader);

} // namespace anofox
} // namespace duckdb
