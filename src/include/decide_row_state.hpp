#pragma once

#include "duckdb/main/extension/extension_loader.hpp"

namespace duckdb {
namespace anofox {

//! Registers `anofox_decide_row_state` / `decide_row_state` variadic scalar function.
void RegisterDecideRowState(ExtensionLoader &loader);

} // namespace anofox
} // namespace duckdb
