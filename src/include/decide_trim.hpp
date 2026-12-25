#pragma once

#include "duckdb/common/string_util.hpp"

namespace duckdb {
namespace anofox {

//! Removes white space at both ends. StringUtil::Trim of DuckDB 1.5.6 also removes every non-ASCII character at the end.
inline void DecideTrim(string &text) {
	size_t from = 0, to = text.size();
	while (from < to && StringUtil::CharacterIsSpace(text[from])) {
		from++;
	}
	while (to > from && StringUtil::CharacterIsSpace(text[to - 1])) {
		to--;
	}
	text = text.substr(from, to - from);
}

} // namespace anofox
} // namespace duckdb
