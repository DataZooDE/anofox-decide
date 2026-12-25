#pragma once

// Deterministic prompt literal extractor for decide_sql / decide_query.
//
// Extracts date spans (ISO dates/ranges, month/quarter/year spans, relative
// windows anchored to reference_date_iso), context-tagged numeric candidates
// (distinguishing limit-like numbers such as "top 5" from filter thresholds
// such as "over 500"), quoted/entity string candidates, and suggested time
// grain from natural-language prompts.

#include "duckdb/common/common.hpp"

#include <string>
#include <vector>

namespace duckdb {
namespace anofox {

struct DecideDateSpan {
	//! Empty bound = open-ended ("since X" without a reference date has no to_iso).
	string from_iso;
	string to_iso;
	string label;
	string raw_match;
};

struct DecideNumberCandidate {
	string raw;
	double value = 0.0;
	bool is_integer = false;
	bool looks_like_limit = false;
	string context_hint;
	//! Byte offset of `raw` in the prompt.
	idx_t position = 0;
};

struct DecideStringCandidate {
	string value;
	bool was_quoted = false;
	string context_hint;
};

struct DecidePromptLiterals {
	vector<DecideDateSpan> date_spans;
	vector<DecideNumberCandidate> numbers;
	vector<DecideStringCandidate> strings;
	string suggested_grain;
};

// Extract date spans, numeric candidates, string/entity candidates, and
// suggested time grain from `prompt`. Relative windows ("today", "yesterday",
// "last 30 days", "this month", "last quarter", "ytd", etc.) are anchored to
// `reference_date_iso` (YYYY-MM-DD); when empty, the current UTC date is used.
DecidePromptLiterals DecideExtractPromptLiterals(const string &prompt, const string &reference_date_iso = "");

} // namespace anofox
} // namespace duckdb
