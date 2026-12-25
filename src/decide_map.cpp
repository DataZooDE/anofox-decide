#include "decide_map.hpp"

#include "anofox_function_alias.hpp"
#include "decide_errors.hpp"
#include "decide_function_docs.hpp"
#include "decide_guard.hpp"
#include "decide_provider.hpp"
#include "decide_remote.hpp"
#include "decide_source.hpp"
#include "decide_sql_catalog.hpp"
#include "decide_sql_engine.hpp"
#include "decide_stats.hpp"
#include "decide_trim.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/parser/keyword_helper.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb/parser/tableref/subqueryref.hpp"
#include "duckdb_compat.hpp"
#include "telemetry.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace duckdb {
namespace anofox {

namespace {

constexpr int64_t DEFAULT_SAMPLE_ROWS = 10;
constexpr int64_t MIN_SAMPLE_ROWS = 0; // 0: map on column names, types and comments only
constexpr int64_t MAX_SAMPLE_ROWS = 100;
constexpr double DEFAULT_MIN_CONFIDENCE = 0.70;
constexpr double NEEDS_REVIEW_FLOOR = 0.40;
//! With more targets than one question may carry: targets each group sends on, so that the 1:1 assignment has
//! alternatives when two source columns prefer the same target.
constexpr idx_t MAP_FINALISTS_PER_GROUP = 5;
constexpr size_t MAX_SAMPLE_VALUE_BYTES = 40;
constexpr size_t MAX_PREVIEW_BYTES = 80;

struct DecideMapRowOut {
	string source_col;
	bool has_source = true;
	string source_type;
	string target_col;
	bool has_target = false;
	string target_type;
	double confidence = 0.0;
	bool has_confidence = true;
	string status; // "mapped", "needs_review", "unmapped", "missing_required"
	string cast_sql;
	string sample_preview;
	string projected_sql;
	//! needs_review because the samples do not tell day from month.
	bool ambiguous_day_month = false;
};

struct DecideMapBindData : public TableFunctionData {
	string source_raw;
	string source_sql;
	string source_from_sql;
	vector<string> source_col_names;
	vector<LogicalType> source_col_types;
	string target_raw;
	DecideSqlRelation target_rel;
	vector<DecideSqlColumn> source_cols;
	int64_t sample_rows = DEFAULT_SAMPLE_ROWS;
	double min_confidence = DEFAULT_MIN_CONFIDENCE;
	bool allow_partial = false;
	string model;
	bool model_from_setting = true;
	bool local_only = false;
};

struct DecideMapGlobalState : public GlobalTableFunctionState {
	DecideStatsCollector stats;
	vector<DecideMapRowOut> rows;
	idx_t offset = 0;
	bool computed = false;
};

string TrimCopy(string s) {
	DecideTrim(s);
	return s;
}

string EscapeSqlLiteral(const string &s) {
	return StringUtil::Replace(s, "'", "''");
}

string TruncateUtf8(const string &s, size_t max_bytes) {
	if (s.size() <= max_bytes) {
		return s;
	}
	size_t end = max_bytes;
	while (end > 0 && (static_cast<unsigned char>(s[end]) & 0xC0) == 0x80) {
		end--;
	}
	return s.substr(0, end);
}

string SanitizeSampleValue(const string &s) {
	string cleaned;
	cleaned.reserve(std::min(s.size(), MAX_SAMPLE_VALUE_BYTES + 4));
	for (size_t i = 0; i < s.size() && cleaned.size() <= MAX_SAMPLE_VALUE_BYTES + 4; i++) {
		unsigned char c = static_cast<unsigned char>(s[i]);
		if (c == '\n' || c == '\r' || c == '\t') {
			cleaned.push_back(' ');
		} else if (c >= 0x20 && c != 0x7f) {
			cleaned.push_back(static_cast<char>(c));
		}
	}
	DecideTrim(cleaned);
	return TruncateUtf8(cleaned, MAX_SAMPLE_VALUE_BYTES);
}

string CategorizeLogicalType(const LogicalType &type) {
	switch (type.id()) {
	case LogicalTypeId::TINYINT:
	case LogicalTypeId::SMALLINT:
	case LogicalTypeId::INTEGER:
	case LogicalTypeId::BIGINT:
	case LogicalTypeId::HUGEINT:
	case LogicalTypeId::UTINYINT:
	case LogicalTypeId::USMALLINT:
	case LogicalTypeId::UINTEGER:
	case LogicalTypeId::UBIGINT:
	case LogicalTypeId::UHUGEINT:
	case LogicalTypeId::FLOAT:
	case LogicalTypeId::DOUBLE:
	case LogicalTypeId::DECIMAL:
		return "numeric";
	case LogicalTypeId::DATE:
	case LogicalTypeId::TIME:
	case LogicalTypeId::TIMESTAMP:
	case LogicalTypeId::TIMESTAMP_SEC:
	case LogicalTypeId::TIMESTAMP_MS:
	case LogicalTypeId::TIMESTAMP_NS:
	case LogicalTypeId::TIMESTAMP_TZ:
	case LogicalTypeId::TIME_TZ:
	case LogicalTypeId::INTERVAL:
		return "temporal";
	case LogicalTypeId::BOOLEAN:
		return "boolean";
	case LogicalTypeId::VARCHAR:
	case LogicalTypeId::CHAR:
	case LogicalTypeId::ENUM:
	case LogicalTypeId::UUID:
		return "string";
	default:
		return "other";
	}
}

void ResolveSourceAndTarget(ClientContext &context, const string &raw_source, const string &raw_target,
                            const string &fn_name, DecideMapBindData &data) {
	auto source = ResolveDecideSource(context, raw_source, fn_name, "source", true);
	data.source_sql = std::move(source.source_sql);
	data.source_from_sql = std::move(source.from_sql);
	data.source_col_names = std::move(source.col_names);
	data.source_col_types = std::move(source.col_types);
	for (idx_t i = 0; i < data.source_col_names.size(); i++) {
		DecideSqlColumn col;
		col.name = data.source_col_names[i];
		col.type_name = data.source_col_types[i].ToString();
		col.category = CategorizeLogicalType(data.source_col_types[i]);
		// Column comments of a catalog relation help the matching (never leak them into sample values).
		for (const auto &rc : source.rel.columns) {
			if (StringUtil::CIEquals(col.name, rc.name)) {
				col.comment = rc.comment;
				break;
			}
		}
		data.source_cols.push_back(std::move(col));
	}

	// Resolve target catalog table
	string tgt_trimmed = TrimCopy(raw_target);
	vector<string> tgt_parts;
	if (!ParseDecideRelationParts(tgt_trimmed, tgt_parts)) {
		throw InvalidInputException(
		    DecideMsg(fn_name, "target must be a valid table name (e.g. 'my_table' or 'main.my_table')",
		              "pass an existing catalog table name"));
	}
	if (!LookupDecideCatalogRelation(context, tgt_parts, data.target_rel) ||
	    data.target_rel.columns.empty()) {
		throw InvalidInputException(
		    DecideMsg(fn_name, "target table '" + tgt_trimmed + "' not found in catalog",
		              "CREATE TABLE " + tgt_trimmed + " (...) first or pass a catalog-qualified name"));
	}
}

bool IsDigitsRange(const string &s, size_t start, size_t len) {
	if (start + len > s.size()) {
		return false;
	}
	for (size_t i = 0; i < len; i++) {
		if (!std::isdigit(static_cast<unsigned char>(s[start + i]))) {
			return false;
		}
	}
	return true;
}

struct SlashDate {
	int first = 0;
	int second = 0;
	bool four_digit_year = false;
};

//! NN/NN/YYYY or NN/NN/YY (one or two digits per part), optionally followed by a time.
bool ParseSlashDate(const string &s, SlashDate &out) {
	size_t pos = 0;
	auto read_number = [&](size_t max_digits, int &value) {
		const size_t start = pos;
		value = 0;
		while (pos < s.size() && pos - start < max_digits && std::isdigit(static_cast<unsigned char>(s[pos]))) {
			value = value * 10 + (s[pos++] - '0');
		}
		return pos - start;
	};
	int year = 0;
	if (read_number(2, out.first) == 0 || pos >= s.size() || s[pos++] != '/' || read_number(2, out.second) == 0 ||
	    pos >= s.size() || s[pos++] != '/') {
		return false;
	}
	const size_t year_digits = read_number(4, year);
	if (year_digits != 2 && year_digits != 4) {
		return false;
	}
	out.four_digit_year = year_digits == 4;
	return pos == s.size() || s[pos] == ' ' || s[pos] == 'T';
}

bool IsDateFormattedSample(const string &s) {
	SlashDate slash;
	if (ParseSlashDate(s, slash)) {
		return true;
	}
	if (s.size() < 10) {
		return false;
	}
	// YYYY-MM-DD (optional T... or space...)
	if (IsDigitsRange(s, 0, 4) && s[4] == '-' && IsDigitsRange(s, 5, 2) && s[7] == '-' && IsDigitsRange(s, 8, 2)) {
		return s.size() == 10 || s[10] == ' ' || s[10] == 'T';
	}
	// DD.MM.YYYY
	if (IsDigitsRange(s, 0, 2) && s[2] == '.' && IsDigitsRange(s, 3, 2) && s[5] == '.' && IsDigitsRange(s, 6, 4)) {
		return s.size() == 10 || s[10] == ' ' || s[10] == 'T';
	}
	return false;
}

bool IsNumericSample(const string &s) {
	if (s.empty()) {
		return false;
	}
	size_t i = 0;
	if (s[i] == '+' || s[i] == '-') {
		i++;
	}
	bool has_digit = false;
	bool has_dot = false;
	while (i < s.size()) {
		unsigned char c = static_cast<unsigned char>(s[i]);
		if (std::isdigit(c)) {
			has_digit = true;
		} else if (c == '.' && !has_dot) {
			has_dot = true;
		} else {
			return false;
		}
		i++;
	}
	return has_digit;
}

struct NonIsoDateFormat {
	//! strptime formats to try in this order; empty when the samples are not in a known non-ISO format.
	vector<string> formats;
	//! Slash dates whose samples do not tell day from month (or contradict each other).
	bool ambiguous_day_month = false;
};

NonIsoDateFormat DetectNonIsoDateFormat(const DecideSqlColumn &src_col) {
	size_t dot_count = 0;
	size_t slash_count = 0;
	bool first_is_day = false;
	bool second_is_day = false;
	bool parts_differ = false;
	bool two_digit_year = false;
	bool four_digit_year = false;
	for (const auto &s : src_col.sample_values) {
		SlashDate slash;
		if (ParseSlashDate(s, slash)) {
			slash_count++;
			first_is_day = first_is_day || slash.first > 12;
			second_is_day = second_is_day || slash.second > 12;
			parts_differ = parts_differ || slash.first != slash.second;
			(slash.four_digit_year ? four_digit_year : two_digit_year) = true;
		} else if (s.size() >= 10 && IsDigitsRange(s, 0, 2) && s[2] == '.' && IsDigitsRange(s, 3, 2) && s[5] == '.' &&
		           IsDigitsRange(s, 6, 4) && (s.size() == 10 || s[10] == ' ' || s[10] == 'T')) {
			dot_count++;
		}
	}
	NonIsoDateFormat out;
	if (dot_count > 0 && dot_count >= slash_count) {
		out.formats.push_back("%d.%m.%Y");
	} else if (slash_count > 0) {
		const string order = first_is_day && !second_is_day ? "%d/%m/" : "%m/%d/";
		// %y first: it rejects a four-digit year, while %Y would read '24' as the year 24.
		if (two_digit_year) {
			out.formats.push_back(order + "%y");
		}
		if (four_digit_year) {
			out.formats.push_back(order + "%Y");
		}
		out.ambiguous_day_month = first_is_day == second_is_day && parts_differ;
	}
	return out;
}

bool HasAmbiguousDayMonth(const DecideSqlColumn &src_col, const DecideSqlColumn &tgt_col) {
	return tgt_col.category == "temporal" && DetectNonIsoDateFormat(src_col).ambiguous_day_month;
}

string BuildCastExpr(const DecideSqlColumn &src_col, const DecideSqlColumn &tgt_col) {
	const string q_src = "src." + KeywordHelper::WriteQuoted(src_col.name, '"');
	const string q_tgt = KeywordHelper::WriteQuoted(tgt_col.name, '"');
	string cast_expr = "TRY_CAST(" + q_src + " AS " + tgt_col.type_name + ")";
	if (tgt_col.category == "temporal") {
		const auto detected = DetectNonIsoDateFormat(src_col);
		auto parse_with = [&](const string &fmt) {
			return "CAST(TRY_STRPTIME(CAST(" + q_src + " AS VARCHAR), '" + fmt + "') AS " + tgt_col.type_name + ")";
		};
		if (detected.formats.size() == 1 && StringUtil::EndsWith(detected.formats[0], "%Y")) {
			cast_expr = "COALESCE(" + cast_expr + ", " + parse_with(detected.formats[0]) + ")";
		} else if (!detected.formats.empty()) {
			// Two-digit years: no plain cast, which reads '03/04/24' as the year 3.
			cast_expr = parse_with(detected.formats[0]);
			if (detected.formats.size() > 1) {
				cast_expr = "COALESCE(" + cast_expr + ", " + parse_with(detected.formats[1]) + ")";
			}
		}
	}
	return cast_expr + " AS " + q_tgt;
}

string BuildTargetOptionText(const DecideSqlColumn &col) {
	string out = col.comment.empty() ? col.name : (col.comment + " (" + col.name + ")");
	if (!col.enum_values.empty()) {
		out += " [";
		for (size_t i = 0; i < col.enum_values.size() && i < 8; i++) {
			if (i > 0) {
				out += ", ";
			}
			out += col.enum_values[i];
		}
		if (col.enum_values.size() > 8) {
			out += ", ...";
		}
		out += "]";
	}
	return out;
}

string BuildSourceStateText(const DecideSqlColumn &col) {
	string kind = col.category == "other" ? col.type_name : (col.category == "string" ? "text" : col.category);
	string out = "Source column '" + col.name + "' (" + kind;
	if (!col.comment.empty()) {
		out += ", " + col.comment;
	}
	if (!col.sample_values.empty()) {
		out += ", examples: ";
		for (size_t i = 0; i < col.sample_values.size() && i < 6; i++) {
			if (i > 0) {
				out += ", ";
			}
			out += col.sample_values[i];
		}
	}
	out += ")";
	return out;
}

string BuildSamplePreview(const vector<string> &samples) {
	string out;
	for (size_t i = 0; i < samples.size() && i < 4; i++) {
		if (i > 0) {
			out += ", ";
		}
		out += samples[i];
	}
	if (out.size() > MAX_PREVIEW_BYTES) {
		out = TruncateUtf8(out, MAX_PREVIEW_BYTES - 3) + "...";
	}
	return out;
}

void PopulateSourceSamples(ClientContext &context, const DecideMapBindData &bind, const char *fn_name,
                           vector<DecideSqlColumn> &src_cols) {
	auto res = DecideReadSession(context).QueryValidated(
	    DecideSourceScanSql(bind.source_sql, static_cast<idx_t>(bind.sample_rows)), bind.source_col_names,
	    bind.source_col_types, fn_name);

	vector<unordered_set<string>> seen(src_cols.size());
	while (true) {
		auto chunk = res->Fetch();
		if (!chunk || chunk->size() == 0) {
			break;
		}
		for (idx_t r = 0; r < chunk->size(); r++) {
			for (idx_t c = 0; c < src_cols.size() && c < chunk->ColumnCount(); c++) {
				Value v = chunk->GetValue(c, r);
				if (v.IsNull()) {
					continue;
				}
				string s = SanitizeSampleValue(v.ToString());
				if (!s.empty() && seen[c].insert(s).second) {
					src_cols[c].sample_values.push_back(std::move(s));
				}
			}
		}
	}
}

vector<DecideMapRowOut> RunMappingPipeline(ClientContext &context, const DecideMapBindData &bind, const char *fn_name,
                                           DecideStatsCollector *stats_out) {
	vector<DecideSqlColumn> src_cols = bind.source_cols;
	if (bind.sample_rows > 0) {
		PopulateSourceSamples(context, bind, fn_name, src_cols);
	}

	DecideModelEntry entry = DecideResolveModel(context, fn_name, bind.model, bind.model_from_setting, bind.local_only);
	const auto &tgt_cols = bind.target_rel.columns;
	const size_t M = src_cols.size();
	const size_t N = tgt_cols.size();

	// Build target option labels once (N target options + NONE)
	vector<string> options;
	options.reserve(N + 1);
	for (const auto &tc : tgt_cols) {
		options.push_back(BuildTargetOptionText(tc));
	}
	options.push_back("NONE (no matching target column)");

	string question_instruction = "Which target column in '" + bind.target_rel.name + "' does this source column map to?";
	if (!bind.target_rel.comment.empty()) {
		question_instruction += " Target table: " + bind.target_rel.comment;
	}

	const bool is_stub = StringUtil::CIEquals(entry.provider, "stub");
	unordered_map<string, size_t> option_index;
	for (size_t j = 0; j < N + 1; j++) {
		option_index.emplace(options[j], j);
	}
	// The answer as one probability per target plus NONE, 0 for what was not on offer; false without a usable answer.
	auto read_distribution = [&](const DecideAnswer &ans, vector<double> &probs) {
		probs.assign(N + 1, 0.0);
		double sum = 0.0;
		for (const auto &kv : ans.distribution) {
			auto it = option_index.find(kv.first);
			if (it != option_index.end() && std::isfinite(kv.second) && kv.second > 0.0) {
				probs[it->second] = kv.second;
				sum += kv.second;
			}
		}
		return sum > 0.0;
	};

	vector<DecideTournament> tournaments(M);
	for (size_t i = 0; i < M; i++) {
		auto &t = tournaments[i];
		t.entry = entry;
		t.local_only = bind.local_only;
		t.question_id = "col_" + std::to_string(i);
		t.instruction = question_instruction;
		t.state = BuildSourceStateText(src_cols[i]);
		t.options = options;
		t.advance = MAP_FINALISTS_PER_GROUP;
		if (!is_stub) {
			// Type and ENUM priors count in every round, so that a compatible target is not cut early.
			t.adjust = [&, i](DecideAnswer &ans, const vector<idx_t> &group) {
				vector<double> probs;
				if (!read_distribution(ans, probs)) {
					return;
				}
				probs = ApplyMapTypeEnumPrior(src_cols[i], tgt_cols, probs);
				ans.distribution.clear();
				idx_t best = group[0];
				for (auto j : group) {
					ans.distribution.emplace_back(options[j], probs[j]);
					if (probs[j] > probs[best]) {
						best = j;
					}
				}
				ans.choice = options[best];
				ans.probability = probs[best];
			};
		}
	}

	vector<DecideTournamentResult> matched;
	{
		DecideScopedStats scoped(stats_out);
		matched = DecideRunTournaments(context, tournaments, fn_name);
	}

	vector<vector<double>> prob_matrix(M, vector<double>(N + 1, 0.0));
	for (size_t i = 0; i < M; i++) {
		if (matched[i].failed || matched[i].refused || !read_distribution(matched[i].answer, prob_matrix[i])) {
			prob_matrix[i].assign(N + 1, 0.0);
			prob_matrix[i][N] = 1.0;
		}
	}

	vector<int> assignment = SolveHungarianMapAssignment(prob_matrix);

	// Track which target column received which source column
	vector<int> target_to_src(N, -1);
	vector<string> src_status(M, "unmapped");
	vector<double> src_conf(M, 0.0);

	for (size_t i = 0; i < M; i++) {
		int tgt_idx = assignment[i];
		if (tgt_idx < 0 || static_cast<size_t>(tgt_idx) >= N) {
			src_status[i] = "unmapped";
			src_conf[i] = prob_matrix[i][N];
			continue;
		}
		double p = prob_matrix[i][static_cast<size_t>(tgt_idx)];
		src_conf[i] = p;
		if (p >= bind.min_confidence && !HasAmbiguousDayMonth(src_cols[i], tgt_cols[static_cast<size_t>(tgt_idx)])) {
			src_status[i] = "mapped";
			target_to_src[static_cast<size_t>(tgt_idx)] = static_cast<int>(i);
		} else if (p >= NEEDS_REVIEW_FLOOR) {
			src_status[i] = "needs_review";
			if (bind.allow_partial) {
				target_to_src[static_cast<size_t>(tgt_idx)] = static_cast<int>(i);
			}
		} else {
			src_status[i] = "unmapped";
		}
	}

	// Build target-ordered projected_sql
	string select_list;
	for (size_t j = 0; j < N; j++) {
		if (j > 0) {
			select_list += ", ";
		}
		const string q_tgt = KeywordHelper::WriteQuoted(tgt_cols[j].name, '"');
		if (target_to_src[j] >= 0) {
			select_list += BuildCastExpr(src_cols[static_cast<size_t>(target_to_src[j])], tgt_cols[j]);
		} else if (tgt_cols[j].has_default && !tgt_cols[j].default_sql.empty()) {
			select_list += "CAST((" + tgt_cols[j].default_sql + ") AS " + tgt_cols[j].type_name + ") AS " + q_tgt;
		} else {
			select_list += "CAST(NULL AS " + tgt_cols[j].type_name + ") AS " + q_tgt;
		}
	}
	const string projected_sql = "SELECT " + select_list + " FROM " + bind.source_from_sql + " AS src";

	string bind_err;
	auto verified = VerifyDecideSqlBind(context, projected_sql, bind_err);
	if (!verified) {
		throw InvalidInputException(
		    DecideMsg(fn_name, "generated projected_sql failed bind verification: " + bind_err));
	}

	vector<DecideMapRowOut> out_rows;
	out_rows.reserve(M + N);

	for (size_t i = 0; i < M; i++) {
		DecideMapRowOut row;
		row.has_source = true;
		row.source_col = src_cols[i].name;
		row.source_type = src_cols[i].type_name;
		row.status = src_status[i];
		row.confidence = src_conf[i];
		row.has_confidence = true;
		row.sample_preview = BuildSamplePreview(src_cols[i].sample_values);
		row.projected_sql = projected_sql;

		int tgt_idx = assignment[i];
		if (row.status != "unmapped" && tgt_idx >= 0 && static_cast<size_t>(tgt_idx) < N) {
			const auto &tc = tgt_cols[static_cast<size_t>(tgt_idx)];
			row.has_target = true;
			row.target_col = tc.name;
			row.target_type = tc.type_name;
			row.cast_sql = BuildCastExpr(src_cols[i], tc);
			row.ambiguous_day_month = HasAmbiguousDayMonth(src_cols[i], tc);
		} else {
			row.has_target = false;
		}
		out_rows.push_back(std::move(row));
	}

	// Emit missing_required for any target column with is_not_null && !has_default that received NO mapped source column
	for (size_t j = 0; j < N; j++) {
		const auto &tc = tgt_cols[j];
		if (!tc.is_not_null || tc.has_default) {
			continue;
		}
		bool has_mapped = false;
		if (target_to_src[j] >= 0) {
			const string &st = src_status[static_cast<size_t>(target_to_src[j])];
			if (st == "mapped" || (bind.allow_partial && st == "needs_review")) {
				has_mapped = true;
			}
		}
		if (!has_mapped) {
			DecideMapRowOut row;
			row.has_source = false;
			row.has_target = true;
			row.target_col = tc.name;
			row.target_type = tc.type_name;
			row.has_confidence = false;
			row.status = "missing_required";
			row.cast_sql = "CAST(NULL AS " + tc.type_name + ") AS " + KeywordHelper::WriteQuoted(tc.name, '"');
			row.projected_sql = projected_sql;
			out_rows.push_back(std::move(row));
		}
	}

	return out_rows;
}

void ParseNamedParams(const TableFunctionBindInput &input, const char *fn_name, DecideMapBindData &data) {
	for (const auto &kv : input.named_parameters) {
		if (kv.second.IsNull()) {
			continue;
		}
		const string key = StringUtil::Lower(duckdb_compat::Str(kv.first));
		if (key == "sample_rows") {
			data.sample_rows = kv.second.GetValue<int64_t>();
			if (data.sample_rows < MIN_SAMPLE_ROWS || data.sample_rows > MAX_SAMPLE_ROWS) {
				throw InvalidInputException(
				    DecideMsg(fn_name, "sample_rows must be between 0 and 100",
				              "pass sample_rows := 10, or 0 to map on column names and types without sending any values"));
			}
		} else if (key == "min_confidence") {
			data.min_confidence = kv.second.GetValue<double>();
			if (!std::isfinite(data.min_confidence) || data.min_confidence < NEEDS_REVIEW_FLOOR ||
			    data.min_confidence > 1.0) {
				throw InvalidInputException(
				    DecideMsg(fn_name, "min_confidence must be in [0.40, 1.0]", "pass min_confidence := 0.70"));
			}
		} else if (key == "allow_partial") {
			data.allow_partial = BooleanValue::Get(kv.second.DefaultCastAs(LogicalType::BOOLEAN));
		} else if (key == "model") {
			data.model = kv.second.ToString();
			data.model_from_setting = false;
		} else if (key == "local_only") {
			data.local_only = BooleanValue::Get(kv.second.DefaultCastAs(LogicalType::BOOLEAN));
		}
	}
}

unique_ptr<FunctionData> DecideMapColumnsBind(ClientContext &context, TableFunctionBindInput &input,
                                              vector<LogicalType> &return_types, duckdb_compat::BindNames &names) {
	PostHogTelemetry::Instance().RecordFunctionCall("decide_map_columns");
	if (input.inputs.size() < 2 || input.inputs[0].IsNull() || input.inputs[1].IsNull()) {
		throw InvalidInputException(
		    DecideMsg("decide_map_columns", "source and target arguments must be non-NULL"));
	}

	auto data = make_uniq<DecideMapBindData>();
	data->source_raw = input.inputs[0].ToString();
	data->target_raw = input.inputs[1].ToString();
	ParseNamedParams(input, "decide_map_columns", *data);
	if (data->model_from_setting) {
		data->model = DecideDefaultModel(context);
	}
	ResolveSourceAndTarget(context, data->source_raw, data->target_raw, "decide_map_columns", *data);

	names.emplace_back("source_col");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("source_type");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("target_col");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("target_type");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("confidence");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("status");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("cast_sql");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("sample_preview");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("projected_sql");
	return_types.emplace_back(LogicalType::VARCHAR);

	return std::move(data);
}

unique_ptr<GlobalTableFunctionState> DecideMapColumnsInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
	const auto &bind = input.bind_data->Cast<DecideMapBindData>();
	auto gstate = make_uniq<DecideMapGlobalState>();
	gstate->rows = RunMappingPipeline(context, bind, "decide_map_columns", &gstate->stats);
	gstate->computed = true;
	return std::move(gstate);
}

void DecideMapColumnsScan(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
	(void)context;
	auto &gstate = data_p.global_state->Cast<DecideMapGlobalState>();
	if (gstate.offset >= gstate.rows.size()) {
		output.SetCardinality(0);
		return;
	}
	const idx_t count = std::min<idx_t>(STANDARD_VECTOR_SIZE, gstate.rows.size() - gstate.offset);
	for (idx_t i = 0; i < count; i++) {
		const auto &r = gstate.rows[gstate.offset + i];
		output.SetValue(0, i, r.has_source ? Value(r.source_col) : Value(LogicalType::VARCHAR));
		output.SetValue(1, i, r.has_source ? Value(r.source_type) : Value(LogicalType::VARCHAR));
		output.SetValue(2, i, r.has_target ? Value(r.target_col) : Value(LogicalType::VARCHAR));
		output.SetValue(3, i, r.has_target ? Value(r.target_type) : Value(LogicalType::VARCHAR));
		output.SetValue(4, i, r.has_confidence ? Value::DOUBLE(r.confidence) : Value(LogicalType::DOUBLE));
		output.SetValue(5, i, Value(r.status));
		output.SetValue(6, i, r.cast_sql.empty() ? Value(LogicalType::VARCHAR) : Value(r.cast_sql));
		output.SetValue(7, i, r.sample_preview.empty() ? Value(LogicalType::VARCHAR) : Value(r.sample_preview));
		output.SetValue(8, i, Value(r.projected_sql));
	}
	gstate.offset += count;
	output.SetCardinality(count);
}

InsertionOrderPreservingMap<string> DecideMapToString(TableFunctionToStringInput &input) {
	InsertionOrderPreservingMap<string> result;
	if (!input.bind_data) {
		return result;
	}
	const auto &bind = input.bind_data->Cast<DecideMapBindData>();
	result["Model"] = bind.model.empty() ? string("(unset)") : bind.model;
	result["Local Only"] = bind.local_only ? "true" : "false";
	result["Source"] = bind.source_raw;
	result["Target"] = bind.target_rel.display_name.empty() ? bind.target_raw : bind.target_rel.display_name;
	result["Source Columns"] = std::to_string(bind.source_cols.size()) + " -> Target: " +
	                           std::to_string(bind.target_rel.columns.size());
	result["Plan Calls"] = "0 (deferred to scan)";
	return result;
}

#if defined(__has_include) && __has_include("duckdb/main/profiler/profiling_node.hpp")
void DecideMapGetMetrics(TableFunctionGetMetricsInput &input) {
	if (!input.global_state) {
		return;
	}
	const auto &gstate = input.global_state->Cast<DecideMapGlobalState>();
	PopulateDecideExplainMetrics(input.operator_metrics, gstate.stats.Summary());
}
#endif

unique_ptr<TableRef> DecideMapBindReplace(ClientContext &context, TableFunctionBindInput &input) {
	PostHogTelemetry::Instance().RecordFunctionCall("decide_map");
	if (input.inputs.size() < 2 || input.inputs[0].IsNull() || input.inputs[1].IsNull()) {
		throw InvalidInputException(DecideMsg("decide_map", "source and target arguments must be non-NULL"));
	}

	DecideMapBindData data;
	data.source_raw = input.inputs[0].ToString();
	data.target_raw = input.inputs[1].ToString();
	ParseNamedParams(input, "decide_map", data);
	if (data.model_from_setting) {
		data.model = DecideDefaultModel(context);
	}
	ResolveSourceAndTarget(context, data.source_raw, data.target_raw, "decide_map", data);

	auto rows = RunMappingPipeline(context, data, "decide_map", nullptr);

	vector<string> missing_required;
	vector<string> needs_review;
	bool ambiguous_dates = false;
	idx_t mapped_count = 0;
	string projected_sql;

	for (const auto &r : rows) {
		if (projected_sql.empty() && !r.projected_sql.empty()) {
			projected_sql = r.projected_sql;
		}
		if (r.status == "missing_required") {
			missing_required.push_back(r.target_col);
		} else if (r.status == "needs_review") {
			needs_review.push_back(r.source_col + " -> " + r.target_col + " (" +
			                       StringUtil::Format("%.2f", r.confidence) +
			                       (r.ambiguous_day_month ? ", day/month order is ambiguous" : "") + ")");
			ambiguous_dates = ambiguous_dates || r.ambiguous_day_month;
		} else if (r.status == "mapped") {
			mapped_count++;
		}
	}

	if (!missing_required.empty()) {
		throw InvalidInputException(DecideMsg(
		    "decide_map",
		    "missing required NOT NULL target column(s) without DEFAULT: " + StringUtil::Join(missing_required, ", "),
		    "inspect the mapping with decide_map_columns('" + EscapeSqlLiteral(data.source_raw) + "', '" +
		        EscapeSqlLiteral(data.target_raw) + "') or add DEFAULT / nullable columns on target"));
	}
	if (!data.allow_partial && !needs_review.empty()) {
		throw InvalidInputException(DecideMsg(
		    "decide_map", "column(s) need review: " + StringUtil::Join(needs_review, ", "),
		    ambiguous_dates
		        ? "parse the date in the source, e.g. SELECT strptime(col, '%d/%m/%Y')::DATE AS col, or pass "
		          "allow_partial := true to read it month-first"
		        : "inspect with decide_map_columns(...), lower min_confidence, or pass allow_partial := true"));
	}
	if (mapped_count == 0) {
		throw InvalidInputException(
		    DecideMsg("decide_map", "zero source columns mapped to target '" + data.target_raw + "'",
		              "inspect with decide_map_columns(...) or check model selection"));
	}

	string bind_err;
	auto stmt = VerifyDecideSqlBind(context, projected_sql, bind_err);
	if (!stmt) {
		throw InvalidInputException(DecideMsg("decide_map", "projected SQL bind verification failed: " + bind_err));
	}
	return make_uniq<SubqueryRef>(std::move(stmt));
}

void AddDecideMapNamedParams(TableFunction &tf) {
	duckdb_compat::AddNamedParameter(tf, "sample_rows", LogicalType::BIGINT);
	duckdb_compat::AddNamedParameter(tf, "min_confidence", LogicalType::DOUBLE);
	duckdb_compat::AddNamedParameter(tf, "allow_partial", LogicalType::BOOLEAN);
	duckdb_compat::AddNamedParameter(tf, "model", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "local_only", LogicalType::BOOLEAN);
}

} // namespace

vector<double> ApplyMapTypeEnumPrior(const DecideSqlColumn &src_col, const vector<DecideSqlColumn> &targets,
                                     const vector<double> &raw_probs) {
	const size_t N = targets.size();
	if (raw_probs.size() != N + 1) {
		return raw_probs;
	}

	size_t non_empty_samples = 0;
	size_t date_samples = 0;
	size_t num_samples = 0;
	for (const auto &s : src_col.sample_values) {
		if (s.empty()) {
			continue;
		}
		non_empty_samples++;
		if (IsDateFormattedSample(s)) {
			date_samples++;
		}
		if (IsNumericSample(s)) {
			num_samples++;
		}
	}

	const bool src_is_temporal =
	    (src_col.category == "temporal") ||
	    (non_empty_samples > 0 && static_cast<double>(date_samples) / static_cast<double>(non_empty_samples) >= 0.70);
	const bool src_is_numeric =
	    (src_col.category == "numeric") ||
	    (!src_is_temporal && non_empty_samples > 0 &&
	     static_cast<double>(num_samples) / static_cast<double>(non_empty_samples) >= 0.70);
	const bool src_is_boolean = (src_col.category == "boolean");

	vector<double> log_p(N + 1, 0.0);
	for (size_t j = 0; j < N; j++) {
		double bonus = 0.0;
		const auto &tgt = targets[j];
		const bool tgt_is_temporal = (tgt.category == "temporal");
		const bool tgt_is_numeric = (tgt.category == "numeric");
		const bool tgt_is_boolean = (tgt.category == "boolean");

		if (src_is_temporal) {
			if (tgt_is_temporal) {
				bonus += 3.0;
			} else if (tgt_is_numeric || tgt_is_boolean) {
				bonus -= 1.5;
			}
		} else if (src_is_numeric) {
			if (tgt_is_numeric) {
				bonus += 3.5;
			} else if (tgt_is_temporal) {
				bonus -= 1.5;
			}
			if (!tgt.enum_values.empty()) {
				bonus -= 4.5;
			}
		} else if (src_is_boolean) {
			if (tgt_is_boolean) {
				bonus += 0.8;
			} else if (tgt_is_temporal) {
				bonus -= 0.5;
			}
		}

		if (!tgt.enum_values.empty() && non_empty_samples > 0) {
			size_t enum_matches = 0;
			for (const auto &s : src_col.sample_values) {
				if (s.empty()) {
					continue;
				}
				for (const auto &ev : tgt.enum_values) {
					if (StringUtil::CIEquals(s, ev)) {
						enum_matches++;
						break;
					}
				}
			}
			if (enum_matches > 0) {
				bonus += 3.5 * (static_cast<double>(enum_matches) / static_cast<double>(non_empty_samples));
			} else {
				bonus -= 4.5;
			}
		}

		log_p[j] = std::log(std::max(raw_probs[j], 1e-6)) + bonus;
	}
	log_p[N] = std::log(std::max(raw_probs[N], 1e-6));

	double max_lp = *std::max_element(log_p.begin(), log_p.end());
	vector<double> out(N + 1, 0.0);
	double sum = 0.0;
	for (size_t j = 0; j <= N; j++) {
		out[j] = std::exp(log_p[j] - max_lp);
		sum += out[j];
	}
	if (sum > 0.0) {
		for (size_t j = 0; j <= N; j++) {
			out[j] /= sum;
		}
	}
	return out;
}

vector<int> SolveHungarianMapAssignment(const vector<vector<double>> &probs) {
	const size_t M = probs.size();
	if (M == 0) {
		return {};
	}
	if (probs[0].size() < 2) {
		return vector<int>(M, -1);
	}
	const size_t N = probs[0].size() - 1;
	const size_t W = N + M; // N target slots + M dedicated per-row NONE dummy slots

	vector<vector<double>> sanitized(M, vector<double>(N + 1, 0.0));
	double max_w = 0.0;
	for (size_t i = 0; i < M; i++) {
		for (size_t j = 0; j <= N; j++) {
			double w = (j < probs[i].size() && std::isfinite(probs[i][j]) && probs[i][j] > 0.0) ? probs[i][j] : 0.0;
			sanitized[i][j] = w;
			if (w > max_w) {
				max_w = w;
			}
		}
	}
	if (max_w <= 0.0) {
		return vector<int>(M, -1);
	}

	const double FORBIDDEN_COST = max_w + 1e9;
	vector<vector<double>> cost(M, vector<double>(W, FORBIDDEN_COST));
	for (size_t i = 0; i < M; i++) {
		for (size_t j = 0; j < N; j++) {
			cost[i][j] = max_w - sanitized[i][j];
		}
		cost[i][N + i] = max_w - sanitized[i][N];
	}

	const double INF = std::numeric_limits<double>::infinity();
	vector<double> u(M + 1, 0.0);
	vector<double> v(W + 1, 0.0);
	vector<size_t> p(W + 1, 0);
	vector<size_t> way(W + 1, 0);

	for (size_t i = 1; i <= M; i++) {
		p[0] = i;
		size_t j0 = 0;
		vector<double> minv(W + 1, INF);
		vector<bool> used(W + 1, false);
		do {
			used[j0] = true;
			size_t i0 = p[j0];
			double delta = INF;
			size_t j1 = 0;
			for (size_t j = 1; j <= W; j++) {
				if (!used[j]) {
					double cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
					if (cur < minv[j]) {
						minv[j] = cur;
						way[j] = j0;
					}
					if (minv[j] < delta) {
						delta = minv[j];
						j1 = j;
					}
				}
			}
			for (size_t j = 0; j <= W; j++) {
				if (used[j]) {
					u[p[j]] += delta;
					v[j] -= delta;
				} else {
					minv[j] -= delta;
				}
			}
			j0 = j1;
		} while (p[j0] != 0);

		do {
			size_t j1 = way[j0];
			p[j0] = p[j1];
			j0 = j1;
		} while (j0 != 0);
	}

	vector<int> result(M, -1);
	for (size_t j = 1; j <= W; j++) {
		if (p[j] != 0) {
			size_t row = p[j] - 1;
			size_t col = j - 1;
			result[row] = (col < N) ? static_cast<int>(col) : -1;
		}
	}
	return result;
}

void RegisterDecideMap(ExtensionLoader &loader) {
	const auto V = LogicalType::VARCHAR;

	{
		TableFunction tf("anofox_decide_map_columns", {V, V}, DECIDE_GUARD(DecideMapColumnsScan),
		                 DECIDE_GUARD(DecideMapColumnsBind), DECIDE_GUARD(DecideMapColumnsInitGlobal));
		AddDecideMapNamedParams(tf);
#if defined(__has_include) && __has_include("duckdb/main/profiler/profiling_node.hpp")
		AttachDecideExplainHooks(tf, DecideMapToString, DecideMapGetMetrics);
#else
		AttachDecideExplainHooks(tf, DecideMapToString, nullptr);
#endif
		RegisterTableFunctionWithAlias(
		    loader, std::move(tf), "decide_map_columns",
		    DecideDocs(
		        "Audit and generate a verified 1-to-1 semantic schema mapping from a CSV/Parquet/JSON file, table, "
		        "view, or SELECT query into a canonical DuckDB target table using Hungarian bipartite matching.",
		        "ingest",
		        {{{"source", "target"},
		          {V, V},
		          "SELECT source_col, target_col, status FROM decide_map_columns("
		          "'SELECT 1 AS id, ''refund'' AS body', 'tickets', model := 'stub');"}}));
	}

	{
		TableFunction tf("anofox_decide_map", {V, V}, nullptr, nullptr);
		tf.bind_replace = DECIDE_GUARD(DecideMapBindReplace);
		AddDecideMapNamedParams(tf);
		RegisterTableFunctionWithAlias(
		    loader, std::move(tf), "decide_map",
		    DecideDocs(
		        "Execute a verified 1-to-1 semantic schema mapping projection (TRY_CAST into target column order) "
		        "via bind_replace -> SubqueryRef, ready for INSERT INTO target SELECT * FROM decide_map(...).",
		        "ingest",
		        {{{"source", "target"},
		          {V, V},
		          "SELECT * FROM decide_map('SELECT 1 AS id, ''refund'' AS body', 'tickets', model := 'stub');"}}));
	}
}

} // namespace anofox
} // namespace duckdb
