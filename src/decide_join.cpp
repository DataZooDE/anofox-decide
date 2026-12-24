#include "decide_join.hpp"

#include "anofox_function_alias.hpp"
#include "decide_errors.hpp"
#include "decide_function_docs.hpp"
#include "decide_guard.hpp"
#include "decide_provider.hpp"
#include "decide_remote.hpp"
#include "decide_sql_catalog.hpp"
#include "decide_sql_engine.hpp"
#include "decide_stats.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/expression/function_expression.hpp"
#include "duckdb/parser/keyword_helper.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/query_node/select_node.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb/parser/tableref/table_function_ref.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb_compat.hpp"
#include "yyjson.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace duckdb {
namespace anofox {

namespace {

constexpr int64_t DEFAULT_TOP_K = 5;
constexpr int64_t MIN_TOP_K = 1;
constexpr int64_t MAX_TOP_K = 50;
constexpr double DEFAULT_THRESHOLD = 0.80;
constexpr double DEFAULT_REVIEW_THRESHOLD = 0.55;
constexpr int64_t DEFAULT_MAX_PAIRS = 5000;
constexpr size_t MAX_STATE_FIELD_BYTES = 512;
constexpr idx_t EVAL_BATCH_CHUNK_SIZE = 256;

struct LoadedRow {
	string id;
	string block_key;
	string row_json;
	string lexical_norm;
	vector<string> tokens;
	vector<string> trigrams;
};

struct CandidatePair {
	idx_t left_idx = 0;
	idx_t right_idx = 0;
	double lexical_score = 0.0;
	int32_t candidate_rank = 0;
	double match_p = 0.0;
	bool has_match_p = false;
	string match_status;
	bool emit = false;
};

struct DecideJoinRowOut {
	string left_id;
	string right_id;
	bool has_right = true;
	string left_row;
	string right_row;
	double match_p = 0.0;
	bool has_match_p = false;
	string match_status;
	double lexical_score = 0.0;
	int32_t candidate_rank = 0;
};

struct DecideJoinBindData : public TableFunctionData {
	string left_raw;
	string left_sql;
	vector<string> left_col_names;
	vector<LogicalType> left_col_types;
	string left_id_col;
	idx_t left_id_col_idx = DConstants::INVALID_INDEX;
	vector<string> left_cols;
	vector<idx_t> left_col_indices;

	string right_raw;
	string right_sql;
	vector<string> right_col_names;
	vector<LogicalType> right_col_types;
	string right_id_col;
	idx_t right_id_col_idx = DConstants::INVALID_INDEX;
	vector<string> right_cols;
	vector<idx_t> right_col_indices;

	string criterion;
	vector<string> block_on;
	vector<idx_t> left_block_indices;
	vector<idx_t> right_block_indices;

	int64_t top_k = DEFAULT_TOP_K;
	double threshold = DEFAULT_THRESHOLD;
	double review_threshold = DEFAULT_REVIEW_THRESHOLD;
	int64_t max_pairs = DEFAULT_MAX_PAIRS;
	bool one_to_one = false;
	bool include_unmatched = false;

	string model;
	string provider;
	bool model_from_setting = true;
	bool local_only = false;
};

struct DecideJoinGlobalState : public GlobalTableFunctionState {
	DecideModelEntry entry;
	DecideStatsCollector stats;
	vector<DecideJoinRowOut> output_rows;
	idx_t output_offset = 0;
	bool computed = false;
	std::atomic<idx_t> pairs_scored {0};
	std::atomic<idx_t> total_pairs {0};
	std::atomic<bool> scan_finished {false};
};

string TrimCopy(string s) {
	StringUtil::Trim(s);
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
	return s.substr(0, end) + "...";
}

bool ParseRelationParts(const string &raw, vector<string> &parts_out) {
	parts_out.clear();
	string trimmed = TrimCopy(raw);
	if (trimmed.empty()) {
		return false;
	}
	size_t i = 0;
	while (i < trimmed.size()) {
		if (trimmed[i] == '"') {
			i++;
			string part;
			bool closed = false;
			while (i < trimmed.size()) {
				if (trimmed[i] == '"') {
					if (i + 1 < trimmed.size() && trimmed[i + 1] == '"') {
						part.push_back('"');
						i += 2;
					} else {
						closed = true;
						i++;
						break;
					}
				} else {
					part.push_back(trimmed[i++]);
				}
			}
			if (!closed || part.empty()) {
				return false;
			}
			parts_out.push_back(std::move(part));
			while (i < trimmed.size() && std::isspace(static_cast<unsigned char>(trimmed[i]))) {
				i++;
			}
			if (i < trimmed.size()) {
				if (trimmed[i] != '.') {
					return false;
				}
				i++;
				while (i < trimmed.size() && std::isspace(static_cast<unsigned char>(trimmed[i]))) {
					i++;
				}
				if (i >= trimmed.size()) {
					return false;
				}
			}
		} else {
			string part;
			while (i < trimmed.size() && trimmed[i] != '.') {
				unsigned char c = static_cast<unsigned char>(trimmed[i]);
				if (std::isspace(c) || c == ';' || c == '(' || c == ')' || c == '\'' || c == ',') {
					return false;
				}
				part.push_back(trimmed[i++]);
			}
			if (part.empty()) {
				return false;
			}
			parts_out.push_back(std::move(part));
			if (i < trimmed.size()) {
				i++; // skip '.'
				if (i >= trimmed.size()) {
					return false;
				}
			}
		}
	}
	return !parts_out.empty() && parts_out.size() <= 3;
}

string BuildQuotedRelation(const vector<string> &parts) {
	string out;
	for (size_t i = 0; i < parts.size(); i++) {
		if (i > 0) {
			out.push_back('.');
		}
		out += KeywordHelper::WriteQuoted(parts[i], '"');
	}
	return out;
}

void ProbeSourceSchema(ClientContext &context, const string &source_sql, const string &fn_name,
                       vector<string> &col_names, vector<LogicalType> &col_types) {
	const string probe_sql = "SELECT * FROM (" + source_sql + ") AS _decide_join_src LIMIT 0";
	auto stmts = duckdb_compat::ParseStatements(context, probe_sql);
	if (stmts.size() != 1 || stmts[0]->type != StatementType::SELECT_STATEMENT) {
		throw InvalidInputException(DecideMsg(fn_name, "source must be a valid table/view name or single SELECT query",
		                                      "pass a table name like 'my_table' or a SELECT query"));
	}
	auto run_bind = [&]() {
		auto binder = Binder::CreateBinder(context);
		auto bound = binder->Bind(*stmts[0]);
		col_names.clear();
		col_types.clear();
		for (idx_t i = 0; i < bound.names.size() && i < bound.types.size(); i++) {
			col_names.push_back(duckdb_compat::Str(bound.names[i]));
			col_types.push_back(bound.types[i]);
		}
	};
	if (context.transaction.HasActiveTransaction()) {
		run_bind();
	} else {
		context.RunFunctionInTransaction(run_bind);
	}
	if (col_names.empty()) {
		throw InvalidInputException(DecideMsg(fn_name, "source query returned zero columns"));
	}
}

void ValidateAndResolveSource(ClientContext &context, const string &raw_source, const string &fn_name,
                              const string &side_label, string &source_sql_out, vector<string> &tables_out,
                              vector<string> &col_names_out, vector<LogicalType> &col_types_out,
                              DecideSqlRelation &matched_rel_out, bool &has_rel_out) {
	has_rel_out = false;
	string trimmed = TrimCopy(raw_source);
	if (trimmed.empty()) {
		throw InvalidInputException(
		    DecideMsg(fn_name, side_label + " cannot be empty", "pass a table/view name or a single SELECT query"));
	}

	vector<string> rel_parts;
	if (ParseRelationParts(trimmed, rel_parts)) {
		const string quoted_rel = BuildQuotedRelation(rel_parts);
		const string rel_sql = "SELECT * FROM " + quoted_rel;
		string bind_err;
		auto verified = VerifyDecideSqlBind(context, rel_sql, bind_err);
		if (!verified) {
			throw InvalidInputException(DecideMsg(fn_name, "invalid " + side_label + " '" + trimmed + "': " + bind_err,
			                                      "pass an existing table/view name or a single SELECT query"));
		}
		source_sql_out = rel_sql;
		tables_out.push_back(trimmed);
		ProbeSourceSchema(context, source_sql_out, fn_name, col_names_out, col_types_out);

		DecideSqlScope scope;
		if (rel_parts.size() == 3) {
			scope.catalog = rel_parts[0];
			scope.schema = rel_parts[1];
			scope.tables = {rel_parts[2]};
		} else if (rel_parts.size() == 2) {
			scope.schema = rel_parts[0];
			scope.tables = {rel_parts[1]};
		} else {
			scope.tables = {rel_parts[0]};
		}
		auto rels = DecideIntrospectCatalog(context, scope);
		if (rels.empty() && rel_parts.size() == 2) {
			DecideSqlScope cat_scope;
			cat_scope.catalog = rel_parts[0];
			cat_scope.tables = {rel_parts[1]};
			rels = DecideIntrospectCatalog(context, cat_scope);
		}
		if (!rels.empty()) {
			matched_rel_out = std::move(rels[0]);
			has_rel_out = true;
			if (StringUtil::CIEquals(matched_rel_out.catalog, "temp")) {
				throw InvalidInputException(DecideMsg(
				    fn_name,
				    "TEMP table '" + trimmed + "' is not visible to the separate read-only scan connection",
				    "COMMIT or materialize into a non-TEMP table first"));
			}
		}
		return;
	}

	// Single read-only SELECT_STATEMENT
	string bind_err;
	auto verified = VerifyDecideSqlBind(context, trimmed, bind_err);
	if (!verified) {
		throw InvalidInputException(
		    DecideMsg(fn_name, "invalid " + side_label + " SQL: " + bind_err,
		              "pass a single read-only SELECT query or a table/view name"));
	}
	source_sql_out = trimmed;
	ProbeSourceSchema(context, source_sql_out, fn_name, col_names_out, col_types_out);
}

idx_t FindColumnIndex(const vector<string> &col_names, const string &target) {
	for (idx_t i = 0; i < col_names.size(); i++) {
		if (StringUtil::CIEquals(col_names[i], target)) {
			return i;
		}
	}
	return DConstants::INVALID_INDEX;
}

vector<string> ParseStringListParam(const Value &val, const string &param_name, const string &fn_name) {
	if (val.IsNull()) {
		return {};
	}
	if (val.type().id() != LogicalTypeId::LIST) {
		throw InvalidInputException(
		    DecideMsg(fn_name, param_name + " must be a LIST(VARCHAR)", "pass e.g. " + param_name + " := ['col1', 'col2']"));
	}
	vector<string> out;
	for (const auto &el : ListValue::GetChildren(val)) {
		if (el.IsNull()) {
			continue;
		}
		string s = TrimCopy(el.ToString());
		if (!s.empty()) {
			out.push_back(std::move(s));
		}
	}
	return out;
}

void ResolveSideColumns(const string &fn_name, const string &side_label, const vector<string> &col_names,
                        const DecideSqlRelation &rel, bool has_rel, const vector<string> &explicit_cols,
                        string &id_col, idx_t &id_col_idx, vector<string> &selected_cols,
                        vector<idx_t> &selected_indices) {
	// 1. Resolve id_col (or auto-detect from catalog PRIMARY KEY)
	if (id_col.empty() && has_rel) {
		for (const auto &col : rel.columns) {
			if (col.is_pk) {
				id_col = col.name;
				break;
			}
		}
	}
	if (!id_col.empty()) {
		id_col_idx = FindColumnIndex(col_names, id_col);
		if (id_col_idx == DConstants::INVALID_INDEX) {
			throw InvalidInputException(
			    DecideMsg(fn_name, side_label + "_id_col '" + id_col + "' not found in " + side_label + " columns"));
		}
		id_col = col_names[id_col_idx];
	}

	// 2. Resolve descriptive cols
	selected_cols.clear();
	selected_indices.clear();
	if (!explicit_cols.empty()) {
		unordered_set<idx_t> seen;
		for (const auto &c : explicit_cols) {
			idx_t idx = FindColumnIndex(col_names, c);
			if (idx == DConstants::INVALID_INDEX) {
				throw InvalidInputException(
				    DecideMsg(fn_name, side_label + "_cols entry '" + c + "' not found in " + side_label + " columns"));
			}
			if (seen.insert(idx).second) {
				selected_cols.push_back(col_names[idx]);
				selected_indices.push_back(idx);
			}
		}
		return;
	}

	// Auto-select descriptive columns: prioritize string/ENUM/commented columns, excluding surrogate numeric PKs.
	if (has_rel) {
		for (const auto &col : rel.columns) {
			const bool is_surrogate_pk = col.is_pk && col.category == "numeric";
			if (is_surrogate_pk) {
				continue;
			}
			const bool is_descriptive =
			    col.category == "string" || !col.enum_values.empty() || !col.comment.empty();
			if (is_descriptive) {
				idx_t idx = FindColumnIndex(col_names, col.name);
				if (idx != DConstants::INVALID_INDEX) {
					selected_cols.push_back(col_names[idx]);
					selected_indices.push_back(idx);
				}
			}
		}
		if (selected_cols.empty()) {
			for (const auto &col : rel.columns) {
				if (!col.is_pk) {
					idx_t idx = FindColumnIndex(col_names, col.name);
					if (idx != DConstants::INVALID_INDEX) {
						selected_cols.push_back(col_names[idx]);
						selected_indices.push_back(idx);
					}
				}
			}
		}
	}

	if (selected_cols.empty()) {
		for (idx_t i = 0; i < col_names.size(); i++) {
			if (i != id_col_idx) {
				selected_cols.push_back(col_names[i]);
				selected_indices.push_back(i);
			}
		}
	}
	if (selected_cols.empty()) {
		for (idx_t i = 0; i < col_names.size(); i++) {
			selected_cols.push_back(col_names[i]);
			selected_indices.push_back(i);
		}
	}
}

// ASCII-fold + lowercase UTF-8 text, handling German umlauts (ä->ae, ö->oe, ü->ue, ß->ss)
// and common Latin-1 accented characters cleanly.
string FoldAsciiLower(const string &input) {
	string out;
	out.reserve(input.size() + 8);
	for (size_t i = 0; i < input.size(); i++) {
		unsigned char b = static_cast<unsigned char>(input[i]);
		if (b < 0x80) {
			if (std::isalnum(b)) {
				out.push_back(static_cast<char>(std::tolower(b)));
			} else {
				if (!out.empty() && out.back() != ' ') {
					out.push_back(' ');
				}
			}
			continue;
		}
		if (b == 0xC3 && i + 1 < input.size()) {
			unsigned char b2 = static_cast<unsigned char>(input[i + 1]);
			i++;
			switch (b2) {
			case 0x84: // Ä
			case 0xA4: // ä
				out += "ae";
				continue;
			case 0x96: // Ö
			case 0xB6: // ö
				out += "oe";
				continue;
			case 0x9C: // Ü
			case 0xBC: // ü
				out += "ue";
				continue;
			case 0x9F: // ß
				out += "ss";
				continue;
			case 0x80: case 0x81: case 0x82: case 0x83: case 0x85:
			case 0xA0: case 0xA1: case 0xA2: case 0xA3: case 0xA5:
				out.push_back('a');
				continue;
			case 0x87: case 0xA7:
				out.push_back('c');
				continue;
			case 0x88: case 0x89: case 0x8A: case 0x8B:
			case 0xA8: case 0xA9: case 0xAA: case 0xAB:
				out.push_back('e');
				continue;
			case 0x8C: case 0x8D: case 0x8E: case 0x8F:
			case 0xAC: case 0xAD: case 0xAE: case 0xAF:
				out.push_back('i');
				continue;
			case 0x91: case 0xB1:
				out.push_back('n');
				continue;
			case 0x92: case 0x93: case 0x94: case 0x95: case 0x98:
			case 0xB2: case 0xB3: case 0xB4: case 0xB5: case 0xB8:
				out.push_back('o');
				continue;
			case 0x99: case 0x9A: case 0x9B:
			case 0xB9: case 0xBA: case 0xBB:
				out.push_back('u');
				continue;
			case 0x9D: case 0xBD: case 0xBF:
				out.push_back('y');
				continue;
			default:
				break;
			}
		}
		if (!out.empty() && out.back() != ' ') {
			out.push_back(' ');
		}
	}
	while (!out.empty() && out.back() == ' ') {
		out.pop_back();
	}
	return out;
}

void BuildTokensAndTrigrams(const string &norm, vector<string> &tokens_out, vector<string> &trigrams_out) {
	tokens_out.clear();
	trigrams_out.clear();
	if (norm.empty()) {
		return;
	}

	// Sorted unique tokens
	size_t i = 0;
	while (i < norm.size()) {
		while (i < norm.size() && norm[i] == ' ') {
			i++;
		}
		size_t start = i;
		while (i < norm.size() && norm[i] != ' ') {
			i++;
		}
		if (i > start) {
			tokens_out.push_back(norm.substr(start, i - start));
		}
	}
	std::sort(tokens_out.begin(), tokens_out.end());
	tokens_out.erase(std::unique(tokens_out.begin(), tokens_out.end()), tokens_out.end());

	// Sorted unique padded 3-grams
	const string padded = " " + norm + " ";
	if (padded.size() >= 3) {
		trigrams_out.reserve(padded.size() - 2);
		for (size_t k = 0; k + 3 <= padded.size(); k++) {
			trigrams_out.push_back(padded.substr(k, 3));
		}
		std::sort(trigrams_out.begin(), trigrams_out.end());
		trigrams_out.erase(std::unique(trigrams_out.begin(), trigrams_out.end()), trigrams_out.end());
	}
}

double SortedJaccard(const vector<string> &a, const vector<string> &b) {
	if (a.empty() && b.empty()) {
		return 0.0;
	}
	size_t ia = 0;
	size_t ib = 0;
	size_t inter = 0;
	while (ia < a.size() && ib < b.size()) {
		if (a[ia] == b[ib]) {
			inter++;
			ia++;
			ib++;
		} else if (a[ia] < b[ib]) {
			ia++;
		} else {
			ib++;
		}
	}
	const size_t uni = a.size() + b.size() - inter;
	return uni > 0 ? static_cast<double>(inter) / static_cast<double>(uni) : 0.0;
}

double ComputeLexicalScore(const LoadedRow &left, const LoadedRow &right) {
	const double tok_j = SortedJaccard(left.tokens, right.tokens);
	const double tri_j = SortedJaccard(left.trigrams, right.trigrams);
	return 0.6 * tri_j + 0.4 * tok_j;
}

void AppendRowJsonFields(duckdb_yyjson::yyjson_mut_doc *doc, duckdb_yyjson::yyjson_mut_val *obj,
                         const vector<string> &cols, const vector<idx_t> &col_indices, DataChunk &chunk, idx_t row_idx) {
	using namespace duckdb_yyjson;
	unordered_map<string, int> key_counts;
	for (size_t i = 0; i < cols.size(); i++) {
		const idx_t ci = col_indices[i];
		if (ci >= chunk.ColumnCount()) {
			continue;
		}
		Value v = chunk.GetValue(ci, row_idx);
		if (v.IsNull()) {
			continue;
		}
		string key = cols[i];
		auto it = key_counts.find(key);
		if (it != key_counts.end()) {
			it->second++;
			key += "_" + std::to_string(it->second);
		} else {
			key_counts.emplace(key, 1);
		}
		const string s = TruncateUtf8(v.ToString(), MAX_STATE_FIELD_BYTES);
		yyjson_mut_obj_add(obj, yyjson_mut_strcpy(doc, key.c_str()), yyjson_mut_strcpy(doc, s.c_str()));
	}
}

string FormatSingleRowJson(const vector<string> &cols, const vector<idx_t> &col_indices, DataChunk &chunk,
                           idx_t row_idx) {
	using namespace duckdb_yyjson;
	yyjson_mut_doc *doc = yyjson_mut_doc_new(nullptr);
	auto *root = yyjson_mut_obj(doc);
	yyjson_mut_doc_set_root(doc, root);
	AppendRowJsonFields(doc, root, cols, col_indices, chunk, row_idx);
	char *raw = yyjson_mut_write(doc, 0, nullptr);
	string out = raw ? string(raw) : string("{}");
	if (raw) {
		free(raw);
	}
	yyjson_mut_doc_free(doc);
	return out;
}

string BuildPairJson(const string &left_row_json, const string &right_row_json) {
	return "{\"left\":" + left_row_json + ",\"right\":" + right_row_json + "}";
}

string FormatRowJsonAsText(const string &row_json) {
	using namespace duckdb_yyjson;
	yyjson_doc *doc = yyjson_read(row_json.c_str(), row_json.size(), 0);
	if (!doc) {
		return row_json;
	}
	yyjson_val *root = yyjson_doc_get_root(doc);
	string out;
	if (root && yyjson_is_obj(root)) {
		yyjson_obj_iter iter;
		yyjson_obj_iter_init(root, &iter);
		yyjson_val *key = nullptr;
		while ((key = yyjson_obj_iter_next(&iter)) != nullptr) {
			yyjson_val *val = yyjson_obj_iter_get_val(key);
			if (!val || yyjson_is_null(val)) {
				continue;
			}
			if (!out.empty()) {
				out += ", ";
			}
			if (yyjson_is_str(val)) {
				out += yyjson_get_str(val);
			} else {
				char *raw = yyjson_val_write(val, 0, nullptr);
				if (raw) {
					out += raw;
					free(raw);
				}
			}
		}
	}
	yyjson_doc_free(doc);
	return out.empty() ? row_json : out;
}

string BuildPairText(const string &left_row_json, const string &right_row_json) {
	return "Left: " + FormatRowJsonAsText(left_row_json) + ". Right: " + FormatRowJsonAsText(right_row_json) + ".";
}

vector<LoadedRow> LoadSideRows(Connection &conn, const string &source_sql, const string &fn_name,
                               const string &side_label, idx_t id_col_idx, const vector<string> &cols,
                               const vector<idx_t> &col_indices, const vector<idx_t> &block_indices) {
	auto res = conn.Query(source_sql);
	if (!res || res->HasError()) {
		const string err = res ? res->GetError() : "unknown query error";
		if (err.find("does not exist") != string::npos || err.find("Catalog Error") != string::npos) {
			throw InvalidInputException(DecideMsg(
			    fn_name, "failed to read " + side_label + ": " + err,
			    "TEMP tables and uncommitted transaction tables are not visible to a separate read-only scan "
			    "connection; COMMIT or materialize into a non-TEMP table first"));
		}
		throw InvalidInputException(DecideMsg(fn_name, "failed to read " + side_label + ": " + err));
	}

	vector<LoadedRow> rows;
	idx_t row_num = 0;
	while (true) {
		auto chunk = res->Fetch();
		if (!chunk || chunk->size() == 0) {
			break;
		}
		for (idx_t r = 0; r < chunk->size(); r++) {
			row_num++;
			LoadedRow lr;
			if (id_col_idx != DConstants::INVALID_INDEX && id_col_idx < chunk->ColumnCount()) {
				Value idv = chunk->GetValue(id_col_idx, r);
				lr.id = idv.IsNull() ? "NULL" : idv.ToString();
			} else {
				lr.id = std::to_string(row_num);
			}

			if (!block_indices.empty()) {
				for (size_t bi = 0; bi < block_indices.size(); bi++) {
					if (bi > 0) {
						lr.block_key.push_back('\x1f');
					}
					idx_t ci = block_indices[bi];
					if (ci < chunk->ColumnCount()) {
						Value bv = chunk->GetValue(ci, r);
						if (!bv.IsNull()) {
							lr.block_key += FoldAsciiLower(bv.ToString());
						}
					}
				}
			}

			lr.row_json = FormatSingleRowJson(cols, col_indices, *chunk, r);

			string combined;
			for (size_t i = 0; i < col_indices.size(); i++) {
				idx_t ci = col_indices[i];
				if (ci < chunk->ColumnCount()) {
					Value v = chunk->GetValue(ci, r);
					if (!v.IsNull()) {
						if (!combined.empty()) {
							combined.push_back(' ');
						}
						combined += v.ToString();
					}
				}
			}
			lr.lexical_norm = FoldAsciiLower(combined);
			BuildTokensAndTrigrams(lr.lexical_norm, lr.tokens, lr.trigrams);
			rows.push_back(std::move(lr));
		}
	}
	return rows;
}

// Exact Kuhn-Munkres (Hungarian) maximum-weight bipartite matching on a rectangular
// n_rows x n_cols weight matrix (missing/forbidden edges have weight < 0).
// Returns matched column index per row, or -1 if unmatched.
vector<int64_t> SolveHungarianMaxWeight(const vector<vector<double>> &weights) {
	const idx_t n_rows = weights.size();
	if (n_rows == 0) {
		return {};
	}
	const idx_t n_cols = weights[0].size();
	if (n_cols == 0) {
		return vector<int64_t>(n_rows, -1);
	}

	// Ensure rows <= cols by transposing if necessary
	const bool transposed = n_rows > n_cols;
	const idx_t R = transposed ? n_cols : n_rows;
	const idx_t C = transposed ? n_rows : n_cols;

	// Build 1-indexed cost matrix for minimization: cost[i][j] = -weight (or large penalty for forbidden)
	constexpr double FORBIDDEN_COST = 1e9;
	vector<vector<double>> cost(R + 1, vector<double>(C + 1, FORBIDDEN_COST));
	for (idx_t i = 0; i < R; i++) {
		for (idx_t j = 0; j < C; j++) {
			const double w = transposed ? weights[j][i] : weights[i][j];
			if (std::isfinite(w) && w >= 0.0) {
				cost[i + 1][j + 1] = -w;
			}
		}
	}

	vector<double> u(R + 1, 0.0);
	vector<double> v(C + 1, 0.0);
	vector<idx_t> p(C + 1, 0);
	vector<idx_t> way(C + 1, 0);

	for (idx_t i = 1; i <= R; i++) {
		p[0] = i;
		idx_t j0 = 0;
		vector<double> minv(C + 1, std::numeric_limits<double>::infinity());
		vector<bool> used(C + 1, false);
		do {
			used[j0] = true;
			const idx_t i0 = p[j0];
			double delta = std::numeric_limits<double>::infinity();
			idx_t j1 = 0;
			for (idx_t j = 1; j <= C; j++) {
				if (!used[j]) {
					const double cur = cost[i0][j] - u[i0] - v[j];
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
			for (idx_t j = 0; j <= C; j++) {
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
			const idx_t j1 = way[j0];
			p[j0] = p[j1];
			j0 = j1;
		} while (j0 != 0);
	}

	vector<int64_t> row_to_col(n_rows, -1);
	for (idx_t j = 1; j <= C; j++) {
		if (p[j] != 0) {
			const idx_t r_idx = p[j] - 1;
			const idx_t c_idx = j - 1;
			const double w = transposed ? weights[c_idx][r_idx] : weights[r_idx][c_idx];
			if (std::isfinite(w) && w >= 0.0) {
				if (transposed) {
					row_to_col[c_idx] = static_cast<int64_t>(r_idx);
				} else {
					row_to_col[r_idx] = static_cast<int64_t>(c_idx);
				}
			}
		}
	}
	return row_to_col;
}

unique_ptr<FunctionData> DecideJoinBind(ClientContext &context, TableFunctionBindInput &input,
                                        vector<LogicalType> &return_types, duckdb_compat::BindNames &names) {
	const char *fn_name = "decide_join";
	auto data = make_uniq<DecideJoinBindData>();

	if (input.inputs.size() < 3 || input.inputs[0].IsNull() || input.inputs[1].IsNull() ||
	    input.inputs[2].IsNull()) {
		throw InvalidInputException(DecideMsg(
		    fn_name, "left_source, right_source, and criterion are required and cannot be NULL",
		    "call decide_join('left_tbl', 'right_tbl', 'Same entity')"));
	}

	data->left_raw = input.inputs[0].ToString();
	data->right_raw = input.inputs[1].ToString();
	data->criterion = TrimCopy(input.inputs[2].ToString());
	if (data->criterion.empty()) {
		throw InvalidInputException(DecideMsg(fn_name, "criterion cannot be empty"));
	}

	vector<string> explicit_left_cols;
	vector<string> explicit_right_cols;

	for (const auto &kv : input.named_parameters) {
		if (kv.second.IsNull()) {
			continue;
		}
		const string pname = duckdb_compat::Str(kv.first);
		if (StringUtil::CIEquals(pname, "left_cols")) {
			explicit_left_cols = ParseStringListParam(kv.second, "left_cols", fn_name);
		} else if (StringUtil::CIEquals(pname, "right_cols")) {
			explicit_right_cols = ParseStringListParam(kv.second, "right_cols", fn_name);
		} else if (StringUtil::CIEquals(pname, "left_id_col")) {
			data->left_id_col = TrimCopy(kv.second.ToString());
		} else if (StringUtil::CIEquals(pname, "right_id_col")) {
			data->right_id_col = TrimCopy(kv.second.ToString());
		} else if (StringUtil::CIEquals(pname, "block_on")) {
			data->block_on = ParseStringListParam(kv.second, "block_on", fn_name);
		} else if (StringUtil::CIEquals(pname, "top_k")) {
			data->top_k = kv.second.GetValue<int64_t>();
		} else if (StringUtil::CIEquals(pname, "threshold")) {
			data->threshold = kv.second.GetValue<double>();
		} else if (StringUtil::CIEquals(pname, "review_threshold")) {
			data->review_threshold = kv.second.GetValue<double>();
		} else if (StringUtil::CIEquals(pname, "max_pairs")) {
			data->max_pairs = kv.second.GetValue<int64_t>();
		} else if (StringUtil::CIEquals(pname, "one_to_one")) {
			data->one_to_one = BooleanValue::Get(kv.second);
		} else if (StringUtil::CIEquals(pname, "include_unmatched")) {
			data->include_unmatched = BooleanValue::Get(kv.second);
		} else if (StringUtil::CIEquals(pname, "model")) {
			data->model = TrimCopy(kv.second.ToString());
			data->model_from_setting = data->model.empty();
		} else if (StringUtil::CIEquals(pname, "local_only")) {
			data->local_only = BooleanValue::Get(kv.second);
		}
	}

	if (data->top_k < MIN_TOP_K || data->top_k > MAX_TOP_K) {
		throw InvalidInputException(
		    DecideMsg(fn_name, "top_k must be between 1 and 50", "pass e.g. top_k := 5"));
	}
	if (!std::isfinite(data->threshold) || !std::isfinite(data->review_threshold) ||
	    data->review_threshold <= 0.0 || data->review_threshold > data->threshold || data->threshold >= 1.0) {
		throw InvalidInputException(
		    DecideMsg(fn_name, "thresholds must satisfy 0 < review_threshold <= threshold < 1",
		              "pass e.g. threshold := 0.80, review_threshold := 0.55"));
	}
	if (data->max_pairs < 1) {
		throw InvalidInputException(DecideMsg(fn_name, "max_pairs must be >= 1"));
	}

	if (data->model.empty()) {
		data->model = DecideDefaultModel(context);
		data->model_from_setting = true;
	}
	try {
		auto entry = DecideResolveModel(context, fn_name, data->model, data->model_from_setting, data->local_only);
		data->provider = entry.provider;
	} catch (...) {
		// Leave provider as "unresolved" for EXPLAIN if model/remote resolution is deferred or fails
	}

	vector<string> dummy_tables;
	DecideSqlRelation left_rel;
	bool has_left_rel = false;
	ValidateAndResolveSource(context, data->left_raw, fn_name, "left_source", data->left_sql, dummy_tables,
	                         data->left_col_names, data->left_col_types, left_rel, has_left_rel);

	DecideSqlRelation right_rel;
	bool has_right_rel = false;
	ValidateAndResolveSource(context, data->right_raw, fn_name, "right_source", data->right_sql, dummy_tables,
	                         data->right_col_names, data->right_col_types, right_rel, has_right_rel);

	ResolveSideColumns(fn_name, "left", data->left_col_names, left_rel, has_left_rel, explicit_left_cols,
	                   data->left_id_col, data->left_id_col_idx, data->left_cols, data->left_col_indices);
	ResolveSideColumns(fn_name, "right", data->right_col_names, right_rel, has_right_rel, explicit_right_cols,
	                   data->right_id_col, data->right_id_col_idx, data->right_cols, data->right_col_indices);

	for (auto &bcol : data->block_on) {
		idx_t li = FindColumnIndex(data->left_col_names, bcol);
		if (li == DConstants::INVALID_INDEX) {
			throw InvalidInputException(
			    DecideMsg(fn_name, "block_on column '" + bcol + "' not found in left_source"));
		}
		idx_t ri = FindColumnIndex(data->right_col_names, bcol);
		if (ri == DConstants::INVALID_INDEX) {
			throw InvalidInputException(
			    DecideMsg(fn_name, "block_on column '" + bcol + "' not found in right_source"));
		}
		bcol = data->left_col_names[li];
		data->left_block_indices.push_back(li);
		data->right_block_indices.push_back(ri);
	}

	names.emplace_back("left_id");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("right_id");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("left_row");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("right_row");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("match_p");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("match_status");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("lexical_score");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("candidate_rank");
	return_types.emplace_back(LogicalType::INTEGER);

	return std::move(data);
}

unique_ptr<GlobalTableFunctionState> DecideJoinInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
	const auto &bind = input.bind_data->Cast<DecideJoinBindData>();
	auto gstate = make_uniq<DecideJoinGlobalState>();
	gstate->entry = DecideResolveModel(context, "decide_join", bind.model, bind.model_from_setting, bind.local_only);
	return std::move(gstate);
}

void ExecuteJoin(ClientContext &context, const DecideJoinBindData &bind, DecideJoinGlobalState &gstate) {
	const char *fn_name = "decide_join";
	if (!context.db) {
		throw InvalidInputException(DecideMsg(fn_name, "no database instance available"));
	}

	Connection conn(*context.db);
	auto left_rows = LoadSideRows(conn, bind.left_sql, fn_name, "left_source", bind.left_id_col_idx, bind.left_cols,
	                              bind.left_col_indices, bind.left_block_indices);
	auto right_rows = LoadSideRows(conn, bind.right_sql, fn_name, "right_source", bind.right_id_col_idx,
	                               bind.right_cols, bind.right_col_indices, bind.right_block_indices);

	if (left_rows.empty()) {
		gstate.scan_finished.store(true, std::memory_order_relaxed);
		return;
	}

	// Stage 1: Blocking & Lexical Candidate Shortlist
	unordered_map<string, vector<idx_t>> right_blocks;
	if (!bind.block_on.empty()) {
		for (idx_t ri = 0; ri < right_rows.size(); ri++) {
			right_blocks[right_rows[ri].block_key].push_back(ri);
		}
	}

	vector<CandidatePair> candidates;
	vector<vector<idx_t>> left_to_cands(left_rows.size());

	for (idx_t li = 0; li < left_rows.size(); li++) {
		vector<std::pair<double, idx_t>> scored;
		if (!bind.block_on.empty()) {
			auto it = right_blocks.find(left_rows[li].block_key);
			if (it != right_blocks.end()) {
				scored.reserve(it->second.size());
				for (idx_t ri : it->second) {
					scored.emplace_back(ComputeLexicalScore(left_rows[li], right_rows[ri]), ri);
				}
			}
		} else {
			scored.reserve(right_rows.size());
			for (idx_t ri = 0; ri < right_rows.size(); ri++) {
				scored.emplace_back(ComputeLexicalScore(left_rows[li], right_rows[ri]), ri);
			}
		}

		if (scored.empty()) {
			continue;
		}

		const idx_t keep = std::min<idx_t>(static_cast<idx_t>(bind.top_k), scored.size());
		std::partial_sort(scored.begin(), scored.begin() + keep, scored.end(),
		                  [](const std::pair<double, idx_t> &a, const std::pair<double, idx_t> &b) {
			                  if (a.first != b.first) {
				                  return a.first > b.first;
			                  }
			                  return a.second < b.second;
		                  });

		for (idx_t k = 0; k < keep; k++) {
			if (candidates.size() >= static_cast<size_t>(bind.max_pairs)) {
				throw InvalidInputException(DecideMsg(
				    fn_name,
				    "candidate pairs exceed max_pairs (" + std::to_string(bind.max_pairs) + ")",
				    "add block_on := [...], lower top_k, filter inputs, or raise max_pairs := ..."));
			}
			CandidatePair cp;
			cp.left_idx = li;
			cp.right_idx = scored[k].second;
			cp.lexical_score = scored[k].first;
			cp.candidate_rank = static_cast<int32_t>(k + 1);
			left_to_cands[li].push_back(candidates.size());
			candidates.push_back(std::move(cp));
		}
	}

	gstate.total_pairs.store(candidates.size(), std::memory_order_relaxed);

	// Stage 2: Chunked Batched Pairwise Calibrated Reranking
	for (idx_t offset = 0; offset < candidates.size(); offset += EVAL_BATCH_CHUNK_SIZE) {
		const idx_t count = std::min<idx_t>(EVAL_BATCH_CHUNK_SIZE, candidates.size() - offset);
		vector<DecideBatchRequest> requests;
		requests.reserve(count);

		for (idx_t i = 0; i < count; i++) {
			const auto &cp = candidates[offset + i];
			DecideBatchRequest breq;
			breq.entry = gstate.entry;
			const bool is_local_nli = StringUtil::CIEquals(gstate.entry.provider, "local");
			breq.state = is_local_nli ? BuildPairText(left_rows[cp.left_idx].row_json, right_rows[cp.right_idx].row_json)
			                          : BuildPairJson(left_rows[cp.left_idx].row_json, right_rows[cp.right_idx].row_json);
			breq.local_only = bind.local_only;
			breq.ids_are_numbers = true;

			DecideQuestion dq;
			dq.id = "p" + std::to_string(offset + i);
			dq.kind = "noul";
			dq.instruction = bind.criterion;
			breq.questions.push_back(std::move(dq));
			requests.push_back(std::move(breq));
		}

		vector<vector<DecideAnswer>> answers;
		{
			DecideScopedStats stats_scope(&gstate.stats);
			answers = DecideEvaluateBatch(context, requests, fn_name);
		}

		if (answers.size() != count) {
			throw InvalidInputException(DecideMsg(
			    fn_name,
			    "model '" + bind.model + "' (provider '" + gstate.entry.provider + "') returned " +
			        std::to_string(answers.size()) + " response(s) for " + std::to_string(count) + " candidate pair(s)"));
		}

		for (idx_t i = 0; i < count; i++) {
			if (answers[i].empty()) {
				throw InvalidInputException(DecideMsg(
				    fn_name,
				    "model '" + bind.model + "' (provider '" + gstate.entry.provider +
				        "') returned empty answer list for candidate pair " + std::to_string(offset + i)));
			}
			auto &cp = candidates[offset + i];
			const auto &ans = answers[i][0];
			const bool has_p = !ans.refused && std::isfinite(ans.probability);
			cp.has_match_p = has_p;
			cp.match_p = has_p ? ans.probability : std::numeric_limits<double>::quiet_NaN();
			if (!has_p) {
				cp.match_status = "review";
			} else if (cp.match_p >= bind.threshold) {
				cp.match_status = "match";
			} else if (cp.match_p >= bind.review_threshold) {
				cp.match_status = "review";
			} else {
				cp.match_status = "no_match";
			}
		}
		gstate.pairs_scored.fetch_add(count, std::memory_order_relaxed);
	}

	// Optional 1:1 Hungarian assignment
	if (bind.one_to_one && !candidates.empty()) {
		vector<idx_t> active_lefts;
		unordered_map<idx_t, idx_t> left_map;
		vector<idx_t> active_rights;
		unordered_map<idx_t, idx_t> right_map;

		for (const auto &cp : candidates) {
			// Only include eligible pairs (match, review, or refusal); exclude no_match to avoid
			// forcing true matches onto low-probability edges in unbalanced blocks.
			if (cp.has_match_p && cp.match_p < bind.review_threshold) {
				continue;
			}
			if (left_map.find(cp.left_idx) == left_map.end()) {
				left_map[cp.left_idx] = active_lefts.size();
				active_lefts.push_back(cp.left_idx);
			}
			if (right_map.find(cp.right_idx) == right_map.end()) {
				right_map[cp.right_idx] = active_rights.size();
				active_rights.push_back(cp.right_idx);
			}
		}

		const idx_t R_active = active_lefts.size();
		const idx_t C_real = active_rights.size();
		if (R_active > 0 && C_real > 0) {
			// Widen with R_active dedicated per-row unmatched dummy columns of weight 0.0
			vector<vector<double>> weights(R_active, vector<double>(C_real + R_active, -1.0));
			vector<vector<idx_t>> pair_idx_matrix(R_active, vector<idx_t>(C_real, DConstants::INVALID_INDEX));
			for (idx_t lr = 0; lr < R_active; lr++) {
				weights[lr][C_real + lr] = 0.0;
			}
			for (idx_t ci = 0; ci < candidates.size(); ci++) {
				const auto &cp = candidates[ci];
				if (cp.has_match_p && cp.match_p < bind.review_threshold) {
					continue;
				}
				const idx_t lr = left_map[cp.left_idx];
				const idx_t rr = right_map[cp.right_idx];
				// Tiny lexical tie-breaker so semantic match_p always dominates; refused pairs get a small positive sentinel
				const double score =
				    cp.has_match_p ? (cp.match_p + 1e-5 * cp.lexical_score) : (1e-3 + 1e-6 * cp.lexical_score);
				if (score > weights[lr][rr]) {
					weights[lr][rr] = score;
					pair_idx_matrix[lr][rr] = ci;
				}
			}

			auto assigned = SolveHungarianMaxWeight(weights);
			for (idx_t lr = 0; lr < assigned.size(); lr++) {
				if (assigned[lr] >= 0 && static_cast<idx_t>(assigned[lr]) < C_real) {
					const idx_t rr = static_cast<idx_t>(assigned[lr]);
					const idx_t ci = pair_idx_matrix[lr][rr];
					if (ci != DConstants::INVALID_INDEX) {
						candidates[ci].emit = true;
					}
				}
			}
		}
	} else {
		for (auto &cp : candidates) {
			if (!cp.has_match_p || cp.match_p >= bind.review_threshold) {
				cp.emit = true;
			}
		}
	}

	// Materialize emitted rows in deterministic left-row, candidate_rank order
	for (idx_t li = 0; li < left_rows.size(); li++) {
		bool emitted_any = false;
		for (idx_t ci : left_to_cands[li]) {
			const auto &cp = candidates[ci];
			if (!cp.emit) {
				continue;
			}
			DecideJoinRowOut out;
			out.left_id = left_rows[li].id;
			out.right_id = right_rows[cp.right_idx].id;
			out.has_right = true;
			out.left_row = left_rows[li].row_json;
			out.right_row = right_rows[cp.right_idx].row_json;
			out.match_p = cp.match_p;
			out.has_match_p = cp.has_match_p;
			out.match_status = cp.match_status;
			out.lexical_score = cp.lexical_score;
			out.candidate_rank = cp.candidate_rank;
			gstate.output_rows.push_back(std::move(out));
			emitted_any = true;
		}

		if (!emitted_any && bind.include_unmatched) {
			DecideJoinRowOut out;
			out.left_id = left_rows[li].id;
			out.left_row = left_rows[li].row_json;
			if (!left_to_cands[li].empty()) {
				// Pick top-1 candidate (candidate_rank == 1)
				const auto &cp = candidates[left_to_cands[li][0]];
				out.right_id = right_rows[cp.right_idx].id;
				out.has_right = true;
				out.right_row = right_rows[cp.right_idx].row_json;
				out.match_p = cp.match_p;
				out.has_match_p = cp.has_match_p;
				out.match_status = cp.match_status;
				out.lexical_score = cp.lexical_score;
				out.candidate_rank = cp.candidate_rank;
			} else {
				out.has_right = false;
				out.has_match_p = false;
				out.match_status = "no_match";
				out.lexical_score = 0.0;
				out.candidate_rank = 0;
			}
			gstate.output_rows.push_back(std::move(out));
		}
	}

	gstate.scan_finished.store(true, std::memory_order_relaxed);
}

void DecideJoinScan(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	const auto &bind = data.bind_data->Cast<DecideJoinBindData>();
	auto &gstate = data.global_state->Cast<DecideJoinGlobalState>();

	if (!gstate.computed) {
		ExecuteJoin(context, bind, gstate);
		gstate.computed = true;
	}

	idx_t out_count = 0;
	while (gstate.output_offset < gstate.output_rows.size() && out_count < STANDARD_VECTOR_SIZE) {
		const auto &r = gstate.output_rows[gstate.output_offset];
		output.SetValue(0, out_count, Value(r.left_id));
		output.SetValue(1, out_count, r.has_right ? Value(r.right_id) : Value(LogicalType::VARCHAR));
		output.SetValue(2, out_count, Value(r.left_row));
		output.SetValue(3, out_count, r.has_right ? Value(r.right_row) : Value(LogicalType::VARCHAR));
		output.SetValue(4, out_count, r.has_match_p ? Value::DOUBLE(r.match_p) : Value(LogicalType::DOUBLE));
		output.SetValue(5, out_count, Value(r.match_status));
		output.SetValue(6, out_count, Value::DOUBLE(r.lexical_score));
		output.SetValue(7, out_count, Value::INTEGER(r.candidate_rank));
		gstate.output_offset++;
		out_count++;
	}
	duckdb_compat::SetChildCardinality(output, out_count);
}

InsertionOrderPreservingMap<string> DecideJoinToString(TableFunctionToStringInput &input) {
	InsertionOrderPreservingMap<string> result;
	if (!input.bind_data) {
		return result;
	}
	const auto &bind = input.bind_data->Cast<DecideJoinBindData>();
	result["Model"] = bind.model.empty() ? string("(default)") : bind.model;
	result["Provider/Device"] = bind.provider.empty() ? string("(unresolved)") : bind.provider;
	result["Local Only"] = bind.local_only ? string("true") : string("false");
	result["Left"] = bind.left_raw;
	result["Right"] = bind.right_raw;
	string block_str;
	for (size_t i = 0; i < bind.block_on.size(); i++) {
		if (i > 0) {
			block_str += ", ";
		}
		block_str += bind.block_on[i];
	}
	result["Block On"] = block_str.empty() ? string("(none)") : block_str;
	result["Top K"] = std::to_string(bind.top_k);
	result["Max Pairs"] = std::to_string(bind.max_pairs);
	result["Plan Calls"] = "0 (deferred to scan)";
	return result;
}

#if defined(__has_include) && __has_include("duckdb/main/profiler/profiling_node.hpp")
void DecideJoinGetMetrics(TableFunctionGetMetricsInput &input) {
	if (!input.global_state) {
		return;
	}
	const auto &gstate = input.global_state->Cast<DecideJoinGlobalState>();
	PopulateDecideExplainMetrics(input.operator_metrics, gstate.stats.Summary());
}
#endif

double DecideJoinProgress(ClientContext &context, const FunctionData *bind_data,
                          const GlobalTableFunctionState *global_state) {
	(void)context;
	(void)bind_data;
	if (!global_state) {
		return -1.0;
	}
	const auto &gstate = global_state->Cast<DecideJoinGlobalState>();
	if (gstate.scan_finished.load(std::memory_order_relaxed)) {
		return 100.0;
	}
	const idx_t total = gstate.total_pairs.load(std::memory_order_relaxed);
	if (total == 0) {
		return 0.0;
	}
	const double pct =
	    (100.0 * static_cast<double>(gstate.pairs_scored.load(std::memory_order_relaxed))) / static_cast<double>(total);
	return std::min(99.0, std::max(0.0, pct));
}

template <class FN>
auto JoinGetFnNameImpl(const FN &fn, int) -> decltype(duckdb_compat::Str(fn.FunctionName())) {
	return duckdb_compat::Str(fn.FunctionName());
}
template <class FN>
string JoinGetFnNameImpl(const FN &fn, long) {
	return duckdb_compat::Str(fn.function_name);
}
string JoinGetFnName(const FunctionExpression &fn) {
	return JoinGetFnNameImpl(fn, 0);
}

template <class FN>
auto JoinGetFnChildrenImpl(const FN &fn, int) -> decltype(fn.Children()) {
	return fn.Children();
}
template <class FN>
auto JoinGetFnChildrenImpl(const FN &fn, long) -> decltype((fn.children)) {
	return fn.children;
}
auto JoinGetFnChildren(const FunctionExpression &fn) -> decltype(JoinGetFnChildrenImpl(fn, 0)) {
	return JoinGetFnChildrenImpl(fn, 0);
}

template <class CE>
auto JoinGetConstValueImpl(const CE &ce, int) -> decltype(ce.GetLiteral().ToValue()) {
	return ce.GetLiteral().ToValue();
}
template <class CE>
auto JoinGetConstValueImpl(const CE &ce, long) -> decltype(ce.value) {
	return ce.value;
}
Value JoinGetConstValue(const ConstantExpression &ce) {
	return JoinGetConstValueImpl(ce, 0);
}

const ParsedExpression &JoinDerefExpr(const ParsedExpression &e) {
	return e;
}
const ParsedExpression &JoinDerefExpr(const unique_ptr<ParsedExpression> &e) {
	return *e;
}

string FormatStringListSql(const vector<string> &items) {
	string out = "[";
	for (size_t i = 0; i < items.size(); i++) {
		if (i > 0) {
			out += ", ";
		}
		out += "'" + EscapeSqlLiteral(items[i]) + "'";
	}
	out += "]";
	return out;
}

} // namespace

bool TryResolveDecideJoinSql(ClientContext &context, const string &raw_sql, string &resolved_sql_out,
                             vector<string> &tables_out, string &error_out) {
	try {
		auto stmts = duckdb_compat::ParseStatements(context, raw_sql);
		if (stmts.size() != 1 || stmts[0]->type != StatementType::SELECT_STATEMENT) {
			return false;
		}
		auto &stmt = stmts[0]->Cast<SelectStatement>();
		if (!stmt.node || stmt.node->type != QueryNodeType::SELECT_NODE) {
			return false;
		}
		auto &sn = stmt.node->Cast<SelectNode>();
		if (!sn.from_table || sn.from_table->type != TableReferenceType::TABLE_FUNCTION) {
			return false;
		}
		auto &tfr = sn.from_table->Cast<TableFunctionRef>();
		if (!tfr.function || tfr.function->GetExpressionType() != ExpressionType::FUNCTION) {
			return false;
		}
		const auto &fn = tfr.function->Cast<FunctionExpression>();
		const string fn_name = StringUtil::Lower(JoinGetFnName(fn));
		if (fn_name != "anofox_decide_join" && fn_name != "decide_join") {
			return false;
		}

		string left_raw;
		string right_raw;
		string criterion_raw;
		bool has_left_id = false;
		bool has_right_id = false;
		bool has_left_cols = false;
		bool has_right_cols = false;
		vector<string> named_args_sql;
		idx_t positional_idx = 0;

		for (const auto &ch_raw : JoinGetFnChildren(fn)) {
			const auto &ch = JoinDerefExpr(ch_raw);
			const string ch_alias = duckdb_compat::Str(ch.GetAlias());
			if (!ch_alias.empty()) {
				if (StringUtil::CIEquals(ch_alias, "left_id_col")) {
					has_left_id = true;
				} else if (StringUtil::CIEquals(ch_alias, "right_id_col")) {
					has_right_id = true;
				} else if (StringUtil::CIEquals(ch_alias, "left_cols")) {
					has_left_cols = true;
				} else if (StringUtil::CIEquals(ch_alias, "right_cols")) {
					has_right_cols = true;
				}
				named_args_sql.push_back(ch_alias + " := " + ch.ToString());
				continue;
			}
			if (ch.GetExpressionType() == ExpressionType::VALUE_CONSTANT) {
				const Value cv = JoinGetConstValue(ch.Cast<ConstantExpression>());
				if (!cv.IsNull()) {
					if (positional_idx == 0) {
						left_raw = cv.ToString();
					} else if (positional_idx == 1) {
						right_raw = cv.ToString();
					} else if (positional_idx == 2) {
						criterion_raw = cv.ToString();
					}
				}
			}
			positional_idx++;
		}

		if (left_raw.empty() || right_raw.empty() || criterion_raw.empty()) {
			return false;
		}

		string left_sql;
		vector<string> left_col_names;
		vector<LogicalType> left_col_types;
		DecideSqlRelation left_rel;
		bool has_left_rel = false;
		ValidateAndResolveSource(context, left_raw, fn_name, "left_source", left_sql, tables_out, left_col_names,
		                         left_col_types, left_rel, has_left_rel);

		string right_sql;
		vector<string> right_col_names;
		vector<LogicalType> right_col_types;
		DecideSqlRelation right_rel;
		bool has_right_rel = false;
		ValidateAndResolveSource(context, right_raw, fn_name, "right_source", right_sql, tables_out, right_col_names,
		                         right_col_types, right_rel, has_right_rel);

		string left_id_col;
		idx_t left_id_idx = DConstants::INVALID_INDEX;
		vector<string> left_cols;
		vector<idx_t> left_col_indices;
		ResolveSideColumns(fn_name, "left", left_col_names, left_rel, has_left_rel, {}, left_id_col, left_id_idx,
		                   left_cols, left_col_indices);

		string right_id_col;
		idx_t right_id_idx = DConstants::INVALID_INDEX;
		vector<string> right_cols;
		vector<idx_t> right_col_indices;
		ResolveSideColumns(fn_name, "right", right_col_names, right_rel, has_right_rel, {}, right_id_col,
		                   right_id_idx, right_cols, right_col_indices);

		vector<string> resolved_args;
		resolved_args.push_back("'" + EscapeSqlLiteral(left_raw) + "'");
		resolved_args.push_back("'" + EscapeSqlLiteral(right_raw) + "'");
		resolved_args.push_back("'" + EscapeSqlLiteral(criterion_raw) + "'");
		if (!has_left_id && !left_id_col.empty()) {
			resolved_args.push_back("left_id_col := '" + EscapeSqlLiteral(left_id_col) + "'");
		}
		if (!has_right_id && !right_id_col.empty()) {
			resolved_args.push_back("right_id_col := '" + EscapeSqlLiteral(right_id_col) + "'");
		}
		if (!has_left_cols && !left_cols.empty()) {
			resolved_args.push_back("left_cols := " + FormatStringListSql(left_cols));
		}
		if (!has_right_cols && !right_cols.empty()) {
			resolved_args.push_back("right_cols := " + FormatStringListSql(right_cols));
		}
		for (const auto &na : named_args_sql) {
			resolved_args.push_back(na);
		}

		string args_joined;
		for (size_t i = 0; i < resolved_args.size(); i++) {
			if (i > 0) {
				args_joined += ", ";
			}
			args_joined += resolved_args[i];
		}

		// Replace the FROM TableFunctionRef with a parsed TableFunctionRef preserving outer SELECT/WHERE/ORDER/LIMIT
		const string tf_sql = "SELECT * FROM anofox_decide_join(" + args_joined + ")";
		auto tf_stmts = duckdb_compat::ParseStatements(context, tf_sql);
		if (tf_stmts.size() == 1 && tf_stmts[0]->type == StatementType::SELECT_STATEMENT) {
			auto &tf_sn = tf_stmts[0]->Cast<SelectStatement>().node->Cast<SelectNode>();
			sn.from_table = std::move(tf_sn.from_table);
		} else {
			error_out = DecideMsg("decide_join", "failed to re-parse resolved decide_join call");
			return true;
		}
		resolved_sql_out = stmt.ToString();
		return true;
	} catch (const std::exception &ex) {
		error_out = ex.what();
		return true;
	}
}

void RegisterDecideJoin(ExtensionLoader &loader) {
	const auto V = LogicalType::VARCHAR;
	TableFunction tf("anofox_decide_join", {V, V, V}, DECIDE_GUARD(DecideJoinScan), DECIDE_GUARD(DecideJoinBind),
	                 DECIDE_GUARD(DecideJoinInitGlobal));
	duckdb_compat::AddNamedParameter(tf, "left_cols", LogicalType::LIST(LogicalType::VARCHAR));
	duckdb_compat::AddNamedParameter(tf, "right_cols", LogicalType::LIST(LogicalType::VARCHAR));
	duckdb_compat::AddNamedParameter(tf, "left_id_col", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "right_id_col", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "block_on", LogicalType::LIST(LogicalType::VARCHAR));
	duckdb_compat::AddNamedParameter(tf, "top_k", LogicalType::BIGINT);
	duckdb_compat::AddNamedParameter(tf, "threshold", LogicalType::DOUBLE);
	duckdb_compat::AddNamedParameter(tf, "review_threshold", LogicalType::DOUBLE);
	duckdb_compat::AddNamedParameter(tf, "max_pairs", LogicalType::BIGINT);
	duckdb_compat::AddNamedParameter(tf, "one_to_one", LogicalType::BOOLEAN);
	duckdb_compat::AddNamedParameter(tf, "include_unmatched", LogicalType::BOOLEAN);
	duckdb_compat::AddNamedParameter(tf, "model", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "local_only", LogicalType::BOOLEAN);

#if defined(__has_include) && __has_include("duckdb/main/profiler/profiling_node.hpp")
	AttachDecideExplainHooks(tf, DecideJoinToString, DecideJoinGetMetrics, DecideJoinProgress);
#else
	AttachDecideExplainHooks(tf, DecideJoinToString, nullptr, DecideJoinProgress);
#endif

	RegisterTableFunctionWithAlias(
	    loader, std::move(tf), "decide_join",
	    DecideDocs(
	        "Perform a two-stage semantic join and entity resolution between two tables, views, or read-only "
	        "SELECT queries: Stage 1 blocks and shortlists top_k lexical candidates per left row; Stage 2 reranks "
	        "candidate pairs in batched DecideEvaluate calls with match/review/no_match bands and optional 1:1 "
	        "Hungarian assignment.",
	        "join",
	        {{{"left_source", "right_source", "criterion"},
	          {V, V, V},
	          "SELECT left_id, right_id, match_status FROM decide_join("
	          "'SELECT 1 AS id, ''Acme Corp'' AS name', "
	          "'SELECT 10 AS id, ''ACME Corporation'' AS name', "
	          "'Same company', model := 'stub');"}}));
}

} // namespace anofox
} // namespace duckdb
