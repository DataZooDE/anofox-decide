#include "decide_check.hpp"

#include "anofox_function_alias.hpp"
#include "decide_ast_compat.hpp"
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
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/expression/function_expression.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/query_node/select_node.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb/parser/tableref/table_function_ref.hpp"
#include "duckdb_compat.hpp"
#include "telemetry.hpp"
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

constexpr double DEFAULT_MIN_P = 0.70;
constexpr double DEFAULT_REVIEW_MARGIN = 0.10;
constexpr int64_t DEFAULT_MAX_ROWS = 10000;
constexpr size_t MAX_STATE_FIELD_BYTES = 1024;
constexpr size_t MAX_PREVIEW_BYTES = 80;

struct DecideCheckRule {
	string name;
	string rule;
	string column;     // empty => full row JSON
	string direction;  // "min_p" or "max_p"
	double threshold = DEFAULT_MIN_P;
	idx_t col_idx = DConstants::INVALID_INDEX;
};

struct DecideCheckRowOut {
	string row_id;
	string rule_name;
	string verdict;
	double probability = 0.0;
	bool has_probability = false;
	double threshold = 0.0;
	string direction;
	string state_preview;
};

struct DecideCheckRuleSummary {
	string rule_name;
	string direction;
	int64_t total_rows = 0;
	int64_t pass_count = 0;
	int64_t review_count = 0;
	int64_t fail_count = 0;
	double sum_probability = 0.0;
	int64_t valid_probability_count = 0;
	string worst_row_id;
	double worst_probability = 0.0;
	bool has_worst = false;
};

struct DecideCheckBindData : public TableFunctionData {
	bool is_summary = false;
	string source_raw;
	string source_sql;
	vector<string> source_tables;
	vector<string> col_names;
	vector<LogicalType> col_types;
	string id_col;
	idx_t id_col_idx = DConstants::INVALID_INDEX;
	double review_margin = DEFAULT_REVIEW_MARGIN;
	string model;
	string provider;
	bool model_from_setting = true;
	bool local_only = false;
	int64_t max_rows = DEFAULT_MAX_ROWS;
	vector<DecideCheckRule> rules;
	string catalog_context;
};

struct DecideCheckGlobalState : public GlobalTableFunctionState {
	DecideModelEntry entry;
	unique_ptr<QueryResult> query_res;
	DecideStatsCollector stats;

	idx_t global_row_idx = 0;
	std::atomic<idx_t> rows_scored {0};
	std::atomic<bool> scan_finished {false};

	vector<DecideCheckRowOut> buffered_rows;
	idx_t buffered_offset = 0;

	vector<DecideCheckRuleSummary> summaries;
	idx_t summary_offset = 0;
	bool summary_computed = false;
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
	return s.substr(0, end) + "...";
}

string SanitizePreview(const string &s) {
	string cleaned;
	cleaned.reserve(std::min(s.size(), MAX_PREVIEW_BYTES + 4));
	for (size_t i = 0; i < s.size() && cleaned.size() <= MAX_PREVIEW_BYTES + 4; i++) {
		unsigned char c = static_cast<unsigned char>(s[i]);
		if (c == '\n' || c == '\r' || c == '\t') {
			cleaned.push_back(' ');
		} else if (!std::iscntrl(c)) {
			cleaned.push_back(static_cast<char>(c));
		}
	}
	return TruncateUtf8(cleaned, MAX_PREVIEW_BYTES);
}

string BuildCatalogContext(const DecideSqlRelation &rel) {
	vector<string> parts;
	if (!rel.comment.empty()) {
		parts.push_back("Table " + rel.name + ": " + rel.comment);
	}
	for (const auto &col : rel.columns) {
		vector<string> col_bits;
		if (!col.comment.empty()) {
			col_bits.push_back(col.comment);
		}
		if (!col.enum_values.empty()) {
			string enums;
			for (size_t i = 0; i < col.enum_values.size() && i < 12; i++) {
				if (i > 0) {
					enums += ", ";
				}
				enums += col.enum_values[i];
			}
			if (col.enum_values.size() > 12) {
				enums += ", ...";
			}
			col_bits.push_back("ENUM(" + enums + ")");
		}
		if (!col_bits.empty()) {
			string joined;
			for (size_t i = 0; i < col_bits.size(); i++) {
				if (i > 0) {
					joined += "; ";
				}
				joined += col_bits[i];
			}
			parts.push_back(col.name + " [" + joined + "]");
		}
	}
	for (const auto &chk : rel.check_constraints) {
		parts.push_back("CHECK(" + chk + ")");
	}
	string out;
	for (size_t i = 0; i < parts.size(); i++) {
		if (i > 0) {
			out += " | ";
		}
		out += parts[i];
	}
	if (out.size() > 600) {
		out = TruncateUtf8(out, 597);
	}
	return out;
}

vector<DecideCheckRule> ParseExplicitRules(const Value &rules_val, const string &fn_name) {
	vector<DecideCheckRule> rules;
	unordered_set<string> seen_names;

	if (rules_val.type().id() == LogicalTypeId::MAP) {
		for (const auto &entry : MapValue::GetChildren(rules_val)) {
			if (entry.IsNull()) {
				continue;
			}
			const auto &kv = StructValue::GetChildren(entry);
			if (kv.size() != 2 || kv[0].IsNull() || kv[1].IsNull()) {
				throw InvalidInputException(DecideMsg(fn_name, "rule map entries must have non-NULL name and rule"));
			}
			DecideCheckRule r;
			r.name = TrimCopy(kv[0].ToString());
			r.rule = TrimCopy(kv[1].ToString());
			r.direction = "min_p";
			r.threshold = DEFAULT_MIN_P;
			if (r.name.empty() || r.rule.empty()) {
				throw InvalidInputException(DecideMsg(fn_name, "rule name and rule text must be non-empty"));
			}
			string lower_name = StringUtil::Lower(r.name);
			if (!seen_names.insert(lower_name).second) {
				throw InvalidInputException(DecideMsg(fn_name, "duplicate rule name '" + r.name + "'"));
			}
			rules.push_back(std::move(r));
		}
		return rules;
	}

	if (rules_val.type().id() == LogicalTypeId::LIST) {
		for (const auto &elem : ListValue::GetChildren(rules_val)) {
			if (elem.IsNull() || elem.type().id() != LogicalTypeId::STRUCT) {
				throw InvalidInputException(
				    DecideMsg(fn_name, "rules list elements must be non-NULL STRUCTs with 'name' and 'rule' fields"));
			}
			const auto &child_types = StructType::GetChildTypes(elem.type());
			const auto &child_vals = StructValue::GetChildren(elem);

			DecideCheckRule r;
			bool has_name = false;
			bool has_rule = false;
			bool has_min_p = false;
			bool has_max_p = false;
			double min_p_val = DEFAULT_MIN_P;
			double max_p_val = 0.0;

			for (idx_t i = 0; i < child_types.size() && i < child_vals.size(); i++) {
				const string key = StringUtil::Lower(duckdb_compat::Str(child_types[i].first));
				const Value &val = child_vals[i];
				if (key == "name") {
					if (!val.IsNull()) {
						r.name = TrimCopy(val.ToString());
						has_name = !r.name.empty();
					}
				} else if (key == "rule") {
					if (!val.IsNull()) {
						r.rule = TrimCopy(val.ToString());
						has_rule = !r.rule.empty();
					}
				} else if (key == "column") {
					if (!val.IsNull()) {
						r.column = TrimCopy(val.ToString());
					}
				} else if (key == "min_p") {
					if (!val.IsNull()) {
						min_p_val = val.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
						has_min_p = true;
					}
				} else if (key == "max_p") {
					if (!val.IsNull()) {
						max_p_val = val.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
						has_max_p = true;
					}
				} else {
					throw InvalidInputException(
					    DecideMsg(fn_name, "unknown rule struct field '" + child_types[i].first + "'",
					              "allowed fields are name, rule, column, min_p, max_p"));
				}
			}

			if (!has_name || !has_rule) {
				throw InvalidInputException(
				    DecideMsg(fn_name, "each rule struct must provide non-empty 'name' and 'rule' fields"));
			}
			if (has_min_p && has_max_p) {
				throw InvalidInputException(DecideMsg(
				    fn_name, "min_p and max_p are mutually exclusive on rule '" + r.name + "'",
				    "specify only one of min_p or max_p"));
			}
			if (has_max_p) {
				r.direction = "max_p";
				r.threshold = max_p_val;
			} else {
				r.direction = "min_p";
				r.threshold = has_min_p ? min_p_val : DEFAULT_MIN_P;
			}
			if (!std::isfinite(r.threshold) || r.threshold <= 0.0 || r.threshold >= 1.0) {
				throw InvalidInputException(
				    DecideMsg(fn_name, "rule '" + r.name + "' threshold must be strictly in (0.0, 1.0)"));
			}
			string lower_name = StringUtil::Lower(r.name);
			if (!seen_names.insert(lower_name).second) {
				throw InvalidInputException(DecideMsg(fn_name, "duplicate rule name '" + r.name + "'"));
			}
			rules.push_back(std::move(r));
		}
		return rules;
	}

	throw InvalidInputException(
	    DecideMsg(fn_name, "rules must be MAP(VARCHAR, VARCHAR) or LIST(STRUCT(name VARCHAR, rule VARCHAR, ...))"));
}

vector<DecideCheckRule> ExtractCatalogCommentRules(const DecideSqlRelation &rel) {
	vector<DecideCheckRule> rules;
	for (const auto &col : rel.columns) {
		string comment = TrimCopy(col.comment);
		if (!comment.empty()) {
			DecideCheckRule r;
			r.name = col.name;
			r.column = col.name;
			r.rule = "Value satisfies column policy: " + comment;
			r.direction = "min_p";
			r.threshold = DEFAULT_MIN_P;
			rules.push_back(std::move(r));
		}
	}
	if (rules.empty()) {
		string tcomment = TrimCopy(rel.comment);
		if (!tcomment.empty()) {
			DecideCheckRule r;
			r.name = rel.name + "_policy";
			r.rule = "Row satisfies table policy: " + tcomment;
			r.direction = "min_p";
			r.threshold = DEFAULT_MIN_P;
			rules.push_back(std::move(r));
		}
	}
	return rules;
}

string FormatRowJson(const vector<string> &col_names, DataChunk &chunk, idx_t row_idx) {
	using namespace duckdb_yyjson;
	yyjson_mut_doc *doc = yyjson_mut_doc_new(nullptr);
	auto *root = yyjson_mut_obj(doc);
	yyjson_mut_doc_set_root(doc, root);

	unordered_map<string, idx_t> seen_keys;
	for (idx_t c = 0; c < col_names.size() && c < chunk.ColumnCount(); c++) {
		Value val = chunk.GetValue(c, row_idx);
		if (val.IsNull()) {
			continue;
		}
		string key_name = col_names[c].empty() ? ("col_" + std::to_string(c + 1)) : col_names[c];
		auto &seen_cnt = seen_keys[key_name];
		seen_cnt++;
		if (seen_cnt > 1) {
			key_name += "_" + std::to_string(seen_cnt);
		}
		const auto tid = val.type().id();
		if (tid == LogicalTypeId::BOOLEAN) {
			yyjson_mut_obj_add(root, yyjson_mut_strcpy(doc, key_name.c_str()),
			                   yyjson_mut_bool(doc, BooleanValue::Get(val)));
		} else if (tid == LogicalTypeId::TINYINT || tid == LogicalTypeId::SMALLINT || tid == LogicalTypeId::INTEGER ||
		           tid == LogicalTypeId::BIGINT) {
			yyjson_mut_obj_add(root, yyjson_mut_strcpy(doc, key_name.c_str()),
			                   yyjson_mut_sint(doc, val.GetValue<int64_t>()));
		} else if (tid == LogicalTypeId::FLOAT || tid == LogicalTypeId::DOUBLE) {
			double d = val.GetValue<double>();
			if (std::isfinite(d)) {
				yyjson_mut_obj_add(root, yyjson_mut_strcpy(doc, key_name.c_str()), yyjson_mut_real(doc, d));
			}
		} else {
			string s = TruncateUtf8(val.ToString(), MAX_STATE_FIELD_BYTES);
			yyjson_mut_obj_add(root, yyjson_mut_strcpy(doc, key_name.c_str()),
			                   yyjson_mut_strncpy(doc, s.data(), s.size()));
		}
	}

	char *raw = yyjson_mut_write(doc, 0, nullptr);
	string out = raw ? string(raw) : "{}";
	if (raw) {
		free(raw);
	}
	yyjson_mut_doc_free(doc);
	return out;
}

string ClassifyVerdict(double p, const DecideCheckRule &rule, double review_margin) {
	if (!std::isfinite(p)) {
		return "review";
	}
	if (rule.direction == "max_p") {
		if (p <= rule.threshold) {
			return "pass";
		}
		if (p <= rule.threshold + review_margin) {
			return "review";
		}
		return "fail";
	}
	if (p >= rule.threshold) {
		return "pass";
	}
	if (p >= rule.threshold - review_margin) {
		return "review";
	}
	return "fail";
}

//! The column that identifies a row on its own; empty for a composite key, whose members repeat.
string SingleColumnPrimaryKey(const DecideSqlRelation &rel) {
	for (const auto &col : rel.columns) {
		if (col.is_pk && col.is_unique) {
			return col.name;
		}
	}
	return string();
}

unique_ptr<FunctionData> DecideCheckBindImpl(ClientContext &context, TableFunctionBindInput &input,
                                             vector<LogicalType> &return_types, duckdb_compat::BindNames &names,
                                             bool is_summary) {
	const string fn_name = is_summary ? "decide_check_summary" : "decide_check";
	PostHogTelemetry::Instance().RecordFunctionCall(fn_name);

	auto data = make_uniq<DecideCheckBindData>();
	data->is_summary = is_summary;

	if (input.inputs.empty() || input.inputs[0].IsNull()) {
		throw InvalidInputException(
		    DecideMsg(fn_name, "source argument cannot be NULL", "pass a table/view name or SELECT query"));
	}
	data->source_raw = input.inputs[0].ToString();

	for (const auto &kv : input.named_parameters) {
		const string k = StringUtil::Lower(duckdb_compat::Str(kv.first));
		if (k == "id_col") {
			if (!kv.second.IsNull()) {
				data->id_col = TrimCopy(kv.second.ToString());
				if (data->id_col.empty()) {
					throw InvalidInputException(DecideMsg(fn_name, "id_col cannot be empty"));
				}
			}
		} else if (k == "review_margin") {
			if (kv.second.IsNull()) {
				throw InvalidInputException(DecideMsg(fn_name, "review_margin cannot be NULL"));
			}
			data->review_margin = kv.second.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
			if (!std::isfinite(data->review_margin) || data->review_margin < 0.0 || data->review_margin > 0.45) {
				throw InvalidInputException(
				    DecideMsg(fn_name, "review_margin must be in [0.0, 0.45]", "pass e.g. review_margin := 0.10"));
			}
		} else if (k == "model") {
			if (!kv.second.IsNull()) {
				data->model = TrimCopy(kv.second.ToString());
				data->model_from_setting = false;
			}
		} else if (k == "local_only") {
			if (kv.second.IsNull()) {
				throw InvalidInputException(DecideMsg(fn_name, "local_only cannot be NULL"));
			}
			data->local_only = BooleanValue::Get(kv.second);
		} else if (k == "max_rows") {
			if (kv.second.IsNull()) {
				throw InvalidInputException(DecideMsg(fn_name, "max_rows cannot be NULL"));
			}
			data->max_rows = BigIntValue::Get(kv.second);
			if (data->max_rows <= 0) {
				throw InvalidInputException(
				    DecideMsg(fn_name, "max_rows must be > 0", "pass e.g. max_rows := 10000"));
			}
		}
	}

	if (data->model.empty() && data->model_from_setting) {
		data->model = DecideDefaultModel(context);
	}
	if (!data->model.empty()) {
		DecideModelEntry entry;
		if (DecideRegistry::Get(context)->TryLookup(data->model, entry)) {
			data->provider = entry.provider;
		}
	}

	auto source = ResolveDecideSource(context, data->source_raw, fn_name);
	data->source_sql = std::move(source.source_sql);
	data->col_names = std::move(source.col_names);
	data->col_types = std::move(source.col_types);
	if (source.is_relation_name) {
		data->source_tables.push_back(TrimCopy(data->source_raw));
	}
	const auto &matched_rel = source.rel;
	const bool has_rel = source.has_rel;

	if (has_rel) {
		data->catalog_context = BuildCatalogContext(matched_rel);
		if (data->id_col.empty()) {
			data->id_col = SingleColumnPrimaryKey(matched_rel);
		}
	}

	if (!data->id_col.empty()) {
		for (idx_t i = 0; i < data->col_names.size(); i++) {
			if (StringUtil::CIEquals(data->col_names[i], data->id_col)) {
				data->id_col_idx = i;
				data->id_col = data->col_names[i];
				break;
			}
		}
		if (data->id_col_idx == DConstants::INVALID_INDEX) {
			throw InvalidInputException(
			    DecideMsg(fn_name, "id_col '" + data->id_col + "' not found in source columns"));
		}
	}

	if (input.inputs.size() >= 2 && !input.inputs[1].IsNull()) {
		data->rules = ParseExplicitRules(input.inputs[1], fn_name);
	}
	if (data->rules.empty()) {
		if (has_rel) {
			data->rules = ExtractCatalogCommentRules(matched_rel);
		}
		if (data->rules.empty()) {
			throw InvalidInputException(DecideMsg(
			    fn_name,
			    "no rules provided and no COMMENT ON COLUMN or COMMENT ON TABLE metadata found for '" +
			        data->source_raw + "'",
			    "add COMMENT ON COLUMN ... IS '...' or pass rules := [{'name': '...', 'rule': '...'}]"));
		}
	}

	for (auto &r : data->rules) {
		if (!r.column.empty()) {
			for (idx_t i = 0; i < data->col_names.size(); i++) {
				if (StringUtil::CIEquals(data->col_names[i], r.column)) {
					r.col_idx = i;
					r.column = data->col_names[i];
					break;
				}
			}
			if (r.col_idx == DConstants::INVALID_INDEX) {
				throw InvalidInputException(DecideMsg(
				    fn_name, "column '" + r.column + "' on rule '" + r.name + "' not found in source columns"));
			}
		}
	}

	if (is_summary) {
		names.emplace_back("rule_name");
		return_types.emplace_back(LogicalType::VARCHAR);
		names.emplace_back("total_rows");
		return_types.emplace_back(LogicalType::BIGINT);
		names.emplace_back("pass_count");
		return_types.emplace_back(LogicalType::BIGINT);
		names.emplace_back("review_count");
		return_types.emplace_back(LogicalType::BIGINT);
		names.emplace_back("fail_count");
		return_types.emplace_back(LogicalType::BIGINT);
		names.emplace_back("pass_rate");
		return_types.emplace_back(LogicalType::DOUBLE);
		names.emplace_back("mean_probability");
		return_types.emplace_back(LogicalType::DOUBLE);
		names.emplace_back("worst_row_id");
		return_types.emplace_back(LogicalType::VARCHAR);
		names.emplace_back("worst_probability");
		return_types.emplace_back(LogicalType::DOUBLE);
	} else {
		names.emplace_back("row_id");
		return_types.emplace_back(LogicalType::VARCHAR);
		names.emplace_back("rule_name");
		return_types.emplace_back(LogicalType::VARCHAR);
		names.emplace_back("verdict");
		return_types.emplace_back(LogicalType::VARCHAR);
		names.emplace_back("probability");
		return_types.emplace_back(LogicalType::DOUBLE);
		names.emplace_back("threshold");
		return_types.emplace_back(LogicalType::DOUBLE);
		names.emplace_back("direction");
		return_types.emplace_back(LogicalType::VARCHAR);
		names.emplace_back("state_preview");
		return_types.emplace_back(LogicalType::VARCHAR);
	}

	return std::move(data);
}

unique_ptr<FunctionData> DecideCheckBind(ClientContext &context, TableFunctionBindInput &input,
                                         vector<LogicalType> &return_types, duckdb_compat::BindNames &names) {
	return DecideCheckBindImpl(context, input, return_types, names, false);
}

unique_ptr<FunctionData> DecideCheckSummaryBind(ClientContext &context, TableFunctionBindInput &input,
                                                vector<LogicalType> &return_types, duckdb_compat::BindNames &names) {
	return DecideCheckBindImpl(context, input, return_types, names, true);
}

unique_ptr<GlobalTableFunctionState> DecideCheckInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
	const auto &bind = input.bind_data->Cast<DecideCheckBindData>();
	const char *fn_name = bind.is_summary ? "decide_check_summary" : "decide_check";

	auto gstate = make_uniq<DecideCheckGlobalState>();
	gstate->entry = DecideResolveModel(context, fn_name, bind.model, bind.model_from_setting, bind.local_only);

	if (bind.is_summary) {
		gstate->summaries.reserve(bind.rules.size());
		for (const auto &r : bind.rules) {
			DecideCheckRuleSummary s;
			s.rule_name = r.name;
			s.direction = r.direction;
			gstate->summaries.push_back(std::move(s));
		}
	}

	// Reads one row past the limit, so an oversized source fails here, before any model call.
	const idx_t max_rows = static_cast<idx_t>(bind.max_rows);
	idx_t row_count = 0;
	gstate->query_res = DecideReadSession(context).QueryValidated(
	    DecideSourceScanSql(bind.source_sql, max_rows + 1), bind.col_names, bind.col_types, fn_name, &row_count);
	if (row_count > max_rows) {
		throw InvalidInputException(
		    DecideMsg(fn_name, "source exceeds max_rows (" + std::to_string(bind.max_rows) + ")",
		              "pass max_rows := <N> or filter source with SELECT ... WHERE ..."));
	}

	return std::move(gstate);
}

void ScoreNextChunk(ClientContext &context, const DecideCheckBindData &bind, DecideCheckGlobalState &gstate) {
	if (gstate.scan_finished.load(std::memory_order_relaxed) || !gstate.query_res) {
		gstate.scan_finished.store(true, std::memory_order_relaxed);
		return;
	}
	auto chunk = gstate.query_res->Fetch();
	if (!chunk || chunk->size() == 0) {
		gstate.scan_finished.store(true, std::memory_order_relaxed);
		return;
	}

	const char *fn_name = bind.is_summary ? "decide_check_summary" : "decide_check";
	const idx_t nrows = chunk->size();
	struct RowMeta {
		string row_id;
		string row_json;
		string row_preview;
	};
	vector<RowMeta> rows(nrows);
	vector<DecideBatchRequest> requests;
	vector<idx_t> request_rows;
	unordered_map<string, idx_t> req_lookup;

	struct CellRef {
		idx_t req_idx;
		idx_t q_idx;
		string preview;
	};
	vector<vector<CellRef>> cell_refs(nrows, vector<CellRef>(bind.rules.size()));

	for (idx_t r = 0; r < nrows; r++) {
		if (bind.id_col_idx != DConstants::INVALID_INDEX && bind.id_col_idx < chunk->ColumnCount()) {
			Value idv = chunk->GetValue(bind.id_col_idx, r);
			rows[r].row_id = idv.IsNull() ? "NULL" : idv.ToString();
		} else {
			rows[r].row_id = std::to_string(gstate.global_row_idx + r + 1);
		}

		bool need_row_json = false;
		for (const auto &rule : bind.rules) {
			if (rule.col_idx == DConstants::INVALID_INDEX) {
				need_row_json = true;
				break;
			}
		}
		if (need_row_json) {
			rows[r].row_json = FormatRowJson(bind.col_names, *chunk, r);
			rows[r].row_preview = SanitizePreview(rows[r].row_json);
		}

		for (idx_t qi = 0; qi < bind.rules.size(); qi++) {
			const auto &rule = bind.rules[qi];
			string raw_state;
			if (rule.col_idx != DConstants::INVALID_INDEX && rule.col_idx < chunk->ColumnCount()) {
				Value cv = chunk->GetValue(rule.col_idx, r);
				raw_state = cv.IsNull() ? "NULL" : TruncateUtf8(cv.ToString(), MAX_STATE_FIELD_BYTES);
			} else {
				raw_state = rows[r].row_json;
			}

			// Keep NLI premise free of catalog policy comments so rule keywords never leak into row/column state.
			const string &full_state = raw_state;
			// One request per row and text. Never merge rows here: their questions would share ids within one request,
			// which remote providers reject. DecideEvaluateBatch sends identical requests of different rows once.
			const string req_key = std::to_string(r) + "\x1f" + full_state;

			idx_t req_idx = 0;
			auto it = req_lookup.find(req_key);
			if (it == req_lookup.end()) {
				req_idx = requests.size();
				req_lookup.emplace(req_key, req_idx);
				DecideBatchRequest breq;
				breq.entry = gstate.entry;
				breq.state = full_state;
				breq.local_only = bind.local_only;
				requests.push_back(std::move(breq));
				request_rows.push_back(r);
			} else {
				req_idx = it->second;
			}

			DecideQuestion dq;
			dq.id = "q" + std::to_string(qi); // no row index, so that identical rows are identical requests
			dq.kind = "noul";
			dq.instruction = rule.rule;

			cell_refs[r][qi] = {req_idx, requests[req_idx].questions.size(), SanitizePreview(raw_state)};
			requests[req_idx].questions.push_back(std::move(dq));
		}
	}

	vector<vector<DecideAnswer>> answers;
	{
		DecideScopedStats stats_scope(&gstate.stats);
		answers = DecideEvaluateBatch(context, requests, fn_name,
		                              [&](idx_t i) { return "row '" + rows[request_rows[i]].row_id + "'"; });
	}

	for (idx_t r = 0; r < nrows; r++) {
		for (idx_t qi = 0; qi < bind.rules.size(); qi++) {
			const auto &rule = bind.rules[qi];
			const auto &cref = cell_refs[r][qi];
			const auto &ans = answers[cref.req_idx][cref.q_idx];
			const bool has_p = !ans.refused && std::isfinite(ans.probability);
			const double p = has_p ? ans.probability : std::numeric_limits<double>::quiet_NaN();
			const string verdict = ClassifyVerdict(p, rule, bind.review_margin);

			if (bind.is_summary) {
				auto &sum = gstate.summaries[qi];
				sum.total_rows++;
				if (verdict == "pass") {
					sum.pass_count++;
				} else if (verdict == "review") {
					sum.review_count++;
				} else {
					sum.fail_count++;
				}
				if (has_p) {
					sum.sum_probability += p;
					sum.valid_probability_count++;
					const bool is_worse =
					    !sum.has_worst || (rule.direction == "max_p" ? (p > sum.worst_probability)
					                                                 : (p < sum.worst_probability));
					if (is_worse) {
						sum.has_worst = true;
						sum.worst_probability = p;
						sum.worst_row_id = rows[r].row_id;
					}
				}
			} else {
				DecideCheckRowOut out_row;
				out_row.row_id = rows[r].row_id;
				out_row.rule_name = rule.name;
				out_row.verdict = verdict;
				out_row.probability = p;
				out_row.has_probability = has_p;
				out_row.threshold = rule.threshold;
				out_row.direction = rule.direction;
				out_row.state_preview = cref.preview;
				gstate.buffered_rows.push_back(std::move(out_row));
			}
		}
	}

	gstate.global_row_idx += nrows;
	gstate.rows_scored.fetch_add(nrows, std::memory_order_relaxed);
}

void DecideCheckScan(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	const auto &bind = data.bind_data->Cast<DecideCheckBindData>();
	auto &gstate = data.global_state->Cast<DecideCheckGlobalState>();

	if (bind.is_summary) {
		if (!gstate.summary_computed) {
			while (!gstate.scan_finished.load(std::memory_order_relaxed)) {
				ScoreNextChunk(context, bind, gstate);
			}
			gstate.summary_computed = true;
		}
		idx_t out_count = 0;
		while (gstate.summary_offset < gstate.summaries.size() && out_count < STANDARD_VECTOR_SIZE) {
			const auto &s = gstate.summaries[gstate.summary_offset];
			const double pass_rate =
			    s.total_rows > 0 ? static_cast<double>(s.pass_count) / static_cast<double>(s.total_rows) : 0.0;
			output.SetValue(0, out_count, Value(s.rule_name));
			output.SetValue(1, out_count, Value::BIGINT(s.total_rows));
			output.SetValue(2, out_count, Value::BIGINT(s.pass_count));
			output.SetValue(3, out_count, Value::BIGINT(s.review_count));
			output.SetValue(4, out_count, Value::BIGINT(s.fail_count));
			output.SetValue(5, out_count, Value::DOUBLE(pass_rate));
			output.SetValue(6, out_count,
			                s.valid_probability_count > 0
			                    ? Value::DOUBLE(s.sum_probability / static_cast<double>(s.valid_probability_count))
			                    : Value(LogicalType::DOUBLE));
			output.SetValue(7, out_count, s.has_worst ? Value(s.worst_row_id) : Value(LogicalType::VARCHAR));
			output.SetValue(8, out_count,
			                s.has_worst ? Value::DOUBLE(s.worst_probability) : Value(LogicalType::DOUBLE));
			gstate.summary_offset++;
			out_count++;
		}
		duckdb_compat::SetChildCardinality(output, out_count);
		return;
	}

	while (gstate.buffered_offset >= gstate.buffered_rows.size() &&
	       !gstate.scan_finished.load(std::memory_order_relaxed)) {
		gstate.buffered_rows.clear();
		gstate.buffered_offset = 0;
		ScoreNextChunk(context, bind, gstate);
	}

	idx_t out_count = 0;
	while (gstate.buffered_offset < gstate.buffered_rows.size() && out_count < STANDARD_VECTOR_SIZE) {
		const auto &r = gstate.buffered_rows[gstate.buffered_offset];
		output.SetValue(0, out_count, Value(r.row_id));
		output.SetValue(1, out_count, Value(r.rule_name));
		output.SetValue(2, out_count, Value(r.verdict));
		output.SetValue(3, out_count, r.has_probability ? Value::DOUBLE(r.probability) : Value(LogicalType::DOUBLE));
		output.SetValue(4, out_count, Value::DOUBLE(r.threshold));
		output.SetValue(5, out_count, Value(r.direction));
		output.SetValue(6, out_count, Value(r.state_preview));
		gstate.buffered_offset++;
		out_count++;
	}
	duckdb_compat::SetChildCardinality(output, out_count);
}

InsertionOrderPreservingMap<string> DecideCheckToString(TableFunctionToStringInput &input) {
	InsertionOrderPreservingMap<string> result;
	if (!input.bind_data) {
		return result;
	}
	const auto &bind = input.bind_data->Cast<DecideCheckBindData>();
	result["Model"] = bind.model.empty() ? string("(default)") : bind.model;
	result["Provider/Device"] = bind.provider.empty() ? string("(unresolved)") : bind.provider;
	result["Local Only"] = bind.local_only ? string("true") : string("false");
	result["Source"] = bind.source_raw;
	result["Rules"] = std::to_string(bind.rules.size());
	result["Plan Calls"] = "0 (deferred to scan)";
	return result;
}

#if defined(__has_include) && __has_include("duckdb/main/profiler/profiling_node.hpp")
void DecideCheckGetMetrics(TableFunctionGetMetricsInput &input) {
	if (!input.global_state) {
		return;
	}
	const auto &gstate = input.global_state->Cast<DecideCheckGlobalState>();
	PopulateDecideExplainMetrics(input.operator_metrics, gstate.stats.Summary());
}
#endif

double DecideCheckProgress(ClientContext &context, const FunctionData *bind_data,
                           const GlobalTableFunctionState *global_state) {
	(void)context;
	if (!bind_data || !global_state) {
		return -1.0;
	}
	const auto &bind = bind_data->Cast<DecideCheckBindData>();
	const auto &gstate = global_state->Cast<DecideCheckGlobalState>();
	if (gstate.scan_finished.load(std::memory_order_relaxed)) {
		return 100.0;
	}
	if (bind.max_rows <= 0) {
		return -1.0;
	}
	double pct = (100.0 * static_cast<double>(gstate.rows_scored.load(std::memory_order_relaxed))) /
	             static_cast<double>(bind.max_rows);
	return std::min(99.0, std::max(0.0, pct));
}

void AddDecideCheckNamedParams(TableFunction &tf) {
	duckdb_compat::AddNamedParameter(tf, "id_col", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "review_margin", LogicalType::DOUBLE);
	duckdb_compat::AddNamedParameter(tf, "model", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "local_only", LogicalType::BOOLEAN);
	duckdb_compat::AddNamedParameter(tf, "max_rows", LogicalType::BIGINT);
}

void AttachCheckHooks(TableFunction &tf) {
#if defined(__has_include) && __has_include("duckdb/main/profiler/profiling_node.hpp")
	AttachDecideExplainHooks(tf, DecideCheckToString, DecideCheckGetMetrics, DecideCheckProgress);
#else
	AttachDecideExplainHooks(tf, DecideCheckToString, nullptr, DecideCheckProgress);
#endif
}

} // namespace

bool TryResolveDecideCheckSql(ClientContext &context, const string &raw_sql, string &resolved_sql_out,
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
		const string fn_name = StringUtil::Lower(GetFnName(fn));
		const bool is_summary = (fn_name == "anofox_decide_check_summary" || fn_name == "decide_check_summary");
		const bool is_check = is_summary || (fn_name == "anofox_decide_check" || fn_name == "decide_check");
		if (!is_check) {
			return false;
		}

		// Extract positional source (arg 0) and check if explicit rules (arg 1) already exist.
		string source_raw;
		bool has_explicit_rules = false;
		bool has_id_col_arg = false;
		vector<string> named_args_sql;
		idx_t positional_idx = 0;
		for (const auto &ch_raw : GetFnChildren(fn)) {
			const auto &ch = DerefExpr(ch_raw);
			const string ch_alias = duckdb_compat::Str(ch.GetAlias());
			if (!ch_alias.empty()) {
				if (StringUtil::CIEquals(ch_alias, "id_col")) {
					has_id_col_arg = true;
				}
				named_args_sql.push_back(ch_alias + " := " + ch.ToString());
				continue;
			}
			if (positional_idx == 0 && ch.GetExpressionType() == ExpressionType::VALUE_CONSTANT) {
				auto &ce = ch.Cast<ConstantExpression>();
				const Value cv = GetConstValue(ce);
				if (!cv.IsNull()) {
					source_raw = cv.ToString();
				}
			} else if (positional_idx == 1) {
				if (ch.GetExpressionType() == ExpressionType::VALUE_CONSTANT &&
				    GetConstValue(ch.Cast<ConstantExpression>()).IsNull()) {
					// NULL 2nd argument falls back to catalog-comment mode.
				} else {
					has_explicit_rules = true;
				}
			}
			positional_idx++;
		}

		if (source_raw.empty()) {
			return false;
		}

		const auto source = ResolveDecideSource(context, source_raw, fn_name);
		tables_out.clear();
		if (source.is_relation_name) {
			tables_out.push_back(TrimCopy(source_raw));
		}

		if (has_explicit_rules) {
			resolved_sql_out = stmt.ToString();
			return true;
		}

		if (!source.has_rel) {
			error_out = "no rules provided and source is not a catalog table";
			return true;
		}
		auto rules = ExtractCatalogCommentRules(source.rel);
		if (rules.empty()) {
			error_out = "no rules provided and no COMMENT ON COLUMN / COMMENT ON TABLE metadata found for '" +
			            source_raw + "'";
			return true;
		}

		const string id_col = SingleColumnPrimaryKey(source.rel);

		string rules_list_sql = "[";
		for (size_t i = 0; i < rules.size(); i++) {
			if (i > 0) {
				rules_list_sql += ", ";
			}
			rules_list_sql += "{'name': '" + EscapeSqlLiteral(rules[i].name) + "', 'rule': '" +
			                  EscapeSqlLiteral(rules[i].rule) + "'";
			if (!rules[i].column.empty()) {
				rules_list_sql += ", 'column': '" + EscapeSqlLiteral(rules[i].column) + "'";
			}
			rules_list_sql += ", '" + rules[i].direction + "': " + std::to_string(rules[i].threshold) + "}";
		}
		rules_list_sql += "]";

		string args_sql = "'" + EscapeSqlLiteral(source_raw) + "', " + rules_list_sql;
		for (const auto &na : named_args_sql) {
			args_sql += ", " + na;
		}
		if (!id_col.empty() && !has_id_col_arg) {
			args_sql += ", id_col := '" + EscapeSqlLiteral(id_col) + "'";
		}

		// Replace only the table function call: the outer SELECT list, WHERE, ORDER BY and LIMIT are the user's.
		const string call_sql = "SELECT * FROM " +
		                        string(is_summary ? "anofox_decide_check_summary" : "anofox_decide_check") + "(" +
		                        args_sql + ")";
		auto call_stmts = duckdb_compat::ParseStatements(context, call_sql);
		auto &call_node = call_stmts.at(0)->Cast<SelectStatement>().node->Cast<SelectNode>();
		if (GetTableAlias(tfr).empty()) {
			// Columns may be qualified with the function name as it was written.
			tfr.alias = duckdb_compat::IdentifierType(GetFnName(fn));
		}
		tfr.function = std::move(call_node.from_table->Cast<TableFunctionRef>().function);
		resolved_sql_out = stmt.ToString();
		return true;
	} catch (const std::exception &ex) {
		error_out = ex.what();
		return true;
	}
}

void RegisterDecideCheck(ExtensionLoader &loader) {
	const auto V = LogicalType::VARCHAR;
	const auto A = LogicalType::ANY;

	{
		TableFunctionSet set("anofox_decide_check");
		TableFunction tf1("anofox_decide_check", {V}, DECIDE_GUARD(DecideCheckScan), DECIDE_GUARD(DecideCheckBind),
		                  DECIDE_GUARD(DecideCheckInitGlobal));
		AddDecideCheckNamedParams(tf1);
		AttachCheckHooks(tf1);
		set.AddFunction(std::move(tf1));

		TableFunction tf2("anofox_decide_check", {V, A}, DECIDE_GUARD(DecideCheckScan), DECIDE_GUARD(DecideCheckBind),
		                  DECIDE_GUARD(DecideCheckInitGlobal));
		AddDecideCheckNamedParams(tf2);
		AttachCheckHooks(tf2);
		set.AddFunction(std::move(tf2));

		RegisterTableFunctionSetWithAlias(
		    loader, std::move(set), "decide_check",
		    DecideDocs(
		        "Audit a table, view, or read-only SELECT query against semantic policy rules in batched "
		        "DecideEvaluate calls, classifying each (row, rule) into pass, review, or fail. When `rules` is "
		        "omitted, automatically derives rules from COMMENT ON COLUMN metadata.",
		        "quality",
		        {{{"source"},
		          {V},
		          "SELECT * FROM decide_check('SELECT 1 AS id, ''ok'' AS note', "
		          "MAP {'valid': 'Valid note'}, model := 'stub');"},
		         {{"source", "rules"},
		          {V, A},
		          "SELECT row_id, rule_name, verdict FROM decide_check('SELECT 1 AS id, ''ok'' AS note', "
		          "[{'name': 'valid', 'rule': 'Valid note', 'min_p': 0.5}], model := 'stub');"}}));
	}

	{
		TableFunctionSet set("anofox_decide_check_summary");
		TableFunction tf1("anofox_decide_check_summary", {V}, DECIDE_GUARD(DecideCheckScan),
		                  DECIDE_GUARD(DecideCheckSummaryBind), DECIDE_GUARD(DecideCheckInitGlobal));
		AddDecideCheckNamedParams(tf1);
		AttachCheckHooks(tf1);
		set.AddFunction(std::move(tf1));

		TableFunction tf2("anofox_decide_check_summary", {V, A}, DECIDE_GUARD(DecideCheckScan),
		                  DECIDE_GUARD(DecideCheckSummaryBind), DECIDE_GUARD(DecideCheckInitGlobal));
		AddDecideCheckNamedParams(tf2);
		AttachCheckHooks(tf2);
		set.AddFunction(std::move(tf2));

		RegisterTableFunctionSetWithAlias(
		    loader, std::move(set), "decide_check_summary",
		    DecideDocs(
		        "Aggregate semantic policy audit results per rule (total_rows, pass_count, review_count, fail_count, "
		        "pass_rate, mean_probability, worst_row_id, worst_probability). Tagged as an anofox summary producer "
		        "for anofox-visualization auto-discovery.",
		        "quality",
		        {{{"source"},
		          {V},
		          "SELECT * FROM decide_check_summary('SELECT 1 AS id, ''ok'' AS note', "
		          "MAP {'valid': 'Valid note'}, model := 'stub');"},
		         {{"source", "rules"},
		          {V, A},
		          "SELECT rule_name, pass_rate FROM decide_check_summary('SELECT 1 AS id, ''ok'' AS note', "
		          "[{'name': 'valid', 'rule': 'Valid note', 'min_p': 0.5}], model := 'stub');"}}));
	}
}

} // namespace anofox

} // namespace duckdb
