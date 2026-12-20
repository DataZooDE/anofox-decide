#include "decide_plot.hpp"

#include "anofox_function_alias.hpp"
#include "decide_devices.hpp"
#include "decide_function_docs.hpp"
#include "decide_guard.hpp"
#include "decide_provider.hpp"
#include "decide_remote.hpp"
#include "decide_sql.hpp"
#include "decide_sql_catalog.hpp"
#include "decide_sql_engine.hpp"
#include "decide_stats.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/type_catalog_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/parser/keyword_helper.hpp"
#include "duckdb/parser/qualified_name.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb/parser/tableref/subqueryref.hpp"
#include "duckdb_compat.hpp"
#include "telemetry.hpp"
#include "yyjson.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace duckdb {
namespace anofox {

namespace {
using namespace duckdb_yyjson;

constexpr idx_t PROFILE_ROW_LIMIT = 200;
constexpr size_t MAX_TITLE_BYTES = 160;

string TrimCopy(string s) {
	StringUtil::Trim(s);
	return s;
}

string QuoteIdent(const string &ident) {
	return "\"" + StringUtil::Replace(ident, "\"", "\"\"") + "\"";
}

string QuoteLit(const string &lit) {
	return "'" + StringUtil::Replace(lit, "'", "''") + "'";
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

string CleanSingleLine(const string &s, size_t max_bytes) {
	string out;
	out.reserve(std::min(s.size(), max_bytes + 4));
	bool prev_space = true;
	for (size_t i = 0; i < s.size() && out.size() <= max_bytes + 4; i++) {
		unsigned char c = static_cast<unsigned char>(s[i]);
		if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
			if (!prev_space) {
				out.push_back(' ');
				prev_space = true;
			}
		} else if (c >= 0x20 && c != 0x7f) {
			out.push_back(static_cast<char>(c));
			prev_space = false;
		}
	}
	StringUtil::Trim(out);
	return TruncateUtf8(out, max_bytes);
}

string StripTrailingSemicolon(string sql) {
	StringUtil::Trim(sql);
	while (!sql.empty() && sql.back() == ';') {
		sql.pop_back();
		StringUtil::Trim(sql);
	}
	return sql;
}

template <class ID>
auto KeyToStrImpl(const ID &id, int) -> decltype(id.GetIdentifierName()) {
	return id.GetIdentifierName();
}
inline const string &KeyToStrImpl(const string &id, long) {
	return id;
}

bool ParseQualifiedParts(const string &raw, vector<string> &parts_out) {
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
					part.push_back(trimmed[i]);
					i++;
				}
			}
			if (!closed || part.empty()) {
				return false;
			}
			parts_out.push_back(std::move(part));
		} else {
			size_t start = i;
			while (i < trimmed.size() && trimmed[i] != '.') {
				unsigned char c = static_cast<unsigned char>(trimmed[i]);
				if (!(std::isalnum(c) || c == '_')) {
					return false;
				}
				i++;
			}
			if (i == start) {
				return false;
			}
			parts_out.push_back(trimmed.substr(start, i - start));
		}
		if (i < trimmed.size()) {
			if (trimmed[i] != '.' || i + 1 >= trimmed.size()) {
				return false;
			}
			i++;
		}
	}
	return !parts_out.empty() && parts_out.size() <= 3;
}

bool ContainsTokenCI(const string &haystack, const std::unordered_set<string> &tokens) {
	string tok;
	for (size_t i = 0; i <= haystack.size(); i++) {
		unsigned char c = i < haystack.size() ? static_cast<unsigned char>(haystack[i]) : 0;
		if (i < haystack.size() && std::isalnum(c)) {
			tok.push_back(static_cast<char>(std::tolower(c)));
		} else if (!tok.empty()) {
			if (tokens.count(tok) > 0) {
				return true;
			}
			tok.clear();
		}
	}
	return false;
}

bool LooksLikePercentMetric(const DecidePlotColumnProfile &col) {
	if (col.name.empty()) {
		return false;
	}
	static const std::unordered_set<string> kPercentTokens = {"percent", "percentage", "pct", "rate", "ratio", "share"};
	if (ContainsTokenCI(col.name, kPercentTokens) || ContainsTokenCI(col.comment, kPercentTokens)) {
		return true;
	}
	return col.comment.find('%') != string::npos;
}

string ClassifyDuckDBType(const LogicalType &type) {
	if (type.id() == LogicalTypeId::BOOLEAN) {
		return "boolean";
	}
	if (type.IsTemporal()) {
		return "temporal";
	}
	if (type.IsNumeric()) {
		return "numeric";
	}
	return "categorical";
}

struct DecidePlotOptions {
	DecideSqlOptions sql_opts;
	string source;
	bool has_source = false;
	bool model_from_setting = true;
};

DecidePlotOptions ParseDecidePlotOptions(TableFunctionBindInput &input, const char *func_name) {
	DecidePlotOptions out;
	out.sql_opts = ParseDecideSqlOptions(input, func_name);
	out.model_from_setting = out.sql_opts.model.empty();
	for (const auto &kv : input.named_parameters) {
		const auto key = StringUtil::Lower(KeyToStrImpl(kv.first, 0));
		if (key == "source" && !kv.second.IsNull()) {
			out.source = TrimCopy(kv.second.ToString());
			out.has_source = !out.source.empty();
		}
	}
	return out;
}

struct DecidePlotResult {
	string plot_sql;
	bool has_plot_sql = false;
	string data_sql;
	bool has_data_sql = false;
	string chart_type;
	bool has_chart_type = false;
	vector<pair<string, string>> encodings;
	string title;
	bool has_title = false;
	string status;
	double confidence = 0.0;
	bool bind_ok = false;
	string decisions_json;
	string error_detail;
};

string ValidateAndWrapSource(ClientContext &context, const string &raw_source, vector<string> &tables_out) {
	tables_out.clear();
	string trimmed = StripTrailingSemicolon(raw_source);
	if (trimmed.empty()) {
		throw InvalidInputException(
		    "decide_plot: source cannot be empty. Fix: pass a catalog table/view name or a single SELECT query.");
	}

	vector<string> parts;
	if (ParseQualifiedParts(trimmed, parts)) {
		// Reject explicit temp catalog or uncommitted TEMP tables before wrapping.
		if (parts.size() >= 2 && StringUtil::CIEquals(parts[0], "temp")) {
			throw InvalidInputException(
			    "decide_plot: TEMP table '%s' is not accessible across connections. Fix: create a permanent table or "
			    "pass a SELECT query.",
			    trimmed);
		}
		if (parts.size() == 1) {
			DecideSqlScope temp_scope;
			temp_scope.catalog = "temp";
			temp_scope.tables.push_back(parts[0]);
			auto temp_rels = DecideIntrospectCatalog(context, temp_scope);
			if (!temp_rels.empty()) {
				throw InvalidInputException(
				    "decide_plot: TEMP table '%s' cannot be profiled across connections. Fix: create a permanent table "
				    "or pass a SELECT query.",
				    trimmed);
			}
		}

		string quoted;
		for (size_t i = 0; i < parts.size(); i++) {
			if (i > 0) {
				quoted += ".";
			}
			quoted += QuoteIdent(parts[i]);
		}
		string data_sql = "SELECT * FROM " + quoted;
		string err;
		if (!VerifyDecideSqlBind(context, data_sql, err)) {
			throw InvalidInputException(
			    "decide_plot: source relation '%s' could not be bound (%s). Fix: verify the table/view name or pass a "
			    "valid SELECT query.",
			    trimmed, err);
		}
		tables_out.push_back(parts.back());
		return data_sql;
	}

	// Otherwise must be a single read-only SELECT_STATEMENT.
	vector<unique_ptr<SQLStatement>> stmts;
	try {
		stmts = duckdb_compat::ParseStatements(context, trimmed);
	} catch (const std::exception &ex) {
		throw InvalidInputException(
		    "decide_plot: invalid source SQL (%s). Fix: pass a catalog relation name or a single read-only SELECT "
		    "statement.",
		    ex.what());
	}
	if (stmts.size() != 1 || !stmts[0] || stmts[0]->type != StatementType::SELECT_STATEMENT) {
		throw InvalidInputException(
		    "decide_plot: source must be a catalog relation name or a single read-only SELECT statement. Fix: remove "
		    "extra statements or DDL/DML.");
	}

	string err;
	if (!VerifyDecideSqlBind(context, trimmed, err)) {
		throw InvalidInputException(
		    "decide_plot: source SELECT query failed to bind (%s). Fix: check referenced tables and columns.", err);
	}
	return trimmed;
}

DecidePlotSchemaProfile ProfileDataSql(ClientContext &context, const string &data_sql,
                                       const vector<string> &referenced_tables) {
	DecidePlotSchemaProfile profile;
	if (!context.db) {
		throw InvalidInputException("decide_plot: missing database instance for profiling");
	}
	Connection ro_conn(*context.db);
	const string probe_sql = "SELECT * FROM (" + data_sql + ") AS _decide_plot_src LIMIT " +
	                         std::to_string(PROFILE_ROW_LIMIT);
	auto res = ro_conn.Query(probe_sql);
	if (!res || res->HasError()) {
		string err = res ? res->GetError() : "unknown error";
		throw InvalidInputException(
		    "decide_plot: failed to profile data query on read-only connection (%s). Fix: ensure referenced tables are "
		    "committed permanent or attached tables (not TEMP).",
		    err);
	}

	const idx_t ncols = res->ColumnCount();
	const idx_t nrows = res->RowCount();
	profile.row_count = nrows;
	profile.columns.resize(ncols);

	vector<unordered_set<string>> distinct_sets(ncols);
	const auto res_names = duckdb_compat::ResultNames(*res);
	const auto &res_types = duckdb_compat::ResultTypes(*res);
	for (idx_t c = 0; c < ncols; c++) {
		profile.columns[c].name = res_names[c];
		profile.columns[c].type_name = res_types[c].ToString();
		profile.columns[c].category = ClassifyDuckDBType(res_types[c]);
	}
	for (idx_t r = 0; r < nrows; r++) {
		for (idx_t c = 0; c < ncols; c++) {
			auto val = duckdb_compat::ResultValue(*res, c, r);
			if (!val.IsNull()) {
				profile.columns[c].non_null_count++;
				distinct_sets[c].insert(val.ToString());
			}
		}
	}
	for (idx_t c = 0; c < ncols; c++) {
		profile.columns[c].distinct_count = distinct_sets[c].size();
	}

	// Enrich with catalog COMMENT ON TABLE / COMMENT ON COLUMN when referenced_tables are known.
	if (!referenced_tables.empty()) {
		try {
			DecideSqlScope scope;
			scope.tables = referenced_tables;
			auto rels = DecideIntrospectCatalog(context, scope);
			for (const auto &rel : rels) {
				if (profile.table_comment.empty() && !rel.comment.empty()) {
					profile.table_comment = rel.comment;
				}
				for (const auto &cat_col : rel.columns) {
					if (cat_col.comment.empty()) {
						continue;
					}
					for (auto &pcol : profile.columns) {
						if (pcol.comment.empty() && StringUtil::CIEquals(pcol.name, cat_col.name)) {
							pcol.comment = cat_col.comment;
						}
					}
				}
			}
		} catch (...) {
			// Best-effort catalog comment enrichment.
		}
	}
	return profile;
}

string ChartOptionLabel(const string &chart_type) {
	if (chart_type == "KPI") {
		return "KPI: single numeric KPI metric";
	}
	if (chart_type == "LINECHART") {
		return "LINECHART: time-series line chart over dates or months";
	}
	if (chart_type == "BARCHART") {
		return "BARCHART: bar chart comparing categories";
	}
	if (chart_type == "BARCHART_STACKED") {
		return "BARCHART_STACKED: stacked bar chart by category and group";
	}
	if (chart_type == "BOXPLOT") {
		return "BOXPLOT: box plot distribution across groups";
	}
	if (chart_type == "HEATMAP") {
		return "HEATMAP: heatmap matrix across two categories";
	}
	if (chart_type == "SCATTER") {
		return "SCATTER: scatter plot of two numeric metrics";
	}
	return "TABLE: raw spreadsheet listing";
}

bool ExactWhitelistLookup(const DecideAnswer &ans, const vector<string> &whitelist, string &selected_out,
                          double &prob_out) {
	if (ans.refused || std::isnan(ans.probability) || ans.choice.empty()) {
		return false;
	}
	for (const auto &opt : whitelist) {
		if (ans.choice == opt) {
			selected_out = opt;
			prob_out = ans.probability;
			return true;
		}
	}
	return false;
}

string BuildSchemaStateDescription(const string &prompt, const DecidePlotSchemaProfile &profile) {
	string state = "Visualization request: " + CleanSingleLine(prompt, 240) + "\n";
	if (!profile.table_comment.empty()) {
		state += "Dataset context: " + CleanSingleLine(profile.table_comment, 160) + "\n";
	}
	state += "Rows: " + std::to_string(profile.row_count) + "\nFields:\n";
	for (const auto &col : profile.columns) {
		state += "- " + col.name + " (" + col.category + ", " + col.type_name +
		         ", distinct=" + std::to_string(col.distinct_count) + ")";
		if (!col.comment.empty()) {
			state += ": " + CleanSingleLine(col.comment, 100);
		}
		state += "\n";
	}
	return state;
}

string BuildPlotDecisionsJson(const DecidePlotChoice &choice, const vector<string> &allowed_types,
                              const string &sql_decisions_json, const DecideEvalStats &stats, bool had_refusal) {
	auto *doc = yyjson_mut_doc_new(nullptr);
	auto *root = yyjson_mut_obj(doc);
	yyjson_mut_doc_set_root(doc, root);

	yyjson_mut_obj_add_str(doc, root, "chart_type", choice.chart_type.c_str());
	if (!choice.x_col.empty()) {
		yyjson_mut_obj_add_str(doc, root, "x_col", choice.x_col.c_str());
	}
	if (!choice.y_col.empty()) {
		yyjson_mut_obj_add_str(doc, root, "y_col", choice.y_col.c_str());
	}
	if (!choice.category_col.empty() && choice.category_col != "NONE") {
		yyjson_mut_obj_add_str(doc, root, "category_col", choice.category_col.c_str());
	}
	yyjson_mut_obj_add_bool(doc, root, "percent_yformat", choice.emit_percent_yformat);
	yyjson_mut_obj_add_bool(doc, root, "refused_fallback", had_refusal);

	auto *wl_arr = yyjson_mut_arr(doc);
	for (const auto &t : allowed_types) {
		yyjson_mut_arr_add_str(doc, wl_arr, t.c_str());
	}
	yyjson_mut_obj_add_val(doc, root, "allowed_chart_types", wl_arr);

	if (!sql_decisions_json.empty()) {
		auto *sdoc = yyjson_read(sql_decisions_json.data(), sql_decisions_json.size(), 0);
		if (sdoc) {
			auto *sval = yyjson_val_mut_copy(doc, yyjson_doc_get_root(sdoc));
			yyjson_mut_obj_add_val(doc, root, "sql_decisions", sval);
			yyjson_doc_free(sdoc);
		}
	}

	string mjson = DecideStatsToJson(stats);
	auto *mdoc = yyjson_read(mjson.data(), mjson.size(), 0);
	if (mdoc) {
		auto *mval = yyjson_val_mut_copy(doc, yyjson_doc_get_root(mdoc));
		yyjson_mut_obj_add_val(doc, root, "metrics", mval);
		yyjson_doc_free(mdoc);
	}

	char *raw = yyjson_mut_write(doc, 0, nullptr);
	string out = raw ? string(raw) : "{}";
	if (raw) {
		free(raw);
	}
	yyjson_mut_doc_free(doc);
	return out;
}

bool VerifyPlotSql(ClientContext &context, const string &plot_sql, const string &uncasted_sql, string &err_out) {
	err_out.clear();
	// 1. Always verify plot_sql parses as a single SELECT_STATEMENT.
	try {
		auto stmts = duckdb_compat::ParseStatements(context, plot_sql);
		if (stmts.size() != 1 || !stmts[0] || stmts[0]->type != StatementType::SELECT_STATEMENT) {
			err_out = "generated plot_sql did not parse as a single SELECT statement";
			return false;
		}
	} catch (const std::exception &ex) {
		err_out = ex.what();
		return false;
	}

	// 2. Always verify the uncasted projection + data_sql binds cleanly against the live catalog.
	if (!VerifyDecideSqlBind(context, uncasted_sql, err_out)) {
		return false;
	}

	// 3. When anofox_visualization custom role types exist in DuckDB's live TypeCatalogEntry,
	//    verify the full ::ROLE plot_sql binds directly.
	if (DecidePlotHasVisualizationTypes(context)) {
		if (!VerifyDecideSqlBind(context, plot_sql, err_out)) {
			return false;
		}
	}
	return true;
}

DecidePlotResult ExecuteDecidePlot(ClientContext &context, const DecidePlotOptions &opts,
                                   DecideEvalStats &eval_stats_out) {
	DecidePlotResult res;
	DecideScopedStats scoped_stats;

	string data_sql;
	vector<string> referenced_tables;
	string sql_decisions_json;

	// Step 1: Obtain data_sql (either from explicit source or ExecuteDecideSql)
	if (opts.has_source) {
		data_sql = ValidateAndWrapSource(context, opts.source, referenced_tables);
		res.data_sql = data_sql;
		res.has_data_sql = true;
	} else {
		auto sql_res = ExecuteDecideSql(context, opts.sql_opts);
		res.data_sql = sql_res.sql;
		res.has_data_sql = sql_res.has_sql;
		referenced_tables = sql_res.tables;
		sql_decisions_json = sql_res.decisions_json;
		if (sql_res.status != "ok" || !sql_res.bind_ok) {
			eval_stats_out = scoped_stats.Summary();
			res.status = sql_res.status;
			res.confidence = sql_res.confidence;
			res.bind_ok = false;
			res.error_detail = sql_res.has_clarification ? sql_res.clarification : sql_res.bind_error;
			res.decisions_json = EmbedMetricsInDecisionsJson(
			    sql_res.decisions_json.empty() ? "{}" : sql_res.decisions_json, eval_stats_out);
			return res;
		}
		data_sql = StripTrailingSemicolon(sql_res.sql);
	}

	// Profile data_sql with bounded LIMIT 200 on a separate read-only connection
	auto profile = ProfileDataSql(context, data_sql, referenced_tables);

	// Step 2: Schema-constrained decomposed chart decisions
	auto allowed_types = DecidePlotAllowedChartTypes(profile);

	vector<string> temporal_cols;
	vector<string> categorical_cols;
	vector<string> numeric_cols;
	for (const auto &col : profile.columns) {
		if (col.category == "temporal") {
			temporal_cols.push_back(col.name);
		} else if (col.category == "numeric") {
			numeric_cols.push_back(col.name);
		} else {
			categorical_cols.push_back(col.name);
		}
	}

	vector<string> x_candidates;
	for (const auto &c : temporal_cols) {
		x_candidates.push_back(c);
	}
	for (const auto &c : categorical_cols) {
		x_candidates.push_back(c);
	}
	if (x_candidates.empty()) {
		for (const auto &c : numeric_cols) {
			x_candidates.push_back(c);
		}
	}

	vector<string> cat_candidates = categorical_cols;
	if (!cat_candidates.empty()) {
		cat_candidates.push_back("NONE");
	}

	DecidePlotChoice choice;
	choice.title = CleanSingleLine(opts.sql_opts.prompt, MAX_TITLE_BYTES);
	if (choice.title.empty()) {
		choice.title = CleanSingleLine(profile.table_comment, MAX_TITLE_BYTES);
	}
	if (choice.title.empty()) {
		choice.title = "Chart";
	}

	double min_prob = 1.0;
	bool had_refusal = false;

	vector<string> visual_types;
	for (const auto &ct : allowed_types) {
		if (ct != "TABLE") {
			visual_types.push_back(ct);
		}
	}

	const bool need_model = visual_types.size() > 1 || x_candidates.size() > 1 || numeric_cols.size() > 1 ||
	                        cat_candidates.size() > 1;
	if (need_model) {
		const string model_id = opts.model_from_setting ? DecideDefaultModel(context) : opts.sql_opts.model;
		auto entry = DecideResolveModel(context, "decide_plot", model_id, opts.model_from_setting,
		                                opts.sql_opts.local_only);

		vector<DecideQuestion> questions;
		vector<string> chart_option_labels;
		unordered_map<string, string> label_to_chart_type;
		if (visual_types.size() > 1) {
			DecideQuestion q;
			q.id = "chart_type";
			q.kind = "choice";
			q.instruction = "Choose the best visualization chart type for the prompt and profiled columns.";
			for (const auto &ct : visual_types) {
				string lbl = ChartOptionLabel(ct);
				label_to_chart_type[lbl] = ct;
				chart_option_labels.push_back(lbl);
				q.options.push_back(std::move(lbl));
			}
			questions.push_back(std::move(q));
		}
		if (x_candidates.size() > 1) {
			DecideQuestion q;
			q.id = "x_col";
			q.kind = "choice";
			q.instruction = "Choose the X-axis (or primary grouping/time) column.";
			q.options = x_candidates;
			questions.push_back(std::move(q));
		}
		if (numeric_cols.size() > 1) {
			DecideQuestion q;
			q.id = "y_col";
			q.kind = "choice";
			q.instruction = "Choose the primary numeric measure (Y-axis / value) column.";
			q.options = numeric_cols;
			questions.push_back(std::move(q));
		}
		if (cat_candidates.size() > 1) {
			DecideQuestion q;
			q.id = "category_col";
			q.kind = "choice";
			q.instruction = "Choose the optional series/legend category column, or NONE if a single series is best.";
			q.options = cat_candidates;
			questions.push_back(std::move(q));
		}

		DecideBatchRequest req;
		req.entry = entry;
		req.state = BuildSchemaStateDescription(opts.sql_opts.prompt, profile);
		req.questions = std::move(questions);
		req.local_only = opts.sql_opts.local_only;

		auto batch_out = DecideEvaluateBatch(context, {std::move(req)}, "decide_plot");
		unordered_map<string, DecideAnswer> ans_by_id;
		if (!batch_out.empty()) {
			for (const auto &ans : batch_out[0]) {
				ans_by_id[ans.id] = ans;
			}
		}

		// Match strictly by exact option label (never positional fast-path)
		if (visual_types.size() > 1) {
			auto it = ans_by_id.find("chart_type");
			double p = 0.0;
			string matched_label;
			if (it != ans_by_id.end() &&
			    ExactWhitelistLookup(it->second, chart_option_labels, matched_label, p)) {
				choice.chart_type = label_to_chart_type[matched_label];
				min_prob = std::min(min_prob, p);
			} else {
				choice.chart_type = "TABLE";
				min_prob = 0.0;
				had_refusal = true;
			}
		} else if (!visual_types.empty()) {
			choice.chart_type = visual_types[0];
		} else {
			choice.chart_type = allowed_types[0];
		}

		if (x_candidates.size() > 1) {
			auto it = ans_by_id.find("x_col");
			double p = 0.0;
			if (it != ans_by_id.end() && ExactWhitelistLookup(it->second, x_candidates, choice.x_col, p)) {
				min_prob = std::min(min_prob, p);
			} else {
				choice.x_col = x_candidates[0];
				had_refusal = true;
			}
		} else if (!x_candidates.empty()) {
			choice.x_col = x_candidates[0];
		}

		if (numeric_cols.size() > 1) {
			auto it = ans_by_id.find("y_col");
			double p = 0.0;
			if (it != ans_by_id.end() && ExactWhitelistLookup(it->second, numeric_cols, choice.y_col, p)) {
				min_prob = std::min(min_prob, p);
			} else {
				choice.y_col = numeric_cols[0];
				had_refusal = true;
			}
		} else if (!numeric_cols.empty()) {
			choice.y_col = numeric_cols[0];
		}

		if (cat_candidates.size() > 1) {
			auto it = ans_by_id.find("category_col");
			double p = 0.0;
			if (it != ans_by_id.end() && ExactWhitelistLookup(it->second, cat_candidates, choice.category_col, p)) {
				min_prob = std::min(min_prob, p);
			} else {
				if (it != ans_by_id.end() && it->second.refused) {
					had_refusal = true;
				}
				choice.category_col = "NONE";
			}
		} else if (!cat_candidates.empty()) {
			choice.category_col = cat_candidates[0];
		}
	} else {
		choice.chart_type = allowed_types[0];
		if (!x_candidates.empty()) {
			choice.x_col = x_candidates[0];
		}
		if (!numeric_cols.empty()) {
			choice.y_col = numeric_cols[0];
		}
		if (!cat_candidates.empty()) {
			choice.category_col = cat_candidates[0];
		}
	}

	// Enforce role-specific column invariants (no duplicate x/y on SCATTER or x/cat on HEATMAP)
	if (choice.chart_type == "SCATTER") {
		bool x_is_num = std::find(numeric_cols.begin(), numeric_cols.end(), choice.x_col) != numeric_cols.end();
		if (!x_is_num || choice.x_col == choice.y_col) {
			for (const auto &nc : numeric_cols) {
				if (nc != choice.y_col) {
					choice.x_col = nc;
					break;
				}
			}
		}
		if (choice.x_col == choice.y_col) {
			choice.chart_type = "TABLE";
		}
	}
	if (choice.chart_type == "HEATMAP") {
		if (choice.category_col.empty() || choice.category_col == "NONE" || choice.category_col == choice.x_col) {
			for (const auto &cc : categorical_cols) {
				if (cc != choice.x_col) {
					choice.category_col = cc;
					break;
				}
			}
		}
		if (choice.category_col.empty() || choice.category_col == "NONE" || choice.category_col == choice.x_col) {
			choice.chart_type = "BARCHART";
		}
	}
	if (choice.category_col == choice.x_col) {
		choice.category_col = "NONE";
	}

	// Check if y_col (or its catalog comment) indicates a rate/percentage/ratio
	for (const auto &col : profile.columns) {
		if (col.name == choice.y_col && LooksLikePercentMetric(col)) {
			choice.emit_percent_yformat = true;
			break;
		}
	}

	// Step 3: Assemble ::ROLE SQL and verify
	auto assembled = DecidePlotAssembleSql(data_sql, choice);
	string verify_err;
	const bool bind_ok = VerifyPlotSql(context, assembled.plot_sql, assembled.uncasted_sql, verify_err);

	eval_stats_out = scoped_stats.Summary();
	res.plot_sql = assembled.plot_sql;
	res.has_plot_sql = !assembled.plot_sql.empty();
	res.chart_type = choice.chart_type;
	res.has_chart_type = true;
	res.encodings = std::move(assembled.encodings);
	res.title = choice.title;
	res.has_title = true;
	res.confidence = min_prob;
	res.bind_ok = bind_ok;
	res.error_detail = verify_err;
	if (!bind_ok) {
		res.status = "bind_error";
	} else if (had_refusal || min_prob < opts.sql_opts.min_confidence) {
		res.status = "low_confidence";
	} else {
		res.status = "ok";
	}
	res.decisions_json =
	    BuildPlotDecisionsJson(choice, allowed_types, sql_decisions_json, eval_stats_out, had_refusal);
	return res;
}

// --- decide_plot / anofox_decide_plot ---

struct DecidePlotBindData : public TableFunctionData {
	DecidePlotOptions options;
	string provider;
	string device;
};

struct DecidePlotGlobalState : public GlobalTableFunctionState {
	bool emitted = false;
	DecidePlotResult result;
	DecideEvalStats eval_stats;
};

InsertionOrderPreservingMap<string> DecidePlotToString(TableFunctionToStringInput &input) {
	InsertionOrderPreservingMap<string> result;
	const auto &data = input.bind_data->Cast<DecidePlotBindData>();
	result["Model"] = data.options.sql_opts.model.empty() ? "(default)" : data.options.sql_opts.model;
	result["Provider"] = data.provider.empty() ? "(unresolved)" : data.provider;
	result["Device"] = data.device.empty() ? "(default)" : data.device;
	result["Local Only"] = data.options.sql_opts.local_only ? "true" : "false";
	result["Mode"] = data.options.has_source ? "from_source" : "end_to_end";
	result["Plan Calls"] = "0 (deferred to scan)";
	return result;
}

#if defined(__has_include) && __has_include("duckdb/main/profiler/profiling_node.hpp")
void DecidePlotGetMetrics(TableFunctionGetMetricsInput &input) {
	if (!input.global_state) {
		return;
	}
	const auto &gstate = input.global_state->Cast<DecidePlotGlobalState>();
	PopulateDecideExplainMetrics(input.operator_metrics, gstate.eval_stats);
}
#endif

unique_ptr<FunctionData> DecidePlotBind(ClientContext &context, TableFunctionBindInput &input,
                                        vector<LogicalType> &return_types, duckdb_compat::BindNames &names) {
	PostHogTelemetry::Instance().RecordFunctionCall("decide_plot");
	auto data = make_uniq<DecidePlotBindData>();
	data->options = ParseDecidePlotOptions(input, "decide_plot");
	bool model_from_setting = data->options.sql_opts.model.empty();
	if (model_from_setting) {
		data->options.sql_opts.model = DecideDefaultModel(context);
	}
	try {
		auto entry = DecideResolveModel(context, "decide_plot", data->options.sql_opts.model, model_from_setting,
		                                data->options.sql_opts.local_only);
		data->provider = entry.provider;
		if (entry.provider == "local") {
			auto dev = DecideResolveDevice(context, entry, "decide_plot", false);
			data->device = dev.device_id;
		} else {
			data->device = "remote";
		}
	} catch (...) {
		// Best-effort metadata for EXPLAIN; 0 HTTP calls.
		data->device = DecideDeviceSetting(context);
	}

	names.emplace_back("plot_sql");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("data_sql");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("chart_type");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("encodings");
	return_types.emplace_back(LogicalType::MAP(LogicalType::VARCHAR, LogicalType::VARCHAR));
	names.emplace_back("title");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("status");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("confidence");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("bind_ok");
	return_types.emplace_back(LogicalType::BOOLEAN);
	names.emplace_back("decisions");
	return_types.emplace_back(LogicalType::VARCHAR);

	return data;
}

unique_ptr<GlobalTableFunctionState> DecidePlotInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
	auto gstate = make_uniq<DecidePlotGlobalState>();
	const auto &data = input.bind_data->Cast<DecidePlotBindData>();
	gstate->result = ExecuteDecidePlot(context, data.options, gstate->eval_stats);
	return gstate;
}

void DecidePlotScan(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	(void)context;
	auto &gstate = data.global_state->Cast<DecidePlotGlobalState>();
	if (gstate.emitted) {
		output.SetCardinality(0);
		return;
	}
	gstate.emitted = true;
	const auto &r = gstate.result;

	output.SetValue(0, 0, r.has_plot_sql ? Value(r.plot_sql) : Value(LogicalType::VARCHAR));
	output.SetValue(1, 0, r.has_data_sql ? Value(r.data_sql) : Value(LogicalType::VARCHAR));
	output.SetValue(2, 0, r.has_chart_type ? Value(r.chart_type) : Value(LogicalType::VARCHAR));

	vector<Value> keys;
	vector<Value> vals;
	for (const auto &kv : r.encodings) {
		keys.emplace_back(kv.first);
		vals.emplace_back(kv.second);
	}
	output.SetValue(3, 0, Value::MAP(LogicalType::VARCHAR, LogicalType::VARCHAR, std::move(keys), std::move(vals)));
	output.SetValue(4, 0, r.has_title ? Value(r.title) : Value(LogicalType::VARCHAR));
	output.SetValue(5, 0, Value(r.status));
	output.SetValue(6, 0, Value::DOUBLE(r.confidence));
	output.SetValue(7, 0, Value::BOOLEAN(r.bind_ok));
	output.SetValue(8, 0, Value(r.decisions_json));
	output.SetCardinality(1);
}

// --- decide_plot_query / anofox_decide_plot_query (bind_replace -> SubqueryRef) ---

unique_ptr<TableRef> DecidePlotQueryBindReplace(ClientContext &context, TableFunctionBindInput &input) {
	PostHogTelemetry::Instance().RecordFunctionCall("decide_plot_query");
	auto opts = ParseDecidePlotOptions(input, "decide_plot_query");
	if (!DecidePlotHasVisualizationTypes(context)) {
		throw InvalidInputException(
		    "decide_plot_query: anofox_visualization role types (XAXIS, BARCHART, TITLE) are not registered in the "
		    "catalog. Fix: LOAD anofox_visualization; or use DECIDE PLOT SQL '...' / decide_plot(...) to inspect the "
		    "generated SQL");
	}
	DecideEvalStats eval_stats;
	auto res = ExecuteDecidePlot(context, opts, eval_stats);
	if (res.status != "ok" || !res.bind_ok) {
		string detail = res.error_detail;
		if (detail.empty()) {
			detail = "confidence=" + StringUtil::Format("%.2f", res.confidence);
		}
		throw InvalidInputException(
		    "decide_plot_query failed with status '%s': %s. Inspect the generated SQL with: SELECT * FROM decide_plot(%s)",
		    res.status, detail, SQLString::ToString(opts.sql_opts.prompt));
	}
	string err;
	auto stmt = VerifyDecideSqlBind(context, res.plot_sql, err);
	if (!stmt) {
		throw InvalidInputException(
		    "decide_plot_query bind verification failed: %s. Inspect with: SELECT * FROM decide_plot(%s)", err,
		    SQLString::ToString(opts.sql_opts.prompt));
	}
	return make_uniq<SubqueryRef>(std::move(stmt));
}

void AddDecidePlotNamedParams(TableFunction &tf) {
	AddDecideSqlNamedParams(tf);
	duckdb_compat::AddNamedParameter(tf, "source", LogicalType::VARCHAR);
}

} // namespace

vector<string> DecidePlotAllowedChartTypes(const DecidePlotSchemaProfile &profile) {
	idx_t n_temporal = 0;
	idx_t n_categorical = 0;
	idx_t n_numeric = 0;
	for (const auto &col : profile.columns) {
		if (col.category == "temporal") {
			n_temporal++;
		} else if (col.category == "numeric") {
			n_numeric++;
		} else {
			n_categorical++;
		}
	}

	vector<string> allowed;
	if (profile.row_count == 1 && n_numeric >= 1) {
		allowed.push_back("KPI");
	}
	if (n_temporal >= 1 && n_numeric >= 1) {
		allowed.push_back("LINECHART");
	}
	if (n_categorical >= 1 && n_numeric >= 1) {
		allowed.push_back("BARCHART");
		if (n_categorical + n_temporal >= 2) {
			allowed.push_back("BARCHART_STACKED");
		}
		allowed.push_back("BOXPLOT");
	}
	if (n_categorical >= 2 && n_numeric >= 1) {
		allowed.push_back("HEATMAP");
	}
	if (n_numeric >= 2) {
		allowed.push_back("SCATTER");
	}
	allowed.push_back("TABLE");
	return allowed;
}

DecidePlotAssembled DecidePlotAssembleSql(const string &data_sql, const DecidePlotChoice &choice) {
	DecidePlotAssembled out;
	const string clean_data = StripTrailingSemicolon(data_sql);
	const string title_lit = QuoteLit(choice.title);
	const bool has_cat = !choice.category_col.empty() && choice.category_col != "NONE" &&
	                     choice.category_col != choice.x_col;

	string proj;
	string uncasted_proj;

	if (choice.chart_type == "KPI") {
		const string yq = QuoteIdent(choice.y_col);
		proj = yq + "::KPI, " + title_lit + "::TITLE";
		uncasted_proj = yq + ", " + title_lit + " AS _title";
		out.encodings.emplace_back("KPI", choice.y_col);
	} else if (choice.chart_type == "HEATMAP") {
		const string xq = QuoteIdent(choice.x_col);
		const string cq = QuoteIdent(choice.category_col);
		const string yq = QuoteIdent(choice.y_col);
		proj = xq + "::XAXIS, " + cq + "::YAXIS, " + yq + "::HEATMAP, ''::DATALABELS, " + title_lit + "::TITLE";
		uncasted_proj = xq + ", " + cq + ", " + yq + ", '' AS _datalabels, " + title_lit + " AS _title";
		out.encodings.emplace_back("XAXIS", choice.x_col);
		out.encodings.emplace_back("YAXIS", choice.category_col);
		out.encodings.emplace_back("HEATMAP", choice.y_col);
		out.encodings.emplace_back("DATALABELS", "");
	} else if (choice.chart_type == "LINECHART" || choice.chart_type == "BARCHART" ||
	           choice.chart_type == "BARCHART_STACKED" || choice.chart_type == "SCATTER" ||
	           choice.chart_type == "BOXPLOT") {
		const string xq = QuoteIdent(choice.x_col);
		const string yq = QuoteIdent(choice.y_col);
		proj = xq + "::XAXIS";
		uncasted_proj = xq;
		out.encodings.emplace_back("XAXIS", choice.x_col);

		if (has_cat) {
			const string cq = QuoteIdent(choice.category_col);
			proj += ", " + cq + "::CATEGORY";
			uncasted_proj += ", " + cq;
			out.encodings.emplace_back("CATEGORY", choice.category_col);
		}
		proj += ", " + yq + "::" + choice.chart_type;
		uncasted_proj += ", " + yq;
		out.encodings.emplace_back(choice.chart_type, choice.y_col);

		if (choice.emit_percent_yformat) {
			proj += ", 'percent'::YFORMAT";
			uncasted_proj += ", 'percent' AS _yformat";
			out.encodings.emplace_back("YFORMAT", "percent");
		}
		proj += ", " + title_lit + "::TITLE";
		uncasted_proj += ", " + title_lit + " AS _title";
	} else {
		// TABLE fallback
		proj = "*, " + title_lit + "::TITLE";
		uncasted_proj = "*, " + title_lit + " AS _title";
		out.encodings.emplace_back("TABLE", "*");
	}
	out.encodings.emplace_back("TITLE", choice.title);

	out.plot_sql = "SELECT " + proj + " FROM (" + clean_data + ")";
	out.uncasted_sql = "SELECT " + uncasted_proj + " FROM (" + clean_data + ")";
	return out;
}

template <class C = Catalog, class QN = QualifiedName>
auto LookupTypeEntry(ClientContext &context, const string &name, int)
    -> decltype(C::template GetEntry<TypeCatalogEntry>(
        context,
        QN(duckdb_compat::Ident(INVALID_CATALOG), duckdb_compat::Ident(INVALID_SCHEMA), duckdb_compat::Ident(name)),
        OnEntryNotFound::RETURN_NULL)) {
	return C::template GetEntry<TypeCatalogEntry>(
	    context,
	    QN(duckdb_compat::Ident(INVALID_CATALOG), duckdb_compat::Ident(INVALID_SCHEMA), duckdb_compat::Ident(name)),
	    OnEntryNotFound::RETURN_NULL);
}

template <class C = Catalog>
auto LookupTypeEntry(ClientContext &context, const string &name, long)
    -> decltype(C::template GetEntry<TypeCatalogEntry>(context, INVALID_CATALOG, INVALID_SCHEMA, name,
                                                       OnEntryNotFound::RETURN_NULL)) {
	return C::template GetEntry<TypeCatalogEntry>(context, INVALID_CATALOG, INVALID_SCHEMA, name,
	                                              OnEntryNotFound::RETURN_NULL);
}

bool DecidePlotHasVisualizationTypes(ClientContext &context) {
	auto has_type = [&](const string &name) { return LookupTypeEntry(context, name, 0) != nullptr; };
	return has_type("XAXIS") && has_type("BARCHART") && has_type("TITLE");
}

void RegisterDecidePlot(ExtensionLoader &loader) {
	const auto V = LogicalType::VARCHAR;

	// 1. anofox_decide_plot / decide_plot
	{
		TableFunctionSet set("anofox_decide_plot");
		TableFunction tf1("anofox_decide_plot", {V}, DECIDE_GUARD(DecidePlotScan), DECIDE_GUARD(DecidePlotBind),
		                  DECIDE_GUARD(DecidePlotInitGlobal));
		AddDecidePlotNamedParams(tf1);
#if defined(__has_include) && __has_include("duckdb/main/profiler/profiling_node.hpp")
		AttachDecideExplainHooks(tf1, DecidePlotToString, DecidePlotGetMetrics);
#else
		AttachDecideExplainHooks(tf1, DecidePlotToString, nullptr);
#endif
		set.AddFunction(std::move(tf1));

		TableFunction tf2("anofox_decide_plot", {V, V}, DECIDE_GUARD(DecidePlotScan), DECIDE_GUARD(DecidePlotBind),
		                  DECIDE_GUARD(DecidePlotInitGlobal));
		AddDecidePlotNamedParams(tf2);
#if defined(__has_include) && __has_include("duckdb/main/profiler/profiling_node.hpp")
		AttachDecideExplainHooks(tf2, DecidePlotToString, DecidePlotGetMetrics);
#else
		AttachDecideExplainHooks(tf2, DecidePlotToString, nullptr);
#endif
		set.AddFunction(std::move(tf2));

		RegisterTableFunctionSetWithAlias(
		    loader, std::move(set), "decide_plot",
		    DecideDocs(
		        "Synthesize and verify an anofox-visualization ::ROLE SQL query (::XAXIS, ::YAXIS, ::CATEGORY, "
		        "::BARCHART, ::BARCHART_STACKED, ::LINECHART, ::SCATTER, ::HEATMAP, ::BOXPLOT, ::KPI, ::TABLE, "
		        "::YFORMAT, ::TITLE) from a natural-language prompt and optional source relation or SELECT query.",
		        "viz",
		        {{{"prompt"},
		          {V},
		          "SELECT chart_type, status, bind_ok FROM decide_plot('Count tickets', template := 'FROM tickets SELECT ?agg[COUNT, MAX](id) AS n', model := 'stub', verify := false);"},
		         {{"prompt", "template"},
		          {V, V},
		          "SELECT chart_type, status, bind_ok FROM decide_plot('Count tickets', 'FROM tickets SELECT ?agg[COUNT, MAX](id) AS n', model := 'stub', verify := false);"}}));
	}

	// 2. anofox_decide_plot_query / decide_plot_query (bind_replace)
	{
		TableFunctionSet set("anofox_decide_plot_query");
		TableFunction tf1("anofox_decide_plot_query", {V}, nullptr, nullptr, nullptr);
		tf1.bind_replace = DECIDE_GUARD(DecidePlotQueryBindReplace);
		AddDecidePlotNamedParams(tf1);
		set.AddFunction(std::move(tf1));

		TableFunction tf2("anofox_decide_plot_query", {V, V}, nullptr, nullptr, nullptr);
		tf2.bind_replace = DECIDE_GUARD(DecidePlotQueryBindReplace);
		AddDecidePlotNamedParams(tf2);
		set.AddFunction(std::move(tf2));

		RegisterTableFunctionSetWithAlias(
		    loader, std::move(set), "decide_plot_query",
		    DecideDocs(
		        "Synthesize and execute an anofox-visualization ::ROLE SQL query directly via bind_replace "
		        "(SubqueryRef) when anofox_visualization role types are registered, or throw an actionable Fix: error "
		        "pointing to LOAD anofox_visualization or decide_plot(...).",
		        "viz",
		        {{{"prompt"},
		          {V},
		          "SELECT chart_type, status FROM decide_plot('Count tickets', template := 'FROM tickets SELECT ?agg[COUNT, MAX](id) AS n', model := 'stub', verify := false);"},
		         {{"prompt", "template"},
		          {V, V},
		          "SELECT chart_type, status FROM decide_plot('Count tickets', 'FROM tickets SELECT ?agg[COUNT, MAX](id) AS n', model := 'stub', verify := false);"}}));
	}
}

} // namespace anofox
} // namespace duckdb
