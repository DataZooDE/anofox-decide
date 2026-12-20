#include "decide_sql.hpp"

#include "anofox_function_alias.hpp"
#include "decide_function_docs.hpp"
#include "decide_inline_compile.hpp"
#include "decide_provider.hpp"
#include "decide_sql_catalog.hpp"
#include "decide_sql_engine.hpp"
#include "decide_stats.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/parser/tableref/subqueryref.hpp"
#include "duckdb_compat.hpp"
#include "telemetry.hpp"
#include "yyjson.hpp"

#include <cmath>

namespace duckdb {
namespace anofox {

namespace {
using namespace duckdb_yyjson;

constexpr idx_t MAX_CHOOSE_TEMPLATES = 32;
constexpr idx_t MAX_COMPOSE_PARTS = 16;

bool IsBlankString(const string &s) {
	string copy = s;
	StringUtil::Trim(copy);
	return copy.empty();
}

template <class ID>
auto KeyToStrImpl(const ID &id, int) -> decltype(id.GetIdentifierName()) {
	return id.GetIdentifierName();
}
inline const string &KeyToStrImpl(const string &id, long) {
	return id;
}

bool IsValidComposeIdentifier(const string &name) {
	if (name.empty()) {
		return false;
	}
	auto is_alpha_or_us = [](unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; };
	auto is_alnum_or_us = [&](unsigned char c) { return is_alpha_or_us(c) || (c >= '0' && c <= '9'); };
	if (!is_alpha_or_us(static_cast<unsigned char>(name[0]))) {
		return false;
	}
	for (size_t i = 1; i < name.size(); ++i) {
		if (!is_alnum_or_us(static_cast<unsigned char>(name[i]))) {
			return false;
		}
	}
	return true;
}

void ParseNamedTemplatesValue(const Value &val, const char *func_name, vector<DecideSqlNamedTemplate> &out) {
	out.clear();
	unordered_set<string> seen_names;
	if (val.type().id() == LogicalTypeId::MAP) {
		for (const auto &entry : MapValue::GetChildren(val)) {
			const auto &kv = StructValue::GetChildren(entry);
			if (kv.size() != 2 || kv[0].IsNull() || kv[1].IsNull()) {
				throw InvalidInputException("%s: templates MAP entries must have non-NULL VARCHAR key and SQL value",
				                            func_name);
			}
			DecideSqlNamedTemplate t;
			t.name = kv[0].ToString();
			t.sql = kv[1].ToString();
			if (!IsValidComposeIdentifier(t.name)) {
				throw InvalidInputException(
				    "%s: template name '%s' must be a non-empty SQL identifier ([A-Za-z_][A-Za-z0-9_]*)", func_name,
				    t.name);
			}
			if (!seen_names.insert(StringUtil::Lower(t.name)).second) {
				throw InvalidInputException("%s: duplicate template name '%s'", func_name, t.name);
			}
			if (IsBlankString(t.sql)) {
				throw InvalidInputException("%s: template '%s' has empty SQL", func_name, t.name);
			}
			out.push_back(std::move(t));
		}
	} else if (val.type().id() == LogicalTypeId::LIST) {
		for (const auto &elem : ListValue::GetChildren(val)) {
			if (elem.IsNull() || elem.type().id() != LogicalTypeId::STRUCT) {
				throw InvalidInputException(
				    "%s: templates LIST elements must be non-NULL STRUCT(name, [description,] sql)", func_name);
			}
			const auto &fields = StructType::GetChildTypes(elem.type());
			const auto &children = StructValue::GetChildren(elem);
			DecideSqlNamedTemplate t;
			bool has_name = false;
			bool has_sql = false;
			for (idx_t i = 0; i < fields.size() && i < children.size(); i++) {
				const auto &field_key = KeyToStrImpl(fields[i].first, 0);
				const auto fname = StringUtil::Lower(field_key);
				if (children[i].IsNull()) {
					continue;
				}
				if (fname == "name") {
					t.name = children[i].ToString();
					has_name = true;
				} else if (fname == "description" || fname == "desc") {
					t.description = children[i].ToString();
				} else if (fname == "sql") {
					t.sql = children[i].ToString();
					has_sql = true;
				} else {
					throw InvalidInputException("%s: unknown field '%s' in templates STRUCT", func_name, field_key);
				}
			}
			if (!has_name || !has_sql) {
				throw InvalidInputException("%s: templates STRUCT requires non-NULL 'name' and 'sql' fields", func_name);
			}
			if (!IsValidComposeIdentifier(t.name)) {
				throw InvalidInputException(
				    "%s: template name '%s' must be a non-empty SQL identifier ([A-Za-z_][A-Za-z0-9_]*)", func_name,
				    t.name);
			}
			if (!seen_names.insert(StringUtil::Lower(t.name)).second) {
				throw InvalidInputException("%s: duplicate template name '%s'", func_name, t.name);
			}
			if (IsBlankString(t.sql)) {
				throw InvalidInputException("%s: template '%s' has empty SQL", func_name, t.name);
			}
			out.push_back(std::move(t));
		}
	} else {
		throw InvalidInputException(
		    "%s: templates must be MAP(VARCHAR, VARCHAR) or LIST(STRUCT(name, [description,] sql))", func_name);
	}
	if (out.empty()) {
		throw InvalidInputException("%s: templates cannot be empty", func_name);
	}
	if (out.size() > MAX_CHOOSE_TEMPLATES) {
		throw InvalidInputException("%s: templates exceeds maximum of %llu candidates (got %llu)", func_name,
		                            static_cast<unsigned long long>(MAX_CHOOSE_TEMPLATES),
		                            static_cast<unsigned long long>(out.size()));
	}
}

void ParseTemplatePartsValue(const Value &val, const char *func_name, vector<DecideSqlTemplatePart> &out) {
	out.clear();
	unordered_set<string> seen_names;
	if (val.type().id() == LogicalTypeId::MAP) {
		for (const auto &entry : MapValue::GetChildren(val)) {
			const auto &kv = StructValue::GetChildren(entry);
			if (kv.size() != 2 || kv[0].IsNull() || kv[1].IsNull()) {
				throw InvalidInputException("%s: parts MAP entries must have non-NULL VARCHAR key and SQL value",
				                            func_name);
			}
			DecideSqlTemplatePart p;
			p.name = kv[0].ToString();
			p.sql = kv[1].ToString();
			if (!IsValidComposeIdentifier(p.name)) {
				throw InvalidInputException(
				    "%s: part name '%s' must be a non-empty SQL identifier ([A-Za-z_][A-Za-z0-9_]*)", func_name, p.name);
			}
			if (!seen_names.insert(StringUtil::Lower(p.name)).second) {
				throw InvalidInputException("%s: duplicate part name '%s'", func_name, p.name);
			}
			if (IsBlankString(p.sql)) {
				throw InvalidInputException("%s: part '%s' has empty SQL", func_name, p.name);
			}
			out.push_back(std::move(p));
		}
	} else if (val.type().id() == LogicalTypeId::LIST) {
		for (const auto &elem : ListValue::GetChildren(val)) {
			if (elem.IsNull() || elem.type().id() != LogicalTypeId::STRUCT) {
				throw InvalidInputException(
				    "%s: parts LIST elements must be non-NULL STRUCT(name, [description,] [on,] sql)", func_name);
			}
			const auto &fields = StructType::GetChildTypes(elem.type());
			const auto &children = StructValue::GetChildren(elem);
			DecideSqlTemplatePart p;
			bool has_name = false;
			bool has_sql = false;
			for (idx_t i = 0; i < fields.size() && i < children.size(); i++) {
				const auto &field_key = KeyToStrImpl(fields[i].first, 0);
				const auto fname = StringUtil::Lower(field_key);
				if (children[i].IsNull()) {
					continue;
				}
				if (fname == "name") {
					p.name = children[i].ToString();
					has_name = true;
				} else if (fname == "description" || fname == "desc") {
					p.description = children[i].ToString();
				} else if (fname == "on" || fname == "join_on") {
					p.join_on = children[i].ToString();
				} else if (fname == "sql") {
					p.sql = children[i].ToString();
					has_sql = true;
				} else {
					throw InvalidInputException("%s: unknown field '%s' in parts STRUCT", func_name, field_key);
				}
			}
			if (!has_name || !has_sql) {
				throw InvalidInputException("%s: parts STRUCT requires non-NULL 'name' and 'sql' fields", func_name);
			}
			if (!IsValidComposeIdentifier(p.name)) {
				throw InvalidInputException(
				    "%s: part name '%s' must be a non-empty SQL identifier ([A-Za-z_][A-Za-z0-9_]*)", func_name, p.name);
			}
			if (!seen_names.insert(StringUtil::Lower(p.name)).second) {
				throw InvalidInputException("%s: duplicate part name '%s'", func_name, p.name);
			}
			if (IsBlankString(p.sql)) {
				throw InvalidInputException("%s: part '%s' has empty SQL", func_name, p.name);
			}
			out.push_back(std::move(p));
		}
	} else {
		throw InvalidInputException(
		    "%s: parts must be MAP(VARCHAR, VARCHAR) or LIST(STRUCT(name, [description,] [on,] sql))", func_name);
	}
	if (out.empty()) {
		throw InvalidInputException("%s: parts cannot be empty", func_name);
	}
	if (out.size() > MAX_COMPOSE_PARTS) {
		throw InvalidInputException("%s: parts exceeds maximum of %llu parts (got %llu)", func_name,
		                            static_cast<unsigned long long>(MAX_COMPOSE_PARTS),
		                            static_cast<unsigned long long>(out.size()));
	}
}

void AddDecideSqlNamedParams(TableFunction &tf) {
	duckdb_compat::AddNamedParameter(tf, "template", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "templates", LogicalType::ANY);
	duckdb_compat::AddNamedParameter(tf, "parts", LogicalType::ANY);
	duckdb_compat::AddNamedParameter(tf, "combine", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "part_threshold", LogicalType::DOUBLE);
	duckdb_compat::AddNamedParameter(tf, "model", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "local_only", LogicalType::BOOLEAN);
	duckdb_compat::AddNamedParameter(tf, "catalog", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "schema", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "tables", LogicalType::LIST(LogicalType::VARCHAR));
	duckdb_compat::AddNamedParameter(tf, "min_confidence", LogicalType::DOUBLE);
	duckdb_compat::AddNamedParameter(tf, "sample_values", LogicalType::BOOLEAN);
	duckdb_compat::AddNamedParameter(tf, "sample_limit", LogicalType::BIGINT);
	duckdb_compat::AddNamedParameter(tf, "reference_date", LogicalType::DATE);
	duckdb_compat::AddNamedParameter(tf, "verify", LogicalType::BOOLEAN);
}

DecideSqlOptions ParseDecideSqlOptions(TableFunctionBindInput &input, const char *func_name) {
	DecideSqlOptions opts;
	if (input.inputs.empty() || input.inputs[0].IsNull()) {
		throw InvalidInputException("%s: prompt (first argument) cannot be NULL", func_name);
	}
	opts.prompt = input.inputs[0].ToString();
	if (input.inputs.size() >= 2 && !input.inputs[1].IsNull()) {
		opts.template_sql = input.inputs[1].ToString();
	}

	for (const auto &kv : input.named_parameters) {
		const auto key = StringUtil::Lower(KeyToStrImpl(kv.first, 0));
		const auto &val = kv.second;
		if (val.IsNull()) {
			continue;
		}
		if (key == "template") {
			opts.template_sql = val.ToString();
		} else if (key == "templates") {
			ParseNamedTemplatesValue(val, func_name, opts.templates);
		} else if (key == "parts") {
			ParseTemplatePartsValue(val, func_name, opts.parts);
		} else if (key == "combine") {
			auto csql = val.ToString();
			if (IsBlankString(csql)) {
				throw InvalidInputException("%s: combine SQL cannot be empty", func_name);
			}
			opts.combine_sql = std::move(csql);
		} else if (key == "part_threshold") {
			double pt = DoubleValue::Get(val);
			if (!std::isfinite(pt) || pt <= 0.0 || pt >= 1.0) {
				throw InvalidInputException("%s: part_threshold must be strictly between 0.0 and 1.0 (got %g)",
				                            func_name, pt);
			}
			opts.part_threshold = pt;
		} else if (key == "model") {
			opts.model = val.ToString();
		} else if (key == "local_only") {
			opts.local_only = BooleanValue::Get(val);
		} else if (key == "catalog") {
			opts.scope.catalog = val.ToString();
		} else if (key == "schema") {
			opts.scope.schema = val.ToString();
		} else if (key == "tables") {
			for (const auto &child : ListValue::GetChildren(val)) {
				if (!child.IsNull()) {
					opts.scope.tables.push_back(child.ToString());
				}
			}
		} else if (key == "min_confidence") {
			opts.min_confidence = RequireThresholdDouble(DoubleValue::Get(val), func_name);
		} else if (key == "sample_values") {
			opts.scope.sample_values = BooleanValue::Get(val);
			opts.sample_values_explicit = true;
		} else if (key == "sample_limit") {
			auto lim = BigIntValue::Get(val);
			if (lim > 0) {
				opts.scope.sample_limit = static_cast<idx_t>(lim);
			}
		} else if (key == "reference_date") {
			opts.reference_date_iso = Date::ToString(DateValue::Get(val));
		} else if (key == "verify") {
			opts.verify = BooleanValue::Get(val);
		}
	}

	const bool has_template = opts.template_sql.has_value() && !opts.template_sql->empty();
	const bool has_templates = !opts.templates.empty();
	const bool has_parts = !opts.parts.empty();
	if ((has_template ? 1 : 0) + (has_templates ? 1 : 0) + (has_parts ? 1 : 0) > 1) {
		throw InvalidInputException("%s: template, templates, and parts are mutually exclusive", func_name);
	}
	if (opts.combine_sql.has_value() && !has_parts) {
		throw InvalidInputException("%s: combine requires parts to be specified", func_name);
	}
	return opts;
}

// --- decide_sql / anofox_decide_sql ---

struct DecideSqlBindData : public TableFunctionData {
	DecideSqlOptions options;
};

struct DecideSqlGlobalState : public GlobalTableFunctionState {
	bool emitted = false;
	DecideSqlResult result;
	DecideEvalStats eval_stats;
};

string EmbedMetricsInDecisionsJson(const string &decisions_json, const DecideEvalStats &stats) {
	if (decisions_json.find("\"metrics\"") != string::npos) {
		return decisions_json;
	}
	auto *doc = yyjson_read(decisions_json.data(), decisions_json.size(), 0);
	if (!doc) {
		return decisions_json;
	}
	auto *mut_doc = yyjson_doc_mut_copy(doc, nullptr);
	yyjson_doc_free(doc);
	if (!mut_doc) {
		return decisions_json;
	}
	auto *root = yyjson_mut_doc_get_root(mut_doc);
	if (root && yyjson_mut_is_obj(root)) {
		string mjson = DecideStatsToJson(stats);
		auto *mdoc = yyjson_read(mjson.data(), mjson.size(), 0);
		if (mdoc) {
			auto *mval = yyjson_val_mut_copy(mut_doc, yyjson_doc_get_root(mdoc));
			yyjson_mut_obj_add_val(mut_doc, root, "metrics", mval);
			yyjson_doc_free(mdoc);
		}
	}
	char *raw = yyjson_mut_write(mut_doc, 0, nullptr);
	string out = raw ? string(raw) : decisions_json;
	if (raw) {
		free(raw);
	}
	yyjson_mut_doc_free(mut_doc);
	return out;
}

InsertionOrderPreservingMap<string> DecideSqlToString(TableFunctionToStringInput &input) {
	InsertionOrderPreservingMap<string> result;
	const auto &data = input.bind_data->Cast<DecideSqlBindData>();
	result["Model"] = data.options.model.empty() ? "(default)" : data.options.model;
	result["Local Only"] = data.options.local_only ? "true" : "false";
	result["Verify"] = data.options.verify ? "true" : "false";
	result["Plan Calls"] = "0 (deferred to scan)";
	return result;
}

#if __has_include("duckdb/main/profiler/profiling_node.hpp")
InsertionOrderPreservingMap<string> DecideSqlGetMetrics(TableFunctionGetMetricsInput &input) {
	InsertionOrderPreservingMap<string> result;
	if (!input.global_state) {
		return result;
	}
	const auto &gstate = input.global_state->Cast<DecideSqlGlobalState>();
	if (gstate.eval_stats.batches > 0 || gstate.eval_stats.questions_total > 0) {
		result["Model"] = gstate.eval_stats.model_id;
		result["Device"] = gstate.eval_stats.device;
		result["Model Calls"] = StringUtil::Format("%lld batches (%lld questions, %lld deduped)",
		                                           gstate.eval_stats.batches, gstate.eval_stats.questions_total,
		                                           gstate.eval_stats.questions_deduped);
		result["Inference Time"] = StringUtil::Format("%.2f ms", gstate.eval_stats.inference_ms);
		result["Tokens"] = StringUtil::Format("%lld in / %lld out", gstate.eval_stats.input_tokens,
		                                      gstate.eval_stats.output_tokens);
	}
	return result;
}
#endif

unique_ptr<FunctionData> DecideSqlBind(ClientContext &context, TableFunctionBindInput &input,
                                       vector<LogicalType> &return_types, duckdb_compat::BindNames &names) {
	(void)context;
	PostHogTelemetry::Instance().RecordFunctionCall("decide_sql");
	auto data = make_uniq<DecideSqlBindData>();
	data->options = ParseDecideSqlOptions(input, "decide_sql");

	names.emplace_back("sql");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("status");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("confidence");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("clarification");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("slots");
	return_types.emplace_back(LogicalType::MAP(LogicalType::VARCHAR, LogicalType::VARCHAR));
	names.emplace_back("tables");
	return_types.emplace_back(LogicalType::LIST(LogicalType::VARCHAR));
	names.emplace_back("bind_ok");
	return_types.emplace_back(LogicalType::BOOLEAN);
	names.emplace_back("decisions");
	return_types.emplace_back(LogicalType::VARCHAR);

	return data;
}

unique_ptr<GlobalTableFunctionState> DecideSqlInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
	auto gstate = make_uniq<DecideSqlGlobalState>();
	const auto &data = input.bind_data->Cast<DecideSqlBindData>();
	DecideScopedStats scoped_stats;
	gstate->result = ExecuteDecideSql(context, data.options);
	gstate->eval_stats = scoped_stats.Summary();
	gstate->result.decisions_json = EmbedMetricsInDecisionsJson(gstate->result.decisions_json, gstate->eval_stats);
	return gstate;
}

void DecideSqlScan(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	(void)context;
	auto &gstate = data.global_state->Cast<DecideSqlGlobalState>();
	if (gstate.emitted) {
		output.SetCardinality(0);
		return;
	}
	gstate.emitted = true;
	const auto &r = gstate.result;

	output.SetValue(0, 0, r.has_sql ? Value(r.sql) : Value(LogicalType::VARCHAR));
	output.SetValue(1, 0, Value(r.status));
	output.SetValue(2, 0, Value::DOUBLE(r.confidence));
	output.SetValue(3, 0, r.has_clarification ? Value(r.clarification) : Value(LogicalType::VARCHAR));

	vector<Value> keys;
	vector<Value> vals;
	unordered_set<string> seen_keys;
	for (const auto &kv : r.slots) {
		string base = kv.first.empty() ? "slot" : kv.first;
		string uniq_key = base;
		idx_t suffix = 2;
		while (!seen_keys.insert(uniq_key).second) {
			uniq_key = base + "_" + std::to_string(suffix++);
		}
		keys.emplace_back(uniq_key);
		vals.emplace_back(kv.second);
	}
	output.SetValue(4, 0, Value::MAP(LogicalType::VARCHAR, LogicalType::VARCHAR, std::move(keys), std::move(vals)));

	vector<Value> tbl_vals;
	for (const auto &t : r.tables) {
		tbl_vals.emplace_back(t);
	}
	output.SetValue(5, 0, Value::LIST(LogicalType::VARCHAR, std::move(tbl_vals)));
	output.SetValue(6, 0, Value::BOOLEAN(r.bind_ok));
	output.SetValue(7, 0, Value(r.decisions_json));
	output.SetCardinality(1);
}

// --- decide_query / anofox_decide_query (bind_replace -> SubqueryRef) ---

unique_ptr<TableRef> DecideQueryBindReplace(ClientContext &context, TableFunctionBindInput &input) {
	PostHogTelemetry::Instance().RecordFunctionCall("decide_query");
	auto opts = ParseDecideSqlOptions(input, "decide_query");
	auto res = ExecuteDecideSql(context, opts);
	if (res.status != "ok" || !res.bind_ok) {
		string detail = res.has_clarification ? res.clarification : res.bind_error;
		if (detail.empty()) {
			if (res.status == "fallback_recommended") {
				detail = "final intent verification failed (verify := true)";
			} else {
				detail = "confidence=" + StringUtil::Format("%.2f", res.confidence);
			}
		}
		throw InvalidInputException(
		    "decide_query failed with status '%s': %s. Inspect the generated query with: SELECT * FROM decide_sql(%s)",
		    res.status, detail, SQLString::ToString(opts.prompt));
	}
	string err;
	auto stmt = VerifyDecideSqlBind(context, res.sql, err);
	if (!stmt) {
		throw InvalidInputException("decide_query bind verification failed: %s. Inspect with: SELECT * FROM decide_sql(%s)",
		                            err, SQLString::ToString(opts.prompt));
	}
	return make_uniq<SubqueryRef>(std::move(stmt));
}

// --- decide_compile_sql / anofox_decide_compile_sql & decide_compile_query / anofox_decide_compile_query ---

void AddDecideCompileNamedParams(TableFunction &tf) {
	duckdb_compat::AddNamedParameter(tf, "model", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "local_only", LogicalType::BOOLEAN);
	duckdb_compat::AddNamedParameter(tf, "catalog", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "schema", LogicalType::VARCHAR);
	duckdb_compat::AddNamedParameter(tf, "tables", LogicalType::LIST(LogicalType::VARCHAR));
	duckdb_compat::AddNamedParameter(tf, "min_confidence", LogicalType::DOUBLE);
	duckdb_compat::AddNamedParameter(tf, "sample_values", LogicalType::BOOLEAN);
	duckdb_compat::AddNamedParameter(tf, "sample_limit", LogicalType::BIGINT);
	duckdb_compat::AddNamedParameter(tf, "reference_date", LogicalType::DATE);
}

unique_ptr<FunctionData> DecideCompileSqlBind(ClientContext &context, TableFunctionBindInput &input,
                                              vector<LogicalType> &return_types, duckdb_compat::BindNames &names) {
	(void)context;
	PostHogTelemetry::Instance().RecordFunctionCall("decide_compile_sql");
	auto data = make_uniq<DecideSqlBindData>();
	data->options = ParseDecideSqlOptions(input, "decide_compile_sql");

	names.emplace_back("sql");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("status");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("confidence");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("clarification");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("slots");
	return_types.emplace_back(LogicalType::MAP(LogicalType::VARCHAR, LogicalType::VARCHAR));
	names.emplace_back("tables");
	return_types.emplace_back(LogicalType::LIST(LogicalType::VARCHAR));
	names.emplace_back("bind_ok");
	return_types.emplace_back(LogicalType::BOOLEAN);
	names.emplace_back("decisions");
	return_types.emplace_back(LogicalType::VARCHAR);

	return data;
}

unique_ptr<GlobalTableFunctionState> DecideCompileSqlInitGlobal(ClientContext &context,
                                                                   TableFunctionInitInput &input) {
	auto gstate = make_uniq<DecideSqlGlobalState>();
	const auto &data = input.bind_data->Cast<DecideSqlBindData>();
	DecideScopedStats scoped_stats;
	gstate->result = CompileInlineDecideSql(context, data.options);
	gstate->eval_stats = scoped_stats.Summary();
	gstate->result.decisions_json = EmbedMetricsInDecisionsJson(gstate->result.decisions_json, gstate->eval_stats);
	return gstate;
}

unique_ptr<TableRef> DecideCompileQueryBindReplace(ClientContext &context, TableFunctionBindInput &input) {
	PostHogTelemetry::Instance().RecordFunctionCall("decide_compile_query");
	auto opts = ParseDecideSqlOptions(input, "decide_compile_query");
	auto res = CompileInlineDecideSql(context, opts);
	if (res.status != "ok" || !res.bind_ok) {
		string detail = res.has_clarification ? res.clarification : res.bind_error;
		if (detail.empty()) {
			detail = "confidence=" + StringUtil::Format("%.2f", res.confidence);
		}
		throw InvalidInputException(
		    "decide_compile_query failed with status '%s': %s. Inspect with: SELECT * FROM decide_compile_sql(%s)",
		    res.status, detail, SQLString::ToString(opts.prompt));
	}
	string err;
	auto stmt = VerifyDecideSqlBind(context, res.sql, err);
	if (!stmt) {
		throw InvalidInputException(
		    "decide_compile_query bind verification failed: %s. Inspect with: SELECT * FROM decide_compile_sql(%s)", err,
		    SQLString::ToString(opts.prompt));
	}
	return make_uniq<SubqueryRef>(std::move(stmt));
}

// --- decide_sql_template / anofox_decide_sql_template ---

string BuildScaffoldTemplate(ClientContext &context, const DecideSqlScope &scope) {
	auto relations = DecideIntrospectCatalog(context, scope);
	if (relations.empty()) {
		throw InvalidInputException(
		    "decide_sql_template: no tables or views matched the requested scope (check catalog/schema/tables filters)");
	}
	auto primary = relations[0];
	// When scope.tables narrowed to a single table, also introspect the broader catalog/schema
	// so direct FK neighbors are still discovered for JOIN? scaffolding.
	vector<DecideSqlRelation> all_relations = relations;
	if (!scope.tables.empty()) {
		DecideSqlScope broader = scope;
		broader.tables.clear();
		broader.sample_values = false;
		auto broader_rels = DecideIntrospectCatalog(context, broader);
		if (!broader_rels.empty()) {
			all_relations = std::move(broader_rels);
		}
	}
	vector<DecideSqlRelation> neighbors;
	unordered_set<string> neighbor_seen;
	neighbor_seen.insert(StringUtil::Lower(primary.display_name));
	auto matches_rel = [](const DecideSqlRelation &r, const string &target) {
		return StringUtil::CIEquals(r.name, target) || StringUtil::CIEquals(r.display_name, target) ||
		       StringUtil::CIEquals(r.qualified_sql, target);
	};
	for (const auto &fk : primary.foreign_keys) {
		for (const auto &rel : all_relations) {
			if (matches_rel(rel, fk.to_relation) && neighbor_seen.insert(StringUtil::Lower(rel.display_name)).second) {
				neighbors.push_back(rel);
			}
		}
	}
	for (const auto &rel : all_relations) {
		for (const auto &fk : rel.foreign_keys) {
			if (matches_rel(primary, fk.to_relation) &&
			    neighbor_seen.insert(StringUtil::Lower(rel.display_name)).second) {
				neighbors.push_back(rel);
			}
		}
	}
	if (scope.sample_values) {
		DecidePopulateSampleValues(context, primary, scope.sample_limit);
		for (auto &nb : neighbors) {
			DecidePopulateSampleValues(context, nb, scope.sample_limit);
		}
	}
	return SynthesizeTablePegTemplate(primary, neighbors, scope);
}

void DecideSqlTemplate0Fun(DataChunk &args, ExpressionState &state, Vector &result) {
	auto tpl = BuildScaffoldTemplate(state.GetContext(), DecideSqlScope {});
	duckdb_compat::ReferenceValue(result, Value(tpl), args.size());
}

void DecideSqlTemplate1Fun(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &ctx = state.GetContext();
	UnaryExecutor::Execute<string_t, string_t>(args.data[0], result, args.size(), [&](string_t tbl) {
		DecideSqlScope scope;
		scope.tables.push_back(tbl.GetString());
		return StringVector::AddString(result, BuildScaffoldTemplate(ctx, scope));
	});
}

void DecideSqlTemplate5Fun(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &ctx = state.GetContext();
	for (idx_t row = 0; row < args.size(); row++) {
		DecideSqlScope scope;
		auto v_cat = args.GetValue(0, row);
		auto v_sch = args.GetValue(1, row);
		auto v_tbls = args.GetValue(2, row);
		auto v_samp = args.GetValue(3, row);
		auto v_lim = args.GetValue(4, row);
		if (!v_cat.IsNull()) {
			scope.catalog = v_cat.ToString();
		}
		if (!v_sch.IsNull()) {
			scope.schema = v_sch.ToString();
		}
		if (!v_tbls.IsNull()) {
			for (const auto &c : ListValue::GetChildren(v_tbls)) {
				if (!c.IsNull()) {
					scope.tables.push_back(c.ToString());
				}
			}
		}
		if (!v_samp.IsNull()) {
			scope.sample_values = BooleanValue::Get(v_samp);
		}
		if (!v_lim.IsNull()) {
			auto lim = BigIntValue::Get(v_lim);
			if (lim > 0) {
				scope.sample_limit = static_cast<idx_t>(lim);
			}
		}
		auto tpl = BuildScaffoldTemplate(ctx, scope);
		if (args.size() == 1) {
			duckdb_compat::ReferenceValue(result, Value(tpl), 1);
			return;
		}
		result.SetValue(row, Value(tpl));
	}
	if (args.size() > 1) {
		duckdb_compat::SetVectorSize(result, args.size());
	}
}

} // namespace

void RegisterDecideSql(ExtensionLoader &loader) {
	const auto V = LogicalType::VARCHAR;
	const auto B = LogicalType::BOOLEAN;
	const auto BI = LogicalType::BIGINT;
	const auto LV = LogicalType::LIST(LogicalType::VARCHAR);

	// 1. anofox_decide_sql / decide_sql
	{
		TableFunctionSet set("anofox_decide_sql");
		TableFunction tf1("anofox_decide_sql", {V}, DecideSqlScan, DecideSqlBind, DecideSqlInitGlobal);
		AddDecideSqlNamedParams(tf1);
#if __has_include("duckdb/main/profiler/profiling_node.hpp")
		AttachDecideExplainHooks(tf1, DecideSqlToString, DecideSqlGetMetrics);
#else
		AttachDecideExplainHooks(tf1, DecideSqlToString, nullptr);
#endif
		set.AddFunction(std::move(tf1));

		TableFunction tf2("anofox_decide_sql", {V, V}, DecideSqlScan, DecideSqlBind, DecideSqlInitGlobal);
		AddDecideSqlNamedParams(tf2);
#if __has_include("duckdb/main/profiler/profiling_node.hpp")
		AttachDecideExplainHooks(tf2, DecideSqlToString, DecideSqlGetMetrics);
#else
		AttachDecideExplainHooks(tf2, DecideSqlToString, nullptr);
#endif
		set.AddFunction(std::move(tf2));

		RegisterTableFunctionSetWithAlias(
		    loader, std::move(set), "decide_sql",
		    DecideDocs(
		        "Compile a natural-language question into a verified DuckDB SELECT statement over the live catalog or "
		        "a PEG SQL template (`template :=`), returning the specialized SQL, status, calibrated confidence, "
		        "clarification prompt on near-ties, resolved slot bindings, referenced tables, bind_ok, and decisions JSON.",
		        "sql",
		        {{{"prompt"},
		          {V},
		          "SELECT sql, status, bind_ok FROM decide_sql('Count tickets', model := 'stub', verify := false);"},
		         {{"prompt", "template"},
		          {V, V},
		          "SELECT sql, status, bind_ok FROM decide_sql('Count tickets', 'FROM tickets SELECT ?agg[COUNT, MAX](id)', model := 'stub', verify := false);"}}));
	}

	// 2. anofox_decide_query / decide_query (bind_replace)
	{
		TableFunctionSet set("anofox_decide_query");
		TableFunction tf1("anofox_decide_query", {V}, nullptr, nullptr, nullptr);
		tf1.bind_replace = DecideQueryBindReplace;
		AddDecideSqlNamedParams(tf1);
		set.AddFunction(std::move(tf1));

		TableFunction tf2("anofox_decide_query", {V, V}, nullptr, nullptr, nullptr);
		tf2.bind_replace = DecideQueryBindReplace;
		AddDecideSqlNamedParams(tf2);
		set.AddFunction(std::move(tf2));

		RegisterTableFunctionSetWithAlias(
		    loader, std::move(set), "decide_query",
		    DecideDocs(
		        "Compile and execute a natural-language question read-only against the live catalog or a PEG SQL "
		        "template via bind_replace (SubqueryRef), pushing filters and projections into native and attached tables. "
		        "Throws an actionable error if status != 'ok' or bind_ok is false.",
		        "sql",
		        {{{"prompt"},
		          {V},
		          "SELECT * FROM decide_query('Count tickets', model := 'stub', verify := false);"},
		         {{"prompt", "template"},
		          {V, V},
		          "SELECT * FROM decide_query('Count tickets', 'FROM tickets SELECT ?agg[COUNT, MAX](id)', model := 'stub', verify := false);"}}));
	}

	// 3. anofox_decide_sql_template / decide_sql_template
	{
		ScalarFunctionSet set("anofox_decide_sql_template");
		set.AddFunction(ScalarFunction("anofox_decide_sql_template", {}, V, DecideSqlTemplate0Fun));
		set.AddFunction(ScalarFunction("anofox_decide_sql_template", {V}, V, DecideSqlTemplate1Fun));
		ScalarFunction sf5("anofox_decide_sql_template", {V, V, LV, B, BI}, V, DecideSqlTemplate5Fun);
		duckdb_compat::SetNullHandling(sf5, FunctionNullHandling::SPECIAL_HANDLING);
		set.AddFunction(std::move(sf5));

		RegisterScalarFunctionSetWithAlias(
		    loader, std::move(set), "decide_sql_template",
		    DecideDocs(
		        "Introspect DuckDB's live catalog (tables, views, comments, and foreign keys) and scaffold an editable "
		        "PEG SQL template with ?slot[...] holes and optional JOIN?/WHERE?/AND?/LIMIT? clauses.",
		        "sql",
		        {{{}, {}, "SELECT decide_sql_template();"},
		         {{"table"}, {V}, "SELECT decide_sql_template('tickets');"},
		         {{"catalog", "schema", "tables", "sample_values", "sample_limit"},
		          {V, V, LV, B, BI},
		          "SELECT decide_sql_template(NULL, NULL, ['tickets'], false, 25);"}}));
	}

	// 4. anofox_decide_compile_sql / decide_compile_sql
	{
		TableFunctionSet set("anofox_decide_compile_sql");
		TableFunction tf("anofox_decide_compile_sql", {V}, DecideSqlScan, DecideCompileSqlBind,
		                 DecideCompileSqlInitGlobal);
		AddDecideCompileNamedParams(tf);
#if __has_include("duckdb/main/profiler/profiling_node.hpp")
		AttachDecideExplainHooks(tf, DecideSqlToString, DecideSqlGetMetrics);
#else
		AttachDecideExplainHooks(tf, DecideSqlToString, nullptr);
#endif
		set.AddFunction(std::move(tf));

		RegisterTableFunctionSetWithAlias(
		    loader, std::move(set), "decide_compile_sql",
		    DecideDocs(
		        "Compile a SELECT statement containing inline DECIDE '...', DECIDE CHOICE, or DECIDE SCORE expressions "
		        "against the live DuckDB catalog into concrete column references and concrete WHERE predicates without "
		        "executing the data query, returning the 8-column audit row.",
		        "sql",
		        {{{"sql"},
		          {V},
		          "SELECT sql, status, bind_ok FROM decide_compile_sql('SELECT id, body FROM tickets WHERE DECIDE ''refund'' > 0.75', model := 'stub');"}}));
	}

	// 5. anofox_decide_compile_query / decide_compile_query (bind_replace)
	{
		TableFunctionSet set("anofox_decide_compile_query");
		TableFunction tf("anofox_decide_compile_query", {V}, nullptr, nullptr, nullptr);
		tf.bind_replace = DecideCompileQueryBindReplace;
		AddDecideCompileNamedParams(tf);
		set.AddFunction(std::move(tf));

		RegisterTableFunctionSetWithAlias(
		    loader, std::move(set), "decide_compile_query",
		    DecideDocs(
		        "Compile and execute a SELECT statement containing inline DECIDE '...', DECIDE CHOICE, or DECIDE SCORE "
		        "expressions against the live DuckDB catalog via bind_replace (SubqueryRef).",
		        "sql",
		        {{{"sql"},
		          {V},
		          "SELECT * FROM decide_compile_query('SELECT id, body FROM tickets WHERE DECIDE ''refund'' > 0.75', model := 'stub');"}}));
	}
}

} // namespace anofox
} // namespace duckdb
