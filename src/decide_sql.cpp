#include "decide_sql.hpp"

#include "anofox_function_alias.hpp"
#include "decide_function_docs.hpp"
#include "decide_provider.hpp"
#include "decide_sql_catalog.hpp"
#include "decide_sql_engine.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/parser/tableref/subqueryref.hpp"
#include "duckdb_compat.hpp"
#include "telemetry.hpp"

namespace duckdb {
namespace anofox {

namespace {

void AddDecideSqlNamedParams(TableFunction &tf) {
	duckdb_compat::AddNamedParameter(tf, "template", LogicalType::VARCHAR);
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

template <class ID>
auto KeyToStrImpl(const ID &id, int) -> decltype(id.GetIdentifierName()) {
	return id.GetIdentifierName();
}
inline const string &KeyToStrImpl(const string &id, long) {
	return id;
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
	return opts;
}

// --- decide_sql / anofox_decide_sql ---

struct DecideSqlBindData : public TableFunctionData {
	DecideSqlOptions options;
};

struct DecideSqlGlobalState : public GlobalTableFunctionState {
	bool emitted = false;
	DecideSqlResult result;
};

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
	gstate->result = ExecuteDecideSql(context, data.options);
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
		set.AddFunction(std::move(tf1));

		TableFunction tf2("anofox_decide_sql", {V, V}, DecideSqlScan, DecideSqlBind, DecideSqlInitGlobal);
		AddDecideSqlNamedParams(tf2);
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
}

} // namespace anofox
} // namespace duckdb
