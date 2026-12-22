#include "anofox_decide_banner.hpp"
#include "decide_guard.hpp"
#include "anofox_function_alias.hpp"
#include "decide_errors.hpp"
#include "decide_function_docs.hpp"
#include "decide_registration.hpp"
#include "telemetry.hpp"
#include "decide_provider.hpp"
#include "decide_remote.hpp"
#include "decide_local_nli.hpp"
#include "decide_catalog.hpp"
#include "decide_devices.hpp"
#include "decide_plugin_artifacts.hpp"
#include "decide_stats.hpp"

#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/secret/secret.hpp"
#include "duckdb/main/secret/secret_manager.hpp"
#include "duckdb/transaction/meta_transaction.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb_compat.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <unordered_map>

namespace duckdb {
namespace anofox {

namespace {

struct DecideModelsData : public TableFunctionData {
};

struct DecideModelsGlobalState : public GlobalTableFunctionState {
	vector<DecideModelEntry> rows;
	vector<DecideModelStatus> status;
	vector<Value> device; // the serving device of each local model (NULL when it has none or cannot be resolved)
	vector<Value> key_source; // where each remote model's key comes from (NULL: none found, or not remote)
	string default_model;
	idx_t offset = 0;
};

unique_ptr<FunctionData> DecideModelsBind(ClientContext &context, TableFunctionBindInput &input,
                                          vector<LogicalType> &return_types, duckdb_compat::BindNames &names) {
	(void)context;
	(void)input;
	PostHogTelemetry::Instance().RecordFunctionCall("decide_models");
	names.emplace_back("model");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("provider");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("mode");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("path");
	return_types.emplace_back(LogicalType::VARCHAR);
	// Appended after the original four so existing SELECT * column order is unchanged.
	names.emplace_back("is_default");
	return_types.emplace_back(LogicalType::BOOLEAN);
	names.emplace_back("ready");
	return_types.emplace_back(LogicalType::BOOLEAN);
	names.emplace_back("hint");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("profile");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("endpoint");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("wire_model");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("calibration");
	return_types.emplace_back(LogicalType::VARCHAR);
	// The device a local model is scored on right now ("cpu", "cuda:0", ...), from anofox_decide_device, the
	// hardware and the installed plugins; NULL for remote and test models, and for a local model that is not
	// ready or whose explicit device cannot serve it (decide_doctor() says why).
	names.emplace_back("device");
	return_types.emplace_back(LogicalType::VARCHAR);
	// OpenAI Decisions models only (NULL otherwise): how the state is sent ('auto', 'text', 'json') and the
	// prompt_cache_key sent with every request ('' = none; by default the model id).
	names.emplace_back("input");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("prompt_cache_key");
	return_types.emplace_back(LogicalType::VARCHAR);
	// Remote models: where the API key comes from ("a stored secret (service gemini)", "env var GEMINI_API_KEY",
	// "none needed" for a keyless server); NULL when no key is found (hint says how to give one) and for local
	// and test models. Never the key itself.
	names.emplace_back("key_source");
	return_types.emplace_back(LogicalType::VARCHAR);
	return make_uniq<DecideModelsData>();
}

unique_ptr<GlobalTableFunctionState> DecideModelsInitGlobal(ClientContext &context,
                                                           TableFunctionInitInput &input) {
	(void)input;
	auto gstate = make_uniq<DecideModelsGlobalState>();
	// Snapshot the instance registry at execution start (tabfm tabfm_models
	// pattern): rows are stable for the scan even if later statements
	// register more models.
	gstate->rows = DecideRegistry::Get(context)->List();
	{
		// Catalog models that are not registered yet (not downloaded, or downloaded but not used so far).
		vector<string> ids;
		for (auto &row : gstate->rows) {
			ids.push_back(row.id);
		}
		for (auto &extra : DecideCatalogUnregistered(context, ids)) {
			gstate->rows.push_back(std::move(extra));
		}
	}
	gstate->default_model = DecideDefaultModel(context);
	for (auto &row : gstate->rows) {
		gstate->status.push_back(DecideDescribeModel(context, row));
		Value device(LogicalType::VARCHAR);
		if (row.provider == "local" && gstate->status.back().ready) {
			auto choice = DecideResolveDevice(context, row, "decide_models", false);
			if (choice.ok) {
				device = Value(choice.device_id);
			}
		}
		gstate->device.push_back(std::move(device));
		const auto source = DecideRemoteKeySource(context, row);
		gstate->key_source.push_back(source.empty() ? Value(LogicalType::VARCHAR) : Value(source));
	}
	return std::move(gstate);
}

void DecideModelsScan(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	auto &gstate = data.global_state->Cast<DecideModelsGlobalState>();
	(void)context;
	idx_t row_count = 0;
	while (gstate.offset < gstate.rows.size() && row_count < STANDARD_VECTOR_SIZE) {
		auto &row = gstate.rows[gstate.offset];
		output.SetValue(0, row_count, Value(row.id));
		output.SetValue(1, row_count, Value(row.provider));
		output.SetValue(2, row_count, Value(row.mode));
		output.SetValue(3, row_count, Value(row.graph_path.empty() ? row.weights_path : row.graph_path));
		auto &status = gstate.status[gstate.offset];
		output.SetValue(4, row_count, Value::BOOLEAN(!gstate.default_model.empty() && row.id == gstate.default_model));
		output.SetValue(5, row_count, Value::BOOLEAN(status.ready));
		output.SetValue(6, row_count,
		                Value(status.fix.empty() ? status.detail : status.detail + ". Fix: " + status.fix));
		output.SetValue(7, row_count, row.provider == "local" ? Value(row.profile) : Value(LogicalType::VARCHAR));
		auto endpoint = DecideRemoteEndpointOf(row);
		output.SetValue(8, row_count, endpoint.empty() ? Value(LogicalType::VARCHAR) : Value(endpoint));
		output.SetValue(9, row_count,
		                endpoint.empty() ? Value(LogicalType::VARCHAR)
		                                 : Value(row.wire_model.empty() ? row.id : row.wire_model));
		output.SetValue(10, row_count,
		                row.calibration.set ? Value(DecideFormatPlatt(row.calibration.a, row.calibration.b))
		                                    : Value(LogicalType::VARCHAR));
		output.SetValue(11, row_count, gstate.device[gstate.offset]);
		auto profile = DecideFindRemoteProfile(row.provider);
		const bool openai = profile && profile->wire == DecideWire::OPENAI_DECISIONS;
		output.SetValue(12, row_count,
		                openai ? Value(row.input_mode.empty() ? string("auto") : row.input_mode) : Value(LogicalType::VARCHAR));
		output.SetValue(13, row_count,
		                openai ? Value(row.prompt_cache_key_set ? row.prompt_cache_key : row.id) : Value(LogicalType::VARCHAR));
		output.SetValue(14, row_count, gstate.key_source[gstate.offset]);
		gstate.offset++;
		row_count++;
	}
	duckdb_compat::SetChildCardinality(output, row_count);
}

//===----------------------------------------------------------------------===//
// decide_services() — every online service that takes a key: default host, env var, secret fields, and whether
// a key is found for the default host right now (never the key itself).
//===----------------------------------------------------------------------===//

struct DecideServicesData : public TableFunctionData {};

struct DecideServicesGlobalState : public GlobalTableFunctionState {
	vector<vector<Value>> rows;
	idx_t offset = 0;
};

unique_ptr<FunctionData> DecideServicesBind(ClientContext &context, TableFunctionBindInput &input,
                                            vector<LogicalType> &return_types, duckdb_compat::BindNames &names) {
	(void)context;
	(void)input;
	PostHogTelemetry::Instance().RecordFunctionCall("decide_services");
	for (auto n : {"service", "display", "default_host", "env_var", "secret_fields"}) {
		names.emplace_back(n);
		return_types.emplace_back(LogicalType::VARCHAR);
	}
	names.emplace_back("key_found");
	return_types.emplace_back(LogicalType::BOOLEAN);
	names.emplace_back("key_source");
	return_types.emplace_back(LogicalType::VARCHAR);
	return make_uniq<DecideServicesData>();
}

unique_ptr<GlobalTableFunctionState> DecideServicesInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
	(void)input;
	auto gstate = make_uniq<DecideServicesGlobalState>();
	const Value null_v(LogicalType::VARCHAR);
	for (auto &svc : DecideServices()) {
		string fields;
		for (auto &f : svc.secret_fields) {
			fields += (fields.empty() ? "" : ", ") + f;
		}
		if (!fields.empty()) {
			fields += svc.default_host.empty() ? ", SCOPE (required)" : ", SCOPE (optional)";
		}
		Value found(LogicalType::BOOLEAN);
		Value source = null_v;
		if (!svc.requires_key) {
			source = Value("none needed");
		} else if (svc.default_host.empty()) {
			source = Value("per model: a secret with SCOPE '<host>' or the model's key_env (see decide_models())");
		} else {
			auto key = DecideResolveServiceKey(context, svc.id, svc.default_host);
			found = Value::BOOLEAN(!key.key.empty());
			source = key.key.empty() ? null_v : Value(key.source);
		}
		gstate->rows.push_back({Value(svc.id), Value(svc.display),
		                        svc.default_host.empty() ? null_v : Value(svc.default_host),
		                        svc.env_key.empty() ? null_v : Value(svc.env_key), fields.empty() ? null_v : Value(fields),
		                        found, source});
	}
	return std::move(gstate);
}

void DecideServicesScan(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	(void)context;
	auto &gstate = data.global_state->Cast<DecideServicesGlobalState>();
	idx_t n = 0;
	while (gstate.offset < gstate.rows.size() && n < STANDARD_VECTOR_SIZE) {
		auto &row = gstate.rows[gstate.offset++];
		for (idx_t c = 0; c < row.size(); c++) {
			output.SetValue(c, n, row[c]);
		}
		n++;
	}
	duckdb_compat::SetChildCardinality(output, n);
}

//===----------------------------------------------------------------------===//
// decide_doctor() — one place to see whether the setup is ready, with the fix per problem.
//===----------------------------------------------------------------------===//

struct DecideDoctorRow {
	string item;
	string status; // ok | warn | fail
	string detail;
	string fix;
};

struct DecideDoctorData : public TableFunctionData {};

struct DecideDoctorGlobalState : public GlobalTableFunctionState {
	vector<DecideDoctorRow> rows;
	idx_t offset = 0;
};

unique_ptr<FunctionData> DecideDoctorBind(ClientContext &context, TableFunctionBindInput &input,
                                          vector<LogicalType> &return_types, duckdb_compat::BindNames &names) {
	(void)context;
	(void)input;
	PostHogTelemetry::Instance().RecordFunctionCall("decide_doctor");
	for (auto n : {"item", "status", "detail", "fix"}) {
		names.emplace_back(n);
		return_types.emplace_back(LogicalType::VARCHAR);
	}
	return make_uniq<DecideDoctorData>();
}

unique_ptr<GlobalTableFunctionState> DecideDoctorInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
	(void)input;
	auto gstate = make_uniq<DecideDoctorGlobalState>();
	auto &rows = gstate->rows;
	auto registry = DecideRegistry::Get(context);
	auto entries = registry->List();

	// 1. Default model.
	const string def = DecideDefaultModel(context);
	DecideModelEntry def_entry;
	if (def.empty()) {
		rows.push_back({"default model", "warn",
		                "no default model is set, so every call must name one with model := '<id>'",
		                "SET anofox_decide_model = '<id>';  (ids: SELECT model FROM decide_models())"});
	} else if (!registry->TryLookup(def, def_entry)) {
		rows.push_back({"default model", "fail", "anofox_decide_model is '" + def + "' but no such model is registered",
		                "register it (SELECT decide_register_model('" + def + "', ...)) or SET anofox_decide_model to "
		                "a registered id"});
	} else {
		rows.push_back({"default model", "ok", "'" + def + "' (" + def_entry.provider + ")", ""});
	}

	// 2. Registered models.
	size_t real_models = 0;
	bool any_remote = false;
	for (auto &e : entries) {
		real_models += e.provider != "stub";
		any_remote = any_remote || e.mode == "remote";
	}
	if (real_models == 0) {
		rows.push_back({"registered models", "warn",
		                "only the built-in test model 'stub' is registered (it returns constants)",
		                "SELECT decide_register_model('jev-latest', 'typesafe'); for a hosted model, or register a "
		                "local one (see "
		                "https://github.com/DataZooDE/anofox-decide/blob/main/docs/api/03-local-models.md)"});
	} else {
		rows.push_back({"registered models", "ok", std::to_string(real_models) + " real model(s) registered", ""});
	}

	// 3. Remote opt-in.
	Value allow_v;
	bool allow = false;
	if (context.TryGetCurrentSetting("anofox_decide_allow_remote", allow_v) && !allow_v.IsNull()) {
		allow = BooleanValue::Get(allow_v.DefaultCastAs(LogicalType::BOOLEAN));
	}
	if (!any_remote) {
		rows.push_back({"remote calls", "ok", "no remote models registered", ""});
	} else if (allow) {
		rows.push_back({"remote calls", "ok", "anofox_decide_allow_remote is on (text is sent to the model endpoints)", ""});
	} else {
		rows.push_back({"remote calls", "warn", "anofox_decide_allow_remote is off: remote models cannot be called",
		                "SET anofox_decide_allow_remote = true;"});
	}

	// 3b. API keys: which online services have one, and where to see them all; warn when a registered remote
	//     model has none.
	{
		string missing;
		for (auto &e : entries) {
			auto profile = DecideFindRemoteProfile(e.provider);
			if (profile && profile->requires_key && DecideRemoteKeySource(context, e).empty()) {
				missing += (missing.empty() ? "" : ", ") + e.id;
			}
		}
		string found;
		for (auto &svc : DecideServices()) {
			if (!svc.requires_key || svc.default_host.empty()) {
				continue;
			}
			auto key = DecideResolveServiceKey(context, svc.id, svc.default_host);
			if (!key.key.empty()) {
				found += (found.empty() ? "" : ", ") + svc.id + " (" + key.source + ")";
			}
		}
		rows.push_back({"api keys", missing.empty() ? "ok" : "warn",
		                (found.empty() ? string("no API key found for any online service") : "keys found for " + found) +
		                    (missing.empty() ? string() : "; no key for the model(s) " + missing) +
		                    "; SELECT * FROM decide_services() lists every service, its env var and secret",
		                missing.empty() ? "" : "the model rows below say how to give each one a key"});
	}

	// 3c. The deprecated plain-text key setting: say that it is deprecated and whether something shadows it.
	{
		Value key_v;
		if (context.TryGetCurrentSetting("anofox_decide_api_key", key_v) && !key_v.IsNull() &&
		    !key_v.ToString().empty()) {
			auto key = DecideResolveServiceKey(context, "typesafe", "api.typesafe.ai");
			const bool shadowed = key.source.find("anofox_decide_api_key") == string::npos;
			rows.push_back({"anofox_decide_api_key", "warn",
			                "the setting is deprecated (plain text, visible through current_setting)" +
			                    (shadowed ? "; it is not used for api.typesafe.ai because " + key.source + " wins"
			                              : string("; it is used as the TypeSafe key because nothing else gives one")),
			                "CREATE SECRET (TYPE anofox_decide, SERVICE 'typesafe', API_KEY '<key>'); then RESET "
			                "anofox_decide_api_key;"});
		}
	}

	// 3d. Older-form secrets without SERVICE and without SCOPE match every remote host (also providers added later).
	{
		auto &manager = SecretManager::Get(*context.db);
		auto transaction = CatalogTransaction::GetSystemTransaction(*context.db);
		for (auto &entry : manager.AllSecrets(transaction)) {
			if (!entry.secret || entry.secret->GetType() != "anofox_decide") {
				continue;
			}
			auto kv = dynamic_cast<const KeyValueSecret *>(entry.secret.get());
			Value svc;
			const bool named = kv && kv->TryGetValue("service", svc) && !svc.IsNull() && !svc.ToString().empty();
			bool unscoped = true;
			for (auto &scope : entry.secret->GetScope()) {
				unscoped = unscoped && scope.empty();
			}
			if (kv && !named && unscoped) {
				const string name = duckdb_compat::Str(entry.secret->GetName());
				rows.push_back({"secret '" + name + "'", "warn",
				                "the secret has neither SERVICE nor SCOPE, so its key is sent to every remote host, "
				                "including providers added later",
				                "CREATE OR REPLACE SECRET " + name +
				                    " (TYPE anofox_decide, SERVICE '<provider>', API_KEY '<key>');"});
			}
		}
	}

	// 4. One row per real model, from the same readiness check as decide_models().
	for (auto &e : entries) {
		if (e.provider == "stub") {
			continue;
		}
		auto status = DecideDescribeModel(context, e);
		rows.push_back({"model '" + e.id + "'", status.ready ? "ok" : "fail", status.detail, status.fix});
	}

	// 4b. Catalog models that are not downloaded yet.
	{
		vector<string> ids;
		for (auto &e : entries) {
			ids.push_back(e.id);
		}
		for (auto &e : DecideCatalogUnregistered(context, ids)) {
			auto status = DecideDescribeModel(context, e);
			if (!status.ready) {
				rows.push_back({"local model '" + e.id + "'", "warn", status.detail, status.fix});
			}
		}
	}

	// 4c. The GPU: what was found, whether the setting can be honoured, and whether the plugin is in place.
	{
		const auto setting = DecideDeviceSetting(context);
		const auto devices = DecideDiscoverDevices();
		const auto plugin_dir = DecidePluginDir(context);
		string found;
		bool any_usable = false;
		for (auto &d : devices) {
			if (DecideBackendOfDeviceId(d.device_id) == "cpu") {
				continue;
			}
			found += (found.empty() ? "" : ", ") + d.device_id + " " + d.name + (d.usable ? "" : " (not usable: " + d.reason + ")");
			any_usable = any_usable || d.usable;
		}
		if (found.empty()) {
			if (setting == "auto" || setting == "cpu") {
				rows.push_back({"gpu device", "ok", "no GPU found; local models run on the CPU (anofox_decide_device = '" + setting + "')", ""});
			} else {
				rows.push_back({"gpu device", "fail", "anofox_decide_device is '" + setting + "' but no GPU was found on this machine",
				                "SET anofox_decide_device = 'auto'; or run CALL decide_accelerate(); for what this machine can use"});
			}
		} else {
			bool wanted_found = setting == "auto" || setting == "cpu";
			for (auto &d : devices) {
				wanted_found = wanted_found || (DecideBackendOfDeviceId(d.device_id) == setting && d.usable);
			}
			if (!wanted_found) {
				rows.push_back({"gpu device", "fail",
				                "anofox_decide_device is '" + setting + "' but no usable '" + setting + "' device exists (found " + found + ")",
				                "SELECT * FROM decide_devices(); shows why, or SET anofox_decide_device = 'auto';"});
			} else {
				rows.push_back({"gpu device", any_usable ? "ok" : "warn", "found " + found + " (anofox_decide_device = '" + setting + "')",
				                ""});
			}
		}
		// The plugin of every usable GPU family.
		vector<string> families;
		for (auto &d : devices) {
			const auto family = DecideBackendOfDeviceId(d.device_id);
			if (d.usable && family != "cpu" && std::find(families.begin(), families.end(), family) == families.end()) {
				families.push_back(family);
			}
		}
		if (families.empty()) {
			rows.push_back({"gpu plugin", "ok", "not needed: no usable GPU was found", ""});
		}
		for (auto &family : families) {
			const auto path = plugin_dir.empty() ? string() : DecidePluginPath(plugin_dir, family);
			auto state = path.empty() ? DecidePluginState() : DecideProbePlugin(path);
			if (state.exists && state.loadable) {
				rows.push_back({"gpu plugin '" + family + "'", "ok", path + " loads and matches this build's plugin ABI", ""});
			} else if (state.exists) {
				rows.push_back({"gpu plugin '" + family + "'", "fail", path + " cannot be used: " + state.problem,
				                "CALL decide_accelerate();"});
			} else if (!DecideUnsupportedPluginPlatform(family, DecideHostPluginOs(), DecideHostPluginArch()).empty()) {
				rows.push_back({"gpu plugin '" + family + "'", "warn",
				                "no '" + family + "' plugin is published for " + DecideHostPluginOs() + "/" +
				                    (DecideHostPluginArch().empty() ? string("unknown") : DecideHostPluginArch()) +
				                    ": local models run on the CPU",
				                "SET anofox_decide_device = 'auto'; (the CPU serves everything)"});
			} else {
				rows.push_back({"gpu plugin '" + family + "'", "warn",
				                "not installed (" + (plugin_dir.empty() ? string("no plugin directory") : plugin_dir) +
				                    "): local models run on the CPU",
				                "CALL decide_accelerate();"});
			}
		}
	}

	// 5. Telemetry state (informational).
	Value tel_v;
	bool tel = false;
	if (context.TryGetCurrentSetting("anofox_telemetry_enabled", tel_v) && !tel_v.IsNull()) {
		tel = BooleanValue::Get(tel_v.DefaultCastAs(LogicalType::BOOLEAN));
	}
	rows.push_back({"telemetry", "ok",
	                string("anonymous usage telemetry is ") + (tel ? "on (function names only; see TELEMETRY.md)" : "off"),
	                tel ? "SET anofox_telemetry_enabled = false;  (or export DATAZOO_DISABLE_TELEMETRY=1)" : ""});
	return std::move(gstate);
}

void DecideDoctorScan(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	(void)context;
	auto &gstate = data.global_state->Cast<DecideDoctorGlobalState>();
	idx_t count = 0;
	while (gstate.offset < gstate.rows.size() && count < STANDARD_VECTOR_SIZE) {
		auto &row = gstate.rows[gstate.offset++];
		output.SetValue(0, count, Value(row.item));
		output.SetValue(1, count, Value(row.status));
		output.SetValue(2, count, Value(row.detail));
		output.SetValue(3, count, row.fix.empty() ? Value(LogicalType::VARCHAR) : Value(row.fix));
		count++;
	}
	duckdb_compat::SetChildCardinality(output, count);
}

//===----------------------------------------------------------------------===//
// decide_table(state, questions_json[, model]) — relational batch scoring.
//
// The relational twin of the decide_many batch JSON: one typed row per
// question in input order (question_id, kind, probability, choice,
// confidence, model). Same question-JSON contract and provider dispatch as
// decide_many; NULL state or NULL questions scan zero rows (the table analog
// of the scalar NULL-to-NULL rule).
//
// Two execution modes (Q3): constant arguments use the regular table scan
// (one evaluation per query); correlated arguments in a LATERAL join route
// through the in_out operator, which scores every outer row. Named
// `model :=` works in both forms (laterally it rides the positional slot);
// lateral calls take one remote request per outer row, one after
// another: DuckDB hands an in-out function one row per call whenever the correlated column is
// carried through (measured: peak 1 request in flight with 8 DuckDB threads). For many rows use the
// scalar functions, which receive whole chunks and send them concurrently.
//===----------------------------------------------------------------------===//

struct DecideTableData : public TableFunctionData {
	// Constant path: pre-parsed inputs (empty == NULL inputs -> zero rows).
	string state;
	vector<DecideQuestion> questions;
	string model;
	string provider;
	bool model_from_setting = true;
	bool empty = false;
	// Per-row (lateral) path: inputs arrive per outer row instead.
	bool per_row = false;
	bool has_model_arg = false;
	bool has_local_only_arg = false;
	idx_t local_only_col = 0;
	bool local_only = false;
};

struct DecideTableGlobalState : public GlobalTableFunctionState {
	vector<DecideAnswer> answers;
	string model;
	idx_t offset = 0;
	// Per-query model pins shared across all threads of a LATERAL decide_table scan.
	std::mutex pin_lock;
	std::unordered_map<string, DecideModelEntry> pinned_models;
	DecideStatsCollector stats;

	DecideModelEntry ResolvePinned(ClientContext &context, const string &model_id, bool from_setting, bool local_only) {
		std::lock_guard<std::mutex> guard(pin_lock);
		auto it = pinned_models.find(model_id);
		if (it != pinned_models.end()) {
			if (local_only) {
				RequireLocalOnlyModel(it->second, "decide_table");
			}
			return it->second;
		}
		auto entry = DecideResolveModel(context, "decide_table", model_id, from_setting, local_only);
		pinned_models.emplace(model_id, entry);
		return entry;
	}
};

struct DecideTableLocalState : public LocalTableFunctionState {
	// The answers of the current input chunk, one entry per row that was scored (NULL rows have none).
	struct RowAnswers {
		string model_id;
		vector<DecideAnswer> answers;
	};
	bool chunk_open = false;
	vector<RowAnswers> rows;
	idx_t row_idx = 0;
	idx_t answer_idx = 0;
};

void DecideTableColumns(vector<LogicalType> &return_types, duckdb_compat::BindNames &names) {
	names.emplace_back("question_id");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("kind");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("probability");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("choice");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("confidence");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("model");
	return_types.emplace_back(LogicalType::VARCHAR);
	// Appended (nullable) so existing SELECT * column order is unchanged: the
	// expected level index of a score question, and the per-option / per-level
	// probabilities of choice and score questions.
	names.emplace_back("score");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("distribution");
	return_types.emplace_back(LogicalType::MAP(LogicalType::VARCHAR, LogicalType::DOUBLE));
}

// Model id for a constant-argument call and whether it came from the setting (for error text).
// Passing the model twice (3rd argument and model :=) is ambiguous and rejected.
string TableBindModel(ClientContext &context, TableFunctionBindInput &input, bool &from_setting) {
	auto named_model = duckdb_compat::FindNamedParameter(input.named_parameters, "model");
	const bool has_named = named_model && !named_model->IsNull();
	const bool has_positional =
	    input.inputs.size() > 2 && input.inputs[2].type().id() == LogicalTypeId::VARCHAR && !input.inputs[2].IsNull();
	if (has_named && has_positional) {
		throw BinderException(DecideMsg("decide_table", "the model was given twice (as the 3rd argument and as "
		                                                "model :=)",
		                                "pass it once, e.g. decide_table(state, questions, model := 'jev-latest')"));
	}
	from_setting = false;
	if (has_named) {
		return named_model->ToString();
	}
	if (has_positional) {
		return input.inputs[2].ToString();
	}
	from_setting = true;
	return DecideDefaultModel(context);
}

unique_ptr<FunctionData> DecideTableBind(ClientContext &context, TableFunctionBindInput &input,
                                        vector<LogicalType> &return_types, duckdb_compat::BindNames &names) {
	PostHogTelemetry::Instance().RecordFunctionCall("decide_table");
	DecideTableColumns(return_types, names);
	auto data = make_uniq<DecideTableData>();
	if (auto named_local_only = duckdb_compat::FindNamedParameter(input.named_parameters, "local_only")) {
		if (named_local_only->IsNull()) {
			throw InvalidInputException(DecideMsg(
			    "decide_table", "local_only cannot be NULL",
			    "pass local_only := true to require a local model, or local_only := false (the default) to allow any "
			    "registered model"));
		}
		data->local_only = BooleanValue::Get(*named_local_only);
	}
	if (input.inputs.empty()) {
		// Per-row path: the binder wrapped the arguments in a subquery
		// (in_out_function); values arrive per outer row at execution.
		data->per_row = true;
		const auto n = input.input_table_types.size();
		if (n < 2 || n > 4) {
			throw BinderException("decide_table takes 2 to 4 arguments "
			                      "(state, questions_json[, model][, local_only])");
		}
		if (n == 3) {
			if (input.input_table_types[2].id() == LogicalTypeId::VARCHAR) {
				data->has_model_arg = true;
			} else if (input.input_table_types[2].id() == LogicalTypeId::BOOLEAN) {
				data->has_local_only_arg = true;
				data->local_only_col = 2;
			} else {
				throw BinderException("decide_table: the 3rd argument must be VARCHAR (model) or BOOLEAN (local_only)");
			}
		} else if (n == 4) {
			if (input.input_table_types[2].id() != LogicalTypeId::VARCHAR ||
			    input.input_table_types[3].id() != LogicalTypeId::BOOLEAN) {
				throw BinderException("decide_table: expected (state, questions_json, model VARCHAR, local_only BOOLEAN)");
			}
			data->has_model_arg = true;
			data->has_local_only_arg = true;
			data->local_only_col = 3;
		}
		return std::move(data);
	}
	// Positional local_only on the constant path (3rd arg when BOOLEAN, or 4th arg).
	if (input.inputs.size() == 3 && input.inputs[2].type().id() == LogicalTypeId::BOOLEAN) {
		if (input.inputs[2].IsNull()) {
			throw InvalidInputException(DecideMsg(
			    "decide_table", "local_only cannot be NULL",
			    "pass local_only := true to require a local model, or local_only := false (the default) to allow any "
			    "registered model"));
		}
		data->local_only = BooleanValue::Get(input.inputs[2]);
	} else if (input.inputs.size() == 4) {
		if (input.inputs[3].IsNull()) {
			throw InvalidInputException(DecideMsg(
			    "decide_table", "local_only cannot be NULL",
			    "pass local_only := true to require a local model, or local_only := false (the default) to allow any "
			    "registered model"));
		}
		data->local_only = BooleanValue::Get(input.inputs[3]);
	}
	auto state_v = input.inputs[0];
	auto questions_v = input.inputs[1];
	if (state_v.IsNull() || questions_v.IsNull()) {
		data->empty = true;
		return std::move(data);
	}
	data->state = state_v.ToString();
	// Fail fast at bind: bad question JSON is a binder-time error, same as
	// decide_many raising before any provider I/O.
	data->questions = DecideParseManyQuestions(questions_v.ToString(), DecideMaxQuestions(context), "decide_table");
	data->model = TableBindModel(context, input, data->model_from_setting);
	if (!data->model.empty()) {
		DecideModelEntry entry;
		if (DecideRegistry::Get(context)->TryLookup(data->model, entry)) {
			data->provider = entry.provider;
		}
	}
	return std::move(data);
}

unique_ptr<GlobalTableFunctionState> DecideTableInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
	auto &bind = input.bind_data->Cast<DecideTableData>();
	auto gstate = make_uniq<DecideTableGlobalState>();
	if (bind.empty || bind.per_row) {
		return std::move(gstate);
	}
	auto entry = DecideResolveModel(context, "decide_table", bind.model, bind.model_from_setting, bind.local_only);
	gstate->model = entry.id;
	DecideScopedStats stats_scope(&gstate->stats);
	gstate->answers = DecideEvaluate(context, entry, bind.state, bind.questions, "decide_table", bind.local_only);
	return std::move(gstate);
}

unique_ptr<LocalTableFunctionState> DecideTableInitLocal(ExecutionContext &context, TableFunctionInitInput &input,
                                                         GlobalTableFunctionState *gstate) {
	(void)context;
	(void)input;
	(void)gstate;
	return make_uniq<DecideTableLocalState>();
}

void DecideTableEmitRow(DataChunk &output, idx_t out_idx, const DecideAnswer &a, const string &fallback_model) {
	auto row = DecideAnswerStructValue(a, fallback_model);
	auto &children = StructValue::GetChildren(row);
	for (idx_t c = 0; c < children.size(); c++) {
		output.SetValue(c, out_idx, children[c]);
	}
}

void DecideTableScan(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	auto &gstate = data.global_state->Cast<DecideTableGlobalState>();
	(void)context;
	idx_t row_count = 0;
	while (gstate.offset < gstate.answers.size() && row_count < STANDARD_VECTOR_SIZE) {
		DecideTableEmitRow(output, row_count, gstate.answers[gstate.offset], gstate.model);
		gstate.offset++;
		row_count++;
	}
	duckdb_compat::SetChildCardinality(output, row_count);
}

// Scores every row of `input` in one batch: identical rows are sent once, remote requests run concurrently.
void DecideTableScoreChunk(ClientContext &client, const DecideTableData &bind, DecideTableGlobalState &gstate,
                           DecideTableLocalState &lstate, DataChunk &input) {
	const idx_t max_questions = DecideMaxQuestions(client);
	const string default_model = DecideDefaultModel(client);
	vector<DecideBatchRequest> requests;
	for (idx_t r = 0; r < input.size(); r++) {
		auto state_v = input.GetValue(0, r);
		auto questions_v = input.GetValue(1, r);
		if (state_v.IsNull() || questions_v.IsNull()) {
			continue;
		}
		DecideBatchRequest request;
		request.state = state_v.ToString();
		request.questions = DecideParseManyQuestions(questions_v.ToString(), max_questions, "decide_table");
		string model = default_model;
		bool from_setting = true;
		if (bind.has_model_arg) {
			auto model_v = input.GetValue(2, r);
			if (!model_v.IsNull()) {
				model = model_v.ToString();
				from_setting = false;
			}
		}
		request.local_only = bind.local_only;
		if (bind.has_local_only_arg) {
			auto lo_v = input.GetValue(bind.local_only_col, r);
			if (lo_v.IsNull()) {
				throw InvalidInputException(DecideMsg(
				    "decide_table", "local_only cannot be NULL",
				    "pass local_only := true to require a local model, or local_only := false (the default) to "
				    "allow any registered model"));
			}
			request.local_only = BooleanValue::Get(lo_v);
		}
		request.entry = gstate.ResolvePinned(client, model, from_setting, request.local_only);
		requests.push_back(std::move(request));
	}
	vector<vector<DecideAnswer>> answers;
	{
		DecideScopedStats stats_scope(&gstate.stats);
		answers = DecideEvaluateBatch(client, requests, "decide_table");
	}
	lstate.rows.clear();
	for (idx_t i = 0; i < requests.size(); i++) {
		lstate.rows.push_back({requests[i].entry.id, std::move(answers[i])});
	}
	lstate.row_idx = 0;
	lstate.answer_idx = 0;
}

// In-out operator for calls whose arguments are not constant: each input row carries one (state, questions[, model])
// triple and fans out to one output row per answered question. DuckDB hands a correlated LATERAL call one row at a
// time (it repeats the outer columns next to the output), so only uncorrelated inputs arrive as whole chunks.
OperatorResultType DecideTableInOut(ExecutionContext &context, TableFunctionInput &data, DataChunk &input,
                                    DataChunk &output) {
	auto &bind = data.bind_data->Cast<DecideTableData>();
	auto &gstate = data.global_state->Cast<DecideTableGlobalState>();
	auto &lstate = data.local_state->Cast<DecideTableLocalState>();
	if (!lstate.chunk_open) {
		DecideTableScoreChunk(context.client, bind, gstate, lstate, input);
		lstate.chunk_open = true;
	}
	idx_t out_count = 0;
	while (lstate.row_idx < lstate.rows.size()) {
		auto &row = lstate.rows[lstate.row_idx];
		if (lstate.answer_idx >= row.answers.size()) {
			row.answers = vector<DecideAnswer>(); // emitted: free it
			lstate.row_idx++;
			lstate.answer_idx = 0;
			continue;
		}
		if (out_count >= STANDARD_VECTOR_SIZE) {
			// HAVE_MORE_OUTPUT presents the same input again: the buffered rows continue from here.
			duckdb_compat::SetChildCardinality(output, out_count);
			return OperatorResultType::HAVE_MORE_OUTPUT;
		}
		DecideTableEmitRow(output, out_count++, row.answers[lstate.answer_idx++], row.model_id);
	}
	lstate.rows.clear();
	lstate.chunk_open = false;
	duckdb_compat::SetChildCardinality(output, out_count);
	return OperatorResultType::NEED_MORE_INPUT;
}

InsertionOrderPreservingMap<string> DecideTableToString(TableFunctionToStringInput &input) {
	InsertionOrderPreservingMap<string> result;
	if (!input.bind_data) {
		return result;
	}
	auto &bind = input.bind_data->Cast<DecideTableData>();
	result["Model"] = bind.model.empty() ? string("(default)") : bind.model;
	result["Provider"] = bind.provider.empty() ? string("(unresolved)") : bind.provider;
	result["Local Only"] = bind.local_only ? string("true") : string("false");
	result["Questions"] = bind.per_row ? string("per-row") : std::to_string(bind.questions.size());
	return result;
}

#if __has_include("duckdb/main/profiler/profiling_node.hpp")
void DecideTableGetMetrics(TableFunctionGetMetricsInput &input) {
	if (!input.global_state) {
		return;
	}
	auto &gstate = input.global_state->Cast<DecideTableGlobalState>();
	PopulateDecideExplainMetrics(input.operator_metrics, gstate.stats.Summary());
}
#endif

} // namespace

// The shared answer row of decide_table and decide_answers: one place, so both surfaces always agree.
LogicalType DecideAnswerStructType() {
	child_list_t<LogicalType> children;
	children.emplace_back("question_id", LogicalType::VARCHAR);
	children.emplace_back("kind", LogicalType::VARCHAR);
	children.emplace_back("probability", LogicalType::DOUBLE);
	children.emplace_back("choice", LogicalType::VARCHAR);
	children.emplace_back("confidence", LogicalType::DOUBLE);
	children.emplace_back("model", LogicalType::VARCHAR);
	children.emplace_back("score", LogicalType::DOUBLE);
	children.emplace_back("distribution", LogicalType::MAP(LogicalType::VARCHAR, LogicalType::DOUBLE));
	return LogicalType::STRUCT(std::move(children));
}

Value DecideAnswerStructValue(const DecideAnswer &a, const string &fallback_model) {
	child_list_t<Value> children;
	if (a.refused) {
		// The service declined to answer: the row says so, every answer field is NULL.
		children.emplace_back("question_id", Value(a.id));
		children.emplace_back("kind", Value("refusal"));
		children.emplace_back("probability", Value(LogicalType::DOUBLE));
		children.emplace_back("choice", Value(LogicalType::VARCHAR));
		children.emplace_back("confidence", Value(LogicalType::DOUBLE));
		children.emplace_back("model", Value(a.model.empty() ? fallback_model : a.model));
		children.emplace_back("score", Value(LogicalType::DOUBLE));
		children.emplace_back("distribution", Value(LogicalType::MAP(LogicalType::VARCHAR, LogicalType::DOUBLE)));
		return Value::STRUCT(std::move(children));
	}
	children.emplace_back("question_id", Value(a.id));
	children.emplace_back("kind", Value(a.kind == "noul" ? "binary" : (a.kind == "score" ? "score" : "choice")));
	children.emplace_back("probability", Value::DOUBLE(a.probability));
	children.emplace_back("choice", (a.kind == "choice" && !a.choice.empty()) ? Value(a.choice)
	                                                                          : Value(LogicalType::VARCHAR));
	children.emplace_back("confidence", std::isfinite(a.confidence) ? Value::DOUBLE(a.confidence)
	                                                                : Value(LogicalType::DOUBLE));
	children.emplace_back("model", Value(a.model.empty() ? fallback_model : a.model));
	children.emplace_back("score", (a.kind == "score" && std::isfinite(a.expected)) ? Value::DOUBLE(a.expected)
	                                                                                : Value(LogicalType::DOUBLE));
	if (!a.distribution.empty()) {
		vector<Value> keys;
		vector<Value> values;
		for (auto &kv : a.distribution) {
			keys.emplace_back(Value(kv.first));
			values.emplace_back(Value::DOUBLE(kv.second));
		}
		children.emplace_back("distribution",
		                      Value::MAP(LogicalType::VARCHAR, LogicalType::DOUBLE, std::move(keys), std::move(values)));
	} else {
		children.emplace_back("distribution", Value(LogicalType::MAP(LogicalType::VARCHAR, LogicalType::DOUBLE)));
	}
	return Value::STRUCT(std::move(children));
}


void RegisterDecideTableFunctions(ExtensionLoader &loader) {
	const auto V = LogicalType::VARCHAR;
	{
		TableFunction func("anofox_decide_doctor", {}, DECIDE_GUARD(DecideDoctorScan),
		                   DECIDE_GUARD(DecideDoctorBind), DecideDoctorInitGlobal);
		RegisterTableFunctionWithAlias(
		    loader, std::move(func), "decide_doctor",
		    DecideDocs("Check whether the setup is ready and say how to fix what is not: the default model, the "
		               "registered models, the remote opt-in, one row per registered model (files readable, API key "
		               "found and from where, endpoint) and the telemetry state. Columns: item, status "
		               "(ok / warn / fail), detail, fix. Run it first when a call does not work.",
		               "models", {{{}, {}, "SELECT * FROM decide_doctor();"}}));
	}
	{
		TableFunction func("anofox_decide_services", {}, DECIDE_GUARD(DecideServicesScan),
		                   DECIDE_GUARD(DecideServicesBind), DecideServicesInitGlobal);
		RegisterTableFunctionWithAlias(
		    loader, std::move(func), "decide_services",
		    DecideDocs("List every online service that takes an API key (the remote providers and huggingface for "
		               "decide_download) and whether a key is found for it now. Columns: service (the SERVICE of "
		               "CREATE SECRET (TYPE anofox_decide, SERVICE ..., API_KEY ...)), display, default_host, env_var "
		               "(read only for the default host), secret_fields, key_found, key_source (where the key comes "
		               "from; keys are never shown). Order: a stored secret, the model's key_env, the env var.",
		               "models", {{{}, {}, "SELECT * FROM decide_services();"}}));
	}
	// Primary names are anofox_decide_*; decide_* are aliases (tabfm convention).
	{
		TableFunction func("anofox_decide_models", {}, DECIDE_GUARD(DecideModelsScan),
		                   DECIDE_GUARD(DecideModelsBind), DecideModelsInitGlobal);
		RegisterTableFunctionWithAlias(
		    loader, std::move(func), "decide_models",
		    DecideDocs("List the models registered on this database instance and whether each can be called now. "
		               "Columns: model, provider, mode ('test' / 'local' / 'remote'), path, is_default, ready, hint "
		               "(what to do when it is not ready), profile, endpoint, wire_model, calibration, device, input, "
		               "prompt_cache_key, key_source (where a remote model's API key comes from). The built-in 'stub' test "
		               "model is always present; register more with decide_register_model.",
		               "models", {{{}, {}, "SELECT * FROM decide_models();"}}));
	}
	{
		const auto B = LogicalType::BOOLEAN;
		TableFunctionSet set("anofox_decide_table");
		auto add_table_overload = [&](vector<LogicalType> types) {
			TableFunction tf(std::move(types), DECIDE_GUARD(DecideTableScan), DECIDE_GUARD(DecideTableBind),
			                 DecideTableInitGlobal, DecideTableInitLocal);
			tf.in_out_function = DECIDE_GUARD(DecideTableInOut);
#if __has_include("duckdb/main/profiler/profiling_node.hpp")
			AttachDecideExplainHooks(tf, DecideTableToString, DecideTableGetMetrics, nullptr);
#else
			AttachDecideExplainHooks(tf, DecideTableToString, nullptr, nullptr);
#endif
			duckdb_compat::AddNamedParameter(tf, "model", V);
			duckdb_compat::AddNamedParameter(tf, "local_only", B);
			set.AddFunction(std::move(tf));
		};
		add_table_overload({V, V});
		add_table_overload({V, V, V});
		add_table_overload({V, V, B});
		add_table_overload({V, V, V, B});
		RegisterTableFunctionSetWithAlias(
		    loader, std::move(set), "decide_table",
		    DecideDocs("Score several questions against one state and return one row per answer (question id, "
		               "kind, probability, choice, confidence, model, plus score and distribution). `questions` is a JSON array of "
		               "{id, kind: 'binary'|'choice'|'score', instruction[, options | levels]} objects. With constant "
		               "arguments it is one request for all questions; in LATERAL over a table of states it scores "
		               "every row, one request per row and one row at a time (for many rows use the scalar functions, "
		               "which run concurrently). Name the model with `model :=` or the third argument; pass "
		               "`local_only := true` to atomically enforce non-remote inference.",
		               "evaluate",
		               {{{"state", "questions"}, {V, V},
		                 "SELECT * FROM decide_table('The bill is wrong.', '[{\"id\":\"refund\",\"kind\":\"binary\",\"instruction\":\"A refund is requested.\"}]', model := 'stub');"},
		                {{"state", "questions", "model"}, {V, V, V},
		                 "SELECT * FROM tickets, LATERAL (SELECT * FROM decide_table(tickets.body, '[{\"id\":\"refund\",\"kind\":\"binary\",\"instruction\":\"A refund is requested.\"}]', model := 'jev-latest')) dt;"},
		                {{"state", "questions", "local_only"}, {V, V, B},
		                 "SELECT * FROM decide_table('The bill is wrong.', '[{\"id\":\"refund\",\"kind\":\"binary\",\"instruction\":\"A refund is requested.\"}]', local_only := true);"},
		                {{"state", "questions", "model", "local_only"}, {V, V, V, B},
		                 "SELECT * FROM tickets, LATERAL (SELECT * FROM decide_table(tickets.body, '[{\"id\":\"refund\",\"kind\":\"binary\",\"instruction\":\"A refund is requested.\"}]', model := 'stub', local_only := true)) dt;"}}));
	}
}

} // namespace anofox
} // namespace duckdb
