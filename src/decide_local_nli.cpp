// DecideLocalNli — local scoring: the in-process models on the ggml engine (CPU) or a GPU plugin.

#include "decide_local_nli.hpp"
#include "decide_interrupt.hpp"
#include "decide_keyed_cache.hpp"
#include "anofox_ggml_adapter/devices.hpp"
#include "duckdb_compat.hpp"
#include "decide_bundled_resources.hpp"
#include "decide_catalog.hpp"
#include "decide_devices.hpp"
#include "decide_errors.hpp"
#include "decide_local_ggml.hpp"
#include "decide_local_weights.hpp"
#include "decide_plugin_loader.hpp"
#include "decide_provider.hpp"
#include "decide_registration.hpp"
#include "decide_remote.hpp" // DecideQuestion/DecideAnswer (provider-neutral structs)
#include "decide_stats.hpp"
#include "decide_tokenizer.hpp"

#include "yyjson.hpp"

#include "duckdb/main/client_context.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/storage/buffer/buffer_pool_reservation.hpp"
#include "duckdb/storage/buffer_manager.hpp"
#include "duckdb/storage/object_cache.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/file_system.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <map>
#include <mutex>

using namespace duckdb_yyjson; // NOLINT (same precedent as decide_tokenizer.cpp)

namespace duckdb {
namespace anofox {

namespace {

//--- Laya profile config (rl_agent_config.json) -----------------------------

struct LayaConfig {
	int64_t max_len = 1024;
	int64_t head_max_len = 256;
	double temperature[3] = {1.0, 1.0, 1.0};      // per qtype: choice, score, noul
	std::map<string, double> temperature_by_options; // "choice:3-5" -> T
};

//--- Session cache (per database instance, tabfm state pattern) -------------

struct DecideLocalCache : public ObjectCacheEntry {
	using Sessions = DecideKeyedCache<DecideLocalSession, shared_ptr<DecideLocalSession>>;

	explicit DecideLocalCache(BufferPool &pool) : reservation(MemoryTag::EXTENSION, pool, 0) {
	}
	static constexpr const char *OBJECT_CACHE_KEY = "anofox_decide_local_nli";
	static std::string ObjectType() {
		return OBJECT_CACHE_KEY;
	}
	std::string GetObjectType() override {
		return ObjectType();
	}
	//! DuckDB reads this once, when it inserts the still empty cache, so it cannot stand for the weights: `reservation` does. A valid
	//! size keeps the cache evictable under memory pressure, and it must not be 0: DuckDB 1.5 stops evicting (and reports out of
	//! memory) when the entries it dropped add up to nothing.
	optional_idx GetEstimatedCacheMemory() const override {
		return optional_idx(sizeof(DecideLocalCache));
	}
	shared_ptr<DecideLocalSession> GetOrBuild(const string &key, const string &group, const std::function<Sessions::Built()> &build) {
		auto session = sessions.GetOrBuild(key, group, build);
		SyncReservation();
		return session;
	}
	//! Makes the buffer pool count what the cached sessions hold now.
	void SyncReservation() {
		std::lock_guard<std::mutex> guard(reservation_lock);
		const idx_t bytes = sessions.Bytes();
		if (bytes != reservation.size) {
			reservation.Resize(bytes);
		}
	}
	//! One session per (model, variant): built once outside any shared lock, and a new variant (another thread count or
	//! device) replaces the model's old one (see decide_keyed_cache.hpp).
	Sessions sessions;
	std::mutex lock; // tokenizers and Laya configs (small, quick to load)
	std::map<string, shared_ptr<DecideTokenizer>> tokenizers;
	std::map<string, shared_ptr<LayaConfig>> laya_configs;

private:
	//! The host memory of the cached sessions (weights, full graphs), counted against memory_limit. The database destroys its object
	//! cache, and this with it, before its buffer pool.
	std::mutex reservation_lock;
	TempBufferPoolReservation reservation;
};

shared_ptr<DecideLocalCache> LocalCache(ClientContext &context) {
	return ObjectCache::GetObjectCache(context).GetOrCreate<DecideLocalCache>(
	    DecideLocalCache::OBJECT_CACHE_KEY, BufferManager::GetBufferManager(context).GetBufferPool());
}


shared_ptr<LayaConfig> LoadLayaConfig(ClientContext &context, const string &path, const string &function) {
	auto cache = LocalCache(context);
	{
		std::lock_guard<std::mutex> guard(cache->lock);
		auto it = cache->laya_configs.find(path);
		if (it != cache->laya_configs.end()) {
			return it->second;
		}
	}
	static const char *copy_fix = "copy rl_agent_config.json from the Laya checkpoint folder you exported the graph "
	                              "from, next to the graph";
	auto raw = DecideReadLocalFile(context, path, "laya config");
	auto doc = yyjson_read(raw.data(), raw.size(), 0);
	if (!doc) {
		throw InvalidInputException(
		    DecideMsg(function, "the Laya config file '" + path + "' is not valid JSON", copy_fix));
	}
	struct DocFree {
		yyjson_doc *d;
		~DocFree() {
			yyjson_doc_free(d);
		}
	} doc_free {doc};
	auto root = yyjson_doc_get_root(doc);
	if (!root || !yyjson_is_obj(root)) {
		throw InvalidInputException(
		    DecideMsg(function, "the Laya config file '" + path + "' is not a JSON object", copy_fix));
	}
	// The limits and the calibration temperatures decide every score: a missing key must not fall back
	// to a default silently.
	vector<string> missing;
	for (const char *key : {"max_len", "head_max_len", "temperature"}) {
		if (!yyjson_obj_get(root, key)) {
			missing.push_back(key);
		}
	}
	if (!missing.empty()) {
		throw InvalidInputException(DecideMsg(
		    function, "the Laya config file '" + path + "' lacks the key" + (missing.size() > 1 ? "s " : " ") +
		                  DecideJoinQuoted(missing) + " (it is not a rl_agent_config.json of a Laya checkpoint)",
		    copy_fix));
	}
	auto cfg = make_shared_ptr<LayaConfig>();
	auto num = [&](yyjson_val *v, double &out) {
		if (v && (yyjson_is_real(v) || yyjson_is_int(v))) {
			out = yyjson_get_num(v);
			return true;
		}
		return false;
	};
	vector<string> not_number;
	double tmp = 0;
	if (num(yyjson_obj_get(root, "max_len"), tmp)) {
		cfg->max_len = (int64_t)tmp;
	} else {
		not_number.push_back("max_len");
	}
	if (num(yyjson_obj_get(root, "head_max_len"), tmp)) {
		cfg->head_max_len = (int64_t)tmp;
	} else {
		not_number.push_back("head_max_len");
	}
	auto temps = yyjson_obj_get(root, "temperature");
	if (yyjson_is_arr(temps) && yyjson_arr_size(temps) == 3) {
		size_t idx, max;
		yyjson_val *v;
		yyjson_arr_foreach(temps, idx, max, v) {
			if (!num(v, cfg->temperature[idx])) {
				not_number.push_back("temperature");
				break;
			}
		}
	} else {
		not_number.push_back("temperature");
	}
	if (!not_number.empty()) {
		throw InvalidInputException(DecideMsg(
		    function, "the Laya config file '" + path + "' has an unusable value for " + DecideJoinQuoted(not_number) +
		                  " (max_len and head_max_len are numbers, temperature is a list of 3 numbers)",
		    copy_fix));
	}
	auto by_opts = yyjson_obj_get(root, "temperature_by_options");
	if (by_opts && yyjson_is_obj(by_opts)) {
		size_t idx, max;
		yyjson_val *k, *v;
		yyjson_obj_foreach(by_opts, idx, max, k, v) {
			double t = 1.0;
			num(v, t);
			cfg->temperature_by_options[yyjson_get_str(k)] = t;
		}
	}
	if (cfg->max_len < 32 || cfg->head_max_len < 8 || cfg->head_max_len + 4 >= cfg->max_len) {
		throw InvalidInputException(DecideMsg(
		    function, "the Laya config file '" + path + "' has unusable limits: max_len = " +
		                  std::to_string(cfg->max_len) + ", head_max_len = " + std::to_string(cfg->head_max_len) +
		                  " (max_len must be at least 32, head_max_len at least 8 and more than 4 below max_len)",
		    copy_fix));
	}
	std::lock_guard<std::mutex> guard(cache->lock);
	cache->laya_configs[path] = cfg;
	return cfg;
}

// Laya temp_bucket(): "<type>:<2|3-5|6-10|11+>".
string LayaTempBucket(int qtype, size_t k) {
	const char *type = qtype == 2 ? "noul" : qtype == 1 ? "score" : "choice";
	const char *size = k <= 2 ? "2" : k <= 5 ? "3-5" : k <= 10 ? "6-10" : "11+";
	return string(type) + ":" + size;
}

} // namespace

struct DecideLocalSession::Impl {
	// GPU sessions: the plugin backend scores; it holds its own weights on the device.
	unique_ptr<DecidePluginSession> plugin;
};

int DecideLocalEngineThreads(ClientContext &context) {
	const int duckdb_threads = static_cast<int>(TaskScheduler::GetScheduler(context).NumberOfThreads());
	return std::max(1, std::min(duckdb_threads, ::anofox::ggml_adapter::PhysicalCpuCores()));
}

namespace {

//! The ggml engine's threads (anofox_decide runs one forward pass at a time per model).
int EngineThreads(ClientContext &context) {
	return DecideLocalEngineThreads(context);
}

const vector<string> kGraphInputs = {"input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"};

//! The ggml engine's thread count is fixed when a CPU session is built, so it is part of the session's key: SET threads takes effect
//! on the next call instead of being ignored until the database restarts.
string EngineKey(ClientContext &context, const string &key) {
	return "ggml@" + std::to_string(EngineThreads(context)) + "|" + key;
}

using SessionBuilt = DecideLocalCache::Sessions::Built;

idx_t WeightBytes(const DecideLoadedWeights &w) {
	idx_t total = 0;
	for (auto b : w.bytes) {
		total += b;
	}
	return total;
}

// The session cache is keyed by what the session runs on: the CPU session of a graph is not the CUDA session
// of the same graph, and a different precision is a different session.
// A GPU session also names the plugin it was created from (path and file identity): a plugin replaced by
// decide_accelerate(), or copied over by hand, must not be answered by a session built from the old one, and a
// different anofox_decide_ep_path is a different plugin.
string SessionKey(const string &base, const DecideDeviceChoice &device, const string &precision,
                  const string &plugin_path = "") {
	if (device.backend == "cpu") {
		return base + "@cpu";
	}
	return base + "@" + device.device_id + "/" + precision + "|" + plugin_path + "#" +
	       DecidePluginFileIdentity(plugin_path);
}

} // namespace

shared_ptr<DecideLocalSession> DecideLocalSession::Open(ClientContext &context, const string &graph_path,
                                                        const char *function_name) {
	const string function = function_name;
	if (graph_path.empty()) {
		throw InvalidInputException(DecideMsg(function, "the local model has no graph path",
		                                      "register it with the graph as the 3rd argument: SELECT "
		                                      "decide_register_model('<id>', 'local', '<model.onnx path>')"));
	}
	auto cache = LocalCache(context);
	const string key = EngineKey(context, SessionKey(graph_path, DecideDeviceChoice(), "fp32"));
	return cache->GetOrBuild(key, "graph:" + graph_path, [&]() -> SessionBuilt {
		auto handle = shared_ptr<DecideLocalSession>(new DecideLocalSession(graph_path, "ggml"));
		// Read through DuckDB's filesystem (F4): same access gate as read_csv.
		string bytes = DecideReadLocalFile(context, graph_path, "graph");
		const idx_t size = bytes.size(); // the full graph carries its weights: what the session holds
		handle->ggml = DecideGgmlOpenFull(std::move(bytes), graph_path, kGraphInputs, EngineThreads(context), function);
		handle->vocab_rows = DecideGgmlVocabRows(*handle->ggml);
		return {handle, size};
	});
}

void DecideLocalSession::InvalidateGpuSessions(ClientContext &context) {
	// Sessions already handed out keep their own reference and finish; new calls build from the new plugin.
	auto cache = LocalCache(context);
	cache->sessions.EraseIf([](const DecideLocalSession &s) { return s.impl && s.impl->plugin; });
	cache->SyncReservation();
}

shared_ptr<DecideLocalSession> DecideLocalSession::Open(ClientContext &context, const DecideModelEntry &entry,
                                                        const char *function_name) {
	const string function = function_name;
	// Where this call runs: anofox_decide_device, the discovered hardware and the installed plugins. An explicit
	// device that cannot serve the model throws here, with the fix (the check is the shared servability predicate).
	const auto device = DecideResolveDevice(context, entry, function.c_str());
	if (entry.bundled_graph.empty() && device.backend == "cpu") {
		return Open(context, entry.graph_path, function.c_str());
	}
	if (entry.bundled_graph.empty()) {
		// A model registered with its own .onnx, on a GPU: the plugin gets the whole graph, which carries its weights (read during
		// create only, then released). Read through DuckDB's filesystem, as for the CPU.
		const string precision = DecideGpuPrecision(context);
		const string plugin_path = DecidePluginPath(DecidePluginDir(context), device.backend);
		const string key = SessionKey(entry.graph_path, device, precision, plugin_path);
		auto cache = LocalCache(context);
		bool graph_refused = false;
		try {
			return cache->GetOrBuild(key, "graph:" + entry.graph_path, [&]() -> SessionBuilt {
		DecidePluginRequest request;
		request.graph_bytes = make_shared_ptr<string>(DecideReadLocalFile(context, entry.graph_path, "graph"));
		request.model = entry.id;
		request.backend = device.backend;
		request.arch = device.arch;
		request.precision = precision;
		request.cache_dir = (std::filesystem::path(DecideCacheDir(context, function.c_str())) / "gpu-cache").string();
		request.device_ordinal = device.ordinal;
		auto handle = shared_ptr<DecideLocalSession>(new DecideLocalSession(entry.graph_path, "plugin:" + device.backend));
		handle->impl = make_shared_ptr<Impl>();
		handle->vocab_rows = DecideGraphVocabRows(request.graph_bytes->data(), request.graph_bytes->size());
		handle->impl->plugin = DecideLoadPlugin(plugin_path, std::move(request), function, &graph_refused);
		return {handle, 0}; // the plugin keeps the graph's weights on the device; the host's copy was released after create
			});
		} catch (const std::exception &e) {
			// A user's graph the plugin cannot run (an op it lacks, weights in an external file, other inputs) is not servable there:
			// remember why, so decide_models() and decide_backends() say so and 'auto' scores it on the CPU from now on. An explicit
			// device keeps the error. A failure of the device itself (out of memory, a driver error) is not about the graph: it is
			// raised as for a catalog model and not remembered.
			if (!graph_refused) {
				throw;
			}
			DecideRememberPluginRefusal(plugin_path, entry.graph_path, ErrorData(e).RawMessage());
			if (DecideDeviceSetting(context) != "auto") {
				throw;
			}
		}
		return Open(context, entry.graph_path, function.c_str());
	}
	const string precision = DecideGpuPrecision(context);
	const string base = "weights:" + entry.bundled_graph + "|" + entry.weights_path;
	const string plugin_path =
	    device.backend == "cpu" ? string() : DecidePluginPath(DecidePluginDir(context), device.backend);
	const string key = device.backend == "cpu" ? EngineKey(context, SessionKey(base, device, precision, plugin_path))
	                                           : SessionKey(base, device, precision, plugin_path);
	auto cache = LocalCache(context);
	bool graph_refused = false;
	try {
	return cache->GetOrBuild(key, base, [&]() -> SessionBuilt {
	auto graph = DecideLookupResource(entry.bundled_graph);
	auto map_resource = DecideLookupResource(entry.bundled_map);
	if (!graph.data || !map_resource.data) {
		throw InternalException("anofox_decide: the bundled graph '%s' or map '%s' is missing from this build",
		                        entry.bundled_graph, entry.bundled_map);
	}
	// The cache file is read through DuckDB's access rules first (allowed_directories / enable_external_access).
	try {
		FileSystem::GetFileSystem(context).OpenFile(entry.weights_path, FileOpenFlags::FILE_FLAGS_READ)->Close();
	} catch (const PermissionException &) {
		throw;
	} catch (const std::exception &) {
		// not openable: DecideLoadWeights reports it with the right fix
	}
	if (device.backend != "cpu") {
		// GPU: the plugin (anofox-ggml-adapter, ABI v3) gets the embedded weight-free graph's bytes and the weights its initializers
		// read, loaded here exactly as for the CPU (renamed and transposed per the tensor map); the session keeps them alive.
		auto gpu_map = DecideParseTensorMap(map_resource.data, map_resource.size, entry.bundled_map);
		DecidePluginRequest request;
		request.graph_data = graph.data;
		request.graph_size = graph.size;
		request.weights = DecideLoadWeights(gpu_map, entry.weights_path, entry.id, function.c_str(), /*keep_16bit=*/true);
		// What the session holds in host memory: the checkpoint itself leaves the resident set once the plugin has it (the plugin
		// loader), only an arena of transposed or upcast tensors stays.
		const idx_t host_bytes = request.weights->arena_bytes;
		request.model = entry.id;
		request.backend = device.backend;
		request.arch = device.arch;
		request.precision = precision;
		request.cache_dir = (std::filesystem::path(DecideCacheDir(context, function.c_str())) / "gpu-cache").string();
		request.device_ordinal = device.ordinal;
		auto handle = shared_ptr<DecideLocalSession>(new DecideLocalSession(base, "plugin:" + device.backend));
		handle->impl = make_shared_ptr<Impl>();
		handle->vocab_rows = DecideGraphVocabRows(graph.data, graph.size);
		handle->impl->plugin = DecideLoadPlugin(plugin_path, std::move(request), function, &graph_refused);
		return {handle, host_bytes};
	}
	auto map = DecideParseTensorMap(map_resource.data, map_resource.size,
	                                entry.bundled_map);
	auto handle = shared_ptr<DecideLocalSession>(new DecideLocalSession(base, "ggml"));
	auto weights = DecideLoadWeights(map, entry.weights_path, entry.id, function.c_str());
	const idx_t bytes = WeightBytes(*weights);
	handle->ggml = DecideGgmlOpenWeightFree(graph.data, graph.size, std::move(weights), entry.bundled_graph, kGraphInputs,
	                                        EngineThreads(context), function);
	handle->vocab_rows = DecideGgmlVocabRows(*handle->ggml);
	return {handle, bytes};
	});
	} catch (const std::exception &e) {
		// Only a plugin that lacks an op of this graph (an older plugin, or MLX and julia-2) lets 'auto' use the CPU. Every other failure to
		// create a session for a catalog graph is the device's and is raised.
		const auto message = ErrorData(e).RawMessage();
		if (!graph_refused || !StringUtil::Contains(message, "plugin cannot run this model's graph")) {
			throw;
		}
		DecideRememberPluginRefusal(plugin_path, entry.bundled_graph, message);
		if (DecideDeviceSetting(context) != "auto") {
			throw;
		}
	}
	return Open(context, entry, function_name); // the refusal is remembered, so this device is not chosen again
}

void DecideLocalSession::Precompile(int64_t batch, int64_t seq, int64_t markers, const char *function_name) {
	if (impl && impl->plugin) {
		impl->plugin->Precompile(batch, seq, markers, function_name);
	}
}

int64_t DecideLocalSession::Compiles() const {
	return ggml ? DecideGgmlCompiles(*ggml) : 0;
}

string DecideLocalSession::PluginBackend() const {
	return impl && impl->plugin ? impl->plugin->Backend() : string(); // a CPU session has no impl
}

vector<vector<float>> DecideLocalSession::Score(const DecideLocalBatch &batch, const char *function_name) {
	const string function = function_name;
	if (batch.batch <= 0 || batch.seq <= 0 || batch.markers <= 0) {
		throw InvalidInputException(DecideMsg(function, "refusing an empty batch for the local model",
		                                      "pass at least one question and a text"));
	}
	// A tokenizer of another model gives ids this one has no embedding for. Not every engine checks (MLX reads whatever is there).
	for (const auto id : batch.ids) {
		if (id < 0 || (vocab_rows > 0 && id >= vocab_rows)) {
			throw InvalidInputException(DecideMsg(
			    function,
			    "the tokenizer gave the token id " + std::to_string(id) + ", but the local model '" + graph_path + "' knows " +
			        (vocab_rows > 0 ? "only the ids 0 to " + std::to_string(vocab_rows - 1) : string("no negative ids")),
			    "register the model with the tokenizer.json that shipped with it"));
		}
	}
	runs++;
	if (impl && impl->plugin) {
		return impl->plugin->Run(batch, function);
	}
	if (!ggml) {
		throw InternalException("anofox_decide: a local session has neither a ggml model nor a plugin");
	}
	return DecideGgmlScore(*ggml, batch, function);
}

//--- Collation (data.sequence port, non-strict) ------------------------------

static std::string CleanText(const DecideTokenizer &tok, const std::string &text) {
	// Non-strict sanitize: mask tokens never reach the encoder as ids.
	const std::string &m = tok.Specials().mask_token;
	if (m.empty()) {
		return text;
	}
	std::string out;
	size_t pos = 0;
	while (true) {
		auto at = text.find(m, pos);
		if (at == std::string::npos) {
			out.append(text, pos, std::string::npos);
			break;
		}
		out.append(text, pos, at - pos);
		out.push_back(' ');
		pos = at + m.size();
	}
	return out;
}

// "question 'dept'" ("" for the internal id of the single-question scalars, which the user never wrote)
static string QuestionLabel(const string &question_id) {
	return (question_id.empty() || question_id == "q") ? string() : "question '" + question_id + "'";
}

// " (question 'dept')" or ""
static string QuestionSuffix(const string &question_id) {
	const auto label = QuestionLabel(question_id);
	return label.empty() ? string() : " (" + label + ")";
}

static string Preview(const string &text) {
	const size_t max_chars = 32;
	if (text.size() <= max_chars) {
		return text;
	}
	size_t cut = max_chars;
	while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) {
		cut--; // do not split a UTF-8 sequence
	}
	return text.substr(0, cut) + "...";
}

std::vector<int32_t> DecideEncodeState(const DecideTokenizer &tok, const string &state, const std::function<bool()> &is_interrupted) {
	return tok.Encode(CleanText(tok, state), is_interrupted);
}

DecideCollatedRow DecideCollateRow(const DecideTokenizer &tok, const std::string &state,
                                   const std::string &question, const duckdb::vector<string> &options,
                                   int qtype, int64_t max_length, int64_t head_length,
                                   bool allow_empty_state_room, const string &function,
                                   const string &question_id, const std::vector<int32_t> *state_ids_given,
                                   const std::function<bool()> &is_interrupted) {
	const auto label = QuestionLabel(question_id);
	const string subject = label.empty() ? string("the question") : label;
	if (options.size() < 2 || options.size() > DECIDE_LOCAL_MAX_OPTIONS) {
		throw InvalidInputException(DecideMsg(
		    function, subject + " has " + std::to_string(options.size()) + " option" +
		                  (options.size() == 1 ? "" : "s") + ", but local models need 2 to 20",
		    "give the question between 2 and 20 options"));
	}
	for (size_t i = 0; i < options.size(); i++) {
		if (options[i].empty()) {
			throw InvalidInputException(DecideMsg(function,
			                                      "option " + std::to_string(i + 1) + " of " + subject +
			                                          " is an empty string",
			                                      "give every option a non-empty text"));
		}
	}
	if (question.empty()) {
		throw InvalidInputException(DecideMsg(function, subject + " has an empty instruction",
		                                      "give the question a non-empty instruction text"));
	}
	const auto &sp = tok.Specials();
	const char *type_name = (qtype == 2) ? "noul" : (qtype == 1) ? "score" : "choice";
	auto head = tok.Encode(std::string(type_name) + " question: " + CleanText(tok, question), is_interrupted);
	DecideTruncation trunc;
	trunc.max_length = max_length;
	trunc.head_length = head_length;
	trunc.head_tokens = (int64_t)head.size();
	const int64_t OPTION_CAP = 48;
	trunc.option_limit = OPTION_CAP;
	std::vector<std::vector<int32_t>> opt_ids;
	std::vector<int64_t> opt_full; // token count of each option before any cut
	for (auto &o : options) {
		auto ids = tok.Encode(" " + CleanText(tok, o), is_interrupted);
		opt_full.push_back((int64_t)ids.size());
		trunc.max_option_tokens = std::max<int64_t>(trunc.max_option_tokens, (int64_t)ids.size());
		if ((int64_t)ids.size() > OPTION_CAP) {
			ids.resize((size_t)OPTION_CAP);
		}
		opt_ids.push_back(std::move(ids));
	}

	// Head budget mirrors upstream data.sequence (strict=False): the head
	// shares head_length with the options (each carries its MASK marker).
	auto head_budget = [&]() {
		int64_t b = head_length;
		for (auto &o : opt_ids) {
			b -= (int64_t)o.size() + 1;
		}
		return b;
	};
	int64_t budget = head_budget();
	if (budget < 16) {
		int64_t per_option = std::max<int64_t>(4, (head_length - 16) / (int64_t)opt_ids.size());
		for (auto &o : opt_ids) {
			if ((int64_t)o.size() > per_option) {
				o.resize((size_t)per_option);
			}
		}
		trunc.option_limit = std::min(trunc.option_limit, per_option);
		budget = head_budget();
	}
	for (size_t i = 0; i < opt_ids.size(); i++) {
		if (opt_full[i] > (int64_t)opt_ids[i].size()) {
			if (trunc.options_cut == 0) {
				trunc.first_cut_option = (int64_t)i;
				trunc.first_cut_tokens = opt_full[i];
			}
			trunc.options_cut++;
		}
	}
	if ((int64_t)head.size() > std::max<int64_t>(8, budget)) {
		head.resize((size_t)std::max<int64_t>(8, budget));
	}
	trunc.head_kept = (int64_t)head.size();

	DecideCollatedRow row;
	row.qtype = qtype;
	row.ids.push_back(sp.cls);
	row.ids.insert(row.ids.end(), head.begin(), head.end());
	row.ids.push_back(sp.sep);
	for (auto &o : opt_ids) {
		row.markers.push_back((int64_t)row.ids.size());
		row.ids.push_back(sp.mask);
		row.ids.insert(row.ids.end(), o.begin(), o.end());
	}
	row.ids.push_back(sp.sep);
	auto state_ids = state_ids_given ? *state_ids_given : DecideEncodeState(tok, state, is_interrupted);
	trunc.state_tokens = (int64_t)state_ids.size();
	int64_t room = max_length - (int64_t)row.ids.size() - 1;
	if (room < 1 && !allow_empty_state_room) {
		throw InvalidInputException(DecideMsg(
		    function,
		    "the question and options use " + std::to_string(row.ids.size()) + " tokens, which leaves no room for the "
		    "text within the limit of " + std::to_string(max_length) + " tokens" + QuestionSuffix(question_id),
		    "shorten the question or the options, or raise anofox_decide_max_length (Laya models take their limit "
		    "from rl_agent_config.json)"));
	}
	if (room < 0) {
		room = 0;
	}
	if ((int64_t)state_ids.size() > room) {
		state_ids.resize((size_t)room);
	}
	trunc.state_kept = (int64_t)state_ids.size();
	row.ids.insert(row.ids.end(), state_ids.begin(), state_ids.end());
	row.ids.push_back(sp.sep);
	row.truncation = trunc;
	return row;
}

DecideCollatedRow DecideCollateJulia2Row(const DecideTokenizer &tok, const string &state, const string &question, const string &kind,
                                         const vector<string> &options, int64_t max_length, const string &function,
                                         const string &question_id, bool fail_on_truncate,
                                         const std::function<bool()> &is_interrupted) {
	const auto label = QuestionLabel(question_id);
	const string subject = label.empty() ? string("the question") : label;
	if (question.empty()) {
		throw InvalidInputException(
		    DecideMsg(function, subject + " has an empty instruction", "give the question a non-empty instruction text"));
	}
	vector<string> lines;
	if (kind == "noul") {
		lines = {"true: Yes", "false: No"};
	} else {
		if (options.size() < 2 || options.size() > DECIDE_JULIA2_MAX_OPTIONS) {
			throw InvalidInputException(DecideMsg(function,
			                                      subject + " has " + std::to_string(options.size()) + " option" +
			                                          (options.size() == 1 ? "" : "s") + ", but this model needs 2 to 255",
			                                      "give the question between 2 and 255 options"));
		}
		for (size_t i = 0; i < options.size(); i++) {
			if (options[i].empty()) {
				throw InvalidInputException(DecideMsg(function, "option " + std::to_string(i + 1) + " of " + subject + " is an empty string",
				                                      "give every option a non-empty text"));
			}
			lines.push_back(kind == "score" ? std::to_string(i) + ": " + options[i] : options[i]);
		}
	}
	string tail = "\n\n### Question (" + kind + ")\n" + question + "\n\n### Options\n";
	for (size_t i = 0; i < lines.size(); i++) {
		string code;
		if (i >= 26) {
			code.push_back((char)('A' + (i - 26) / 26)); // A..Z, AA, AB, ...
		}
		code.push_back((char)('A' + (i < 26 ? i : (i - 26) % 26)));
		tail += (i ? "\n" : "") + code + ". " + lines[i];
	}
	tail += "\n\n### Answer:";
	const string head = "### State\n";
	auto encode = [&](size_t keep) { // as one text: the pieces at the seams depend on both sides
		return tok.Encode(head + state.substr(0, keep) + tail, is_interrupted);
	};
	auto whole_characters = [&](size_t keep) { // do not split a UTF-8 sequence
		while (keep > 0 && keep < state.size() && (static_cast<unsigned char>(state[keep]) & 0xC0) == 0x80) {
			keep--;
		}
		return keep;
	};
	size_t keep = state.size();
	std::vector<int32_t> ids;
	// A token is a few bytes, so the cut lies well within the first 16 bytes per token of the limit: do not tokenise megabytes to find it.
	const size_t plausible = (size_t)std::max<int64_t>(max_length, 1) * 16;
	if (!fail_on_truncate && state.size() > plausible) {
		keep = whole_characters(plausible);
		ids = encode(keep);
	}
	if ((int64_t)ids.size() <= max_length) { // the usual case, or a text of very long tokens (runs of spaces), which may fit after all
		keep = state.size();
		ids = encode(keep);
	}
	DecideCollatedRow row;
	auto &trunc = row.truncation;
	trunc.max_length = trunc.head_length = max_length;
	const auto total = (int64_t)ids.size();
	trunc.state_tokens = trunc.state_kept = total; // replaced below when the prompt does not fit
	if (total > max_length) {
		const auto frame = (int64_t)encode(0).size();
		if (frame >= max_length) {
			throw InvalidInputException(DecideMsg(
			    function,
			    "the question and options use " + std::to_string(frame) + " tokens, which leaves no room for the text within the limit of " +
			        std::to_string(max_length) + " tokens" + QuestionSuffix(question_id),
			    "shorten the question or the options, or raise anofox_decide_max_length"));
		}
		trunc.state_tokens = std::max<int64_t>(total - frame, 1);
		trunc.state_kept = std::min<int64_t>(max_length - frame, trunc.state_tokens - 1);
		if (fail_on_truncate) {
			throw InvalidInputException(DecideTruncationMessage(trunc, function, question_id, options, false));
		}
		// Cut the text, not the tokens: shrink it in proportion until the whole prompt fits.
		while ((int64_t)ids.size() > max_length && keep > 0) {
			const double share = (double)(max_length - frame) / (double)std::max<int64_t>((int64_t)ids.size() - frame, 1);
			keep = whole_characters(std::min<size_t>(keep - 1, (size_t)((double)keep * std::min(share, 0.999))));
			ids = encode(keep);
		}
	}
	row.ids.assign(ids.begin(), ids.end());
	row.markers.assign(lines.size(), (int64_t)row.ids.size() - 1);
	row.qtype = kind == "noul" ? 2 : (kind == "score" ? 1 : 0);
	return row;
}

string DecideTruncationMessage(const DecideTruncation &t, const string &function, const string &question_id,
                               const vector<string> &options, bool laya) {
	const string suffix = QuestionSuffix(question_id);
	const string label = QuestionLabel(question_id);
	const string subject = label.empty() ? string("the question") : label;
	const string ignore_hint = "SET anofox_decide_on_truncate = 'ignore';";
	const char *laya_note = "; Laya models take this limit from their rl_agent_config.json, so anofox_decide_max_length "
	                        "and anofox_decide_head_length do not apply to them";
	if (t.OptionsCut()) {
		const auto idx = (size_t)t.first_cut_option;
		string what = "option " + std::to_string(idx + 1) + " ('" + Preview(idx < options.size() ? options[idx] : "") +
		              "') of " + subject + " is " + std::to_string(t.first_cut_tokens) +
		              " tokens but the local model reads at most " + std::to_string(t.option_limit) +
		              " tokens of an option" +
		              (t.options_cut > 1 ? "; " + std::to_string(t.options_cut - 1) + " more option" +
		                                       (t.options_cut > 2 ? "s are" : " is") + " cut too"
		                                 : string());
		if (t.option_limit < 48) {
			what += "; the limit is below 48 because the question and options share " +
			        string(laya ? "head_max_len" : "anofox_decide_head_length") + " = " +
			        std::to_string(t.head_length) + " tokens";
		}
		if (laya) {
			what += laya_note;
		}
		return DecideMsg(function, what,
		                 "shorten the options" +
		                     string(laya ? ", use a model with a longer head" : ", raise anofox_decide_head_length") +
		                     ", or " + ignore_hint);
	}
	if (t.HeadCut()) {
		string what = "the question is " + std::to_string(t.head_tokens) + " tokens but only " +
		              std::to_string(t.head_kept) + " fit in the head budget of " + std::to_string(t.head_length) +
		              " tokens (" + (laya ? "head_max_len" : "anofox_decide_head_length") +
		              ", shared with the options); the last " + std::to_string(t.head_tokens - t.head_kept) +
		              " tokens of the question would be ignored" + suffix;
		if (laya) {
			what += laya_note;
		}
		return DecideMsg(function, what,
		                 string("shorten the question or the options, ") +
		                     (laya ? "use a model with a longer head" : "raise anofox_decide_head_length") +
		                     ", or " + ignore_hint);
	}
	string what = "the text is " + std::to_string(t.state_tokens) + " tokens but the local model reads at most " +
	              std::to_string(t.state_kept) + " after the question and options (" +
	              (laya ? "max_len" : t.model_limit ? "the model's own limit" : "anofox_decide_max_length") + " = " +
	              std::to_string(t.max_length) + "); " +
	              std::to_string(t.state_tokens - t.state_kept) + " tokens at the end would be ignored" + suffix;
	if (laya) {
		what += laya_note;
	}
	return DecideMsg(function, what,
	                 string("shorten the text, ") + (laya || t.model_limit ? "" : "raise anofox_decide_max_length, ") +
	                     "use a model with a longer window, or " + ignore_hint +
	                     " check lengths with decide_token_count(text).");
}

static shared_ptr<DecideTokenizer> TokenizerFor(ClientContext &context, const string &tokenizer_path, const string &id,
                                                const string &function);

//--- Full local path ---------------------------------------------------------

namespace {

//! Everything one scoring call resolves once: the model profile limits, the truncation policy and the tokenizer.
struct LocalSettings {
	bool laya = false;
	bool julia2 = false;
	shared_ptr<LayaConfig> laya_cfg;
	int64_t max_length = 8192;
	int64_t head_length = 512;
	bool model_limit = false; // max_length is the checkpoint's own limit, below the setting
	bool fail_on_truncate = true;
	shared_ptr<DecideTokenizer> tok; // owned: the cache it came from may be evicted while this call runs
	std::function<bool()> is_interrupted;
};

LocalSettings ResolveLocalSettings(ClientContext &context, const DecideModelEntry &entry, const string &function) {
	LocalSettings st;
	st.laya = entry.profile == "laya";
	st.julia2 = entry.profile == "julia-2";
	Value max_v, head_v;
	if (st.laya) {
		// The laya profile fixes its limits from rl_agent_config.json (the
		// checkpoint was trained/calibrated at these); the settings apply
		// to julia-1 only.
		st.laya_cfg = LoadLayaConfig(context, entry.config_path, function);
		st.max_length = st.laya_cfg->max_len;
		st.head_length = st.laya_cfg->head_max_len;
	} else {
		if (context.TryGetCurrentSetting("anofox_decide_max_length", max_v) && !max_v.IsNull()) {
			st.max_length = BigIntValue::Get(max_v.DefaultCastAs(LogicalType::BIGINT));
		}
		if (context.TryGetCurrentSetting("anofox_decide_head_length", head_v) && !head_v.IsNull()) {
			st.head_length = BigIntValue::Get(head_v.DefaultCastAs(LogicalType::BIGINT));
		}
		if (entry.max_tokens > 0 && st.max_length > entry.max_tokens) {
			st.max_length = entry.max_tokens;
			st.model_limit = true;
			st.head_length = std::min<int64_t>(st.head_length, st.max_length - 5); // the settings' own rule: head + 4 < max
		}
	}
	Value trunc_v;
	if (context.TryGetCurrentSetting("anofox_decide_on_truncate", trunc_v) && !trunc_v.IsNull()) {
		st.fail_on_truncate = trunc_v.ToString() != "ignore";
	}
	st.tok = TokenizerFor(context, entry.tokenizer_path, entry.id, function);
	st.is_interrupted = [&context]() { return DecideInterrupted(context); };
	return st;
}

struct LocalRow {
	DecideCollatedRow c;
	const DecideQuestion *q;
};

//! One row per question, in question order. Throws the first question's error (kind, score levels, truncation).
vector<LocalRow> CollateQuestions(const LocalSettings &st, const string &state, const vector<DecideQuestion> &questions,
                                  const string &function) {
	if (questions.empty()) {
		throw InvalidInputException(DecideMsg(function, "no questions were given to the local model",
		                                      "pass at least one question"));
	}
	const bool laya = st.laya;
	vector<LocalRow> rows;
	if (st.julia2) {
		for (auto &q : questions) {
			if (q.kind == "score") {
				DecideValidateScoreLevels(function, q.id, q.options);
			} else if (q.kind != "noul" && q.kind != "choice") {
				throw InvalidInputException(DecideMsg(
				    function, "question '" + q.id + "' has the kind '" + q.kind + "', which local models do not support",
				    "use 'binary', 'choice' or 'score'"));
			}
			rows.push_back({DecideCollateJulia2Row(*st.tok, state, q.instruction, q.kind, q.kind == "noul" ? vector<string>() : q.options,
			                                       st.max_length, function, q.id, st.fail_on_truncate, st.is_interrupted),
			                &q});
		}
		return rows;
	}
	const auto state_ids = DecideEncodeState(*st.tok, state, st.is_interrupted); // once for all of this text's questions
	for (auto &q : questions) {
		vector<string> options;
		int qtype = 0;
		if (q.kind == "noul") {
			// julia-1 scores the literal labels; laya was trained on
			// rendered "false: ..." / "true: ..." descriptions (rl_common.py
			// render_options), so it needs them to score correctly.
			options = laya ? vector<string> {"false: no, the statement does not hold", "true: yes, the statement holds"}
			               : vector<string> {"false", "true"};
			qtype = 2;
		} else if (q.kind == "choice") {
			options = q.options;
			qtype = 0;
		} else if (q.kind == "score") {
			// Ordered rubric (2..10 levels, validated upstream of the provider). julia-1 scores the level
			// descriptions as given (julia/typed.py); laya renders them "level <i>: <text>" with a 0-based
			// index (rl_common.py render_options).
			DecideValidateScoreLevels(function, q.id, q.options);
			if (laya) {
				for (size_t i = 0; i < q.options.size(); i++) {
					options.push_back("level " + std::to_string(i) + ": " + q.options[i]);
				}
			} else {
				options = q.options;
			}
			qtype = 1;
		} else {
			throw InvalidInputException(DecideMsg(
			    function, "question '" + q.id + "' has the kind '" + q.kind + "', which local models do not support",
			    "use 'binary', 'choice' or 'score'"));
		}
		rows.push_back({DecideCollateRow(*st.tok, state, q.instruction, options, qtype, st.max_length, st.head_length,
		                                 laya, function, q.id, &state_ids, st.is_interrupted),
		                &q});
		rows.back().c.truncation.model_limit = st.model_limit;
		if (st.fail_on_truncate && rows.back().c.truncation.Any()) {
			throw InvalidInputException(
			    DecideTruncationMessage(rows.back().c.truncation, function, q.id, options, laya));
		}
	}
	return rows;
}

//! Pads the rows to [B, T] and [B, M] (masked slots carry the pad token and zeros). For an engine that compiles per shape, M (one marker
//! per option, 2..20) is rounded up to a multiple of 4 (`round_markers`), and B to `rows_to` when that is larger (a GPU pads batches to
//! powers of two: an all-padding row costs it little, a compile a lot). A padding marker or row is masked and never read.
DecideLocalBatch BuildLocalBatch(const LocalSettings &st, const vector<const LocalRow *> &rows, int64_t T, int64_t rows_to = 0,
                                 bool round_markers = true) {
	int64_t M = 0;
	for (auto *r : rows) {
		M = std::max<int64_t>(M, r->c.markers.size());
	}
	if (round_markers) {
		M = (M + 3) / 4 * 4;
	}
	DecideLocalBatch batch;
	batch.batch = std::max<int64_t>((int64_t)rows.size(), rows_to);
	batch.seq = T;
	batch.markers = M;
	batch.ids.assign(batch.batch * T, st.tok->Specials().pad);
	batch.mask.assign(batch.batch * T, 0);
	batch.marker_pos.assign(batch.batch * M, 0);
	batch.marker_mask.assign(batch.batch * M, 0);
	batch.qtype.assign(batch.batch, 0);
	for (size_t b = 0; b < rows.size(); b++) {
		auto &r = rows[b]->c;
		for (size_t i = 0; i < r.ids.size(); i++) {
			batch.ids[b * T + i] = r.ids[i];
			batch.mask[b * T + i] = 1;
		}
		for (size_t i = 0; i < r.markers.size(); i++) {
			batch.marker_pos[b * M + i] = r.markers[i];
			batch.marker_mask[b * M + i] = 1;
		}
		batch.qtype[b] = r.qtype;
	}
	return batch;
}

//! Softmax (with the laya temperature) over one row's own markers, shaped into the answer for its question.
DecideAnswer BuildLocalAnswer(const LocalSettings &st, const DecideModelEntry &entry, const LocalRow &row,
                              const vector<float> &scores_b) {
	const auto *q = row.q;
	// Rows in a mixed batch are padded to the widest question: keep only
	// this row's own markers (masked slots carry -1e4).
	const std::vector<float> row_scores(scores_b.begin(), scores_b.begin() + (long)row.c.markers.size());
	DecideAnswer a;
	a.id = q->id;
	a.kind = q->kind;
	a.model = entry.id;
	// Calibration (laya): logits / T, T by (type, option count) bucket,
	// falling back to the per-type temperature. julia-1 profile: the checkpoint's own (1 for Julia-1).
	const int qt = q->kind == "noul" ? 2 : (q->kind == "score" ? 1 : 0);
	double temp = entry.temperature[qt];
	if (st.laya) {
		auto bucket = st.laya_cfg->temperature_by_options.find(LayaTempBucket(qt, row_scores.size()));
		temp = bucket != st.laya_cfg->temperature_by_options.end() ? bucket->second : st.laya_cfg->temperature[qt];
		if (!(temp > 0.0)) {
			temp = 1.0;
		}
	}
	double mx = -1e30;
	for (auto s : row_scores) {
		mx = std::max(mx, (double)s / temp);
	}
	double tot = 0.0;
	std::vector<double> probs;
	for (auto s : row_scores) {
		probs.push_back(std::exp((double)s / temp - mx));
		tot += probs.back();
	}
	if (q->kind == "noul") {
		a.probability = probs.size() > 1 ? probs[st.julia2 ? 0 : 1] / tot : 0.0; // julia-2 reads yes first, the others no first
	} else {
		size_t best = 0;
		double expected = 0.0;
		for (size_t i = 0; i < probs.size(); i++) {
			if (probs[i] > probs[best]) {
				best = i;
			}
			a.distribution.emplace_back(q->options[i], probs[i] / tot);
			expected += (double)i * probs[i] / tot;
		}
		a.probability = probs[best] / tot;
		if (q->kind == "score") {
			// Expected level index over the rubric; the argmax level is not exposed as a choice.
			a.expected = expected;
		} else {
			a.choice = q->options[best];
		}
	}
	return a;
}

} // namespace

int64_t DecidePaddedLength(int64_t len, int64_t max_length, bool fine) {
	int64_t step = len <= 512 ? 32 : len <= 1024 ? 64 : len <= 2048 ? 128 : 256;
	if (fine) {
		step /= 4;
	}
	const int64_t bucket = (len + step - 1) / step * step;
	return std::max<int64_t>(len, std::min(bucket, max_length));
}

DecideShapePolicy DecideShapePolicyFor(const string &backend) {
	DecideShapePolicy p;
	if (backend == "mlx") {
		p.bucket_lengths = false;
		p.round_markers = false;
		return p;
	}
	// The CPU compiles a shape in ~7 ms, so 32-token steps cost more in padding than they save in compiles: on the 200-ticket evaluation
	// the Laya models ran ~20% slower than with 8-token steps (or exact lengths, which measured the same). A GPU compile costs more.
	p.fine_lengths = backend.empty();
	p.pow2_rows = !backend.empty();
	return p;
}

int64_t DecideBatchRows(const DecideShapePolicy &shapes, int64_t rows) {
	if (!shapes.pow2_rows) {
		return rows;
	}
	int64_t p = 1;
	while (p < rows) {
		p *= 2;
	}
	return p;
}

static int64_t RunLength(const DecideShapePolicy &shapes, int64_t len, int64_t max_length) {
	return shapes.bucket_lengths ? DecidePaddedLength(len, max_length, shapes.fine_lengths) : len;
}

size_t DecideBatchEnd(const vector<int64_t> &lengths, size_t begin, const DecideShapePolicy &shapes, int64_t max_length,
                      int64_t batch_tokens) {
	size_t end = begin + 1;
	while (end < lengths.size() &&
	       DecideBatchRows(shapes, (int64_t)(end - begin + 1)) * RunLength(shapes, lengths[end], max_length) <= batch_tokens) {
		end++;
	}
	return end;
}

vector<DecideAnswer> DecideLocalScore(ClientContext &context, const DecideModelEntry &entry,
                                           const string &state, const vector<DecideQuestion> &questions,
                                           const char *function_name) {
	const string function = function_name;
	if (questions.empty()) {
		throw InvalidInputException(DecideMsg(function, "no questions were given to the local model",
		                                      "pass at least one question"));
	}
	const auto st = ResolveLocalSettings(context, entry, function);
	const auto rows = CollateQuestions(st, state, questions, function);
	vector<const LocalRow *> ptrs;
	int64_t T = 0;
	int64_t input_tokens = 0;
	for (auto &r : rows) {
		ptrs.push_back(&r);
		T = std::max<int64_t>(T, r.c.ids.size());
		input_tokens += static_cast<int64_t>(r.c.ids.size());
	}
	auto session = DecideLocalSession::Open(context, entry, function.c_str());
	// padded to a bucket: a table of texts of every length compiles a few dozen graphs, not one per length (MLX: exact)
	const auto shapes = DecideShapePolicyFor(session->PluginBackend());
	const auto batch = BuildLocalBatch(st, ptrs, RunLength(shapes, T, st.max_length), DecideBatchRows(shapes, (int64_t)ptrs.size()),
	                                   shapes.round_markers);
	const auto started = std::chrono::steady_clock::now();
	auto scores = session->Score(batch, function.c_str());
	const double elapsed_ms =
	    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
	{
		DecideEvalStats stats;
		stats.model_id = entry.id;
		stats.provider = entry.provider;
		stats.device = DecideNormalizeDeviceName(session->PluginBackend());
		stats.batches = 1;
		stats.questions_total = static_cast<int64_t>(questions.size());
		stats.inference_ms = elapsed_ms;
		stats.input_tokens = input_tokens;
		stats.input_tokens_estimated = false;
		stats.output_tokens = 0;
		stats.cost_usd = 0.0;
		stats.has_cost = true;
		DecideRecordEvalStats(context, stats);
	}
	vector<DecideAnswer> out;
	for (size_t b = 0; b < rows.size(); b++) {
		out.push_back(BuildLocalAnswer(st, entry, rows[b], scores[b]));
	}
	return out;
}

void DecideLocalScoreMany(ClientContext &context, const DecideModelEntry &entry,
                          const vector<DecideLocalRequest> &requests, int64_t batch_tokens, const char *function_name,
                          vector<vector<DecideAnswer>> &answers, vector<std::exception_ptr> &errors) {
	const string function = function_name;
	answers.assign(requests.size(), {});
	errors.assign(requests.size(), nullptr);
	if (requests.empty()) {
		return;
	}
	LocalSettings st;
	try {
		st = ResolveLocalSettings(context, entry, function);
	} catch (...) {
		errors[0] = std::current_exception();
		return;
	}
	// Collate every request first, in input order: the first request that cannot be collated decides the error
	// exactly as when requests ran one after another, and requests behind it are not started.
	vector<vector<LocalRow>> collated(requests.size());
	size_t limit = requests.size();
	for (size_t r = 0; r < requests.size(); r++) {
		try {
			collated[r] = CollateQuestions(st, *requests[r].state, *requests[r].questions, function);
		} catch (const InterruptException &) {
			throw; // not a failure of this request: nothing collated so far needs to be scored
		} catch (...) {
			errors[r] = std::current_exception();
			limit = r;
			break;
		}
	}
	struct Slot {
		size_t request;
		size_t question;
		int64_t len;
	};
	vector<Slot> slots;
	for (size_t r = 0; r < limit; r++) {
		for (size_t q = 0; q < collated[r].size(); q++) {
			slots.push_back({r, q, (int64_t)collated[r][q].c.ids.size()});
		}
	}
	vector<vector<vector<float>>> scores(requests.size());
	for (size_t r = 0; r < limit; r++) {
		scores[r].resize(collated[r].size());
	}
	if (!slots.empty()) {
		shared_ptr<DecideLocalSession> session;
		try {
			session = DecideLocalSession::Open(context, entry, function.c_str());
		} catch (...) {
			errors[slots.front().request] = std::current_exception();
			return;
		}
		// Short rows share a batch with short rows: sort by length (stable, so equal lengths keep input order), then
		// cut a new batch whenever one more row would make the batch, padded as it runs, exceed the token budget.
		// One row always fits, however long it is.
		std::stable_sort(slots.begin(), slots.end(), [](const Slot &a, const Slot &b) { return a.len < b.len; });
		const auto shapes = DecideShapePolicyFor(session->PluginBackend());
		vector<int64_t> lengths;
		for (const auto &slot : slots) {
			lengths.push_back(slot.len);
		}
		size_t begin = 0;
		while (begin < slots.size()) {
			const size_t end = DecideBatchEnd(lengths, begin, shapes, st.max_length, batch_tokens);
			const int64_t T = RunLength(shapes, lengths[end - 1], st.max_length);
			vector<const LocalRow *> ptrs;
			int64_t batch_input_tokens = 0;
			size_t first_request = slots[begin].request;
			for (size_t i = begin; i < end; i++) {
				ptrs.push_back(&collated[slots[i].request][slots[i].question]);
				batch_input_tokens += slots[i].len;
				first_request = std::min(first_request, slots[i].request);
			}
			if (DecideInterrupted(context)) { // a chunk of long texts is many runs: Ctrl-C stops between them
				throw InterruptException();
			}
			try {
				const auto started = std::chrono::steady_clock::now();
				auto batch_scores = session->Score(BuildLocalBatch(st, ptrs, T, DecideBatchRows(shapes, (int64_t)ptrs.size()), shapes.round_markers),
				                                  function.c_str());
				const double elapsed_ms =
				    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
				{
					DecideEvalStats stats;
					stats.model_id = entry.id;
					stats.provider = entry.provider;
					stats.device = DecideNormalizeDeviceName(session->PluginBackend());
					stats.batches = 1;
					stats.questions_total = static_cast<int64_t>(end - begin);
					stats.inference_ms = elapsed_ms;
					stats.input_tokens = batch_input_tokens;
					stats.input_tokens_estimated = false;
					stats.output_tokens = 0;
					stats.cost_usd = 0.0;
					stats.has_cost = true;
					DecideRecordEvalStats(context, stats);
				}
				for (size_t i = begin; i < end; i++) {
					scores[slots[i].request][slots[i].question] = std::move(batch_scores[i - begin]);
				}
			} catch (...) {
				// A failed run belongs to the earliest request in it; every later error is moot.
				errors[first_request] = std::current_exception();
				return;
			}
			begin = end;
		}
	}
	for (size_t r = 0; r < limit; r++) {
		for (size_t q = 0; q < collated[r].size(); q++) {
			answers[r].push_back(BuildLocalAnswer(st, entry, collated[r][q], scores[r][q]));
		}
	}
}

static shared_ptr<DecideTokenizer> TokenizerFor(ClientContext &context, const string &tokenizer_path, const string &id,
                                                const string &function) {
	if (tokenizer_path.empty()) {
		throw InvalidInputException(DecideMsg(
		    function, "local model '" + id + "' has no tokenizer path",
		    "register it with the tokenizer.json as the 4th argument of decide_register_model"));
	}
	auto cache = LocalCache(context);
	std::lock_guard<std::mutex> guard(cache->lock);
	auto it = cache->tokenizers.find(tokenizer_path);
	if (it != cache->tokenizers.end()) {
		return it->second;
	}
	auto tok = make_shared_ptr<DecideTokenizer>();
	tok->SetFunction(function);
	// Read through DuckDB's filesystem (F4): same access gate as read_csv.
	tok->Parse(DecideReadLocalFile(context, tokenizer_path, "tokenizer"), tokenizer_path);
	cache->tokenizers[tokenizer_path] = tok;
	return tok;
}

shared_ptr<DecideTokenizer> DecideEnsureTokenizer(ClientContext &context, const string &path, const string &function) {
	return TokenizerFor(context, path, path, function);
}

void DecideEnsureLayaConfig(ClientContext &context, const string &path, const string &function) {
	LoadLayaConfig(context, path, function);
}

int64_t DecideLocalTokenCount(ClientContext &context, const DecideModelEntry &entry, const string &text,
                              const string &function) {
	const auto tok = TokenizerFor(context, entry.tokenizer_path, entry.id, function);
	return (int64_t)DecideEncodeState(*tok, text, [&context]() { return DecideInterrupted(context); }).size();
}

//--- __anofox_decide_local_sessions(): which engine answered -------------------------------------------------

namespace {

struct LocalSessionsState : public GlobalTableFunctionState {
	vector<std::tuple<string, string, int64_t, int64_t>> rows; // model (graph or weights key), engine, forward passes, compiled graphs
	idx_t offset = 0;
};

unique_ptr<FunctionData> LocalSessionsBind(ClientContext &, TableFunctionBindInput &, vector<LogicalType> &types,
                                           duckdb_compat::BindNames &names) {
	duckdb_compat::AssignBindNames(names, {"model", "engine", "runs", "compiles"});
	types = {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::BIGINT, LogicalType::BIGINT};
	return make_uniq<TableFunctionData>();
}

unique_ptr<GlobalTableFunctionState> LocalSessionsInit(ClientContext &context, TableFunctionInitInput &) {
	auto state = make_uniq<LocalSessionsState>();
	for (auto &kv : LocalCache(context)->sessions.Entries()) {
		state->rows.emplace_back(kv.second->GraphPath(), kv.second->Engine(), kv.second->Runs(), kv.second->Compiles());
	}
	return std::move(state);
}

void LocalSessionsScan(ClientContext &, TableFunctionInput &data, DataChunk &output) {
	auto &state = data.global_state->Cast<LocalSessionsState>();
	idx_t n = 0;
	while (state.offset < state.rows.size() && n < STANDARD_VECTOR_SIZE) {
		auto &row = state.rows[state.offset++];
		output.SetValue(0, n, Value(std::get<0>(row)));
		output.SetValue(1, n, Value(std::get<1>(row)));
		output.SetValue(2, n, Value::BIGINT(std::get<2>(row)));
		output.SetValue(3, n, Value::BIGINT(std::get<3>(row)));
		n++;
	}
	output.SetCardinality(n);
}

} // namespace

void RegisterDecideLocalDiagnostics(ExtensionLoader &loader) {
	// A development diagnostic for the move to ggml (docs/GGML_DECIDE.md), not part of the documented surface.
	TableFunction func("__anofox_decide_local_sessions", {}, LocalSessionsScan, LocalSessionsBind, LocalSessionsInit);
	loader.RegisterFunction(func);
}

} // namespace anofox
} // namespace duckdb
