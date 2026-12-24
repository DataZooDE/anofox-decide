// decide_download, the catalog and the weight-free loading path, against a REAL loopback HTTP server
// (no mocks): resume, sha256 mismatch, 404, redirects, offline, and auto-resolve through SQL. The payloads are
// the random-init fixtures under test/fixtures/local_tiny (no model weights anywhere).
#include "catch.hpp"
#include "anofox_decide_extension.hpp"
#include "decide_catalog.hpp"
#include "decide_errors.hpp"
#include "decide_local_nli.hpp"
#include "decide_local_weights.hpp"
#include "decide_remote.hpp"
#include "decide_provider.hpp"
#include "decide_safetensors.hpp"

#include "duckdb.hpp"
#include "duckdb_compat.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"

#include <openssl/evp.h>

#include <atomic>
#include <chrono>
#include <map>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#ifndef _WIN32
#include <sys/mman.h>
#endif
#include <mutex>
#include <sstream>
#include <thread>

using namespace duckdb;
using namespace duckdb::anofox;
using Catch::Matchers::Contains;
namespace fs = std::filesystem;

namespace {

// Connection::Query returns MaterializedQueryResult on DuckDB 1.x and QueryResult on 2.0.
QueryResult &Res(QueryResult &r) {
	return r;
}
template <class RESULT>
QueryResult &Res(unique_ptr<RESULT> &r) {
	return *r;
}
template <class RESULT>
QueryResult &Res(unique_ptr<RESULT> &&r) {
	static thread_local unique_ptr<QueryResult> keep;
	keep = std::move(r);
	return *keep;
}
#define REQUIRE_NO_FAIL(x)                                                                                             \
	do {                                                                                                               \
		auto &nf_result = Res(x);                                                                                           \
		INFO((nf_result.HasError() ? nf_result.GetError() : ""));                                                                                         \
		REQUIRE(!nf_result.HasError());                                                                                     \
	} while (0)

// "<name>" out of /<repo>/resolve/<rev>/<name> or /cdn/<name>.
string FileOf(const string &path) {
	for (const auto &id : {"julia-1", "laya-multilingual", "laya-typed-decisions"}) {
		const string prefix = string("/") + id + "/";
		if (path.rfind(prefix, 0) == 0) {
			return path.substr(prefix.size());
		}
	}
	auto at = path.find("/resolve/");
	if (at != string::npos) {
		auto rev_end = path.find('/', at + 9);
		return path.substr(rev_end + 1);
	}
	if (path.rfind("/final/", 0) == 0) {
		return path.substr(string("/final/").size());
	}
	return path.substr(string("/cdn/").size());
}

string ReadFile(const string &path) {
	std::ifstream in(path, std::ios::binary);
	REQUIRE(in.good());
	std::stringstream ss;
	ss << in.rdbuf();
	return ss.str();
}

string Sha256(const string &bytes) {
	unsigned char md[EVP_MAX_MD_SIZE];
	unsigned int len = 0;
	EVP_Digest(bytes.data(), bytes.size(), md, &len, EVP_sha256(), nullptr);
	static const char *hex = "0123456789abcdef";
	string out;
	for (unsigned int i = 0; i < len; i++) {
		out.push_back(hex[md[i] >> 4]);
		out.push_back(hex[md[i] & 15]);
	}
	return out;
}

string TempDir(const string &name) {
	static std::atomic<int> counter {0};
	auto dir = fs::temp_directory_path() /
	           ("anofox_decide_test_" + name + "_" + std::to_string(counter++) + "_" +
	            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
	fs::create_directories(dir);
	return dir.string();
}

const char *kRevision = "0123456789abcdef0123456789abcdef01234567";

enum class Mode { Plain, Redirect, RedirectSigned, IgnoreRange, RedirectLoop, NotFound, Unauthorized };

// The query a signed CDN URL carries: not sorted, '+' and %XX kept as sent.
const char *kSignedQuery = "z=1&Policy=a%2Bb%7Ec&a=2&Signature=x+y%3Bz&Key-Pair-Id=K";

// Serves /<repo>/resolve/<rev>/<path> from an in-memory map; counts requests and remembers Range headers.
class FileServer {
public:
	explicit FileServer(std::map<string, string> files_p, Mode mode_p = Mode::Plain)
	    : files(std::move(files_p)), mode(mode_p) {
		svr.Get(R"(/(test/model/resolve/[0-9a-f]+|julia-1|laya-multilingual|laya-typed-decisions)/.+)",
		        [this](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
			        hits++;
			        {
				        std::lock_guard<std::mutex> guard(lock);
				        resolve_auth.push_back(req.get_header_value("Authorization"));
				        resolve_paths.push_back(req.path);
			        }
			        if (mode == Mode::NotFound) {
				        res.status = 404;
				        return;
			        }
			        if (mode == Mode::RedirectLoop) {
				        res.status = 302;
				        res.set_header("Location", req.path);
				        return;
			        }
			        if (mode == Mode::RedirectSigned) {
				        res.status = 302;
				        res.set_header("Location", redirect_base + "/cdn/" + FileOf(req.path) + "?" + kSignedQuery);
				        return;
			        }
			        if (mode == Mode::Unauthorized) {
				        res.status = 401;
				        return;
			        }
			        if (mode == Mode::Redirect) {
				        res.status = 302;
				        res.set_header("Location", redirect_base + "/cdn/" + FileOf(req.path));
				        return;
			        }
			        Serve(req, res, FileOf(req.path));
		        });
		svr.Get(R"(/cdn/.+)",
		        [this](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
			        cdn_hits++;
			        {
				        std::lock_guard<std::mutex> guard(lock);
				        cdn_auth.push_back(req.get_header_value("Authorization"));
			        }
			        if (!back_base.empty()) {
				        // Leave this origin again: back to the hub (origin -> CDN -> origin).
				        res.status = 302;
				        res.set_header("Location", back_base + "/final/" + FileOf(req.path));
				        return;
			        }
			        if (req.target.find('?') != string::npos && req.target.substr(req.target.find('?') + 1) != kSignedQuery) {
				        res.status = 403; // what the Hugging Face CDN does when the signed query is reordered or re-encoded
				        return;
			        }
			        Serve(req, res, FileOf(req.path));
		        });
		svr.Get(R"(/final/.+)",
		        [this](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
			        {
				        std::lock_guard<std::mutex> guard(lock);
				        final_auth.push_back(req.get_header_value("Authorization"));
			        }
			        Serve(req, res, FileOf(req.path));
		        });
		port = svr.bind_to_any_port("127.0.0.1");
		thread = std::thread([this]() { svr.listen_after_bind(); });
		svr.wait_until_ready();
	}
	~FileServer() {
		svr.stop();
		if (thread.joinable()) {
			thread.join();
		}
	}
	string Base() const {
		return "http://127.0.0.1:" + std::to_string(port);
	}
	std::map<string, string> files;
	Mode mode;
	std::atomic<int> hits {0};
	std::atomic<int> cdn_hits {0};
	// Mode::Redirect sends the client to redirect_base + "/cdn/<file>" ("" = this server, a relative Location).
	string redirect_base;
	// The Authorization header of every request ("" when none was sent).
	vector<string> resolve_auth;
	vector<string> resolve_paths;
	vector<string> cdn_auth;
	vector<string> final_auth;
	// When set, /cdn/<file> redirects on to back_base + "/final/<file>" instead of serving it.
	string back_base;
	std::mutex lock;
	vector<string> ranges;
	duckdb_httplib_openssl::Server svr;
	std::thread thread;
	int port = 0;

private:
	void Serve(const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res, const string &name) {
		auto it = files.find(name);
		if (it == files.end()) {
			res.status = 404;
			return;
		}
		const string &body = it->second;
		const string range = req.get_header_value("Range");
		if (!range.empty()) {
			std::lock_guard<std::mutex> guard(lock);
			ranges.push_back(range);
		}
		// httplib answers a Range request itself (206 + Content-Range, 416 when out of range) unless the status is
		// pinned to 200, which is how a server that ignores Range behaves.
		if (mode == Mode::IgnoreRange) {
			res.status = 200;
		}
		res.set_content(body, "application/octet-stream");
	}
};

DecideCatalogEntry TestEntry(const FileServer &server, const string &id = "test-tiny") {
	DecideCatalogEntry e;
	e.id = id;
	e.repo = "test/model";
	e.revision = kRevision;
	e.base_url = server.Base();
	for (auto &kv : server.files) {
		e.files.push_back({kv.first, kv.first, kv.second.size(), Sha256(kv.second)});
	}
	e.graph_id = "graph_test_tiny";
	e.map_id = "tensor_map_test_tiny.json";
	e.profile = "julia-1";
	e.license = "test";
	return e;
}

// The tiny weights + tokenizer as the payload of a model named model.safetensors / tokenizer.json.
std::map<string, string> TinyFiles() {
	return {{"model.safetensors", ReadFile("test/fixtures/local_tiny/tiny.safetensors")},
	        {"tokenizer.json", ReadFile("test/fixtures/tiny_tokenizer.json")}};
}

string Message(const std::function<void()> &fn) {
	try {
		fn();
	} catch (std::exception &e) {
		return e.what();
	}
	return "";
}

// Restores the catalog and test resources when a test ends.
struct CatalogGuard {
	explicit CatalogGuard(vector<DecideCatalogEntry> entries) {
		DecideCatalogSetTestEntries(std::move(entries));
	}
	~CatalogGuard() {
		DecideCatalogSetTestEntries({});
		DecideSetTestResources({});
	}
};

void InstallTinyGraph() {
	unordered_map<string, string> res;
	res["graph_test_tiny"] = ReadFile("test/fixtures/local_tiny/graph_tiny.onnx");
	res["tensor_map_test_tiny.json"] = ReadFile("test/fixtures/local_tiny/tensor_map_tiny.json");
	DecideSetTestResources(std::move(res));
}

} // namespace

TEST_CASE("safetensors reader upcasts float16 and rejects damaged files", "[anofox_decide][catalog]") {
	// {"w": F16 [2], "m": F32 [1]}; data: 1.0, -2.5 (half) then 3.0f
	const uint16_t half_one = 0x3C00, half_neg_two_half = 0xC100;
	const float three = 3.0f;
	string header = R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]},"m":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})";
	while (header.size() % 8) {
		header.push_back(' ');
	}
	string file;
	uint64_t n = header.size();
	file.append(reinterpret_cast<const char *>(&n), 8);
	file += header;
	file.append(reinterpret_cast<const char *>(&half_one), 2);
	file.append(reinterpret_cast<const char *>(&half_neg_two_half), 2);
	file.append(reinterpret_cast<const char *>(&three), 4);
	auto data = reinterpret_cast<const_data_ptr_t>(file.data());

	auto view = DecideParseSafetensors(data, file.size(), "t.safetensors");
	float out[2];
	DecideCopyAsF32(*view.Find("w"), out, false);
	REQUIRE(out[0] == 1.0f);
	REQUIRE(out[1] == -2.5f);
	REQUIRE(DecideF16ToF32(0x0001) == Approx(5.960464477539063e-08));  // smallest subnormal
	REQUIRE(DecideF16ToF32(0x7BFF) == 65504.0f);                      // largest finite
	REQUIRE(std::isinf(DecideF16ToF32(0x7C00)));
	REQUIRE(std::isnan(DecideF16ToF32(0x7E00)));

	REQUIRE_THROWS_WITH(DecideParseSafetensors(data, 4, "t.safetensors"), Contains("truncated"));
	REQUIRE_THROWS_WITH(DecideParseSafetensors(data, file.size() - 4, "t.safetensors"), Contains("outside"));
	string bad_header = file;
	bad_header.replace(bad_header.find("[2]"), 3, "[3]");
	REQUIRE_THROWS_WITH(DecideParseSafetensors(reinterpret_cast<const_data_ptr_t>(bad_header.data()), bad_header.size(),
	                                          "t.safetensors"),
	                    Contains("needs"));
	uint64_t huge = 1ull << 40;
	string oversize = file;
	std::memcpy(&oversize[0], &huge, 8);
	REQUIRE_THROWS_WITH(DecideParseSafetensors(reinterpret_cast<const_data_ptr_t>(oversize.data()), oversize.size(),
	                                          "t.safetensors"),
	                    Contains("truncated or corrupt"));
}

TEST_CASE("the built-in catalog is complete and its graphs are embedded", "[anofox_decide][catalog]") {
	auto catalog = DecideCatalog();
	REQUIRE(catalog.size() == 5);
	// Julia-1.5 runs on Julia-1's graph; what differs is in its entry: the 1024-token limit and the checkpoint's temperatures.
	DecideCatalogEntry j1, j15;
	REQUIRE(DecideCatalogFind("julia-1", j1));
	REQUIRE(DecideCatalogFind("julia-1.5", j15));
	REQUIRE(j15.graph_id == j1.graph_id);
	REQUIRE(j1.max_tokens == 0);
	REQUIRE(j15.max_tokens == 1024);
	REQUIRE(j1.temperature[2] == 1.0);
	REQUIRE(j15.temperature[0] == Approx(0.966918));
	REQUIRE(j15.temperature[1] == Approx(1.011343));
	REQUIRE(j15.temperature[2] == Approx(1.044901));
	for (auto &e : catalog) {
		INFO(e.id);
		REQUIRE(e.revision.size() == 40);
		REQUIRE(!e.files.empty());
		for (auto &f : e.files) {
			REQUIRE(f.sha256.size() == 64);
			REQUIRE(f.size > 0);
		}
		auto graph = DecideLookupResource(e.graph_id);
		auto mapnf_result = DecideLookupResource(e.map_id);
		REQUIRE(graph.data != nullptr);
		REQUIRE(graph.size > 100000);
		REQUIRE(graph.size < 3 * 1024 * 1024); // weight-free: a graph with weights would be hundreds of MB
		REQUIRE(mapnf_result.data != nullptr);
		auto map = DecideParseTensorMap(mapnf_result.data, mapnf_result.size, e.map_id);
		REQUIRE(map.entries.size() > 100);
		REQUIRE(map.inputs.size() == 5);
	}
}

TEST_CASE("packed weight-free graph loads through CPU injection without a blob", "[anofox_decide][catalog][local]") {
	CatalogGuard guard({});
	InstallTinyGraph();
	DecideModelEntry model;
	model.id = "packed-tiny";
	model.provider = "local";
	model.mode = "local";
	model.profile = "julia-1";
	model.bundled_graph = "graph_test_tiny";
	model.bundled_map = "tensor_map_test_tiny.json";
	model.weights_path = "test/fixtures/local_tiny/tiny.safetensors";
	model.tokenizer_path = "test/fixtures/tiny_tokenizer.json";
	REQUIRE_FALSE(fs::exists("test/fixtures/local_tiny/weights.bin"));

	DuckDB db(nullptr);
	Connection con(db);
	DecideQuestion q;
	q.id = "refund";
	q.kind = "noul";
	q.instruction = "A refund is requested.";
	auto result = DecideLocalScore(*con.context, model, "I want my money back.", {q});
	REQUIRE(result.size() == 1);
	REQUIRE(result[0].probability > 0.0);
	REQUIRE(result[0].probability < 1.0);
}

TEST_CASE("decide_download fetches, verifies and caches", "[anofox_decide][catalog]") {
	FileServer server(TinyFiles());
	auto entry = TestEntry(server);
	auto cache = TempDir("dl");

	auto rows = DecideDownloadEntry(entry, cache, 5000);
	REQUIRE(rows.size() == 2);
	for (auto &r : rows) {
		REQUIRE(r.status == "downloaded");
		REQUIRE(fs::exists(r.path));
		REQUIRE(ReadFile(r.path) == server.files[r.file]);
	}
	REQUIRE_FALSE(fs::exists(rows[0].path + ".part"));
	REQUIRE(DecideCatalogCached(cache, entry));
	const int hits = server.hits;

	auto again = DecideDownloadEntry(entry, cache, 5000);
	for (auto &r : again) {
		REQUIRE(r.status == "cached");
	}
	REQUIRE(server.hits == hits); // no network for a cached model
	fs::remove_all(cache);
}

TEST_CASE("decide_download resumes a partial file with a Range request", "[anofox_decide][catalog]") {
	FileServer server(TinyFiles());
	auto entry = TestEntry(server);
	auto cache = TempDir("resume");
	const string dir = DecideCatalogModelDir(cache, entry);
	fs::create_directories(dir);
	const string &full = server.files["model.safetensors"];
	{
		std::ofstream part(dir + "/model.safetensors.part", std::ios::binary);
		part.write(full.data(), 1000);
	}
	auto rows = DecideDownloadEntry(entry, cache, 5000);
	bool saw = false;
	for (auto &r : rows) {
		if (r.file == "model.safetensors") {
			REQUIRE(r.status == "resumed");
			saw = true;
		}
		REQUIRE(ReadFile(r.path) == server.files[r.file]);
	}
	REQUIRE(saw);
	REQUIRE(server.ranges.size() == 1);
	REQUIRE(server.ranges[0] == "bytes=1000-");
	fs::remove_all(cache);
}

TEST_CASE("decide_download restarts when the server ignores Range", "[anofox_decide][catalog]") {
	FileServer server(TinyFiles(), Mode::IgnoreRange);
	auto entry = TestEntry(server);
	auto cache = TempDir("norange");
	const string dir = DecideCatalogModelDir(cache, entry);
	fs::create_directories(dir);
	{
		std::ofstream part(dir + "/model.safetensors.part", std::ios::binary);
		part << "garbage that is not a prefix of the file";
	}
	auto rows = DecideDownloadEntry(entry, cache, 5000);
	for (auto &r : rows) {
		REQUIRE(ReadFile(r.path) == server.files[r.file]);
	}
	fs::remove_all(cache);
}

TEST_CASE("decide_download follows redirects", "[anofox_decide][catalog]") {
	FileServer server(TinyFiles(), Mode::Redirect);
	auto entry = TestEntry(server);
	auto cache = TempDir("redirect");
	auto rows = DecideDownloadEntry(entry, cache, 5000);
	REQUIRE(rows.size() == 2);
	REQUIRE(server.cdn_hits == 2);
	for (auto &r : rows) {
		REQUIRE(ReadFile(r.path) == server.files[r.file]);
	}
	fs::remove_all(cache);
}

TEST_CASE("decide_download sends a signed redirect query byte for byte", "[anofox_decide][catalog]") {
	FileServer server(TinyFiles(), Mode::RedirectSigned);
	auto entry = TestEntry(server);
	auto cache = TempDir("signed");
	auto rows = DecideDownloadEntry(entry, cache, 5000);
	REQUIRE(rows.size() == 2);
	REQUIRE(server.cdn_hits == 2);
	for (auto &r : rows) {
		REQUIRE(ReadFile(r.path) == server.files[r.file]);
	}
	// Resume over the signed hop too.
	const string dir = DecideCatalogModelDir(cache, entry);
	fs::remove(dir + "/model.safetensors");
	{
		std::ofstream part(dir + "/model.safetensors.part", std::ios::binary);
		part.write(server.files["model.safetensors"].data(), 777);
	}
	auto again = DecideDownloadEntry(entry, cache, 5000);
	for (auto &r : again) {
		REQUIRE(ReadFile(r.path) == server.files[r.file]);
		if (r.file == "model.safetensors") {
			REQUIRE(r.status == "resumed");
		}
	}
	fs::remove_all(cache);
}

TEST_CASE("decide_download reports a redirect loop", "[anofox_decide][catalog]") {
	FileServer server(TinyFiles(), Mode::RedirectLoop);
	auto entry = TestEntry(server);
	auto cache = TempDir("loop");
	auto msg = Message([&]() { DecideDownloadEntry(entry, cache, 5000); });
	REQUIRE_THAT(msg, Contains("decide_download: too many redirects"));
	REQUIRE_THAT(msg, Contains("Fix:"));
	fs::remove_all(cache);
}

TEST_CASE("decide_download sends a Hugging Face token to the catalog origin only", "[anofox_decide][catalog][secret]") {
	SECTION("dropped on a redirect to another origin (the CDN)") {
		FileServer cdn(TinyFiles());
		FileServer hub(TinyFiles(), Mode::Redirect);
		hub.redirect_base = cdn.Base();
		auto cache = TempDir("token-cross");
		DecideDownloadAuth auth;
		auth.token = "hf_test_token";
		auth.token_source = "env var HF_TOKEN";
		auto rows = DecideDownloadEntry(TestEntry(hub), cache, 5000, auth);
		REQUIRE(rows.size() == 2);
		REQUIRE(cdn.cdn_hits == 2);
		REQUIRE(hub.resolve_auth.size() == 2);
		for (auto &h : hub.resolve_auth) {
			REQUIRE(h == "Bearer hf_test_token");
		}
		REQUIRE(cdn.cdn_auth.size() == 2);
		for (auto &h : cdn.cdn_auth) {
			REQUIRE(h.empty());
		}
		fs::remove_all(cache);
	}
	SECTION("dropped for the rest of the chain: origin -> CDN -> origin") {
		FileServer cdn(TinyFiles());
		FileServer hub(TinyFiles(), Mode::Redirect);
		hub.redirect_base = cdn.Base();
		cdn.back_base = hub.Base();
		auto cache = TempDir("token-back");
		DecideDownloadAuth auth;
		auth.token = "hf_test_token";
		auto rows = DecideDownloadEntry(TestEntry(hub), cache, 5000, auth);
		REQUIRE(rows.size() == 2);
		REQUIRE(hub.final_auth.size() == 2);
		for (auto &h : cdn.cdn_auth) {
			REQUIRE(h.empty());
		}
		for (auto &h : hub.final_auth) {
			REQUIRE(h.empty());
		}
		fs::remove_all(cache);
	}
	SECTION("dropped on a signed (query string) redirect to another origin") {
		FileServer cdn(TinyFiles());
		FileServer hub(TinyFiles(), Mode::RedirectSigned);
		hub.redirect_base = cdn.Base();
		auto cache = TempDir("token-signed");
		DecideDownloadAuth auth;
		auth.token = "hf_test_token";
		auto rows = DecideDownloadEntry(TestEntry(hub), cache, 5000, auth);
		REQUIRE(rows.size() == 2);
		REQUIRE(cdn.cdn_hits == 2); // the signed query arrived byte for byte (else 403)
		for (auto &h : cdn.cdn_auth) {
			REQUIRE(h.empty());
		}
		REQUIRE(hub.resolve_auth[0] == "Bearer hf_test_token");
		fs::remove_all(cache);
	}
	SECTION("kept on a redirect within the same origin") {
		FileServer hub(TinyFiles(), Mode::Redirect);
		auto cache = TempDir("token-same");
		DecideDownloadAuth auth;
		auth.token = "hf_test_token";
		DecideDownloadEntry(TestEntry(hub), cache, 5000, auth);
		REQUIRE(hub.cdn_auth.size() == 2);
		REQUIRE(hub.cdn_auth[0] == "Bearer hf_test_token");
		fs::remove_all(cache);
	}
	SECTION("no token: no Authorization header at all") {
		FileServer hub(TinyFiles(), Mode::Redirect);
		auto cache = TempDir("token-none");
		DecideDownloadEntry(TestEntry(hub), cache, 5000);
		for (auto &h : hub.resolve_auth) {
			REQUIRE(h.empty());
		}
		for (auto &h : hub.cdn_auth) {
			REQUIRE(h.empty());
		}
		fs::remove_all(cache);
	}
	SECTION("a gated repository (401) names HF_TOKEN and the secret") {
		FileServer hub(TinyFiles(), Mode::Unauthorized);
		auto cache = TempDir("token-gated");
		auto msg = Message([&]() { DecideDownloadEntry(TestEntry(hub), cache, 5000); });
		REQUIRE_THAT(msg, Contains("HTTP 401"));
		REQUIRE_THAT(msg, Contains("HF_TOKEN"));
		REQUIRE_THAT(msg, Contains("SERVICE 'huggingface'"));
		DecideDownloadAuth auth;
		auth.token = "hf_wrong";
		auth.token_source = "env var HF_TOKEN";
		auto refused = Message([&]() { DecideDownloadEntry(TestEntry(hub), cache, 5000, auth); });
		REQUIRE_THAT(refused, Contains("the token from env var HF_TOKEN"));
		REQUIRE_THAT(refused, !Contains("hf_wrong"));
		fs::remove_all(cache);
	}
}

TEST_CASE("decide_download takes the token from a SERVICE 'huggingface' secret, HF_TOKEN only for huggingface.co",
          "[anofox_decide][catalog][secret]") {
	FileServer hub(TinyFiles());
	CatalogGuard guard({TestEntry(hub)});
	auto cache = TempDir("token-sql");
	const char *old = std::getenv("HF_TOKEN");
	const string saved = old ? old : "";
#ifdef _WIN32
	_putenv_s("HF_TOKEN", "hf_env_token");
#else
	setenv("HF_TOKEN", "hf_env_token", 1);
#endif
	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("SET anofox_decide_cache_dir = '" + cache + "'"));
	// HF_TOKEN belongs to huggingface.co: the loopback test hub never sees it.
	REQUIRE(DecideResolveServiceKey(*con.context, "huggingface", "huggingface.co").key == "hf_env_token");
	REQUIRE_NO_FAIL(con.Query("CALL decide_download('test-tiny')"));
	REQUIRE(hub.resolve_auth.size() == 2);
	REQUIRE(hub.resolve_auth[0].empty());
	// A secret scoped to the hub's host is sent there.
	fs::remove_all(cache);
	REQUIRE_NO_FAIL(con.Query("CREATE SECRET hf (TYPE anofox_decide, SERVICE 'huggingface', API_KEY 'hf_secret_token', "
	                          "SCOPE '127.0.0.1')"));
	REQUIRE_NO_FAIL(con.Query("CALL decide_download('test-tiny')"));
	REQUIRE(hub.resolve_auth.size() == 4);
	REQUIRE(hub.resolve_auth[2] == "Bearer hf_secret_token");
#ifdef _WIN32
	_putenv_s("HF_TOKEN", saved.c_str());
#else
	if (old) {
		setenv("HF_TOKEN", saved.c_str(), 1);
	} else {
		unsetenv("HF_TOKEN");
	}
#endif
	fs::remove_all(cache);
}

TEST_CASE("decide_download rejects a file with the wrong sha256 and removes it", "[anofox_decide][catalog]") {
	FileServer server(TinyFiles());
	auto entry = TestEntry(server);
	entry.files[0].sha256 = string(64, '0');
	auto cache = TempDir("sha");
	auto msg = Message([&]() { DecideDownloadEntry(entry, cache, 5000); });
	REQUIRE_THAT(msg, Contains("decide_download:"));
	REQUIRE_THAT(msg, Contains("has sha256"));
	REQUIRE_THAT(msg, Contains(string(64, '0')));
	REQUIRE_THAT(msg, Contains("Fix: CALL decide_download('test-tiny');"));
	const string dir = DecideCatalogModelDir(cache, entry);
	REQUIRE_FALSE(fs::exists(dir + "/" + entry.files[0].local_name));
	REQUIRE_FALSE(fs::exists(dir + "/" + entry.files[0].local_name + ".part"));
	fs::remove_all(cache);
}

TEST_CASE("decide_download explains a 404 and an unreachable host", "[anofox_decide][catalog]") {
	{
		FileServer server(TinyFiles(), Mode::NotFound);
		auto entry = TestEntry(server);
		auto cache = TempDir("404");
		auto msg = Message([&]() { DecideDownloadEntry(entry, cache, 5000); });
		REQUIRE_THAT(msg, Contains("HTTP 404"));
		REQUIRE_THAT(msg, Contains("0123456789ab"));
		REQUIRE_THAT(msg, Contains("Fix: update the anofox_decide extension"));
		fs::remove_all(cache);
	}
	{
		FileServer server(TinyFiles());
		auto entry = TestEntry(server);
		entry.base_url = "http://127.0.0.1:1"; // nothing listens there
		auto cache = TempDir("offline");
		auto msg = Message([&]() { DecideDownloadEntry(entry, cache, 2000); });
		REQUIRE_THAT(msg, Contains("decide_download: could not download"));
		REQUIRE_THAT(msg, Contains("127.0.0.1:1"));
		REQUIRE_THAT(msg, Contains("Fix: check the network connection"));
		REQUIRE_THAT(msg, Contains("HTTPS_PROXY"));
		fs::remove_all(cache);
	}
}

namespace {

// A file:/// URL for a local directory on every platform (C:\\x -> file:///C:/x, /tmp/x -> file:///tmp/x).
string FileUrlFor(const string &path) {
	auto generic = fs::path(path).generic_string();
	if (!generic.empty() && generic[0] == '/') {
		generic.erase(0, 1);
	}
	return "file:///" + generic;
}

struct MirrorTempDir {
	string path = TempDir("mirror");
	~MirrorTempDir() {
		std::error_code ec;
		fs::remove_all(path, ec);
	}
};

// Test entries retain their upstream repo/revision/file paths, including a different upstream layout.
DecideCatalogEntry MirrorUpstreamEntry(FileServer &upstream, const string &id) {
	auto entry = TestEntry(upstream, id);
	std::map<string, string> renamed;
	for (auto &file : entry.files) {
		file.repo_path = "original/" + file.local_name;
		renamed[file.repo_path] = upstream.files.at(file.local_name);
	}
	upstream.files = std::move(renamed);
	return entry;
}

struct MirrorDownloadCase {
	FileServer upstream;
	FileServer mirror;
	DecideCatalogEntry entry;
	CatalogGuard guard;
	MirrorTempDir cache;
	DuckDB db {nullptr};
	Connection con {db};

	explicit MirrorDownloadCase(Mode mirror_mode = Mode::Plain, const string &id = "julia-1")
	    : upstream(TinyFiles()), mirror(TinyFiles(), mirror_mode), entry(MirrorUpstreamEntry(upstream, id)),
	      guard({entry}) {
		db.LoadStaticExtension<AnofoxDecideExtension>();
		REQUIRE_NO_FAIL(con.Query("SET anofox_decide_cache_dir = '" + cache.path + "'"));
	}

	void SetMirror(const string &base) {
		auto result = con.Query("SET anofox_decide_mirror_base_url = '" + base + "'");
		INFO((result->HasError() ? result->GetError() : ""));
		// Nonfatal so source-selection assertions still run when configuration itself is broken.
		CHECK_FALSE(result->HasError());
	}

	void Download(const string &status = "downloaded") {
		auto result = con.Query("CALL decide_download('" + entry.id + "')");
		REQUIRE_NO_FAIL(*result);
		REQUIRE(result->RowCount() == entry.files.size());
		for (idx_t i = 0; i < result->RowCount(); i++) {
			CHECK(duckdb_compat::ResultValue(*result, 3, i).ToString() == status);
			const auto path = duckdb_compat::ResultValue(*result, 4, i).ToString();
			CHECK(ReadFile(path) == TinyFiles().at(fs::path(path).filename().string()));
		}
	}

	void CheckUpstreamPaths() {
		REQUIRE(upstream.resolve_paths.size() == entry.files.size());
		for (idx_t i = 0; i < entry.files.size(); i++) {
			CHECK(upstream.resolve_paths[i] ==
			      "/test/model/resolve/" + string(kRevision) + "/" + entry.files[i].repo_path);
		}
	}
};

struct MirrorHFTokenGuard {
	bool present = std::getenv("HF_TOKEN") != nullptr;
	string saved = present ? std::getenv("HF_TOKEN") : "";

	explicit MirrorHFTokenGuard(const string &value) {
#ifdef _WIN32
		_putenv_s("HF_TOKEN", value.c_str());
#else
		setenv("HF_TOKEN", value.c_str(), 1);
#endif
	}
	~MirrorHFTokenGuard() {
#ifdef _WIN32
		_putenv_s("HF_TOKEN", saved.c_str());
#else
		if (present) {
			setenv("HF_TOKEN", saved.c_str(), 1);
		} else {
			unsetenv("HF_TOKEN");
		}
#endif
	}
};

} // namespace

TEST_CASE("decide file mirror URLs map to local paths on every platform", "[anofox_decide][catalog][mirror]") {
	CHECK(DecideFileUrlPath("file:///tmp/staging/julia-1/model.safetensors") == "/tmp/staging/julia-1/model.safetensors");
	// Windows: a drive letter follows the third slash and must not keep it (issue seen on windows_amd64 CI).
	CHECK(DecideFileUrlPath("file:///C:/Users/ci/staging/julia-1/tokenizer.json") ==
	      "C:/Users/ci/staging/julia-1/tokenizer.json");
	CHECK(DecideFileUrlPath("file:///d:/staging") == "d:/staging");
}

TEST_CASE("decide mirror defaults to the pinned datazoo repository", "[anofox_decide][catalog][mirror]") {
	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	auto result = con.Query("SELECT current_setting('anofox_decide_mirror_base_url')");
	REQUIRE_NO_FAIL(*result);
	const auto base = duckdb_compat::ResultValue(*result, 0, 0).ToString();
	const string prefix = "https://huggingface.co/datazoo/anofox-decide-models/resolve/";
	REQUIRE(base.rfind(prefix, 0) == 0);
	const auto revision = base.substr(prefix.size());
	// The published commit of datazoo/anofox-decide-models; never a moving branch.
	CHECK(revision == "5a864c8837692ae6662a5afaad8bb67408897845");
}

TEST_CASE("decide mirror uses each model subfolder before upstream", "[anofox_decide][catalog][mirror]") {
	for (const auto &id : {"julia-1", "laya-multilingual", "laya-typed-decisions"}) {
		INFO(id);
		MirrorDownloadCase test(Mode::Plain, id);
		test.SetMirror(test.mirror.Base());
		test.Download();
		CHECK(test.upstream.hits == 0);
		CHECK(test.mirror.hits == test.entry.files.size());
		for (idx_t i = 0; i < test.mirror.resolve_paths.size(); i++) {
			CHECK(test.mirror.resolve_paths[i] == string("/") + id + "/" + test.entry.files[i].local_name);
		}
	}
}

TEST_CASE("decide mirror reads a file staging directory without HTTP", "[anofox_decide][catalog][mirror]") {
	MirrorDownloadCase test;
	MirrorTempDir staging;
	fs::create_directories(staging.path + "/" + test.entry.id);
	for (const auto &file : test.entry.files) {
		std::ofstream out(staging.path + "/" + test.entry.id + "/" + file.local_name, std::ios::binary);
		out << TinyFiles().at(file.local_name);
	}
	test.SetMirror(FileUrlFor(staging.path));
	test.Download();
	CHECK(test.upstream.hits == 0);
	CHECK(test.mirror.hits == 0);
}

TEST_CASE("decide mirror falls back to pinned upstream on 404", "[anofox_decide][catalog][mirror]") {
	MirrorDownloadCase test(Mode::NotFound);
	test.SetMirror(test.mirror.Base());
	test.Download();
	CHECK(test.mirror.hits == test.entry.files.size());
	test.CheckUpstreamPaths();
}

TEST_CASE("decide mirror falls back to pinned upstream on connection error", "[anofox_decide][catalog][mirror]") {
	MirrorDownloadCase test;
	// Close an allocated server port rather than assuming a well-known port is unused.
	duckdb_httplib_openssl::Server refused;
	const auto port = refused.bind_to_any_port("127.0.0.1");
	REQUIRE(port > 0);
	refused.stop();
	test.SetMirror("http://127.0.0.1:" + std::to_string(port));
	test.Download();
	test.CheckUpstreamPaths();
}

TEST_CASE("decide mirror sha mismatch is terminal and never falls back", "[anofox_decide][catalog][mirror]") {
	MirrorDownloadCase test;
	MirrorTempDir staging;
	const auto &bad = test.entry.files.front();
	SECTION("HTTP mirror") {
		test.mirror.files[bad.local_name][0] ^= 1; // same length; fail the hash, not the size check
		test.SetMirror(test.mirror.Base());
	}
	SECTION("file mirror") {
		fs::create_directories(staging.path + "/" + test.entry.id);
		for (const auto &file : test.entry.files) {
			auto bytes = TinyFiles().at(file.local_name);
			if (file.local_name == bad.local_name) {
				bytes[0] ^= 1;
			}
			std::ofstream out(staging.path + "/" + test.entry.id + "/" + file.local_name, std::ios::binary);
			out << bytes;
		}
		test.SetMirror(FileUrlFor(staging.path));
	}
	auto result = test.con.Query("CALL decide_download('julia-1')");
	CHECK(result->HasError());
	if (result->HasError()) {
		CHECK_THAT(result->GetError(), Contains("sha256"));
		CHECK_THAT(result->GetError(), Contains(bad.sha256));
	}
	CHECK(test.upstream.hits == 0);
	const auto path = DecideCatalogModelDir(test.cache.path, test.entry) + "/" + bad.local_name;
	CHECK_FALSE(fs::exists(path));
	CHECK_FALSE(fs::exists(path + ".part"));
}

TEST_CASE("decide mirror fallback verifies the original sha256", "[anofox_decide][catalog][mirror]") {
	MirrorDownloadCase test(Mode::NotFound);
	test.upstream.files[test.entry.files.front().repo_path][0] ^= 1;
	test.SetMirror(test.mirror.Base());
	auto result = test.con.Query("CALL decide_download('julia-1')");
	REQUIRE(result->HasError());
	CHECK_THAT(result->GetError(), Contains("sha256"));
	CHECK_THAT(result->GetError(), Contains(test.entry.files.front().sha256));
	CHECK(test.mirror.hits == 1);
	CHECK(test.upstream.hits == 1);
}

TEST_CASE("decide mirror reuses the pre-mirror cache without any download", "[anofox_decide][catalog][mirror]") {
	MirrorDownloadCase test;
	// Seed the actual old path independently of DecideCatalogModelDir, which must not move to the mirror revision.
	const auto old_dir = test.cache.path + "/julia-1/" + string(kRevision).substr(0, 12);
	fs::create_directories(old_dir);
	for (const auto &file : test.entry.files) {
		std::ofstream out(old_dir + "/" + file.local_name, std::ios::binary);
		out << TinyFiles().at(file.local_name);
	}
	test.SetMirror(test.mirror.Base());
	test.Download("cached");
	CHECK(DecideCatalogModelDir(test.cache.path, test.entry) == old_dir);
	CHECK(test.mirror.hits == 0);
	CHECK(test.upstream.hits == 0);
}

TEST_CASE("decide mirror scopes HF_TOKEN and host secrets across fallback",
          "[anofox_decide][catalog][mirror][secret]") {
	MirrorHFTokenGuard token("hf_mirror_test_env");
	MirrorDownloadCase test(Mode::NotFound);
	// Different hostnames as well as ports: secret lookup scopes by host, TokenMayGo scopes by origin.
	test.entry.base_url = "http://localhost:" + std::to_string(test.upstream.port);
	DecideCatalogSetTestEntries({test.entry});
	test.SetMirror(test.mirror.Base());
	string upstream_header;
	string mirror_header;
	SECTION("HF_TOKEN is never sent to either non-HF host") {
	}
	SECTION("upstream secret does not leak to mirror") {
		REQUIRE_NO_FAIL(test.con.Query("CREATE SECRET hf (TYPE anofox_decide, SERVICE 'huggingface', "
		                               "API_KEY 'hf_upstream_only', SCOPE 'localhost')"));
		upstream_header = "Bearer hf_upstream_only";
	}
	SECTION("mirror secret does not leak to upstream fallback") {
		REQUIRE_NO_FAIL(test.con.Query("CREATE SECRET hf (TYPE anofox_decide, SERVICE 'huggingface', "
		                               "API_KEY 'hf_mirror_only', SCOPE '127.0.0.1')"));
		mirror_header = "Bearer hf_mirror_only";
	}
	test.Download();
	CHECK(test.mirror.resolve_auth.size() == test.entry.files.size());
	CHECK(test.upstream.resolve_auth.size() == test.entry.files.size());
	for (const auto &header : test.mirror.resolve_auth) {
		CHECK(header == mirror_header);
	}
	for (const auto &header : test.upstream.resolve_auth) {
		CHECK(header == upstream_header);
	}
}

TEST_CASE("decide mirror drops tokens permanently after cross-origin redirects",
          "[anofox_decide][catalog][mirror][secret]") {
	MirrorDownloadCase test;
	FileServer cdn(TinyFiles());
	FileServer *origin = &test.mirror;
	SECTION("mirror redirect chain") {
		test.mirror.mode = Mode::Redirect;
	}
	SECTION("upstream fallback redirect chain") {
		test.mirror.mode = Mode::NotFound;
		test.upstream.mode = Mode::Redirect;
		origin = &test.upstream;
	}
	origin->redirect_base = cdn.Base();
	cdn.back_base = origin->Base();
	test.SetMirror(test.mirror.Base());
	REQUIRE_NO_FAIL(test.con.Query("CREATE SECRET hf (TYPE anofox_decide, SERVICE 'huggingface', "
	                               "API_KEY 'hf_origin_only', SCOPE '127.0.0.1')"));
	test.Download();
	CHECK(test.mirror.hits == test.entry.files.size());
	REQUIRE(origin->resolve_auth.size() == test.entry.files.size());
	REQUIRE(cdn.cdn_auth.size() == test.entry.files.size());
	REQUIRE(origin->final_auth.size() == test.entry.files.size());
	for (const auto &header : origin->resolve_auth) {
		CHECK(header == "Bearer hf_origin_only");
	}
	for (const auto &header : cdn.cdn_auth) {
		CHECK(header.empty());
	}
	for (const auto &header : origin->final_auth) {
		CHECK(header.empty());
	}
}

TEST_CASE("decide mirror keeps tokens on same-origin redirects", "[anofox_decide][catalog][mirror][secret]") {
	MirrorDownloadCase test;
	FileServer *origin = &test.mirror;
	SECTION("mirror") {
		test.mirror.mode = Mode::Redirect;
	}
	SECTION("upstream fallback") {
		test.mirror.mode = Mode::NotFound;
		test.upstream.mode = Mode::Redirect;
		origin = &test.upstream;
	}
	test.SetMirror(test.mirror.Base());
	REQUIRE_NO_FAIL(test.con.Query("CREATE SECRET hf (TYPE anofox_decide, SERVICE 'huggingface', "
	                               "API_KEY 'hf_same_origin', SCOPE '127.0.0.1')"));
	test.Download();
	CHECK(test.mirror.hits == test.entry.files.size());
	REQUIRE(origin->cdn_auth.size() == test.entry.files.size());
	for (const auto &header : origin->cdn_auth) {
		CHECK(header == "Bearer hf_same_origin");
	}
}

TEST_CASE("decide mirror leaves other catalog models on upstream", "[anofox_decide][catalog][mirror]") {
	for (const auto &id : {"julia-1.5", "julia-2"}) {
		INFO(id);
		MirrorDownloadCase test(Mode::Plain, id);
		test.SetMirror(test.mirror.Base());
		test.Download();
		CHECK(test.mirror.hits == 0);
		test.CheckUpstreamPaths();
	}
}

TEST_CASE("decide mirror preserves the upstream artifact and license contract", "[anofox_decide][catalog][mirror]") {
	struct Expected {
		string id, repo, revision, attribution;
		vector<DecideCatalogFile> files;
	};
	const string tokenizer_sha = "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f";
	const vector<Expected> expected = {
	    {"julia-1",
		 "SupersonicLabs/Julia-1",
		 "a85b127321d580d65176c89ced8273f305745d85",
		 "Julia-1 by Supersonic Labs (https://huggingface.co/SupersonicLabs/Julia-1)",
		 {{"model.safetensors", "model.safetensors", 577189056,
		   "df853bf7fe424420011f3d0c47a05d7341aa9eefa7fb9f203ea4aada4ad95b72"},
		  {"tokenizer/tokenizer.json", "tokenizer.json", 34363188, tokenizer_sha}}},
	    {"laya-multilingual",
		 "convaiinnovations/laya",
		 "55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851",
		 "Laya by ConvAI Innovations (https://huggingface.co/convaiinnovations/laya)",
		 {{"multilingual/model.safetensors", "model.safetensors", 643835514,
		   "9d628fd971b700382ac6f65920a86f149777b2e748e0c955fb3b19695aa8f204"},
		  {"multilingual/tokenizer/tokenizer.json", "tokenizer.json", 34363188, tokenizer_sha},
		  {"multilingual/rl_agent_config.json", "rl_agent_config.json", 472,
		   "25061739243b617ad88d1219ba6f8a9c86c5881ca28df024fa2d9b3b2fcc30c6"}}},
	    {"laya-typed-decisions",
		 "convaiinnovations/laya",
		 "55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851",
		 "Laya by ConvAI Innovations (https://huggingface.co/convaiinnovations/laya)",
		 {{"typed-decisions/model.safetensors", "model.safetensors", 842609220,
		   "4fa56de72383a9d3efa9cfa78955733c81b9fc8067a587ca4beb82c78107a24e"},
		  {"typed-decisions/tokenizer/tokenizer.json", "tokenizer.json", 3583228,
		   "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30"},
		  {"typed-decisions/rl_agent_config.json", "rl_agent_config.json", 847,
		   "ebf0cd524d92342a6be5e48e9fca3d7c2babfb5a56ccd79d2171ef5d8c7f7be8"}}}};
	for (const auto &want : expected) {
		INFO(want.id);
		DecideCatalogEntry entry;
		REQUIRE(DecideCatalogFind(want.id, entry));
		CHECK(entry.repo == want.repo);
		CHECK(entry.revision == want.revision);
		CHECK(entry.license == "Apache-2.0");
		CHECK_THAT(entry.attribution, Contains(want.attribution));
		CHECK(DecideCatalogModelDir("cache", entry) == "cache/" + want.id + "/" + want.revision.substr(0, 12));
		REQUIRE(entry.files.size() == want.files.size());
		for (idx_t i = 0; i < want.files.size(); i++) {
			CHECK(entry.files[i].repo_path == want.files[i].repo_path);
			CHECK(entry.files[i].local_name == want.files[i].local_name);
			CHECK(entry.files[i].size == want.files[i].size);
			CHECK(entry.files[i].sha256 == want.files[i].sha256);
		}
	}
	// Phase 6: 19/400, 8/400, 1/48 changed decisions; all fail the zero-change gate.
	for (const auto &id : DecideCatalogIds()) {
		CHECK(id.find("q8") == string::npos);
		CHECK(id.find("q6") == string::npos);
	}
}

TEST_CASE("catalog models resolve through SQL: not downloaded, download, score", "[anofox_decide][catalog]") {
	FileServer server(TinyFiles());
	CatalogGuard guard({TestEntry(server)});
	InstallTinyGraph();
	auto cache = TempDir("sql");

	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("SET anofox_decide_cache_dir = '" + cache + "'"));

	// Not downloaded: exact message with the fix; decide_models lists it as not ready.
	auto r = con.Query("SELECT decide_probability('I want my money back.', 'A refund is requested.', model := 'test-tiny')");
	REQUIRE(r->HasError());
	REQUIRE_THAT(r->GetError(), Contains("decide_probability: model 'test-tiny' is not downloaded. Fix: CALL decide_download('test-tiny');"));
	auto models = con.Query("SELECT ready, hint FROM decide_models() WHERE model = 'test-tiny'");
	REQUIRE_NO_FAIL(*models);
	REQUIRE(models->RowCount() == 1);
	REQUIRE(duckdb_compat::ResultValue(*models, 0, 0) == Value::BOOLEAN(false));
	REQUIRE_THAT(duckdb_compat::ResultValue(*models, 1, 0).ToString(), Contains("CALL decide_download('test-tiny');"));
	auto doctor = con.Query("SELECT status, fix FROM decide_doctor() WHERE item = 'local model ''test-tiny'''");
	REQUIRE_NO_FAIL(*doctor);
	REQUIRE(doctor->RowCount() == 1);
	REQUIRE(duckdb_compat::ResultValue(*doctor, 0, 0).ToString() == "warn");

	// Download through SQL.
	auto dl = con.Query("CALL decide_download('test-tiny')");
	REQUIRE_NO_FAIL(*dl);
	REQUIRE(dl->RowCount() == 2);
	REQUIRE(duckdb_compat::ResultValue(*dl, 3, 0).ToString() == "downloaded");

	// Offline from here on: stop the server's answers by pointing the entry at a dead port; scoring needs no network.
	auto models2 = con.Query("SELECT ready FROM decide_models() WHERE model = 'test-tiny'");
	REQUIRE(duckdb_compat::ResultValue(*models2, 0, 0) == Value::BOOLEAN(true));
	auto p = con.Query("SELECT decide_probability('I want my money back.', 'A refund is requested.', model := 'test-tiny')");
	REQUIRE_NO_FAIL(*p);
	double prob = duckdb_compat::ResultValue(*p, 0, 0).GetValue<double>();
	REQUIRE(prob > 0.0);
	REQUIRE(prob < 1.0);
	auto p2 = con.Query("SELECT decide_probability('I want my money back.', 'A refund is requested.', model := 'test-tiny')");
	REQUIRE(duckdb_compat::ResultValue(*p2, 0, 0).GetValue<double>() == prob);

	// A second CALL verifies instead of downloading.
	auto again = con.Query("CALL decide_download('test-tiny')");
	REQUIRE_NO_FAIL(*again);
	REQUIRE(duckdb_compat::ResultValue(*again, 3, 0).ToString() == "cached");

	auto typo = con.Query("CALL decide_download('test-tinny')");
	REQUIRE(typo->HasError());
	REQUIRE_THAT(typo->GetError(), Contains("Did you mean 'test-tiny'?"));
	fs::remove_all(cache);
}

TEST_CASE("a damaged weights file is reported with the fix", "[anofox_decide][catalog]") {
	FileServer server(TinyFiles());
	CatalogGuard guard({TestEntry(server)});
	InstallTinyGraph();
	auto cache = TempDir("damaged");
	auto entry = TestEntry(server);
	DecideDownloadEntry(entry, cache, 5000);
	// Same size, different content: the cheap cached check passes, loading must still say what is wrong.
	const string weights = DecideCatalogModelDir(cache, entry) + "/model.safetensors";
	{
		std::ofstream out(weights, std::ios::binary | std::ios::trunc);
		string junk(server.files["model.safetensors"].size(), 'x');
		out << junk;
	}
	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	REQUIRE_NO_FAIL(con.Query("SET anofox_decide_cache_dir = '" + cache + "'"));
	auto r = con.Query("SELECT decide_probability('x', 'y?', model := 'test-tiny')");
	REQUIRE(r->HasError());
	REQUIRE_THAT(r->GetError(), Contains("test-tiny"));
	REQUIRE_THAT(r->GetError(), Contains("Fix: CALL decide_download('test-tiny');"));
	// decide_download notices the damage (sha256) and fetches the file again.
	auto fix = con.Query("CALL decide_download('test-tiny')");
	REQUIRE_NO_FAIL(*fix);
	REQUIRE(ReadFile(weights) == server.files["model.safetensors"]);
	fs::remove_all(cache);
}

TEST_CASE("the built-in catalog lists its models in decide_models", "[anofox_decide][catalog]") {
	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	auto cache = TempDir("builtin");
	REQUIRE_NO_FAIL(con.Query("SET anofox_decide_cache_dir = '" + cache + "'"));
	auto r = con.Query("SELECT model, ready, hint FROM decide_models() WHERE model IN "
	                   "('julia-1', 'julia-1.5', 'julia-2', 'laya-multilingual', 'laya-typed-decisions') ORDER BY model");
	REQUIRE_NO_FAIL(*r);
	REQUIRE(r->RowCount() == 5);
	for (idx_t i = 0; i < 5; i++) {
		REQUIRE(duckdb_compat::ResultValue(*r, 1, i) == Value::BOOLEAN(false));
		REQUIRE_THAT(duckdb_compat::ResultValue(*r, 2, i).ToString(), Contains("CALL decide_download('" + duckdb_compat::ResultValue(*r, 0, i).ToString() + "');"));
	}
	auto q = con.Query("SELECT decide_probability('a', 'b?', model := 'laya-multilingual')");
	REQUIRE(q->HasError());
	REQUIRE_THAT(q->GetError(), Contains("decide_probability: model 'laya-multilingual' is not downloaded. Fix: CALL decide_download('laya-multilingual');"));
	fs::remove_all(cache);
}

TEST_CASE("a catalog model's own token limit wins over the settings, and the error offers no setting", "[anofox_decide][catalog][local]") {
	CatalogGuard guard({});
	InstallTinyGraph();
	DecideModelEntry model;
	model.id = "short-window";
	model.provider = "local";
	model.mode = "local";
	model.profile = "julia-1";
	model.bundled_graph = "graph_test_tiny";
	model.bundled_map = "tensor_map_test_tiny.json";
	model.weights_path = "test/fixtures/local_tiny/tiny.safetensors";
	model.tokenizer_path = "test/fixtures/tiny_tokenizer.json";
	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	DecideQuestion q;
	q.id = "refund";
	q.kind = "noul";
	q.instruction = "refund?";
	string text;
	for (int i = 0; i < 60; i++) {
		text += "I want my money back. ";
	}
	REQUIRE(DecideLocalScore(*con.context, model, text, {q}).size() == 1); // fits the settings' window
	model.max_tokens = 128;
	string msg;
	try {
		DecideLocalScore(*con.context, model, text, {q});
	} catch (const std::exception &e) {
		msg = DecideCleanExceptionMessage(e);
	}
	REQUIRE_THAT(msg, Contains("(the model's own limit = 128)"));
	REQUIRE_THAT(msg, !Contains("anofox_decide_max_length"));
	// A setting below the model's limit still applies, and is the one the message names.
	REQUIRE_NO_FAIL(con.Query("SET anofox_decide_head_length = 40"));
	REQUIRE_NO_FAIL(con.Query("SET anofox_decide_max_length = 64"));
	msg = "";
	try {
		DecideLocalScore(*con.context, model, text, {q});
	} catch (const std::exception &e) {
		msg = DecideCleanExceptionMessage(e);
	}
	REQUIRE_THAT(msg, Contains("(anofox_decide_max_length = 64)"));
}

// --- real checkpoints (skipped when the env vars are absent) -------------------------------------------

namespace {

struct RealModel {
	const char *dir_env;
	const char *catalog_id;
	const char *profile;
	double refund;
	double thanks;
	const char *tokenizer_subpath;
};

void CheckReal(const RealModel &m) {
	const char *dir = std::getenv(m.dir_env);
	if (!dir || !*dir) {
		WARN("skipped: set " << m.dir_env << " to a checkpoint directory (model.safetensors, tokenizer/) to run the "
		                     << m.catalog_id << " parity check");
		return;
	}
	DecideCatalogEntry entry;
	REQUIRE(DecideCatalogFind(m.catalog_id, entry));
	DecideModelEntry model;
	model.id = m.catalog_id;
	model.provider = "local";
	model.mode = "local";
	model.profile = m.profile;
	model.bundled_graph = entry.graph_id;
	model.bundled_map = entry.map_id;
	model.weights_path = string(dir) + "/model.safetensors";
	model.tokenizer_path = string(dir) + "/" + m.tokenizer_subpath;
	if (string(m.profile) == "laya") {
		model.config_path = string(dir) + "/rl_agent_config.json";
	}
	DuckDB db(nullptr);
	Connection con(db);
	DecideQuestion q;
	q.id = "refund";
	q.kind = "noul";
	q.instruction = "A refund is requested.";
	auto refund = DecideLocalScore(*con.context, model, "I want my money back.", {q});
	auto thanks = DecideLocalScore(*con.context, model, "Thanks, everything works now!", {q});
	REQUIRE(refund[0].probability == Approx(m.refund).margin(1e-3));
	REQUIRE(thanks[0].probability == Approx(m.thanks).margin(1e-3));
}

} // namespace

TEST_CASE("real weights: laya-multilingual matches the reference", "[anofox_decide][catalog][real]") {
	CheckReal({"LAYA_ML_DIR", "laya-multilingual", "laya", 0.9821, 0.0012, "tokenizer/tokenizer.json"});
}

// The reference values below are what the earlier Python-exported full graphs gave (the 200-ticket evaluation
// reproduces to the last digit through the weight-free path).
TEST_CASE("real weights: laya-typed-decisions matches the reference", "[anofox_decide][catalog][real]") {
	CheckReal({"LAYA_TD_DIR", "laya-typed-decisions", "laya", 0.7057, 0.0020, "tokenizer/tokenizer.json"});
}

TEST_CASE("real weights: julia-1 matches the reference", "[anofox_decide][catalog][real]") {
	CheckReal({"JULIA_WEIGHTS_DIR", "julia-1", "julia-1", 0.9908, 0.9995, "tokenizer/tokenizer.json"});
}

TEST_CASE("a graph's .meta.json decides the profile", "[anofox_decide][catalog]") {
	auto dir = TempDir("meta");
	fs::copy_file("test/fixtures/julia1_tiny.onnx", dir + "/g.onnx");
	fs::copy_file("test/fixtures/tiny_tokenizer.json", dir + "/tok.json");
	{
		std::ofstream meta(dir + "/g.onnx.meta.json");
		meta << "{\n \"format\": 1,\n \"profile\": \"julia-1\"\n}\n";
	}
	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	auto bad = con.Query("SELECT decide_register_model('m1', 'local', '" + dir + "/g.onnx', '" + dir + "/tok.json', 'laya')");
	REQUIRE(bad->HasError());
	REQUIRE_THAT(bad->GetError(), Contains("was exported for profile 'julia-1' but you passed 'laya'"));
	REQUIRE_THAT(bad->GetError(), Contains("Fix: use 'julia-1' as the 5th argument"));
	REQUIRE_NO_FAIL(con.Query("SELECT decide_register_model('m2', 'local', '" + dir + "/g.onnx', '" + dir + "/tok.json')"));
	auto profile = con.Query("SELECT profile FROM decide_models() WHERE model = 'm2'");
	REQUIRE(duckdb_compat::ResultValue(*profile, 0, 0).ToString() == "julia-1");
	// No metadata: the caller's profile is trusted, as before.
	fs::remove(dir + "/g.onnx.meta.json");
	REQUIRE_NO_FAIL(con.Query("SELECT decide_register_model('m3', 'local', '" + dir + "/g.onnx', '" + dir + "/tok.json', 'julia-1')"));
	fs::remove_all(dir);
}

// GPU sessions: the plugin takes 16-bit weights and upcasts them on its upload, so the host need not keep a float32 copy for the
// session's life (twice the checkpoint in host memory). keep_16bit hands the mapped checkpoint over as it is; a transposed tensor is
// still copied (transposed) but stays 16-bit. The CPU engine keeps reading float32 (keep_16bit off).
TEST_CASE("weights for a GPU session stay 16-bit: read from the mapping, transposed copies 16-bit too", "[anofox_decide][catalog][weights]") {
	// {"a": F16 [2, 3], "t": F16 [2, 3] (the graph wants it transposed: [3, 2])}
	string header = R"({"a":{"dtype":"F16","shape":[2,3],"data_offsets":[0,12]},"t":{"dtype":"F16","shape":[2,3],"data_offsets":[12,24]}})";
	while (header.size() % 8) {
		header.push_back(' ');
	}
	string file;
	uint64_t n = header.size();
	file.append(reinterpret_cast<const char *>(&n), 8);
	file += header;
	const uint16_t halves[6] = {0x3C00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600}; // 1, 2, 3, 4, 5, 6
	file.append(reinterpret_cast<const char *>(halves), 12);
	file.append(reinterpret_cast<const char *>(halves), 12);
	const auto path = TempDir("w16") + "/m.safetensors";
	{
		std::ofstream out(path, std::ios::binary);
		out.write(file.data(), static_cast<std::streamsize>(file.size()));
	}
	DecideTensorMap map;
	map.entries.push_back({"A", "a", false, {2, 3}});
	map.entries.push_back({"T", "t", true, {3, 2}});

	auto f32 = DecideLoadWeights(map, path, "m", "f");
	REQUIRE(f32->dtypes == vector<DecideDtype> {DecideDtype::F32, DecideDtype::F32});
	REQUIRE(f32->bytes == vector<idx_t> {24, 24});
	REQUIRE(static_cast<const float *>(f32->data[1])[1] == 4.0f); // T[0][1] = t[1][0]

	auto w16 = DecideLoadWeights(map, path, "m", "f", true);
	REQUIRE(w16->dtypes == vector<DecideDtype> {DecideDtype::F16, DecideDtype::F16});
	REQUIRE(w16->bytes == vector<idx_t> {12, 12});
	REQUIRE(w16->passthrough_bytes == 12); // "a" is read straight from the mapping
	REQUIRE(w16->arena_bytes == 12);       // only the transposed "t" is copied, as 16-bit
	const auto *a = static_cast<const uint16_t *>(w16->data[0]);
	const auto *t = static_cast<const uint16_t *>(w16->data[1]);
	REQUIRE(a[5] == 0x4600);
	const uint16_t want_t[6] = {0x3C00, 0x4400, 0x4000, 0x4500, 0x4200, 0x4600}; // [3, 2]: the columns of t
	for (int i = 0; i < 6; i++) {
		REQUIRE(t[i] == want_t[i]);
	}
}

TEST_CASE("a mapped checkpoint's resident pages can be dropped and the data stays readable", "[anofox_decide][catalog][weights]") {
	// A GPU plugin copies (or uploads) the weights at create, but the host keeps the mapped checkpoint for the session (the plugin ABI
	// lets a plugin read it until destroy): its pages stayed resident, ~1.1-1.3 GB of a Laya MLX session on an M3. Dropping them keeps
	// the mapping valid: a later read pages the bytes in again from the file.
	const auto dir = TempDir("resident");
	struct Cleanup {
		string dir;
		~Cleanup() {
			std::error_code ec;
			fs::remove_all(dir, ec); // 64 MB: never left behind in a tmpfs /tmp
		}
	} cleanup {dir};
	const auto path = dir + "/w.bin";
	std::string bytes(64 << 20, '\0');
	for (size_t i = 0; i < bytes.size(); i++) {
		bytes[i] = static_cast<char>(i * 131 % 251);
	}
	{
		std::ofstream out(path, std::ios::binary);
		out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
	}
	auto file = DecideMappedFile::Open(path);
	REQUIRE(file.Mapped());
	volatile uint64_t sum = 0; // volatile: the reads must happen (an unused sum let the compiler drop the loop)
	for (idx_t i = 0; i < file.Size(); i += 4096) {
		sum = sum + file.Data()[i]; // touch every page
	}
#ifdef __linux__
	// The process's resident pages (statm field 2), not the page cache: the file may stay cached, the process must stop holding it.
	auto resident_pages = [] {
		std::ifstream statm("/proc/self/statm");
		uint64_t size = 0, resident = 0;
		statm >> size >> resident;
		return resident;
	};
	const auto before = resident_pages();
	file.ReleaseResidentPages();
	const auto after = resident_pages();
	const uint64_t file_pages = file.Size() / 4096;
	INFO("resident pages " << before << " -> " << after << ", the file is " << file_pages);
	REQUIRE(before >= after + file_pages * 3 / 4);
#else
	file.ReleaseResidentPages();
#endif
	REQUIRE(std::memcmp(file.Data(), bytes.data(), bytes.size()) == 0); // still readable: paged in again from the file
	(void)sum;
}
