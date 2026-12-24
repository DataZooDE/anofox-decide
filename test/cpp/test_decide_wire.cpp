// What goes over the wire and what an answer that is not in order leads to, byte by byte: a server on loopback that hands the
// request to the test as it came and answers with the bytes the test gives. POSIX sockets; on Windows this file is empty.
#ifndef _WIN32
#include "raw_server.hpp"

#include "anofox_decide_extension.hpp"
#include "decide_catalog.hpp"
#include "decide_errors.hpp"
#include "decide_remote.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <openssl/evp.h>
#include <sstream>

using namespace duckdb;
using namespace duckdb::anofox;
using namespace decide_wire;
using Catch::Matchers::Contains;
namespace fs = std::filesystem;

namespace {

DecideRemoteConfig Cfg(int port) {
	DecideRemoteConfig cfg;
	cfg.host = "127.0.0.1";
	cfg.port = port;
	cfg.ssl = false;
	cfg.path = "/decisions/v1/systemone";
	cfg.api_key = "wire_secret_key_123";
	cfg.model = "m";
	cfg.allow_remote = true;
	cfg.max_retries = 0;
	cfg.timeout_ms = 2000;
	cfg.function = "decide_probability";
	cfg.provider = "systemone";
	cfg.registered_id = "m";
	cfg.display = "The server";
	return cfg;
}
DecideQuestion Refund() {
	DecideQuestion q;
	q.id = "q";
	q.kind = "noul";
	q.instruction = "A refund is requested.";
	return q;
}
//! The error message, or "" when it succeeds.
string Ask(const DecideRemoteConfig &cfg) {
	try {
		DecideRemoteEvaluateOverHttp(cfg, "I want my money back.", {Refund()});
	} catch (const std::exception &e) {
		return DecideCleanExceptionMessage(e);
	}
	return "";
}
double Seconds(std::chrono::steady_clock::time_point since) {
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

string Sha256(const string &bytes) {
	unsigned char md[EVP_MAX_MD_SIZE];
	unsigned int len = 0;
	EVP_Digest(bytes.data(), bytes.size(), md, &len, EVP_sha256(), nullptr);
	string out;
	for (unsigned int i = 0; i < len; i++) {
		out += "0123456789abcdef"[md[i] >> 4];
		out += "0123456789abcdef"[md[i] & 15];
	}
	return out;
}

//! One file of 5000 bytes to download, and the directory it goes to.
struct Download {
	string body;
	DecideCatalogEntry entry;
	fs::path cache;
	explicit Download(const string &base) {
		for (int i = 0; body.size() < 5000; i++) {
			body += std::to_string(i) + ",";
		}
		body.resize(5000);
		entry.id = "wire-test";
		entry.repo = "test/model";
		entry.revision = "0123456789abcdef0123456789abcdef01234567";
		entry.base_url = base;
		entry.files.push_back({"model.bin", "model.bin", body.size(), Sha256(body)});
		static std::atomic<int> counter {0};
		cache = fs::temp_directory_path() / ("anofox_decide_wire_" + std::to_string(::getpid()) + "_" + std::to_string(counter++));
		fs::create_directories(DecideCatalogModelDir(cache.string(), entry));
	}
	~Download() {
		std::error_code ec;
		fs::remove_all(cache, ec);
	}
	fs::path File(const string &name) const {
		return fs::path(DecideCatalogModelDir(cache.string(), entry)) / name;
	}
	string Content(const string &name) const {
		std::ifstream in(File(name), std::ios::binary);
		std::stringstream out;
		out << in.rdbuf();
		return out.str();
	}
	void Part(const string &bytes) const {
		std::ofstream(File("model.bin.part"), std::ios::binary) << bytes;
	}
	//! The error message, or the status of the file.
	string Run(const DecideDownloadAuth &auth = DecideDownloadAuth()) const {
		try {
			return DecideDownloadEntry(entry, cache.string(), 2000, auth)[0].status;
		} catch (const std::exception &e) {
			return DecideCleanExceptionMessage(e);
		}
	}
};

} // namespace

TEST_CASE("a model request on the wire", "[anofox_decide][wire]") {
	RawServer server([](int, const string &) { return Http(200, "Content-Type: application/json\r\n", kGood); });
	auto cfg = Cfg(server.port);
	SECTION("the usual path") {
	}
	SECTION("a path with a query and escapes") {
		cfg.path = "/v1/a%20b/decide?version=2%2B1&tag=a+b&x=~";
	}
	REQUIRE(Ask(cfg) == "");
	const auto requests = server.Requests();
	REQUIRE(requests.size() == 1);
	const auto &r = requests[0];
	CHECK(FirstLine(r) == "POST " + cfg.path + " HTTP/1.1");
	const auto body = r.substr(r.find("\r\n\r\n") + 4);
	CHECK(HeaderValues(r, "content-type") == vector<string> {"application/json"}); // a second one makes some servers ignore the body
	CHECK(HeaderValues(r, "authorization") == vector<string> {"Bearer wire_secret_key_123"});
	CHECK(HeaderValues(r, "content-length") == vector<string> {std::to_string(body.size())});
	CHECK(HeaderValues(r, "host") == vector<string> {"127.0.0.1:" + std::to_string(server.port)});
	CHECK(HeaderValues(r, "transfer-encoding").empty());
	CHECK_THAT(body, Contains("I want my money back."));
	CHECK_THAT(body, !Contains("wire_secret_key_123"));
}

TEST_CASE("a redirect of a model request is an error, and nobody else gets text or key", "[anofox_decide][wire]") {
	RawServer other([](int, const string &) { return Http(200, "", kGood); });
	for (int status : {301, 302, 303, 307, 308}) {
		RawServer server([&](int, const string &) { return Http(status, "Location: " + other.Base() + "/x\r\n", ""); });
		INFO(status);
		CHECK_THAT(Ask(Cfg(server.port)), Contains("HTTP " + std::to_string(status)));
		CHECK(server.Requests().size() == 1);
	}
	CHECK(other.Requests().empty());
}

TEST_CASE("which answers are worth another request", "[anofox_decide][wire]") {
	for (int status : {429, 500, 502, 503, 504, 529}) {
		RawServer server([&](int n, const string &) { return n < 2 ? Http(status, "Retry-After: 0\r\n", "") : Http(200, "", kGood); });
		auto cfg = Cfg(server.port);
		cfg.max_retries = 2;
		INFO(status);
		CHECK(Ask(cfg) == "");
		CHECK(server.Requests().size() == 3);
	}
	for (int status : {400, 402, 403, 408, 409, 413}) {
		RawServer server([&](int, const string &) { return Http(status, "Retry-After: 0\r\n", ""); });
		auto cfg = Cfg(server.port);
		cfg.max_retries = 2;
		INFO(status);
		CHECK_THAT(Ask(cfg), Contains("HTTP " + std::to_string(status)));
		CHECK(server.Requests().size() == 1);
	}
}

TEST_CASE("the statistics count what was sent", "[anofox_decide][wire]") {
	RawServer server([&](int n, const string &) { return n < 2 ? Http(429, "Retry-After: 0\r\n", "") : Http(200, "", kGood); });
	auto cfg = Cfg(server.port);
	cfg.max_retries = 5;
	vector<DecideRemoteJob> jobs(1);
	jobs[0].cfg = cfg;
	const string text = "I want my money back.";
	const vector<DecideQuestion> questions = {Refund()};
	jobs[0].state = &text;
	jobs[0].questions = &questions;
	DecideRemoteRunJobs(jobs, DecideQueryScope());
	CHECK(jobs[0].stats.http_requests == 3);
	CHECK(jobs[0].stats.http_retries == 2);
}

TEST_CASE("the pause that a service asks for is kept", "[anofox_decide][wire]") {
	RawServer server([&](int n, const string &) { return n == 0 ? Http(429, "Retry-After: 1\r\n", "") : Http(200, "", kGood); });
	auto cfg = Cfg(server.port);
	cfg.max_retries = 1;
	const auto start = std::chrono::steady_clock::now();
	CHECK(Ask(cfg) == "");
	CHECK(Seconds(start) >= 0.99);
	CHECK(Seconds(start) < 3);
}

TEST_CASE("an answer that is cut off is an error, never a value", "[anofox_decide][wire]") {
	const string whole = Http(200, "Content-Type: application/json\r\n", kGood);
	SECTION("shorter than announced") {
		// what is left would be good JSON
		RawServer server([&](int, const string &) {
			return "HTTP/1.1 200 OK\r\nContent-Length: " + std::to_string(strlen(kGood) + 50) + "\r\n\r\n" + kGood;
		});
		CHECK_THAT(Ask(Cfg(server.port)), Contains("did not answer"));
	}
	SECTION("in the middle of a chunk") {
		RawServer server([&](int, const string &) {
			return string("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n") + "2d\r\n" + string(kGood).substr(0, 20);
		});
		CHECK(Ask(Cfg(server.port)) != "");
	}
	SECTION("the connection is closed without an answer") {
		RawServer server([&](int, const string &) { return ""; });
		CHECK_THAT(Ask(Cfg(server.port)), Contains("The server at http://127.0.0.1:" + std::to_string(server.port)));
	}
	SECTION("the JSON ends in the middle") {
		RawServer server([&](int, const string &) { return Http(200, "", string(kGood).substr(0, 30)); });
		CHECK_THAT(Ask(Cfg(server.port)), Contains("not with JSON"));
	}
}

TEST_CASE("a server on this machine is never asked through a proxy", "[anofox_decide][wire][proxy]") {
	RawServer proxy([](int, const string &) { return Http(502, "", ""); });
	RawServer server([](int, const string &) { return Http(200, "", kGood); });
	Environment env({{"HTTP_PROXY", proxy.Base()}, {"ALL_PROXY", proxy.Base()}});
	for (auto host : {"127.0.0.1", "localhost"}) {
		auto cfg = Cfg(server.port);
		cfg.host = host;
		CHECK(Ask(cfg) == "");
	}
	CHECK(proxy.Requests().empty());
}

TEST_CASE("a model on the internet is asked through the proxy, which learns the host only", "[anofox_decide][wire][proxy]") {
	RawServer proxy([](int, const string &) { return Http(502, "", ""); });
	auto cfg = Cfg(443);
	cfg.host = "models.invalid";
	cfg.ssl = true;
	for (auto name : {"HTTPS_PROXY", "https_proxy", "ALL_PROXY"}) {
		Environment env({{name, proxy.Base()}});
		const auto before = proxy.Requests().size();
		const auto message = Ask(cfg);
		const auto requests = proxy.Requests();
		INFO(name << ": " << message);
		REQUIRE(requests.size() == before + 1);
		CHECK(FirstLine(requests.back()) == "CONNECT models.invalid:443 HTTP/1.1");
		CHECK_THAT(requests.back(), !Contains("wire_secret_key_123"));
		CHECK_THAT(message, Contains("models.invalid"));
	}
	const auto before = proxy.Requests().size();
	Environment env({{"HTTPS_PROXY", proxy.Base()}, {"NO_PROXY", "example.com, .invalid"}});
	CHECK(Ask(cfg) != "");
	CHECK(proxy.Requests().size() == before);
}

TEST_CASE("a download through a proxy asks for the whole address, byte for byte", "[anofox_decide][wire][proxy]") {
	Download d("http://files.invalid");
	const string target = "http://files.invalid/test/model/resolve/" + d.entry.revision + "/model.bin";
	const string signed_target = "http://cdn.invalid/f?z=1&Policy=a%2Bb%7Ec&a=2&Signature=x+y%3Bz";
	RawServer proxy([&](int n, const string &) {
		return n == 0 ? Http(302, "Location: " + signed_target + "\r\n", "") : Http(200, "", d.body);
	});
	Environment env({{"HTTP_PROXY", proxy.Base()}});
	CHECK(d.Run() == "downloaded");
	const auto requests = proxy.Requests();
	REQUIRE(requests.size() == 2);
	CHECK(FirstLine(requests[0]) == "GET " + target + " HTTP/1.1");
	CHECK(StringUtil::Replace(FirstLine(requests[1]), ".invalid:80/", ".invalid/") == "GET " + signed_target + " HTTP/1.1"); // the port may be said
	CHECK(HeaderValues(requests[0], "host") == vector<string> {"files.invalid"});
	CHECK(HeaderValues(requests[1], "host") == vector<string> {"cdn.invalid"});
	CHECK(d.Content("model.bin") == d.body);
}

TEST_CASE("a download that is cut off goes on where it stopped", "[anofox_decide][wire][catalog]") {
	std::unique_ptr<Download> d;
	RawServer server([&](int n, const string &) {
		if (n == 0) {
			return "HTTP/1.1 200 OK\r\nContent-Length: 5000\r\n\r\n" + d->body.substr(0, 3000);
		}
		return Http(206, "Content-Range: bytes 3000-4999/5000\r\n", d->body.substr(3000));
	});
	d.reset(new Download(server.Base()));
	const auto message = d->Run();
	CHECK_THAT(message, Contains("decide_download: "));
	CHECK_THAT(message, Contains("model.bin"));
	CHECK_THAT(message, Contains("CALL decide_download('wire-test');"));
	CHECK(d->Content("model.bin.part") == d->body.substr(0, 3000));
	CHECK(!fs::exists(d->File("model.bin")));

	CHECK(d->Run() == "resumed");
	CHECK(HeaderValues(server.Requests().back(), "range") == vector<string> {"bytes=3000-"});
	CHECK(d->Content("model.bin") == d->body);
	CHECK(!fs::exists(d->File("model.bin.part")));
}

TEST_CASE("a mirror that breaks off is replaced by the original source, from the start", "[anofox_decide][wire][catalog]") {
	std::unique_ptr<Download> d;
	RawServer mirror([&](int, const string &) { return "HTTP/1.1 200 OK\r\nContent-Length: 5000\r\n\r\n" + string(3000, '?'); });
	RawServer upstream([&](int, const string &) { return Http(200, "", d->body); });
	d.reset(new Download(upstream.Base()));
	d->entry.id = "julia-1"; // one that has a mirror
	fs::create_directories(DecideCatalogModelDir(d->cache.string(), d->entry));
	DecideDownloadAuth token;
	token.token = "upstream_token";
	DecideDownloadEntry(d->entry, d->cache.string(), 2000, token, mirror.Base());
	REQUIRE(mirror.Requests().size() == 1);
	CHECK(HeaderValues(mirror.Requests()[0], "authorization").empty());
	REQUIRE(upstream.Requests().size() == 1);
	CHECK(HeaderValues(upstream.Requests()[0], "range").empty());
	CHECK(HeaderValues(upstream.Requests()[0], "authorization") == vector<string> {"Bearer upstream_token"});
	CHECK(d->Content("model.bin") == d->body);
}

TEST_CASE("a partial file is not continued with anything but its rest", "[anofox_decide][wire][catalog]") {
	std::unique_ptr<Download> d;
	string first;
	RawServer server([&](int n, const string &) { return n == 0 ? first : Http(200, "", d->body); });
	d.reset(new Download(server.Base()));
	d->Part(d->body.substr(0, 1000));
	SECTION("the server sends another range") {
		first = Http(206, "Content-Range: bytes 0-999/5000\r\n", d->body.substr(0, 1000));
	}
	SECTION("the server does not say which range it sends") {
		first = Http(206, "", d->body.substr(1000));
	}
	SECTION("the server knows no such range") {
		first = Http(416, "Content-Range: bytes */900\r\n", "");
	}
	CHECK(d->Run() == "resumed");
	const auto requests = server.Requests();
	REQUIRE(requests.size() == 2);
	CHECK(HeaderValues(requests[0], "range") == vector<string> {"bytes=1000-"});
	CHECK(HeaderValues(requests[1], "range").empty());
	CHECK(d->Content("model.bin") == d->body);
}

namespace {
//! A database that knows only the models of `downloads`.
struct DownloadSession {
	DuckDB db {nullptr};
	Connection con {db};
	explicit DownloadSession(const vector<Download *> &downloads) {
		db.LoadStaticExtension<AnofoxDecideExtension>();
		vector<DecideCatalogEntry> entries;
		for (auto *d : downloads) {
			entries.push_back(d->entry);
		}
		DecideCatalogSetTestEntries(entries);
		REQUIRE(!con.Query("SET anofox_decide_cache_dir = '" + downloads[0]->cache.string() + "'")->HasError());
		REQUIRE(!con.Query("SET anofox_decide_mirror_base_url = ''")->HasError());
	}
	~DownloadSession() {
		DecideCatalogSetTestEntries({});
	}
	string Error(const string &sql) {
		auto result = con.Query(sql);
		return result->HasError() ? result->GetErrorObject().RawMessage() : string();
	}
};

//! No answer until `over`.
string Hang(std::atomic<bool> &over) {
	for (int i = 0; i < 500 && !over; i++) {
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
	}
	return "";
}
} // namespace

TEST_CASE("a download ends with Ctrl-C, also one that waits for its turn", "[anofox_decide][wire][catalog][interrupt]") {
	std::atomic<bool> over {false};
	RawServer server([&](int, const string &) { return Hang(over); });
	Download d(server.Base());
	DownloadSession first({&d});
	Connection second(first.db);
	const string sql = "CALL decide_download('wire-test')";
	string error, waiting_error;
	std::thread query([&] { error = first.Error(sql); });
	while (server.Requests().empty()) {
		std::this_thread::sleep_for(std::chrono::milliseconds(5));
	}
	std::thread waiting([&] {
		auto result = second.Query(sql);
		waiting_error = result->HasError() ? result->GetErrorObject().RawMessage() : string();
	});
	std::this_thread::sleep_for(std::chrono::milliseconds(200));
	const auto start = std::chrono::steady_clock::now();
	second.Interrupt();
	waiting.join();
	CHECK(Seconds(start) < 1);
	first.con.Interrupt();
	query.join();
	CHECK(Seconds(start) < 2);
	over = true;
	CHECK_THAT(error, Contains("Interrupted"));
	CHECK_THAT(waiting_error, Contains("Interrupted"));
	CHECK(server.Requests().size() == 1);
}

TEST_CASE("one download does not hold up another model", "[anofox_decide][wire][catalog]") {
	std::atomic<bool> over {false};
	RawServer slow([&](int, const string &) { return Hang(over); });
	std::unique_ptr<Download> d;
	RawServer fast([&](int, const string &) { return Http(200, "", d->body); });
	Download hanging(slow.Base());
	d.reset(new Download(fast.Base()));
	d->entry.id = "another-model";
	DownloadSession session({&hanging, d.get()});
	Connection other(session.db);
	std::thread query([&] { session.Error("CALL decide_download('wire-test')"); });
	while (slow.Requests().empty()) {
		std::this_thread::sleep_for(std::chrono::milliseconds(5));
	}
	const auto start = std::chrono::steady_clock::now();
	std::thread release([&] { // so that the test ends if it fails
		while (Seconds(start) < 3 && !over) {
			std::this_thread::sleep_for(std::chrono::milliseconds(10));
		}
		over = true;
	});
	auto result = other.Query("CALL decide_download('another-model')");
	CHECK(!result->HasError());
	CHECK(Seconds(start) < 2);
	over = true;
	release.join();
	query.join();
}

TEST_CASE("the login of a proxy is not in the error of a download", "[anofox_decide][wire][proxy][catalog]") {
	Download d("https://files.invalid");
	int port;
	{
		RawServer gone([](int, const string &) { return string(); });
		port = gone.port;
	}
	Environment env({{"HTTPS_PROXY", "http://user:hidden_password@127.0.0.1:" + std::to_string(port)}});
	const auto message = d.Run();
	CHECK_THAT(message, Contains("could not download model.bin"));
	CHECK_THAT(message, !Contains("hidden_password"));
}

TEST_CASE("a download through ALL_PROXY asks for the whole address, too", "[anofox_decide][wire][proxy]") {
	Download d("http://files.invalid");
	const string signed_target = "http://cdn.invalid/f?b=1&a=2";
	RawServer proxy([&](int n, const string &) { return n == 0 ? Http(302, "Location: " + signed_target + "\r\n", "") : Http(200, "", d.body); });
	Environment env({{"ALL_PROXY", proxy.Base()}});
	CHECK(d.Run() == "downloaded");
	REQUIRE(proxy.Requests().size() == 2);
	CHECK(StringUtil::Replace(FirstLine(proxy.Requests()[1]), ".invalid:80/", ".invalid/") == "GET " + signed_target + " HTTP/1.1");
}

TEST_CASE("a download is the file as it is, whatever the server could compress", "[anofox_decide][wire][catalog]") {
	std::unique_ptr<Download> d;
	RawServer server([&](int, const string &) { return Http(200, "", d->body); });
	d.reset(new Download(server.Base()));
	CHECK(d->Run() == "downloaded");
	for (auto &encoding : HeaderValues(server.Requests()[0], "accept-encoding")) {
		CHECK((encoding.empty() || encoding == "identity"));
	}
}
#endif
