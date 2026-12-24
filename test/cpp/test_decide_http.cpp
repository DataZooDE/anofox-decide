// How requests are sent: what is paid more than once, limits, Ctrl-C, enable_external_access, proxies. The first test: datazoo-http is in the
// same binary as DuckDB's httplib, so two versions of it live side by side, and each has to use its own code.
#include "catch.hpp"
#include "datazoo/http/exchange.hpp"
#include "datazoo/http/httplib_transport.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"

#include <thread>

TEST_CASE("the shared HTTP client works next to DuckDB's httplib", "[anofox_decide][http]") {
	using namespace datazoo::http;
	duckdb_httplib_openssl::Server server;
	server.Post("/decide", [](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
		res.set_content(req.body + " " + req.get_header_value("Expect"), "text/plain");
	});
	const int port = server.bind_to_any_port("127.0.0.1");
	std::thread thread([&] { server.listen_after_bind(); });
	server.wait_until_ready();

	HttplibTransport transport((TransportConfig()));
	ConnectionPool pool;
	SharedGovernor governor;
	auto request = Request::Make("POST", ParseUrl("http://127.0.0.1:" + std::to_string(port) + "/decide"));
	request.body = std::string(5000, 'x'); // from 1 KB on, DuckDB's httplib would ask first with "Expect: 100-continue"
	auto outcome = Exchange({transport, pool, governor, Clock::System()}, request, Canceller()).Run();
	duckdb_httplib_openssl::Client old("127.0.0.1", port);
	auto other = old.Post("/decide", request.body, "text/plain");
	server.stop();
	thread.join();

	INFO(outcome.attempt.error);
	CHECK(outcome.attempt.response.status == 200);
	CHECK(outcome.attempt.response.body == request.body + " ");
	REQUIRE(other);
	CHECK(other->status == 200);
}

#ifndef _WIN32
#include "raw_server.hpp"

#include "anofox_decide_extension.hpp"
#include "duckdb_compat.hpp"

using namespace duckdb;
using namespace decide_wire;
using Catch::Matchers::Contains;

namespace {

string Kept(int status, const string &headers, const string &body) {
	return "HTTP/1.1 " + std::to_string(status) + " Text\r\n" + headers + "Content-Length: " + std::to_string(body.size()) +
	       "\r\nConnection: keep-alive\r\n\r\n" + body;
}

double Since(std::chrono::steady_clock::time_point start) {
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

//! A database with the model 'm' at `base`.
struct Session {
	DuckDB db {nullptr};
	Connection con {db};
	explicit Session(const string &base, const string &key = "test-key-1234", const string &options = "") {
		db.LoadStaticExtension<AnofoxDecideExtension>();
		Run("SET threads = 1");
		Run("SET anofox_decide_allow_remote = true");
		Run("SET anofox_decide_max_retries = 3");
		Run("SET anofox_decide_max_concurrency = 1");
		string host = base.substr(base.find("//") + 2); // a scope has no port
		if (host.back() != ']') {
			host = host.substr(0, host.rfind(':'));
		}
		Run("CREATE SECRET (TYPE anofox_decide, API_KEY '" + key + "', SCOPE '" + host + "')");
		Run("SELECT decide_register_model('m', 'systemone', MAP {'endpoint': '" + base + "'" + options + "})");
	}
	decltype(std::declval<Connection &>().Query(string())) Run(const string &sql) {
		auto result = con.Query(sql);
		if (result->HasError()) {
			FAIL("query failed: " << result->GetError() << "\n" << sql);
		}
		return result;
	}
	//! The error message, "" when it succeeds.
	string Error(const string &sql) {
		auto result = con.Query(sql);
		return result->HasError() ? result->GetErrorObject().RawMessage() : string();
	}
	string One(const string &sql) {
		return duckdb_compat::ResultValue(*Run(sql), 0, 0).ToString();
	}
};

string AskRows(int n) {
	return "SELECT count(decide_probability('text ' || i, 'A refund is requested.', model := 'm')) FROM range(" + std::to_string(n) + ") t(i)";
}
const string kStats = "SELECT http_requests || ' ' || http_retries || ' ' || http_unanswered FROM decide_stats() WHERE scope = 'last_query'";

} // namespace

TEST_CASE("a request that got no answer in time is not paid again", "[anofox_decide][http][cost]") {
	std::atomic<bool> over {false};
	RawServer server([&](int, const string &) {
		for (int i = 0; i < 100 && !over; i++) {
			std::this_thread::sleep_for(std::chrono::milliseconds(20));
		}
		return string();
	});
	Session s(server.Base());
	s.Run("SET anofox_decide_timeout_ms = 300");
	const auto start = std::chrono::steady_clock::now();
	const auto message = s.Error(AskRows(1));
	over = true;
	CHECK_THAT(message, Contains("did not answer within 300 ms"));
	CHECK_THAT(message, Contains("SET anofox_decide_timeout_ms = 60000;"));
	CHECK_THAT(message, !Contains("max_retries")); // it changes nothing here
	CHECK(Since(start) < 0.9);
	CHECK(server.Requests().size() == 1);
	CHECK(s.One(kStats) == "1 0 1");
}

TEST_CASE("a request whose answer was lost on the way is repeated once", "[anofox_decide][http][cost]") {
	SECTION("on new connections") {
		RawServer server([](int, const string &) { return "HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{"; });
		Session s(server.Base());
		CHECK_THAT(s.Error(AskRows(1)), Contains("after 2 attempts"));
		CHECK(server.Requests().size() == 2);
		CHECK(s.One(kStats) == "2 1 2");
	}
	SECTION("on a kept connection") {
		RawServer server([](int n, const string &) { return n == 0 ? Kept(200, "", kGood) : string(); });
		Session s(server.Base());
		CHECK(s.Error(AskRows(2)) != "");
		CHECK(server.Requests().size() == 1 + 2);
	}
	SECTION("not at all with max_retries = 0") {
		RawServer server([](int n, const string &) { return n == 0 ? Kept(200, "", kGood) : string(); });
		Session s(server.Base());
		s.Run("SET anofox_decide_max_retries = 0");
		CHECK(s.Error(AskRows(2)) != "");
		CHECK(server.Requests().size() == 1 + 1);
	}
	SECTION("and then answered") {
		RawServer server([](int n, const string &) { return n == 0 ? string() : Http(200, "", kGood); });
		Session s(server.Base());
		CHECK(s.One(AskRows(1)) == "1");
		CHECK(s.One(kStats) == "2 1 1");
	}
}

TEST_CASE("an answer that cannot be read was paid, so the statistics have it", "[anofox_decide][http][cost]") {
	RawServer server([](int, const string &) { return Http(200, "", "{\"usage\":{\"input_tokens\":7}}"); });
	Session s(server.Base());
	CHECK(s.Error(AskRows(1)) != "");
	CHECK(server.Requests().size() == 1);
	CHECK(s.One("SELECT http_requests || ' ' || input_tokens FROM decide_stats() WHERE scope = 'last_query'") == "1 7");
}

TEST_CASE("Ctrl-C ends the question that is asked and asks no other", "[anofox_decide][http][interrupt]") {
	std::atomic<int> left {0}; // so many questions nobody waits for any more
	string first;
	SECTION("while the answer is awaited") {
	}
	SECTION("in the pause that the service asks for") {
		first = Http(429, "Retry-After: 20\r\n", "");
	}
	RawServer server([&](int n, const string &) {
		for (int i = 0; first.empty() && i < 500 && left <= n; i++) {
			std::this_thread::sleep_for(std::chrono::milliseconds(20));
		}
		return first;
	});
	Session s(server.Base());
	for (string sql : {AskRows(50), string("SELECT * FROM decide_table('text', '[{\"id\":\"q\",\"kind\":\"binary\",\"instruction\":\"x\"}]', 'm')")}) {
		INFO(sql);
		const auto before = server.Requests().size();
		string error;
		std::thread query([&] { error = s.Error(sql); });
		for (int i = 0; i < 500 && server.Requests().size() == before; i++) {
			std::this_thread::sleep_for(std::chrono::milliseconds(10));
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(50));
		const auto start = std::chrono::steady_clock::now();
		s.con.Interrupt();
		query.join();
		CHECK(Since(start) < 1);
		left++;
		CHECK_THAT(error, Contains("Interrupted"));
		CHECK(server.Requests().size() == before + 1);
		if (!first.empty()) {
			break; // the pause is for every query of this key
		}
	}
	left = 500;
}

TEST_CASE("a service that asks for a pause gets it from every query of the key", "[anofox_decide][http][limits]") {
	RawServer server([](int n, const string &) { return n == 0 ? Http(429, "Retry-After: 1\r\n", "") : Http(200, "", kGood); });
	Session s(server.Base()), other(server.Base()), another_key(server.Base(), "another-key-5678");
	s.Run("SET anofox_decide_max_retries = 0");
	const auto start = std::chrono::steady_clock::now();
	CHECK_THAT(s.Error(AskRows(1)), Contains("rate limiting"));
	CHECK(another_key.One(AskRows(1)) == "1");
	CHECK(Since(start) < 0.9);
	CHECK(other.One(AskRows(1)) == "1");
	CHECK(Since(start) >= 0.99);
}

TEST_CASE("without external access nothing is sent, not even to this machine", "[anofox_decide][http][access]") {
	RawServer server([](int, const string &) { return Http(200, "", kGood); });
	Session s(server.Base());
	s.Run("SET enable_external_access = false");
	const string table = "SELECT * FROM decide_table('text', '[{\"id\":\"q\",\"kind\":\"binary\",\"instruction\":\"x\"}]', 'm')";
	CHECK(s.Error(AskRows(1)) == "decide_probability: calling model 'm' is not allowed because enable_external_access is off. Fix: open the database "
	                             "without enable_external_access = false (it cannot be switched on again), or use a local model");
	CHECK_THAT(s.Error(table), Contains("decide_table: calling model 'm' is not allowed because enable_external_access is off"));
	CHECK(server.Requests().empty());
}

TEST_CASE("a server on this machine is not asked through a proxy, whatever its address", "[anofox_decide][http][proxy]") {
	RawServer proxy([](int, const string &) { return Http(200, "", kGood); });
	Environment env({{"HTTP_PROXY", proxy.Base()}, {"ALL_PROXY", proxy.Base()}});
	for (auto base : {"http://127.0.0.2:1", "http://[::1]:1"}) {
		Session s(base);
		CHECK_THAT(s.Error(AskRows(1)), Contains("nothing is listening"));
	}
	CHECK(proxy.Requests().empty());
}

TEST_CASE("a proxy without a scheme is used, with its login", "[anofox_decide][http][proxy]") {
	RawServer proxy([](int, const string &) { return Http(407, "", ""); });
	const auto address = proxy.Base().substr(7);
	Session s("https://models.invalid");
	s.Run("SET anofox_decide_max_retries = 0");
	Environment env({{"HTTPS_PROXY", "user:proxy%2Dpassword@" + address}});
	const auto message = s.Error(AskRows(1));
	CHECK_THAT(message, Contains("connecting to models.invalid through the proxy failed"));
	CHECK_THAT(message, Contains("407"));
	CHECK_THAT(message, !Contains("password"));
	REQUIRE(proxy.Requests().size() == 1);
	CHECK(FirstLine(proxy.Requests()[0]) == "CONNECT models.invalid:443 HTTP/1.1");
	CHECK(HeaderValues(proxy.Requests()[0], "proxy-authorization") == vector<string> {"Basic dXNlcjpwcm94eS1wYXNzd29yZA=="});
}

TEST_CASE("a proxy that cannot be used is an error, not a way past it", "[anofox_decide][http][proxy]") {
	Session s("https://models.invalid");
	for (auto value : {"socks5h://user:hidden@127.0.0.1:1080", "http://user:hidden@bad host:1"}) {
		Environment env({{"ALL_PROXY", value}});
		CHECK(s.Error(AskRows(1)) == "decide_probability: the environment variable ALL_PROXY names a proxy that cannot be used (only http:// proxies can). "
		                             "Fix: set ALL_PROXY=http://<host>:<port>, or NO_PROXY=models.invalid to go without it, before starting DuckDB");
	}
}

TEST_CASE("the path of a model is sent as it was registered", "[anofox_decide][http]") {
	RawServer server([](int, const string &) { return Http(200, "", kGood); });
	Session s(server.Base(), "test-key-1234", ", 'path': '/v1/a%20b/décide me?version=2%2B1&tag=a+b&x=~'");
	CHECK(s.One(AskRows(1)) == "1");
	REQUIRE(server.Requests().size() == 1);
	CHECK(FirstLine(server.Requests()[0]) == "POST /v1/a%20b/d%C3%A9cide%20me?version=2%2B1&tag=a+b&x=~ HTTP/1.1");
}
#endif
