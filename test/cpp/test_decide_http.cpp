// datazoo-http in the same binary as DuckDB's httplib: two versions of it live side by side, and each has to use its own code.
#include "catch.hpp"
#include "datazoo/http/exchange.hpp"
#include "datazoo/http/httplib_transport.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"

#include <thread>

using namespace datazoo::http;

TEST_CASE("the shared HTTP client works next to DuckDB's httplib", "[anofox_decide][http]") {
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
