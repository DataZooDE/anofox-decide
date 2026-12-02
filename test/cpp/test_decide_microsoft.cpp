// Microsoft Decision in Foundry (POST https://<resource>/providers/microsoft/v1/systemone): System One shapes, the
// deployment name as the model, the key in the api-key header (never as a bearer token), every choice option sent with a
// description. Written from Microsoft's documentation; the replies here are System One's, not recorded from a deployment.
#include "catch.hpp"

#include "anofox_decide_extension.hpp"
#include "decide_errors.hpp"
#include "decide_remote.hpp"

#include "duckdb.hpp"
#include "duckdb_compat.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"

#include <cstdlib>
#include <mutex>
#include <thread>

using namespace duckdb;
using namespace duckdb::anofox;
using Catch::Matchers::Contains;

namespace {

void SetEnv(const char *name, const char *value) {
#ifdef _WIN32
	_putenv_s(name, value);
#else
	setenv(name, value, 1);
#endif
}

class FoundryServer {
public:
	FoundryServer(int status, string body) {
		svr.Post("/providers/microsoft/v1/systemone",
		         [this, status, body](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
			         std::lock_guard<std::mutex> guard(lock);
			         hits++;
			         last_body = req.body;
			         last_api_key = req.get_header_value("api-key");
			         had_authorization = req.has_header("Authorization");
			         res.status = status;
			         res.set_content(body, "application/json");
		         });
		port = svr.bind_to_any_port("127.0.0.1");
		thread = std::thread([this]() { svr.listen_after_bind(); });
		svr.wait_until_ready();
	}
	~FoundryServer() {
		svr.stop();
		thread.join();
	}
	duckdb_httplib_openssl::Server svr;
	std::thread thread;
	std::mutex lock;
	string last_body, last_api_key;
	bool had_authorization = false;
	int hits = 0;
	int port = 0;
};

struct Db {
	DuckDB db;
	Connection con;
	explicit Db(const FoundryServer &server) : db(nullptr), con(db) {
		db.LoadStaticExtension<AnofoxDecideExtension>();
		SetEnv("DECIDE_TEST_MS_KEY", "ms-test-key");
		Run("SET anofox_decide_allow_remote = true");
		Run("SELECT decide_register_model('mine', 'microsoft', MAP {'endpoint': 'http://127.0.0.1:" +
		    std::to_string(server.port) + "', 'model': 'triage-prod', 'key_env': 'DECIDE_TEST_MS_KEY'})");
	}
	string Run(const string &sql) {
		auto result = con.Query(sql);
		if (result->HasError()) {
			FAIL("query failed: " << result->GetError() << "\n" << sql);
		}
		return result->RowCount() ? duckdb_compat::ResultValue(*result, 0, 0).ToString() : string();
	}
	string Error(const string &sql) {
		auto result = con.Query(sql);
		REQUIRE(result->HasError());
		return result->GetError();
	}
};

} // namespace

TEST_CASE("microsoft: the key travels in api-key, the deployment name is the model, options carry descriptions",
          "[anofox_decide][microsoft]") {
	FoundryServer server(200, R"({"model":"microsoft-decision-1.1","answers":{"q":{"type":"choice","choice":"billing",)"
	                          R"("probabilities":{"billing":0.9,"technical":0.1}}},"usage":{"input_tokens":10,"output_tokens":0}})");
	Db d(server);
	REQUIRE(d.Run("SELECT decide_choice('I was charged twice.', 'Which team?', ['billing', 'technical'], model := 'mine')") ==
	        "billing");
	REQUIRE(server.last_api_key == "ms-test-key");
	REQUIRE_FALSE(server.had_authorization);
	REQUIRE_THAT(server.last_body, Contains(R"("model":"triage-prod")"));
	REQUIRE_THAT(server.last_body, Contains(R"("billing":"billing")"));
	REQUIRE_THAT(server.last_body, Contains(R"("technical":"technical")"));
}

TEST_CASE("microsoft: errors name the deployment, the resource host and the key's source", "[anofox_decide][microsoft]") {
	SECTION("an unknown deployment or address") {
		FoundryServer server(422, R"({"error":{"message":"Unsupported model"}})");
		Db d(server);
		auto e = d.Error("SELECT decide_probability('x' || i, 'y', model := 'mine') FROM range(1) t(i)");
		REQUIRE_THAT(e, Contains("did not accept the deployment 'triage-prod'"));
		REQUIRE_THAT(e, Contains("(HTTP 422): \"Unsupported model\""));
		REQUIRE_THAT(e, Contains("your deployment's name in Foundry"));
		REQUIRE(server.hits == 1); // never retried
	}
	SECTION("a wrong key") {
		FoundryServer server(401, R"({"error":{"message":"Access denied"}})");
		Db d(server);
		auto e = d.Error("SELECT decide_probability('x', 'y', model := 'mine')");
		REQUIRE_THAT(e, Contains("rejected the API key (HTTP 401)"));
		REQUIRE_THAT(e, Contains("env var DECIDE_TEST_MS_KEY"));
		REQUIRE_THAT(e, !Contains("ms-test-key"));
	}
}
