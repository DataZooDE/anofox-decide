// OpenRouter System One API (POST https://openrouter.ai/api/v1/systemone) against recorded REAL responses
// (test/fixtures/openrouter/, captured 15 Dec 2026, see docs/SPIKE_RESULTS.md) served by a real HTTP server on
// loopback: Bearer key, <author>/<model> wire ids, all three question kinds, and actionable 400/401 messages.
#include "catch.hpp"

#include "anofox_decide_extension.hpp"
#include "decide_errors.hpp"
#include "decide_remote.hpp"

#include "duckdb.hpp"
#include "duckdb_compat.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"

#include <atomic>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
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

string Fixture(const string &name) {
	std::ifstream in("test/fixtures/openrouter/" + name);
	REQUIRE(in.good());
	std::stringstream out;
	out << in.rdbuf();
	return out.str();
}

class OpenRouterServer {
public:
	OpenRouterServer(int status, string body) : status(status), body(std::move(body)) {
		svr.Post("/api/v1/systemone",
		         [this](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
			         hits++;
			         {
				         std::lock_guard<std::mutex> guard(lock);
				         last_path = req.path;
				         last_body = req.body;
				         last_auth = req.get_header_value("Authorization");
			         }
			         res.status = this->status;
			         res.set_content(this->body, "application/json");
		         });
		port = svr.bind_to_any_port("127.0.0.1");
		thread = std::thread([this]() { svr.listen_after_bind(); });
		svr.wait_until_ready();
	}
	~OpenRouterServer() {
		svr.stop();
		thread.join();
	}
	string Endpoint() const {
		return "http://127.0.0.1:" + std::to_string(port);
	}
	int status;
	string body;
	duckdb_httplib_openssl::Server svr;
	std::thread thread;
	std::atomic<int> hits {0};
	std::mutex lock;
	string last_path, last_body, last_auth;
	int port = 0;
};

struct EnvGuard {
	string name;
	string previous;
	bool had = false;
	EnvGuard(const char *n, const char *value) : name(n) {
		if (const char *old = std::getenv(n)) {
			had = true;
			previous = old;
		}
		SetEnv(n, value);
	}
	~EnvGuard() {
		if (had) {
			SetEnv(name.c_str(), previous.c_str());
		} else {
#ifdef _WIN32
			_putenv_s(name.c_str(), "");
#else
			unsetenv(name.c_str());
#endif
		}
	}
};

struct Env {
	DuckDB db;
	Connection con;
	EnvGuard key_guard {"DECIDE_TEST_OR_KEY", "sk-or-test-key"};
	Env() : db(nullptr), con(db) {
		db.LoadStaticExtension<AnofoxDecideExtension>();
	}
	DecideRemoteConfig Resolve(const DecideRemoteTarget &target, const char *function) {
		auto cfg = DecideResolveConfig(*con.context, target, function);
		cfg.allow_remote = true;
		return cfg;
	}
	DecideRemoteTarget Target(const OpenRouterServer &server,
	                          const string &model = "perplexity/pplx-decider-v1.3:free") {
		DecideRemoteTarget t;
		t.provider = "openrouter";
		t.endpoint = server.Endpoint();
		t.wire_model = model;
		t.registered_id = model;
		t.key_env = "DECIDE_TEST_OR_KEY";
		return t;
	}
};

vector<DecideQuestion> ThreeKinds() {
	DecideQuestion urgent;
	urgent.id = "urgent";
	urgent.kind = "noul";
	urgent.instruction = "Is this support request urgent?";
	DecideQuestion team;
	team.id = "team";
	team.kind = "choice";
	team.instruction = "Which team should handle this request?";
	team.options = {"billing", "technical", "sales"};
	DecideQuestion severity;
	severity.id = "severity";
	severity.kind = "score";
	severity.instruction = "How severe is the customer impact?";
	severity.options = {"No impact", "Minor", "Major", "Critical"};
	return {urgent, team, severity};
}

string Message(const std::function<void()> &call) {
	try {
		call();
	} catch (const std::exception &e) {
		return DecideCleanExceptionMessage(e);
	}
	return "";
}

} // namespace

TEST_CASE("openrouter: profile defaults and recorded responses parse across providers", "[anofox_decide][openrouter]") {
	auto *profile = DecideFindRemoteProfile("openrouter");
	REQUIRE(profile != nullptr);
	REQUIRE(string(profile->default_endpoint) == "https://openrouter.ai");
	REQUIRE(string(profile->path) == "/api/v1/systemone");
	REQUIRE(string(profile->env_key) == "OPENROUTER_API_KEY");
	REQUIRE(profile->requires_key);
	REQUIRE(profile->wire == DecideWire::SYSTEM_ONE);

	// Perplexity Decider V1.3 (free) via OpenRouter
	OpenRouterServer pplx_server(200, Fixture("success_pplx_three.json"));
	Env env;
	auto cfg = env.Resolve(env.Target(pplx_server), "decide_many");
	REQUIRE(cfg.path == "/api/v1/systemone");
	auto answers = DecideRemoteEvaluateOverHttp(cfg, "Checkout has been failing.", ThreeKinds());
	REQUIRE(pplx_server.hits == 1);
	REQUIRE(pplx_server.last_path == "/api/v1/systemone");
	REQUIRE(pplx_server.last_auth == "Bearer sk-or-test-key");
	REQUIRE_THAT(pplx_server.last_body, Contains("\"model\":\"perplexity/pplx-decider-v1.3:free\""));
	REQUIRE(answers.size() == 3);
	REQUIRE(answers[0].probability == Approx(0.998657).epsilon(1e-4));
	REQUIRE(answers[1].choice == "technical");
	REQUIRE(answers[1].probability == Approx(0.809174).epsilon(1e-4));
	REQUIRE(answers[2].expected == Approx(2.933665).epsilon(1e-4));
	REQUIRE(answers[2].model == "perplexity/pplx-decider-v1.3-20261112");

	// Cloudflare Clef 2 via OpenRouter
	OpenRouterServer clef2_server(200, Fixture("success_clef2_three.json"));
	auto clef2_cfg = env.Resolve(env.Target(clef2_server, "cloudflare/clef-2"), "decide_many");
	auto clef2 = DecideRemoteEvaluateOverHttp(clef2_cfg, "Checkout has been failing.", ThreeKinds());
	REQUIRE(clef2[0].probability == Approx(0.9964));
	REQUIRE(clef2[1].choice == "technical");
	REQUIRE(clef2[2].expected == Approx(2.9913));
	REQUIRE(clef2[2].model == "cloudflare/clef-2-20261211");

	// NVIDIA Nemotron 3.5 Decision 8B via OpenRouter
	OpenRouterServer nem_server(200, Fixture("success_nemotron_three.json"));
	auto nem_cfg = env.Resolve(env.Target(nem_server, "nvidia/nemotron-3.5-decision-8b"), "decide_many");
	auto nem = DecideRemoteEvaluateOverHttp(nem_cfg, "Checkout has been failing.", ThreeKinds());
	REQUIRE(nem.size() == 3);
	REQUIRE(nem[0].probability == Approx(0.994445).epsilon(1e-4));
	REQUIRE(nem[1].choice == "technical");
	REQUIRE(nem[1].probability == Approx(0.977565).epsilon(1e-4));
	REQUIRE(nem[2].expected == Approx(2.849536).epsilon(1e-4));
	REQUIRE(nem[2].model == "nvidia/nemotron-3.5-decision-8b-20261208");

	// Perplexity Guardian 1 Decider via OpenRouter
	OpenRouterServer guard_server(200, Fixture("success_guardian_three.json"));
	auto guard_cfg = env.Resolve(env.Target(guard_server, "perplexity/guardian-1-decider"), "decide_many");
	auto guard = DecideRemoteEvaluateOverHttp(guard_cfg, "Checkout has been failing.", ThreeKinds());
	REQUIRE(guard.size() == 3);
	REQUIRE(guard[0].probability == Approx(0.999222).epsilon(1e-4));
	REQUIRE(guard[1].choice == "technical");
	REQUIRE(guard[2].expected == Approx(2.963848).epsilon(1e-4));
	REQUIRE(guard[2].model == "perplexity/guardian-1-decider-20261216");
}

TEST_CASE("openrouter: wrong model and wrong key errors are actionable and never leak the key",
          "[anofox_decide][openrouter]") {
	SECTION("unknown model names the <author>/<model> format and keeps custom registered ids") {
		OpenRouterServer server(400, Fixture("error_400_bad_model.json"));
		Env env;
		auto cfg = env.Resolve(env.Target(server, "openrouter/does-not-exist-model"), "decide_probability");
		auto msg = Message([&]() { DecideRemoteEvaluateOverHttp(cfg, "x", {ThreeKinds()[0]}); });
		REQUIRE_THAT(msg, Contains("does not know the model 'openrouter/does-not-exist-model' (HTTP 400)"));
		REQUIRE_THAT(msg, Contains("perplexity/pplx-decider-v1.3:free"));
		REQUIRE_THAT(msg, Contains("openrouter.ai/rankings/decisions"));
		REQUIRE(server.hits == 1); // never retried

		auto custom = env.Target(server, "bad/name");
		custom.registered_id = "my-router";
		auto custom_cfg = env.Resolve(custom, "decide_probability");
		auto custom_msg = Message([&]() { DecideRemoteEvaluateOverHttp(custom_cfg, "x", {ThreeKinds()[0]}); });
		REQUIRE_THAT(custom_msg,
		             Contains("decide_register_model('my-router', 'openrouter', MAP {'model': 'perplexity/pplx-decider-v1.3:free'})"));
		REQUIRE_THAT(custom_msg, Contains("decide_unregister_model('my-router')"));
	}
	SECTION("HTTP 400 'is not a valid model ID' and HTTP 404 'No endpoints found' both give the model fix") {
		OpenRouterServer invalid_id(400, R"({"error":{"message":"clef-2 is not a valid model ID","code":400}})");
		Env env;
		auto msg1 = Message([&]() {
			DecideRemoteEvaluateOverHttp(env.Resolve(env.Target(invalid_id, "clef-2"), "decide_probability"), "x",
			                             {ThreeKinds()[0]});
		});
		REQUIRE_THAT(msg1, Contains("does not know the model 'clef-2' (HTTP 400)"));
		REQUIRE_THAT(msg1, Contains("openrouter.ai/rankings/decisions"));

		OpenRouterServer no_ep(404, R"({"error":{"message":"No endpoints found for liquid/d1.2-ultra.","code":404}})");
		auto msg2 = Message([&]() {
			DecideRemoteEvaluateOverHttp(env.Resolve(env.Target(no_ep, "liquid/d1.2-ultra"), "decide_probability"), "x",
			                             {ThreeKinds()[0]});
		});
		REQUIRE_THAT(msg2, Contains("does not know the model 'liquid/d1.2-ultra' (HTTP 404)"));
		REQUIRE_THAT(msg2, Contains("openrouter.ai/rankings/decisions"));
	}
	SECTION("HTTP 402 insufficient credits points to billing and free models") {
		OpenRouterServer server(402, R"({"error":{"message":"Insufficient credits. Add more at openrouter.ai","code":402}})");
		Env env;
		auto msg = Message([&]() {
			DecideRemoteEvaluateOverHttp(env.Resolve(env.Target(server, "liquid/d1.3-ultra"), "decide_probability"), "x",
			                             {ThreeKinds()[0]});
		});
		REQUIRE_THAT(msg, Contains("insufficient credits (HTTP 402)"));
		REQUIRE_THAT(msg, Contains("openrouter.ai/settings/credits"));
		REQUIRE_THAT(msg, Contains("perplexity/pplx-decider-v1.3:free"));
		REQUIRE(server.hits == 1);
	}
	SECTION("upstream error.metadata.raw and provider_name are surfaced") {
		const string body = R"({"error":{"message":"Provider returned error","code":400,)"
		                    R"("metadata":{"raw":"Invalid rubric level","provider_name":"Perplexity"}}})";
		REQUIRE(DecideExtractServerMessage(body) == "Perplexity: Invalid rubric level");
	}
	SECTION("wrong API key reports the server message, names the source, and redacts an echoed key") {
		OpenRouterServer server(401, Fixture("error_401_bad_key.json"));
		Env env;
		auto cfg = env.Resolve(env.Target(server), "decide_probability");
		auto msg = Message([&]() { DecideRemoteEvaluateOverHttp(cfg, "x", {ThreeKinds()[0]}); });
		REQUIRE_THAT(msg, Contains("rejected the API key (HTTP 401): \"User not found.\""));
		REQUIRE_THAT(msg, Contains("env var DECIDE_TEST_OR_KEY"));
		REQUIRE_THAT(msg, !Contains("sk-or-test-key"));
		REQUIRE(server.hits == 1);

		OpenRouterServer echo_server(401, R"({"error":{"message":"Invalid key sk-or-test-key","code":401}})");
		auto echo_msg = Message([&]() {
			DecideRemoteEvaluateOverHttp(env.Resolve(env.Target(echo_server), "decide_probability"), "x",
			                             {ThreeKinds()[0]});
		});
		REQUIRE_THAT(echo_msg, Contains("<redacted>"));
		REQUIRE_THAT(echo_msg, !Contains("sk-or-test-key"));
	}
	SECTION("registration rejects OpenRouter model ids without an <author>/ prefix") {
		Env env;
		auto r1 = env.con.Query("SELECT decide_register_model('clef-2', 'openrouter')");
		REQUIRE(r1->HasError());
		REQUIRE_THAT(r1->GetError(), Contains("must include an '<author>/' prefix"));
		REQUIRE_THAT(r1->GetError(), Contains("liquid/d1.3-ultra"));
		auto r2 = env.con.Query("SELECT decide_register_model('my-d1', 'openrouter', MAP {'model': 'd1.3-ultra'})");
		REQUIRE(r2->HasError());
		REQUIRE_THAT(r2->GetError(), Contains("must include an '<author>/' prefix"));
	}
}

TEST_CASE("openrouter: SQL chunk execution and Platt calibration work end to end", "[anofox_decide][openrouter]") {
	OpenRouterServer server(200, R"({"model":"perplexity/pplx-decider-v1.3-20261112",)"
	                             R"("answers":{"q":{"type":"noul","noul":0.8}},)"
	                             R"("usage":{"input_tokens":10,"output_tokens":0}})");
	Env env;
	auto run = [&](const string &sql) {
		auto result = env.con.Query(sql);
		if (result->HasError()) {
			FAIL("query failed: " << result->GetError() << "\n" << sql);
		}
		return result;
	};
	run("SET anofox_decide_allow_remote = true");
	run("SET threads = 1");
	const string opts = "'endpoint': '" + server.Endpoint() + "', 'key_env': 'DECIDE_TEST_OR_KEY'";
	run("SELECT decide_register_model('pplx-free', 'openrouter', MAP {" + opts +
	    ", 'model': 'perplexity/pplx-decider-v1.3:free'})");
	run("SELECT decide_register_model('pplx-cal', 'openrouter', MAP {" + opts +
	    ", 'model': 'perplexity/pplx-decider-v1.3:free', 'calibration': 'platt:2,0'})");
	auto res = run("SELECT decide_probability('ticket ' || i, 'Urgent?', model := 'pplx-free'), "
	               "decide_probability('ticket ' || i, 'Urgent?', model := 'pplx-cal') FROM range(3) t(i)");
	REQUIRE(res->RowCount() == 3);
	for (idx_t i = 0; i < 3; i++) {
		REQUIRE(duckdb_compat::ResultValue(*res, 0, i).GetValue<double>() == Approx(0.8));
		// Platt a=2, b=0: 0.8^2 / (0.8^2 + 0.2^2) = 0.64 / 0.68 = 0.941176
		REQUIRE(duckdb_compat::ResultValue(*res, 1, i).GetValue<double>() == Approx(0.941176).epsilon(1e-4));
	}
	REQUIRE(server.hits == 6);
}
