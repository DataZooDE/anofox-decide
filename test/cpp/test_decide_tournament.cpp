// Choices among more options than one question may carry (DecideMaxOptions, DecideRunTournaments) and every surface that
// uses them. The stub accepts any number of options, so these tests run against a loopback HTTP server that rejects a
// choice question outside its limit with HTTP 422, like the real servers and the local engine do.
#include "catch.hpp"
#include "anofox_decide_extension.hpp"
#include "decide_provider.hpp"
#include "decide_sql_engine.hpp"

#include "duckdb.hpp"
#include "duckdb_compat.hpp"
#include "yyjson.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <mutex>
#include <set>
#include <thread>

using namespace duckdb;
using namespace duckdb::anofox;
using namespace duckdb_yyjson;
using Catch::Matchers::Contains;

namespace {

// A System One server whose choice questions take 2 to `cap` options. The option with the highest `weight` wins; weights
// are normalized to probabilities. Yes/no questions are answered by `yes`.
//! How long a server holds each request where requests have to overlap: longer than a slow machine needs for a new connection.
constexpr int kHoldMs = 250;

class CappedServer {
public:
	using WeightFn = std::function<double(const std::string &state, const std::string &question, const std::string &option)>;

	explicit CappedServer(WeightFn weight, size_t cap = 20, int delay_ms = 0)
	    : weight_(std::move(weight)), cap_(cap), delay_ms_(delay_ms) {
		svr_.Post(".*", [this](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
			Handle(req, res);
		});
		port_ = svr_.bind_to_any_port("127.0.0.1");
		thread_ = std::thread([this]() { svr_.listen_after_bind(); });
		svr_.wait_until_ready();
	}
	~CappedServer() {
		svr_.stop();
		thread_.join();
	}

	void Reset() {
		std::lock_guard<std::mutex> guard(lock_);
		hits = 0;
		peak = 0;
		sizes_.clear();
		bodies_.clear();
	}
	// Option counts of the choice questions seen since Reset, ascending.
	std::vector<size_t> Sizes() {
		std::lock_guard<std::mutex> guard(lock_);
		return {sizes_.begin(), sizes_.end()};
	}
	std::vector<std::string> Bodies() {
		std::lock_guard<std::mutex> guard(lock_);
		return bodies_;
	}
	int Port() const {
		return port_;
	}

	std::function<double(const std::string &question)> yes = [](const std::string &) {
		return 0.9;
	};
	std::atomic<int> hits {0};
	std::atomic<int> peak {0};
	std::atomic<int> rejected {0};

private:
	void Handle(const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
		hits++;
		const int now = ++inflight_;
		int seen = peak.load();
		while (now > seen && !peak.compare_exchange_weak(seen, now)) {
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms_));
		--inflight_;
		auto *doc = yyjson_read(req.body.data(), req.body.size(), 0);
		auto *root = yyjson_doc_get_root(doc);
		auto *state_v = yyjson_obj_get(root, "state");
		const std::string state = yyjson_is_str(state_v) ? yyjson_get_str(state_v) : "";
		auto *out = yyjson_mut_doc_new(nullptr);
		auto *out_root = yyjson_mut_obj(out);
		yyjson_mut_doc_set_root(out, out_root);
		yyjson_mut_obj_add_str(out, out_root, "model", "capped");
		auto *answers = yyjson_mut_obj(out);
		yyjson_mut_obj_add_val(out, out_root, "answers", answers);
		bool ok = true;
		size_t qi, qn;
		yyjson_val *id, *q;
		yyjson_obj_foreach(yyjson_obj_get(root, "questions"), qi, qn, id, q) {
			auto *answer = yyjson_mut_obj(out);
			auto *criteria = yyjson_obj_get(q, "criteria");
			if (!yyjson_is_obj(criteria)) {
				yyjson_mut_obj_add_str(out, answer, "type", "noul");
				yyjson_mut_obj_add_real(out, answer, "noul", yes(yyjson_get_str(id)));
			} else {
				const size_t n = yyjson_obj_size(criteria);
				{
					std::lock_guard<std::mutex> guard(lock_);
					sizes_.insert(n);
				}
				ok = ok && n >= 2 && n <= cap_;
				std::vector<std::pair<std::string, double>> weights;
				double sum = 0.0;
				size_t oi, on;
				yyjson_val *option, *unused;
				yyjson_obj_foreach(criteria, oi, on, option, unused) {
					const std::string name = yyjson_get_str(option);
					weights.emplace_back(name, weight_(state, yyjson_get_str(id), name));
					sum += weights.back().second;
				}
				auto *probabilities = yyjson_mut_obj(out);
				size_t best = 0;
				for (size_t i = 0; i < weights.size(); i++) {
					best = weights[i].second > weights[best].second ? i : best;
					yyjson_mut_obj_add(probabilities, yyjson_mut_strcpy(out, weights[i].first.c_str()),
					                   yyjson_mut_real(out, weights[i].second / sum));
				}
				yyjson_mut_obj_add_str(out, answer, "type", "choice");
				yyjson_mut_obj_add_strcpy(out, answer, "choice", weights.empty() ? "" : weights[best].first.c_str());
				yyjson_mut_obj_add_val(out, answer, "probabilities", probabilities);
			}
			yyjson_mut_obj_add(answers, yyjson_mut_strcpy(out, yyjson_get_str(id)), answer);
		}
		{
			std::lock_guard<std::mutex> guard(lock_);
			bodies_.push_back(req.body);
		}
		if (ok) {
			char *raw = yyjson_mut_write(out, 0, nullptr);
			res.set_content(raw, "application/json");
			free(raw);
		} else {
			rejected++;
			res.status = 422;
			res.set_content(R"({"detail":"a choice question takes 2 to )" + std::to_string(cap_) + R"( options"})",
			                "application/json");
		}
		yyjson_mut_doc_free(out);
		yyjson_doc_free(doc);
	}

	WeightFn weight_;
	size_t cap_;
	int delay_ms_;
	duckdb_httplib_openssl::Server svr_;
	std::thread thread_;
	std::atomic<int> inflight_ {0};
	std::mutex lock_;
	std::multiset<size_t> sizes_;
	std::vector<std::string> bodies_;
	int port_ = 0;
};

struct Fixture {
	DuckDB db;
	Connection con;
	Fixture() : db(nullptr), con(db) {
		db.LoadStaticExtension<AnofoxDecideExtension>();
		Run("SET anofox_decide_allow_remote = true");
		Run("CREATE SECRET (TYPE anofox_decide, API_KEY 'test-key', SCOPE '127.0.0.1')");
	}
	decltype(std::declval<Connection &>().Query(string())) Run(const string &sql) {
		auto result = con.Query(sql);
		if (result->HasError()) {
			FAIL("query failed: " << result->GetError() << "\n" << sql);
		}
		return result;
	}
	string Text(const string &sql) {
		auto result = Run(sql);
		REQUIRE(result->RowCount() == 1);
		return duckdb_compat::ResultValue(*result, 0, 0).ToString();
	}
	// A generic System One server that says it takes 20 options.
	void Register(CappedServer &server, const string &id = "capped", const string &provider = "systemone",
	              const string &extra = ", 'max_options': '20'") {
		Run("SELECT decide_register_model('" + id + "', '" + provider + "', MAP {'endpoint': 'http://127.0.0.1:" +
		    std::to_string(server.Port()) + "'" + extra + "})");
	}
	DecideModelEntry Entry(const string &id) {
		return DecideRegistry::Get(*con.context)->Lookup(id);
	}
};

vector<string> Options(idx_t n) {
	vector<string> out;
	for (idx_t i = 0; i < n; i++) {
		out.push_back("opt" + std::to_string(i));
	}
	return out;
}

// Prefers options that contain `best`, then those that contain `second`.
CappedServer::WeightFn Prefer(const std::string &best, const std::string &second = "\x01") {
	return [best, second](const std::string &, const std::string &, const std::string &option) {
		return option.find(best) != std::string::npos ? 20.0 : (option.find(second) != std::string::npos ? 4.0 : 0.1);
	};
}

} // namespace

TEST_CASE("DecideMaxOptions follows the model profile", "[anofox_decide][tournament]") {
	auto entry = [](const string &provider, const string &profile = "julia-1") {
		DecideModelEntry e;
		e.provider = provider;
		e.profile = profile;
		return e;
	};
	CHECK(DecideMaxOptions(entry("local", "laya")) == 20);
	CHECK(DecideMaxOptions(entry("local", "julia-1")) == 20);
	CHECK(DecideMaxOptions(entry("local", "julia-2")) == 255);
	CHECK(DecideMaxOptions(entry("strands")) == 24);
	CHECK(DecideMaxOptions(entry("stub")) == 255);
	for (auto &provider : DecideRemoteProviderNames()) {
		INFO(provider);
		CHECK(DecideMaxOptions(entry(provider)) == (provider == "strands" ? 24 : 255));
	}
	auto own = entry("systemone");
	own.max_options = 7;
	CHECK(DecideMaxOptions(own) == 7);
}

TEST_CASE("tournament groups are even and never hold a single option", "[anofox_decide][tournament]") {
	CHECK(DecideTournamentGroupSizes(20, 20) == vector<idx_t>({20}));
	CHECK(DecideTournamentGroupSizes(21, 20) == vector<idx_t>({11, 10}));
	CHECK(DecideTournamentGroupSizes(25, 24) == vector<idx_t>({13, 12}));
	CHECK(DecideTournamentGroupSizes(41, 20) == vector<idx_t>({14, 14, 13}));
	CHECK(DecideTournamentGroupSizes(49, 20) == vector<idx_t>({17, 16, 16}));
	idx_t wrong = 0;
	for (idx_t cap = 2; cap <= 30; cap++) {
		for (idx_t n = 2; n <= 700; n++) {
			idx_t sum = 0;
			for (auto size : DecideTournamentGroupSizes(n, cap)) {
				wrong += size < 2 && !(cap == 2) ? 1 : 0;
				wrong += size > cap || size == 0 ? 1 : 0;
				sum += size;
			}
			wrong += sum != n ? 1 : 0;
		}
	}
	CHECK(wrong == 0);
	CHECK_THROWS(DecideTournamentGroupSizes(5, 1));
}

TEST_CASE("DecideChooseTournament finds the winner wherever it is, within the option limit",
          "[anofox_decide][tournament]") {
	struct Case {
		idx_t n;
		std::vector<size_t> sizes;
	};
	for (auto &c : std::vector<Case> {{2, {2}},
	                                  {20, {20}},
	                                  {21, {2, 10, 11}},
	                                  {25, {2, 12, 13}},
	                                  {41, {3, 13, 14, 14}},
	                                  {49, {3, 16, 16, 17}}}) {
		for (idx_t target : {idx_t(0), c.n / 2, c.n - 1}) {
			const string best = "opt" + std::to_string(target);
			// Exact match: "opt1" must not prefer "opt10".
			CappedServer server([&](const std::string &, const std::string &, const std::string &option) {
				return option == best ? 19.0 : 1.0;
			});
			Fixture fx;
			fx.Register(server, "m", "systemone", "");
			INFO("n=" << c.n << " target=" << target);
			auto result = DecideChooseTournament(*fx.con.context, fx.Entry("m"), "state", "Which one?", Options(c.n), false,
			                                     "test", 20);
			CHECK(result.winner == target);
			CHECK(result.choice == best);
			CHECK_FALSE(result.refused);
			CHECK_FALSE(result.failed);
			CHECK(server.rejected == 0);
			CHECK(server.Sizes() == c.sizes);
			// The numbers are those of the last round.
			const double rest = static_cast<double>(result.finalists.size() - 1);
			CHECK(result.confidence == Approx(19.0 / (19.0 + rest)));
			CHECK(result.margin == Approx(18.0 / (19.0 + rest)));
			CHECK(result.probabilities.size() == result.finalists.size());
			CHECK(result.probabilities[best] == Approx(result.confidence));
			REQUIRE(result.runner_up != DConstants::INVALID_INDEX);
			CHECK(result.runner_up != target);
		}
	}
}

TEST_CASE("the groups of a round go out together; two rounds of groups for 401 options", "[anofox_decide][tournament]") {
	CappedServer server([](const std::string &, const std::string &, const std::string &option) {
		return option == "opt400" ? 19.0 : 1.0;
	}, 20, kHoldMs);
	Fixture fx;
	fx.Register(server);
	auto result = DecideChooseTournament(*fx.con.context, fx.Entry("capped"), "state", "Which one?", Options(401), false, "test");
	CHECK(result.choice == "opt400");
	CHECK(server.rejected == 0);
	CHECK(server.hits == 21 + 2 + 1); // 401 -> 21 groups -> 21 winners -> 2 groups -> 2 finalists
	CHECK(server.peak > 1);
}

TEST_CASE("advance keeps the runners-up of one group in the final", "[anofox_decide][tournament]") {
	// opt1 and opt2 are in the same group, so a single winner per group would lose opt2.
	CappedServer server([](const std::string &, const std::string &, const std::string &option) {
		return option == "opt1" ? 10.0 : (option == "opt2" ? 8.0 : 0.01);
	});
	Fixture fx;
	fx.Register(server);
	DecideTournament t;
	t.entry = fx.Entry("capped");
	t.instruction = "Which one?";
	t.state = "state";
	t.options = Options(45);
	for (idx_t advance : {1, 2, 10, 50}) { // 50 is cut to half of the limit, so rounds still shrink
		t.advance = advance;
		auto result = DecideRunTournaments(*fx.con.context, {t, t}, "test")[1];
		INFO("advance=" << advance);
		CHECK(result.choice == "opt1");
		REQUIRE(result.runner_up != DConstants::INVALID_INDEX);
		CHECK((t.options[result.runner_up] == "opt2") == (advance > 1));
	}
	CHECK(server.rejected == 0);
}

TEST_CASE("tournaments: one option needs no call, unknown and refused answers are reported", "[anofox_decide][tournament]") {
	Fixture fx;
	{
		CappedServer server(Prefer("opt"));
		fx.Register(server, "ok");
		auto result = DecideChooseTournament(*fx.con.context, fx.Entry("ok"), "s", "i", {"only"}, false, "test");
		CHECK(result.winner == 0);
		CHECK(result.choice == "only");
		CHECK(result.confidence == 1.0);
		CHECK(server.hits == 0);
	}
	// OpenAI Decisions wire: a refusal of the group that offers opt0; a chosen option always comes from the list.
	duckdb_httplib_openssl::Server svr;
	std::atomic<bool> refuse {true};
	svr.Post("/v1/decisions", [&](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
		if (refuse && req.body.find("\"opt0\"") != std::string::npos) {
			res.set_content(R"({"model":"m","answers":[{"name":"choice","type":"refusal"}]})", "application/json");
			return;
		}
		const auto at = req.body.find("\"value\":\"") + 9;
		const auto first = req.body.substr(at, req.body.find('"', at) - at);
		res.set_content(R"({"model":"m","answers":[{"name":"choice","type":"choice","choice":")" + first +
		                    R"(","probabilities":[{"value":")" + first + R"(","probability":1.0}]}]})",
		                "application/json");
	});
	// System One wire: names an option that was not on offer.
	svr.Post("/v1/systemone", [&](const duckdb_httplib_openssl::Request &, duckdb_httplib_openssl::Response &res) {
		res.set_content(R"({"answers":{"choice":{"type":"choice","choice":"bogus","probabilities":{"bogus":1.0}}}})",
		                "application/json");
	});
	const int port = svr.bind_to_any_port("127.0.0.1");
	struct Listener { // joins on every way out, so that a throwing query fails the test instead of terminating
		duckdb_httplib_openssl::Server &svr;
		std::thread thread;
		explicit Listener(duckdb_httplib_openssl::Server &svr_p)
		    : svr(svr_p), thread([this]() { svr.listen_after_bind(); }) {
			svr.wait_until_ready();
		}
		~Listener() {
			svr.stop();
			thread.join();
		}
	} listener(svr);
	const string endpoint = "MAP {'endpoint': 'http://127.0.0.1:" + std::to_string(port) + "'})";
	fx.Run("SELECT decide_register_model('refuser', 'openai', " + endpoint);
	fx.Run("SELECT decide_register_model('bogus', 'systemone', " + endpoint);
	auto &context = *fx.con.context;
	auto early = DecideChooseTournament(context, fx.Entry("refuser"), "s", "i", Options(21), false, "test", 20);
	auto last = DecideChooseTournament(context, fx.Entry("refuser"), "s", "i", Options(5), false, "test", 20);
	refuse = false;
	auto fine = DecideChooseTournament(context, fx.Entry("refuser"), "s", "i", Options(21), false, "test", 20);
	// The provider layer rejects an option that was not on offer, in a group as in a single call.
	for (idx_t n : {21, 5}) {
		CHECK_THROWS_WITH(DecideChooseTournament(context, fx.Entry("bogus"), "s", "i", Options(n), false, "test", 20),
		                  Contains("names option 'bogus', which was not requested"));
	}
	CHECK((early.refused && early.failed && early.winner == DConstants::INVALID_INDEX));
	CHECK((last.refused && !last.failed && last.winner == DConstants::INVALID_INDEX));
	CHECK((!fine.refused && !fine.failed && fine.winner == 0));
}

TEST_CASE("the max_options register option is validated", "[anofox_decide][tournament]") {
	Fixture fx;
	for (string bad : {"1", "256", "0", "-3", "abc", "20.5", ""}) {
		auto result = fx.con.Query("SELECT decide_register_model('bad', 'systemone', MAP {'endpoint': 'http://127.0.0.1:1', "
		                           "'max_options': '" + bad + "'})");
		INFO("max_options '" << bad << "'");
		if (bad.empty()) { // like the other options: empty is the default
			CHECK_FALSE(result->HasError());
			CHECK(DecideMaxOptions(fx.Entry("bad")) == 255);
			fx.Run("SELECT decide_unregister_model('bad')");
			continue;
		}
		REQUIRE(result->HasError());
		CHECK_THAT(result->GetError(), Contains("max_options") && Contains("2 to 255") && Contains("Fix:"));
	}
	fx.Run("SELECT decide_register_model('good', 'systemone', MAP {'endpoint': 'http://127.0.0.1:1', 'max_options': '12'})");
	CHECK(DecideMaxOptions(fx.Entry("good")) == 12);
	auto local = fx.con.Query("SELECT decide_register_model('l', 'stub', MAP {'max_options': '12'})");
	REQUIRE(local->HasError());
	CHECK_THAT(local->GetError(), Contains("only applies to remote providers"));
}

TEST_CASE("decide_sql selects among more tables than one question may carry", "[anofox_decide][tournament][decide_sql]") {
	for (int n : {21, 25, 49}) {
		CappedServer server(Prefer("zz_target"), 20, kHoldMs);
		Fixture fx;
		fx.Register(server);
		for (int i = 0; i + 1 < n; i++) {
			fx.Run("CREATE TABLE t" + std::to_string(i) + " (id INTEGER, v DOUBLE)");
		}
		fx.Run("CREATE TABLE zz_target (id INTEGER, v DOUBLE)"); // the leftover of a fixed-stride split
		DecideSqlOptions opts;
		opts.prompt = "how many are there";
		opts.model = "capped";
		opts.verify = false;
		auto res = ExecuteDecideSql(*fx.con.context, opts);
		INFO("tables=" << n << " status=" << res.status << " clarification=" << res.clarification << " sql=" << res.sql);
		CHECK_THAT(res.sql, Contains("zz_target"));
		CHECK(server.rejected == 0);
		CHECK(server.peak > 1);
	}
}

TEST_CASE("decide_sql selects a table with the default strands limit", "[anofox_decide][tournament][decide_sql]") {
	CappedServer server(Prefer("zz_target"), 24);
	Fixture fx;
	fx.Register(server, "local-server", "strands", "");
	for (int i = 0; i < 24; i++) {
		fx.Run("CREATE TABLE t" + std::to_string(i) + " (id INTEGER, v DOUBLE)");
	}
	fx.Run("CREATE TABLE zz_target (id INTEGER, v DOUBLE)");
	DecideSqlOptions opts;
	opts.prompt = "how many are there";
	opts.model = "local-server";
	opts.verify = false;
	auto res = ExecuteDecideSql(*fx.con.context, opts);
	CHECK_THAT(res.sql, Contains("zz_target"));
	CHECK(server.rejected == 0);
}

TEST_CASE("the in-process engine takes wide catalogs, slots and targets", "[anofox_decide][tournament][decide_sql]") {
	Fixture fx;
	fx.Run("SELECT decide_register_model('tiny', 'local', 'test/fixtures/julia1_tiny.onnx', "
	       "'test/fixtures/tiny_tokenizer.json')");
	string columns;
	for (int i = 0; i < 25; i++) {
		fx.Run("CREATE TABLE t" + std::to_string(i) + " (id INTEGER, v DOUBLE)");
		columns += (i ? ", c" : "c") + std::to_string(i) + " VARCHAR";
	}
	fx.Run("CREATE TABLE src (a VARCHAR, b VARCHAR)");
	fx.Run("INSERT INTO src VALUES ('x', 'y')");
	fx.Run("CREATE TABLE wide (" + columns + ")");
	// Random weights: only that every question is accepted matters here. The token budget of a question is another limit,
	// which the tiny vocabulary reaches early.
	fx.Run("SET anofox_decide_on_truncate = 'ignore'");
	DecideSqlOptions opts;
	opts.prompt = "how many are there";
	opts.model = "tiny";
	opts.verify = false;
	CHECK_NOTHROW(ExecuteDecideSql(*fx.con.context, opts));
	fx.Run("SELECT * FROM decide_map_columns('src', 'wide', model := 'tiny')");
	fx.Run("CREATE TABLE tax AS SELECT i::VARCHAR AS id, NULL::VARCHAR AS parent_id, 'label ' || i AS label FROM range(25) r(i)");
	fx.Run("SELECT * FROM decide_classify_tree('src', 'a', 'tax', model := 'tiny')");
	fx.Run("SELECT * FROM decide_plot('v by c', source := 'wide', model := 'tiny')");
	fx.Run("SELECT * FROM decide_compile_sql('SELECT count(*) FROM wide WHERE DECIDE ''sounds angry''', model := 'tiny')");
}

TEST_CASE("CHOOSE, PARTS and slots take more candidates than one question may carry",
          "[anofox_decide][tournament][decide_sql]") {
	CappedServer server(Prefer("target"));
	Fixture fx;
	fx.Register(server);
	string columns;
	string choices;
	DecideSqlOptions choose;
	DecideSqlOptions parts;
	for (int i = 0; i < 25; i++) {
		const string name = i == 24 ? "target" : "c" + std::to_string(i);
		columns += (i ? ", " : "") + name + " DOUBLE";
		choices += (i ? ", " : "") + name;
	}
	fx.Run("CREATE TABLE wide (" + columns + ")");
	for (int i = 0; i < 25; i++) {
		const string name = i == 24 ? "target" : "c" + std::to_string(i);
		DecideSqlNamedTemplate tpl;
		tpl.name = name;
		tpl.sql = "SELECT sum(" + name + ") FROM wide";
		choose.templates.push_back(tpl);
		if (i % 2 == 0) { // 13 parts: composition takes at most 16
			DecideSqlTemplatePart part;
			part.name = name;
			part.sql = "SELECT " + name + " FROM wide";
			parts.parts.push_back(part);
		}
	}
	for (auto *opts : {&choose, &parts}) {
		opts->prompt = "please report it";
		opts->model = "capped";
		opts->verify = false;
	}
	auto routed = ExecuteDecideSql(*fx.con.context, choose);
	INFO(routed.status << " " << routed.clarification << routed.bind_error);
	CHECK(routed.status == "ok");
	CHECK_THAT(routed.sql, Contains("target"));
	CHECK(server.rejected == 0);
	CHECK(server.Sizes() == std::vector<size_t>({2, 12, 13}));

	{
		int primary_options = 0;
		std::mutex lock;
		CappedServer narrow(
		    [&](const std::string &, const std::string &question, const std::string &option) {
			    std::lock_guard<std::mutex> guard(lock);
			    primary_options += question == "primary_part" ? 1 : 0;
			    return option.find("target") != std::string::npos || option.find("sum") != std::string::npos ? 20.0 : 0.1;
		    },
		    5);
		narrow.yes = [](const std::string &question) {
			return question == "part_target" ? 0.9 : 0.01;
		};
		fx.Register(narrow, "narrow", "systemone", ", 'max_options': '5'");
		parts.model = "narrow";
		auto composed = ExecuteDecideSql(*fx.con.context, parts);
		INFO(composed.status << " " << composed.clarification << composed.bind_error);
		CHECK_THAT(composed.sql, Contains("target"));
		CHECK(narrow.rejected == 0);
		CHECK(primary_options == 5 + 4 + 4 + 3); // three groups, then their winners
	}

	server.Reset();
	DecideSqlOptions slot;
	slot.prompt = "please report it";
	slot.model = "capped";
	slot.verify = false;
	slot.template_sql = "SELECT sum(?pick[" + choices + "]) FROM wide";
	auto filled = ExecuteDecideSql(*fx.con.context, slot);
	INFO(filled.status << " " << filled.clarification << filled.bind_error);
	CHECK(filled.status == "ok");
	CHECK_THAT(filled.sql, Contains("sum(\"target\")"));
	CHECK(server.rejected == 0);
	CHECK(server.Sizes() == std::vector<size_t>({2, 12, 13}));
}

TEST_CASE("a single part and a single column ask no question with one option", "[anofox_decide][tournament][decide_sql]") {
	std::mutex lock;
	std::set<std::string> asked;
	CappedServer server([&](const std::string &, const std::string &question, const std::string &) {
		std::lock_guard<std::mutex> guard(lock);
		asked.insert(question);
		return 1.0;
	});
	Fixture fx;
	fx.Register(server);
	fx.Run("CREATE TABLE notes (body VARCHAR)");
	DecideSqlOptions opts;
	DecideSqlTemplatePart part;
	part.name = "notes";
	part.sql = "SELECT count(*) AS n FROM notes";
	opts.parts.push_back(part);
	opts.prompt = "how many notes";
	opts.model = "capped";
	opts.verify = false;
	CHECK_NOTHROW(ExecuteDecideSql(*fx.con.context, opts));
	CHECK(server.hits > 0);
	CHECK(asked.count("primary_part") == 0);
	server.Reset();
	CHECK_THAT(fx.Text("SELECT sql FROM decide_compile_sql('SELECT count(*) FROM notes WHERE DECIDE ''sounds angry''', "
	                   "model := 'capped')"),
	           Contains("body"));
	CHECK(server.rejected == 0);
	CHECK(server.Sizes().empty()); // one text column: nothing to choose
}

TEST_CASE("inline DECIDE and decide_plot choose among wide sources", "[anofox_decide][tournament]") {
	CappedServer server(Prefer("target"));
	Fixture fx;
	fx.Register(server);
	string text_columns = "c0 VARCHAR";
	string numbers = "day DATE, c0 DOUBLE";
	for (int i = 1; i < 25; i++) {
		const string name = i == 24 ? "target" : "c" + std::to_string(i);
		text_columns += ", " + name + " VARCHAR";
		numbers += ", " + name + " DOUBLE";
	}
	fx.Run("CREATE TABLE tickets (" + text_columns + ")");
	const auto sql = fx.Text("SELECT sql FROM decide_compile_sql('SELECT count(*) FROM tickets WHERE DECIDE ''sounds angry''', "
	                         "model := 'capped')");
	CHECK_THAT(sql, Contains("target"));
	CHECK(server.rejected == 0);
	CHECK(server.Sizes() == std::vector<size_t>({2, 13, 13})); // 25 columns and the whole row

	server.Reset();
	fx.Run("CREATE TABLE metrics (" + numbers + ")");
	fx.Run("INSERT INTO metrics (day, c0, target) VALUES ('2026-01-01', 1, 2), ('2026-01-02', 3, 4)");
	CHECK(fx.Text("SELECT encodings::VARCHAR FROM decide_plot('it over time', source := 'metrics', model := 'capped')")
	          .find("target") != string::npos);
	CHECK(server.rejected == 0);
}

TEST_CASE("decide_map maps onto targets with more columns than one question may carry",
          "[anofox_decide][tournament][decide_map]") {
	for (int n : {19, 20, 25, 60}) {
		// Both sources prefer 'amount'; 'net' wants it more, so the 1:1 assignment needs the second choice of 'gross'.
		CappedServer server([](const std::string &state, const std::string &, const std::string &option) {
			const bool net = state.find("'net'") != std::string::npos;
			if (option == "amount") {
				return net ? 50.0 : 20.0;
			}
			if (option == "total") {
				return net ? 0.1 : 18.0;
			}
			return 0.01;
		});
		Fixture fx;
		fx.Register(server);
		string columns = "amount VARCHAR, total VARCHAR"; // neighbours, so they share a group
		for (int i = 2; i < n; i++) {
			columns += ", c" + std::to_string(i) + " VARCHAR";
		}
		fx.Run("CREATE TABLE target_tbl (" + columns + ")");
		fx.Run("CREATE TABLE src AS SELECT 'a' AS net, 'b' AS gross");
		INFO("targets=" << n);
		auto res = fx.Run("SELECT source_col, target_col FROM decide_map_columns('src', 'target_tbl', min_confidence := 0.4, "
		                  "model := 'capped') WHERE source_col IS NOT NULL ORDER BY 1");
		REQUIRE(res->RowCount() == 2);
		CHECK(duckdb_compat::ResultValue(*res, 1, 0).ToString() == "total");
		CHECK(duckdb_compat::ResultValue(*res, 1, 1).ToString() == "amount");
		CHECK(server.rejected == 0);
		CHECK(server.Sizes().back() <= 20);
	}
}

TEST_CASE("decide_classify_tree takes nodes with more children than one question may carry",
          "[anofox_decide][tournament][decide_taxonomy]") {
	for (int n : {21, 25, 49}) {
		CappedServer server(Prefer("best", "second"), 20, kHoldMs);
		Fixture fx;
		fx.Register(server);
		// 'best' and 'second' are neighbours: the beam needs both of them out of one group.
		fx.Run("CREATE TABLE tax AS SELECT i::VARCHAR AS id, NULL::VARCHAR AS parent_id, CASE i WHEN 0 THEN 'best' WHEN 1 "
		       "THEN 'second' ELSE 'label ' || i END AS label FROM range(" + std::to_string(n) + ") r(i)");
		fx.Run("CREATE TABLE docs AS SELECT i AS id, 'text ' || (i % 3) AS body FROM range(30) r(i)");
		INFO("children=" << n);
		auto res = fx.Run("SELECT count(*), min(path), max(path), min(runner_up_path), max(runner_up_path) FROM "
		                  "decide_classify_tree('docs', 'body', 'tax', beam_width := 2, model := 'capped')");
		CHECK(duckdb_compat::ResultValue(*res, 0, 0).GetValue<int64_t>() == 30);
		CHECK(duckdb_compat::ResultValue(*res, 1, 0).ToString() == "best");
		CHECK(duckdb_compat::ResultValue(*res, 2, 0).ToString() == "best");
		CHECK(duckdb_compat::ResultValue(*res, 3, 0).ToString() == "second");
		CHECK(duckdb_compat::ResultValue(*res, 4, 0).ToString() == "second");
		CHECK(server.rejected == 0);
		CHECK(server.hits == 3 * (n <= 40 ? 3 : 4)); // three distinct texts: the groups of the round, then the final
		CHECK(server.peak > 1);
	}
}

TEST_CASE("decide_map with sample_rows := 0 sends names and types, never a value", "[anofox_decide][tournament][decide_map]") {
	CappedServer server(Prefer("amount"));
	Fixture fx;
	fx.Register(server);
	fx.Run("CREATE TABLE target_tbl (amount DOUBLE, note VARCHAR)");
	fx.Run("CREATE TABLE src AS SELECT 4711.25::DOUBLE AS betrag, 'topsecret' AS bemerkung");
	const auto leaks = [&]() {
		idx_t found = 0;
		for (auto &body : server.Bodies()) {
			CHECK_THAT(body, Contains("betrag") || Contains("bemerkung"));
			found += body.find("4711.25") != string::npos || body.find("topsecret") != string::npos ? 1 : 0;
		}
		return found;
	};
	const string call = "FROM decide_map_columns('src', 'target_tbl', model := 'capped', sample_rows := ";
	CHECK(fx.Text("SELECT count(sample_preview) " + call + "0)") == "0");
	CHECK(server.hits > 0);
	CHECK(leaks() == 0);
	CHECK(fx.Text("SELECT target_col " + call + "0) WHERE source_col = 'betrag'") == "amount");
	server.Reset();
	fx.Run("SELECT * " + call + "1)");
	CHECK(leaks() > 0); // the check above can see a value
}
