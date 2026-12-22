// Chunk-level dispatch against a REAL HTTP server on loopback: how many requests a query sends, how many
// are in flight at once, how many connections are used, and that results stay in row order. The server
// sleeps per request, so concurrency shows up as wall time as well.
#include "catch.hpp"
#include "anofox_decide_extension.hpp"
#include "decide_errors.hpp"
#include "decide_remote.hpp"

#include "duckdb.hpp"
#include "duckdb_compat.hpp"

#define CPPHTTPLIB_OPENSSL_SUPPORT
#include "httplib.hpp"

#include <atomic>
#include <chrono>
#include <mutex>
#include <set>
#include <thread>

using namespace duckdb;
using namespace duckdb::anofox;
using Catch::Matchers::Contains;

namespace {

// Answers every question the tests ask (ids q, a, b) as a binary decision: 0.9 for texts that mention a
// refund, 0.1 otherwise. A text containing FAIL gets HTTP 422; the first `rate_limited` requests get 429.
class ConcurrencyServer {
public:
	explicit ConcurrencyServer(int delay_ms = 100, int rate_limited = 0) : delay_ms(delay_ms), rate_limited(rate_limited) {
		svr.Post("/v1/systemone", [this](const duckdb_httplib_openssl::Request &req, duckdb_httplib_openssl::Response &res) {
			const int hit = ++hits;
			{
				std::lock_guard<std::mutex> guard(lock);
				ports.insert(req.remote_port);
			}
			const int now = ++inflight;
			int seen = peak.load();
			while (now > seen && !peak.compare_exchange_weak(seen, now)) {
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(this->delay_ms));
			--inflight;
			if (hit <= this->rate_limited) {
				res.status = 429;
				res.set_header("Retry-After", retry_after);
				res.set_content(R"({"error":{"message":"slow down","type":"rate_limit_error"}})", "application/json");
				return;
			}
			if (req.body.find("FAIL") != std::string::npos) {
				res.status = 422;
				res.set_content(R"({"detail":"cannot score this"})", "application/json");
				return;
			}
			const std::string p = req.body.find("wants a refund") != std::string::npos ? "0.9" : "0.1";
			std::string answers;
			for (auto id : {"q", "a", "b"}) {
				answers += std::string(answers.empty() ? "" : ",") + "\"" + id + "\":{\"type\":\"noul\",\"noul\":" + p + "}";
			}
			res.set_content("{\"model\":\"m\",\"answers\":{" + answers + "}}", "application/json");
		});
		port = svr.bind_to_any_port("127.0.0.1");
		thread = std::thread([this]() { svr.listen_after_bind(); });
		svr.wait_until_ready();
	}
	~ConcurrencyServer() {
		svr.stop();
		thread.join();
	}
	size_t Connections() {
		std::lock_guard<std::mutex> guard(lock);
		return ports.size();
	}
	int delay_ms;
	int rate_limited;
	std::string retry_after = "0"; // of the 429s; set it before the first request
	duckdb_httplib_openssl::Server svr;
	std::thread thread;
	std::atomic<int> hits {0};
	std::atomic<int> inflight {0};
	std::atomic<int> peak {0};
	std::mutex lock;
	std::set<int> ports;
	int port = 0;
};

struct Session {
	DuckDB db;
	Connection con;
	Session(ConcurrencyServer &server, const char *provider) : db(nullptr), con(db) {
		db.LoadStaticExtension<AnofoxDecideExtension>();
		Run("SET threads = 1");
		Run("SET anofox_decide_allow_remote = true");
		Run("CREATE SECRET (TYPE anofox_decide, API_KEY 'test-key', SCOPE '127.0.0.1')");
		Run(string("SELECT decide_register_model('m', '") + provider + "', MAP {'endpoint': 'http://127.0.0.1:" +
		    std::to_string(server.port) + "'})");
	}
	// Connection::Query returns MaterializedQueryResult on 1.x, QueryResult on 2.0; both have RowCount().
	decltype(std::declval<Connection &>().Query(string())) Run(const string &sql) {
		auto result = con.Query(sql);
		if (result->HasError()) {
			FAIL("query failed: " << result->GetError() << "\n" << sql);
		}
		return result;
	}
	// The error message of a query that must fail ("" when it succeeds).
	string Error(const string &sql) {
		auto result = con.Query(sql);
		return result->HasError() ? result->GetErrorObject().RawMessage() : string();
	}
};

// n rows: odd ids have a refund in their text, every text is distinct unless `distinct` is smaller.
string Tickets(int n, int distinct) {
	return "(SELECT i AS id, 'ticket ' || (i % " + std::to_string(distinct) + ") || CASE WHEN (i % " +
	       std::to_string(distinct) + ") % 2 = 1 THEN ' wants a refund' ELSE ' says thanks' END AS text FROM range(" +
	       std::to_string(n) + ") t(i))";
}

double Seconds(std::chrono::steady_clock::time_point since) {
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

} // namespace

TEST_CASE("rows of one chunk are sent concurrently, within the limit, in row order", "[anofox_decide][concurrency]") {
	ConcurrencyServer server(100);
	Session s(server, "systemone");
	s.Run("SET anofox_decide_max_concurrency = 4");
	const auto start = std::chrono::steady_clock::now();
	auto result = s.Run("SELECT id, decide_probability(text, 'A refund is requested.', model := 'm') > 0.5 AS refund "
	                    "FROM " + Tickets(40, 40) + " ORDER BY id");
	const double took = Seconds(start);
	REQUIRE(result->RowCount() == 40);
	for (idx_t i = 0; i < 40; i++) {
		REQUIRE(duckdb_compat::ResultValue(*result, 0, i).GetValue<int64_t>() == (int64_t)i);
		REQUIRE(duckdb_compat::ResultValue(*result, 1, i).GetValue<bool>() == (i % 2 == 1)); // each row got its own answer
	}
	REQUIRE(server.hits == 40);
	REQUIRE(server.peak <= 4);
	REQUIRE(server.peak >= 2);
	REQUIRE(took < 3.0); // sequentially 40 x 100 ms = 4 s; 4 workers need about 1 s
	// Keep-alive: at most one connection per worker, not one per request.
	REQUIRE(server.Connections() <= 4);
}

TEST_CASE("a limit of 1 sends the requests one after another", "[anofox_decide][concurrency]") {
	ConcurrencyServer server(20);
	Session s(server, "systemone");
	s.Run("SET anofox_decide_max_concurrency = 1");
	s.Run("SELECT count(decide_probability(text, 'A refund is requested.', model := 'm')) FROM " + Tickets(12, 12));
	REQUIRE(server.hits == 12);
	REQUIRE(server.peak == 1);
	REQUIRE(server.Connections() == 1);
}

TEST_CASE("the limit holds for the endpoint, across concurrent queries and databases of the process",
          "[anofox_decide][concurrency]") {
	// Two databases (as two parallel DuckDB threads or two notebooks would) score at the same time against the
	// same endpoint with the same key. Each alone may send 2 at a time; together they must not exceed 2 either,
	// because the limit stands for what the provider accepts. Before the shared gate the peak was 4.
	ConcurrencyServer server(100);
	Session a(server, "systemone");
	Session b(server, "systemone");
	a.Run("SET anofox_decide_max_concurrency = 2");
	b.Run("SET anofox_decide_max_concurrency = 2");
	const string sql =
	    "SELECT count(decide_probability(text, 'A refund is requested.', model := 'm')) FROM " + Tickets(16, 16);
	string error_a, error_b;
	std::thread ta([&]() {
		auto r = a.con.Query(sql);
		error_a = r->HasError() ? r->GetError() : "";
	});
	std::thread tb([&]() {
		auto r = b.con.Query(sql);
		error_b = r->HasError() ? r->GetError() : "";
	});
	ta.join();
	tb.join();
	REQUIRE(error_a.empty());
	REQUIRE(error_b.empty());
	REQUIRE(server.hits == 32);
	REQUIRE(server.peak <= 2);
	REQUIRE(server.peak >= 2);

	// The gate lives only while requests are in flight: a later query alone gets its full limit again.
	server.peak = 0;
	a.Run("SET anofox_decide_max_concurrency = 4");
	a.Run("SELECT count(decide_probability(text, 'Thanks are given.', model := 'm')) FROM " + Tickets(16, 16));
	REQUIRE(server.peak <= 4);
	REQUIRE(server.peak >= 3);
}

TEST_CASE("the default is automatic: 8 for hosted providers, 1 for the local strands server",
          "[anofox_decide][concurrency]") {
	{
		ConcurrencyServer server(100);
		Session s(server, "systemone");
		s.Run("SELECT count(decide_probability(text, 'A refund is requested.', model := 'm')) FROM " + Tickets(24, 24));
		REQUIRE(server.hits == 24);
		REQUIRE(server.peak > 1);
		REQUIRE(server.peak <= 8);
	}
	{
		ConcurrencyServer server(20);
		Session s(server, "strands");
		s.Run("SELECT count(decide_probability(text, 'A refund is requested.', model := 'm')) FROM " + Tickets(10, 10));
		REQUIRE(server.hits == 10);
		REQUIRE(server.peak == 1);
	}
}

TEST_CASE("identical rows in a chunk are sent once and share the answer", "[anofox_decide][concurrency]") {
	ConcurrencyServer server(20);
	Session s(server, "systemone");
	auto result = s.Run("SELECT id, decide_probability(text, 'A refund is requested.', model := 'm') AS p FROM " +
	                    Tickets(60, 6) + " ORDER BY id");
	REQUIRE(result->RowCount() == 60);
	REQUIRE(server.hits == 6); // 6 distinct texts
	for (idx_t i = 0; i < 60; i++) {
		REQUIRE(duckdb_compat::ResultValue(*result, 1, i).GetValue<double>() == Approx((i % 6) % 2 == 1 ? 0.9 : 0.1));
	}
	// The same text with a different question is a different request.
	server.hits = 0;
	s.Run("SELECT decide_probability('a refund', 'one?', model := 'm'), decide_probability('a refund', 'two?', model := 'm')");
	REQUIRE(server.hits == 2);
}

TEST_CASE("NULL rows cost no request and stay NULL", "[anofox_decide][concurrency]") {
	ConcurrencyServer server(10);
	Session s(server, "systemone");
	auto result = s.Run("SELECT decide_probability(t, 'A refund is requested.', model := 'm') FROM "
	                    "(VALUES ('a refund'), (NULL), ('thanks'), (NULL)) v(t)");
	REQUIRE(result->RowCount() == 4);
	REQUIRE(!duckdb_compat::ResultValue(*result, 0, 0).IsNull());
	REQUIRE(duckdb_compat::ResultValue(*result, 0, 1).IsNull());
	REQUIRE(!duckdb_compat::ResultValue(*result, 0, 2).IsNull());
	REQUIRE(duckdb_compat::ResultValue(*result, 0, 3).IsNull());
	REQUIRE(server.hits == 2);
}

TEST_CASE("the error of the first failing row is raised and later rows are not started", "[anofox_decide][concurrency]") {
	ConcurrencyServer server(30);
	Session s(server, "systemone");
	s.Run("SET anofox_decide_max_concurrency = 1");
	auto sql = string("SELECT decide_probability(t, 'A refund is requested.', model := 'm') FROM "
	                  "(VALUES ('ok one'), ('ok two'), ('please FAIL'), ('ok four'), ('ok five')) v(t)");
	auto msg = s.Error(sql);
	REQUIRE_THAT(msg, Contains("rejected the request (HTTP 422)"));
	REQUIRE_THAT(msg, Contains("cannot score this"));
	REQUIRE(server.hits == 3); // rows 4 and 5 were never sent
	// With several workers the same row decides the error.
	s.Run("SET anofox_decide_max_concurrency = 4");
	server.hits = 0;
	REQUIRE_THAT(s.Error(sql), Contains("cannot score this"));
	REQUIRE(server.hits <= 5);
}

TEST_CASE("a rate limit shrinks the window and the query still finishes", "[anofox_decide][concurrency]") {
	ConcurrencyServer server(20, /*rate_limited=*/4);
	Session s(server, "systemone");
	s.Run("SET anofox_decide_max_concurrency = 8");
	s.Run("SET anofox_decide_max_retries = 6");
	auto result = s.Run("SELECT count(*) FILTER (WHERE p IS NOT NULL) FROM (SELECT decide_probability(text, "
	                    "'A refund is requested.', model := 'm') AS p FROM " + Tickets(16, 16) + ")");
	REQUIRE(duckdb_compat::ResultValue(*result, 0, 0).GetValue<int64_t>() == 16);
	REQUIRE(server.hits == 16 + 4); // every 429 was retried once more
}

TEST_CASE("decide_table in a LATERAL join is correct, and sends one request per row, one at a time",
          "[anofox_decide][concurrency]") {
	// DuckDB gives an in-out function one row per call here, because it repeats the outer columns next to the
	// output, so this path cannot be concurrent; the scalar functions can (see the tests above). This pins both the result and that known limit.
	ConcurrencyServer server(10);
	Session s(server, "systemone");
	s.Run("SET anofox_decide_max_concurrency = 4");
	auto result = s.Run("SELECT t.id, dt.question_id, dt.probability > 0.5 AS yes FROM " + Tickets(12, 12) +
	                    " t, LATERAL (SELECT * FROM decide_table(t.text, "
	                    "'[{\"id\":\"a\",\"kind\":\"binary\",\"instruction\":\"x\"},{\"id\":\"b\",\"kind\":\"binary\","
	                    "\"instruction\":\"y\"}]', 'm')) dt ORDER BY t.id, dt.question_id");
	REQUIRE(result->RowCount() == 24); // two questions per ticket
	for (idx_t i = 0; i < 24; i++) {
		REQUIRE(duckdb_compat::ResultValue(*result, 0, i).GetValue<int64_t>() == (int64_t)(i / 2));
		REQUIRE(duckdb_compat::ResultValue(*result, 2, i).GetValue<bool>() == ((i / 2) % 2 == 1));
	}
	REQUIRE(server.hits == 12);
	REQUIRE(server.peak == 1);
}

TEST_CASE("decide_table scores an uncorrelated input chunk in one concurrent batch", "[anofox_decide][concurrency]") {
	// Nothing of the outer query is carried through here, so DuckDB hands over whole chunks.
	ConcurrencyServer server(50);
	Session s(server, "systemone");
	s.Run("SET anofox_decide_max_concurrency = 4");
	s.Run("CREATE TABLE tickets AS SELECT * FROM " + Tickets(24, 12));
	s.Run("INSERT INTO tickets VALUES (24, NULL)");
	const string questions = "'[{\"id\":\"a\",\"kind\":\"binary\",\"instruction\":\"x\"},{\"id\":\"b\",\"kind\":\"binary\","
	                         "\"instruction\":\"y\"}]'";
	auto result = s.Run("SELECT question_id, probability > 0.5 AS yes FROM decide_table(unnest((SELECT list(text ORDER BY id) "
	                    "FROM tickets)), " + questions + ", 'm')");
	REQUIRE(result->RowCount() == 48); // two questions per ticket, none for the NULL
	for (idx_t i = 0; i < 48; i++) {
		REQUIRE(duckdb_compat::ResultValue(*result, 0, i).ToString() == (i % 2 ? "b" : "a"));
		REQUIRE(duckdb_compat::ResultValue(*result, 1, i).GetValue<bool>() == ((i / 2) % 2 == 1));
	}
	REQUIRE(server.hits == 12); // identical rows are sent once
	REQUIRE(server.peak > 1);
	REQUIRE(server.peak <= 4);
}

TEST_CASE("decide_many uses the same chunk dispatch", "[anofox_decide][concurrency]") {
	ConcurrencyServer server(60);
	Session s(server, "systemone");
	s.Run("SET anofox_decide_max_concurrency = 4");
	s.Run("SELECT count(decide_many(text, '[{\"id\":\"q\",\"kind\":\"binary\",\"instruction\":\"x\"}]', 'm')) FROM " +
	      Tickets(12, 12));
	REQUIRE(server.hits == 12);
	REQUIRE(server.peak > 1);
	REQUIRE(server.peak <= 4);
}

TEST_CASE("the concurrency setting is validated", "[anofox_decide][concurrency]") {
	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	for (auto sql : {"SET anofox_decide_max_concurrency = 65", "SET anofox_decide_max_concurrency = -1"}) {
		auto result = con.Query(sql);
		REQUIRE(result->HasError());
		auto msg = result->GetErrorObject().RawMessage();
		REQUIRE_THAT(msg, Contains("anofox_decide_max_concurrency: must be between 0 and 64"));
		REQUIRE_THAT(msg, Contains("SET anofox_decide_max_concurrency = 4;"));
	}
	REQUIRE(!con.Query("SET anofox_decide_max_concurrency = 16")->HasError());
	REQUIRE(!con.Query("SET anofox_decide_max_concurrency = 0")->HasError());
}

TEST_CASE("a model's calibration applies to rows scored through the chunk path", "[anofox_decide][concurrency]") {
	ConcurrencyServer server(10);
	Session s(server, "systemone");
	// The server answers 0.9 for texts that want a refund. Platt a=2, b=0 turns that into
	// 0.9^2 / (0.9^2 + 0.1^2) = 0.98780: the remote requests of a chunk must be calibrated like single calls.
	s.Run("SELECT decide_register_model('cal', 'systemone', MAP {'endpoint': 'http://127.0.0.1:" +
	      std::to_string(server.port) + "', 'calibration': 'platt:2,0'})");
	auto result = s.Run("SELECT id, decide_probability(text, 'A refund is requested.', model := 'cal') AS p, "
	                    "decide_probability(text, 'A refund is requested.', model := 'm') AS raw FROM " +
	                    Tickets(6, 6) + " ORDER BY id");
	REQUIRE(result->RowCount() == 6);
	for (idx_t i = 0; i < 6; i++) {
		const bool refund = (i % 2 == 1);
		REQUIRE(duckdb_compat::ResultValue(*result, 2, i).GetValue<double>() == Approx(refund ? 0.9 : 0.1)); // uncalibrated model
		REQUIRE(duckdb_compat::ResultValue(*result, 1, i).GetValue<double>() == Approx(refund ? 0.987805 : 0.012195).epsilon(1e-4));
	}
	// decide_many and decide_table (binary questions) go through the same path.
	auto many = s.Run("SELECT decide_many('wants a refund', '[{\"id\":\"q\",\"kind\":\"binary\",\"instruction\":\"x\"}]', 'cal')");
	REQUIRE_THAT(duckdb_compat::ResultValue(*many, 0, 0).ToString(), Contains("0.98780"));
}

namespace {
const char *kTwoQuestions = "'[{\"id\":\"a\",\"kind\":\"binary\",\"instruction\":\"x\"},{\"id\":\"b\",\"kind\":\"binary\","
                            "\"instruction\":\"y\"}]'";
} // namespace

TEST_CASE("decide_answers sends one request per distinct row, concurrently, within the limit",
          "[anofox_decide][concurrency][answers]") {
	ConcurrencyServer server(100);
	Session s(server, "systemone");
	s.Run("SET anofox_decide_max_concurrency = 4");
	const auto start = std::chrono::steady_clock::now();
	auto result = s.Run("SELECT id, question_id, probability > 0.5 AS yes FROM (SELECT id, "
	                    "unnest(decide_answers(text, " + string(kTwoQuestions) + ", model := 'm'), recursive := true) FROM " +
	                    Tickets(24, 24) + ") ORDER BY id, question_id");
	const double took = Seconds(start);
	REQUIRE(result->RowCount() == 48); // two questions per ticket
	for (idx_t i = 0; i < 48; i++) {
		REQUIRE(duckdb_compat::ResultValue(*result, 0, i).GetValue<int64_t>() == (int64_t)(i / 2));
		REQUIRE(duckdb_compat::ResultValue(*result, 2, i).GetValue<bool>() == ((i / 2) % 2 == 1));
	}
	REQUIRE(server.hits == 24); // one request per ticket, not per question
	REQUIRE(server.peak > 1);
	REQUIRE(server.peak <= 4);
	REQUIRE(took < 24 * 0.1); // faster than one request after another
}

TEST_CASE("decide_answers de-duplicates identical rows and NULL rows cost nothing",
          "[anofox_decide][concurrency][answers]") {
	ConcurrencyServer server(10);
	Session s(server, "systemone");
	auto result = s.Run("SELECT count(*) FROM (SELECT unnest(decide_answers(text, " + string(kTwoQuestions) +
	                    ", model := 'm'), recursive := true) FROM " + Tickets(60, 6) + ")");
	REQUIRE(duckdb_compat::ResultValue(*result, 0, 0).GetValue<int64_t>() == 120);
	REQUIRE(server.hits == 6);
	server.hits = 0;
	auto nulls = s.Run("SELECT id, decide_answers(t, " + string(kTwoQuestions) + ", model := 'm') IS NULL FROM "
	                   "(VALUES (1, 'a refund'), (2, NULL), (3, 'thanks'), (4, NULL)) v(id, t) ORDER BY id");
	REQUIRE(nulls->RowCount() == 4);
	REQUIRE(!duckdb_compat::ResultValue(*nulls, 1, 0).GetValue<bool>());
	REQUIRE(duckdb_compat::ResultValue(*nulls, 1, 1).GetValue<bool>());
	REQUIRE(!duckdb_compat::ResultValue(*nulls, 1, 2).GetValue<bool>());
	REQUIRE(duckdb_compat::ResultValue(*nulls, 1, 3).GetValue<bool>());
	REQUIRE(server.hits == 2);
}

TEST_CASE("decide_answers applies the model's calibration", "[anofox_decide][concurrency][answers]") {
	ConcurrencyServer server(10);
	Session s(server, "systemone");
	s.Run("SELECT decide_register_model('cal', 'systemone', MAP {'endpoint': 'http://127.0.0.1:" +
	      std::to_string(server.port) + "', 'calibration': 'platt:2,0'})");
	auto result = s.Run("SELECT id, probability FROM (SELECT id, "
	                    "unnest(decide_answers(text, '[{\"id\":\"q\",\"kind\":\"binary\",\"instruction\":\"x\"}]', "
	                    "model := 'cal'), recursive := true) FROM " + Tickets(6, 6) + ") ORDER BY id");
	REQUIRE(result->RowCount() == 6);
	for (idx_t i = 0; i < 6; i++) {
		const bool refund = (i % 2 == 1);
		REQUIRE(duckdb_compat::ResultValue(*result, 1, i).GetValue<double>() == Approx(refund ? 0.987805 : 0.012195).epsilon(1e-4));
	}
}

TEST_CASE("LATERAL decide_table and decide_answers give the same rows", "[anofox_decide][concurrency][answers]") {
	ConcurrencyServer server(5);
	Session s(server, "systemone");
	const string q = kTwoQuestions;
	auto lateral = s.Run("SELECT t.id, dt.question_id, dt.kind, dt.probability, dt.model FROM " + Tickets(10, 10) +
	                     " t, LATERAL (SELECT * FROM decide_table(t.text, " + q + ", 'm')) dt ORDER BY 1, 2");
	auto scalar = s.Run("SELECT id, question_id, kind, probability, model FROM (SELECT id, "
	                    "unnest(decide_answers(text, " + q + ", model := 'm'), recursive := true) FROM " + Tickets(10, 10) +
	                    ") ORDER BY 1, 2");
	REQUIRE(lateral->RowCount() == 20);
	REQUIRE(scalar->RowCount() == 20);
	for (idx_t r = 0; r < 20; r++) {
		for (idx_t c = 0; c < 5; c++) {
			REQUIRE(duckdb_compat::ResultValue(*lateral, c, r).ToString() == duckdb_compat::ResultValue(*scalar, c, r).ToString());
		}
	}
}

// A call whose arguments are all constants must not run while the query is planned (EXPLAIN sent the text to the provider, the DuckDB 2.0 shell's
// agent mode plans a statement twice), and must still cost one request per query, not one per chunk.
TEST_CASE("a call with constant arguments sends nothing while it is planned, and one request when it runs",
          "[anofox_decide][concurrency][planning]") {
	ConcurrencyServer server(0);
	Session s(server, "systemone");
	const string args = "('a customer wants a refund', 'A refund is requested.', ";
	for (const string &call : {"decide_probability" + args + "model := 'm')", "decide_decision" + args + "0.5, model := 'm')",
	                           string("decide_many('x', '[{\"id\":\"a\",\"kind\":\"noul\",\"instruction\":\"i\"}]', model := 'm')"),
	                           string("decide_answers('x', '[{\"id\":\"a\",\"kind\":\"noul\",\"instruction\":\"i\"}]', model := 'm')")}) {
		INFO(call);
		server.hits = 0;
		s.Run("EXPLAIN SELECT " + call);
		s.Run("EXPLAIN SELECT " + call + " FROM range(10)");
		s.Run("EXPLAIN SELECT * FROM range(10) WHERE " + call + " IS NOT NULL");
		REQUIRE(!s.con.Prepare("SELECT " + call)->HasError());
		REQUIRE(server.hits == 0);
		s.Run("SELECT " + call);
		REQUIRE(server.hits == 1);
	}
	const string call = "decide_probability" + args + "model := 'm')";
	// The text becomes a constant of the call only while the plan is optimised.
	server.hits = 0;
	s.Run("EXPLAIN SELECT decide_probability(t, 'A refund is requested.', model := 'm') FROM (SELECT 'a customer wants a refund' AS t)");
	s.Run("EXPLAIN WITH x AS (SELECT 'a customer wants a refund' AS t) SELECT * FROM x WHERE decide_probability(t, 'A refund is requested.', model := 'm') > 0.5");
	REQUIRE(server.hits == 0);
	// One request when it runs, and each branch of a union keeps its own text.
	const string p = "decide_probability(t, 'A refund is requested.', model := 'm')";
	auto result = s.Run("SELECT " + p + " FROM (SELECT 'a customer wants a refund' AS t)");
	REQUIRE(result->RowCount() == 1);
	REQUIRE(server.hits == 1);
	result = s.Run("SELECT t FROM (SELECT 'a customer wants a refund' AS t UNION ALL SELECT 'says thanks') WHERE " + p + " > 0.5");
	REQUIRE(result->RowCount() == 1);
	result = s.Run("SELECT " + p + " FROM (SELECT 'a customer wants a refund' AS t UNION ALL SELECT 'says thanks') ORDER BY 1");
	REQUIRE(duckdb_compat::ResultValue(*result, 0, 0).GetValue<double>() == Approx(0.1));
	REQUIRE(duckdb_compat::ResultValue(*result, 0, 1).GetValue<double>() == Approx(0.9));

	// Where DuckDB needs the value while it binds, the call still runs.
	s.Run("SET VARIABLE v = decide_probability('a customer wants a refund', 'A refund is requested.', model := 'm')");
	result = s.Run("SELECT getvariable('v')::DOUBLE");
	REQUIRE(duckdb_compat::ResultValue(*result, 0, 0).GetValue<double>() == Approx(0.9));
	result = s.Run("SELECT * FROM range((decide_probability('a customer wants a refund', 'A refund is requested.', model := 'm') * 10)::BIGINT)");
	REQUIRE(result->RowCount() == 9);
	s.Run("CREATE TABLE answers (p DOUBLE)");
	s.Run("INSERT INTO answers VALUES (decide_probability('a customer wants a refund', 'A refund is requested.', model := 'm'))");
	result = s.Run("SELECT p FROM answers");
	REQUIRE(duckdb_compat::ResultValue(*result, 0, 0).GetValue<double>() == Approx(0.9));
}

TEST_CASE("a call with constant arguments is asked once per query, however many rows and threads", "[anofox_decide][concurrency][planning]") {
	ConcurrencyServer server(20);
	Session s(server, "systemone");
	s.Run("SET threads = 4");
	s.Run("CREATE TABLE big AS SELECT i FROM range(500000) t(i)");
	const string call = "decide_probability('a customer wants a refund', 'A refund is requested.', model := 'm')";
	server.hits = 0;
	auto result = s.Run("SELECT count(*), min(p), max(p) FROM (SELECT " + call + " AS p FROM big)");
	REQUIRE(duckdb_compat::ResultValue(*result, 0, 0).GetValue<int64_t>() == 500000);
	REQUIRE(duckdb_compat::ResultValue(*result, 1, 0).GetValue<double>() == Approx(0.9));
	REQUIRE(duckdb_compat::ResultValue(*result, 2, 0).GetValue<double>() == Approx(0.9));
	REQUIRE(server.hits == 1);
	server.hits = 0;
	s.Run("SELECT count(*) FROM big WHERE " + call + " > 0.5 AND i % 2 = 0");
	REQUIRE(server.hits == 1);

	// The answer belongs to one query: a prepared statement asks again.
	auto prepared = s.con.Prepare("SELECT " + call);
	server.hits = 0;
	REQUIRE(!prepared->Execute()->HasError());
	REQUIRE(!prepared->Execute()->HasError());
	REQUIRE(server.hits == 2);

	// A failure is not repeated by every chunk and thread either.
	server.hits = 0;
	REQUIRE_THAT(s.Error("SELECT max(decide_probability('FAIL', 'A refund is requested.', model := 'm')) FROM big"), Contains("cannot score this"));
	REQUIRE(server.hits == 1);

	// SQL around it keeps working.
	result = s.Run("SELECT " + call + " AS p, count(*) FROM big GROUP BY p ORDER BY p");
	REQUIRE(result->RowCount() == 1);
	result = s.Run("SELECT " + call + " AS p, count(*) FROM big GROUP BY ALL ORDER BY ALL");
	REQUIRE(result->RowCount() == 1);
	result = s.Run("SELECT " + call + ", count(*) FROM big");
	REQUIRE(duckdb_compat::ResultValue(*result, 0, 0).GetValue<double>() == Approx(0.9));
}

//--- Cancellation, retry limits and the external-access switch ---------------------------------------

namespace {

const char *kAnswer = R"({"model":"m","answers":{"q":{"type":"noul","noul":0.9}}})";

DecideHttpResponse HttpReply(int status, const string &body, const string &retry_after = "") {
	DecideHttpResponse r;
	r.transport_ok = true;
	r.status = status;
	r.body = body;
	r.retry_after = retry_after;
	return r;
}

// Jobs for DecideRemoteRunJobs with a scripted transport: reply(state's index) decides each answer. No sockets.
struct FakeJobs {
	FakeJobs(size_t n, const string &host) {
		DecideQuestion q;
		q.id = "q";
		q.kind = "noul";
		q.instruction = "x";
		questions.push_back(q);
		for (size_t i = 0; i < n; i++) {
			states.push_back("row-" + std::to_string(i));
		}
		jobs.resize(n);
		for (size_t i = 0; i < n; i++) {
			jobs[i].cfg.host = host; // its own gate per test
			jobs[i].cfg.api_key = "k";
			jobs[i].cfg.allow_remote = true;
			jobs[i].cfg.max_concurrency = (int)n;
			jobs[i].state = &states[i];
			jobs[i].questions = &questions;
		}
	}
	std::function<DecideHttpPost()> Factory(std::function<DecideHttpResponse(size_t)> reply) {
		return [this, reply]() -> DecideHttpPost {
			return [this, reply](const string &, int, bool, const string &, const DecideHeaderList &, const string &body,
			                     int) {
				for (size_t i = 0; i < states.size(); i++) {
					if (body.find("\"" + states[i] + "\"") != string::npos) {
						return reply(i);
					}
				}
				throw std::runtime_error("unknown state");
			};
		};
	}
	vector<string> states;
	vector<DecideQuestion> questions;
	vector<DecideRemoteJob> jobs;
};

string ErrorText(const std::exception_ptr &error) {
	try {
		std::rethrow_exception(error);
	} catch (const std::exception &e) {
		return DecideCleanExceptionMessage(e);
	}
}

} // namespace

TEST_CASE("an interrupt ends a Retry-After wait at once", "[anofox_decide][concurrency][cancel]") {
	FakeJobs fake(3, "cancel-backoff.test");
	std::atomic<int> calls {0};
	const auto start = std::chrono::steady_clock::now();
	REQUIRE_THROWS_AS(DecideRemoteRunJobs(fake.jobs, [&]() { return Seconds(start) > 0.15; }, fake.Factory([&](size_t) {
		calls++;
		return HttpReply(429, "{}", "30");
	})),
	                  InterruptException);
	const double took = Seconds(start);
	REQUIRE(took >= 0.15);
	REQUIRE(took < 1.0);
	REQUIRE(calls >= 1);
	REQUIRE(calls <= 3); // nothing was sent again
}

TEST_CASE("an interrupted query stops waiting for a rate-limited service", "[anofox_decide][concurrency][cancel]") {
	ConcurrencyServer server(0, /*rate_limited=*/1000);
	server.retry_after = "30";
	Session s(server, "systemone");
	// A chunk of rows, and one constant call.
	for (const string &sql :
	     {"SELECT count(decide_probability(text, 'A refund is requested.', model := 'm')) FROM " + Tickets(6, 6),
	      string("SELECT decide_probability('one text', 'A refund is requested.', model := 'm')")}) {
		INFO(sql);
		server.hits = 0;
		std::atomic<bool> done {false};
		std::thread interrupter([&]() {
			while (!done && server.hits == 0) {
				std::this_thread::sleep_for(std::chrono::milliseconds(5));
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(150));
			if (!done) {
				s.con.Interrupt();
			}
		});
		const auto start = std::chrono::steady_clock::now();
		auto result = s.con.Query(sql);
		const double took = Seconds(start);
		done = true;
		interrupter.join();
		REQUIRE(result->HasError());
		REQUIRE(result->GetErrorObject().Type() == ExceptionType::INTERRUPT);
		REQUIRE(took < 1.5);
	}
}

TEST_CASE("a waiting gate can be cancelled without losing a slot", "[anofox_decide][concurrency][cancel]") {
	DecideInflightGate gate(1);
	REQUIRE(gate.Acquire());
	const auto start = std::chrono::steady_clock::now();
	REQUIRE_FALSE(gate.Acquire([&]() { return Seconds(start) > 0.1; }));
	REQUIRE(Seconds(start) >= 0.1);
	REQUIRE(Seconds(start) < 1.0);
	// The cancelled waiter took nothing and gave nothing back: the capacity is still exactly one.
	auto full = [&]() {
		const auto from = std::chrono::steady_clock::now();
		return !gate.Acquire([from]() { return Seconds(from) > 0.06; });
	};
	REQUIRE(full());
	gate.Release();
	REQUIRE(gate.Acquire([]() { return false; }));
	REQUIRE(full());

	// A plain waiter still gets the slot when a cancelled one was waiting next to it.
	std::atomic<bool> cancel {false};
	std::atomic<bool> got {false};
	std::thread cancelled([&]() { gate.Acquire([&]() { return cancel.load(); }); });
	std::thread plain([&]() { got = gate.Acquire(); });
	std::this_thread::sleep_for(std::chrono::milliseconds(60));
	cancel = true;
	cancelled.join();
	gate.Release();
	plain.join();
	REQUIRE(got);
	gate.Release();
}

TEST_CASE("a failing row stops later rows that wait, and earlier rows still finish", "[anofox_decide][concurrency][cancel]") {
	FakeJobs fake(3, "peer-failure.test");
	std::atomic<int> calls0 {0};
	std::atomic<bool> waiting {false}; // row 2 has been told to wait 30 s
	const auto start = std::chrono::steady_clock::now();
	DecideRemoteRunJobs(fake.jobs, {}, fake.Factory([&](size_t i) {
		if (i == 2) {
			waiting = true;
			return HttpReply(503, "busy", "30"); // not 429: that would shrink the gate to the slot row 1 holds
		}
		if (i == 1) {
			while (!waiting || calls0 == 0) {
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			}
			return HttpReply(422, R"({"detail":"cannot score this"})");
		}
		return ++calls0 == 1 ? HttpReply(503, "busy", "0") : HttpReply(200, kAnswer); // succeeds on its retry
	}));
	REQUIRE(Seconds(start) < 2.0);
	REQUIRE(!fake.jobs[0].error);
	REQUIRE(fake.jobs[0].answers.size() == 1);
	REQUIRE(fake.jobs[1].error);
	REQUIRE_THAT(ErrorText(fake.jobs[1].error), Contains("cannot score this"));
	REQUIRE(!fake.jobs[2].error); // given up because of row 1, which is no error of its own
	REQUIRE(fake.jobs[2].answers.empty());
}

TEST_CASE("retries end with the time budget and never undercut Retry-After", "[anofox_decide][concurrency][cancel]") {
	SECTION("a wait that would exceed the budget is not started") {
		FakeJobs fake(1, "budget.test");
		fake.jobs[0].cfg.timeout_ms = 100;
		fake.jobs[0].cfg.retry_budget_ms = 1000;
		fake.jobs[0].cfg.max_retries = 10;
		int calls = 0;
		const auto start = std::chrono::steady_clock::now();
		DecideRemoteRunJobs(fake.jobs, {}, fake.Factory([&](size_t) {
			calls++;
			return HttpReply(429, "{}", "30");
		}));
		REQUIRE(Seconds(start) < 1.0);
		REQUIRE(calls == 1);
		REQUIRE_THAT(ErrorText(fake.jobs[0].error), Contains("is rate limiting requests (HTTP 429)"));
	}
	SECTION("Retry-After is a lower bound") {
		FakeJobs fake(1, "retry-after.test");
		vector<double> at;
		const auto start = std::chrono::steady_clock::now();
		DecideRemoteRunJobs(fake.jobs, {}, fake.Factory([&](size_t) {
			at.push_back(Seconds(start));
			return at.size() == 1 ? HttpReply(429, "{}", "1") : HttpReply(200, kAnswer);
		}));
		REQUIRE(!fake.jobs[0].error);
		REQUIRE(at.size() == 2);
		REQUIRE(at[1] - at[0] >= 1.0);
	}
	SECTION("without Retry-After the wait is between half and all of the backoff") {
		FakeJobs fake(1, "jitter.test");
		vector<double> at;
		const auto start = std::chrono::steady_clock::now();
		DecideRemoteRunJobs(fake.jobs, {}, fake.Factory([&](size_t) {
			at.push_back(Seconds(start));
			return at.size() <= 2 ? HttpReply(503, "busy") : HttpReply(200, kAnswer);
		}));
		REQUIRE(at.size() == 3);
		REQUIRE(at[1] - at[0] >= 0.1); // backoff 200 ms
		REQUIRE(at[2] - at[1] >= 0.2); // backoff 400 ms
	}
}

TEST_CASE("enable_external_access = false blocks remote models, loopback included", "[anofox_decide][concurrency][access]") {
	ConcurrencyServer server(0);
	DuckDB db(nullptr);
	Connection con(db);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	auto run = [&](const string &sql) {
		auto result = con.Query(sql);
		INFO(sql << "\n" << (result->HasError() ? result->GetError() : ""));
		REQUIRE(!result->HasError());
	};
	// Without persistent secrets the secret manager does not touch the file system: its own access error would
	// otherwise hide a missing check here.
	run("SET allow_persistent_secrets = false");
	run("SET anofox_decide_allow_remote = true");
	run("CREATE SECRET (TYPE anofox_decide, API_KEY 'test-key', SCOPE '127.0.0.1')");
	run("SELECT decide_register_model('m', 'systemone', MAP {'endpoint': 'http://127.0.0.1:" +
	    std::to_string(server.port) + "'})");
	const string call = "SELECT decide_probability('a refund', 'A refund is requested.', model := 'm')";
	run(call); // the very same call works before
	REQUIRE(server.hits == 1);
	server.hits = 0;
	run("SET enable_external_access = false");
	auto require_blocked = [&](const string &sql) {
		auto result = con.Query(sql);
		INFO(sql);
		REQUIRE(result->HasError());
		REQUIRE(result->GetErrorObject().Type() == ExceptionType::PERMISSION);
		REQUIRE_THAT(result->GetErrorObject().RawMessage(), Contains("enable_external_access is off"));
	};
	require_blocked(call);
	require_blocked("SELECT decide_probability(t, 'A refund is requested.', model := 'm') FROM (VALUES ('a'), ('b')) v(t)");
	require_blocked("SELECT * FROM decide_table('a refund', '[{\"id\":\"q\",\"kind\":\"binary\",\"instruction\":\"x\"}]', 'm')");
	// decide_doctor() does not call such a model ready.
	auto doctor = con.Query("SELECT count(*) FROM decide_doctor() WHERE detail LIKE '%enable_external_access is off%'");
	REQUIRE(!doctor->HasError());
	REQUIRE(duckdb_compat::ResultValue(*doctor, 0, 0).GetValue<int64_t>() >= 1);
	// It comes before the session's own opt-in, so turning that off does not change the answer.
	run("SET anofox_decide_allow_remote = false");
	require_blocked(call);
	REQUIRE(server.hits == 0);
}
