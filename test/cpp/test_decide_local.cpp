#include "catch.hpp"
#include "anofox_ggml_adapter/devices.hpp"
#include "anofox_decide_extension.hpp"
#include "decide_keyed_cache.hpp"
#include "decide_local_ggml.hpp"
#include "decide_local_nli.hpp"
#include "decide_local_validate.hpp"
#include "decide_local_weights.hpp"
#include "decide_provider.hpp"
#include "decide_remote.hpp"
#include "decide_tokenizer.hpp"

#include "duckdb.hpp"
#include "duckdb_compat.hpp"
#include "duckdb/storage/object_cache.hpp"
#include "yyjson.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>
#include <cstdlib>
#include <fstream>
#include <functional>

using namespace duckdb;
using namespace duckdb::anofox;
using Catch::Matchers::Contains;

namespace {

//! setenv/unsetenv on POSIX, _putenv_s on Windows (an empty value unsets there), as in test_decide_secret.cpp.
void SetEnv(const char *name, const char *value) {
#ifdef _WIN32
	_putenv_s(name, value ? value : "");
#else
	if (value) {
		setenv(name, value, 1);
	} else {
		unsetenv(name);
	}
#endif
}

DecideModelEntry TinyEntry() {
	DecideModelEntry entry;
	entry.id = "tiny-local";
	entry.provider = "local";
	entry.mode = "local";
	entry.graph_path = "test/fixtures/julia1_tiny.onnx";
	entry.tokenizer_path = "test/fixtures/tiny_tokenizer.json";
	return entry;
}

DecideQuestion NoulQ() {
	DecideQuestion q;
	q.id = "refund";
	q.kind = "noul";
	q.instruction = "A refund is requested.";
	return q;
}

DecideQuestion ScoreQ(const char *instruction, vector<string> levels) {
	DecideQuestion q;
	q.id = "score";
	q.kind = "score";
	q.instruction = instruction;
	q.options = std::move(levels);
	return q;
}

} // namespace

TEST_CASE("local session runs the tiny fixture graph", "[anofox_decide][local]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto session = DecideLocalSession::Open(*con.context, "test/fixtures/julia1_tiny.onnx");
	REQUIRE(session->GraphPath() == "test/fixtures/julia1_tiny.onnx");
	// Same path returns the cached session (one session per database).
	REQUIRE(DecideLocalSession::Open(*con.context, "test/fixtures/julia1_tiny.onnx").get() == session.get());

	DecideLocalBatch batch;
	batch.batch = 2;
	batch.seq = 8;
	batch.markers = 2;
	batch.ids = {2, 9, 7, 1, 0, 0, 0, 0, 2, 9, 10, 1, 0, 0, 0, 0};
	batch.mask = {1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0};
	batch.marker_pos = {1, 2, 1, 2};
	batch.marker_mask = {1, 1, 1, 1};
	batch.qtype = {0, 2};
	auto scores = session->Score(batch);
	REQUIRE(scores.size() == 2);
	REQUIRE(scores[0].size() == 2);
	for (auto &row : scores) {
		for (auto s : row) {
			REQUIRE(std::isfinite(s));
		}
	}

	SECTION("missing graph is actionable") {
		REQUIRE_THROWS_WITH(DecideLocalSession::Open(*con.context, "test/fixtures/nope.onnx"),
		                    Contains("the graph file 'test/fixtures/nope.onnx' does not exist"));
	}
	SECTION("empty batch refused") {
		DecideLocalBatch empty;
		REQUIRE_THROWS(session->Score(empty));
	}
}

TEST_CASE("local collation mirrors data.sequence", "[anofox_decide][local]") {
	DecideTokenizer tok;
	tok.Load("test/fixtures/tiny_tokenizer.json");
	// Tiny-vocab replication of the golden layout: [CLS] head [SEP]
	// MARK opt [SEP] state [SEP], markers at option MASK slots.
	auto row = DecideCollateRow(tok, "ab", "cd?", {"e", "f"}, 0, 512, 128);
	REQUIRE(row.ids.front() == tok.Specials().cls);
	REQUIRE(row.ids.back() == tok.Specials().sep);
	REQUIRE(row.markers.size() == 2);
	for (auto m : row.markers) {
		REQUIRE(row.ids[(size_t)m] == tok.Specials().mask);
	}
	REQUIRE_FALSE(row.truncation.Any());
	REQUIRE(row.truncation.state_tokens == row.truncation.state_kept);

	SECTION("head budget cuts a long instruction; state survives") {
		string long_q;
		for (int i = 0; i < 200; i++) {
			long_q += "cd ";
		}
		auto capped = DecideCollateRow(tok, "ab", long_q, {"e", "f"}, 0, 8192, 16);
		auto uncapped = DecideCollateRow(tok, "ab", long_q, {"e", "f"}, 0, 8192, 1024);
		REQUIRE(capped.ids.size() < uncapped.ids.size());
		// cls + head(16) + sep + 2*(mask+opt) + sep + state + sep, bounded.
		REQUIRE(capped.ids.size() <= 1 + 16 + 1 + 2 * 3 + 1 + 4 + 1);
		REQUIRE(capped.truncation.HeadCut());
		REQUIRE(capped.truncation.head_kept < capped.truncation.head_tokens);
		REQUIRE_FALSE(uncapped.truncation.Any());
	}
	SECTION("long state truncates at max_length and flags it") {
		string long_state;
		for (int i = 0; i < 500; i++) {
			long_state += "ab ";
		}
		auto r = DecideCollateRow(tok, long_state, "cd?", {"e", "f"}, 0, 64, 16);
		REQUIRE(r.ids.size() <= 64);
		REQUIRE(r.truncation.StateCut());
		REQUIRE(r.truncation.state_tokens == (int64_t)tok.Encode(long_state).size());
		REQUIRE(r.truncation.state_kept < r.truncation.state_tokens);
		REQUIRE(r.ids.back() == tok.Specials().sep);
	}
	SECTION("a long option is cut to 48 tokens and flagged") {
		string long_opt;
		for (int i = 0; i < 80; i++) {
			long_opt += "ab ";
		}
		const int64_t full = (int64_t)tok.Encode(" " + long_opt).size();
		REQUIRE(full > 48);
		auto r = DecideCollateRow(tok, "ab", "cd?", {"e", long_opt}, 0, 8192, 512);
		REQUIRE(r.truncation.OptionsCut());
		REQUIRE(r.truncation.options_cut == 1);
		REQUIRE(r.truncation.first_cut_option == 1);
		REQUIRE(r.truncation.first_cut_tokens == full);
		REQUIRE(r.truncation.max_option_tokens == full);
		REQUIRE(r.truncation.option_limit == 48);
		REQUIRE_FALSE(r.truncation.StateCut());
		REQUIRE_FALSE(r.truncation.HeadCut());
		// the cut option holds exactly 48 tokens between its marker and the closing separator
		REQUIRE(r.ids.size() == 1 + (size_t)r.truncation.head_kept + 1 + (1 + tok.Encode(" e").size()) + (1 + 48) + 1 +
		                            (size_t)r.truncation.state_kept + 1);
	}
	SECTION("a tight head budget shortens the options further and says so") {
		string opt;
		for (int i = 0; i < 20; i++) {
			opt += "ab ";
		}
		auto r = DecideCollateRow(tok, "ab", "cd?", {opt, opt}, 0, 8192, 16);
		REQUIRE(r.truncation.OptionsCut());
		REQUIRE(r.truncation.options_cut == 2);
		REQUIRE(r.truncation.option_limit == 4);
	}
	SECTION("option count follows the upstream rule and the errors name the function and the question") {
		REQUIRE_THROWS_WITH(DecideCollateRow(tok, "s", "q?", {"only"}, 0, 512, 128, false, "decide_choice", "dept"),
		                    Contains("decide_choice: question 'dept' has 1 option, but local models need 2 to 20"));
		vector<string> many(21, "x");
		REQUIRE_THROWS_WITH(DecideCollateRow(tok, "s", "q?", many, 0, 512, 128, false, "decide_choice", "q"),
		                    Contains("decide_choice: the question has 21 options, but local models need 2 to 20"));
		REQUIRE_THROWS_WITH(DecideCollateRow(tok, "s", "q?", {"a", ""}, 0, 512, 128, false, "decide_many", "dept"),
		                    Contains("option 2 of question 'dept' is an empty string"));
		REQUIRE_THROWS_WITH(DecideCollateRow(tok, "s", "", {"a", "b"}, 0, 512, 128, false, "decide_many", "dept"),
		                    Contains("question 'dept' has an empty instruction"));
	}
	SECTION("no room left for the text is an error without internal terms") {
		string long_q;
		for (int i = 0; i < 100; i++) {
			long_q += "cd ";
		}
		REQUIRE_THROWS_WITH(DecideCollateRow(tok, "s", long_q, {"a", "b"}, 0, 20, 1024, false, "decide_choice", "dept"),
		                    Contains("decide_choice: the question and options use"));
	}
}

TEST_CASE("the ggml engine runs at most one thread per physical core", "[anofox_decide][local]") {
	DuckDB db(nullptr);
	Connection con(db);
	const int cores = ::anofox::ggml_adapter::PhysicalCpuCores();
	REQUIRE_FALSE(con.Query("SET threads = " + std::to_string(cores * 2))->HasError());
	REQUIRE(DecideLocalEngineThreads(*con.context) == cores);
	REQUIRE_FALSE(con.Query("SET threads = 1")->HasError());
	REQUIRE(DecideLocalEngineThreads(*con.context) == 1); // fewer DuckDB threads than cores: DuckDB's count
}

TEST_CASE("SET threads takes effect on the next call: the ggml session is rebuilt with the new count", "[anofox_decide][local]") {
	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	REQUIRE_FALSE(con.Query("SELECT decide_register_model('tiny-local', 'local', 'test/fixtures/julia1_tiny.onnx', "
	                        "'test/fixtures/tiny_tokenizer.json')")->HasError());
	const string q = "SELECT decide_probability('ab ab', 'y?', model := 'tiny-local')";
	REQUIRE_FALSE(con.Query("SET threads = 2")->HasError());
	auto first = con.Query(q);
	REQUIRE_FALSE(first->HasError());
	REQUIRE_FALSE(con.Query("SET threads = 1")->HasError());
	auto second = con.Query(q);
	REQUIRE_FALSE(second->HasError());
	REQUIRE(duckdb_compat::ResultValue(*first, 0, 0) == duckdb_compat::ResultValue(*second, 0, 0)); // the same answer
	// Rebuilt, and the old one replaced (not kept next to it): one session, which has served only the second call.
	auto sessions = con.Query("SELECT count(*), sum(runs) FROM __anofox_decide_local_sessions() WHERE engine = 'ggml'");
	REQUIRE_FALSE(sessions->HasError());
	REQUIRE(duckdb_compat::ResultValue(*sessions, 0, 0) == Value::BIGINT(1));
	REQUIRE(duckdb_compat::ResultValue(*sessions, 1, 0).GetValue<int64_t>() == 1);
}

TEST_CASE("local end-to-end over the tiny fixture", "[anofox_decide][local]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto answers = DecideLocalScore(*con.context, TinyEntry(), "ab ab",
	                                {NoulQ(), DecideQuestion {"dept", "choice", "Pick?", {"e", "f"}}});
	REQUIRE(answers.size() == 2);
	REQUIRE(answers[0].probability >= 0.0);
	REQUIRE(answers[0].probability <= 1.0);
	REQUIRE((answers[1].choice == "e" || answers[1].choice == "f"));
	double tot = 0.0;
	for (auto &kv : answers[1].distribution) {
		tot += kv.second;
	}
	REQUIRE(std::fabs(tot - 1.0) < 1e-6);
}

namespace {

string LongText(int words) {
	string t;
	for (int i = 0; i < words; i++) {
		t += "ab ";
	}
	return t;
}

} // namespace

TEST_CASE("local scoring refuses text that does not fit, per question", "[anofox_decide][local]") {
	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	const auto text = LongText(9000);
	DecideTokenizer tok;
	tok.Load("test/fixtures/tiny_tokenizer.json");
	const auto tokens = (int64_t)tok.Encode(text).size();
	REQUIRE(tokens > 8192);
	DecideQuestion dept {"dept", "choice", "Pick?", {"e", "f"}};

	SECTION("state: counts, limit, fix and function in the message") {
		string msg;
		try {
			DecideLocalScore(*con.context, TinyEntry(), text, {NoulQ(), dept}, "decide_many");
		} catch (std::exception &e) {
			msg = e.what();
		}
		REQUIRE_THAT(msg, Contains("decide_many: the text is " + std::to_string(tokens) + " tokens but the local model "
		                                                                                 "reads at most"));
		REQUIRE_THAT(msg, Contains("after the question and options (anofox_decide_max_length = 8192)"));
		REQUIRE_THAT(msg, Contains("tokens at the end would be ignored (question 'refund')"));
		REQUIRE_THAT(msg, Contains("Fix: shorten the text, raise anofox_decide_max_length"));
		REQUIRE_THAT(msg, Contains("SET anofox_decide_on_truncate = 'ignore'"));
		REQUIRE_THAT(msg, Contains("decide_token_count(text)"));
		REQUIRE_THAT(msg, !Contains("noul"));
		REQUIRE_THAT(msg, !Contains("validate_row"));
	}
	SECTION("the internal id of a single question is not echoed") {
		DecideQuestion single {"q", "noul", "A refund is requested.", {}};
		string msg;
		try {
			DecideLocalScore(*con.context, TinyEntry(), text, {single}, "decide_probability");
		} catch (std::exception &e) {
			msg = e.what();
		}
		REQUIRE_THAT(msg, Contains("decide_probability: the text is"));
		REQUIRE_THAT(msg, !Contains("question 'q'"));
	}
	SECTION("a text that fits is scored") {
		auto answers = DecideLocalScore(*con.context, TinyEntry(), LongText(100), {NoulQ(), dept});
		REQUIRE(answers.size() == 2);
	}
	SECTION("anofox_decide_on_truncate = 'ignore' scores the shortened text") {
		con.Query("SET anofox_decide_on_truncate = 'ignore'");
		auto answers = DecideLocalScore(*con.context, TinyEntry(), text, {NoulQ(), dept});
		REQUIRE(answers.size() == 2);
		REQUIRE(answers[0].probability >= 0.0);
		REQUIRE(answers[0].probability <= 1.0);
	}
	SECTION("a lower anofox_decide_max_length makes a shorter text too long") {
		con.Query("SET anofox_decide_head_length = 64");
		con.Query("SET anofox_decide_max_length = 128");
		REQUIRE_THROWS_WITH(DecideLocalScore(*con.context, TinyEntry(), LongText(200), {NoulQ()}),
		                    Contains("(anofox_decide_max_length = 128)"));
	}
	SECTION("a long question is refused with its own wording") {
		con.Query("SET anofox_decide_head_length = 16");
		DecideQuestion longq {"dept", "choice", LongText(200), {"e", "f"}};
		REQUIRE_THROWS_WITH(DecideLocalScore(*con.context, TinyEntry(), "ab", {longq}, "decide_choice"),
		                    Contains("decide_choice: the question is"));
	}
	SECTION("a long option is refused with its own wording") {
		DecideQuestion longopt {"dept", "choice", "Pick?", {"e", LongText(80)}};
		auto msg = string();
		try {
			DecideLocalScore(*con.context, TinyEntry(), "ab", {longopt}, "decide_choice");
		} catch (std::exception &e) {
			msg = e.what();
		}
		REQUIRE_THAT(msg, Contains("decide_choice: option 2 ('ab ab ab"));
		REQUIRE_THAT(msg, Contains("of question 'dept' is"));
		REQUIRE_THAT(msg, Contains("reads at most 48 tokens of an option"));
	}
	SECTION("the setting is validated") {
		auto r = con.Query("SET anofox_decide_on_truncate = 'maybe'");
		REQUIRE(r->HasError());
		REQUIRE_THAT(r->GetError(), Contains("anofox_decide_on_truncate: must be 'error' or 'ignore', got 'maybe'"));
		auto n = con.Query("SET anofox_decide_on_truncate = NULL");
		REQUIRE(n->HasError());
		REQUIRE_THAT(n->GetError(), Contains("the setting cannot be NULL"));
	}
}

TEST_CASE("laya limits come from its config and the message says so", "[anofox_decide][local]") {
	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	auto entry = TinyEntry();
	entry.profile = "laya";
	entry.config_path = "test/fixtures/laya_ok/rl_agent_config.json"; // max_len 512, head_max_len 128
	string msg;
	try {
		DecideLocalScore(*con.context, entry, LongText(2000), {NoulQ()}, "decide_probability");
	} catch (std::exception &e) {
		msg = e.what();
	}
	REQUIRE_THAT(msg, Contains("decide_probability: the text is"));
	REQUIRE_THAT(msg, Contains("(max_len = 512)"));
	REQUIRE_THAT(msg, Contains("rl_agent_config.json"));
	REQUIRE_THAT(msg, Contains("do not apply to them"));
	REQUIRE_THAT(msg, !Contains("raise anofox_decide_max_length"));
}

TEST_CASE("decide_token_count counts tokens for local models only", "[anofox_decide][local]") {
	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	auto reg = con.Query("SELECT decide_register_model('tiny-local', 'local', 'test/fixtures/julia1_tiny.onnx', "
	                     "'test/fixtures/tiny_tokenizer.json')");
	REQUIRE_FALSE(reg->HasError());
	DecideTokenizer tok;
	tok.Load("test/fixtures/tiny_tokenizer.json");
	const auto expect = (int64_t)tok.Encode(LongText(50)).size();
	auto r = con.Query("SELECT decide_token_count('" + LongText(50) + "', model := 'tiny-local'), "
	                   "decide_token_count(NULL, 'tiny-local'), anofox_decide_token_count('ab', 'tiny-local')");
	REQUIRE_FALSE(r->HasError());
	REQUIRE(duckdb_compat::ResultValue(*r, 0, 0).GetValue<int64_t>() == expect);
	REQUIRE(duckdb_compat::ResultValue(*r, 1, 0).IsNull());
	REQUIRE(duckdb_compat::ResultValue(*r, 2, 0).GetValue<int64_t>() == (int64_t)tok.Encode("ab").size());
	REQUIRE(duckdb_compat::ResultValue(*r, 0, 0).type() == LogicalType::BIGINT);

	auto stub = con.Query("SELECT decide_token_count('ab', model := 'stub')");
	REQUIRE(stub->HasError());
	REQUIRE_THAT(stub->GetError(), Contains("decide_token_count: the built-in 'stub' test model has no tokenizer"));
	con.Query("SELECT decide_register_model('remote-x', 'liquid')");
	auto remote = con.Query("SELECT decide_token_count('ab', model := 'remote-x')");
	REQUIRE(remote->HasError());
	REQUIRE_THAT(remote->GetError(), Contains("model 'remote-x' is a liquid model, and only local models can count tokens"));
	REQUIRE_THAT(remote->GetError(), Contains("Fix: pass a local model"));
	auto none = con.Query("SELECT decide_token_count('ab')");
	REQUIRE(none->HasError());
	REQUIRE_THAT(none->GetError(), Contains("no model selected"));
}

TEST_CASE("local files are validated beyond existence", "[anofox_decide][local]") {
	SECTION("graph kinds are classified from the first bytes") {
		REQUIRE(DecideClassifyNonGraph("", 0) == "empty");
		REQUIRE(DecideClassifyNonGraph(string("\x08\x07\x12\x00", 4), 4).empty());
		REQUIRE(DecideClassifyNonGraph(string("\x08\x08\x12\x07pytorch", 11), 400000).empty());
		string st("\x36\0\0\0\0\0\0\0{\"w\":{}}", 16);
		REQUIRE(DecideClassifyNonGraph(st, 100) == "safetensors");
		// a length that does not fit the file is not a safetensors header
		REQUIRE(DecideClassifyNonGraph(st, 20).empty());
		REQUIRE(DecideClassifyNonGraph("  {\"a\": 1}", 10) == "json");
		REQUIRE(DecideClassifyNonGraph("<!DOCTYPE html>", 15) == "html");
		REQUIRE(DecideClassifyNonGraph("# Title\nsome text\n", 19) == "text");
		REQUIRE(DecideClassifyNonGraph("Natural-language \xE2\x80\x94 decisions, Stra\xC3\x9F", 30) == "text");
		REQUIRE(DecideClassifyNonGraph("ends in the middle \xE2\x80", 40) == "text");
		REQUIRE(DecideClassifyNonGraph(string("\x80\x04\x95", 3), 3) == "pickle");
		REQUIRE(DecideClassifyNonGraph(string("PK\x03\x04rest", 8), 8) == "zip");
		REQUIRE(DecideClassifyNonGraph("GGUF\x03", 5) == "gguf");
	}
	SECTION("messages say what the file is and what to pass") {
		auto msg = DecideNonGraphMessage("safetensors", "w.safetensors", "decide_register_model");
		REQUIRE_THAT(msg, Contains("decide_register_model: the graph file 'w.safetensors' is a safetensors weights "
		                           "file, not an ONNX graph. Fix: pass the .onnx file that tools/export_julia wrote"));
	}
}

TEST_CASE("decide_models readiness uses the registration checks", "[anofox_decide][local]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto entry = TinyEntry();
	auto ok = DecideDescribeModel(*con.context, entry);
	REQUIRE(ok.ready);
	entry.graph_path = "test/fixtures/fake_weights.safetensors";
	auto bad = DecideDescribeModel(*con.context, entry);
	REQUIRE_FALSE(bad.ready);
	REQUIRE_THAT(bad.detail, Contains("is a safetensors weights file, not an ONNX graph"));
	entry = TinyEntry();
	entry.tokenizer_path = "test/fixtures/unigram_tokenizer.json";
	auto uni = DecideDescribeModel(*con.context, entry);
	REQUIRE_FALSE(uni.ready);
	REQUIRE_THAT(uni.detail, Contains("decide_doctor: the tokenizer file"));
	REQUIRE_THAT(uni.detail, Contains("is a Unigram tokenizer"));
}

namespace {

string OpenError(Connection &con, const string &path, const char *function = "decide_probability") {
	try {
		DecideLocalSession::Open(*con.context, path, function);
	} catch (std::exception &e) {
		return e.what();
	}
	return "";
}

} // namespace

TEST_CASE("a graph that cannot be opened is reported in the project's error shape", "[anofox_decide][local]") {
	DuckDB db(nullptr);
	Connection con(db);
	SECTION("a text file is not a readable model") {
		auto msg = OpenError(con, "test/fixtures/not_a_model.txt");
		INFO(msg);
		REQUIRE_THAT(msg, Contains("decide_probability: the graph 'test/fixtures/not_a_model.txt' is not a readable ONNX "
		                           "model"));
		REQUIRE_THAT(msg, Contains(" Fix: pass the .onnx file the exporter wrote"));
		REQUIRE_THAT(msg, !Contains("Schema error"));
	}
	SECTION("a weights file is not a readable model") {
		auto msg = OpenError(con, "test/fixtures/fake_weights.safetensors", "decide_doctor");
		INFO(msg);
		REQUIRE_THAT(msg, Contains("decide_doctor: "));
		REQUIRE_THAT(msg, Contains(" Fix: "));
	}
	SECTION("a graph with other inputs gets a name diff, not a count check") {
		auto msg = OpenError(con, "test/fixtures/wrong_inputs.onnx");
		INFO(msg);
		REQUIRE_THAT(msg, Contains("decide_probability: the graph 'test/fixtures/wrong_inputs.onnx' has the inputs 'x', "
		                           "but a local model is fed 'input_ids', 'attention_mask', 'marker_pos', 'marker_mask', "
		                           "'qtype'; missing 'input_ids', 'attention_mask', 'marker_pos', 'marker_mask', 'qtype'; "
		                           "not used 'x'"));
		REQUIRE_THAT(msg, Contains(" Fix: this is not a scores graph from tools/export_julia"));
	}
	SECTION("a graph that is not a scores graph is told so, even when it also uses an op the engine lacks") {
		// The input contract is checked before the op coverage on both engines: the fix is to export again, not to switch engine.
		auto msg = OpenError(con, "test/fixtures/wrong_inputs_unsupported_op.onnx");
		INFO(msg);
		REQUIRE_THAT(msg, Contains("has the inputs 'x', but a local model is fed"));
		REQUIRE_THAT(msg, Contains(" Fix: this is not a scores graph from tools/export_julia"));
	}
	SECTION("the exception types are expected user errors (no report-it footer)") {
		REQUIRE_THROWS_AS(DecideLocalSession::Open(*con.context, "test/fixtures/not_a_model.txt"), InvalidInputException);
		REQUIRE_THROWS_AS(DecideLocalSession::Open(*con.context, "test/fixtures/wrong_inputs.onnx"), InvalidInputException);
	}
	SECTION("the tiny fixture still opens") {
		REQUIRE(OpenError(con, "test/fixtures/julia1_tiny.onnx").empty());
	}
}

TEST_CASE("the input contract check names the missing and the unused inputs", "[anofox_decide][local]") {
	REQUIRE_THROWS_WITH(DecideRequireGraphInputs({"x", "attention_mask"}, {"input_ids", "attention_mask"},
	                                             "decide_probability", "x.onnx"),
	                    Contains("has the inputs 'x', 'attention_mask', but a local model is fed 'input_ids', "
	                             "'attention_mask'; missing 'input_ids'; not used 'x'"));
	DecideRequireGraphInputs({"b", "a"}, {"a", "b"}, "decide_probability", "x.onnx");
}

TEST_CASE("local end-to-end over real Julia-1", "[anofox_decide][local]") {
	const char *weights = std::getenv("JULIA_WEIGHTS_DIR");
	const char *graph = std::getenv("JULIA_ONNX");
	if (!weights || !graph) {
		WARN("skipped (needs JULIA_WEIGHTS_DIR + JULIA_ONNX: 577MB graph, not committed)");
		return;
	}
	DuckDB db(nullptr);
	Connection con(db);
	DecideModelEntry entry;
	entry.id = "julia-1";
	entry.provider = "local";
	entry.mode = "local";
	entry.graph_path = graph;
	entry.tokenizer_path = std::string(weights) + "/tokenizer/tokenizer.json";

	DecideQuestion refund;
	refund.id = "refund";
	refund.kind = "noul";
	refund.instruction = "A refund is requested.";
	DecideQuestion dept;
	dept.id = "dept";
	dept.kind = "choice";
	dept.instruction = "Which team owns this?";
	dept.options = {"billing", "defect", "other"};

	// Noul markers are the [false, true] labels (upstream typed.py): the
	// expectation is P(true-marker) for exactly that option set, recorded
	// from the reference pipeline (not the golden-row options).
	auto prob = DecideLocalScore(*con.context, entry, "The customer explicitly asks for a refund.", {refund});
	REQUIRE(std::fabs(prob[0].probability - 0.999385) < 1e-4);

	auto choice = DecideLocalScore(*con.context, entry, "My invoice charges twice the agreed amount.", {dept});
	REQUIRE(choice[0].choice == "other");
	REQUIRE(std::fabs(choice[0].probability - 0.893489) < 1e-4);

	// Score: expected level index recorded from upstream julia.inference.TransformerEngine.predict
	// (julia/typed.py: the rubric descriptions are the labels, score = sum(i * p_i)).
	auto frustrated = ScoreQ("How frustrated is the writer?", {"calm", "frustrated", "angry"});
	auto s1 = DecideLocalScore(*con.context, entry, "Help! My payouts have been failing for 3 days!", {frustrated});
	REQUIRE(std::fabs(s1[0].expected - 1.0014810) < 1e-4);
	REQUIRE(s1[0].distribution.size() == 3);
	auto s2 = DecideLocalScore(*con.context, entry, "I was charged twice, please refund the extra 49 EUR.",
	                           {ScoreQ("How urgent is this?", {"can wait", "this week", "today"})});
	REQUIRE(std::fabs(s2[0].expected - 1.0220395) < 1e-4);
}

TEST_CASE("local end-to-end over real Laya multilingual", "[anofox_decide][local]") {
	const char *dir = std::getenv("LAYA_MULTILINGUAL_DIR");
	const char *graph = std::getenv("LAYA_ONNX");
	if (!dir || !graph) {
		WARN("skipped (needs LAYA_MULTILINGUAL_DIR + LAYA_ONNX: 1.3GB graph, not committed)");
		return;
	}
	DuckDB db(nullptr);
	Connection con(db);
	DecideModelEntry entry;
	entry.id = "laya-ml";
	entry.provider = "local";
	entry.mode = "local";
	entry.profile = "laya";
	entry.graph_path = graph;
	entry.tokenizer_path = std::string(dir) + "/tokenizer/tokenizer.json";
	entry.config_path = std::string(dir) + "/rl_agent_config.json";

	DecideQuestion refund;
	refund.id = "refund";
	refund.kind = "noul";
	refund.instruction = "A refund is requested.";
	DecideQuestion team;
	team.id = "team";
	team.kind = "choice";
	team.instruction = "Which team owns this?";
	team.options = {"billing", "defect", "other"};

	// Values recorded from the upstream RLAgent.system_one (rl_agent_api.py,
	// CPU fp32) on the same texts; upstream rounds to 4 decimals.
	auto a = DecideLocalScore(*con.context, entry,
	                          "I was charged twice for my March invoice, please refund the extra 49 EUR.",
	                          {refund, team});
	REQUIRE(std::fabs(a[0].probability - 0.9948) < 2e-4);
	REQUIRE(a[1].choice == "billing");
	auto b = DecideLocalScore(*con.context, entry, "Thanks for the quick help yesterday, everything works now!",
	                          {refund, team});
	REQUIRE(b[0].probability < 0.01);
	REQUIRE(b[1].choice == "other");
	// Mixed batch: 2-marker noul next to a 3-marker choice keeps per-row
	// distributions sized to their own options.
	REQUIRE(b[1].distribution.size() == 3);

	// Score: expected levels recorded from upstream RLAgent.system_one (rendered "level <i>: <text>"
	// options, 4-decimal rounding upstream).
	auto frustrated = ScoreQ("How frustrated is the writer?", {"calm", "frustrated", "angry"});
	auto s1 = DecideLocalScore(*con.context, entry, "Help! My payouts have been failing for 3 days!", {frustrated});
	REQUIRE(std::fabs(s1[0].expected - 1.0581) < 2e-4);
	auto s2 = DecideLocalScore(*con.context, entry, "Thanks, everything works now!", {frustrated});
	REQUIRE(std::fabs(s2[0].expected - 0.5510) < 2e-4);
	auto s3 = DecideLocalScore(*con.context, entry, "I was charged twice, please refund the extra 49 EUR.",
	                           {ScoreQ("How urgent is this?", {"can wait", "this week", "today"})});
	REQUIRE(std::fabs(s3[0].expected - 1.8222) < 2e-4);
}

TEST_CASE("local end-to-end over real Laya typed-decisions", "[anofox_decide][local]") {
	const char *dir = std::getenv("LAYA_TYPED_DIR");
	const char *graph = std::getenv("LAYA_TYPED_ONNX");
	if (!dir || !graph) {
		WARN("skipped (needs LAYA_TYPED_DIR + LAYA_TYPED_ONNX: 1.7GB graph, not committed)");
		return;
	}
	DuckDB db(nullptr);
	Connection con(db);
	DecideModelEntry entry;
	entry.id = "laya-td";
	entry.provider = "local";
	entry.mode = "local";
	entry.profile = "laya";
	entry.graph_path = graph;
	entry.tokenizer_path = std::string(dir) + "/tokenizer/tokenizer.json";
	entry.config_path = std::string(dir) + "/rl_agent_config.json";

	DecideQuestion refund;
	refund.id = "refund";
	refund.kind = "noul";
	refund.instruction = "A refund is requested.";
	DecideQuestion team;
	team.id = "team";
	team.kind = "choice";
	team.instruction = "Which team owns this?";
	team.options = {"billing", "defect", "other"};

	// Recorded from upstream RLAgent.system_one (CPU fp32). Exercises the
	// ByteLevel tokenizer, the rendered noul options and the calibration
	// temperatures (noul:2 -> 1.98, choice:3-5 -> 1.76).
	auto a = DecideLocalScore(*con.context, entry,
	                          "I was charged twice for my March invoice, please refund the extra 49 EUR.",
	                          {refund, team});
	REQUIRE(std::fabs(a[0].probability - 0.7312) < 2e-4);
	REQUIRE(a[1].choice == "billing");
	REQUIRE(std::fabs(a[1].probability - 0.7051) < 2e-4);
	auto b = DecideLocalScore(*con.context, entry, "Do you have an office in Munich? We would like to visit.",
	                          {refund, team});
	REQUIRE(std::fabs(b[0].probability - 0.1038) < 2e-4);
	REQUIRE(b[1].choice == "other");

	// Score, with the score:3-5 calibration temperature (upstream RLAgent.system_one).
	auto frustrated = ScoreQ("How frustrated is the writer?", {"calm", "frustrated", "angry"});
	auto s1 = DecideLocalScore(*con.context, entry, "Help! My payouts have been failing for 3 days!", {frustrated});
	REQUIRE(std::fabs(s1[0].expected - 1.4665) < 2e-4);
	auto s2 = DecideLocalScore(*con.context, entry, "Thanks, everything works now!", {frustrated});
	REQUIRE(std::fabs(s2[0].expected - 0.1438) < 2e-4);
}

// ONNX Runtime is gone: every in-process session runs on the ggml engine, and the development switch that chose between the two
// (anofox_decide_local_engine, never released) is removed. [removed]
TEST_CASE("local engine: every session runs on ggml, and the removed engine switch is unknown", "[anofox_decide][local]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto session = DecideLocalSession::Open(*con.context, "test/fixtures/julia1_tiny.onnx");
	REQUIRE(session->Engine() == "ggml");
	auto r = con.Query("SET anofox_decide_local_engine = 'ort'"); // [removed] the switch
	REQUIRE(r->HasError());
	REQUIRE_THAT(r->GetError(), Contains("anofox_decide_local_engine")); // [removed]: unknown
}

// ggml against ONNX Runtime on the random-init fixtures, both load paths: a full graph (inline weights) and a weight-free graph with the
// safetensors injected by name (how the catalog models load). Raw scores must agree to float rounding; this is the parity check that
// runs without real weights. The reference is ONNX Runtime 1.29's output on this batch, recorded before ONNX Runtime was removed
// (anofox-decide 2432b2f); -10000 is the head's score for a masked marker.
TEST_CASE("local ggml engine: the tiny fixtures score like ONNX Runtime did on both load paths", "[anofox_decide][local]") {
	DecideLocalBatch batch;
	batch.batch = 2;
	batch.seq = 8;
	batch.markers = 2;
	batch.ids = {2, 9, 7, 1, 0, 0, 0, 0, 2, 9, 10, 1, 5, 6, 0, 0};
	batch.mask = {1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0};
	batch.marker_pos = {1, 2, 1, 2};
	batch.marker_mask = {1, 1, 1, 0};
	batch.qtype = {0, 2};
	auto compare = [&](const std::function<shared_ptr<DecideLocalSession>(Connection &)> &open, const vector<vector<float>> &ort) {
		DuckDB db(nullptr);
		Connection con(db);
		REQUIRE(!con.Query("SET anofox_decide_device = 'cpu'")->HasError()); // an installed plugin must not serve the CPU check
		auto session = open(con);
		REQUIRE(session->Engine() == "ggml");
		auto ggml = session->Score(batch);
		REQUIRE(ggml.size() == ort.size());
		for (size_t b = 0; b < ort.size(); b++) {
			REQUIRE(ggml[b].size() == ort[b].size());
			for (size_t m = 0; m < ort[b].size(); m++) {
				INFO("row " << b << " marker " << m << ": ggml " << ggml[b][m] << ", ort " << ort[b][m]);
				REQUIRE(std::fabs(ggml[b][m] - ort[b][m]) <= 1e-5f * std::max(1.0f, std::fabs(ort[b][m])));
			}
		}
	};
	SECTION("a full graph with its weights inside (a user-registered model)") {
		compare([](Connection &con) { return DecideLocalSession::Open(*con.context, "test/fixtures/julia1_tiny.onnx"); },
		        {{0.312846601f, 0.134577602f}, {0.144864768f, -10000.0f}});
	}
	SECTION("a weight-free graph with injected safetensors (a catalog model)") {
		unordered_map<string, string> res;
		auto read = [](const char *path) {
			std::ifstream f(path, std::ios::binary);
			return string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
		};
		res["graph_test_tiny"] = read("test/fixtures/local_tiny/graph_tiny.onnx");
		res["tensor_map_test_tiny.json"] = read("test/fixtures/local_tiny/tensor_map_tiny.json");
		DecideSetTestResources(std::move(res));
		struct Reset {
			~Reset() {
				DecideSetTestResources({}); // also when a REQUIRE below fails
			}
		} reset;
		DecideModelEntry entry = TinyEntry();
		entry.graph_path.clear();
		entry.bundled_graph = "graph_test_tiny";
		entry.bundled_map = "tensor_map_test_tiny.json";
		entry.weights_path = "test/fixtures/local_tiny/tiny.safetensors";
		compare([&](Connection &con) { return DecideLocalSession::Open(*con.context, entry); },
		        {{0.312853515f, 0.134633958f}, {0.14479211f, -10000.0f}});
	}
}

// The Julia-2 profile without the checkpoint (tools/export_julia/scripts/make_julia2_fixture.py): the prompt upstream renders, its token ids,
// and a random-init network whose PyTorch scores are in golden.json.
namespace {

struct Julia2Case {
	string text;
	DecideQuestion question;
	vector<int64_t> ids;
	vector<double> scores;
};

string ReadWhole(const char *path) {
	std::ifstream f(path, std::ios::binary);
	return string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

vector<Julia2Case> Julia2Cases() {
	using namespace duckdb_yyjson; // NOLINT
	const auto bytes = ReadWhole("test/fixtures/local_julia2/golden.json");
	auto doc = yyjson_read(bytes.c_str(), bytes.size(), 0);
	REQUIRE(doc);
	vector<Julia2Case> out;
	size_t i, n, j, m;
	yyjson_val *entry, *v;
	auto str = [](yyjson_val *s) { return string(yyjson_get_str(s), yyjson_get_len(s)); };
	yyjson_arr_foreach(yyjson_doc_get_root(doc), i, n, entry) {
		Julia2Case c;
		c.text = str(yyjson_obj_get(entry, "text"));
		c.question.id = "q";
		c.question.kind = str(yyjson_obj_get(entry, "kind"));
		c.question.instruction = str(yyjson_obj_get(entry, "question"));
		yyjson_arr_foreach(yyjson_obj_get(entry, "options"), j, m, v) {
			c.question.options.push_back(str(v));
		}
		yyjson_arr_foreach(yyjson_obj_get(entry, "ids"), j, m, v) {
			c.ids.push_back(yyjson_get_sint(v));
		}
		yyjson_arr_foreach(yyjson_obj_get(entry, "scores"), j, m, v) {
			c.scores.push_back(yyjson_get_num(v));
		}
		out.push_back(std::move(c));
	}
	yyjson_doc_free(doc);
	REQUIRE(out.size() >= 6);
	return out;
}

} // namespace

TEST_CASE("Julia-2: the prompt is upstream's, token by token", "[anofox_decide][local][julia2]") {
	DecideTokenizer tok;
	tok.Load("test/fixtures/local_julia2/tokenizer.json");
	REQUIRE(tok.Specials().pad == 600);
	for (auto &c : Julia2Cases()) {
		INFO(c.question.instruction);
		auto row = DecideCollateJulia2Row(tok, c.text, c.question.instruction, c.question.kind, c.question.options, 8192);
		REQUIRE(row.ids == c.ids);
		REQUIRE(row.markers == vector<int64_t>(c.scores.size(), (int64_t)c.ids.size() - 1));
		REQUIRE_FALSE(row.truncation.Any());
	}
	SECTION("a text that does not fit is cut at its end; the question and the options stay whole") {
		string text;
		for (int i = 0; i < 400; i++) {
			text += "Größe " + std::to_string(i) + ". ";
		}
		const auto frame = (int64_t)tok.Encode("### State\n\n\n### Question (noul)\nOk?\n\n### Options\nA. true: Yes\nB. false: No\n\n### Answer:").size();
		auto full = DecideCollateJulia2Row(tok, text, "Ok?", "noul", {}, 100000);
		for (int64_t limit : {frame + 1, frame + 40, (int64_t)512, (int64_t)full.ids.size() - 1}) {
			INFO("limit " << limit);
			auto row = DecideCollateJulia2Row(tok, text, "Ok?", "noul", {}, limit);
			REQUIRE((int64_t)row.ids.size() <= limit);
			if (limit >= 512) {
				REQUIRE((int64_t)row.ids.size() > limit - 60); // the cut does not throw away much more than it must
			}
			REQUIRE(vector<int64_t>(row.ids.end() - 20, row.ids.end()) == vector<int64_t>(full.ids.end() - 20, full.ids.end()));
			REQUIRE(row.truncation.Any());
			REQUIRE(row.truncation.state_kept < row.truncation.state_tokens);
		}
		REQUIRE_THROWS_WITH(DecideCollateJulia2Row(tok, text, "Ok?", "noul", {}, frame), Contains("leaves no room for the text"));
	}
	SECTION("option counts") {
		vector<string> many(255, "x");
		REQUIRE(DecideCollateJulia2Row(tok, "t", "q?", "choice", many, 8192).markers.size() == 255);
		many.push_back("x");
		REQUIRE_THROWS_WITH(DecideCollateJulia2Row(tok, "t", "q?", "choice", many, 8192, "decide_choice", "dept"),
		                    Contains("question 'dept' has 256 options, but this model needs 2 to 255"));
		REQUIRE_THROWS_WITH(DecideCollateJulia2Row(tok, "t", "q?", "choice", {"a"}, 8192, "decide_choice", "dept"), Contains("has 1 option,"));
		REQUIRE_THROWS_WITH(DecideCollateJulia2Row(tok, "t", "", "noul", {}, 8192), Contains("empty instruction"));
	}
}

TEST_CASE("Julia-2: the random-init network answers like PyTorch, yes first, alone and in one batch", "[anofox_decide][local][julia2]") {
	unordered_map<string, string> res;
	res["graph_test_julia2"] = ReadWhole("test/fixtures/local_julia2/graph_julia2_tiny.onnx");
	res["tensor_map_test_julia2.json"] = ReadWhole("test/fixtures/local_julia2/tensor_map_julia2_tiny.json");
	DecideSetTestResources(std::move(res));
	struct Reset {
		~Reset() {
			DecideSetTestResources({});
		}
	} reset;
	DecideModelEntry entry = TinyEntry();
	entry.graph_path.clear();
	entry.profile = "julia-2";
	entry.bundled_graph = "graph_test_julia2";
	entry.bundled_map = "tensor_map_test_julia2.json";
	entry.weights_path = "test/fixtures/local_julia2/tiny.safetensors";
	entry.tokenizer_path = "test/fixtures/local_julia2/tokenizer.json";
	DuckDB db(nullptr);
	Connection con(db);
	REQUIRE(!con.Query("SET anofox_decide_device = 'cpu'")->HasError());
	const auto cases = Julia2Cases();
	auto check = [&](const Julia2Case &c, const DecideAnswer &a) {
		INFO(c.question.instruction);
		double total = 0;
		for (auto s : c.scores) {
			total += std::exp(s);
		}
		if (c.question.kind == "noul") {
			REQUIRE(std::fabs(a.probability - std::exp(c.scores[0]) / total) < 1e-5);
			return;
		}
		REQUIRE(a.distribution.size() == c.scores.size());
		for (size_t i = 0; i < c.scores.size(); i++) {
			REQUIRE(a.distribution[i].first == c.question.options[i]);
			REQUIRE(std::fabs(a.distribution[i].second - std::exp(c.scores[i]) / total) < 1e-5);
		}
	};
	vector<vector<DecideQuestion>> questions;
	for (auto &c : cases) {
		check(c, DecideLocalScore(*con.context, entry, c.text, {c.question})[0]);
		questions.push_back({c.question});
	}
	vector<DecideLocalRequest> requests;
	for (size_t i = 0; i < cases.size(); i++) {
		DecideLocalRequest r;
		r.state = &cases[i].text;
		r.questions = &questions[i];
		requests.push_back(r);
	}
	vector<vector<DecideAnswer>> answers;
	vector<std::exception_ptr> errors;
	DecideLocalScoreMany(*con.context, entry, requests, 1000000, "decide", answers, errors); // one batch, padded on the right
	for (size_t i = 0; i < cases.size(); i++) {
		REQUIRE_FALSE(errors[i]);
		check(cases[i], answers[i][0]);
	}
}

// Crew review: the session cache held its one lock through every slow load (a first load of one model stalled every other model's
// scoring), and never evicted: each SET threads / engine / device switch kept another full copy of the weights.
TEST_CASE("keyed cache: one build per key, other keys build meanwhile, a group keeps one variant", "[anofox_decide][local][cache]") {
	using Cache = DecideKeyedCache<int>;
	SECTION("concurrent callers of one missing key build it once") {
		Cache cache;
		std::atomic<int> builds {0};
		std::vector<std::thread> threads;
		std::vector<std::shared_ptr<int>> got(4);
		for (int t = 0; t < 4; t++) {
			threads.emplace_back([&, t] {
				got[t] = cache.GetOrBuild("m@2", "m", [&] {
					builds++;
					std::this_thread::sleep_for(std::chrono::milliseconds(50));
					return Cache::Built {std::make_shared<int>(7), 100};
				});
			});
		}
		for (auto &th : threads) {
			th.join();
		}
		REQUIRE(builds == 1);
		for (auto &g : got) {
			REQUIRE(g == got[0]);
		}
		REQUIRE(cache.Bytes() == 100);
	}
	SECTION("a slow build of one key does not hold up another key") {
		Cache cache;
		std::atomic<bool> b_started {false};
		bool a_saw_b = false;
		std::thread a([&] {
			cache.GetOrBuild("a", "a", [&] {
				// waits (bounded) for b's build to start: with one lock for every build, b could not start until a returned
				for (int i = 0; i < 200 && !b_started; i++) {
					std::this_thread::sleep_for(std::chrono::milliseconds(5));
				}
				a_saw_b = b_started;
				return Cache::Built {std::make_shared<int>(1), 1};
			});
		});
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
		cache.GetOrBuild("b", "b", [&] {
			b_started = true;
			return Cache::Built {std::make_shared<int>(2), 1};
		});
		a.join();
		REQUIRE(a_saw_b);
	}
	SECTION("a new variant of a group evicts the old one; values handed out live on") {
		Cache cache;
		auto old_value = cache.GetOrBuild("m@2", "m", [] { return Cache::Built {std::make_shared<int>(2), 1000}; });
		cache.GetOrBuild("x@2", "x", [] { return Cache::Built {std::make_shared<int>(9), 10}; });
		auto new_value = cache.GetOrBuild("m@3", "m", [] { return Cache::Built {std::make_shared<int>(3), 1200}; });
		REQUIRE(*old_value == 2); // still usable by whoever holds it
		REQUIRE(cache.Entries().size() == 2);
		REQUIRE(cache.Bytes() == 1210);
		cache.EraseIf([](const int &v) { return v == 9; });
		REQUIRE(cache.Bytes() == 1200);
	}
	SECTION("a failed build caches nothing and the next call builds again") {
		Cache cache;
		REQUIRE_THROWS(cache.GetOrBuild("k", "k", []() -> Cache::Built { throw std::runtime_error("load failed"); }));
		auto v = cache.GetOrBuild("k", "k", [] { return Cache::Built {std::make_shared<int>(5), 1}; });
		REQUIRE(*v == 5);
	}
}

TEST_CASE("local sessions: SET threads replaces the model's session instead of adding a second copy", "[anofox_decide][local][cache]") {
	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	REQUIRE_FALSE(con.Query("SELECT decide_register_model('tiny-cache', 'local', 'test/fixtures/julia1_tiny.onnx', 'test/fixtures/tiny_tokenizer.json')")->HasError());
	for (int threads : {2, 3, 2}) {
		REQUIRE_FALSE(con.Query("SET threads = " + std::to_string(threads))->HasError());
		REQUIRE_FALSE(con.Query("SELECT decide_probability('x', 'y?', model := 'tiny-cache')")->HasError());
		auto r = con.Query("SELECT count(*) FROM __anofox_decide_local_sessions() WHERE model LIKE '%julia1_tiny.onnx%'");
		REQUIRE_FALSE(r->HasError());
		INFO("threads " << threads);
		REQUIRE(duckdb_compat::ResultValue(*r, 0, 0) == Value::BIGINT(1));
	}
}

TEST_CASE("Ctrl-C stops a chunk of local texts between model runs", "[anofox_decide][local][interrupt]") {
	// One DuckDB chunk is up to 2048 texts and DuckDB checks for an interrupt only between chunks: a chunk of long texts ran to its end
	// (minutes on a large model) after Ctrl-C. The local scorer checks between model runs.
	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	REQUIRE_FALSE(con.Query("SELECT decide_register_model('tiny-int', 'local', 'test/fixtures/julia1_tiny.onnx', 'test/fixtures/tiny_tokenizer.json')")->HasError());
	REQUIRE_FALSE(con.Query("CREATE TABLE t AS SELECT 'ticket ' || i || ' ' || repeat('ab cd ef ', 40 + i % 50) AS text FROM range(2048) r(i)")->HasError());
	const string q = "SELECT sum(decide_probability(text, 'y?', model := 'tiny-int')) FROM t";
	for (const char *batching : {"0", "16384"}) { // one run per text, and cross-row batches
		INFO("anofox_decide_batch_tokens = " << batching);
		REQUIRE_FALSE(con.Query(string("SET anofox_decide_batch_tokens = ") + batching)->HasError());
		decltype(con.Query(q)) result;
		const auto t0 = std::chrono::steady_clock::now();
		std::thread runner([&] { result = con.Query(q); });
		std::this_thread::sleep_for(std::chrono::milliseconds(500));
		con.Interrupt();
		runner.join();
		const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		REQUIRE(result->HasError());
		REQUIRE_THAT(result->GetError(), Catch::Matchers::Contains("Interrupted"));
		REQUIRE(seconds < 2.0); // the whole chunk takes about 5 s
	}
}

TEST_CASE("local shapes: questions with different option counts and texts of nearby lengths share one compiled graph", "[anofox_decide][local][shapes]") {
	// Every distinct (rows, tokens, markers) shape is a graph the engine compiles and keeps: the markers (one per option) and the text
	// length are bucketed so a table of real questions compiles a handful of graphs, not one per option count and length.
	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	REQUIRE_FALSE(con.Query("SELECT decide_register_model('tiny-shapes', 'local', 'test/fixtures/julia1_tiny.onnx', 'test/fixtures/tiny_tokenizer.json')")->HasError());
	// (within one 8-token step of the CPU: 3 and 4 options round to 4 markers, the texts differ by a token)
	for (const char *q : {"SELECT decide_choice('ab ab ab', 'pick?', ['a', 'b', 'c'], model := 'tiny-shapes')",
	                      "SELECT decide_choice('ab ab ab', 'pick?', ['a', 'b', 'c', 'd'], model := 'tiny-shapes')",
	                      "SELECT decide_choice('ab ab ab ab', 'pick?', ['a', 'b', 'c', 'd'], model := 'tiny-shapes')"}) {
		REQUIRE_FALSE(con.Query(q)->HasError());
	}
	auto r = con.Query("SELECT compiles FROM __anofox_decide_local_sessions() WHERE model LIKE '%julia1_tiny.onnx%'");
	REQUIRE_FALSE(r->HasError());
	REQUIRE(r->RowCount() == 1);
	REQUIRE(duckdb_compat::ResultValue(*r, 0, 0) == Value::BIGINT(1));
}

// The 32-token steps cost ~20% on the CPU for the Laya models on the 200-ticket evaluation (short tickets padded by up to 31 tokens,
// against a ~7 ms compile): the CPU pads to 8-token steps (exact lengths measured the same), the GPU plugins keep 32.
TEST_CASE("padded lengths: fine steps on the CPU, coarse on a GPU, never below the text or above the window", "[anofox_decide][local][shapes]") {
	REQUIRE(DecidePaddedLength(100, 1024, true) == 104);
	REQUIRE(DecidePaddedLength(100, 1024, false) == 128);
	REQUIRE(DecidePaddedLength(104, 1024, true) == 104);
	REQUIRE(DecidePaddedLength(600, 1024, true) == 608);
	REQUIRE(DecidePaddedLength(1500, 8192, true) == 1504);
	REQUIRE(DecidePaddedLength(3000, 8192, true) == 3008);
	REQUIRE(DecidePaddedLength(3000, 8192, false) == 3072);
	REQUIRE(DecidePaddedLength(1020, 1022, true) == 1022); // capped at the window
	REQUIRE(DecidePaddedLength(1, 1024, true) == 8);
}

TEST_CASE("shape policy: compiling engines bucket shapes, MLX runs exact shapes", "[anofox_decide][local][shapes]") {
	// The ggml engine compiles a graph per input shape (CPU and the CUDA/ROCm plugins): lengths, markers and GPU rows are bucketed so
	// few graphs serve every text. MLX builds its graph lazily on every call and compiles nothing per shape: padding is pure extra work
	// there (the M3 evaluation ran ~1.4x slower than decide's earlier MLX plugin, which used exact shapes).
	const auto cpu = DecideShapePolicyFor("");
	REQUIRE(cpu.bucket_lengths);
	REQUIRE(cpu.fine_lengths); // a CPU compile is cheap (~7 ms): 8-token steps, not 32
	REQUIRE(cpu.round_markers);
	REQUIRE_FALSE(cpu.pow2_rows);
	for (const char *gpu : {"ggml", "cuda", "rocm"}) { // the ggml GPU plugin names itself "ggml" (CUDA and ROCm alike)
		const auto p = DecideShapePolicyFor(gpu);
		REQUIRE(p.bucket_lengths);
		REQUIRE_FALSE(p.fine_lengths);
		REQUIRE(p.round_markers);
		REQUIRE(p.pow2_rows);
	}
	const auto mlx = DecideShapePolicyFor("mlx");
	REQUIRE_FALSE(mlx.bucket_lengths);
	REQUIRE_FALSE(mlx.round_markers);
	REQUIRE_FALSE(mlx.pow2_rows);
}

TEST_CASE("batches: the token budget counts the rows and lengths a batch runs with", "[anofox_decide][local][shapes]") {
	const auto gpu = DecideShapePolicyFor("cuda"), cpu = DecideShapePolicyFor("");
	REQUIRE(DecideBatchRows(gpu, 5) == 8);
	REQUIRE(DecideBatchRows(gpu, 8) == 8);
	REQUIRE(DecideBatchRows(cpu, 5) == 5);
	// 5 rows of 100 tokens run as 8 x 128 on a GPU: over a budget of 5 x 128, which they were admitted under before
	const vector<int64_t> same(20, 100);
	REQUIRE(DecideBatchEnd(same, 0, gpu, 1024, 5 * 128) == 4);
	REQUIRE(DecideBatchEnd(same, 0, gpu, 1024, 8 * 128) == 8);
	REQUIRE(DecideBatchEnd(same, 0, cpu, 1024, 5 * 104) == 5); // the CPU runs exactly its rows, at 8-token steps
	REQUIRE(DecideBatchEnd(same, 0, gpu, 1024, 1) == 1);       // one row always fits
	REQUIRE(DecideBatchEnd(same, 18, gpu, 1024, 1 << 20) == 20);
	vector<int64_t> mixed;
	for (int64_t i = 1; i <= 200; i++) {
		mixed.push_back(3 * i);
	}
	for (int64_t budget : {500, 4096, 16384}) {
		for (size_t begin = 0; begin < mixed.size();) {
			const auto end = DecideBatchEnd(mixed, begin, gpu, 1024, budget);
			REQUIRE(end > begin);
			const auto tokens = DecideBatchRows(gpu, (int64_t)(end - begin)) * DecidePaddedLength(mixed[end - 1], 1024, false);
			REQUIRE((end == begin + 1 || tokens <= budget));
			begin = end;
		}
	}
}

TEST_CASE("a tokenizer in use outlives its eviction from the object cache", "[anofox_decide][local][cache]") {
	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	auto evict = [&] { ObjectCache::GetObjectCache(*con.context).Delete("anofox_decide_local_nli"); };
	const string path = "test/fixtures/tiny_tokenizer.json";
	auto held = DecideEnsureTokenizer(*con.context, path, "decide");
	REQUIRE(DecideEnsureTokenizer(*con.context, path, "decide").get() == held.get());
	evict();
	REQUIRE(held.use_count() == 1); // the cache is gone; this is the last owner
	REQUIRE(held->Encode("ab") == std::vector<int32_t> {9, 7});
	REQUIRE(DecideEnsureTokenizer(*con.context, path, "decide").get() != held.get());

	// queries keep scoring and counting while the cache is dropped under them, as under memory pressure
	REQUIRE_FALSE(con.Query("SELECT decide_register_model('tiny-evict', 'local', 'test/fixtures/julia1_tiny.onnx', '" + path + "')")->HasError());
	std::atomic<bool> done {false};
	string error;
	std::thread runner([&] {
		Connection other(db);
		for (int i = 0; i < 5 && error.empty(); i++) {
			auto r = other.Query("SELECT sum(decide_token_count(t, 'tiny-evict')), sum(decide_probability(t, 'y?', model := 'tiny-evict')) "
			                     "FROM (SELECT repeat('ab ', 1 + i::INT % 40) AS t FROM range(20) r(i))");
			if (r->HasError()) {
				error = r->GetError();
			}
		}
		done = true;
	});
	while (!done) {
		evict();
		std::this_thread::sleep_for(std::chrono::microseconds(200));
	}
	runner.join();
	REQUIRE(error == "");
}

TEST_CASE("the weights of cached local sessions count as DuckDB memory", "[anofox_decide][local][cache]") {
	auto reserved = [](Connection &con) {
		auto r = con.Query("SELECT memory_usage_bytes::BIGINT FROM duckdb_memory() WHERE tag = 'EXTENSION'");
		REQUIRE_FALSE(r->HasError());
		return duckdb_compat::ResultValue(*r, 0, 0).GetValue<int64_t>();
	};
	const string graph = "test/fixtures/julia1_tiny.onnx";
	const auto size = (int64_t)ReadWhole(graph.c_str()).size();
	{
		DuckDB db(nullptr);
		Connection con(db);
		const auto before = reserved(con);
		auto session = DecideLocalSession::Open(*con.context, graph);
		REQUIRE(reserved(con) - before == size);
		DecideLocalSession::Open(*con.context, graph);
		REQUIRE(reserved(con) - before == size);
		REQUIRE_FALSE(con.Query("SET threads = 3")->HasError()); // another variant replaces the first
		DecideLocalSession::Open(*con.context, graph);
		REQUIRE(reserved(con) - before == size);
		REQUIRE_THROWS(DecideLocalSession::Open(*con.context, "test/fixtures/nope.onnx"));
		REQUIRE(reserved(con) - before == size);
		ObjectCache::GetObjectCache(*con.context).Delete("anofox_decide_local_nli");
		REQUIRE(reserved(con) == before);
		DecideLocalSession::Open(*con.context, graph);
		REQUIRE(reserved(con) - before == size);
	} // the database goes away with a session in its cache
	shared_ptr<DecideLocalSession> survivor;
	{
		DuckDB db(nullptr);
		Connection con(db);
		survivor = DecideLocalSession::Open(*con.context, graph);
	}
	REQUIRE(survivor->VocabRows() > 0); // and a session somebody still holds does not refer to it
}

TEST_CASE("token ids beyond the model's embedding table are refused before the engine runs", "[anofox_decide][local]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto session = DecideLocalSession::Open(*con.context, "test/fixtures/julia1_tiny.onnx");
	const auto rows = session->VocabRows();
	REQUIRE(rows > 0);
	DecideLocalBatch batch;
	batch.batch = 1;
	batch.seq = 4;
	batch.markers = 2;
	batch.ids = {2, 9, rows - 1, 1};
	batch.mask = {1, 1, 1, 1};
	batch.marker_pos = {1, 2};
	batch.marker_mask = {1, 1};
	batch.qtype = {0};
	REQUIRE_NOTHROW(session->Score(batch));
	const auto runs = session->Runs();
	for (int64_t id : {rows, (int64_t)INT32_MAX, (int64_t)-1}) {
		batch.ids[2] = id;
		REQUIRE_THROWS_AS(session->Score(batch), InvalidInputException);
		REQUIRE_THROWS_WITH(session->Score(batch, "decide_choice"),
		                    Contains("decide_choice: the tokenizer gave the token id " + std::to_string(id)) &&
		                        Contains("only the ids 0 to " + std::to_string(rows - 1)) && Contains("Fix: "));
	}
	REQUIRE(session->Runs() == runs);
	// the graphs that ship with the extension show their vocabulary too (a GPU plugin gets these bytes)
	for (const char *model : {"julia-1", "julia-2", "laya-multilingual", "laya-typed-decisions"}) {
		INFO(model);
		const auto bytes = ReadWhole((string("resources/graph_") + model + ".onnx").c_str());
		REQUIRE(DecideGraphVocabRows(bytes.data(), bytes.size()) > 50000);
	}
	REQUIRE(DecideGraphVocabRows("junk", 4) == 0);
}

TEST_CASE("Julia-2: a text far beyond the limit is refused or cut without tokenizing it over and over", "[anofox_decide][local][julia2]") {
	DecideTokenizer tok;
	tok.Load("test/fixtures/local_julia2/tokenizer.json");
	string text;
	while (text.size() < 1000000) {
		text += "Größe 12. ";
	}
	int64_t polls = 0; // one per piece of text, so a measure of the tokenizing done
	auto count = [&] {
		polls++;
		return false;
	};
	tok.Encode(text, count);
	const auto once = polls;

	polls = 0;
	REQUIRE_THROWS_WITH(DecideCollateJulia2Row(tok, text, "Ok?", "noul", {}, 512, "decide_probability", "", true, count),
	                    Contains("decide_probability: the text is ") && Contains("tokens but the local model reads at most") &&
	                        Contains("anofox_decide_max_length = 512"));
	REQUIRE(polls < once + once / 10); // the text once, for its exact length in the message, and no search for the cut

	polls = 0;
	const auto cut = DecideCollateJulia2Row(tok, text, "Ok?", "noul", {}, 512, "decide_probability", "", false, count);
	REQUIRE(polls < once / 10);
	REQUIRE(cut.ids.size() <= 512);
	REQUIRE(cut.ids.size() > 512 - 60);
	REQUIRE(cut.truncation.StateCut());
	// the same prompt as for a text that is only a little too long
	const auto shorter = DecideCollateJulia2Row(tok, text.substr(0, 11 * 600), "Ok?", "noul", {}, 512);
	const auto common = std::min(cut.ids.size(), shorter.ids.size()) - 60;
	REQUIRE(vector<int64_t>(cut.ids.begin(), cut.ids.begin() + common) == vector<int64_t>(shorter.ids.begin(), shorter.ids.begin() + common));
	REQUIRE(vector<int64_t>(cut.ids.end() - 20, cut.ids.end()) == vector<int64_t>(shorter.ids.end() - 20, shorter.ids.end()));

	SECTION("many bytes that are few tokens still fit whole") {
		// a tokenizer with one token for 64 dots: 40000 dots are 625 tokens, though more than 16 bytes for each of the 2000 allowed
		std::ifstream in("test/fixtures/local_julia2/tokenizer.json");
		string json((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
		const string dots(64, '.');
		const auto at = json.find("\"added_tokens\"");
		const auto open = json.find('[', at) + 1;
		json.insert(open, "{\"id\": 599, \"content\": \"" + dots + "\", \"special\": false, \"normalized\": false},");
		DecideTokenizer wide;
		wide.Parse(json, "wide.json");
		const auto row = DecideCollateJulia2Row(wide, string(40000, '.'), "Ok?", "noul", {}, 2000);
		REQUIRE_FALSE(row.truncation.Any());
		REQUIRE(std::count(row.ids.begin(), row.ids.end(), 599) == 625);
	}
}

TEST_CASE("Ctrl-C stops the tokenizer inside one long text", "[anofox_decide][local][interrupt]") {
	DuckDB db(nullptr);
	db.LoadStaticExtension<AnofoxDecideExtension>();
	Connection con(db);
	REQUIRE_FALSE(con.Query("SELECT decide_register_model('tiny-tok', 'local', 'test/fixtures/julia1_tiny.onnx', 'test/fixtures/tiny_tokenizer.json')")->HasError());
	REQUIRE_FALSE(con.Query("CREATE TABLE t AS SELECT repeat('ab cd ', 4000000) AS text")->HasError());
	for (const char *q : {"SELECT decide_token_count(text, 'tiny-tok') FROM t", "SELECT decide_probability(text, 'y?', model := 'tiny-tok') FROM t"}) {
		INFO(q);
		decltype(con.Query(q)) result;
		std::thread runner([&] { result = con.Query(q); });
		std::this_thread::sleep_for(std::chrono::milliseconds(200));
		const auto t0 = std::chrono::steady_clock::now();
		con.Interrupt();
		runner.join();
		REQUIRE(result->HasError());
		REQUIRE_THAT(result->GetError(), Contains("Interrupted"));
		REQUIRE(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 1.0); // the text takes over 2 s
	}
}
