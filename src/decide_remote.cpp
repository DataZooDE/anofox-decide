// DecideRemote — TypeSafe System One remote provider.
//
// The only translation unit that includes yyjson together with the wire formats (see decide_remote.hpp). Requests go out through
// decide_http.cpp.

#include "duckdb_compat/dispatch.hpp"
#include "yyjson.hpp"

#include "decide_errors.hpp"
#include "decide_remote.hpp"

#include "datazoo/http/redactor.hpp"

#include "duckdb/main/client_context.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/main/secret/secret.hpp"
#include "duckdb/main/secret/secret_manager.hpp"
#include "duckdb/transaction/meta_transaction.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstring>
#include <unordered_map>
#include <chrono>
#include <cstdlib>
#include <set>
#include <thread>

namespace duckdb {
namespace anofox {

using namespace duckdb_yyjson; // NOLINT (tabfm_manifest.cpp precedent)

namespace {

//--- RAII ------------------------------------------------------------------

struct YyjsonDoc {
	explicit YyjsonDoc(yyjson_doc *d) : doc(d) {
	}
	~YyjsonDoc() {
		if (doc) {
			yyjson_doc_free(doc);
		}
	}
	yyjson_doc *doc;
};

struct YyjsonMutDoc {
	YyjsonMutDoc() : doc(yyjson_mut_doc_new(nullptr)) {
	}
	~YyjsonMutDoc() {
		if (doc) {
			yyjson_mut_doc_free(doc);
		}
	}
	yyjson_mut_doc *doc;
};

//--- Small helpers ----------------------------------------------------------

string BodySnippet(const string &body) {
	return body.substr(0, 200);
}

bool IsFiniteNum(yyjson_val *v) {
	return v && yyjson_is_num(v) && std::isfinite(yyjson_get_num(v));
}

string ValStr(yyjson_val *v) {
	return string(yyjson_get_str(v), yyjson_get_len(v));
}

// Split "https://host:port" into host/port/ssl. Path prefixes are rejected:
// the API path is separate config, so an endpoint with a path is a config
// error, not something to silently reinterpret. `what` names the offending
// setting/option in messages.
void SplitEndpoint(const string &endpoint, string &host, int &port, bool &ssl, const char *what) {
	string rest;
	if (endpoint.rfind("https://", 0) == 0) {
		ssl = true;
		rest = endpoint.substr(8);
		port = 443;
	} else if (endpoint.rfind("http://", 0) == 0) {
		ssl = false;
		rest = endpoint.substr(7);
		port = 80;
	} else {
		throw InvalidInputException(DecideMsg(
		    "decide", string(what) + " '" + endpoint + "' needs a scheme",
		    "write it as https://<host> for a hosted API, or http://127.0.0.1:<port> for a server on this machine"));
	}
	auto slash = rest.find('/');
	if (slash != string::npos) {
		const string path = rest.substr(slash);
		throw InvalidInputException(DecideMsg(
		    "decide", string(what) + " '" + endpoint + "' contains a path ('" + path + "'): an endpoint is only "
		                                                                               "scheme://host[:port]",
		    "put the path in its own option: MAP {'endpoint': '" + endpoint.substr(0, endpoint.size() - path.size()) +
		        "', 'path': '" + path + "'}"));
	}
	if (rest.find('@') != string::npos || rest.find('?') != string::npos || rest.find('#') != string::npos) {
		throw InvalidInputException(DecideMsg(
		    "decide", string(what) + " '" + endpoint + "' contains user info, a query or a fragment",
		    "an endpoint is only scheme://host[:port]; API keys go in CREATE SECRET or an env var, never in the URL"));
	}
	auto colon = rest.rfind(':');
	if (rest.rfind(']') != string::npos && (colon == string::npos || colon < rest.rfind(']'))) {
		colon = string::npos; // IPv6 literal without a port
	}
	if (colon != string::npos) {
		host = rest.substr(0, colon);
		const string port_text = rest.substr(colon + 1);
		bool digits = !port_text.empty() && port_text.size() <= 5;
		for (char c : port_text) {
			digits = digits && std::isdigit((unsigned char)c);
		}
		const int value = digits ? std::stoi(port_text) : 0;
		if (!digits || value < 1 || value > 65535) {
			throw InvalidInputException(DecideMsg(
			    "decide", string(what) + " '" + endpoint + "' has an invalid port '" + port_text + "'",
			    "use a number from 1 to 65535, e.g. http://127.0.0.1:8000 (or leave the port out)"));
		}
		port = value;
	} else {
		host = rest;
	}
	if (host.empty()) {
		throw InvalidInputException(DecideMsg("decide", string(what) + " '" + endpoint + "' has no host name",
		                                      "write it as https://<host> or http://127.0.0.1:<port>"));
	}
}

// Remote provider profiles. Most speak System One and differ only in the endpoint, path and key variable.
// Liquid D1 verified live against POST https://api.liquid.ai/decisions/v1/systemone (model "d1").
constexpr DecideWire S1 = DecideWire::SYSTEM_ONE;
const DecideRemoteProfile kRemoteProfiles[] = {
    {"typesafe", "TypeSafe", "https://api.typesafe.ai", "/v1/systemone", "TYPESAFE_API_KEY", true, false, 8, 0, 255, S1},
    {"liquid", "Liquid AI", "https://api.liquid.ai", "/decisions/v1/systemone", "LIQUID_API_KEY", true, false, 8, 0, 255, S1},
    // Cloudflare Clef on Workers AI: the URL carries the account id and the model ({account_id}, {model} are
    // filled in by DecideResolveConfig); the success body is wrapped in {"result": ...}; at most 64 questions.
    {"cloudflare", "Cloudflare Clef", "https://api.cloudflare.com",
     "/client/v4/accounts/{account_id}/ai/run/@cf/cloudflare/{model}", "CLOUDFLARE_API_TOKEN", true, false, 8, 64, 255, S1},
    // OpenAI Decisions (gpt-6-luna): its own wire format (questions array, predicate answers, refusals);
    // at most 400 questions per request.
    {"openai", "OpenAI", "https://api.openai.com", "/v1/decisions", "OPENAI_API_KEY", true, false, 8, 400, 255,
     DecideWire::OPENAI_DECISIONS},
    // Gemini Decisions (gemini-decision-2, gemini-decision-1): System One shapes with "input", neutral question ids,
    // the key in x-goog-api-key; at most 1000 questions per request.
    {"gemini", "Gemini", "https://generativelanguage.googleapis.com", "/v1beta/decisions", "GEMINI_API_KEY", true,
     false, 8, 1000, 255, DecideWire::GEMINI_DECISIONS},
    // Microsoft Decision in Foundry: System One shapes at the customer's own resource host (so no default endpoint and
    // no default env var), the deployment name as the model, the key in the api-key header. Microsoft documents choice
    // criteria only as name -> description strings, so every option is sent as its own description. Written from the
    // documentation (learn.microsoft.com, 2026-10-07); not verified against a live deployment.
    {"microsoft", "Microsoft Decision", "", "/providers/microsoft/v1/systemone", "", true, true, 8, 0, 255, S1},
    // OpenRouter System One aggregator: routes decision models (<author>/<model>, e.g.
    // perplexity/pplx-decider-v1.3:free, cloudflare/clef-2) through one API key.
    {"openrouter", "OpenRouter", "https://openrouter.ai", "/api/v1/systemone", "OPENROUTER_API_KEY", true, false, 8, 0, 255,
     S1},
    // Generic System One-compatible server (e.g. Kev): the model supplies the endpoint.
    {"systemone", "System One endpoint", "", "/v1/systemone", "", true, false, 8, 0, 255, S1},
    // strands-decider (`strands-decider serve`): a local, keyless server on loopback whose schema
    // requires string criteria values for choice questions.
    {"strands", "strands-decider", "http://127.0.0.1:8000", "/v1/systemone", "", false, true, 1, 0, 24,
     S1}, // one local model server: it serialises anyway
};

} // namespace

//--- Endpoint hardening ------------------------------------------------------

const DecideRemoteProfile *DecideFindRemoteProfile(const string &provider) {
	for (auto &p : kRemoteProfiles) {
		if (provider == p.name) {
			return &p;
		}
	}
	return nullptr;
}

vector<string> DecideRemoteProviderNames() {
	vector<string> out;
	for (auto &p : kRemoteProfiles) {
		out.push_back(p.name);
	}
	return out;
}

string DecideRemoteProviderList() {
	string out;
	for (auto &p : kRemoteProfiles) {
		out += out.empty() ? "" : ", ";
		out += string("'") + p.name + "'";
	}
	return out;
}

bool DecideProfileTakesEnvKey(const DecideRemoteProfile &profile, const string &host) {
	if (!*profile.env_key || !*profile.default_endpoint) {
		return false;
	}
	string default_host;
	int port;
	bool ssl;
	SplitEndpoint(profile.default_endpoint, default_host, port, ssl, "profile endpoint");
	return host == default_host;
}

bool DecideHostTakesEnvKey(const string &host) {
	return DecideProfileTakesEnvKey(*DecideFindRemoteProfile("typesafe"), host);
}

// One wording for the cleartext-http refusal (registration and call time).
[[noreturn]] static void ThrowCleartext(const string &host, const string &function) {
	throw InvalidInputException(DecideMsg(
	    function, "refusing cleartext http:// to the non-loopback host '" + host +
	                  "': it would send your API key and your text unencrypted",
	    "use https://" + host + ", or run the server on this machine and use http://127.0.0.1:<port>"));
}

void DecideValidateEndpoint(const string &endpoint, const char *what) {
	string host;
	int port;
	bool ssl;
	SplitEndpoint(endpoint, host, port, ssl, what);
	// Cleartext http leaves the key and the payload visible on the wire:
	// loopback only (tests against a local mock, a local model server).
	if (!ssl && !DecideHostIsLoopback(host)) {
		ThrowCleartext(host, "decide_register_model");
	}
}

bool DecideHostIsLoopback(const string &host) {
	if (host == "localhost" || host == "::1" || host == "[::1]") {
		return true;
	}
	// 127.0.0.0/8, exact dotted quads only ("127.0.0.1.evil.example" is not
	// loopback).
	if (host.rfind("127.", 0) == 0 && host.size() <= 15) {
		bool ok = true;
		for (size_t i = 4; i < host.size(); i++) {
			if (!std::isdigit((unsigned char)host[i]) && host[i] != '.') {
				ok = false;
				break;
			}
		}
		return ok;
	}
	return false;
}

//--- Pure JSON mapping -------------------------------------------------------

void DecideValidateScoreLevels(const string &func_name, const string &id, const vector<string> &levels) {
	// The single-question scalars use the internal id "q": do not leak it into the message.
	const string subject = id == "q" ? string("the score levels") : "score question '" + id + "'";
	static const char *example = "an ordered rubric, lowest first, e.g. ['poor','ok','great']";
	if (levels.size() < DECIDE_MIN_SCORE_LEVELS || levels.size() > DECIDE_MAX_SCORE_LEVELS) {
		throw InvalidInputException(DecideMsg(
		    func_name, subject + " need" + (id == "q" ? "" : "s") + " " + std::to_string(DECIDE_MIN_SCORE_LEVELS) +
		                   " to " + std::to_string(DECIDE_MAX_SCORE_LEVELS) + " level descriptions, got " +
		                   std::to_string(levels.size()),
		    string("pass ") + example));
	}
	std::set<string> seen;
	for (size_t i = 0; i < levels.size(); i++) {
		if (levels[i].empty()) {
			throw InvalidInputException(DecideMsg(func_name, subject + " has an empty description for level " +
			                                                     std::to_string(i + 1),
			                                      string("give every level a description: ") + example));
		}
		if (!seen.insert(levels[i]).second) {
			throw InvalidInputException(DecideMsg(func_name, subject + " repeats the level '" + levels[i] + "'",
			                                      "levels must be distinct descriptions, ordered lowest first"));
		}
	}
}

// Tolerance for "probabilities sum to 1": a few services (Jev) round each
// probability to 2 decimals, so n values can be off by up to 0.005 each. A
// 0.01 deviation was observed on real 3-level answers; a wrong shape is still
// rejected (the tolerance is far below any real mismatch).
static double ProbSumTolerance(size_t n) {
	return 1e-3 + 0.005 * (double)n;
}

// The checks every wire format shares, before any I/O: ids, kinds, instructions, options and rubrics.
static void ValidateRemoteQuestions(const vector<DecideQuestion> &questions) {
	if (questions.empty()) {
		throw InvalidInputException("decide: refusing to send a remote request with no questions");
	}
	std::set<string> seen;
	for (auto &q : questions) {
		if (q.id.empty()) {
			throw InvalidInputException("decide: remote questions need a non-empty id");
		}
		if (!seen.insert(q.id).second) {
			throw InvalidInputException("decide: duplicate remote question id '%s' "
			                            "(ids must be unique within one request)",
			                            q.id);
		}
		if (q.kind != "noul" && q.kind != "choice" && q.kind != "score") {
			throw InvalidInputException("decide: question '%s' has unsupported kind '%s' "
			                            "(supported: 'noul', 'choice', 'score')",
			                            q.id, q.kind);
		}
		if (q.instruction.empty()) {
			throw InvalidInputException("decide: question '%s' needs a non-empty instruction", q.id);
		}
		if (q.kind == "choice") {
			if (q.options.empty()) {
				throw InvalidInputException("decide: choice question '%s' needs at least one option", q.id);
			}
			if (q.options.size() > DECIDE_REMOTE_MAX_OPTIONS) {
				throw InvalidInputException("decide: choice question '%s' has %d options (API limit is %d)", q.id,
				                            (int)q.options.size(), (int)DECIDE_REMOTE_MAX_OPTIONS);
			}
		} else if (q.kind == "score") {
			DecideValidateScoreLevels("decide", q.id, q.options);
		}
	}
}

static string WriteJson(YyjsonMutDoc &mdoc, const char *what) {
	size_t len = 0;
	char *out = yyjson_mut_write(mdoc.doc, 0, &len);
	if (!out) {
		throw InternalException("decide: failed to serialize %s JSON", what);
	}
	string body(out, len);
	free(out);
	return body;
}

// The wire id of question i for Gemini, which only takes [A-Za-z0-9_-]{1,64}: neutral ids keep every user id
// (dots, spaces, umlauts) portable, and the answers are mapped back by position.
static string GeminiWireId(size_t i) {
	return "q" + std::to_string(i);
}

// The System One "questions" map ({id: {type, instructions, criteria}}), shared by System One and Gemini.
// `neutral_ids`: key question i by GeminiWireId(i) instead of its own id.
static void AddQuestionsMap(YyjsonMutDoc &mdoc, yyjson_mut_val *root, const vector<DecideQuestion> &questions,
                            bool criteria_names, bool neutral_ids) {
	auto qmap = yyjson_mut_obj(mdoc.doc);
	for (size_t i = 0; i < questions.size(); i++) {
		auto &q = questions[i];
		auto qobj = yyjson_mut_obj(mdoc.doc);
		yyjson_mut_obj_add_strcpy(mdoc.doc, qobj, "type", q.kind.c_str());
		yyjson_mut_obj_add_strcpy(mdoc.doc, qobj, "instructions", q.instruction.c_str());
		if (q.kind == "choice") {
			auto crit = yyjson_mut_obj(mdoc.doc);
			for (auto &opt : q.options) {
				if (criteria_names) {
					yyjson_mut_obj_add_strcpy(mdoc.doc, crit, opt.c_str(), opt.c_str());
				} else {
					yyjson_mut_obj_add_null(mdoc.doc, crit, opt.c_str());
				}
			}
			yyjson_mut_obj_add_val(mdoc.doc, qobj, "criteria", crit);
		} else if (q.kind == "score") {
			// Ordered rubric: a JSON array, ascending (index 0 is the low end).
			auto crit = yyjson_mut_arr(mdoc.doc);
			for (auto &level : q.options) {
				yyjson_mut_arr_add_strcpy(mdoc.doc, crit, level.c_str());
			}
			yyjson_mut_obj_add_val(mdoc.doc, qobj, "criteria", crit);
		}
		const string key = neutral_ids ? GeminiWireId(i) : q.id;
		yyjson_mut_obj_add(qmap, yyjson_mut_strncpy(mdoc.doc, key.c_str(), key.size()), qobj);
	}
	yyjson_mut_obj_add_val(mdoc.doc, root, "questions", qmap);
}

string DecideBuildRequestJson(const string &state, const string &model, const vector<DecideQuestion> &questions,
                              bool criteria_names) {
	ValidateRemoteQuestions(questions);
	YyjsonMutDoc mdoc;
	if (!mdoc.doc) {
		throw InternalException("decide: failed to allocate remote request JSON");
	}
	auto root = yyjson_mut_obj(mdoc.doc);
	yyjson_mut_obj_add_strcpy(mdoc.doc, root, "state", state.c_str());
	yyjson_mut_obj_add_strcpy(mdoc.doc, root, "model", model.c_str());
	AddQuestionsMap(mdoc, root, questions, criteria_names, false);
	yyjson_mut_doc_set_root(mdoc.doc, root);
	return WriteJson(mdoc, "remote request");
}

string DecideBuildGeminiRequestJson(const string &state, const string &model, const vector<DecideQuestion> &questions,
                                    const string &function) {
	ValidateRemoteQuestions(questions);
	if (state.empty()) {
		throw InvalidInputException(DecideMsg(function, "the text is empty: Gemini needs some text to decide about",
		                                      "pass a non-empty text (filter empty rows with WHERE length(text) > 0, "
		                                      "or map them to NULL with nullif(text, ''))"));
	}
	YyjsonMutDoc mdoc;
	if (!mdoc.doc) {
		throw InternalException("decide: failed to allocate remote request JSON");
	}
	auto root = yyjson_mut_obj(mdoc.doc);
	yyjson_mut_obj_add_strcpy(mdoc.doc, root, "model", model.c_str());
	yyjson_mut_obj_add_strcpy(mdoc.doc, root, "input", state.c_str());
	AddQuestionsMap(mdoc, root, questions, false, true);
	yyjson_mut_doc_set_root(mdoc.doc, root);
	return WriteJson(mdoc, "remote request");
}

static string CollapseWhitespace(const string &in);
static string Truncate(const string &in, size_t max_len);

// System One answers ({"answers": {id: {...}}}). `wire_ids`, when given, are the keys question i travelled under
// (Gemini's q0..qn); every message still names the user's id. `check_legend`: a score "legend" ({"i": level}) must
// name the requested levels in order.
static vector<DecideAnswer> ParseSystemOneAnswers(const string &body, const vector<DecideQuestion> &questions,
                                                  const string &function, const string &service,
                                                  const string &model_id, const vector<string> *wire_ids,
                                                  bool check_legend) {
	// The user's id for a key the service sent (a wire id maps back; anything else is shown as sent).
	auto user_id = [&](const string &key) {
		if (wire_ids) {
			for (size_t i = 0; i < wire_ids->size() && i < questions.size(); i++) {
				if ((*wire_ids)[i] == key) {
					return questions[i].id;
				}
			}
		}
		return key;
	};
	auto kind_name = [](const string &kind) { return kind == "noul" ? string("binary") : kind; };
	// "<service>, model 'id', question 'q'" prefix; the user sees which service and model answered.
	auto bad = [&](const string &qid, const string &what, const string &fix = "") {
		string where = service + (model_id.empty() ? "" : " (model '" + model_id + "')");
		throw InvalidInputException(DecideMsg(
		    function, where + " " + (qid.empty() ? "" : "answered question '" + qid + "' wrongly: ") + what,
		    fix.empty() ? "check the endpoint and path of the model (SELECT * FROM decide_models()); if they are right "
		                  "this is a problem on the service side"
		                : fix));
	};
	YyjsonDoc doc(yyjson_read(body.c_str(), body.size(), 0));
	if (!doc.doc) {
		const string peek = DecideBodyLooksLikeHtml(body) ? string("an HTML page")
		                                                  : "text starting '" + Truncate(CollapseWhitespace(body), 60) + "'";
		bad("", "answered HTTP 200 but not with JSON (" + peek + ")",
		    "this endpoint or path is probably not a System One server; check them in SELECT * FROM decide_models()");
	}
	auto root = yyjson_doc_get_root(doc.doc);
	if (!root || !yyjson_is_obj(root)) {
		bad("", "answered with a JSON value that is not an object");
	}
	// Workers AI (Cloudflare) wraps the System One body: {"result": {"model", "answers", ...}, "success": true,
	// "errors": [], "messages": []}. Unwrap it; a "success": false at HTTP 200 reports the errors.
	if (!yyjson_obj_get(root, "answers")) {
		auto result_v = yyjson_obj_get(root, "result");
		auto success_v = yyjson_obj_get(root, "success");
		if (result_v && yyjson_is_obj(result_v) && yyjson_obj_get(result_v, "answers")) {
			root = result_v;
		} else if (success_v && yyjson_is_bool(success_v) && !yyjson_get_bool(success_v)) {
			const string server = DecideExtractServerMessage(body);
			bad("", "answered HTTP 200 but reported an error" + (server.empty() ? string() : ": \"" + server + "\""));
		}
	}
	string model;
	auto model_v = yyjson_obj_get(root, "model");
	if (model_v && yyjson_is_str(model_v)) {
		model = ValStr(model_v);
	}
	auto answers_v = yyjson_obj_get(root, "answers");
	if (!answers_v || !yyjson_is_obj(answers_v)) {
		string keys;
		yyjson_obj_iter kiter;
		yyjson_obj_iter_init(root, &kiter);
		yyjson_val *kkey;
		while ((kkey = yyjson_obj_iter_next(&kiter))) {
			keys += (keys.empty() ? "" : ", ") + string(yyjson_get_str(kkey), yyjson_get_len(kkey));
		}
		const string server = DecideExtractServerMessage(body);
		bad("", "answered without an 'answers' object (it sent: " + (keys.empty() ? string("nothing") : keys) + ")" +
		            (server.empty() ? "" : ": \"" + server + "\""));
	}
	vector<DecideAnswer> out;
	for (size_t qi = 0; qi < questions.size(); qi++) {
		auto &q = questions[qi];
		const string &key_on_wire = wire_ids ? (*wire_ids)[qi] : q.id;
		auto a = yyjson_obj_getn(answers_v, key_on_wire.c_str(), key_on_wire.size());
		if (!a || !yyjson_is_obj(a)) {
			string got;
			yyjson_obj_iter aiter;
			yyjson_obj_iter_init(answers_v, &aiter);
			yyjson_val *akey;
			while ((akey = yyjson_obj_iter_next(&aiter))) {
				got += (got.empty() ? "" : ", ") + user_id(string(yyjson_get_str(akey), yyjson_get_len(akey)));
			}
			bad(q.id, "sent no answer for it (answers present: " + (got.empty() ? string("none") : got) + ")");
		}
		auto type_v = yyjson_obj_get(a, "type");
		string atype = (type_v && yyjson_is_str(type_v)) ? ValStr(type_v) : "";
		if (atype != q.kind) {
			bad(q.id, "it answered with type '" + (atype.empty() ? string("(missing)") : atype) + "' but the question is a " +
			               kind_name(q.kind) + " question");
		}
		DecideAnswer ans;
		ans.id = q.id;
		ans.kind = q.kind;
		ans.model = model;
		if (q.kind == "noul") {
			auto p = yyjson_obj_get(a, "noul");
			if (!IsFiniteNum(p) || yyjson_get_num(p) < 0.0 || yyjson_get_num(p) > 1.0) {
				bad(q.id, "the yes-probability is missing or not a number between 0 and 1");
			}
			ans.probability = yyjson_get_num(p);
		} else if (q.kind == "score") {
			DecideValidateScoreLevels("decide", q.id, q.options);
			const size_t n = q.options.size();
			auto probs_v = yyjson_obj_get(a, "probabilities");
			if (!probs_v || !yyjson_is_obj(probs_v)) {
				bad(q.id, "no 'probabilities' map (the answer lacks the per-option distribution)");
			}
			// Level probabilities are keyed by index ("0".."n-1"); every level must be present.
			vector<double> p(n, -1.0);
			yyjson_obj_iter iter;
			yyjson_obj_iter_init(probs_v, &iter);
			yyjson_val *key;
			while ((key = yyjson_obj_iter_next(&iter))) {
				auto val = yyjson_obj_iter_get_val(key);
				string level(yyjson_get_str(key), yyjson_get_len(key));
				size_t idx = n;
				for (size_t i = 0; i < n; i++) {
					if (level == std::to_string(i)) {
						idx = i;
					}
				}
				if (idx == n) {
					bad(q.id, "it names level '" + level + "', which is not one of the " + std::to_string(n) +
					               " requested levels (expected keys \"0\" to \"" + std::to_string(n - 1) + "\")");
				}
				if (!IsFiniteNum(val) || yyjson_get_num(val) < 0.0 || yyjson_get_num(val) > 1.0) {
					bad(q.id, "the probability for level '" + level + "' is not a number between 0 and 1");
				}
				p[idx] = yyjson_get_num(val);
			}
			double sum = 0.0;
			double derived = 0.0;
			size_t top = 0;
			for (size_t i = 0; i < n; i++) {
				if (p[i] < 0.0) {
					bad(q.id, "no probability for level '" + std::to_string(i) + "'");
				}
				sum += p[i];
				derived += (double)i * p[i];
				if (p[i] > p[top]) {
					top = i;
				}
				ans.distribution.emplace_back(q.options[i], p[i]);
			}
			if (std::fabs(sum - 1.0) > ProbSumTolerance(n)) {
				bad(q.id, "the level probabilities sum to " + std::to_string(sum) + ", not 1");
			}
			ans.probability = p[top];
			// Prefer the server's expected level; derive it from the distribution when it is absent.
			auto score_v = yyjson_obj_get(a, "score");
			if (score_v && yyjson_is_num(score_v)) {
				double server = yyjson_get_num(score_v);
				if (!std::isfinite(server) || server < -1e-6 || server > (double)(n - 1) + 1e-6) {
					bad(q.id, "the expected level " + std::to_string(server) + " lies outside 0 to " + std::to_string(n - 1));
				}
				ans.expected = server;
			} else {
				ans.expected = derived;
			}
			auto legend_v = check_legend ? yyjson_obj_get(a, "legend") : nullptr;
			if (legend_v) {
				// The service echoes the rubric it scored against; a reordered, renamed or incomplete rubric would
				// silently shift levels, so when a legend is sent it must name exactly the requested levels.
				const string fix = "the service reordered, renamed or dropped rubric levels; retry, or report it with the query";
				if (!yyjson_is_obj(legend_v)) {
					bad(q.id, "its legend is not an object of level index to level text", fix);
				}
				if (yyjson_obj_size(legend_v) != n) {
					bad(q.id, "its legend names " + std::to_string(yyjson_obj_size(legend_v)) + " levels, but " +
					               std::to_string(n) + " were requested",
					    fix);
				}
				for (size_t i = 0; i < n; i++) {
					const string idx = std::to_string(i);
					auto lval = yyjson_obj_getn(legend_v, idx.c_str(), idx.size());
					if (!lval || !yyjson_is_str(lval)) {
						bad(q.id, "its legend has no text for level " + idx, fix);
					}
					if (ValStr(lval) != q.options[i]) {
						bad(q.id, "its legend labels level " + idx + " '" + ValStr(lval) + "', but level " + idx + " is '" +
						               q.options[i] + "'",
						    fix);
					}
				}
			}
			auto conf_v = yyjson_obj_get(a, "confidence");
			if (conf_v && yyjson_is_num(conf_v)) {
				ans.confidence = yyjson_get_num(conf_v);
			}
		} else {
			auto top_v = yyjson_obj_get(a, "choice");
			if (!top_v || !yyjson_is_str(top_v)) {
				bad(q.id, "no 'choice' field (the selected option is missing)");
			}
			ans.choice = ValStr(top_v);
			auto probs_v = yyjson_obj_get(a, "probabilities");
			if (!probs_v || !yyjson_is_obj(probs_v)) {
				bad(q.id, "no 'probabilities' map (the answer lacks the per-option distribution)");
			}
			double sum = 0.0;
			yyjson_obj_iter iter;
			yyjson_obj_iter_init(probs_v, &iter);
			yyjson_val *key;
			while ((key = yyjson_obj_iter_next(&iter))) {
				auto val = yyjson_obj_iter_get_val(key);
				string opt(yyjson_get_str(key), yyjson_get_len(key));
				if (!IsFiniteNum(val) || yyjson_get_num(val) < 0.0 || yyjson_get_num(val) > 1.0) {
					bad(q.id, "the probability for option '" + opt + "' is not a number between 0 and 1");
				}
				if (std::find(q.options.begin(), q.options.end(), opt) == q.options.end()) {
					bad(q.id, "it names option '" + opt + "', which was not requested (requested: " +
					               DecideJoinQuoted(q.options) + ")",
					    "the service changed an option name (case or spaces?) or ignored the question; if it needs a "
					    "description per option register the model with MAP {'criteria': 'name'}");
				}
				ans.distribution.emplace_back(opt, yyjson_get_num(val));
				sum += yyjson_get_num(val);
			}
			if (std::fabs(sum - 1.0) > ProbSumTolerance(ans.distribution.size())) {
				bad(q.id, "the option probabilities sum to " + std::to_string(sum) + ", not 1");
			}
			bool found = false;
			for (auto &kv : ans.distribution) {
				if (kv.first == ans.choice) {
					ans.probability = kv.second;
					found = true;
				}
			}
			if (!found) {
				bad(q.id, "it selects '" + ans.choice + "', which has no probability entry (options: " +
				               DecideJoinQuoted(q.options) + ")");
			}
			auto conf_v = yyjson_obj_get(a, "confidence");
			if (conf_v && yyjson_is_num(conf_v)) {
				ans.confidence = yyjson_get_num(conf_v);
			}
		}
		out.push_back(std::move(ans));
	}
	return out;
}

vector<DecideAnswer> DecideParseResponseJson(const string &body, const vector<DecideQuestion> &questions,
                                             const string &function, const string &service, const string &model_id) {
	return ParseSystemOneAnswers(body, questions, function, service, model_id, nullptr, true);
}

vector<DecideAnswer> DecideParseGeminiResponseJson(const string &body, const vector<DecideQuestion> &questions,
                                                   const string &function, const string &service,
                                                   const string &model_id) {
	vector<string> wire_ids;
	for (size_t i = 0; i < questions.size(); i++) {
		wire_ids.push_back(GeminiWireId(i));
	}
	return ParseSystemOneAnswers(body, questions, function, service, model_id, &wire_ids, true);
}

//--- OpenAI Decisions ------------------------------------------------------
// POST /v1/decisions: {"model", "input", "questions": [{"name", "type", "instructions", "choices"|"levels"}],
// "prompt_cache_key"} -> {"model", "answers": [{"type", "name", ...}], "usage"}. Binary questions are
// "predicate" questions; answers come back as an array matched by name; "refusal" is an answer type.

string DecideBuildOpenAIRequestJson(const string &state, const string &model, const vector<DecideQuestion> &questions,
                                    const DecideOpenAIRequestOptions &options) {
	ValidateRemoteQuestions(questions);
	const string &mode = options.input_mode.empty() ? string("auto") : options.input_mode;
	if (mode != "auto" && mode != "text" && mode != "json") {
		throw InvalidInputException("decide: input mode '%s' is not 'auto', 'text' or 'json'", mode);
	}
	// Structured state (to_json(row), a JSON column) travels as an input_json part; anything else is text.
	// Only an object or an array counts: a bare number or string is text.
	// A UTF-8 byte order mark (files exported by some tools) does not make JSON text.
	const size_t bom = state.compare(0, 3, "\xEF\xBB\xBF") == 0 ? 3 : 0;
	YyjsonDoc state_doc(mode == "text" ? nullptr : yyjson_read(state.c_str() + bom, state.size() - bom, 0));
	auto state_root = state_doc.doc ? yyjson_doc_get_root(state_doc.doc) : nullptr;
	const bool structured = state_root && (yyjson_is_obj(state_root) || yyjson_is_arr(state_root));
	if (mode == "json" && !structured) {
		const char *found = !state_doc.doc ? "text that does not parse as JSON" : "a JSON value that is not an object or an array";
		throw InvalidInputException(DecideMsg(
		    "decide", string("the state is not JSON (an object or an array): it is ") + found,
		    "pass structured state such as to_json({ticket: body, total: amount}), or register the model with MAP "
		    "{'input': 'auto'} to send text as text"));
	}
	YyjsonMutDoc mdoc;
	if (!mdoc.doc) {
		throw InternalException("decide: failed to allocate remote request JSON");
	}
	auto doc = mdoc.doc;
	auto root = yyjson_mut_obj(doc);
	yyjson_mut_obj_add_strcpy(doc, root, "model", model.c_str());
	if (structured) {
		auto part = yyjson_mut_obj(doc);
		yyjson_mut_obj_add_str(doc, part, "type", "input_json");
		yyjson_mut_obj_add_val(doc, part, "data", yyjson_val_mut_copy(doc, state_root));
		auto content = yyjson_mut_arr(doc);
		yyjson_mut_arr_add_val(content, part);
		auto message = yyjson_mut_obj(doc);
		yyjson_mut_obj_add_str(doc, message, "role", "user");
		yyjson_mut_obj_add_val(doc, message, "content", content);
		auto input = yyjson_mut_arr(doc);
		yyjson_mut_arr_add_val(input, message);
		yyjson_mut_obj_add_val(doc, root, "input", input);
	} else {
		yyjson_mut_obj_add_strcpy(doc, root, "input", state.c_str());
	}
	auto qarr = yyjson_mut_arr(doc);
	for (auto &q : questions) {
		auto qobj = yyjson_mut_obj(doc);
		yyjson_mut_obj_add_strcpy(doc, qobj, "name", q.id.c_str());
		yyjson_mut_obj_add_str(doc, qobj, "type", q.kind == "noul" ? "predicate" : q.kind.c_str());
		yyjson_mut_obj_add_strcpy(doc, qobj, "instructions", q.instruction.c_str());
		if (q.kind == "choice" || q.kind == "score") {
			// The option (level) text is both the value the answer names and its description.
			const bool choice = q.kind == "choice";
			auto list = yyjson_mut_arr(doc);
			for (auto &opt : q.options) {
				auto item = yyjson_mut_obj(doc);
				yyjson_mut_obj_add_strcpy(doc, item, choice ? "value" : "label", opt.c_str());
				yyjson_mut_obj_add_strcpy(doc, item, "description", opt.c_str());
				yyjson_mut_arr_add_val(list, item);
			}
			yyjson_mut_obj_add_val(doc, qobj, choice ? "choices" : "levels", list);
		}
		yyjson_mut_arr_add_val(qarr, qobj);
	}
	yyjson_mut_obj_add_val(doc, root, "questions", qarr);
	if (!options.prompt_cache_key.empty()) {
		yyjson_mut_obj_add_strcpy(doc, root, "prompt_cache_key", options.prompt_cache_key.c_str());
	}
	yyjson_mut_doc_set_root(doc, root);
	return WriteJson(mdoc, "remote request");
}

vector<DecideAnswer> DecideParseOpenAIResponseJson(const string &body, const vector<DecideQuestion> &questions,
                                                   const string &function, const string &service,
                                                   const string &model_id) {
	auto kind_name = [](const string &kind) { return kind == "noul" ? string("binary") : kind; };
	auto bad = [&](const string &qid, const string &what, const string &fix = "") {
		string where = service + (model_id.empty() ? "" : " (model '" + model_id + "')");
		throw InvalidInputException(DecideMsg(
		    function, where + " " + (qid.empty() ? "" : "answered question '" + qid + "' wrongly: ") + what,
		    fix.empty() ? "check the endpoint and path of the model (SELECT * FROM decide_models()); if they are right "
		                  "this is a problem on the service side"
		                : fix));
	};
	YyjsonDoc doc(yyjson_read(body.c_str(), body.size(), 0));
	if (!doc.doc) {
		const string peek = DecideBodyLooksLikeHtml(body) ? string("an HTML page")
		                                                  : "text starting '" + Truncate(CollapseWhitespace(body), 60) + "'";
		bad("", "answered HTTP 200 but not with JSON (" + peek + ")",
		    "this endpoint or path is probably not the OpenAI Decisions API; check them in SELECT * FROM decide_models()");
	}
	auto root = yyjson_doc_get_root(doc.doc);
	if (!root || !yyjson_is_obj(root)) {
		bad("", "answered with a JSON value that is not an object");
	}
	string model;
	auto model_v = yyjson_obj_get(root, "model");
	if (model_v && yyjson_is_str(model_v)) {
		model = ValStr(model_v);
	}
	auto answers_v = yyjson_obj_get(root, "answers");
	if (!answers_v || !yyjson_is_arr(answers_v)) {
		const string server = DecideExtractServerMessage(body);
		bad("", "answered without an 'answers' array" + (server.empty() ? string() : ": \"" + server + "\""));
	}
	// Index the answers by name; the order of the array is not relied on.
	std::map<string, yyjson_val *> by_name;
	string present;
	size_t idx, max;
	yyjson_val *item;
	yyjson_arr_foreach(answers_v, idx, max, item) {
		auto name_v = yyjson_is_obj(item) ? yyjson_obj_get(item, "name") : nullptr;
		if (!name_v || !yyjson_is_str(name_v)) {
			bad("", "sent an answer without a 'name'");
		}
		const string name = ValStr(name_v);
		if (!by_name.emplace(name, item).second) {
			bad(name, "answered it twice");
		}
		present += (present.empty() ? "" : ", ") + name;
	}
	vector<DecideAnswer> out;
	for (auto &q : questions) {
		auto found = by_name.find(q.id);
		if (found == by_name.end()) {
			bad(q.id, "sent no answer for it (answers present: " + (present.empty() ? string("none") : present) + ")");
		}
		auto a = found->second;
		auto type_v = yyjson_obj_get(a, "type");
		const string atype = (type_v && yyjson_is_str(type_v)) ? ValStr(type_v) : "";
		DecideAnswer ans;
		ans.id = q.id;
		ans.kind = q.kind;
		ans.model = model;
		if (atype == "refusal") {
			ans.refused = true;
			ans.probability = std::numeric_limits<double>::quiet_NaN();
			out.push_back(std::move(ans));
			continue;
		}
		const string wanted = q.kind == "noul" ? "predicate" : q.kind;
		if (atype != wanted) {
			bad(q.id, "it answered with type '" + (atype.empty() ? string("(missing)") : atype) + "' but the question is a " +
			               kind_name(q.kind) + " question");
		}
		auto conf_v = yyjson_obj_get(a, "confidence");
		if (IsFiniteNum(conf_v)) {
			ans.confidence = yyjson_get_num(conf_v);
		}
		if (q.kind == "noul") {
			auto p = yyjson_obj_get(a, "probability");
			if (!IsFiniteNum(p) || yyjson_get_num(p) < 0.0 || yyjson_get_num(p) > 1.0) {
				bad(q.id, "the probability is missing or not a number between 0 and 1");
			}
			ans.probability = yyjson_get_num(p);
			out.push_back(std::move(ans));
			continue;
		}
		auto probs_v = yyjson_obj_get(a, "probabilities");
		if (!probs_v || !yyjson_is_arr(probs_v)) {
			bad(q.id, "no 'probabilities' array (the answer lacks the per-option distribution)");
		}
		const size_t n = q.options.size();
		vector<double> p(n, -1.0);
		size_t pidx, pmax;
		yyjson_val *entry;
		yyjson_arr_foreach(probs_v, pidx, pmax, entry) {
			auto prob_v = yyjson_is_obj(entry) ? yyjson_obj_get(entry, "probability") : nullptr;
			auto value_v = yyjson_is_obj(entry) ? yyjson_obj_get(entry, "value") : nullptr;
			auto label_v = yyjson_is_obj(entry) ? yyjson_obj_get(entry, "label") : nullptr;
			size_t at = n;
			string named;
			if (q.kind == "score" && IsFiniteNum(value_v)) {
				// Levels are named by their 0-based index (1 or 1.0); a label, when sent, must agree with it.
				const double level = yyjson_get_num(value_v);
				named = std::to_string((long long)level);
				const bool index = level >= 0.0 && level == std::floor(level) && level < (double)n;
				at = index ? (size_t)level : n;
				if (at < n && label_v && yyjson_is_str(label_v) && ValStr(label_v) != q.options[at]) {
					bad(q.id, "level " + named + " is labelled '" + ValStr(label_v) + "', but level " + named + " is '" +
					               q.options[at] + "'");
				}
			} else {
				auto name_v = (value_v && yyjson_is_str(value_v)) ? value_v : label_v;
				named = (name_v && yyjson_is_str(name_v)) ? ValStr(name_v) : "";
				for (size_t i = 0; i < n; i++) {
					if (q.options[i] == named) {
						at = i;
					}
				}
			}
			if (at == n) {
				bad(q.id, "it names " + string(q.kind == "score" ? "level" : "option") + " '" + named +
				               "', which was not requested (requested: " + DecideJoinQuoted(q.options) + ")",
				    "the service changed an option name or ignored the question; retry, or report it with the query");
			}
			if (!IsFiniteNum(prob_v) || yyjson_get_num(prob_v) < 0.0 || yyjson_get_num(prob_v) > 1.0) {
				bad(q.id, "the probability for '" + q.options[at] + "' is not a number between 0 and 1");
			}
			p[at] = yyjson_get_num(prob_v);
		}
		double sum = 0.0;
		double derived = 0.0;
		size_t top = n;
		for (size_t i = 0; i < n; i++) {
			if (p[i] < 0.0) {
				if (q.kind == "score") {
					bad(q.id, "no probability for level '" + q.options[i] + "'");
				}
				p[i] = 0.0; // a choice answer may leave out options it gives no weight: every option is listed
			}
			sum += p[i];
			derived += (double)i * p[i];
			if (top == n || p[i] > p[top]) {
				top = i;
			}
			ans.distribution.emplace_back(q.options[i], p[i]);
		}
		if (top == n || std::fabs(sum - 1.0) > ProbSumTolerance(ans.distribution.size())) {
			bad(q.id, "the " + string(q.kind == "score" ? "level" : "option") + " probabilities sum to " +
			               std::to_string(sum) + ", not 1");
		}
		if (q.kind == "choice") {
			auto choice_v = yyjson_obj_get(a, "choice");
			if (!choice_v || !yyjson_is_str(choice_v)) {
				bad(q.id, "no 'choice' field (the selected option is missing)");
			}
			ans.choice = ValStr(choice_v);
			auto chosen = std::find_if(ans.distribution.begin(), ans.distribution.end(),
			                           [&](const std::pair<string, double> &kv) { return kv.first == ans.choice; });
			if (chosen == ans.distribution.end()) {
				bad(q.id, "it selects '" + ans.choice + "', which has no probability entry (options: " +
				               DecideJoinQuoted(q.options) + ")");
			}
			ans.probability = chosen->second;
		} else {
			ans.probability = p[top];
			auto score_v = yyjson_obj_get(a, "score");
			if (IsFiniteNum(score_v)) {
				const double server = yyjson_get_num(score_v);
				// The score is the probability-weighted level index. Live answers match it exactly at 3 and 10
				// levels; the tolerance leaves room for probabilities rounded to 2 decimals.
				const double tolerance = 0.02 + 0.005 * (double)n;
				if (std::fabs(server - derived) > tolerance) {
					bad(q.id, "the score " + std::to_string(server) + " does not match its level probabilities (they give " +
					               std::to_string(derived) + ")");
				}
				ans.expected = server;
			} else {
				ans.expected = derived;
			}
		}
		out.push_back(std::move(ans));
	}
	return out;
}

vector<DecideQuestion> DecideParseManyQuestions(const string &json_arg, idx_t max_questions,
                                               const string &func_name) {
	YyjsonDoc doc(yyjson_read(json_arg.c_str(), json_arg.size(), 0));
	if (!doc.doc) {
		throw InvalidInputException(func_name + ": questions argument is not valid JSON "
		                            "(expected [{\"id\":...,\"kind\":\"binary\"|\"choice\"|\"score\",\"instruction\":...}])");
	}
	auto root = yyjson_doc_get_root(doc.doc);
	if (!root || !yyjson_is_arr(root)) {
		throw InvalidInputException(func_name + ": questions argument must be a JSON array of question objects");
	}
	vector<DecideQuestion> out;
	std::set<string> seen;
	size_t idx = 0;
	yyjson_val *entry;
	yyjson_arr_iter iter;
	yyjson_arr_iter_init(root, &iter);
	while ((entry = yyjson_arr_iter_next(&iter))) {
		if (!entry || !yyjson_is_obj(entry)) {
			throw InvalidInputException(func_name + ": question %d is not a JSON object", (int)idx);
		}
		auto id_v = yyjson_obj_get(entry, "id");
		auto kind_v = yyjson_obj_get(entry, "kind");
		auto instr_v = yyjson_obj_get(entry, "instruction");
		if (!id_v || !yyjson_is_str(id_v) || yyjson_get_len(id_v) == 0) {
			throw InvalidInputException(func_name + ": question %d needs a non-empty string 'id'", (int)idx);
		}
		if (!kind_v || !yyjson_is_str(kind_v)) {
			throw InvalidInputException(func_name + ": question '%s' needs a string 'kind' ('binary', 'choice' or 'score')",
			                            ValStr(id_v).c_str());
		}
		if (!instr_v || !yyjson_is_str(instr_v) || yyjson_get_len(instr_v) == 0) {
			throw InvalidInputException(func_name + ": question '%s' needs a non-empty 'instruction'",
			                            ValStr(id_v).c_str());
		}
		DecideQuestion q;
		q.id = ValStr(id_v);
		string kind = ValStr(kind_v);
		q.instruction = ValStr(instr_v);
		if (kind == "binary" || kind == "noul") {
			q.kind = "noul";
		} else if (kind == "choice") {
			q.kind = "choice";
			auto opts_v = yyjson_obj_get(entry, "options");
			if (!opts_v || !yyjson_is_arr(opts_v) || yyjson_arr_size(opts_v) == 0) {
				throw InvalidInputException(func_name + ": choice question '%s' needs a non-empty 'options' array",
				                            q.id);
			}
			yyjson_val *opt;
			yyjson_arr_iter oiter;
			yyjson_arr_iter_init(opts_v, &oiter);
			while ((opt = yyjson_arr_iter_next(&oiter))) {
				if (!opt || !yyjson_is_str(opt)) {
					throw InvalidInputException(func_name + ": options of question '%s' must be strings", q.id);
				}
				q.options.emplace_back(ValStr(opt));
			}
		} else if (kind == "score") {
			q.kind = "score";
			auto levels_v = yyjson_obj_get(entry, "levels");
			if (!levels_v || !yyjson_is_arr(levels_v) || yyjson_arr_size(levels_v) == 0) {
				throw InvalidInputException(func_name + ": score question '%s' needs a non-empty 'levels' array "
				                            "(ordered rubric descriptions, lowest first)",
				                            q.id);
			}
			yyjson_val *level;
			yyjson_arr_iter liter;
			yyjson_arr_iter_init(levels_v, &liter);
			while ((level = yyjson_arr_iter_next(&liter))) {
				if (!level || !yyjson_is_str(level)) {
					throw InvalidInputException(func_name + ": levels of question '%s' must be strings", q.id);
				}
				q.options.emplace_back(ValStr(level));
			}
			DecideValidateScoreLevels(func_name, q.id, q.options);
		} else {
			throw InvalidInputException(func_name + ": question '%s' has unsupported kind '%s' "
			                            "(supported: 'binary', 'choice', 'score')",
			                            q.id, kind);
		}
		if (!seen.insert(q.id).second) {
			throw InvalidInputException(func_name + ": duplicate question id '%s' (ids must be unique)", q.id);
		}
		out.push_back(std::move(q));
		idx++;
	}
	if (out.empty()) {
		throw InvalidInputException(func_name + ": refusing an empty question list (pass at least one question)");
	}
	if (out.size() > max_questions) {
		throw InvalidInputException(func_name + ": %d questions exceed the per-call limit of %d "
		                            "(SET anofox_decide_max_questions to raise it)",
		                            (int)out.size(), (int)max_questions);
	}
	return out;
}

string DecideBuildManyResultJson(const string &model, const vector<DecideQuestion> &questions,
                                 const vector<DecideAnswer> &answers) {
	YyjsonMutDoc mdoc;
	if (!mdoc.doc) {
		throw InternalException("decide: failed to allocate batch result JSON");
	}
	auto root = yyjson_mut_obj(mdoc.doc);
	yyjson_mut_obj_add_strcpy(mdoc.doc, root, "model", model.c_str());
	auto arr = yyjson_mut_arr(mdoc.doc);
	for (size_t i = 0; i < questions.size() && i < answers.size(); i++) {
		auto robj = yyjson_mut_obj(mdoc.doc);
		yyjson_mut_obj_add_strcpy(mdoc.doc, robj, "id", answers[i].id.c_str());
		if (answers[i].refused) {
			yyjson_mut_obj_add_str(mdoc.doc, robj, "kind", "refusal");
			yyjson_mut_arr_add_val(arr, robj);
			continue;
		}
		const char *shown_kind =
		    answers[i].kind == "noul" ? "binary" : (answers[i].kind == "score" ? "score" : "choice");
		yyjson_mut_obj_add_str(mdoc.doc, robj, "kind", shown_kind);
		yyjson_mut_obj_add_real(mdoc.doc, robj, "probability", answers[i].probability);
		if (answers[i].kind == "choice") {
			yyjson_mut_obj_add_strcpy(mdoc.doc, robj, "choice", answers[i].choice.c_str());
			auto probs = yyjson_mut_obj(mdoc.doc);
			for (auto &kv : answers[i].distribution) {
				yyjson_mut_obj_add_real(mdoc.doc, probs, kv.first.c_str(), kv.second);
			}
			yyjson_mut_obj_add_val(mdoc.doc, robj, "probabilities", probs);
		} else if (answers[i].kind == "score") {
			yyjson_mut_obj_add_real(mdoc.doc, robj, "score", answers[i].expected);
			auto probs = yyjson_mut_obj(mdoc.doc);
			for (auto &kv : answers[i].distribution) {
				yyjson_mut_obj_add_real(mdoc.doc, probs, kv.first.c_str(), kv.second);
			}
			yyjson_mut_obj_add_val(mdoc.doc, robj, "probabilities", probs);
		}
		if (std::isfinite(answers[i].confidence)) {
			yyjson_mut_obj_add_real(mdoc.doc, robj, "confidence", answers[i].confidence);
		}
		yyjson_mut_arr_add_val(arr, robj);
	}
	yyjson_mut_obj_add_val(mdoc.doc, root, "results", arr);
	yyjson_mut_doc_set_root(mdoc.doc, root);
	size_t len = 0;
	char *out = yyjson_mut_write(mdoc.doc, 0, &len);
	if (!out) {
		throw InternalException("decide: failed to serialize batch result JSON");
	}
	string body(out, len);
	free(out);
	return body;
}

//--- Config ------------------------------------------------------------------

// A path may carry {model} (the wire model) and {account_id} (Cloudflare: the model's account_id option, else
// the CLOUDFLARE_ACCOUNT_ID environment variable). Both end up in a URL path, so they are validated.
static bool IsPlainName(const string &s, size_t min_len, size_t max_len, const char *extra) {
	if (s.size() < min_len || s.size() > max_len) {
		return false;
	}
	for (unsigned char c : s) {
		if (!std::isalnum(c) && !std::strchr(extra, c)) {
			return false;
		}
	}
	return true;
}

static void ReplaceAll(string &s, const string &from, const string &to) {
	for (size_t at = s.find(from); at != string::npos; at = s.find(from, at + to.size())) {
		s.replace(at, from.size(), to);
	}
}

bool DecideIsCloudflareAccountId(const string &id) {
	return IsPlainName(id, 32, 32, "");
}

string DecideDisplayPath(const string &path_template, const string &model, const string &account_id) {
	string path = path_template;
	if (!model.empty() && IsPlainName(model, 1, 100, "._-")) {
		ReplaceAll(path, "{model}", model);
	}
	string id = account_id;
	if (id.empty()) {
		const char *env = std::getenv("CLOUDFLARE_ACCOUNT_ID");
		id = (env && *env) ? env : "";
	}
	if (DecideIsCloudflareAccountId(id)) {
		ReplaceAll(path, "{account_id}", id);
	}
	return path;
}

static void ExpandPathTemplate(const DecideRemoteTarget &target, DecideRemoteConfig &cfg, const string &function,
                               const string &secret_account_id) {
	const string reg = target.registered_id.empty() ? target.wire_model : target.registered_id;
	if (cfg.path.find("{model}") != string::npos) {
		if (!IsPlainName(cfg.model, 1, 100, "._-")) {
			throw InvalidInputException(DecideMsg(
			    function, "the model name '" + cfg.model + "' cannot be used in the URL of " + cfg.display,
			    "use the provider's model name, e.g. SELECT decide_register_model('clef', '" + cfg.provider + "');"));
		}
		ReplaceAll(cfg.path, "{model}", cfg.model);
	}
	if (cfg.path.find("{account_id}") != string::npos) {
		string id = target.account_id;
		string source = "the account_id option";
		if (id.empty() && !secret_account_id.empty()) {
			id = secret_account_id;
			source = "the ACCOUNT_ID of the stored secret";
		}
		if (id.empty()) {
			const char *env = std::getenv("CLOUDFLARE_ACCOUNT_ID");
			if (env && *env) {
				id = env;
				source = "the CLOUDFLARE_ACCOUNT_ID environment variable";
			}
		}
		if (id.empty()) {
			throw InvalidInputException(DecideMsg(
			    function, "no Cloudflare account id for model '" + reg + "'",
			    "export CLOUDFLARE_ACCOUNT_ID=<id> before starting DuckDB (the 32-character id in your Cloudflare "
			    "dashboard URL), put it in the secret: CREATE SECRET (TYPE anofox_decide, SERVICE 'cloudflare', "
			    "API_KEY '<token>', ACCOUNT_ID '<id>'); or register the model with MAP {'account_id': '<id>'}"));
		}
		if (!DecideIsCloudflareAccountId(id)) {
			throw InvalidInputException(DecideMsg(
			    function, "the Cloudflare account id '" + id + "' (from " + source + ") is not a 32-character id",
			    "copy the account id from the Cloudflare dashboard (Workers AI page or the URL after /accounts/)"));
		}
		cfg.account_id = id;
		ReplaceAll(cfg.path, "{account_id}", id);
	}
}

// The endpoint a target calls: the model's own, else (typesafe only, legacy) anofox_decide_endpoint, else the
// profile default; "" when there is none. `what` names its origin for messages.
static string ChooseEndpoint(ClientContext &context, const DecideRemoteTarget &target, const DecideRemoteProfile &profile,
                             const char *&what) {
	string endpoint = target.endpoint;
	what = "the model's endpoint";
	if (endpoint.empty() && target.provider == "typesafe") {
		Value endpoint_v;
		if (context.TryGetCurrentSetting("anofox_decide_endpoint", endpoint_v) && !endpoint_v.IsNull()) {
			endpoint = endpoint_v.ToString();
			what = "anofox_decide_endpoint";
		}
	}
	if (endpoint.empty()) {
		endpoint = profile.default_endpoint;
		what = "the profile endpoint";
	}
	return endpoint;
}

DecideResolvedKey DecideResolveTargetKey(ClientContext &context, const DecideRemoteTarget &target) {
	auto profile = DecideFindRemoteProfile(target.provider);
	if (!profile) {
		return DecideResolvedKey();
	}
	const char *what = "";
	const string endpoint = ChooseEndpoint(context, target, *profile, what);
	if (endpoint.empty()) {
		return DecideResolvedKey();
	}
	string host;
	int port;
	bool ssl;
	try {
		SplitEndpoint(endpoint, host, port, ssl, what);
	} catch (const std::exception &) {
		return DecideResolvedKey();
	}
	return DecideResolveServiceKey(context, target.provider, host, target.key_env);
}

//! The path is sent as it is written; what cannot be in a request line is encoded.
static string EncodePath(const string &path) {
	static const char digits[] = "0123456789ABCDEF";
	string out;
	for (unsigned char c : path) {
		if (c <= 0x20 || c >= 0x7f || c == '#') {
			out += {'%', digits[c >> 4], digits[c & 15]};
		} else {
			out += (char)c;
		}
	}
	return out;
}

DecideRemoteConfig DecideResolveConfig(ClientContext &context, const DecideRemoteTarget &target,
                                       const string &function) {
	auto profile = DecideFindRemoteProfile(target.provider);
	if (!profile) {
		throw InvalidInputException("decide: '%s' is not a remote provider (remote providers: %s)", target.provider,
		                            DecideRemoteProviderList());
	}
	DecideRemoteConfig cfg;
	cfg.function = function;
	cfg.provider = target.provider;
	cfg.registered_id = target.registered_id;
	cfg.model = target.wire_model;
	cfg.display = profile->display;
	cfg.env_key = profile->env_key;
	cfg.path = target.path.empty() ? profile->path : target.path;
	cfg.max_questions = profile->max_questions;
	cfg.wire = profile->wire;
	if (cfg.wire == DecideWire::OPENAI_DECISIONS) {
		cfg.input_mode = target.input_mode.empty() ? "auto" : target.input_mode;
		// One cache key per model by default: rows of one query share the cache routing.
		cfg.prompt_cache_key = target.prompt_cache_key_set ? target.prompt_cache_key
		                                                   : (target.registered_id.empty() ? target.wire_model
		                                                                                   : target.registered_id);
	}
	cfg.criteria_names = target.criteria_names < 0 ? profile->criteria_names : target.criteria_names == 1;

	// Endpoint: the model's own endpoint, else (typesafe only, legacy) the
	// session setting, else the profile default.
	const char *endpoint_what = "";
	const string endpoint = ChooseEndpoint(context, target, *profile, endpoint_what);
	if (endpoint.empty()) {
		throw InvalidInputException("decide: provider '%s' needs an endpoint "
		                            "(SELECT decide_register_model('<id>', '%s', MAP {'endpoint': 'http://127.0.0.1:8009'}))",
		                            target.provider, target.provider);
	}
	SplitEndpoint(endpoint, cfg.host, cfg.port, cfg.ssl, endpoint_what);
	// Cleartext http leaves the key and the payload visible on the wire:
	// loopback only (tests against a local mock, a local model server).
	if (!cfg.ssl && !DecideHostIsLoopback(cfg.host)) {
		ThrowCleartext(cfg.host, function);
	}
	// The key: one resolver and one precedence order for every service (DecideResolveServiceKey).
	auto resolved = DecideResolveServiceKey(context, target.provider, cfg.host, target.key_env);
	cfg.api_key = resolved.key;
	cfg.key_source = resolved.source;
	cfg.key_secret_name = resolved.secret_name;
	// The URL path may carry the Cloudflare account id: the model's option, else the matching secret's
	// ACCOUNT_ID, else CLOUDFLARE_ACCOUNT_ID. Checked before the key, so a missing id is reported first.
	ExpandPathTemplate(target, cfg, function, resolved.account_id);
	cfg.path = EncodePath(cfg.path);
	if (cfg.api_key.empty() && !profile->requires_key) {
		// Keyless server (e.g. a local strands-decider): no Authorization header.
		cfg.send_auth = false;
	}
	if (cfg.api_key.empty() && profile->requires_key) {
		throw InvalidInputException(DecideNoKeyMessage(function, target.provider, cfg.host, target.key_env));
	}
	Value timeout_v;
	if (context.TryGetCurrentSetting("anofox_decide_timeout_ms", timeout_v) && !timeout_v.IsNull()) {
		cfg.timeout_ms = (int)std::min<int64_t>(BigIntValue::Get(timeout_v.DefaultCastAs(LogicalType::BIGINT)), 24 * 60 * 60 * 1000);
	}
	Value retries_v;
	if (context.TryGetCurrentSetting("anofox_decide_max_retries", retries_v) && !retries_v.IsNull()) {
		cfg.max_retries = (int)BigIntValue::Get(retries_v.DefaultCastAs(LogicalType::BIGINT));
	}
	Value allow_v;
	if (context.TryGetCurrentSetting("anofox_decide_allow_remote", allow_v) && !allow_v.IsNull()) {
		cfg.allow_remote = BooleanValue::Get(allow_v.DefaultCastAs(LogicalType::BOOLEAN));
	}
	return cfg;
}

//--- Services and keys --------------------------------------------------------
// One table of online services (built from the provider profiles plus Hugging Face), one resolver, one
// "no API key" message: every service finds its key the same way and says the same thing when it has none.

static string ProfileHost(const DecideRemoteProfile &p) {
	if (!*p.default_endpoint) {
		return "";
	}
	string host;
	int port;
	bool ssl;
	SplitEndpoint(p.default_endpoint, host, port, ssl, "profile endpoint");
	return host;
}

static const vector<DecideServiceInfo> &ServiceTable() {
	static const vector<DecideServiceInfo> table = []() {
		vector<DecideServiceInfo> out;
		for (auto &p : kRemoteProfiles) {
			DecideServiceInfo s;
			s.id = p.name;
			s.display = p.display;
			s.default_host = ProfileHost(p);
			s.env_key = p.env_key;
			s.requires_key = p.requires_key;
			if (p.requires_key) {
				s.secret_fields = {"API_KEY"};
				if (s.id == "cloudflare") {
					s.secret_fields.push_back("ACCOUNT_ID");
				}
			}
			out.push_back(std::move(s));
		}
		DecideServiceInfo hf;
		hf.id = "huggingface";
		hf.display = "Hugging Face";
		hf.default_host = "huggingface.co";
		hf.env_key = "HF_TOKEN";
		hf.secret_fields = {"API_KEY"};
		out.push_back(std::move(hf));
		return out;
	}();
	return table;
}

vector<DecideServiceInfo> DecideServices() {
	return ServiceTable();
}

const DecideServiceInfo *DecideFindService(const string &id) {
	for (auto &s : ServiceTable()) {
		if (s.id == id) {
			return &s;
		}
	}
	return nullptr;
}

string DecideSecretServiceList() {
	vector<string> ids;
	for (auto &s : ServiceTable()) {
		if (s.requires_key) {
			ids.push_back(s.id);
		}
	}
	return DecideJoinQuoted(ids);
}

static string LowerAscii(string s) {
	for (auto &c : s) {
		c = (char)std::tolower((unsigned char)c);
	}
	return s;
}

static string SecretString(const KeyValueSecret &secret, const char *key) {
	Value v;
	if (secret.TryGetValue(key, v) && !v.IsNull()) {
		return v.ToString();
	}
	return "";
}

DecideResolvedKey DecideResolveServiceKey(ClientContext &context, const string &service, const string &host,
                                          const string &key_env) {
	DecideResolvedKey out;
	auto info = DecideFindService(service);
	// 1. A stored secret. One that names a SERVICE belongs to that service alone and matches its hosts exactly
	//    (its default host, or the SCOPE it was given): it never follows a redirected endpoint and is never sent
	//    to another provider at the same host. One without SERVICE (the older form) matches by DuckDB's SCOPE
	//    prefix rule, or every host when unscoped; Hugging Face only takes SERVICE 'huggingface' secrets, so a
	//    provider key can never travel to huggingface.co. Ranking follows DuckDB's own lookup (longest match,
	//    then temporary before persistent storage, then the lower secret name), with a SERVICE secret preferred
	//    over an older-form one of the same match length.
	{
		auto &manager = SecretManager::Get(*context.db);
		// The system transaction, as KeyValueSecretReader's DatabaseInstance overload uses it: it sees the
		// temporary and the persistent secrets.
		auto transaction = CatalogTransaction::GetSystemTransaction(*context.db);
		struct Rank {
			int64_t score;
			bool named;
			int64_t storage; // DuckDB's tie-break offset: memory 10, local_file 20, others after
			string name;
		};
		auto better = [](const Rank &a, const Rank &b) {
			if (a.score != b.score) {
				return a.score > b.score;
			}
			if (a.named != b.named) {
				return a.named;
			}
			if (a.storage != b.storage) {
				return a.storage < b.storage;
			}
			return a.name < b.name;
		};
		bool found = false;
		Rank best {0, false, 0, ""};
		const string lhost = LowerAscii(host);
		for (auto &entry : manager.AllSecrets(transaction)) {
			if (!entry.secret || entry.secret->GetType() != "anofox_decide") {
				continue;
			}
			auto kv = dynamic_cast<const KeyValueSecret *>(entry.secret.get());
			if (!kv) {
				continue;
			}
			const string named = SecretString(*kv, "service");
			int64_t score = NumericLimits<int64_t>::Minimum();
			if (!named.empty()) {
				if (named != service) {
					continue;
				}
				for (auto &scope : kv->GetScope()) {
					if (LowerAscii(scope) == lhost) {
						score = std::max<int64_t>(score, (int64_t)scope.size());
					}
				}
			} else if (service != "huggingface") {
				score = kv->MatchScore(host);
			}
			if (score == NumericLimits<int64_t>::Minimum()) {
				continue;
			}
			const string key = SecretString(*kv, "api_key");
			if (key.empty()) {
				continue;
			}
			const int64_t storage =
			    entry.storage_mode == "memory" ? 10 : (entry.storage_mode == "local_file" ? 20 : 30);
			const string secret_name = duckdb_compat::Str(kv->GetName());
			Rank rank {score, !named.empty(), storage, secret_name};
			if (found && !better(rank, best)) {
				continue;
			}
			found = true;
			best = rank;
			out.key = key;
			out.account_id = SecretString(*kv, "account_id");
			out.secret_name = secret_name;
			string where;
			if (!named.empty()) {
				where = "service " + named;
			} else {
				string scopes;
				for (auto &scope : kv->GetScope()) {
					scopes += (scopes.empty() ? "'" : ", '") + scope + "'";
				}
				where = scopes.empty() ? string("no SCOPE: every remote host") : "scope " + scopes;
			}
			out.source = "the stored secret '" + secret_name + "' (" + where + ")";
		}
		if (found) {
			return out;
		}
	}
	// 2. The env var the model names (an explicit opt-in by whoever registered it, any host).
	if (!key_env.empty()) {
		const char *env = std::getenv(key_env.c_str());
		if (env && *env) {
			out.key = env;
			out.source = "env var " + key_env;
			return out;
		}
	}
	// 3. The service's own env var, only on its default host: a redirected endpoint never collects it.
	if (info && !info->env_key.empty() && !info->default_host.empty() && LowerAscii(host) == info->default_host) {
		const char *env = std::getenv(info->env_key.c_str());
		if (env && *env) {
			out.key = env;
			out.source = "env var " + info->env_key;
			return out;
		}
	}
	// 4. Deprecated, typesafe only: the plain-text session setting.
	if (service == "typesafe") {
		Value key_v;
		if (context.TryGetCurrentSetting("anofox_decide_api_key", key_v) && !key_v.IsNull() &&
		    !key_v.ToString().empty()) {
			out.key = key_v.ToString();
			out.source = "the anofox_decide_api_key setting (deprecated)";
		}
	}
	return out;
}

string DecideSecretRecipe(const string &service, const string &host, bool replace, const string &secret_name) {
	auto info = DecideFindService(service);
	string out = string(replace ? "CREATE OR REPLACE SECRET" : "CREATE SECRET") +
	             (replace && !secret_name.empty() ? " " + secret_name : string()) + " (TYPE anofox_decide, ";
	if (info && info->requires_key) {
		out += "SERVICE '" + service + "', API_KEY '<key>'";
		if (info->default_host.empty() || LowerAscii(host) != info->default_host) {
			out += ", SCOPE '" + host + "'";
		}
	} else {
		out += "API_KEY '<key>', SCOPE '" + host + "'";
	}
	return out + ");";
}

string DecideNoKeyMessage(const string &function, const string &service, const string &host, const string &key_env) {
	auto info = DecideFindService(service);
	const string display = info ? info->display : service;
	string what = "no API key for " + display + " at " + host;
	if (!key_env.empty()) {
		const char *named = std::getenv(key_env.c_str());
		if (!named || !*named) {
			what += " (the model names key_env '" + key_env + "', but that variable is not set in the DuckDB process)";
		}
	}
	const bool default_host = info && !info->default_host.empty() && LowerAscii(host) == info->default_host;
	string fix = "provide one: (1) " + DecideSecretRecipe(service, host);
	if (default_host && !info->env_key.empty()) {
		fix += " (2) export " + info->env_key + "=<key> before starting DuckDB";
	} else if (service != "huggingface") {
		fix += " (2) register the model with MAP {'key_env': '<ENV_VAR>'} and export that variable before starting "
		       "DuckDB";
		if (info && !info->env_key.empty()) {
			fix += " (" + info->env_key + " itself is only sent to " + info->default_host + ")";
		}
	}
	if (service == "systemone") {
		fix += ". If the server needs no key, register it with provider 'strands' instead";
	}
	return DecideMsg(function, what, fix);
}

//--- Error text ----------------------------------------------------------------

static string CollapseWhitespace(const string &in) {
	string out;
	bool space = false;
	for (unsigned char c : in) {
		if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
			space = !out.empty();
			continue;
		}
		if (space) {
			out.push_back(' ');
			space = false;
		}
		out.push_back(std::iscntrl(c) ? '?' : (char)c);
	}
	return out;
}

static string Truncate(const string &in, size_t max_len) {
	return in.size() <= max_len ? in : in.substr(0, max_len) + "...";
}

bool DecideBodyLooksLikeHtml(const string &body) {
	size_t i = 0;
	while (i < body.size() && std::isspace((unsigned char)body[i])) {
		i++;
	}
	string head;
	for (size_t j = i; j < body.size() && j < i + 15; j++) {
		head.push_back((char)std::tolower((unsigned char)body[j]));
	}
	return head.rfind("<!doctype", 0) == 0 || head.rfind("<html", 0) == 0 || head.rfind("<head", 0) == 0 ||
	       head.rfind("<body", 0) == 0;
}

// Cloudflare nests the real error in the message text: `AiError: AiError: {"error":{"message":"Request body
// failed validation","details":{"fieldErrors":{"questions":["Dictionary should have at most 64 items ..."]}}}}
// (<request id>)`. Strip the prefixes and the request id, and read the nested JSON when there is one.
static string CleanServiceMessage(string m) {
	while (m.rfind("AiError: ", 0) == 0) {
		m = m.substr(9);
	}
	// trailing " (<36-character request id>)"
	if (m.size() > 40 && m.back() == ')' && m[m.size() - 39] == ' ' && m[m.size() - 38] == '(' &&
	    m[m.size() - 37 + 8] == '-') {
		m.resize(m.size() - 39);
	}
	if (!m.empty() && m[0] == '{') {
		YyjsonDoc nested(yyjson_read(m.c_str(), m.size(), 0));
		if (nested.doc) {
			auto root = yyjson_doc_get_root(nested.doc);
			auto err = root ? yyjson_obj_get(root, "error") : nullptr;
			if (err && yyjson_is_obj(err)) {
				auto msg_v = yyjson_obj_get(err, "message");
				string out = (msg_v && yyjson_is_str(msg_v)) ? ValStr(msg_v) : string();
				auto details = yyjson_obj_get(err, "details");
				auto fields = details ? yyjson_obj_get(details, "fieldErrors") : nullptr;
				if (fields && yyjson_is_obj(fields)) {
					size_t shown = 0, idx, max;
					yyjson_val *key, *val;
					yyjson_obj_foreach(fields, idx, max, key, val) {
						if (shown == 3 || !yyjson_is_arr(val) || yyjson_arr_size(val) == 0) {
							continue;
						}
						auto first = yyjson_arr_get_first(val);
						if (yyjson_is_str(first)) {
							out += (shown == 0 ? ": " : "; ") + string(yyjson_get_str(key), yyjson_get_len(key)) + ": " +
							       ValStr(first);
							shown++;
						}
					}
				}
				if (!out.empty()) {
					return out;
				}
			}
		}
	}
	return m;
}

string DecideExtractServerMessage(const string &body, const string &api_key) {
	if (body.empty() || DecideBodyLooksLikeHtml(body)) {
		return "";
	}
	YyjsonDoc doc(yyjson_read(body.c_str(), body.size(), 0));
	string msg;
	if (doc.doc) {
		auto root = yyjson_doc_get_root(doc.doc);
		auto str_of = [](yyjson_val *v) { return (v && yyjson_is_str(v)) ? ValStr(v) : string(); };
		if (root && yyjson_is_obj(root)) {
			auto err = yyjson_obj_get(root, "error");
			auto detail = yyjson_obj_get(root, "detail");
			if (err && yyjson_is_obj(err)) {
				msg = str_of(yyjson_obj_get(err, "message"));
				const string type = str_of(yyjson_obj_get(err, "type"));
				if (msg.empty()) {
					msg = str_of(yyjson_obj_get(err, "detail"));
				}
				// OpenRouter nests upstream provider errors under error.metadata.{raw, provider_name}.
				auto meta = yyjson_obj_get(err, "metadata");
				if (meta && yyjson_is_obj(meta)) {
					const string raw = str_of(yyjson_obj_get(meta, "raw"));
					const string pname = str_of(yyjson_obj_get(meta, "provider_name"));
					if (!raw.empty()) {
						msg = (pname.empty() ? string() : pname + ": ") + raw;
					} else if (!pname.empty() && !msg.empty()) {
						msg = pname + ": " + msg;
					}
				}
				if (!msg.empty() && !type.empty()) {
					msg += " [" + type + "]";
				}
			} else if (err && yyjson_is_str(err)) {
				msg = str_of(err);
			} else if (detail && yyjson_is_str(detail)) {
				msg = str_of(detail);
			} else if (detail && yyjson_is_obj(detail)) {
				// {"detail":{"error_type":"api_usage_error","message":"Unknown model: m"}}
				msg = str_of(yyjson_obj_get(detail, "message"));
			} else if (detail && yyjson_is_arr(detail)) {
				// FastAPI validation errors: [{"loc":["body","questions","q","criteria","a"],"msg":"..."}]
				size_t shown = 0;
				const size_t total = yyjson_arr_size(detail);
				size_t idx, max;
				yyjson_val *item;
				yyjson_arr_foreach(detail, idx, max, item) {
					if (shown == 3) {
						break;
					}
					string loc;
					auto loc_v = yyjson_obj_get(item, "loc");
					if (loc_v && yyjson_is_arr(loc_v)) {
						size_t li, lmax;
						yyjson_val *part;
						yyjson_arr_foreach(loc_v, li, lmax, part) {
							string seg = yyjson_is_str(part) ? ValStr(part)
							                                 : (yyjson_is_int(part) ? std::to_string(yyjson_get_sint(part)) : "");
							if (li == 0 && seg == "body") {
								continue;
							}
							loc += (loc.empty() ? "" : ".") + seg;
						}
					}
					const string m = str_of(yyjson_obj_get(item, "msg"));
					if (!m.empty()) {
						msg += (msg.empty() ? "" : "; ") + (loc.empty() ? m : loc + ": " + m);
						shown++;
					}
				}
				if (shown > 0 && total > shown) {
					msg += " (+" + std::to_string(total - shown) + " more)";
				}
			} else if (yyjson_obj_get(root, "errors") && yyjson_is_arr(yyjson_obj_get(root, "errors")) &&
			           yyjson_arr_size(yyjson_obj_get(root, "errors")) > 0) {
				// Cloudflare: {"errors": [{"code": 10000, "message": "Authentication error"}], "success": false}
				auto errors = yyjson_obj_get(root, "errors");
				const size_t total = yyjson_arr_size(errors);
				size_t shown = 0, idx, max;
				yyjson_val *item;
				yyjson_arr_foreach(errors, idx, max, item) {
					if (shown == 3) {
						break;
					}
					const string m = CleanServiceMessage(str_of(yyjson_obj_get(item, "message")));
					if (m.empty()) {
						continue;
					}
					auto code = yyjson_obj_get(item, "code");
					msg += (msg.empty() ? "" : "; ") + m +
					       (code && yyjson_is_int(code) ? " (code " + std::to_string(yyjson_get_sint(code)) + ")" : "");
					shown++;
				}
				if (shown > 0 && total > shown) {
					msg += " (+" + std::to_string(total - shown) + " more)";
				}
			} else {
				msg = str_of(yyjson_obj_get(root, "message"));
				if (msg.empty()) {
					msg = str_of(yyjson_obj_get(root, "msg"));
				}
			}
		}
	}
	msg = CollapseWhitespace(msg);
	// Before truncating: a key cut at the limit would otherwise leave a prefix behind.
	if (!api_key.empty() && msg.find(api_key) != string::npos) {
		return "<redacted>";
	}
	return Truncate(msg, 240);
}

static string HostPort(const DecideRemoteConfig &cfg) {
	const bool default_port = (cfg.ssl && cfg.port == 443) || (!cfg.ssl && cfg.port == 80);
	return cfg.host + (default_port ? "" : ":" + std::to_string(cfg.port));
}

static string Who(const DecideRemoteConfig &cfg) {
	return cfg.display + " at " + string(cfg.ssl ? "https://" : "http://") + HostPort(cfg);
}

static string AttemptsPhrase(int attempts, double elapsed_s) {
	if (attempts <= 1) {
		return "";
	}
	char buf[32];
	std::snprintf(buf, sizeof(buf), "%.1f", elapsed_s);
	return " after " + std::to_string(attempts) + " attempts over " + buf + " s";
}

static bool ModelProblem(const string &server_msg) {
	string low;
	for (unsigned char c : server_msg) {
		low.push_back((char)std::tolower(c));
	}
	return low.find("model") != string::npos &&
	       (low.find("unknown") != string::npos || low.find("not exist") != string::npos ||
	        low.find("not found") != string::npos || low.find("invalid") != string::npos ||
	        low.find("not a valid") != string::npos);
}

static bool ContainsCI(const string &haystack, const char *needle_lower) {
	string low;
	low.reserve(haystack.size());
	for (unsigned char c : haystack) {
		low.push_back((char)std::tolower(c));
	}
	return low.find(needle_lower) != string::npos;
}

DecideErrorInfo DecideFormatHttpError(const DecideRemoteConfig &cfg, int status, const string &body, int attempts,
                                      double elapsed_s) {
	DecideErrorInfo info;
	string server = DecideExtractServerMessage(body, cfg.api_key);
	const bool html = DecideBodyLooksLikeHtml(body);
	const string srv = server.empty() ? "" : ": \"" + server + "\"";
	const string fn = cfg.function;
	const string who = Who(cfg);
	const string id = cfg.registered_id.empty() ? cfg.model : cfg.registered_id;
	string what, fix;
	info.user_error = true;
	const bool cloudflare = cfg.provider == "cloudflare";
	const bool cloudflare_route =
	    cloudflare && (status == 400 || status == 404 || status == 422) &&
	    (server.find("No route for that URI") != string::npos || server.find("/model") != string::npos);
	if (cloudflare && (status == 401 || status == 403)) {
		// Cloudflare answers a wrong token and a valid token of another account the same way ("Authentication error").
		what = who + " rejected the request (HTTP " + std::to_string(status) + ")" + srv;
		fix = "Cloudflare gives this answer both for a wrong token and for a token that does not belong to account '" +
		      (cfg.account_id.empty() ? string("<account id>") : cfg.account_id) +
		      "': check that the token (" + (cfg.key_source.empty() ? string("CLOUDFLARE_API_TOKEN") : cfg.key_source) +
		      ") has Workers AI - Read and Edit permission for that account and that the account id is right; replace "
		      "the token with " + DecideSecretRecipe(cfg.provider, cfg.host, true, cfg.key_secret_name);
	} else if (cfg.provider == "liquid" && status == 404 && server.find("does not exist") != string::npos) {
		// {"error": {"message": "The model `d1:free` does not exist.", "type": "not_found_error"}}
		what = who + " does not know the model '" + cfg.model + "' (HTTP 404)" + srv;
		// Registered under the wire name: register the right name. Under an own id: keep the id, fix the name.
		fix = string("Liquid serves 'd1.3', 'd1.3-ultra', 'd1.2' and 'd1.2-ultra': ") +
		      (cfg.model == id ? string("SELECT decide_register_model('d1.3', 'liquid');")
		                       : "SELECT decide_register_model('" + id + "', 'liquid', MAP {'model': 'd1.3'});");
	} else if (cfg.wire == DecideWire::OPENAI_DECISIONS && status == 404 &&
	           server.find("does not exist or you do not have access") != string::npos) {
		// {"error": {"message": "The model `x` does not exist or you do not have access to it.", "code":
		// "model_not_found"}}
		what = who + " does not know the model '" + cfg.model + "' or this key may not use it (HTTP 404)" + srv;
		fix = "OpenAI Decisions serves the model 'gpt-6-luna': SELECT decide_register_model('gpt-6-luna', 'openai'); "
		      "(use MAP {'model': 'gpt-6-luna'} to give the model another id); if the name is right, check that the "
		      "key's project has access to it";
	} else if (cfg.wire == DecideWire::GEMINI_DECISIONS && status == 400 &&
	           (body.find("API_KEY_INVALID") != string::npos || body.find("API_KEY_EXPIRED") != string::npos ||
	            server.find("API key not valid") != string::npos || server.find("API key expired") != string::npos)) {
		// Gemini answers a bad key with HTTP 400 (google.rpc INVALID_ARGUMENT, reason API_KEY_INVALID), not 401.
		what = who + " rejected the API key (HTTP 400)" + srv;
		fix = (cfg.key_source.empty() ? string("check the API key") : "the key came from " + cfg.key_source) +
		      "; use a valid one (aistudio.google.com/apikey): " +
		      DecideSecretRecipe(cfg.provider, cfg.host, true, cfg.key_secret_name) +
		      " (a stored secret overrides env vars)";
	} else if (cfg.wire == DecideWire::GEMINI_DECISIONS && status == 404) {
		// {"error":{"message":"Requested model not found. ...","code":"not_found"}}
		what = who + " does not know the model '" + cfg.model + "' (HTTP 404)" + srv;
		fix = string("Gemini Decisions serves the models 'gemini-decision-2' and 'gemini-decision-1': ") +
		      (cfg.model == id
		           ? string("SELECT decide_register_model('gemini-decision-2', 'gemini');")
		           : "SELECT decide_register_model('" + id + "', 'gemini', MAP {'model': 'gemini-decision-2'});");
	} else if (cloudflare_route) {
		what = who + " does not know the model '" + cfg.model + "' (HTTP " + std::to_string(status) + ")" + srv;
		fix = string("Cloudflare serves the models 'clef-2', 'clef', 'clef-flash' and 'clef-omni': ") +
		      (cfg.model == id ? string("SELECT decide_register_model('clef-2', 'cloudflare');")
		                       : "SELECT decide_register_model('" + id + "', 'cloudflare', MAP {'model': 'clef-2'});");
	} else if (cfg.provider == "microsoft" && (status == 404 || status == 422)) {
		what = who + " did not accept the deployment '" + cfg.model + "', the address or a question (HTTP " +
		       std::to_string(status) + ")" + srv;
		fix = "the model name is your deployment's name in Foundry, not 'Microsoft-Decision-1.1', and the endpoint is the "
		      "host of that resource: SELECT decide_register_model('" + id + "', 'microsoft', MAP {'model': "
		      "'<deployment name>', 'endpoint': 'https://<resource host>'}); (under another id if '" + id +
		      "' is taken: decide_unregister_model('" + id + "') frees it)";
	} else if (cfg.provider == "openrouter" && (status == 400 || status == 404 || status == 422) &&
	           (ModelProblem(server) || ContainsCI(server, "no endpoints found"))) {
		what = who + " does not know the model '" + cfg.model + "' (HTTP " + std::to_string(status) + ")" + srv;
		fix = string("OpenRouter model ids use '<author>/<model>' (see https://openrouter.ai/rankings/decisions), e.g. ") +
		      (cfg.model == id
		           ? string("SELECT decide_register_model('perplexity/pplx-decider-v1.3:free', 'openrouter');")
		           : "SELECT decide_register_model('" + id +
		                 "', 'openrouter', MAP {'model': 'perplexity/pplx-decider-v1.3:free'}); "
		                 "(under another id if '" +
		                 id + "' is taken: decide_unregister_model('" + id + "') frees it)");
	} else if (status == 402) {
		what = who + " refused the request for insufficient credits (HTTP 402)" + srv;
		fix = cfg.provider == "openrouter"
		          ? "add credits at https://openrouter.ai/settings/credits, or use a free model such as "
		            "'perplexity/pplx-decider-v1.3:free'"
		          : "check your account balance or billing plan with " + cfg.display;
	} else if (status == 401) {
		what = who + " rejected the API key (HTTP 401)" + srv;
		fix = (cfg.key_source.empty() ? string("check the API key") : "the key came from " + cfg.key_source) +
		      "; use a valid one: " + DecideSecretRecipe(cfg.provider, cfg.host, true, cfg.key_secret_name) +
		      " (a stored secret overrides env vars)";
	} else if (status == 403) {
		what = who + " refused access (HTTP 403)" + srv;
		fix = "the key is valid but not allowed to use model '" + cfg.model +
		      "' or this endpoint; check the key's permissions or plan with the provider";
	} else if (status == 404 || ((status == 400 || status == 422) && ModelProblem(server))) {
		what = who + " does not know the model '" + cfg.model + "' or the path '" + cfg.path + "' (HTTP " +
		       std::to_string(status) + ")" + srv;
		fix = "the model name sent is '" + cfg.model + "'" +
		      (cfg.model == id ? " (the registered id)" : "") +
		      "; use the provider's own model name: SELECT decide_register_model('" + id + "', '" + cfg.provider +
		      "', MAP {'model': '<provider model name>'}); or fix the path with MAP {'path': '/...'}";
	} else if (status == 400 || status == 422) {
		what = who + " rejected the request (HTTP " + std::to_string(status) + ")" + srv;
		string low;
		for (unsigned char c : body) {
			low.push_back((char)std::tolower(c));
		}
		if (low.find("criteria") != string::npos) {
			fix = "the answer options were refused; register the model with MAP {'criteria': 'name'} (each option "
			      "sent as its own description) or MAP {'criteria': 'null'}";
		} else {
			fix = string("the request was built from your question and options; check them, and that this endpoint "
			             "speaks the ") +
			      (cfg.wire == DecideWire::OPENAI_DECISIONS
			           ? "OpenAI Decisions API"
			           : (cfg.wire == DecideWire::GEMINI_DECISIONS ? "Gemini Decisions API" : "System One protocol")) +
			      " (SELECT * FROM decide_models())";
		}
	} else if (status == 429) {
		info.user_error = false;
		what = who + " is rate limiting requests (HTTP 429)" + AttemptsPhrase(attempts, elapsed_s) + srv;
		fix = "slow down or retry later; allow more retries with SET anofox_decide_max_retries = 8; (Retry-After is "
		      "honoured)";
	} else if (status == 408 || status == 504) {
		info.user_error = false;
		what = who + " timed out (HTTP " + std::to_string(status) + ")" + AttemptsPhrase(attempts, elapsed_s) + srv;
		fix = "retry later, or give slow models more time: SET anofox_decide_timeout_ms = " +
		      std::to_string(std::max<int64_t>(60000, int64_t(cfg.timeout_ms) * 2)) + ";";
	} else if (status >= 500) {
		info.user_error = false;
		what = who + " had a server error (HTTP " + std::to_string(status) + ")" + AttemptsPhrase(attempts, elapsed_s) +
		       srv;
		fix = "this is not a problem with your query: retry later, or use another model (SELECT * FROM decide_models())";
	} else {
		what = who + " answered HTTP " + std::to_string(status) + srv;
		fix = "check the endpoint and path in SELECT * FROM decide_models()";
	}
	if (server.empty() && html) {
		what += " with an HTML page instead of JSON (a login or error page: is this the right endpoint?)";
	}
	info.message = DecideMsg(fn, what, fix);
	return info;
}

DecideErrorInfo DecideFormatTransportError(const DecideRemoteConfig &cfg, const DecideHttpResponse &response,
                                           int attempts, double elapsed_s) {
	DecideErrorInfo info;
	const string who = Who(cfg);
	const string kind = response.error_kind;
	const bool loopback = DecideHostIsLoopback(cfg.host);
	string what, fix;
	if (kind == "invalid_endpoint") {
		info.user_error = true;
		what = "the endpoint '" + string(cfg.ssl ? "https://" : "http://") + HostPort(cfg) + "' cannot be used";
		fix = "an endpoint is scheme://host[:port], e.g. MAP {'endpoint': 'https://host'}";
	} else if (kind == "connection") {
		if (loopback) {
			what = who + " is not reachable: nothing is listening on " + HostPort(cfg) + " (connection refused)";
			fix = "start the server on this machine (e.g. `strands-decider serve <model> --port " +
			      std::to_string(cfg.port) + "`, or your Kev / local server) and retry";
		} else {
			what = who + " is not reachable: no connection to " + HostPort(cfg) + AttemptsPhrase(attempts, elapsed_s) +
			       " (connection refused, or the host name could not be resolved)";
			fix = "check the host name and port, that the server is running, and that this machine can reach it "
			      "(proxy settings: HTTPS_PROXY / NO_PROXY)";
		}
	} else if (kind == "timeout" || kind == "read") {
		what = who + " did not answer within " + std::to_string(cfg.timeout_ms) + " ms" +
		       AttemptsPhrase(attempts, elapsed_s);
		fix = "give a slow model more time: SET anofox_decide_timeout_ms = " +
		      std::to_string(std::max<int64_t>(60000, int64_t(cfg.timeout_ms) * 2)) +
		      (attempts > 1 ? "; or fail fast with SET anofox_decide_max_retries = 0;" : ";");
	} else if (kind == "too_large") {
		what = who + " sent too much (" + response.transport_error + ")";
		fix = "check the endpoint and path in SELECT * FROM decide_models()";
	} else if (kind == "tls") {
		what = "the secure connection to " + HostPort(cfg) + " failed (" + response.transport_error + ")";
		fix = "check the system CA certificates and any proxy that intercepts HTTPS; plain http:// is only allowed "
		      "for servers on this machine";
	} else if (kind == "proxy") {
		what = "connecting to " + HostPort(cfg) + " through the proxy failed (" + response.transport_error + ")" + AttemptsPhrase(attempts, elapsed_s);
		fix = "check HTTPS_PROXY / HTTP_PROXY / NO_PROXY (localhost is never proxied)";
	} else {
		what = who + " could not be reached (" + response.transport_error + ")" + AttemptsPhrase(attempts, elapsed_s);
		fix = "check the endpoint and your network (SELECT * FROM decide_models() shows the endpoint)";
	}
	info.message = DecideMsg(cfg.function, what, fix);
	return info;
}

//--- Evaluate ----------------------------------------------------------------

static string GateMessage(const string &function, const string &id, const string &display, const string &endpoint) {
	return DecideMsg(function,
	                 "model '" + id + "' is a " + display + " model: calling it sends your text to " + endpoint +
	                     ", and remote calls are off",
	                 "SET anofox_decide_allow_remote = true;");
}

bool DecideHasControlChar(const string &value) {
	for (unsigned char c : value) {
		if (c < 0x20 || c == 0x7f) {
			return true;
		}
	}
	return false;
}

DecideHeaderList DecideAuthHeaders(const DecideRemoteConfig &cfg) {
	DecideHeaderList headers;
	if (cfg.send_auth && DecideHasControlChar(cfg.api_key)) {
		// Never put a line break into a header (it would start another one); the key itself is not shown.
		throw InvalidInputException(DecideMsg(
		    cfg.function, "the API key for " + cfg.display + " (from " + (cfg.key_source.empty() ? string("?") : cfg.key_source) +
		                      ") contains a control character such as a line break",
		    "copy the key again without the line break, e.g. CREATE OR REPLACE SECRET ... API_KEY trim(getenv('...'))"));
	}
	if (cfg.send_auth) {
		// Gemini answers a bearer token with 401; its key goes in x-goog-api-key (never in the URL, where ?key=
		// would leak it into logs and proxies).
		if (cfg.wire == DecideWire::GEMINI_DECISIONS) {
			headers.emplace_back("x-goog-api-key", cfg.api_key);
		} else if (cfg.provider == "microsoft") {
			headers.emplace_back("api-key", cfg.api_key); // Authorization: Bearer is for Entra ID tokens
		} else {
			headers.emplace_back("Authorization", "Bearer " + cfg.api_key);
		}
	}
	return headers;
}

string DecideGeminiSafetyCode(int status, const string &body) {
	if (status != 400) {
		return "";
	}
	YyjsonDoc doc(yyjson_read(body.c_str(), body.size(), 0));
	auto root = doc.doc ? yyjson_doc_get_root(doc.doc) : nullptr;
	auto err = root && yyjson_is_obj(root) ? yyjson_obj_get(root, "error") : nullptr;
	auto code = err && yyjson_is_obj(err) ? yyjson_obj_get(err, "code") : nullptr;
	if (!code || !yyjson_is_str(code)) {
		return "";
	}
	const string c = ValStr(code);
	for (auto known : {"safety", "prohibited_content", "blocklist", "image_safety", "content_blocked"}) {
		if (c == known) {
			return c;
		}
	}
	return "";
}

static void PopulateRemoteUsageStats(const string &response_body, const string &request_body,
                                     const vector<DecideAnswer> &answers, DecideEvalStats &stats) {
	for (const auto &a : answers) {
		if (a.refused) {
			stats.refusals++;
		}
	}
	bool got_input_tokens = false;
	if (!response_body.empty()) {
		YyjsonDoc doc(yyjson_read(response_body.c_str(), response_body.size(), 0));
		auto root = doc.doc ? yyjson_doc_get_root(doc.doc) : nullptr;
		auto usage = (root && yyjson_is_obj(root)) ? yyjson_obj_get(root, "usage") : nullptr;
		if (usage && yyjson_is_obj(usage)) {
			auto in_v = yyjson_obj_get(usage, "prompt_tokens");
			if (!in_v) {
				in_v = yyjson_obj_get(usage, "input_tokens");
			}
			if (in_v && yyjson_is_num(in_v)) {
				stats.input_tokens = yyjson_get_sint(in_v);
				stats.input_tokens_estimated = false;
				got_input_tokens = true;
			}
			auto out_v = yyjson_obj_get(usage, "completion_tokens");
			if (!out_v) {
				out_v = yyjson_obj_get(usage, "output_tokens");
			}
			if (out_v && yyjson_is_num(out_v)) {
				stats.output_tokens = yyjson_get_sint(out_v);
			}
			auto cost_v = yyjson_obj_get(usage, "cost");
			if (!cost_v) {
				cost_v = yyjson_obj_get(usage, "total_cost");
			}
			if (!cost_v) {
				cost_v = yyjson_obj_get(usage, "cost_usd");
			}
			if (cost_v && yyjson_is_num(cost_v)) {
				stats.cost_usd = yyjson_get_num(cost_v);
				stats.has_cost = true;
			}
		}
	}
	if (!got_input_tokens) {
		stats.input_tokens = DecideEstimateTokensFromChars(request_body.size());
		stats.input_tokens_estimated = true;
	}
}

http::Origin DecideOriginOf(const DecideRemoteConfig &cfg) {
	const bool bare_ipv6 = cfg.host.find(':') != string::npos && cfg.host[0] != '[';
	const string host = bare_ipv6 ? "[" + cfg.host + "]" : cfg.host;
	try {
		return http::ParseUrl(string(cfg.ssl ? "https://" : "http://") + host + ":" + std::to_string(cfg.port)).origin;
	} catch (const std::invalid_argument &) {
		DecideHttpResponse bad;
		bad.error_kind = "invalid_endpoint";
		throw InvalidInputException(DecideFormatTransportError(cfg, bad, 0, 0).message);
	}
}

vector<DecideAnswer> DecideRemoteEvaluateOver(const DecideRemoteConfig &cfg, const string &state, const vector<DecideQuestion> &questions,
                                              const DecideLine &line, const DecideTurns &turns, const DecideQueryScope &query,
                                              DecideEvalStats *stats_out) {
	if (!cfg.allow_remote) {
		throw InvalidInputException(GateMessage(cfg.function, cfg.registered_id.empty() ? cfg.model : cfg.registered_id,
		                                        cfg.display, string(cfg.ssl ? "https://" : "http://") + HostPort(cfg)));
	}
	if (cfg.max_questions > 0 && questions.size() > (size_t)cfg.max_questions) {
		throw InvalidInputException(DecideMsg(
		    cfg.function,
		    cfg.display + " accepts at most " + std::to_string(cfg.max_questions) + " questions per request, got " +
		        std::to_string(questions.size()),
		    "split the questions across several calls (anofox_decide_max_questions caps one call; this model's own "
		    "limit is " + std::to_string(cfg.max_questions) + ")"));
	}
	string body;
	if (cfg.wire == DecideWire::OPENAI_DECISIONS) {
		DecideOpenAIRequestOptions options;
		options.input_mode = cfg.input_mode;
		options.prompt_cache_key = cfg.prompt_cache_key;
		body = DecideBuildOpenAIRequestJson(state, cfg.model, questions, options);
	} else if (cfg.wire == DecideWire::GEMINI_DECISIONS) {
		body = DecideBuildGeminiRequestJson(state, cfg.model, questions, cfg.function);
	} else {
		body = DecideBuildRequestJson(state, cfg.model, questions, cfg.criteria_names);
	}
	DecidePostRequest request;
	request.origin = DecideOriginOf(cfg);
	request.path = cfg.path;
	request.headers = DecideAuthHeaders(cfg);
	request.api_key = cfg.send_auth ? cfg.api_key : "";
	request.max_retries = cfg.max_retries;
	request.body = std::move(body);
	const auto started = std::chrono::steady_clock::now();
	auto last = DecidePost(request, line, turns, query);
	const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
	auto finalize_stats = [&](const string &resp_body, const vector<DecideAnswer> &ans) {
		if (!stats_out) {
			return;
		}
		stats_out->model_id = cfg.registered_id.empty() ? cfg.model : cfg.registered_id;
		stats_out->provider = cfg.provider;
		stats_out->device = "remote";
		stats_out->batches = 1;
		stats_out->questions_total = static_cast<int64_t>(questions.size());
		stats_out->http_requests = last.requests;
		stats_out->http_retries = std::max(0, last.requests - 1);
		stats_out->http_unanswered = last.unanswered;
		stats_out->inference_ms = elapsed * 1000.0;
		PopulateRemoteUsageStats(resp_body, request.body, ans, *stats_out);
	};
	if (last.error_kind == "stopped") {
		if (last.requests > 0) {
			finalize_stats("", {});
		}
		query.ThrowStopped();
	}
	// Only a connect timeout is reported as "timeout" (a slow answer is "read"). On this machine a
	// connect can only time out when nothing is listening: Windows does not refuse a closed
	// loopback port at once but lets the SYN time out, so report both the same way.
	if (last.error_kind == "timeout" && DecideHostIsLoopback(cfg.host)) {
		last.error_kind = "connection";
	}
	// Nothing derived from a response (answer names, quoted text, server messages) may carry the key: it is
	// removed from the body before the body is parsed, quoted or truncated anywhere.
	if (last.transport_ok && !cfg.api_key.empty()) {
		ReplaceAll(last.body, cfg.api_key, "<redacted>");
		http::Redactor other_forms; // percent-encoded, escaped for JSON, base64
		other_forms.Add(cfg.api_key);
		last.body = other_forms.Redact(std::move(last.body));
	}
	if (last.transport_ok && last.status == 200) {
		const string &id = cfg.registered_id.empty() ? cfg.model : cfg.registered_id;
		try {
			auto parsed = cfg.wire == DecideWire::OPENAI_DECISIONS   ? DecideParseOpenAIResponseJson(last.body, questions, cfg.function, Who(cfg), id)
			              : cfg.wire == DecideWire::GEMINI_DECISIONS ? DecideParseGeminiResponseJson(last.body, questions, cfg.function, Who(cfg), id)
			                                                         : DecideParseResponseJson(last.body, questions, cfg.function, Who(cfg), id);
			finalize_stats(last.body, parsed);
			return parsed;
		} catch (...) {
			finalize_stats(last.body, {}); // it was paid all the same
			throw;
		}
	}
	if (!last.transport_ok) {
		finalize_stats("", {});
		auto info = DecideFormatTransportError(cfg, last, last.requests, elapsed);
		if (info.user_error) {
			throw InvalidInputException(info.message);
		}
		throw IOException(info.message);
	}
	if (cfg.wire == DecideWire::GEMINI_DECISIONS && !DecideGeminiSafetyCode(last.status, last.body).empty()) {
		// Gemini blocks the whole request (HTTP 400, error.code "safety", ...) and answers nothing: the row is a
		// refusal of every question, as an OpenAI refusal is (NULL and kind 'refusal' in SQL), not a failed query.
		vector<DecideAnswer> refused;
		for (auto &q : questions) {
			DecideAnswer a;
			a.id = q.id;
			a.kind = q.kind;
			a.refused = true;
			a.probability = std::numeric_limits<double>::quiet_NaN();
			refused.push_back(std::move(a));
		}
		finalize_stats("", refused);
		return refused;
	}
	finalize_stats("", {});
	auto info = DecideFormatHttpError(cfg, last.status, last.body, last.requests, elapsed);
	if (info.user_error) {
		throw InvalidInputException(info.message);
	}
	throw IOException(info.message);
}

vector<DecideAnswer> DecideRemoteEvaluateOverHttp(const DecideRemoteConfig &cfg, const string &state, const vector<DecideQuestion> &questions,
                                                  const DecideQueryScope &query, DecideEvalStats *stats) {
	const auto origin = DecideOriginOf(cfg);
	const DecideTurns turns(origin, cfg.api_key, cfg.max_concurrency);
	return DecideRemoteEvaluateOver(cfg, state, questions, DecideOpenLine(origin, cfg.timeout_ms, cfg.function), turns, query, stats);
}

DecideRemoteConfig DecideRemotePrepare(ClientContext &context, const DecideRemoteTarget &target,
                                       const string &function) {
	// The operator's switch comes before everything a session can set, and before any secret is read.
	DecideModelQuery(context, function, target.registered_id.empty() ? target.wire_model : target.registered_id);
	// The opt-in comes next: it is the one thing every remote model needs, and a missing key
	// should not be the first thing a user hits only to meet the gate right after.
	Value allow_v;
	bool allow = false;
	if (context.TryGetCurrentSetting("anofox_decide_allow_remote", allow_v) && !allow_v.IsNull()) {
		allow = BooleanValue::Get(allow_v.DefaultCastAs(LogicalType::BOOLEAN));
	}
	auto profile = DecideFindRemoteProfile(target.provider);
	if (!allow) {
		const string endpoint =
		    !target.endpoint.empty() ? target.endpoint : string(profile ? profile->default_endpoint : "");
		throw InvalidInputException(
		    GateMessage(function, target.registered_id.empty() ? target.wire_model : target.registered_id,
		                profile ? profile->display : target.provider, endpoint.empty() ? string("its endpoint") : endpoint));
	}
	auto cfg = DecideResolveConfig(context, target, function);
	// 0 = automatic (the provider's default); an explicit number applies to every remote model.
	Value conc_v;
	int64_t configured = 0;
	if (context.TryGetCurrentSetting("anofox_decide_max_concurrency", conc_v) && !conc_v.IsNull()) {
		configured = BigIntValue::Get(conc_v.DefaultCastAs(LogicalType::BIGINT));
	}
	cfg.max_concurrency = configured > 0 ? (int)configured : (profile ? profile->default_concurrency : 1);
	return cfg;
}

DecideQueryScope DecideModelQuery(ClientContext &context, const string &function, const string &model) {
	return DecideQueryScope(context, function, "calling model '" + model + "' is",
	                        "open the database without enable_external_access = false (it cannot be switched on again), or use a local model");
}

vector<DecideAnswer> DecideRemoteEvaluate(ClientContext &context, const string &state,
                                          const vector<DecideQuestion> &questions,
                                          const DecideRemoteTarget &target, const string &function) {
	auto cfg = DecideRemotePrepare(context, target, function);
	DecideEvalStats stats;
	try {
		auto out = DecideRemoteEvaluateOverHttp(cfg, state, questions, DecideModelQuery(context, function, cfg.registered_id), &stats);
		DecideRecordEvalStats(context, stats);
		return out;
	} catch (...) {
		if (stats.http_requests > 0) {
			DecideRecordEvalStats(context, stats);
		}
		throw;
	}
}

void DecideRemoteRunJobs(vector<DecideRemoteJob> &jobs, const DecideQueryScope &query) {
	if (jobs.empty()) {
		return;
	}
	int limit = 64;
	for (auto &job : jobs) {
		limit = std::min(limit, std::max(1, job.cfg.max_concurrency));
	}
	std::atomic<size_t> next {0};
	std::atomic<bool> failed {false};
	auto worker = [&]() {
		while (!failed.load()) {
			const size_t i = next.fetch_add(1);
			if (i >= jobs.size()) {
				break;
			}
			try {
				jobs[i].cfg.max_concurrency = limit;
				jobs[i].answers = DecideRemoteEvaluateOverHttp(jobs[i].cfg, *jobs[i].state, *jobs[i].questions, query, &jobs[i].stats);
			} catch (...) {
				jobs[i].error = std::current_exception();
				failed.store(true);
			}
		}
	};
	const size_t workers = std::min<size_t>(jobs.size(), (size_t)limit);
	vector<std::thread> pool;
	for (size_t t = 1; t < workers; t++) {
		try {
			pool.emplace_back(worker);
		} catch (...) {
			break; // out of threads: the workers that did start (and this one) take all the jobs
		}
	}
	worker();
	for (auto &t : pool) {
		t.join();
	}
}

} // namespace anofox
} // namespace duckdb
