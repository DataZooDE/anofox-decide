#include "decide_http.hpp"

#include "decide_errors.hpp"
#include "decide_remote.hpp"
#include "decide_trim.hpp"

#include "datazoo/http_duckdb/query.hpp"
#include "datazoo/oauth2/provider.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/logging/logger.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb_compat.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <map>
#include <mutex>
#ifndef _WIN32
#include <pthread.h>
#endif

namespace duckdb {
namespace anofox {

namespace {

constexpr std::chrono::minutes kLineAge {5}; // a changed system trust store is noticed then
constexpr size_t kMostLines = 16;
constexpr size_t kMostAnswerBytes = size_t(100) << 20;
constexpr size_t kErrorPageBytes = size_t(1) << 20;
constexpr int kLostAnswers = 2; // so one repeat

std::chrono::milliseconds Milliseconds(int64_t value) {
	return std::chrono::milliseconds(std::min<int64_t>(std::max<int64_t>(value, 1), 24 * 60 * 60 * 1000));
}

//! What the requests of this process share: transports with their open connections, and the governors.
class Wire {
public:
	//! Never destroyed: OpenSSL may be gone before static destructors run. A forked child gets its own, because it must neither use the
	//! parent's connections nor wait for a lock that another thread held at that moment.
	static Wire &Get() {
		static std::atomic<Wire *> wire {nullptr};
		static std::once_flag once;
		std::call_once(once, [] {
			wire = new Wire();
#ifndef _WIN32
			pthread_atfork(nullptr, nullptr, [] { wire = new Wire(); });
#endif
		});
		return *wire.load();
	}

	http::Governors governors {0, http::Ceiling::SMALLEST};

	//! A pool of its own for each: a connection keeps the time-outs it was opened with.
	DecideLine Line(const http::TransportConfig &config) {
		string key;
		for (auto &part : {std::to_string(config.connect_timeout.count()), config.proxy_host, std::to_string(config.proxy_port), config.proxy_user,
		                   config.proxy_password, StringUtil::Join(vector<string>(config.no_proxy.begin(), config.no_proxy.end()), ",")}) {
			key += std::to_string(part.size()) + ":" + part;
		}
		const auto now = std::chrono::steady_clock::now();
		std::lock_guard<std::mutex> guard(lock);
		for (auto it = lines.begin(); it != lines.end();) {
			it = now - it->second.made > kLineAge ? lines.erase(it) : std::next(it);
		}
		auto found = lines.find(key);
		if (found == lines.end()) {
			if (lines.size() >= kMostLines) {
				lines.erase(std::min_element(lines.begin(), lines.end(), [](const std::pair<const string, Entry> &a, const std::pair<const string, Entry> &b) {
					return a.second.made < b.second.made;
				}));
			}
			found = lines.emplace(key, Entry {{std::make_shared<http::HttplibTransport>(config), std::make_shared<http::ConnectionPool>(), config.proxy_host}, now}).first;
		}
		return found->second.line;
	}

private:
	struct Entry {
		DecideLine line;
		http::TimePoint made;
	};
	std::mutex lock;
	std::map<string, Entry> lines;
};

//! Whose requests they are, as a hash: part of the keys of connections and governors. Empty without a key.
string KeyIdentity(const string &api_key) {
	if (api_key.empty()) {
		return string();
	}
	datazoo::oauth2::LoginParts parts;
	parts.provider = "decide";
	parts.login = api_key;
	return datazoo::oauth2::LoginIdentity(parts);
}

//! A key that never changes, for one origin. `authorization` is empty for a key that goes in a header of the request.
class Key : public http::Authenticator {
public:
	Key(http::Origin origin_p, string authorization_p, const string &api_key)
	    : origin(std::move(origin_p)), authorization(std::move(authorization_p)), identity(KeyIdentity(api_key)) {
	}
	const http::Origin &For() const override {
		return origin;
	}
	string Authorization(const string &, const http::Canceller &) override {
		return authorization;
	}
	string Identity() const override {
		return identity;
	}

private:
	http::Origin origin;
	string authorization;
	string identity;
};

//! NAME, or name in lower case; `used` is the one that is set.
string Environment(const string &name, string &used) {
	for (auto &variant : {name, StringUtil::Lower(name)}) {
		const char *value = std::getenv(variant.c_str());
		if (value && *value) {
			used = variant;
			return value;
		}
	}
	return string();
}

string PercentDecode(const string &text) {
	const auto digit = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; };
	string out;
	for (size_t i = 0; i < text.size(); i++) {
		if (text[i] == '%' && i + 2 < text.size() && digit(text[i + 1]) >= 0 && digit(text[i + 2]) >= 0) {
			out += static_cast<char>(digit(text[i + 1]) * 16 + digit(text[i + 2]));
			i += 2;
		} else {
			out += text[i];
		}
	}
	return out;
}

//! Did the request go out, so that a paid service may have worked on it, without an answer?
bool Unanswered(const http::Attempt &a) {
	return a.sent != http::Sent::NO && !a.Answered() && a.failure != http::Failure::TOO_LARGE && a.failure != http::Failure::SINK;
}

string KindOf(const http::Attempt &a, const string &proxy_host) {
	switch (a.failure) {
	case http::Failure::RESOLVE:
	case http::Failure::CONNECT:
		// NO_PROXY may have led past it: the reason says who was asked
		return !proxy_host.empty() && (StringUtil::Contains(a.error, "the proxy ") || StringUtil::Contains(a.error, proxy_host)) ? "proxy"
		       : a.timed_out                                                                                                   ? "timeout"
		                                                                                                                       : "connection";
	case http::Failure::TLS:
		return "tls";
	case http::Failure::TOO_LARGE:
		return "too_large";
	case http::Failure::SINK:
		return "refused";
	default:
		return "read";
	}
}

void Tell(DecideHttpResponse &out, http::Attempt &a, const string &proxy_host) {
	out.transport_ok = a.Answered();
	out.status = a.response.status > 0 ? a.response.status : -1;
	out.body = std::move(a.response.body);
	if (!out.transport_ok) {
		out.transport_error = a.error;
		out.error_kind = KindOf(a, proxy_host);
		out.timed_out = a.timed_out;
	}
}

//! Counts and logs every attempt of one exchange.
std::function<void(const http::Request &, const http::Attempt &)> Observer(DecideHttpResponse &out, const DecideQueryScope &query) {
	return [&out, &query](const http::Request &request, const http::Attempt &attempt) {
		out.requests++;
		out.unanswered += Unanswered(attempt);
		if (query.log) {
			query.log(request, attempt);
		}
	};
}

http::Judgement Judge(const http::Attempt &answered) {
	switch (answered.response.status) {
	case 429:
	case 503:
	case 529:
		return {http::Verdict::REFUSED, true};
	case 500:
	case 502:
	case 504:
		return {http::Verdict::FAILED, false};
	default:
		return {http::Verdict::FINAL, false};
	}
}

} // namespace

//--- Query -------------------------------------------------------------------

DecideQueryScope::DecideQueryScope(ClientContext &context, const string &function, const string &what, const string &fix) {
	Value access;
	if (duckdb_compat::TryGetContextSetting(context, "enable_external_access", access) && !access.IsNull() && !access.GetValue<bool>()) {
		throw PermissionException(DecideMsg(function, what + " not allowed because enable_external_access is off", fix));
	}
	canceller = http::QueryCanceller(context).Get();
	check = [&context] { http::QueryCanceller(context).Check(); };
	log = [&context](const http::Request &request, const http::Attempt &attempt) {
		http::LogAttempt(Logger::Get(context), nullptr, request, attempt);
	};
}

void DecideQueryScope::ThrowStopped() const {
	if (check) {
		check();
	}
	throw InterruptException();
}

//--- Limits ------------------------------------------------------------------

DecideTurns::DecideTurns(const http::Origin &origin, const string &api_key, int max_concurrency)
    : DecideTurns(std::shared_ptr<http::SharedGovernor>(&Wire::Get().governors.Of(origin, KeyIdentity(api_key)), [](http::SharedGovernor *) {}),
                  max_concurrency) {
}

DecideTurns::DecideTurns(std::shared_ptr<http::SharedGovernor> own, int max_concurrency)
    : governor(std::move(own)), streams(static_cast<uint32_t>(std::max(1, max_concurrency))) {
	std::lock_guard<std::mutex> guard(governor->lock);
	governor->governor.AddScan(streams);
}

DecideTurns::~DecideTurns() {
	std::lock_guard<std::mutex> guard(governor->lock);
	governor->governor.RemoveScan(streams);
}

//--- Lines -------------------------------------------------------------------

void DecideReadProxy(const http::Origin &origin, http::TransportConfig &config, const string &function) {
	if (DecideHostIsLoopback(origin.host)) {
		return; // text and key for a server on this machine stay on it
	}
	string name, ignored;
	auto proxy = Environment(origin.Secure() ? "HTTPS_PROXY" : "HTTP_PROXY", name);
	if (proxy.empty()) {
		proxy = Environment("ALL_PROXY", name);
	}
	if (proxy.empty()) {
		return;
	}
	for (auto &entry : StringUtil::Split(Environment("NO_PROXY", ignored), ',')) {
		DecideTrim(entry);
		if (!entry.empty()) {
			config.no_proxy.push_back(entry);
		}
	}
	const auto scheme_end = proxy.find("://");
	const auto scheme = scheme_end == string::npos ? string("http") : StringUtil::Lower(proxy.substr(0, scheme_end));
	auto rest = scheme_end == string::npos ? proxy : proxy.substr(scheme_end + 3);
	rest = rest.substr(0, rest.find('/'));
	const auto at = rest.rfind('@');
	const auto login = at == string::npos ? string() : rest.substr(0, at);
	rest = at == string::npos ? rest : rest.substr(at + 1);
	try {
		if (scheme != "http" && scheme != "https") {
			throw std::invalid_argument("scheme");
		}
		const auto url = http::ParseUrl("http://" + rest);
		config.proxy_host = url.origin.host;
		config.proxy_port = url.origin.port;
	} catch (const std::invalid_argument &) {
		// the value may hold a password
		throw InvalidInputException(DecideMsg(function, "the environment variable " + name + " names a proxy that cannot be used (only http:// proxies can)",
		                                      "set " + name + "=http://<host>:<port>, or NO_PROXY=" + origin.host + " to go without it, before starting DuckDB"));
	}
	const auto colon = login.find(':');
	config.proxy_user = PercentDecode(login.substr(0, colon));
	config.proxy_password = colon == string::npos ? string() : PercentDecode(login.substr(colon + 1));
}

DecideLine DecideOpenLine(const http::Origin &origin, int timeout_ms, const string &function) {
	http::TransportConfig config;
	config.connect_timeout = config.read_timeout = Milliseconds(timeout_ms);
	config.user_agent = "anofox-decide";
	DecideReadProxy(origin, config, function);
	return Wire::Get().Line(config);
}

//--- Requests ----------------------------------------------------------------

DecideHttpResponse DecidePost(const DecidePostRequest &post, const DecideLine &line, const DecideTurns &turns, const DecideQueryScope &query) {
	DecideHttpResponse out;
	http::Request request;
	request.method = "POST";
	request.origin = post.origin;
	request.target = post.path;
	request.body = post.body;
	request.content_type = "application/json";
	request.repeat = http::Repeat::SAFE; // sent over kept connections and left at once by Ctrl-C; how often it may be paid is said below
	request.max_body_bytes = kMostAnswerBytes;
	string authorization;
	for (auto &header : post.headers) {
		if (header.first == "Authorization") {
			authorization = header.second;
		} else {
			request.headers.push_back(header);
		}
	}
	Key key(post.origin, authorization, post.api_key);

	const bool local = DecideHostIsLoopback(post.origin.host);
	http::Policy policy;
	policy.max_retries = std::max(0, post.max_retries);
	policy.most_lost = std::min(kLostAnswers, 1 + policy.max_retries);
	policy.first_delay = std::chrono::milliseconds(200);
	policy.longest_delay = std::chrono::milliseconds(5000);
	policy.longest_retry_after = std::chrono::milliseconds(30000);
	policy.judge = Judge;
	policy.give_up = [local](const http::Attempt &a, int) {
		// a server on this machine that does not run will not in a second either; Windows lets that time out
		return (local && a.failure == http::Failure::CONNECT) || (a.timed_out && (a.failure == http::Failure::SEND || a.failure == http::Failure::RECEIVE));
	};
	policy.observe = Observer(out, query);
	http::Attempt last;
	try {
		last = http::Exchange({*line.transport, *line.pool, turns.Governor(), http::Clock::System()}, std::move(request), query.canceller, policy, &key)
		           .Run()
		           .attempt;
	} catch (const std::invalid_argument &e) {
		out.transport_error = e.what();
		out.error_kind = "invalid_endpoint";
		return out;
	}
	if (last.failure == http::Failure::CANCELLED) {
		out.error_kind = "stopped";
		return out;
	}
	Tell(out, last, line.proxy_host);
	return out;
}

DecideFetchResult DecideFetch(const DecideFetchRequest &fetch, const DecideQueryScope &query) {
	DecideFetchResult out;
	http::Request request;
	string proxy_host;
	http::Attempt last;
	try {
		request = http::Request::Make("GET", http::ParseUrl(fetch.url));
		request.max_body_bytes = std::max<uint64_t>(fetch.max_bytes, kErrorPageBytes); // for more there is the check of the file
		request.headers.emplace_back("Accept-Encoding", "identity"); // size and sha256 are those of the file
		if (fetch.range_from > 0) {
			request.headers.emplace_back("Range", "bytes=" + std::to_string(fetch.range_from) + "-");
		}
		bool wanted = false;
		request.on_head = [&](const http::Response &head) {
			wanted = head.status == 200 || head.status == 206;
			return !wanted || fetch.on_headers(head.status, head.Header("content-range"));
		};
		request.sink = [&](const char *data, size_t size) { return !wanted || fetch.on_data(data, size); };
		const auto origin = request.origin;
		const auto line = DecideOpenLine(origin, fetch.timeout_ms, fetch.function);
		proxy_host = line.proxy_host;
		Key key(origin, fetch.bearer_token.empty() ? string() : "Bearer " + fetch.bearer_token, fetch.bearer_token);
		http::SharedGovernor unlimited; // one request; a CDN has no limit per login
		http::Policy policy;
		policy.max_retries = 0; // the next call goes on where this one stopped
		policy.at_once = true;
		policy.observe = Observer(out, query);
		last = http::Exchange({*line.transport, *line.pool, unlimited, http::Clock::System()}, std::move(request), query.canceller, policy, &key)
		           .Run()
		           .attempt;
	} catch (const std::invalid_argument &e) { // never repeats the URL or the token
		out.transport_error = e.what();
		out.error_kind = "invalid_endpoint";
		return out;
	}
	if (last.failure == http::Failure::CANCELLED) {
		query.ThrowStopped();
	}
	out.location = last.response.Header("location");
	Tell(out, last, proxy_host);
	return out;
}

} // namespace anofox
} // namespace duckdb
