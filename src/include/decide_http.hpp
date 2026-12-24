#pragma once

//===----------------------------------------------------------------------===//
// decide_http.hpp — the one place this extension sends requests from, over datazoo-http. What a request means (a model's answer, a
// file) is its callers' business: decide_remote.cpp, decide_catalog.cpp, decide_accelerate.cpp.
//===----------------------------------------------------------------------===//

#include "duckdb/common/common.hpp"
#include "duckdb/common/vector.hpp"

#include "datazoo/http/exchange.hpp"
#include "datazoo/http/httplib_transport.hpp"

#include <functional>
#include <memory>
#include <string>

namespace duckdb {
class ClientContext;
namespace anofox {

namespace http = datazoo::http;
using DecideHeaderList = vector<std::pair<string, string>>;

//! What requests inherit from the query they are sent for. Not to be kept longer than the query. May be used by its threads at a time.
struct DecideQueryScope {
	http::Canceller canceller;                                          // Ctrl-C, and max_execution_time on DuckDB 2.0
	std::function<void(const http::Request &, const http::Attempt &)> log; // DuckDB's HTTP log
	std::function<void()> check;                                        // throws DuckDB's own error if the query was stopped

	//! None: for tests, which send without a query.
	DecideQueryScope() = default;
	//! Throws a PermissionException if enable_external_access is off; `what`: "calling model 'x' is", `fix`: what to do then.
	DecideQueryScope(ClientContext &context, const string &function, const string &what, const string &fix);
	//! Throws DuckDB's own error for a query that was stopped.
	[[noreturn]] void ThrowStopped() const;
};

//! While it lives, one more caller allows `max_concurrency` requests at a time to this site with this key. The smallest number of all
//! callers counts, in every query of the process; what a 429 leaves of it is remembered.
class DecideTurns {
public:
	DecideTurns(const http::Origin &origin, const string &api_key, int max_concurrency);
	//! Of a governor that nobody shares: for tests.
	DecideTurns(std::shared_ptr<http::SharedGovernor> own, int max_concurrency);
	~DecideTurns();
	DecideTurns(const DecideTurns &) = delete;
	DecideTurns &operator=(const DecideTurns &) = delete;
	http::SharedGovernor &Governor() const {
		return *governor;
	}

private:
	std::shared_ptr<http::SharedGovernor> governor;
	const uint32_t streams;
};

//! A transport with its open connections.
struct DecideLine {
	std::shared_ptr<http::Transport> transport;
	std::shared_ptr<http::ConnectionPool> pool;
	string proxy_host; // of the proxy that the requests may go through; empty: none
};
//! The process's line for this time-out and the proxy that the environment names for `origin`. Throws InvalidInputException for a proxy that
//! cannot be used, naming the variable and not its value.
DecideLine DecideOpenLine(const http::Origin &origin, int timeout_ms, const string &function);

//! The proxy for `origin` out of HTTPS_PROXY, HTTP_PROXY, ALL_PROXY and NO_PROXY (or in lower case). None for this machine. Throws as
//! DecideOpenLine does.
void DecideReadProxy(const http::Origin &origin, http::TransportConfig &config, const string &function);

struct DecideHttpResponse {
	bool transport_ok = false; // an answer came, whatever its status
	int status = -1;
	string body;
	string transport_error; // human-readable reason when transport_ok is false
	//! Why there is no answer: "connection" (refused, or the host name did not resolve), "timeout" (to connect), "read" (none in time, or
	//! the connection broke), "tls", "proxy", "too_large", "invalid_endpoint", "stopped", "refused" (downloads: the caller said stop).
	string error_kind;
	bool timed_out = false; // with "read": no answer in time
	int requests = 0;       // sent, or tried to
	int unanswered = 0;     // of them: may have arrived, but no answer did. A paid service may have billed them
};

struct DecidePostRequest {
	http::Origin origin;
	string path; // sent as it is
	string body;
	DecideHeaderList headers; // with the key
	string api_key;           // whose request it is; empty without one
	int max_retries = 0;
};
//! One question to a model: until it is answered, or given up. It costs money, so
//! - 429, 503, 529, 500, 502, 504 and a connection that never came about are repeated up to max_retries times;
//! - a request whose answer was lost on the way is repeated once at most;
//! - one that got no answer in time is not repeated.
//! A query that is stopped ends it at once, with error_kind "stopped": what was sent until then stays known.
DecideHttpResponse DecidePost(const DecidePostRequest &request, const DecideLine &line, const DecideTurns &turns, const DecideQueryScope &query);

struct DecideFetchRequest {
	string url;
	uint64_t range_from = 0; // > 0: the rest of the file from here
	uint64_t max_bytes = 0;
	int timeout_ms = 60000;
	string bearer_token; // for this one request; the caller decides whether the host may see it
	string function;
	//! Status and Content-Range of a 200 or 206, before its first byte. False: stop.
	std::function<bool(int status, const string &content_range)> on_headers;
	std::function<bool(const char *data, size_t size)> on_data;
};
struct DecideFetchResult : DecideHttpResponse {
	string location; // of a redirect, which is not followed: the caller decides who may be asked
};
//! One GET of a file of any size. An answer other than 200 and 206 is in the result. Throws DuckDB's own error when the query is stopped.
DecideFetchResult DecideFetch(const DecideFetchRequest &request, const DecideQueryScope &query);

} // namespace anofox
} // namespace duckdb
