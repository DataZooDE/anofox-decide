#pragma once
// A transport that answers with what a function of the test returns, so that everything above the sockets is the real thing.
#include "decide_http.hpp"
#include "decide_remote.hpp"

namespace duckdb {
namespace anofox {

struct FakeReply {
	bool transport_ok = false;
	int status = -1;
	string body;
	string transport_error;
	string retry_after;
	string error_kind; // "connection", "timeout" (to connect), "read", "tls"; else: the host was not found
};
using FakePost =
    std::function<FakeReply(const string &host, int port, bool ssl, const string &path, const DecideHeaderList &headers, const string &body, int)>;

class FakeTransport : public http::Transport {
public:
	explicit FakeTransport(FakePost post_p) : post(std::move(post_p)) {
	}
	std::unique_ptr<http::Connection> Open(const http::Origin &) override {
		return std::unique_ptr<http::Connection>(new Line(post));
	}
	string Identity(const http::Origin &) const override {
		return "fake";
	}

private:
	struct Line : http::Connection {
		FakePost post;
		explicit Line(FakePost post_p) : post(std::move(post_p)) {
		}
		http::Attempt Send(const http::Request &request, const http::HeaderList &extra, const http::Canceller &) override {
			DecideHeaderList headers(request.headers.begin(), request.headers.end());
			headers.insert(headers.end(), extra.begin(), extra.end());
			const auto reply = post(request.origin.host, request.origin.port, request.origin.Secure(), request.target, headers, request.body, 0);
			http::Attempt a;
			if (reply.transport_ok) {
				a.sent = http::Sent::YES;
				a.response.status = reply.status;
				a.response.body = reply.body;
				if (!reply.retry_after.empty()) {
					a.response.headers.emplace_back("retry-after", reply.retry_after);
				}
				return a;
			}
			const auto &kind = reply.error_kind;
			a.error = reply.transport_error;
			a.failure = kind == "connection" || kind == "timeout" ? http::Failure::CONNECT
			            : kind == "read"                          ? http::Failure::RECEIVE
			            : kind == "tls"                           ? http::Failure::TLS
			                                                      : http::Failure::RESOLVE;
			a.timed_out = kind == "timeout";
			a.sent = kind == "read" ? http::Sent::MAYBE : http::Sent::NO;
			return a;
		}
	};
	FakePost post;
};

inline vector<DecideAnswer> DecideRemoteEvaluateWithTransport(const DecideRemoteConfig &cfg, const string &state, const vector<DecideQuestion> &questions,
                                                              const FakePost &post, DecideEvalStats *stats = nullptr) {
	const DecideLine line {std::make_shared<FakeTransport>(post), std::make_shared<http::ConnectionPool>(), string()};
	const DecideTurns turns(std::make_shared<http::SharedGovernor>(http::Ceiling::SMALLEST), 1);
	return DecideRemoteEvaluateOver(cfg, state, questions, line, turns, DecideQueryScope(), stats);
}

} // namespace anofox
} // namespace duckdb
