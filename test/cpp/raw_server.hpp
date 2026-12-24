#pragma once
// A server on loopback that hands each request to the test as it came and answers with the bytes the test gives. POSIX sockets.
#include "catch.hpp"
#include "duckdb.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <netinet/in.h>
#include <sstream>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

namespace decide_wire {
using namespace duckdb; // NOLINT

const char *const kGood = R"({"answers":{"q":{"type":"noul","noul":0.75}}})";

inline string Http(int status, const string &headers, const string &body) {
	return "HTTP/1.1 " + std::to_string(status) + " Text\r\n" + headers + "Content-Length: " + std::to_string(body.size()) +
	       "\r\nConnection: close\r\n\r\n" + body;
}

//! Answers request number n (from 0) with the bytes of `answer(n, request)`, one connection after the other. Closes it then, unless the
//! answer says "Connection: keep-alive".
class RawServer {
public:
	using Answer = std::function<string(int, const string &)>;
	explicit RawServer(Answer answer_p) : answer(std::move(answer_p)) {
		listener = ::socket(AF_INET, SOCK_STREAM, 0);
		sockaddr_in at = {};
		at.sin_family = AF_INET;
		at.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		socklen_t length = sizeof(at);
		REQUIRE(::bind(listener, reinterpret_cast<sockaddr *>(&at), length) == 0);
		REQUIRE(::listen(listener, 16) == 0);
		::getsockname(listener, reinterpret_cast<sockaddr *>(&at), &length);
		port = ntohs(at.sin_port);
		thread = std::thread([this] { Serve(); });
	}
	~RawServer() {
		over = true;
		{
			std::lock_guard<std::mutex> guard(lock);
			if (current >= 0) {
				::shutdown(current, SHUT_RDWR); // a connection that the client keeps
			}
		}
		int waker = ::socket(AF_INET, SOCK_STREAM, 0); // accept() does not return on its own everywhere
		sockaddr_in at = {};
		at.sin_family = AF_INET;
		at.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		at.sin_port = htons(static_cast<uint16_t>(port));
		(void)!::connect(waker, reinterpret_cast<sockaddr *>(&at), sizeof(at));
		thread.join();
		::close(waker);
		::close(listener);
	}
	string Base() const {
		return "http://127.0.0.1:" + std::to_string(port);
	}
	vector<string> Requests() {
		std::lock_guard<std::mutex> guard(lock);
		return requests;
	}
	int port = 0;

private:
	void Serve() {
		while (true) {
			int s = ::accept(listener, nullptr, nullptr);
			if (over || s < 0) {
				::close(s);
				return;
			}
			{
				std::lock_guard<std::mutex> guard(lock);
				current = s;
			}
			for (bool more = true; more && !over;) {
				const auto request = Read(s);
				if (request.empty()) {
					break;
				}
				int n;
				{
					std::lock_guard<std::mutex> guard(lock);
					n = static_cast<int>(requests.size());
					requests.push_back(request);
				}
				const auto bytes = answer(n, request);
				more = bytes.find("Connection: keep-alive\r\n") != string::npos;
				size_t sent = 0;
				while (sent < bytes.size()) {
					const auto k = ::send(s, bytes.data() + sent, bytes.size() - sent, MSG_NOSIGNAL);
					if (k <= 0) {
						break;
					}
					sent += static_cast<size_t>(k);
				}
				if (!more) {
					::shutdown(s, SHUT_WR);
					char rest[256];
					while (::recv(s, rest, sizeof(rest), 0) > 0) {
					}
				}
			}
			std::lock_guard<std::mutex> guard(lock);
			current = -1;
			::close(s);
		}
	}
	static string Read(int s) {
		string data;
		char block[4096];
		size_t need = string::npos;
		while (need == string::npos || data.size() < need) {
			const auto n = ::recv(s, block, sizeof(block), 0);
			if (n <= 0) {
				return data;
			}
			data.append(block, static_cast<size_t>(n));
			const auto end = data.find("\r\n\r\n");
			if (end != string::npos && need == string::npos) {
				const auto at = StringUtil::Lower(data.substr(0, end)).find("content-length:");
				need = end + 4 + (at == string::npos ? 0 : std::strtoul(data.c_str() + at + 15, nullptr, 10));
			}
		}
		return data;
	}
	Answer answer;
	int listener;
	int current = -1;
	std::thread thread;
	std::atomic<bool> over {false};
	std::mutex lock;
	vector<string> requests;
};

//! The values of a header, in the order they came.
inline vector<string> HeaderValues(const string &request, const string &name) {
	vector<string> out;
	std::istringstream in(request.substr(0, request.find("\r\n\r\n")));
	string line;
	while (std::getline(in, line)) {
		const auto colon = line.find(':');
		if (colon != string::npos && StringUtil::Lower(line.substr(0, colon)) == name) {
			auto value = line.substr(colon + 1);
			StringUtil::Trim(value);
			out.push_back(value);
		}
	}
	return out;
}
inline string FirstLine(const string &request) {
	return request.substr(0, request.find("\r\n"));
}

//! Sets environment variables and restores them.
class Environment {
public:
	explicit Environment(const vector<std::pair<string, string>> &wanted) {
		// whatever the machine has must not decide
		for (auto name : {"HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy"}) {
			const char *now = std::getenv(name);
			saved.push_back({name, {now != nullptr, now ? now : ""}});
			::unsetenv(name);
		}
		for (auto &w : wanted) {
			::setenv(w.first.c_str(), w.second.c_str(), 1);
		}
	}
	~Environment() {
		for (auto &s : saved) {
			if (s.second.first) {
				::setenv(s.first.c_str(), s.second.second.c_str(), 1);
			} else {
				::unsetenv(s.first.c_str());
			}
		}
	}

private:
	vector<std::pair<string, std::pair<bool, string>>> saved;
};

} // namespace decide_wire
