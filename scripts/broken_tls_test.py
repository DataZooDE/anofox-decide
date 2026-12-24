#!/usr/bin/env python3
"""A server that drops a TLS connection must not end DuckDB.

OpenSSL writes without MSG_NOSIGNAL, so a write to a closed connection raises SIGPIPE, which ends the DuckDB CLI
and every other program that does not ignore it. The in-process tests cannot see this (their HTTP server ignores
SIGPIPE), so this runs a real CLI against a TLS server on localhost.

Usage: python3 scripts/broken_tls_test.py <duckdb> [<extension to LOAD>]
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time


def reset(tls: ssl.SSLSocket) -> None:
    tls.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    tls.close()


def read_request(tls: ssl.SSLSocket) -> tuple[bytes, bytes]:
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = tls.recv(65536)
        if not chunk:
            return data, b""
        data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    length = 0
    for line in head.split(b"\r\n"):
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":")[1])
    while len(body) < length:
        chunk = tls.recv(65536)
        if not chunk:
            break
        body += chunk
    return head, body


class Peer:
    """A TLS server that misbehaves in one of these ways:
    awaited: reads the request, resets while the answer is awaited; early: resets right after the handshake;
    kept: answers well, keeps the connection, then resets; silent: never answers;
    redirect: redirects to a URL with a query string, then resets that request while its answer is awaited;
    untrusted: DuckDB does not trust its certificate, so no request may arrive."""

    def __init__(self, cert: str, key: str, kind: str) -> None:
        self.kind = kind
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.context.load_cert_chain(cert, key)
        self.held: list[ssl.SSLSocket] = []
        self.asked: list[bytes] = []  # "handshake" or the request line of every connection served
        self.listener = socket.create_server(("127.0.0.1", 0), backlog=128)
        self.url = f"https://localhost:{self.listener.getsockname()[1]}"
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                raw, _ = self.listener.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(raw,), daemon=True).start()

    def _serve(self, raw: socket.socket) -> None:
        try:
            if self.kind == "untrusted":
                self.asked.append(b"connection")
            tls = self.context.wrap_socket(raw, server_side=True)
            self.held.append(tls)
            if self.kind == "early":
                self.asked.append(b"handshake")
                reset(tls)
                return
            head, body = read_request(tls)
            if not head:
                return
            self.asked.append(head.split(b"\r\n")[0])
            if self.kind == "awaited":
                time.sleep(0.5)
                reset(tls)
            elif self.kind == "kept":
                asked = json.loads(body)["questions"]
                ids = list(asked) if isinstance(asked, dict) else [q["id"] for q in asked]
                answer = json.dumps({"answers": {i: {"type": "noul", "noul": 0.5} for i in ids}}).encode()
                tls.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: keep-alive\r\n"
                            b"Content-Length: %d\r\n\r\n" % len(answer) + answer)
                time.sleep(0.05)
                reset(tls)
            elif self.kind == "redirect":
                if b"?" not in head.split(b"\r\n")[0]:
                    tls.sendall(b"HTTP/1.1 302 Found\r\nLocation: " + self.url.encode() +
                                b"/signed?sig=invented\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                else:
                    time.sleep(0.5)
                    reset(tls)
            else:
                tls.recv(100)  # returns when the client gives up
        except (OSError, ValueError):
            pass

    def close(self) -> None:
        self.listener.close()
        for tls in self.held:
            tls.close()


def scoring_sql(url: str, rows: int) -> str:
    return (
        "SET anofox_decide_allow_remote = true; SET anofox_decide_timeout_ms = 2000; "
        "SET anofox_decide_max_retries = 1;\n"
        "CREATE TEMPORARY SECRET d (TYPE anofox_decide, SERVICE 'systemone', API_KEY 'invented', SCOPE 'localhost');\n"
        f"SELECT decide_register_model('m', 'systemone', MAP {{'endpoint': '{url}'}});\n"
        "SELECT count(decide_probability('row ' || i, 'A refund is requested.', model := 'm')) AS scored "
        f"FROM range({rows}) t(i);\n"
    )


def download_sql(url: str, work: str) -> str:
    return (
        f"SET anofox_decide_cache_dir = '{work}/cache'; SET anofox_decide_mirror_base_url = '{url}';\n"
        "CALL decide_download('julia-1');\n"
    )


# name, how the server misbehaves, SQL, what the output has to say
CASES = [
    ("reset while the answer is awaited", "awaited", lambda url, work: scoring_sql(url, 200), "decide_probability: "),
    ("reset right after the handshake", "early", lambda url, work: scoring_sql(url, 200), "decide_probability: "),
    ("good answers on kept connections, then resets", "kept", lambda url, work: scoring_sql(url, 500), None),
    ("a server that says nothing", "silent", lambda url, work: scoring_sql(url, 1), "did not answer within 2000 ms"),
    ("download: reset while the answer is awaited", "awaited", download_sql, "decide_download: "),
    ("download: reset right after the handshake", "early", download_sql, "decide_download: "),
    ("download: redirected to a signed URL, then reset", "redirect", download_sql, "decide_download: "),
    ("a certificate that is not trusted", "untrusted", lambda url, work: scoring_sql(url, 1), "the secure connection to localhost:"),
    # and it does not try the next source, which would hide it
    ("download: a certificate that is not trusted", "untrusted", download_sql, "the TLS certificate of localhost"),
]


def main() -> int:
    if sys.platform != "linux":
        print("broken_tls_test: skipped, runs on Linux only")
        return 0
    if len(sys.argv) < 2 or not shutil.which("openssl"):
        print("broken_tls_test: needs a duckdb path argument and the openssl program", file=sys.stderr)
        return 2
    duckdb = os.path.abspath(sys.argv[1])
    load = f"LOAD '{os.path.abspath(sys.argv[2])}';\n" if len(sys.argv) > 2 else ""
    failed = 0
    with tempfile.TemporaryDirectory() as work:
        cert, key = f"{work}/cert.pem", f"{work}/key.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj",
                        "/CN=localhost", "-addext", "subjectAltName=DNS:localhost", "-keyout", key, "-out", cert],
                       check=True, capture_output=True)
        # Only localhost may be reached: whatever else a fallback asks for goes to a closed local port.
        env = {"PATH": os.environ.get("PATH", "/usr/bin"), "HOME": work, "SSL_CERT_FILE": cert,
               "DATAZOO_DISABLE_TELEMETRY": "1", "HTTPS_PROXY": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9",
               "NO_PROXY": "localhost,127.0.0.1"}
        for name, kind, sql, expected in CASES:
            peer = Peer(cert, key, kind)
            script = load + sql(peer.url, work) + "SELECT 'still' || ' here' AS after;\n"
            case_env = {k: v for k, v in env.items() if kind != "untrusted" or k != "SSL_CERT_FILE"}
            try:
                run = subprocess.run([duckdb, "-unsigned", "-no-init"], input=script, capture_output=True, text=True,
                                     env=case_env, cwd=work, timeout=120)
                out = run.stdout + run.stderr
                if run.returncode < 0:
                    problem = f"DuckDB was killed by {signal.Signals(-run.returncode).name}"
                elif "still here" not in out:
                    problem = f"the next statement was not answered (exit {run.returncode})"
                elif not peer.asked:
                    problem = "the server was never asked"
                elif kind == "untrusted" and set(peer.asked) != {b"connection"}:
                    problem = "a request was sent to a server that is not trusted"
                elif expected and expected not in out:
                    problem = f"the error does not say {expected!r}"
                else:
                    problem = ""
            except subprocess.TimeoutExpired:
                out, problem = "", "DuckDB did not finish in 120 s"
            finally:
                peer.close()
            print(f"{'FAIL' if problem else 'ok  '} {name}{': ' + problem if problem else ''}", flush=True)
            if problem and out:
                print("     " + " ".join(out.split())[-600:])
            failed += bool(problem)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
