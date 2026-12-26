"""Loopback HTTP token stream for the Hy4 --serve protocol.

POST /tokens with {"ids": [...], "max_tokens": 32}. The result is NDJSON.
Use Accept: text/event-stream for SSE with the same JSON events.
Keep slots=1 for the normal GEN protocol including pinned session switching.
"""
import argparse
from collections import deque
import itertools
import os
import json
import queue
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def parse_request(raw, prefixes=None):
    # Compact ID arrays already have exactly the engine's wire format.
    # Validate the grammar before passing through any bytes. Ten-digit
    # IDs and noncompact JSON go through the full range-checked decoder.
    prefix = b'{"ids":['
    if raw.startswith(prefix):
        end = raw.find(b"]", len(prefix))
        if end > len(prefix):
            ids = raw[len(prefix):end]
            # Reuse validation only through an exact byte and token boundary.
            # The model still receives every ID and compares the KV prefix.
            checked = max((len(p) for p in tuple(prefixes or ())
                           if ids.startswith(p) and (len(ids) == len(p) or ids[len(p):len(p)+1] == b",")), default=0)
            rest = ids[checked:] if checked else b"," + ids
            if (not rest.endswith(b",") and not rest.translate(None, b"0123456789,")
                    and not re.search(rb",(?:,|0[0-9]|[0-9]{10})", rest)):
                body = json.loads(prefix + raw[end:])
                # Duplicate keys retain the ordinary JSON decoder's behavior.
                if body.get("ids") == [] and b'"ids"' not in raw[end:] and b"\\" not in raw[end:]:
                    if (prefixes is not None and checked < len(ids) and 65536 <= len(ids) <= 2**21 and
                            body.get("cache_prompt", True) and body.get("keep_turn", True)):
                        prefixes.append(ids)
                    return body, ids.decode("ascii")
    return json.loads(raw), None


class Engine:
    def __init__(self, process, slots):
        self.process = process
        self.slots = slots
        self.lock = threading.Lock()
        self.input_lock = threading.Lock()
        self.waiting = {}
        self.serial = itertools.count(1)
        self.closed = False
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        try:
            for line in self.process.stdout:
                data = line.strip()
                if not data or data.startswith("INFO "):
                    continue
                if self.slots > 1:
                    if not data.startswith("SLOT "):
                        continue
                    _, key, data = data.split(" ", 2)
                else:
                    key = "0"
                with self.lock:
                    if key in self.waiting:
                        self.waiting[key].put(data)
                        if data.startswith(("ERR ", "DONE ")):
                            del self.waiting[key]
        finally:
            with self.lock:
                self.closed = True
                for incoming in self.waiting.values():
                    incoming.put("ERR worker closed")
                self.waiting.clear()

    def submit(self, body, compact=None):
        ids = body["ids"]
        count = body["max_tokens"]
        if compact is None:
            if not isinstance(ids, list) or not ids or any(type(t) is not int or not 0 <= t < 2**31 for t in ids):
                raise ValueError("invalid input IDs")
            compact = ",".join(map(str, ids))
        if type(count) is not int or not 0 < count <= 1048576:
            raise ValueError("invalid max_tokens")
        draft = ""
        if "dfly_max" in body:
            k = body["dfly_max"]
            if type(k) is not int or not 1 <= k <= 7:
                raise ValueError("invalid dfly_max")
            draft += f" dfly_max={k}"
        if "dfly_window" in body:
            window = body["dfly_window"]
            if window not in ("fixed", "confidence"):
                raise ValueError("invalid dfly_window")
            draft += f" dfly_window={window}"
        line = "GEN %d temperature=0 ignore_eos=%d cache_prompt=%d ckpt=%d%s %s\n" % (
            count, bool(body.get("ignore_eos")), bool(body.get("cache_prompt", True)),
            bool(body.get("keep_turn", True)), draft, compact)
        with self.lock:
            if self.closed or len(self.waiting) >= self.slots:
                return None
            key = str(next(self.serial)) if self.slots > 1 else "0"
            incoming = queue.SimpleQueue()
            self.waiting[key] = incoming
            if key != "0":
                line = f"SLOT {key} {line}"
        # A long stdin write must not prevent the reader from draining
        # other requests. Socket writes run on their own handler threads.
        try:
            with self.input_lock:
                self.process.stdin.write(line)
                self.process.stdin.flush()
        except (OSError, ValueError):
            with self.lock:
                self.closed = True
                for waiter in self.waiting.values():
                    waiter.put("ERR worker closed")
                self.waiting.clear()
        return incoming


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.accepted = self.server.accepted.pop(self.request)
        super().setup()

    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/tokens":
            return self.send_error(404)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 12 * 1024 * 1024:
                return self.send_error(413)
            raw = self.rfile.read(size)
            read = time.monotonic_ns()
            body, compact = parse_request(raw, self.server.prefixes)
            parsed = time.monotonic_ns()
            q = self.server.engine.submit(body, compact)
            submitted = time.monotonic_ns()
        except (ValueError, TypeError, KeyError):
            return self.send_error(400)
        if q is None:
            return self.send_error(503)
        sse = self.headers.get("Accept") == "text/event-stream"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if sse else "application/x-ndjson")
        self.end_headers()
        trace = os.getenv("STRATA_HY41_TTFT") == "1"
        while True:
            data = q.get()
            first = trace and data.startswith("T ")
            if first:
                ready = time.monotonic_ns()
            # StreamRequestHandler uses unbuffered sendall. This handler
            # owns the socket, so a slow client cannot block Engine.read.
            payload = json.dumps({"event": data}).encode()
            self.wfile.write(b"data: " + payload + b"\n\n" if sse else payload + b"\n")
            if first:
                sent = time.monotonic_ns()
                print(f"HY41_HTTP read_ms={(read-self.accepted)/1e6:.3f} "
                      f"parse_ms={(parsed-read)/1e6:.3f} tokenize_ms=0 "
                      f"submit_ms={(submitted-parsed)/1e6:.3f} wait_ms={(ready-submitted)/1e6:.3f} "
                      f"{'sse' if sse else 'ndjson'}_write_ms={(sent-ready)/1e6:.3f} accept_to_token_ms={(sent-self.accepted)/1e6:.3f}",
                      file=sys.stderr, flush=True)
                trace = False
            if data.startswith(("DONE ", "ERR ")):
                break


class Server(ThreadingHTTPServer):
    request_queue_size = 64

    def get_request(self):
        sock, addr = super().get_request()
        self.accepted[sock] = time.monotonic_ns()
        return sock, addr

    def __init__(self, process, slots=1, port=0):
        super().__init__(("127.0.0.1", port), Handler)
        self.accepted = {}
        self.prefixes = deque(maxlen=4)
        self.engine = Engine(process, slots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--slots", type=int, choices=range(1, 33), default=1)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd or "--serve" not in cmd:
        parser.error("expected an engine command including --serve after --")
    env = dict(os.environ)
    env["STRATA_HY41_BATCH_SLOTS"] = str(args.slots if args.slots > 1 else 0)
    with subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        for line in p.stdout:
            if line.startswith("READY "):
                break
        else:
            raise RuntimeError("worker closed before READY")
        try:
            with Server(p, args.slots, args.port) as server:
                print(f"http://127.0.0.1:{server.server_port}/tokens", flush=True)
                server.serve_forever()
        finally:
            if p.poll() is None:
                p.stdin.write("QUIT\n")
                p.stdin.flush()


if __name__ == "__main__":
    main()
