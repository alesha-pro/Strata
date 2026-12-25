"""Loopback HTTP token stream for the Hy4 --serve protocol.

POST /tokens with {"ids": [...], "max_tokens": 32}. The result is NDJSON.
Keep slots=1 for the normal GEN protocol including pinned session switching.
"""
import argparse
import itertools
import os
import json
import queue
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Engine:
    def __init__(self, process, slots):
        self.process = process
        self.slots = slots
        self.lock = threading.Lock()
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

    def submit(self, body):
        ids = body["ids"]
        count = body["max_tokens"]
        if not isinstance(ids, list) or not ids or any(type(t) is not int or not 0 <= t < 2**31 for t in ids):
            raise ValueError("invalid input IDs")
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
            bool(body.get("keep_turn", True)), draft, ",".join(map(str, ids)))
        with self.lock:
            if self.closed or len(self.waiting) >= self.slots:
                return None
            key = str(next(self.serial)) if self.slots > 1 else "0"
            incoming = queue.SimpleQueue()
            self.waiting[key] = incoming
            if key != "0":
                line = f"SLOT {key} {line}"
            self.process.stdin.write(line)
            self.process.stdin.flush()
            return incoming


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/tokens":
            return self.send_error(404)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 12 * 1024 * 1024:
                return self.send_error(413)
            q = self.server.engine.submit(json.loads(self.rfile.read(size)))
        except (ValueError, TypeError, KeyError):
            return self.send_error(400)
        if q is None:
            return self.send_error(503)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        while True:
            data = q.get()
            self.wfile.write(json.dumps({"event": data}).encode() + b"\n")
            self.wfile.flush()
            if data.startswith(("DONE ", "ERR ")):
                break


class Server(ThreadingHTTPServer):
    request_queue_size = 32

    def __init__(self, process, slots=1, port=0):
        super().__init__(("127.0.0.1", port), Handler)
        self.engine = Engine(process, slots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--slots", type=int, choices=range(1, 17), default=1)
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
