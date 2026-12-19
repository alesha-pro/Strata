import hmac
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

base = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(base / "engine/src/glimmer15"))
import glimmer_serve as api

key = os.environ["STRATA_API_KEY"]
if not key.strip():
    raise ValueError("Set STRATA_API_KEY")
capacity = 1000000
model = Path(os.environ["GLIMMER_MODEL_DIR"]).resolve()
args = SimpleNamespace(
    model_dir=model,
    runner=base / "build-glimmer/glimmer_runner",
    gpus=2,
    capacity=capacity,
    cvec=model / "Muse-Glimmer-1.5-30B-refusal-direction.gguf",
    cvec_scale=1.0,
    cvec_layers="1:51",
    reasoning_effort="low",
    max_tokens=4096,
)
lock = threading.Lock()
stats = {
    "model": api.MODEL,
    "capacity": capacity,
    "slot_limits": [capacity] * 4 + [262144] * 2,
    "tp": 2,
    "state": "idle",
    "completed": 0,
}


import select

from backend import Backend, encode, tool_calls


class Handler(api.Handler):
    def authorized(self):
        supplied = self.headers.get("Authorization", "").removeprefix(
            "Bearer "
        ) or self.headers.get("x-api-key", "")
        return bool(key) and hmac.compare_digest(key.encode(), supplied.encode())

    def do_GET(self):
        if self.path == "/metrics" and self.client_address[0] == "127.0.0.1":
            gpu = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=4,
            )
            return self.reply(
                200,
                dict(
                    stats,
                    slots=runner.live,
                    cache=runner.cache_metrics(),
                    waiting=runner.waiting,
                    gpu=[row.split(", ") for row in gpu.splitlines()],
                ),
            )
        if self.path != "/health" and not self.authorized():
            return self.error(401, "API key required")
        super().do_GET()

    def do_POST(self):
        if not self.authorized():
            return self.error(401, "API key required")
        if self.path not in ("/v1/chat/completions", "/v1/messages/count_tokens"):
            return self.error(404, "unknown endpoint")
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16777216:
                raise ValueError("invalid request size")
            req = json.loads(self.rfile.read(size))
            if not isinstance(req, dict):
                raise ValueError("expected object")
            effort = req.get("reasoning_effort") or "low"
            req["reasoning_effort"] = {"minimal": "low", "max": "xhigh"}.get(
                effort, effort
            )
            messages = req.get("messages", [])
            for msg in messages:
                if isinstance(msg.get("content"), list):
                    if any(part.get("type") != "text" for part in msg["content"]):
                        raise ValueError("text only")
                    msg["content"] = "".join(part["text"] for part in msg["content"])
            if self.path.endswith("count_tokens") and isinstance(
                req.get("system"), str
            ):
                messages.insert(0, {"role": "system", "content": req["system"]})
            ids, funcs = encode(runner.format, req)
            n = len(ids)
            if self.path.endswith("count_tokens"):
                return self.reply(200, {"input_tokens": n})
            if n + 16 >= capacity:
                raise ValueError("prompt exceeds context")
            limit = (
                req.pop("max_completion_tokens", None) or req.get("max_tokens") or 4096
            )
            if type(limit) != int or limit < 1:
                raise ValueError("invalid max_tokens")
            req.update(
                temperature=0, top_p=1, max_tokens=min(16384, capacity - 16 - n, limit)
            )
            stream = req.pop("stream", False)
            if (
                req.get("model", api.MODEL) != api.MODEL
                or req.get("stop")
                or req.get("response_format")
                or req.get("n", 1) != 1
            ):
                raise ValueError("unsupported Glimmer request parameters")
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError) as exc:
            return self.error(400, str(exc))
        with lock:
            runner.waiting += 1
        slot = runner.acquire(ids, req["max_tokens"])
        with lock:
            runner.waiting -= 1
            runner.live[slot] = dict(prompt=n, read=0, generated=0)
            stats.update(state="generating", prompt=n)
        try:
            self.generate(req, stream, slot, ids, funcs)
        except OSError:
            pass
        except (ValueError, RuntimeError) as exc:
            if not stream:
                self.error(400, str(exc))
        finally:
            with lock:
                runner.live[slot] = None
                if not any(runner.live):
                    stats["state"] = "idle"
            runner.release(slot)

    def generate(self, req, stream, slot, ids, funcs):
        start = time.monotonic()
        chunks = []
        sent = {}
        connected = True
        header = dict(
            id="chatcmpl-" + uuid.uuid4().hex,
            object="chat.completion.chunk",
            created=int(time.time()),
            model=api.MODEL,
        )

        def send(delta=None, finish=None, usage=None):
            nonlocal connected
            if not connected:
                return
            choices = (
                [] if usage else [dict(index=0, delta=delta, finish_reason=finish)]
            )
            event = dict(header, choices=choices)
            if usage:
                event["usage"] = usage
            try:
                self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
            except OSError:
                connected = False

        def output(ids):
            if not connected:
                return
            chunks.extend(ids)
            if (
                200007 not in ids
                and 200008 not in ids
                and 200001 not in ids
                and len(chunks) < 12
            ):
                return
            flush(False)

        history = []

        def flush(final):
            history.extend(chunks)
            chunks.clear()
            msg = runner.format.decode(history)
            for field in ("reasoning_content", "content"):
                text = msg.get(field, "")
                if not final:
                    text = text.rstrip("\ufffd")
                prefix = sent.get(field, "")
                if text.startswith(prefix) and len(text) > len(prefix):
                    if stream:
                        send({field: text[len(prefix) :]})
                    sent[field] = text

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            send({"role": "assistant"})
        first = None
        last_ping = start
        for read, tokens in runner.steps(slot, ids, req["max_tokens"]):
            if not connected or select.select([self.connection], [], [], 0)[0]:
                return
            now = time.monotonic()
            runner.live[slot]["read"] = read
            if tokens:
                if first is None:
                    first = now
                runner.live[slot]["generated"] += len(tokens)
                output(tokens)
            elif stream and now - last_ping > 5:
                self.wfile.write(b": prefill\n\n")
                last_ping = now
        flush(True)
        message = runner.format.decode(history)
        finish = "stop" if history[-1] in (200001, 200008) else "length"
        calls = (
            tool_calls(runner.format, history, funcs)
            if funcs and finish == "stop"
            else []
        )
        if calls:
            message["tool_calls"] = calls
            message["content"] = message["content"] or None
            finish = "tool_calls"
        usage = dict(
            prompt_tokens=len(ids),
            prompt_tokens_details=dict(cached_tokens=runner.live[slot]["cached"]),
            completion_tokens=len(history),
            total_tokens=len(ids) + len(history),
        )
        with lock:
            stats.update(
                completed=stats["completed"] + 1,
                tps=round((len(history) - 1) / max(now - first, 0.00001), 1),
                duration=round(now - start, 3),
                tokens=len(history),
            )
        if stream:
            if calls:
                send(dict(tool_calls=[dict(c, index=i) for i, c in enumerate(calls)]))
            send({}, finish)
            if (req.get("stream_options") or {}).get("include_usage"):
                send(usage=usage)
            if connected:
                self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.reply(
                200,
                dict(
                    header,
                    object="chat.completion",
                    choices=[dict(index=0, message=message, finish_reason=finish)],
                    usage=usage,
                ),
            )


runner = Backend(args)
with ThreadingHTTPServer(
    (os.getenv("GLIMMER_HOST", "127.0.0.1"), 8000), Handler
) as server:
    server.runner = runner
    server.serve_forever()
