#!/usr/bin/env python3
"""Text chat for the packed INT4 target and DFlash-2 assistant."""
import argparse
import json
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

MODEL = "muse-glimmer"
EFFORTS = ("low", "medium", "high", "xhigh")


def fail(message):
    raise ValueError(message)


class ChatFormat:
    def __init__(self, root):
        target = root / "packed-int4"
        self.tok = Tokenizer.from_file(str(target / "tokenizer.json"))
        self.bos = json.loads((target / "tokenizer_config.json").read_text())["bos_token"]
        source = (target / "chat_template.jinja").read_text()
        # Generation spans mark training labels only. Retain their whitespace rules.
        source = re.sub(r"{%- (?:end)?generation %}", "{%- set span = true %}", source)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = fail
        self.template = env.from_string(source)

    def encode(self, messages, effort, date=None):
        if effort not in EFFORTS:
            fail("unsupported reasoning_effort")
        if not isinstance(messages, list) or not messages:
            fail("expected nonempty messages")
        for message in messages:
            if (not isinstance(message, dict) or message.get("role") not in
                    ("system", "developer", "user", "assistant") or
                    not isinstance(message.get("content"), str)):
                fail("expected text messages")
        text = self.template.render(
            messages=[dict(role=m["role"], content=m["content"]) for m in messages],
            reasoning_effort=effort, add_generation_prompt=True, bos_token=self.bos,
            current_date=date or datetime.now(timezone.utc).date().isoformat())
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        text = self.tok.decode(ids, skip_special_tokens=False)
        out = {"role": "assistant", "content": ""}
        for part in text.split("<|start|>"):
            header, sep, value = part.partition("<|message|>")
            if not sep:
                continue
            body = re.split(r"<\|(?:eot|eom|end_of_text)\|>", value, maxsplit=1)[0].strip()
            recipient = header.removeprefix("assistant").strip()
            if recipient == "to=self":
                out["reasoning_content"] = body
            elif recipient in ("to=user", ""):
                out["content"] = body
        return out


class Runner:
    def __init__(self, args):
        self.args = args
        self.format = ChatFormat(args.model_dir)
        cmd = [str(args.runner.resolve()), str(args.model_dir), "--serve-stdio",
               "--gpus", str(args.gpus), "--capacity", str(args.capacity)]
        for flag in ("cvec", "cvec_scale", "cvec_layers"):
            value = getattr(args, flag)
            if value is not None:
                cmd.extend(["--" + flag.replace("_", "-"), str(value)])
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1)
        try:
            if not self.read().get("ready"):
                raise RuntimeError("runner failed to initialize")
        except BaseException:
            self.close()
            raise

    def read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("runner exited")
        return json.loads(line)

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()

    def complete(self, request):
        if not isinstance(request, dict):
            fail("expected a JSON object")
        if request.get("model", MODEL) != MODEL:
            fail("unknown model")
        if (request.get("temperature", 0) != 0 or request.get("top_p", 1) != 1 or
                request.get("stream") or request.get("n", 1) != 1 or request.get("tools")
                or request.get("stop") or request.get("response_format")):
            fail("only greedy, non-streaming, single text completions are supported")
        limit = request.get("max_completion_tokens", request.get("max_tokens", self.args.max_tokens))
        if type(limit) is not int or not 1 <= limit <= 16384:
            fail("max_tokens must be an integer in [1,16384]")
        ids = self.format.encode(request.get("messages"), request.get("reasoning_effort", self.args.reasoning_effort))
        if len(ids) + limit + 16 > self.args.capacity:
            fail("prompt and output exceed capacity minus 16 reserved tokens")
        self.proc.stdin.write(json.dumps(dict(ids=ids, max_tokens=limit)) + "\n")
        row = self.read()
        if "error" in row:
            fail(row["error"])
        output = row.pop("ids")
        message = self.format.decode(output)
        finish = "stop" if output[-1] in (200001, 200008) else "length"
        return dict(id="chatcmpl-" + uuid.uuid4().hex, object="chat.completion",
                    created=int(time.time()), model=MODEL,
                    choices=[dict(index=0, message=message, finish_reason=finish)],
                    usage=dict(prompt_tokens=len(ids), completion_tokens=len(output),
                               total_tokens=len(ids) + len(output)), timings=row)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def reply(self, status, body):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message):
        self.reply(status, {"error": {"message": message, "code": status}})

    def do_GET(self):
        if self.path == "/health":
            ok = self.server.runner.proc.poll() is None
            self.reply(200 if ok else 503, {"status": "ok" if ok else "offline"})
        elif self.path == "/v1/models":
            self.reply(200, dict(object="list", data=[
                dict(id=MODEL, object="model", created=0, owned_by="local")]))
        else:
            self.error(404, "unknown endpoint")

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.error(404, "unknown endpoint")
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 1048576:
                fail("expected 1 to 1048576 bytes")
            result = self.server.runner.complete(json.loads(self.rfile.read(size)))
        except (ValueError, RecursionError) as exc:
            return self.error(400, str(exc))
        except (RuntimeError, BrokenPipeError) as exc:
            return self.error(503, str(exc))
        self.reply(200, result)


def chat(runner, prompt):
    history = []
    while True:
        try:
            text = prompt if prompt is not None else input("> ")
        except EOFError:
            return
        history.append({"role": "user", "content": text})
        try:
            response = runner.complete({"messages": history})
        except ValueError as exc:
            history.pop()
            if prompt is not None:
                raise
            print(exc, file=sys.stderr)
            continue
        choice = response["choices"][0]
        answer = choice["message"]["content"]
        print(answer, flush=True)
        stats = response["timings"]
        print(f"{response['usage']['completion_tokens']} tokens, {stats['tok_s']:.2f} tok/s decode, "
              f"{stats['wall_s']:.3f} s total, {choice['finish_reason']}", file=sys.stderr)
        if prompt is not None:
            return
        history.append(dict(role="assistant", content=answer))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("chat", "serve"))
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--runner", type=Path, default=Path("build/glimmer_runner"))
    parser.add_argument("--gpus", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--capacity", type=int, default=12288)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-effort", choices=EFFORTS, default="low")
    parser.add_argument("--cvec", type=Path)
    parser.add_argument("--cvec-scale", type=float)
    parser.add_argument("--cvec-layers")
    parser.add_argument("--prompt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18000)
    args = parser.parse_args()
    runner = Runner(args)
    try:
        if args.command == "chat":
            chat(runner, args.prompt)
        else:
            with HTTPServer((args.host, args.port), Handler) as server:
                server.runner = runner
                print(f"Serving on {server.server_address}", file=sys.stderr, flush=True)
                server.serve_forever()
    finally:
        runner.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
