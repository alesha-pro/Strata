#!/usr/bin/env python3
"""Text chat for the packed INT4 target and DFlash-2 assistant."""
import argparse
import base64
import json
import re
import subprocess
import sys
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from glimmer_protocol import Channels, Policy, fail, history

MODEL = "muse-glimmer"
EFFORTS = ("low", "medium", "high", "xhigh")
H_TEXT = 6656  # must match H in runner/glimmer_runner.cu
IMAGE_TOKEN_ID, IMAGE_START_TOKEN, IMAGE_END_TOKEN = 200092, 200080, 200081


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

    def encode(self, messages, effort, date=None, policy=None):
        if effort not in EFFORTS:
            fail("unsupported reasoning_effort")
        policy = policy or Policy({})
        messages = history(messages)
        # The native template has no tool_choice or thinking switch.
        # Restrict available schemas and prime the corresponding recipient.
        if policy.required:
            messages.append(dict(role="developer", content=(
                "You must call the appropriate provided function(s) now. "
                "Use a separate message for each call. Do not answer directly.")))
        if policy.tools and not policy.parallel:
            messages.append(dict(role="developer", content="Use at most one function call in this turn."))
        text = self.template.render(
            messages=messages, tools=policy.tools,
            reasoning_effort=effort, add_generation_prompt=True, bos_token=self.bos,
            current_date=date or datetime.now(timezone.utc).date().isoformat())
        return self.tok.encode(text + policy.prefix, add_special_tokens=False).ids

    def decode(self, ids, policy=None):
        channels = Channels(policy or Policy({}), lambda delta: None)
        channels.feed(self.tok.decode(ids, skip_special_tokens=False))
        return channels.finish()[0]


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

    def _vision_embed(self, image_bytes):
        # vision_bridge.py: a separate process (needs torch/torchvision, which
        # this venv deliberately doesn't have) that runs the real Muse-Glimmer
        # vision tower on CPU and hands back projected per-patch embeddings.
        req = urllib.request.Request(
            self.args.vision_bridge_url + "/embed", data=image_bytes,
            headers={"Content-Type": "application/octet-stream"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                payload = json.loads(resp.read())
        except Exception as exc:
            fail(f"vision bridge unreachable or failed: {exc}")
        if "error" in payload:
            fail(f"vision bridge error: {payload['error']}")
        if payload.get("hidden") != H_TEXT:
            fail("vision bridge hidden size mismatch")
        return base64.b64decode(payload["embeds_b64"]), payload["count"]

    @staticmethod
    def _decode_image_url(url):
        if not isinstance(url, str) or not url.startswith("data:"):
            fail("only base64 data: image URLs are supported")
        header, _, data = url.partition(",")
        if ";base64" not in header:
            fail("only base64 data: image URLs are supported")
        try:
            return base64.b64decode(data)
        except Exception:
            fail("invalid base64 image data")

    def _collect_images(self, messages):
        # chat_template.jinja's render_content() already understands a list
        # `content` of text/image/video parts natively: it emits exactly one
        # literal `<|patch|>` marker per image (bypassing its own "<|"
        # escaping, which exists specifically so free text in a message can't
        # forge special tokens). We leave messages untouched - the template
        # renders the placeholders - and separately compute each image's real
        # embeddings and true patch count here, in the same left-to-right
        # order the template will emit their single-token markers in. Those
        # single markers get expanded into the full
        # <|image_start|>...N patches...<|image_end|> sequence afterward, by
        # walking the already-tokenized ids (see _expand_image_tokens).
        if not isinstance(messages, list) or not messages:
            fail("expected nonempty messages")
        images = []
        for m in messages:
            content = m.get("content") if isinstance(m, dict) else None
            if not isinstance(content, list):
                continue
            for part in content:
                ptype = part.get("type") if isinstance(part, dict) else None
                if ptype in ("image", "input_image", "image_url"):
                    url = part.get("image_url")
                    url = url.get("url") if isinstance(url, dict) else part.get("image")
                    image_bytes = self._decode_image_url(url)
                    images.append(self._vision_embed(image_bytes))
                elif ptype in ("video", "input_video", "video_url"):
                    fail("video content is not supported")
        return images

    def _expand_image_tokens(self, ids, images):
        if not images:
            return ids, b""
        out, embeds, it = [], bytearray(), iter(images)
        for tok in ids:
            if tok != IMAGE_TOKEN_ID:
                out.append(tok)
                continue
            try:
                chunk, count = next(it)
            except StopIteration:
                fail("fewer images than image placeholders in the rendered prompt")
            out.append(IMAGE_START_TOKEN)
            out.extend([IMAGE_TOKEN_ID] * count)
            out.append(IMAGE_END_TOKEN)
            embeds += chunk
        if next(it, None) is not None:
            fail("more images than image placeholders in the rendered prompt")
        return out, bytes(embeds)

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()

    def complete(self, request, send=None):
        if not isinstance(request, dict):
            fail("expected a JSON object")
        if request.get("model", MODEL) != MODEL:
            fail("unknown model")
        if request.get("n", 1) != 1 or request.get("response_format"):
            fail("expected one completion without response_format")
        stream = request.get("stream", False)
        opts = request.get("stream_options")
        if opts is None:
            opts = {}
        if type(stream) is not bool or not isinstance(opts, dict):
            fail("invalid stream options")
        if type(opts.get("include_usage", False)) is not bool:
            fail("include_usage must be boolean")
        if stream and send is None:
            fail("stream requires an event sink")
        limit = request.get("max_completion_tokens", request.get("max_tokens", self.args.max_tokens))
        if type(limit) is not int or not 1 <= limit <= 16384:
            fail("max_tokens must be an integer in [1,16384]")
        policy = Policy(request)
        effort = request.get("reasoning_effort", self.args.reasoning_effort)
        messages = request.get("messages")
        images = self._collect_images(messages)
        ids = self.format.encode(messages, effort, policy=policy)
        ids, image_embeds = self._expand_image_tokens(ids, images)
        if len(ids) + limit + 16 > self.args.capacity:
            fail("prompt and output exceed capacity minus 16 reserved tokens")
        params = {k: request[k] for k in ("temperature", "top_k", "top_p", "min_p", "seed")
                  if request.get(k) is not None}
        if "seed" in params and (type(params["seed"]) is not int or
                                 not -(2**63) <= params["seed"] < 2**64):
            fail("seed must be a 64-bit integer")
        feedback = bool(policy.stops)
        # The engine's prefix-cache reuse matches by raw token ID, and every
        # image patch has the same ID (IMAGE_TOKEN_ID) regardless of which
        # image it came from - it has no way to tell two different images'
        # patch runs apart, so a cached span from a prior image could get
        # reused for this request's (different) one. Images always start
        # from a clean prefill to rule that out.
        reuse = False if image_embeds else request.get("prefix_cache", True)
        params.update(ids=ids, max_tokens=limit, stream=stream or feedback,
                      feedback=feedback, reuse=reuse)
        if image_embeds:
            params["image_embeds"] = base64.b64encode(image_embeds).decode("ascii")
        meta = dict(id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()), model=MODEL)

        def chunk(delta, finish=None):
            if stream:
                send(dict(**meta, object="chat.completion.chunk",
                          choices=[dict(index=0, delta=delta, finish_reason=finish)]))

        channels = Channels(policy, chunk)
        decoder = DecodeStream(skip_special_tokens=False)
        self.proc.stdin.write(json.dumps(params, allow_nan=False) + "\n")
        row = self.read()
        if "error" in row:
            fail(row["error"])
        # Always drain the current response on disconnect or malformed output.
        # A subsequent client must never consume the previous turn's IDs.
        try:
            chunk({"role": "assistant"})
            while "delta" in row:
                text = "".join(decoder.step(self.format.tok, i) or "" for i in row["delta"])
                channels.feed(text)
                if feedback:
                    self.proc.stdin.write("stop\n" if channels.stopped else "next\n")
                row = self.read()
        finally:
            while "delta" in row and self.proc.poll() is None:
                if feedback:
                    self.proc.stdin.write("stop\n")
                row = self.read()
        output = row.pop("ids")
        if not params["stream"]:
            channels.feed(self.format.tok.decode(output, skip_special_tokens=False))
        message, finish = channels.finish()
        usage = dict(prompt_tokens=len(ids), completion_tokens=len(output),
                     total_tokens=len(ids) + len(output),
                     prompt_tokens_details=dict(cached_tokens=row["cached_tokens"]))
        row["prefill_ms"] = row["pp_s"] * 1000
        if stream:
            chunk({}, finish)
            if opts.get("include_usage"):
                send(dict(**meta, object="chat.completion.chunk", choices=[], usage=usage, timings=row))
            return
        return dict(**meta, object="chat.completion",
                    choices=[dict(index=0, message=message, finish_reason=finish)],
                    usage=usage, timings=row)


class Handler(BaseHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            # A client can leave while queued behind another completion.
            self.close_connection = True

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
        started = False

        def event(value):
            nonlocal started
            if not started:
                started = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            data = json.dumps(value) if value is not None else "[DONE]"
            self.wfile.write(("data: " + data + "\n\n").encode())
            self.wfile.flush()

        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 33554432:
                fail("expected 1 to 33554432 bytes")
            result = self.server.runner.complete(json.loads(self.rfile.read(size)), event)
            if started:
                return event(None)
        except (ValueError, RecursionError) as exc:
            if started:
                event(dict(error=dict(message=str(exc), code=400)))
                return event(None)
            return self.error(400, str(exc))
        except (RuntimeError, OSError) as exc:
            if started:
                return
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
    parser.add_argument("--capacity", "--max-context", type=int, default=12288)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-effort", choices=EFFORTS, default="low")
    parser.add_argument("--vision-bridge-url", default="http://127.0.0.1:18001")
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
