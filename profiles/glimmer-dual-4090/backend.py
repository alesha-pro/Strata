import collections
import datetime
import html
import json
import os
import queue
import re
import subprocess
import threading
import uuid

import glimmer_serve as api


def encode(fmt, req):
    messages = req["messages"]
    tools = req.get("tools") or []
    choice = req.get("tool_choice", "auto")
    if not isinstance(tools, list) or not messages:
        raise ValueError("invalid tools or messages")
    funcs = {t["function"]["name"]: t["function"] for t in tools}
    if choice == "none":
        tools = []
        funcs = {}
    elif isinstance(choice, dict):
        name = choice["function"]["name"]
        if name not in funcs:
            raise ValueError("unknown tool_choice")
        tools = [t for t in tools if t["function"]["name"] == name]
        funcs = {name: funcs[name]}
        messages = [
            *messages,
            dict(role="developer", content="Use the function " + name + " now."),
        ]
    elif choice == "required":
        if not tools:
            raise ValueError("missing tools")
        messages = [
            *messages,
            dict(role="developer", content="Call one of the available functions now."),
        ]
    for m in messages:
        if m["role"] not in ("user", "assistant", "developer", "system", "tool"):
            raise ValueError("unsupported role")
        for call in m.get("tool_calls") or []:
            fn = call["function"]
            if isinstance(fn["arguments"], str):
                fn["arguments"] = json.loads(fn["arguments"])
            if not isinstance(fn["arguments"], dict):
                raise ValueError("expected object arguments")
        if m.get("content") is None:
            m["content"] = ""
        if not isinstance(m["content"], str):
            raise ValueError("text only")
    text = fmt.template.render(
        messages=messages,
        tools=tools or None,
        reasoning_effort=req["reasoning_effort"],
        bos_token=fmt.bos,
        add_generation_prompt=True,
        current_date=datetime.date.today().isoformat(),
    )
    return fmt.tok.encode(text, add_special_tokens=False).ids, funcs


def tool_calls(fmt, output, funcs):
    text = fmt.tok.decode(output, skip_special_tokens=False)
    calls = []
    for part in text.split("<|start|>"):
        head, sep, body = part.partition("<|message|>")
        name = head.removeprefix("assistant").strip().removeprefix("to=")
        if not sep or name in ("self", "user", "commentary", ""):
            continue
        if name not in funcs:
            raise ValueError("unknown function recipient")
        schema = funcs[name].get("parameters") or {}
        for fn, payload in re.findall(
            r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>', body, re.S
        ):
            if html.unescape(fn) != name:
                raise ValueError("mismatched function name")
            args = {}
            for key, value in re.findall(
                r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>',
                payload,
                re.S,
            ):
                key = html.unescape(key)
                kind = schema.get("properties", {}).get(key, {}).get("type", "string")
                if key in args:
                    raise ValueError("duplicate argument")
                if kind in ("integer", "number", "object", "array", "boolean", "null"):
                    value = json.loads(value)
                args[key] = value
            if not set(schema.get("required", [])) <= args.keys():
                raise ValueError("missing required arguments")
            calls.append(
                dict(
                    id="call_" + uuid.uuid4().hex,
                    type="function",
                    function=dict(
                        name=name, arguments=json.dumps(args, ensure_ascii=False)
                    ),
                )
            )
    return calls


class Backend:
    def __init__(self, args):
        self.format = api.ChatFormat(args.model_dir)
        self.proc = subprocess.Popen(
            [
                str(args.runner),
                str(args.model_dir),
                "--serve-stdio",
                "--gpus",
                "2",
                "--capacity",
                str(args.capacity),
                "--cvec",
                str(args.cvec),
                "--cvec-scale",
                "1.0",
                "--cvec-layers",
                "1:51",
            ],
            env={**os.environ, "GLIMMER_SLOTS": "6"},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        if self.proc.stdout.readline().strip() != "READY 6 1000000":
            raise RuntimeError("startup failed")
        self.free = set(range(6))
        self.prefixes = [[] for _ in range(6)]
        self.recent = [0] * 6
        self.clock = self.requests = self.hits = self.evictions = 0
        self.reused_tokens = self.prompt_tokens = self.last_cached = (
            self.last_prompt
        ) = 0
        self.cv = threading.Condition()
        self.turns = collections.deque()
        self.live = [None] * 6
        self.waiting = 0
        self.ram = dict(
            used=0,
            limit=128 << 30,
            entries=0,
            hits=0,
            spills=0,
            dropped=0,
            skipped=0,
            transfer_ms=0,
        )
        self.last_source = "—"
        self.decoding = set()
        threading.Thread(target=self.dispatch, daemon=True).start()
        threading.Thread(target=self.watch, daemon=True).start()

    def acquire(self, ids, output_limit):
        with self.cv:
            small = len(ids) + output_limit + 16 <= 262144
            allowed = range(6 if small else 4)
            self.cv.wait_for(lambda: any(i in self.free for i in allowed))

            def score(i):
                prefix = self.prefixes[i]
                matched = (
                    len(prefix)
                    if prefix
                    and len(ids) >= len(prefix) + 33
                    and ids[: len(prefix)] == prefix
                    else 0
                )
                return (matched, not prefix, -self.recent[i], i >= 4, -i)

            i = max(self.free.intersection(allowed), key=score)
            if self.prefixes[i] and not score(i)[0]:
                self.evictions += 1
            self.free.remove(i)
            self.prefixes[i] = []
            return i

    def release(self, i):
        with self.cv:
            self.clock += 1
            self.recent[i] = self.clock
            self.free.add(i)
            self.cv.notify_all()

    def cache_metrics(self):
        with self.cv:
            return dict(
                reused_tokens=self.reused_tokens,
                prompt_tokens=self.prompt_tokens,
                ram=self.ram.copy(),
                last_source=self.last_source,
                requests=self.requests,
                hits=self.hits,
                evictions=self.evictions,
                last_cached=self.last_cached,
                last_prompt=self.last_prompt,
                retained=[len(p) for p in self.prefixes],
            )

    def watch(self):
        self.proc.wait()
        os._exit(1)

    def dispatch(self):
        # Exactly one owner of the stdio stream. Wait only for other lanes
        # already decoding, never for a prefill or an idle client.
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.turns)
                if self.turns[0][1] is not None and len(self.turns) < len(
                    self.decoding
                ):
                    self.cv.wait_for(
                        lambda: len(self.turns) >= len(self.decoding), timeout=0.001
                    )
                group = [self.turns.popleft()]
                if group[0][1] is not None:
                    while (
                        self.turns and self.turns[0][1] is not None and len(group) < 4
                    ):
                        group.append(self.turns.popleft())
                    if len(group) == 3:
                        self.turns.appendleft(group.pop())
            try:
                cmd = group[0][0]
                if len(group) > 1:
                    group.sort(key=lambda x: x[1])
                    mask = sum(1 << t[1] for t in group)
                    cmd = f"BATCH {group[0][1]} {mask}"
                self.proc.stdin.write(cmd + "\n")
                self.proc.stdin.flush()
                for _, _, reply in group:
                    line = self.proc.stdout.readline().split()
                    if not line or line[0] not in ("OK", "STEP"):
                        raise RuntimeError("engine rejected slot command")
                    reply.put(line)
            except Exception as e:
                for _, _, reply in group:
                    reply.put(e)
                if self.proc.poll() is not None:
                    return

    def call(self, cmd, lane=None):
        reply = queue.SimpleQueue()
        with self.cv:
            self.turns.append((cmd, lane, reply))
            self.cv.notify_all()
        result = reply.get()
        if isinstance(result, Exception):
            raise result
        return result

    def steps(self, slot, ids, limit):
        body = json.dumps(dict(ids=ids, max_tokens=limit), separators=(",", ":"))
        _, reused, cut, restored, *counts = self.call(f"OPEN {slot} {body}")
        with self.cv:
            self.ram = dict(
                zip(
                    (
                        "used",
                        "limit",
                        "entries",
                        "hits",
                        "spills",
                        "dropped",
                        "skipped",
                        "transfer_ms",
                    ),
                    map(int, counts),
                    strict=True,
                )
            )
        source = "RAM" if int(restored) else ("VRAM" if int(reused) else "cold")
        reused, cut = int(reused), int(cut)
        if not 0 <= reused <= cut < len(ids):
            raise RuntimeError("inconsistent prefix cache counters")
        self.live[slot].update(cached=reused, read=reused, source=source)
        lane = None
        try:
            while True:
                _, read, done, *tokens = self.call(f"STEP {slot}", lane)
                if tokens and lane is None and done != "1":
                    with self.cv:
                        self.decoding.add(slot)
                    lane = slot
                yield int(read), list(map(int, tokens))
                if done == "1":
                    break
            with self.cv:
                self.prefixes[slot] = ids[:cut]
                self.last_source = source
                self.last_cached = reused
                self.last_prompt = len(ids)
                self.prompt_tokens += len(ids)
                self.reused_tokens += reused
                self.hits += int(reused > 0)
                self.requests += 1
        finally:
            with self.cv:
                self.decoding.discard(slot)
                self.cv.notify_all()
