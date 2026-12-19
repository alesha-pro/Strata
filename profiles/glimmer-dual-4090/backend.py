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
            env={**os.environ, "GLIMMER_SLOTS": "4"},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        if self.proc.stdout.readline().strip() != "READY 4 262144":
            raise RuntimeError("startup failed")
        self.free = queue.Queue()
        for i in range(4):
            self.free.put(i)
        self.cv = threading.Condition()
        self.turns = collections.deque()
        self.live = [None] * 4
        self.waiting = 0
        self.decoding = set()
        threading.Thread(target=self.dispatch, daemon=True).start()
        threading.Thread(target=self.watch, daemon=True).start()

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
        self.call(f"OPEN {slot} {body}")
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
        finally:
            with self.cv:
                self.decoding.discard(slot)
                self.cv.notify_all()
