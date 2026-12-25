"""Mistral's text spelling, as the Tekken v13+ chat models write it (Mistral 5 Nano / NemoChonk-Nano, Mistral Small 3.x, Devstral), read for
serve's OutputParser.

The model thinks between `[THINK]` and `[/THINK]` and calls a tool as

    [TOOL_CALLS]NAME[ARGS]{"argument": "value"}

The markers are special tokens (in the Tekken tokenizer directory serve loads, `[THINK]` / `[/THINK]` are spelled `<think>` / `</think>`, so the base
parser reads the reasoning itself).  A call has no closing marker: it ends where its JSON arguments do, at the next `[TOOL_CALLS]`, or at the end of
the reply.  `MistralDialect.feed()` reads the calls as the text arrives (a marker split across two deltas is held back until it is whole) and hands
each one over as soon as its arguments are complete (`serve/frontend.py`: MistralOutputParser); the reasoning and the answer's text pass through
unchanged, and nothing else changes: the three HTTP frontends (OpenAI tool_calls, Anthropic tool_use, Responses function_call) see the calls as they
do for any model.  The model's own template renders the history in this spelling (the prompt side is not touched: the `chat_template.jinja` of its
tokenizer directory).

Also read: `NAME[CALL_ID]id[ARGS]{...}` (the v11 spelling, which a model may still write) and the pre-v11 `[TOOL_CALLS][{"name": ..., "arguments": {...}}]`.
A `[TOOL_CALLS]` written while the reasoning is still open ends the reasoning, as vLLM's Mistral parser reads it.  A call of a tool the request did
not declare, and one whose arguments do not read, go out as the text the model wrote.

Thinking: the model opens its thinking itself (the prompt ends at `[/INST]`, with no opener), so the parser's start follows the request.  With thinking
on it starts in the reasoning and the model's own `<think>` is dropped; with thinking off it starts in the answer, and a `<think>` the model writes
anyway starts the reasoning there.  A reply that begins with anything else is the answer.  The template has three levels (`EFFORT`): low, high and
max; a request that names none gets the model's default, high (`DEFAULT_EFFORT`, tekken.json's model_settings_builder).
"""
from __future__ import annotations

import json
import re

CALL, ARGS, CALL_ID = "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"

#: the template's levels ([MODEL_SETTINGS]) and the request words that name them.  The model has no setting that turns its thinking off, so the
#: words for "no thinking" (none, off, minimal) are its shortest level; medium and high are its high, xhigh and max its max (as for Hy4-Flash).
EFFORT = {"none": "low", "off": "low", "minimal": "low", "disabled": "low", "false": "low",
          "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max", "maximum": "max"}
DEFAULT_EFFORT = "high"

_WS = " \t\r\n"
_MARKS = (CALL, ARGS, CALL_ID, THINK_OPEN, THINK_CLOSE)
_MAX_MARK = max(len(m) for m in _MARKS)
#: what each state looks for (anything else is text)
_TAGS = {"text": (CALL, THINK_CLOSE), "name": (ARGS, CALL_ID, CALL, "{"), "id": (ARGS, CALL), "tail": (CALL,)}


def normalize_effort(value) -> str:
    """The template's level for a request's reasoning effort: the level its word names, else the model's default."""
    key = str(value).strip().lower() if isinstance(value, str) else ""
    return EFFORT.get(key, DEFAULT_EFFORT)


def template_kwargs(kwargs: dict | None) -> dict:
    """The kwargs the Mistral template reads, from the ones the frontends build: `reasoning_effort` is always one of its levels (a request that
    turns the thinking off gets the shortest one: the model has no setting that turns it off)."""
    out = dict(kwargs or {})
    if out.get("enable_thinking") is False:
        out["reasoning_effort"] = EFFORT["none"]
    else:
        out["reasoning_effort"] = normalize_effort(out.get("reasoning_effort"))
    out.pop("enable_thinking", None)
    return out


def force_text(force):
    """forced_call's opening of the call the reply must make (Qwen's spelling) in Mistral's: `<tool_call>\\n<function=NAME>\\n` ->
    `[TOOL_CALLS]NAME[ARGS]` (the markers are the model's own tokens, so the reply goes on with the arguments).  "required" among several tools
    has no spelling here (the name comes before the arguments): None, and the model decides."""
    if not isinstance(force, str):
        return force
    m = re.fullmatch(r"<tool_call>\n<function=([^>\n]+)>\n", force)
    return f"{CALL}{m.group(1).strip()}{ARGS}" if m else None


def _first_of(text: str, start: int) -> int:
    return min((x for x in (text.find(c, start) for c in "[<{") if x >= 0), default=-1)


class MistralDialect:
    """Stateful: one per reply.  `feed()` -> the pieces MistralOutputParser reads, in order:

        ("text", s)                      the model's text, as it wrote it
        ("reason",)                      the model opened its thinking inside the answer
        ("answer",)                      the reply is the answer: there is no thinking to wait for
        ("call", NAME, ARGS_JSON, RAW)   a whole call of a tool the request declared: its arguments as the JSON text the model wrote
        ("raw", TEXT, NAME)              a call that is not one - a name the request did not declare (NAME), a call cut off, arguments that
                                         do not read (NAME None) - as the model wrote it, to go out as text

    `resolve(NAME)` -> the declared tool that name is (None: not one); without it every name is.  `reasoning`: the reply starts inside the thinking
    (the parser's start)."""

    def __init__(self, resolve=None, reasoning: bool = True):
        self.resolve = resolve
        self.reasoning = bool(reasoning)   # the thinking is open: the reply starts inside it, or the model opened it
        self.state = "start"               # start -> text <-> name -> id -> args | tail; array
        self.buf = ""                      # text held until it can be read (the start of a marker, a name still arriving)
        self.acc = ""                      # what the state collects: a name, a call id, arguments read to the end
        self.name = ""                     # args: the tool the call names
        self.raw = ""                      # the model's text of the call being read
        self.depth = 0                     # args / array: the brackets open in the JSON
        self.in_str = self.esc = False     # ... : inside a string, after a backslash
        self.first = True                  # args: the JSON has not begun
        self.stopped = True                # finish(): the turn ended by itself

    # ------------------------------------------------------------------ the stream
    def feed(self, text: str = "", final: bool = False) -> list:
        self.buf += text
        out: list = []
        while True:
            s = self.state
            if s == "start":
                if not self._start(out, final):
                    break
            elif s in ("text", "name", "id", "tail"):
                if not self._marked(out, final):
                    break
            else:
                if not self._json(out, final):
                    break
        return out

    def finish(self, reason: str | None = None) -> list:
        """The reply ended: what is still held, as far as it reads.  `reason`: how the turn ended (None = a natural stop); a call the turn was
        cut off inside is not a call."""
        self.stopped = reason in (None, "stop")
        return self.feed("", final=True)

    # ------------------------------------------------------------------ the reply's first piece
    def _start(self, out: list, final: bool) -> bool:
        if self.buf != THINK_OPEN and THINK_OPEN.startswith(self.buf):
            if not final:
                return False                    # may still become <think>
        elif self.buf.startswith(THINK_OPEN):
            self.buf = self.buf[len(THINK_OPEN):]
            if not self.reasoning:
                self.reasoning = True
                out.append(("reason",))
            self.state = "text"
            return True
        lead = self.buf[:len(self.buf) - len(self.buf.lstrip(_WS))]
        body = self.buf[len(lead):]
        if not body and not final:
            return False
        if body != CALL and CALL.startswith(body) and not final:
            return False                       # may still become [TOOL_CALLS]
        if self.reasoning:                      # no <think> first: the reply is the answer
            self.reasoning = False
            out.append(("answer",))
        self.state, self.buf = "text", body
        if lead and not body.startswith(CALL):  # the line breaks before a call are not the answer's
            out.append(("text", lead))
        return True

    # ------------------------------------------------------------------ a marker ends the text: [TOOL_CALLS], [ARGS], [CALL_ID], </think>
    def _split(self, tags):
        """-> (where the earliest whole marker in self.buf starts, that marker, where the start of one may be or -1)."""
        best, which = -1, None
        for t in tags:
            i = self.buf.find(t)
            if i >= 0 and (best < 0 or i < best):
                best, which = i, t
        if best >= 0:
            return best, which, -1
        j = _first_of(self.buf, max(0, len(self.buf) - _MAX_MARK + 1))
        while j >= 0:
            tail = self.buf[j:]
            if any(t.startswith(tail) for t in tags):
                return -1, None, j
            j = _first_of(self.buf, j + 1)
        return -1, None, -1

    def _marked(self, out: list, final: bool) -> bool:
        if self.state == "name" and not self.acc:
            # what follows [TOOL_CALLS]: a name, a marker, or (the pre-v11 spelling) a JSON array or object
            rest = self.buf.lstrip(_WS)
            if rest[:1] in ("[", "{") and not any(m.startswith(rest) or rest.startswith(m) for m in (ARGS, CALL_ID, CALL)):
                self.buf = rest
                self.state = "array"
                return True
        i, tag, hold = self._split(_TAGS[self.state])
        if tag is None:
            end = len(self.buf) if (hold < 0 or final) else hold
            chunk, self.buf = self.buf[:end], self.buf[end:]
            if self.state == "text":
                if chunk:
                    out.append(("text", chunk))
                return False
            self.acc += chunk
            self.raw += chunk
            if not final:
                return False
            if self.state == "tail":
                # arguments that are no JSON object, read to the end: said as they are (the parser reads them or not)
                if self.acc.strip() or self.stopped:
                    out.append(("call", self.name, self.acc.strip(), self.raw))
                else:
                    out.append(("raw", self.raw, None))
            else:
                # the reply ended inside a name or a call id: the text it is (the name counts as unread only for a tool
                # the request did not declare)
                name = self.name if self.state == "id" else self.acc.strip()
                undeclared = bool(name) and self.resolve is not None and not self.resolve(name)
                out.append(("raw", self.raw, name if undeclared else None))
            self.state, self.acc, self.raw = "text", "", ""
            return False
        chunk, self.buf = self.buf[:i], self.buf[i + len(tag):]
        if self.state == "text":
            if chunk:
                out.append(("text", chunk))
            if tag == THINK_CLOSE:
                was = self.reasoning
                self.reasoning = False
                # the two line breaks give the base parser the character after the tag it waits for when the reasoning ends in a quote
                out.append(("text", THINK_CLOSE + ("\n\n" if was else "")))
            else:
                self.state, self.acc, self.raw = "name", "", CALL
            return True
        self.acc += chunk
        self.raw += chunk
        if self.state == "name":
            name = self.acc.strip()
            if tag == CALL:                     # [TOOL_CALLS] twice: the second one opens the call
                self.acc, self.raw = "", CALL
                return True
            if tag == "{":                      # a name followed by `{`: the arguments, with no [ARGS]
                self.buf = "{" + self.buf
                return self._open(name, out)
            if tag == ARGS:
                self.raw += ARGS
                return self._open(name, out)
            self.name, self.acc, self.state = name, "", "id"
            self.raw += CALL_ID
            return True
        if self.state == "id":
            if tag == CALL:
                self.state, self.acc, self.raw = "name", "", CALL
                return True
            self.raw += ARGS
            return self._open(self.name, out)
        # tail: the next call ends the arguments
        self.buf = CALL + self.buf
        out.append(("call", self.name, self.acc.strip(), self.raw))
        self.state, self.acc, self.raw = "text", "", ""
        return True

    def _open(self, name: str, out: list) -> bool:
        target = self.resolve(name) if self.resolve is not None else name
        if not target:
            # a name the request did not declare (or none): the text stays what the model wrote
            out.append(("raw", self.raw, name or None))
            self.state, self.acc, self.raw = "text", "", ""
            return True
        if self.reasoning:                      # a call straight out of the thinking: the thinking ends here
            self.reasoning = False
            out.append(("text", THINK_CLOSE + "\n\n"))
        self.name, self.acc, self.state = target, "", "args"
        self.depth, self.in_str, self.esc, self.first = 0, False, False, True
        return True

    # ------------------------------------------------------------------ the arguments (args) and the pre-v11 array (array)
    def _json(self, out: list, final: bool) -> bool:
        text = self.buf
        self.buf = ""
        if self.state == "args" and self.first:
            body = text.lstrip(_WS)
            if not body:
                if not final:
                    self.buf = text
                    return False
                # [ARGS] and nothing after it: no arguments, or a turn cut off before they began
                out.append(("call", self.name, "{}", self.raw + text) if self.stopped else ("raw", self.raw + text, None))
                self.state, self.acc, self.raw = "text", "", ""
                return True
            if body[0] not in "{[":             # not a JSON object: read to the next [TOOL_CALLS] or the end of the reply
                self.state, self.buf = "tail", text
                return True
            self.raw += text[:len(text) - len(body)]
            text, self.first = body, False
        i, whole = self._walk(text)
        self.raw += text[:i]
        self.acc += text[:i]                   # the JSON value as the model wrote it, piece by piece
        rest = text[i:]                        # what the walk left: nothing, or a [TOOL_CALLS] (whole or still arriving)
        if whole:
            # the JSON value is whole: a call's arguments, or the pre-v11 array
            self.buf = rest
            if self.state == "args":
                out.append(("call", self.name, self.acc, self.raw))
            else:
                self._legacy(self.acc, out)
            self.state, self.acc, self.raw = "text", "", ""
            return True
        if rest.startswith(CALL):
            # outside a string, with the arguments still open: the call is over there (vLLM ends it there too)
            unclosed = self.state == "array" or not self.first
            out.append(("raw", self.raw, None) if unclosed else ("call", self.name, "{}", self.raw))
            self.buf, self.state, self.acc, self.raw = rest, "text", "", ""   # the marker: a new call, read in the text state
            return True
        if final:
            # the reply ended inside the arguments (cut off), or before they began
            empty = self.state == "args" and self.first and not rest.strip()
            out.append(("call", self.name, "{}", self.raw + rest) if empty and self.stopped else ("raw", self.raw + rest, None))
            self.state, self.acc, self.raw = "text", "", ""
            return True
        self.buf = rest                        # the start of a marker still arriving
        return False

    def _walk(self, text: str) -> tuple[int, bool]:
        """How much of `text` the JSON value being read takes, and whether it is whole (its last bracket closed).  The walk stops in
        front of a `[TOOL_CALLS]` outside a string, whole or still arriving: it is no bracket of the arguments."""
        i = 0
        while i < len(text):
            c = text[i]
            if self.in_str:
                if self.esc:
                    self.esc = False
                elif c == "\\":
                    self.esc = True
                elif c == '"':
                    self.in_str = False
            elif c == '"':
                self.in_str = True
            elif c in "{[":
                if c == "[" and (text.startswith(CALL, i) or CALL.startswith(text[i:])):
                    break
                self.depth += 1
            elif c in "}]":
                self.depth -= 1
                if self.depth == 0:
                    return i + 1, True
            i += 1
        return i, False

    def _legacy(self, text: str, out: list) -> None:
        """The pre-v11 spelling: `[TOOL_CALLS]` and then a JSON array of `{"name": ..., "arguments": {...}}` (a bare object is one call)."""
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        items = data if isinstance(data, list) else [data] if isinstance(data, dict) else []
        calls = []
        for item in items:
            name = item.get("name") if isinstance(item, dict) else None
            target = None
            if isinstance(name, str):
                target = self.resolve(name) if self.resolve is not None else name
            args = item.get("arguments", item.get("parameters", {})) if isinstance(item, dict) else None
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = None
            if target is None or args is None or not isinstance(args, dict):
                calls = []
                break
            calls.append((target, json.dumps(args, ensure_ascii=False)))
        if calls:
            for target, args in calls:
                out.append(("call", target, args, CALL + text))
        else:
            out.append(("raw", CALL + text, None))


def translate(text: str, resolve=None, reasoning: bool = True) -> list:
    """The pieces of the whole text at once (tests, the Monitor's views)."""
    d = MistralDialect(resolve=resolve, reasoning=reasoning)
    return d.feed(text) + d.finish()
