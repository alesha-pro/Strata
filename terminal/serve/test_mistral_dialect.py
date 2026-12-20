"""Mistral's text spelling (serve/mistral_dialect.py), its parser (frontend.MistralOutputParser), the chat template of Mistral 5 Nano (the v15 layout of
mistral-common: terminal/tests/data/mistral5/chat_template.jinja), the tool-format detection, the forced call and the HTTP frontends over the mock
engine.  No engine, no model: the tokenizer of the HTTP tests is the byte-level one, so the markers arrive as text.  The live model is not run here.

    python -m unittest serve.test_mistral_dialect
"""
from __future__ import annotations

import http.client
import json
import re
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
for _p in (TERMINAL, TERMINAL / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from serve import mistral_dialect as D, toolformat  # noqa: E402
from serve.frontend import (ChatTemplate, Event, JsonOutputParser, MistralOutputParser, OutputParser, parser_for_template,  # noqa: E402
                            literal_tags, mark_think_literals, unmark_think_literals)
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, default_model_name, model_card_sampling, serve  # noqa: E402

TEMPLATE = TERMINAL / "tests" / "data" / "mistral5" / "chat_template.jinja"
FN = [{"name": "fn", "description": "test", "parameters": {}}]
WEATHER = [{"name": "get_weather", "description": "Weather of a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
           {"name": "Bash", "description": "Run a command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}]
CALL = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
#: what mistral-common renders for this template (its tests/data/expected/chat-v15-tool-image-url, the picture left out; the effort is the model's default)
REFERENCE = ('<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "fn", "description": "test", "parameters": {}}}]'
             '[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Use the tool[/INST]'
             '[TOOL_CALLS]fn[ARGS]{}</s>[TOOL_RESULTS]result[/TOOL_RESULTS]')
TOOLS_OPENAI = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
                                                  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]


def pieces_of(text: str, size: int | None) -> list[str]:
    """The text as the engine gives it: each special token its own piece with a word or two around it, or `size` characters at a time."""
    if size is not None:
        return [text[i:i + size] for i in range(0, len(text), size)]
    return [p for p in re.split(r"(\[TOOL_CALLS\]|\[ARGS\]|\[CALL_ID\]|<think>|</think>)", text) if p]


def summary(events: list[Event]) -> list[tuple]:
    """The events as tuples: ("reasoning" | "content", text) with neighbouring texts joined, ("tool_call", name, arguments)."""
    out: list[tuple] = []
    for ev in events:
        if ev.kind in ("reasoning", "content"):
            if out and out[-1][0] == ev.kind:
                out[-1] = (ev.kind, out[-1][1] + ev.text)
            else:
                out.append((ev.kind, ev.text))
        elif ev.kind == "tool_call":
            out.append(("tool_call", ev.call.name, ev.call.arguments))
        else:
            out.append((ev.kind,))
    return out


def fed(text: str, **kw) -> list[tuple]:
    """The whole text at once through a fresh parser."""
    parser = MistralOutputParser(**{"tools": WEATHER, "stream_tools": True, "recover": True, **kw})
    return summary(parser.feed(text) + parser.finish())


def run(text: str, *, thinking: bool = True, tools=WEATHER, size: int | None = None, reason=None,
        declared_only: bool = False, prefeed: str | None = None) -> list[tuple]:
    parser = MistralOutputParser(thinking=thinking, tools=tools, stream_tools=True, recover=True, declared_only=declared_only)
    events = parser.feed(prefeed) if prefeed else []
    for piece in pieces_of(text, size):
        events += parser.feed(piece)
    return summary(events + parser.finish(reason))


def every_split(text: str, want: list[tuple], **kw) -> None:
    """Whole, token by token, and in pieces of 1 to 13 characters: the same events."""
    assert run(text, size=None, **kw) == want, (run(text, size=None, **kw), want)
    assert fed(text, **{k: v for k, v in kw.items() if k != "reason"}) == want, (fed(text), want)
    for size in range(1, 14):
        got = run(text, size=size, **kw)
        assert got == want, (size, got, want)


# ------------------------------------------------------------------------------------------------ detection
class DetectionTest(unittest.TestCase):
    def test_the_template_names_the_form_and_the_parser(self):
        source = TEMPLATE.read_text(encoding="utf-8")
        self.assertEqual(toolformat.tool_format(source), "mistral")
        self.assertIs(parser_for_template(source), MistralOutputParser)
        self.assertTrue(issubclass(MistralOutputParser, OutputParser))

    def test_the_other_forms_are_unchanged(self):
        xml = "{%- if tools %}{{ '<tool_call>' }}<function=x><parameter=a>1</parameter></function>{% endif %}"
        hermes = '{%- if tools %}<tool_call>{{ {"name": "x"} | tojson }}</tool_call>{% endif %}'
        self.assertEqual(toolformat.tool_format(xml), "xml")
        self.assertEqual(toolformat.tool_format(hermes), "json")
        self.assertEqual(toolformat.tool_format(ChatTemplate(TERMINAL / "serve" / "chat_template.jinja").source), "xml")
        self.assertIs(parser_for_template(hermes), JsonOutputParser)
        self.assertIs(parser_for_template(xml), OutputParser)
        self.assertIs(parser_for_template(""), OutputParser)
        self.assertIs(parser_for_template(None), OutputParser)

    def test_effort_words_and_the_forced_call(self):
        for word, level in ((None, "high"), ("", "high"), ("medium", "high"), ("HIGH", "high"), ("xhigh", "max"), ("max", "max"),
                            ("low", "low"), ("nonsense", "high"), (3, "high")):
            with self.subTest(word=word):
                self.assertEqual(D.normalize_effort(word), level)
        self.assertEqual(D.template_kwargs({}), {"reasoning_effort": "high"})
        self.assertEqual(D.template_kwargs({"enable_thinking": False}), {"reasoning_effort": "low"})
        self.assertEqual(D.template_kwargs({"reasoning_effort": "low", "enable_thinking": True}), {"reasoning_effort": "low"})
        self.assertEqual(D.force_text("<tool_call>\n<function=Bash>\n"), "[TOOL_CALLS]Bash[ARGS]")
        self.assertIsNone(D.force_text("<tool_call>\n"))          # "required" among several tools: the model decides
        self.assertIsNone(D.force_text(None))


# ------------------------------------------------------------------------------------------------ the template
class TemplateTest(unittest.TestCase):
    def setUp(self):
        self.tpl = ChatTemplate(TEMPLATE)

    def test_mistral_common_s_own_rendering(self):
        messages = [{"role": "user", "content": "Use the tool"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "abc123XYZ", "function": {"name": "fn", "arguments": {}}}]},
                    {"role": "tool", "content": "result", "tool_call_id": "abc123XYZ"}]
        self.assertEqual(self.tpl.render(messages, tools=FN), REFERENCE)

    def test_system_tools_reasoning_and_effort(self):
        tools = [{"type": "function", "function": WEATHER[0]}, {"name": "Bash", "description": "run", "parameters": None}]
        messages = [{"role": "system", "content": "Be brief."},
                    {"role": "user", "content": [{"type": "text", "text": "Weather in Paris and list files."}]},
                    {"role": "assistant", "content": "Checking.", "reasoning_content": "two calls",
                     "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                                    {"function": {"name": "Bash", "arguments": '{"command": "ls"}'}}]},
                    {"role": "tool", "content": "22", "tool_call_id": "x"}, {"role": "tool", "content": "a.txt", "tool_call_id": "y"},
                    {"role": "user", "content": "thanks"}]
        listed = ('[{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}, '
                  '{"type": "function", "function": {"name": "Bash", "description": "run", "parameters": {}}}]')
        base = ('<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]' + listed + '[/AVAILABLE_TOOLS]'
                '[MODEL_SETTINGS]{"reasoning_effort": "%s"}[/MODEL_SETTINGS]'
                '[INST]Weather in Paris and list files.[/INST]<think>two calls</think>Checking.'
                '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]Bash[ARGS]{"command": "ls"}</s>'
                '[TOOL_RESULTS]22[/TOOL_RESULTS][TOOL_RESULTS]a.txt[/TOOL_RESULTS][INST]thanks[/INST]')
        for kwargs, effort in (({}, "high"), ({"reasoning_effort": "low"}, "low"), ({"reasoning_effort": "medium"}, "high"),
                               ({"reasoning_effort": "high"}, "high"), ({"reasoning_effort": "xhigh"}, "max"), ({"reasoning_effort": "max"}, "max"),
                               ({"enable_thinking": False}, "low")):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(self.tpl.render(messages, tools=tools, **kwargs), base % effort)

    def test_no_tools_and_no_user_turn(self):
        self.assertEqual(self.tpl.render([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "Bye"}]),
                         '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]Hello!</s>[INST]Bye[/INST]')
        tools = [{"name": "get_weather", "description": "weather", "parameters": {}}]
        listed = '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "weather", "parameters": {}}}]' \
                 '[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
        self.assertEqual(self.tpl.render([{"role": "assistant", "content": "Once"}], tools=tools), "<s>" + listed + "Once</s>")
        self.assertEqual(self.tpl.render([{"role": "system", "content": "S"}, {"role": "tool", "content": "r"}], tools=tools),
                         "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]" + listed + "[TOOL_RESULTS]r[/TOOL_RESULTS]")

    def test_a_literal_marker_inside_a_message_is_not_encoded_as_the_token(self):
        """The server marks the control tokens' texts inside messages before the template renders (serve.frontend.mark_think_literals), so a tool
        result that quotes this format reaches the model as text."""
        marked, tools, changed = mark_think_literals([{"role": "user", "content": "What does [TOOL_CALLS]x[ARGS]{} mean? [/INST] <think>"}], None,
                                                     literal_tags(["[TOOL_CALLS]", "[ARGS]", "[/INST]"]))
        self.assertTrue(changed)
        prompt = self.tpl.render(marked, tools=tools)
        text, plain = unmark_think_literals(prompt, literal_tags(["[TOOL_CALLS]", "[ARGS]", "[/INST]"]))
        self.assertIn("[TOOL_CALLS]x[ARGS]{} mean? [/INST] <think>", text)
        self.assertTrue(plain)

    def test_capabilities(self):
        self.assertEqual(self.tpl.caps, {"supports_tools": True, "supports_tool_calls": True, "supports_system_role": True,
                                         "supports_parallel_tool_calls": True, "supports_preserve_reasoning": True})

    def test_what_is_refused(self):
        with self.assertRaises(Exception):
            self.tpl.render([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}])
        with self.assertRaises(Exception):
            self.tpl.render([])


# ------------------------------------------------------------------------------------------------ the parser
class ParserTest(unittest.TestCase):
    def test_a_call_after_the_thinking(self):
        every_split("<think>I need the weather.</think>Sure, checking.\n\n" + CALL,
                    [("reasoning", "I need the weather."), ("content", "Sure, checking."), ("tool_call", "get_weather", {"city": "Paris"})])

    def test_the_model_s_own_think_is_dropped_and_the_rest_passes(self):
        every_split("<think>Reasoning with <b>tags</b> and \"quotes\".</think>\n\nThe answer is 42.",
                    [("reasoning", 'Reasoning with <b>tags</b> and "quotes".'), ("content", "The answer is 42.")])

    def test_no_thinking_the_reply_is_the_answer(self):
        # thinking is on (the parser starts in the reasoning) but the reply begins with the answer
        every_split("The answer is 42.", [("content", "The answer is 42.")])
        every_split("  \n\n" + CALL, [("tool_call", "get_weather", {"city": "Paris"})])

    def test_thinking_off_the_parser_follows_a_think_the_model_writes_anyway(self):
        want = [("reasoning", "hmm"), ("content", "Answer")]
        for size in (None, 1, 7):
            with self.subTest(size=size):
                self.assertEqual(run("<think>hmm</think>Answer", thinking=False, size=size), want)
                self.assertEqual(run("<think>hmm</think>" + CALL, thinking=False, size=size),
                                 [("reasoning", "hmm"), ("tool_call", "get_weather", {"city": "Paris"})])
                self.assertEqual(run("Answer", thinking=False, size=size), [("content", "Answer")])

    def test_a_call_straight_out_of_the_thinking_ends_it(self):
        every_split("<think>calling now" + CALL, [("reasoning", "calling now"), ("tool_call", "get_weather", {"city": "Paris"})])
        # the reasoning ends in a quote: the tag the base parser holds for gets its next character
        every_split('<think>q "' + CALL, [("reasoning", 'q "'), ("tool_call", "get_weather", {"city": "Paris"})])

    def test_two_calls_and_text_between(self):
        text = ("Let me look.\n\n" + CALL + '\n\nNow the files.\n[TOOL_CALLS]Bash[ARGS]{"command": "ls -la"}\n\nThat is all.')
        want = [("content", "Let me look."), ("tool_call", "get_weather", {"city": "Paris"}), ("content", "Now the files."),
                ("tool_call", "Bash", {"command": "ls -la"}), ("content", "That is all.")]
        every_split(text, want)
        every_split("[TOOL_CALLS]get_weather[ARGS]{}[TOOL_CALLS]Bash[ARGS]{}",
                    [("tool_call", "get_weather", {}), ("tool_call", "Bash", {})])

    def test_arguments_as_the_model_wrote_them(self):
        args = ('{"path": "C:\\\\tmp\\\\a b.txt", "text": "line1\\nline2 \\u00e9 \\"q\\" {x} [y]", "n": -1.5e3, "on": true, "none": null, '
                '"list": [1, "a", {"k": []}], "empty": {}}')
        every_split("[TOOL_CALLS]Bash[ARGS]  " + args + "\n\n", [("tool_call", "Bash", json.loads(args))])
        # a long string arrives whole, and the format's own markers inside a string are text of the argument
        long = "x" * 20000 + " [TOOL_CALLS] [ARGS] } \" end"
        every_split("[TOOL_CALLS]Bash[ARGS]" + json.dumps({"command": long}), [("tool_call", "Bash", {"command": long})])

    def test_call_id_spelling_and_the_name_with_braces(self):
        every_split("[TOOL_CALLS]get_weather[CALL_ID]abc123XYZ[ARGS]{}", [("tool_call", "get_weather", {})])
        every_split('[TOOL_CALLS]get_weather[CALL_ID]abc123XYZ[ARGS]{"city": "Paris"}', [("tool_call", "get_weather", {"city": "Paris"})])
        every_split('[TOOL_CALLS]get_weather{"city": "Paris"}', [("tool_call", "get_weather", {"city": "Paris"})])

    def test_the_pre_v11_array(self):
        every_split('[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Paris"}}, {"name": "Bash", "arguments": {"command": "ls"}}]',
                    [("tool_call", "get_weather", {"city": "Paris"}), ("tool_call", "Bash", {"command": "ls"})])
        every_split('[TOOL_CALLS]{"name": "get_weather", "arguments": {"city": "Paris"}}', [("tool_call", "get_weather", {"city": "Paris"})])
        every_split('[TOOL_CALLS][{"name": "get_weather", "arguments": "{\\"city\\": \\"Paris\\"}"}]', [("tool_call", "get_weather", {"city": "Paris"})])
        whole = '[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Paris"}}, {"name": "nope", "arguments": {}}]'
        self.assertEqual(fed(whole), [("content", whole)])

    def test_a_name_the_request_did_not_declare_stays_text(self):
        text = '[TOOL_CALLS]unknown_tool[ARGS]{"x": 1} and prose'
        every_split(text, [("content", text)])
        parser = MistralOutputParser(tools=WEATHER, stream_tools=True, recover=True)
        events = parser.feed(text) + parser.finish()
        self.assertEqual((parser.unread, parser.unread_names), (1, ["unknown_tool"]))
        self.assertEqual(summary(events), [("content", text)])
        # "undeclared_tool_calls": "call" (the Anthropic tool search): a call too
        self.assertEqual(fed(text, deferred=True), [("tool_call", "unknown_tool", {"x": 1}), ("content", " and prose")])
        # no tool declared: the Responses route reads a call, Chat Completions (declared_only) has no tool to run
        self.assertEqual(fed(text, tools=None), [("tool_call", "unknown_tool", {"x": 1}), ("content", " and prose")])
        self.assertEqual(fed(text, tools=None, declared_only=True), [("content", text)])

    def test_a_call_cut_off_is_the_text(self):
        text = '[TOOL_CALLS]Bash[ARGS]{"command": "echo hel'
        for reason in (None, "stop", "length", "cancel"):
            with self.subTest(reason=reason):
                self.assertEqual(run(text, size=None, reason=reason), [("content", text)])
                self.assertEqual(run(text, size=3, reason=reason), [("content", text)])
        for cut in ("[TOOL_CALLS]Bash[ARGS]", "[TOOL_CALLS]Bash", "[TOOL_CALLS]", "[TOOL_CALLS]Bash[CALL_ID]x"):
            with self.subTest(cut=cut):
                self.assertEqual(run(cut, size=None, reason="length"), [("content", cut)])
        # a declared name cut off is not "a name the request did not declare"
        parser = MistralOutputParser(tools=WEATHER, stream_tools=True, recover=True)
        parser.feed("[TOOL_CALLS]Bash")
        parser.finish("length")
        self.assertEqual((parser.unread, parser.unread_names), (0, []))
        # arguments that do not read
        for args in ("{'a': 1}", '"str"', "[1, 2]", "not json at all"):
            with self.subTest(args=args):
                text = "[TOOL_CALLS]Bash[ARGS]" + args
                self.assertEqual(run(text, size=None), [("content", text)])
                self.assertEqual(run(text, size=2), [("content", text)])
        self.assertEqual(run("[TOOL_CALLS]Bash[ARGS]", size=None), [("tool_call", "Bash", {})])
        self.assertEqual(run("[TOOL_CALLS]Bash[ARGS]  \n", size=None), [("tool_call", "Bash", {})])

    def test_a_marker_inside_open_arguments_ends_the_call(self):
        text = '[TOOL_CALLS]Bash[ARGS]{"command": "ls"[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        for size in (None, 1, 5, 13):
            with self.subTest(size=size):
                self.assertEqual(run(text, size=size), [("content", '[TOOL_CALLS]Bash[ARGS]{"command": "ls"'),
                                                        ("tool_call", "get_weather", {"city": "Paris"})])

    def test_prose_with_brackets_and_tags_is_text(self):
        text = "5 < 6, a [link](x), {braces}, </b> and a lone [ or < at the end<"
        every_split(text, [("content", text)])
        every_split("<think>a [link] and <b>bold</b></think>\n\n" + CALL,
                    [("reasoning", "a [link] and <b>bold</b>"), ("tool_call", "get_weather", {"city": "Paris"})])

    def test_a_code_block_in_the_answer_that_quotes_a_call_stays_text(self):
        text = "Example:\n```xml\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n```\nDone."
        every_split(text, [("content", text)])

    def test_the_forced_opening_is_read_as_written(self):
        # tool_choice names a tool: the prompt ends with the opening, the parser reads it through, the reply goes on with the arguments
        self.assertEqual(run('{"command": "ls"}', thinking=False, prefeed="[TOOL_CALLS]Bash[ARGS]", size=None),
                         [("tool_call", "Bash", {"command": "ls"})])
        self.assertEqual(run("", thinking=False, prefeed="[TOOL_CALLS]Bash[ARGS]", size=None, reason="length"),
                         [("content", "[TOOL_CALLS]Bash[ARGS]")])
        self.assertEqual(run("", thinking=False, prefeed="[TOOL_CALLS]Bash[ARGS]", size=None), [("tool_call", "Bash", {})])
        parser = MistralOutputParser(thinking=False, tools=WEATHER, stream_tools=True, recover=True)
        self.assertEqual(parser.feed("[TOOL_CALLS]Bash[ARGS]"), [])
        self.assertFalse(parser.clean)          # a call is being written: not a point to cut at
        parser.feed('{"command": "ls"}')
        self.assertTrue(parser.clean)

    def test_nothing_and_only_a_think(self):
        self.assertEqual(run("", size=None), [])
        self.assertEqual(run("<think>", size=None), [])
        parser = MistralOutputParser(tools=WEATHER, stream_tools=True, recover=True)
        self.assertEqual(parser.finish(), [])
        self.assertTrue(parser.clean)

    def test_an_alias_and_the_responses_spelling_of_a_name(self):
        tools = [{"name": "tools.Bash", "description": "run", "parameters": {}}]
        for name in ("tools.Bash", "tools__Bash", "Bash"):
            with self.subTest(name=name):
                self.assertEqual(run(f"[TOOL_CALLS]{name}[ARGS]{{}}", tools=tools, size=None), [("tool_call", "tools.Bash", {})])


# ------------------------------------------------------------------------------------------------ the model card's sampling
class Recording(MockEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.sampling = dict(sampling or {})
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class SamplingTest(unittest.TestCase):
    """A request that names no sampling gets Mistral's card (temperature 1.0, top_p 1.0, min_p 0.005), and the GEN line carries it as the engine
    reads it: no top_k (the card cuts with min_p)."""

    @classmethod
    def setUpClass(cls):
        cls.engine = Recording(ByteTokenizer(), "ok")
        cls.svc = Service(cls.engine, cls.engine.tok, ChatTemplate(TEMPLATE))
        cls.svc.model_arch = "mistral5-nano"
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.sampling_defaults, self.svc.shared = {}, {}

    def sent(self, **body):
        self.engine.sampling = {}
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, **body}),
                         {"Content-Type": "application/json"})
            self.assertEqual(conn.getresponse().status, 200)
        finally:
            conn.close()
        return self.engine.sampling

    def test_the_card_and_its_gen_line(self):
        for thinking in (True, False):
            self.assertEqual(model_card_sampling("mistral5-nano", thinking), {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
            self.assertEqual(StrataEngine.sampling_keys(model_card_sampling("mistral5-nano", thinking)), " temperature=1.0 min_p=0.005")
        self.assertEqual(default_model_name({"arch": "mistral5-nano"}), "mistral5-nano")

    def test_nothing_named_gets_the_card(self):
        s = self.sent()
        self.assertEqual((s.get("temperature"), s.get("top_p"), s.get("min_p")), (1.0, 1.0, 0.005))
        self.assertNotIn("top_k", s)
        self.assertEqual(StrataEngine.sampling_keys(s), " temperature=1.0 min_p=0.005")

    def test_the_request_and_the_config_win(self):
        self.assertEqual(self.sent(temperature=0).get("temperature"), 0)            # greedy asked for stays greedy
        s = self.sent(temperature=0.3, top_p=0.9)
        self.assertEqual((s.get("temperature"), s.get("top_p"), s.get("min_p")), (0.3, 0.9, 0.005))   # the card fills what the request left out
        self.svc.sampling_defaults = {"temperature": 0.6}
        self.assertEqual(self.sent().get("temperature"), 0.6)

    def test_another_family_is_not_touched(self):
        self.svc.model_arch = "qwen4exp"
        self.addCleanup(setattr, self.svc, "model_arch", "mistral5-nano")
        self.assertEqual(self.sent().get("top_k"), 20)


# ------------------------------------------------------------------------------------------------ the HTTP frontends
class HttpTest(unittest.TestCase):
    """The mock engine replays a reply; the byte tokenizer gives the text back character by character."""
    REASON = "The user wants the weather. I'll call the tool."

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, ["<think>" + self.REASON + "</think>Let me check.\n\n" + CALL,
                                             "<think>Got 22.</think>It is 22 degrees in Paris."])
        self.svc = Service(self.engine, self.tok, ChatTemplate(TEMPLATE))
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path: str, body: dict) -> tuple[int, object]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            if body.get("stream"):
                return resp.status, [json.loads(line[5:].strip()) for line in raw.split("\n")
                                     if line.startswith("data:") and line[5:].strip() != "[DONE]"]
            return resp.status, json.loads(raw)
        finally:
            conn.close()

    def test_openai_chat_completions_and_the_history(self):
        messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris?"}]
        status, body = self.post("/v1/chat/completions", {"model": "m", "messages": messages, "tools": TOOLS_OPENAI, "max_tokens": 400})
        self.assertEqual(status, 200, body)
        message = body["choices"][0]["message"]
        self.assertEqual(message["content"], "Let me check.")
        self.assertEqual(message["reasoning_content"], self.REASON)
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in message["tool_calls"]],
                         [("get_weather", {"city": "Paris"})])
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        prompt = self.tok.decode(self.engine.last_prompt)
        self.assertTrue(prompt.startswith('<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather"'), prompt)
        self.assertIn('[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Weather in Paris?[/INST]', prompt)
        # the tool result goes back: the history is rendered in Mistral's spelling
        call = message["tool_calls"][0]
        history = messages + [{"role": "assistant", "content": message["content"], "reasoning_content": self.REASON, "tool_calls": [call]},
                              {"role": "tool", "tool_call_id": call["id"], "content": "22"}]
        status, body = self.post("/v1/chat/completions", {"model": "m", "messages": history, "tools": TOOLS_OPENAI, "max_tokens": 400})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["choices"][0]["message"]["content"], "It is 22 degrees in Paris.")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        prompt = self.tok.decode(self.engine.last_prompt)
        self.assertIn("[/INST]<think>" + self.REASON + "</think>Let me check." + CALL + "</s>[TOOL_RESULTS]22[/TOOL_RESULTS]", prompt)

    def test_openai_streaming(self):
        status, chunks = self.post("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "Weather in Paris?"}],
                                                             "tools": TOOLS_OPENAI, "max_tokens": 400, "stream": True})
        self.assertEqual(status, 200, chunks)
        deltas = [c["choices"][0]["delta"] for c in chunks if c.get("choices") and c["choices"][0].get("delta")]
        self.assertEqual("".join(d.get("reasoning_content") or d.get("reasoning") or "" for d in deltas), self.REASON)
        self.assertEqual("".join(d.get("content") or "" for d in deltas), "Let me check.")
        calls = [d["tool_calls"] for d in deltas if d.get("tool_calls")]
        self.assertEqual(len(calls), 1, calls)
        self.assertEqual((calls[0][0]["function"]["name"], json.loads(calls[0][0]["function"]["arguments"])), ("get_weather", {"city": "Paris"}))
        self.assertEqual([c["choices"][0] for c in chunks if c.get("choices")][-1].get("finish_reason"), "tool_calls")

    def test_anthropic_and_the_responses_api(self):
        status, body = self.post("/v1/messages", {"model": "m", "max_tokens": 400, "messages": [{"role": "user", "content": "Weather in Paris?"}],
                                               "tools": [{"name": "get_weather", "description": "d",
                                                          "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}]})
        self.assertEqual(status, 200, body)
        use = next(b for b in body["content"] if b["type"] == "tool_use")
        self.assertEqual((use["name"], use["input"]), ("get_weather", {"city": "Paris"}))
        self.assertEqual(body["stop_reason"], "tool_use")
        self.engine.turns = 0                   # the first script again: the call
        status, body = self.post("/v1/responses", {"model": "m", "input": "Weather in Paris?", "max_output_tokens": 400,
                                                   "tools": [{"type": "function", "name": "get_weather", "description": "d",
                                                              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]})
        self.assertEqual(status, 200, body)
        calls = [o for o in body["output"] if o.get("type") == "function_call"]
        self.assertEqual([(c["name"], json.loads(c["arguments"])) for c in calls], [("get_weather", {"city": "Paris"})])


if __name__ == "__main__":
    unittest.main()
