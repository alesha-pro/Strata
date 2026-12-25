"""serve/test_nemochonk_protocol.py - the Nemochonk engine's wire protocol: version 1 is its own original format
(TOK, "PP <tokens> <ms>", a 2-field DONE) and stays its default; version 2 is what the server itself parses
(T, the 4-field PP, the 5-field DONE).  After READY the server sends "PROTOCOL 2"; an engine that answers
"PROTO 2" speaks 2 from its next line on, one that does not (an older build) is left on 1.

The prompt cache (--prompt-cache) is opt-in and changes no line of version 1; on version 2 a request that
resumed says so (RESUME, three more DONE fields).  Both versions are read with the cache off and on.

Two layers, no GPU:
- parser tests without a process: generate() and _control() read the engine's lines from a queue, so transcripts
  can be fed in and what the engine records checked (tokens, progress, prefill rate, last, reused).
- handshake tests with a fake engine process: a script that speaks the serve protocol, in a v2-capable mode
  (it answers "PROTOCOL 2"), an old mode (it ignores it and stays on v1) and the first build's mode (it ignores
  it and speaks v2 anyway), behind the real StrataEngine.

    python -m unittest serve.test_nemochonk_protocol -v
"""
from __future__ import annotations

import queue
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as server  # noqa: E402
from serve.server import StrataEngine  # noqa: E402


FAKE_NEMOCHONK = r'''"""A fake Nemochonk engine: INFO, READY, then one exchange per GEN line.  With --prompt-cache among its
arguments it resumes a prompt that starts with tokens it read before (a checkpoint every 4 tokens: the rule of
the real one in miniature) and says on stderr what it resumed; without the flag every prompt is read in full."""
import sys, threading

mode = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "old"
stdin_log = sys.argv[sys.argv.index("--stdin-log") + 1] if "--stdin-log" in sys.argv else None
cache = "--prompt-cache" in sys.argv
first_v2 = mode == "v2always"       # the first build that spoke v2: that format unasked (no PROTOCOL line), ms as whole numbers

protocol = 2 if first_v2 else 1
lock = threading.Lock()
fed = []                                   # every token read for good, as the real engine notes them

def emit(line):
    with lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

def note(text):
    sys.stderr.write(text + "\n")
    sys.stderr.flush()

print("INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=40 "
      "vocab=131072 chunk=1024 vram_experts=172/512 mtp=0")
print("READY 8192 2", flush=True)

for raw in sys.stdin:
    line = raw.strip()
    if stdin_log:
        with open(stdin_log, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    if line == "PROTOCOL 2" and mode == "v2capable":
        protocol = 2
        emit("PROTO 2")
    elif line == "FORGET" and cache:
        fed = []
        note("FORGOT")
    elif line.startswith("GEN "):
        f = line.split()
        n = int(f[1])
        ids = [int(x) for x in f[2].split(",") if x] if len(f) > 2 else []
        reuse = 0
        if cache:
            common = 0
            while common < len(ids) and common < len(fed) and ids[common] == fed[common]:
                common += 1
            limit = min(common, len(ids) - 1)      # the last token is always read again: its logits start the reply
            reuse = limit // 4 * 4
        note(f"RESUME {reuse}")
        reply = [100 + i for i in range(n)]
        if protocol == 1:
            emit(f"PP {len(ids)} 50.00")
            for t in reply:
                emit(f"TOK {t}")
            emit(f"DONE {n} 12.34")
        elif first_v2:
            emit(f"PP {len(ids)} 50")
            for t in reply:
                emit(f"T {t}")
            emit(f"DONE {n} {len(ids)} 50 12 stop")
        else:
            if reuse > 0:
                emit(f"RESUME {reuse}")
            emit(f"PP {len(ids)} {len(ids)} 50.0 200.0")
            for t in reply:
                emit(f"T {t}")
            tail = f" 5 7 {reuse}" if cache else ""
            emit(f"DONE {n} {len(ids)} 50.0 12.3 stop{tail}")
        fed = ids + reply
    elif line in ("STOP", "QUIT"):
        break
'''

P1 = list(range(1, 13))                       # a prompt of 12 tokens
REPLY = [100, 101, 102]                       # what the fake answers (max_new 3)
P2 = P1 + REPLY + [7, 8, 9]                   # the same conversation one turn later: 15 tokens in common with P1's
RESUMED = 12                                  # ... and the fake's checkpoints sit every 4 tokens: 12 of them are reused


class _FakeProc:
    """The parts of a process generate() touches: a stdin that records what was written, and a poll() that
    says the engine is still running."""

    def __init__(self):
        self.written = []

    class _Stdin:
        def __init__(self, outer):
            self.outer = outer

        def write(self, s):
            self.outer.written.append(s)

        def flush(self):
            pass

    @property
    def stdin(self):
        return _FakeProc._Stdin(self)

    def poll(self):
        return None


def engine_without_process(protocol=None):
    """A StrataEngine built the way the suite's parser tests build one - StrataEngine.__new__, no __init__ - with
    the state of a started one and no process: the test feeds its lines.  `protocol` None leaves the class's own
    value, so the default is what these tests run on unless a test names a version."""
    e = StrataEngine.__new__(StrataEngine)
    e.proc = _FakeProc()
    e.ended = False
    e.lines = queue.Queue()
    e.can_stop = False
    e.max_context = 262144
    e.silence_s = 0                       # no #481 watchdog: the tests feed their lines at once
    e.wlock = threading.Lock()
    e._ctl_mode = "solo"
    if protocol is not None:
        e.protocol = protocol
    return e


def feed(e, *lines):
    for line in lines:
        e.lines.put(line + "\n")


def tokens(e, ids=(1, 2, 3), max_new=3):
    """generate() without heartbeats (None): the token ids it yielded."""
    return [t for t in e.generate(list(ids), max_new, {}, threading.Event()) if t is not None]


class ProtocolParserTest(unittest.TestCase):
    """The parsers, on transcripts fed line by line (no process)."""

    def test_an_engine_built_without_init_speaks_version_2(self):
        """The default is the server's own format for an engine that never ran __init__ (most engines here are built
        that way).  With the value on the instance alone such an engine had none: the DONE branch raised, generate()
        fell into its drain and every such test waited for ever."""
        self.assertEqual(StrataEngine.protocol, 2)
        e = engine_without_process()
        self.assertNotIn("protocol", e.__dict__)
        feed(e, "T 7", "DONE 1 3 20.0 12.3 stop")
        self.assertEqual(tokens(e), [7])
        self.assertEqual(e.last["finish"], "stop")

    def test_v1_generate_transcript(self):
        e = engine_without_process(1)
        feed(e, "PP 10 50.00", "TOK 7", "TOK 8", "DONE 2 12.34")
        self.assertEqual(tokens(e), [7, 8])
        # the v1 PP carries the whole prompt in one line with a decimal ms: it must still fill progress
        # (before the protocol branch this line matched neither parser and progress stayed None)
        self.assertEqual(e.progress, (10, 10))
        self.assertEqual(e.progress_ms, 50.0)
        self.assertAlmostEqual(e.prefill_tok_s_mean, 200.0)     # 10 tokens in 50 ms
        self.assertEqual(e.last, {"generated": 2, "prompt_tokens": 10, "prompt_ms": 50.0,
                                  "decode_ms": 12.34, "finish": "stop"})

    def test_v2_generate_transcript(self):
        e = engine_without_process(2)
        feed(e, "PP 10 10 50.0 200.0", "T 7", "T 8", "DONE 2 10 50.0 12.3 stop")
        self.assertEqual(tokens(e), [7, 8])
        self.assertEqual(e.progress, (10, 10))
        self.assertEqual(e.progress_ms, 50.0)
        self.assertAlmostEqual(e.prefill_tok_s_mean, 200.0)
        self.assertEqual(e.last, {"generated": 2, "prompt_tokens": 10, "prompt_ms": 50.0,
                                  "decode_ms": 12.3, "finish": "stop"})

    def test_v2_finish_length(self):
        e = engine_without_process(2)
        feed(e, "PP 4 4 20.0 200.0", "T 7", "DONE 3 4 20.0 12.3 length")
        self.assertEqual(tokens(e, ids=(1, 2, 3, 4)), [7])
        self.assertEqual(e.last["finish"], "length")

    def test_v1_done_without_a_pp_line(self):
        """The v1 DONE carries only its own two fields; without this request's PP the prompt's are 0."""
        e = engine_without_process(1)
        feed(e, "TOK 7", "DONE 1 5.00")
        self.assertEqual(tokens(e), [7])
        self.assertEqual(e.last, {"generated": 1, "prompt_tokens": 0, "prompt_ms": 0.0,
                                  "decode_ms": 5.0, "finish": "stop"})

    def test_a_v1_line_that_does_not_read_is_skipped(self):
        """A malformed v1 line is skipped, as the server has always skipped what it cannot read.  It used to raise
        out of generate(), whose drain then waits with no limit: a request hung for good."""
        self.assertEqual(StrataEngine._pp_v1("PP 10 50.00".split()), (10, 50.0))
        self.assertIsNone(StrataEngine._pp_v1("PP 10 ms".split()))
        self.assertIsNone(StrataEngine._pp_v1("PP 10".split()))
        e = engine_without_process(1)
        e.silence_s = 0.05                      # a regression then fails on the drain's timeout, not on a hang
        e.last = {"finish": "kept"}             # the figures of an earlier request: a line that does not read keeps them
        feed(e, "PP 10 ms", "TOK 7", "DONE 2 oops")
        self.assertEqual(tokens(e), [7])
        self.assertIsNone(e.progress)
        self.assertEqual(e.last, {"finish": "kept"})
        e._parse_done_v1("DONE x 1.0")
        e._parse_done_v1("DONE 2")
        self.assertEqual(e.last, {"finish": "kept"})

    def test_a_done_with_version_2s_fields_is_read_by_that_parser(self):
        """On protocol 1 a DONE with more than the two numbers is not that format but the server's own: a Nemochonk
        engine that speaks version 2 unasked (the first build of that format knows no PROTOCOL line) does not
        answer, the server stays on 1, and the parser made for version 2 reads its DONE.  Read as version 1, the
        prompt's token count would be the decode's ms."""
        e = engine_without_process(1)
        feed(e, "PP 10 50", "T 7", "T 8", "DONE 2 10 50 12 stop")
        self.assertEqual(tokens(e), [7, 8])
        self.assertEqual(e.progress, (10, 10))                     # "PP <tokens> <ms>": version 1's shape, read as it
        self.assertEqual(e.last, {"generated": 2, "prompt_tokens": 10, "prompt_ms": 50.0,
                                  "decode_ms": 12.0, "finish": "stop"})

    def test_control_reads_both_protocols(self):
        """_control (the batch admission's reader) takes both token spellings and both DONE forms."""
        e = engine_without_process(1)
        got = []
        feed(e, "PP 10 50.00", "TOK 7", "DONE 2 12.34")
        for _ in e._control(threading.Event(), got.append):
            pass                                        # heartbeats and token flags; the run ends at DONE
        self.assertEqual(got, [7])
        self.assertEqual(e._ctl_result, ("done", None))
        self.assertEqual(e.last["generated"], 2)

        e = engine_without_process(2)
        got = []
        feed(e, "PP 10 10 50.0 200.0", "T 7", "DONE 2 10 50.0 12.3 stop")
        for _ in e._control(threading.Event(), got.append):
            pass
        self.assertEqual(got, [7])
        self.assertEqual(e.last["finish"], "stop")

    def test_each_version_reads_only_its_own_token_line(self):
        """"TOK 7" does not start with "T " and "T 7" not with "TOK " (the prefixes are exclusive), and the TOK
        branch is protocol 1's alone: under protocol 2 such a line is skipped, as it was before protocol 1 existed."""
        self.assertFalse("TOK 7".startswith("T "))
        self.assertTrue("T 7".startswith("T "))
        self.assertFalse("T 7".startswith("TOK "))
        e = engine_without_process(2)
        feed(e, "TOK 7", "T 8", "DONE 1 3 20.0 12.3 stop")
        self.assertEqual(tokens(e), [8])

    def test_a_reader_lent_to_a_stand_in_reads_version_2(self):
        """Other tests lend _control() to an object that is no StrataEngine (test_server.py's Fake): it carries no
        protocol value, and for it, as for every other engine, the wire is the server's own format."""
        class StandIn:
            def __init__(self):
                self.lines, self.progress, self.progress_ms, self.prefill_tok_s_mean, self.reused = \
                    queue.Queue(), None, 0, None, 0
                self._ctl_mode, self._ctl_result, self._last_done, self._ctl_erred, self._yielded = \
                    "solo", None, None, False, None
                self.read = []

            def _send(self, line):
                pass

            def _parse_done(self, line):
                self.read.append(line)

        s = StandIn()
        feed(s, "PP 10 10 50.0 200.0", "T 7", "DONE 2 10 50.0 12.3 stop")
        got = []
        for _ in StrataEngine._control(s, threading.Event(), got.append):
            pass
        self.assertEqual(got, [7])
        self.assertEqual(s.read, ["DONE 2 10 50.0 12.3 stop\n"])    # the stand-in's own parser, the line as it came
        self.assertEqual((s.progress, s.prefill_tok_s_mean), ((10, 10), 200.0))


class PromptCacheTranscriptTest(unittest.TestCase):
    """The same request, resumed, on both versions: what the server records from each transcript."""

    def test_v2_with_the_cache_a_resumed_request_is_read(self):
        e = engine_without_process(2)
        feed(e, f"RESUME {RESUMED}", "PP 18 18 20.0 300.0", "T 100", "T 101", "T 102",
             f"DONE 3 18 20.0 12.3 stop 5 7 {RESUMED}")
        self.assertEqual(tokens(e, ids=P2), REPLY)
        self.assertEqual(e.reused, RESUMED)
        self.assertEqual(e.last, {"generated": 3, "prompt_tokens": 18, "prompt_ms": 20.0, "decode_ms": 12.3,
                                  "finish": "stop", "drafts_accepted": 5, "drafts_offered": 7, "reused": RESUMED})

    def test_v1_with_the_cache_the_lines_are_those_without_it(self):
        """Version 1 has no RESUME and no cache fields: a resumed request reads exactly like a full one."""
        e = engine_without_process(1)
        feed(e, "PP 18 20.00", "TOK 100", "TOK 101", "TOK 102", "DONE 3 12.34")
        self.assertEqual(tokens(e, ids=P2), REPLY)
        self.assertEqual(e.reused, 0)
        self.assertEqual(e.last, {"generated": 3, "prompt_tokens": 18, "prompt_ms": 20.0,
                                  "decode_ms": 12.34, "finish": "stop"})


class _OverAFakeEngine:
    """Starts the real StrataEngine over the fake engine process (the test classes below share this)."""

    def start(self, mode, *extra):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_nemochonk.py"
        script.write_text(FAKE_NEMOCHONK, encoding="utf-8")
        self.stdin_log = Path(self.tmp.name) / "stdin.log"
        self.engine_log = Path(self.tmp.name) / "engine.log"     # the fake's stderr: what it says it resumed
        real = server.subprocess.Popen
        args = ["--mode", mode, "--stdin-log", str(self.stdin_log), *extra]
        # as the suite's other real-start tests: nothing is said about the start, and no engine left by an earlier
        # run is looked for (that would end a real one serving on this machine)
        with mock.patch.object(server.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)), \
                mock.patch.object(server, "narrate_start", lambda *a, **k: None), \
                mock.patch.object(server, "end_leftover_engines", lambda *a, **k: None):
            self.e = StrataEngine("strata", args, log=str(self.engine_log))
        self.addCleanup(self.e.unload)

    def tearDown(self):
        self.tmp.cleanup()

    def engine_said(self, text, wait=5.0):
        """True when the fake's stderr holds `text` by now (its notes travel their own pipe: they can be a moment late)."""
        end = time.monotonic() + wait
        while time.monotonic() < end:
            if self.engine_log.exists() and text in self.engine_log.read_text(encoding="utf-8", errors="replace"):
                return True
            time.sleep(0.05)
        return False


class FakeNemochonkTest(_OverAFakeEngine, unittest.TestCase):
    """The handshake at the engine's start, and one request each way."""

    def test_the_v2_capable_engine_switches_and_answers(self):
        self.start("v2capable")
        got = tokens(self.e, ids=P1[:3])               # the request's own lines only reach it after the pump
        self.assertEqual(got, [100, 101, 102])         # read the "PROTO 2" answer: protocol is 2 by now
        self.assertEqual(self.e.protocol, 2)
        self.assertEqual(self.e.last, {"generated": 3, "prompt_tokens": 3, "prompt_ms": 50.0,
                                       "decode_ms": 12.3, "finish": "stop"})
        self.assertEqual(self.e.progress, (3, 3))
        self.assertAlmostEqual(self.e.prefill_tok_s_mean, 200.0)

    def test_the_server_asked_for_version_2(self):
        self.start("v2capable")
        tokens(self.e, ids=P1[:3])
        asked = self.stdin_log.read_text(encoding="utf-8").split("\n")
        self.assertEqual(asked[0], "PROTOCOL 2")       # the first thing the server writes after READY
        self.assertTrue(asked[1].startswith("GEN "))   # ... and the request comes after it

    def test_an_old_engine_stays_on_version_1(self):
        """The server still sends "PROTOCOL 2" to a Nemochonk engine; one that does not answer it keeps its own
        format, and the server's v1 parsers read it."""
        self.start("old")
        self.assertEqual(self.e.protocol, 1)
        self.assertEqual(tokens(self.e, ids=P1[:3]), [100, 101, 102])
        self.assertEqual(self.e.last, {"generated": 3, "prompt_tokens": 3, "prompt_ms": 50.0,
                                       "decode_ms": 12.34, "finish": "stop"})
        self.assertEqual(self.e.progress, (3, 3))
        self.assertAlmostEqual(self.e.prefill_tok_s_mean, 60.0)     # 3 tokens in 50 ms

    def test_an_engine_that_speaks_version_2_unasked_is_read_by_that_parser(self):
        """The first build of this engine that spoke version 2 does not answer "PROTOCOL 2" and prints that format
        all the same.  The server stays on 1, reads its token lines (the server's own), and its DONE by the parser
        made for that format."""
        self.start("v2always")
        self.assertEqual(self.e.protocol, 1)
        self.assertEqual(tokens(self.e, ids=P1[:3]), REPLY)
        self.assertEqual(self.e.last, {"generated": 3, "prompt_tokens": 3, "prompt_ms": 50.0,
                                       "decode_ms": 12.0, "finish": "stop"})
        self.assertEqual(self.e.progress, (3, 3))
        self.assertAlmostEqual(self.e.prefill_tok_s_mean, 60.0)     # 3 tokens in 50 ms


class FakeNemochonkPromptCacheTest(_OverAFakeEngine, unittest.TestCase):
    """The same two requests on one engine, with --prompt-cache off and on, on both versions."""

    def test_v2_with_the_cache_on(self):
        self.start("v2capable", "--prompt-cache")
        self.assertEqual(tokens(self.e, ids=P1), REPLY)              # a cold prompt: read in full, nothing said
        self.assertEqual((self.e.reused, self.e.last["reused"]), (0, 0))
        self.assertEqual(self.e.last["drafts_accepted"], 5)          # the cache's DONE fields are there from the start
        self.assertEqual(tokens(self.e, ids=P2), REPLY)              # one turn later: resumed, and the wire says so
        self.assertEqual((self.e.reused, self.e.last["reused"]), (RESUMED, RESUMED))
        self.assertEqual((self.e.last["drafts_accepted"], self.e.last["drafts_offered"]), (5, 7))
        self.assertEqual(self.e.last["prompt_tokens"], len(P2))      # the whole prompt is still what gets counted

    def test_v2_with_the_cache_off(self):
        self.start("v2capable")
        tokens(self.e, ids=P1)
        self.assertEqual(tokens(self.e, ids=P2), REPLY)
        self.assertEqual(self.e.reused, 0)
        self.assertNotIn("reused", self.e.last)                      # a 5-field DONE: no cache fields without the flag

    def test_v1_with_the_cache_on(self):
        """The engine resumes (its own log says so) and not one line of version 1 changes."""
        self.start("old", "--prompt-cache")
        tokens(self.e, ids=P1)
        self.assertEqual(tokens(self.e, ids=P2), REPLY)
        self.assertTrue(self.engine_said(f"RESUME {RESUMED}"))
        self.assertEqual(self.e.protocol, 1)
        self.assertEqual(self.e.reused, 0)                           # no RESUME on this wire
        self.assertEqual(self.e.last, {"generated": 3, "prompt_tokens": len(P2), "prompt_ms": 50.0,
                                       "decode_ms": 12.34, "finish": "stop"})

    def test_forget_is_the_engines_own_and_answers_nothing(self):
        self.start("v2capable", "--prompt-cache")
        tokens(self.e, ids=P1)
        self.e._send("FORGET")
        self.assertTrue(self.engine_said("FORGOT"))
        self.assertEqual(tokens(self.e, ids=P2), REPLY)
        self.assertEqual(self.e.reused, 0)                           # what was read is gone: the prompt is read in full
        self.assertEqual(self.e.last["reused"], 0)


if __name__ == "__main__":
    unittest.main()
