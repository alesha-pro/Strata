"""Check token demultiplexing, backpressure and profile validation without a GPU."""
import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_table import difference, read_profile  # noqa: E402
from session_probe import request  # noqa: E402
from slot_http import Server  # noqa: E402


class Slots(unittest.TestCase):
    def test_slot_draft_options(self):
        worker = """
line = input()
assert line.startswith("SLOT 1 GEN 2 ") and line.endswith(" dfly_max=1 dfly_window=fixed 23")
print("SLOT 1 DONE 2 1 0 0 length 0 0 0", flush=True)
"""
        with subprocess.Popen([sys.executable, "-c", worker], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as p:
            with Server(p, 2) as server:
                args = dict(ids=[23], max_tokens=2)
                for opt in [dict(dfly_max=True), dict(dfly_max=8), dict(dfly_window="fixed\nQUIT")]:
                    with self.assertRaises(ValueError):
                        server.engine.submit({**args, **opt})
                q = server.engine.submit(dict(args, dfly_max=1, dfly_window="fixed"))
                self.assertTrue(q.get(timeout=5).startswith("DONE 2 "))
                self.assertEqual(p.wait(timeout=5), 0)

    def test_interleaved(self):
        worker = """
import sys
slots = []
for _ in range(4):
    fields = input().split()
    assert fields[0] == 'SLOT' and fields[2:4] == ['GEN','2']
    slots.append((fields[1], int(fields[-1])))
for key, token in reversed(slots):
    print('SLOT', key, 'T', token)
for key, token in slots:
    print('SLOT', key, 'T', token+1)
    print('SLOT', key, 'DONE 2 1 0 0 length 0 0 0', flush=True)
"""
        with subprocess.Popen([sys.executable, "-c", worker], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as p:
            with Server(p, 4) as server:
                threading.Thread(target=server.serve_forever, daemon=True).start()
                try:
                    with concurrent.futures.ThreadPoolExecutor(4) as clients:
                        replies = [clients.submit(request, server.server_port, [i], 2) for i in range(4)]
                        self.assertEqual([r.result(timeout=10)["ids"] for r in replies],
                                         [[i, i+1] for i in range(4)])
                    self.assertEqual(p.wait(timeout=5), 0)
                finally:
                    server.shutdown()

    def test_simple(self):
        worker = """
line = input()
assert line.startswith('GEN 1 ') and ' ckpt=0 ' in line
print('RESUME 4')
print('T 23')
print('DONE 1 6 0 0 length 0 0 4',flush=True)
"""
        with subprocess.Popen([sys.executable, "-c", worker], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as p:
            with Server(p) as server:
                threading.Thread(target=server.serve_forever, daemon=True).start()
                try:
                    for invalid in ([], [True], [-1], [2**32]):
                        with self.assertRaises(ValueError):
                            server.engine.submit(dict(ids=invalid, max_tokens=1))
                    reply = request(server.server_port, [1] * 6, 1, keep_turn=False)
                    self.assertEqual((reply["reuse"], reply["ids"]), (4, [23]))
                    self.assertEqual(p.wait(timeout=5), 0)
                finally:
                    server.shutdown()

    def test_probe_cli(self):
        worker = r"""
import sys
print("READY 2048 stop", flush=True)
for line in sys.stdin:
    f = line.split()
    if f[0] == "QUIT":
        break
    if f[0] == "BSTOP":
        print("BDONE 1 1 cancel 0", flush=True)
        continue
    token = int(f[-1].split(",")[0])
    if f[0] == "BGEN":
        print("T", token)
        print("DONE 1 32 0 0 length 0 0 0")
        print("BADM", f[1], int(int(f[2]) > 1))
        if f[1] == "0" and int(f[2]) > 1:
            for i in range(1, int(f[2])):
                print("BT 0", token + i)
            print("BDONE 0", f[2], "length 0")
    else:
        slot = f[0] == "SLOT"
        prefix = "SLOT " + f[1] + " " if slot else ""
        n = int(f[3] if slot else f[1])
        for i in range(n):
            print(prefix + "T", token + i)
        print(prefix + "DONE", n, "32 0 0 length 0 0 0")
    sys.stdout.flush()
"""
        with tempfile.TemporaryDirectory() as tmp:
            ids = Path(tmp) / "corpus.ids"
            ids.write_text(" ".join(map(str, range(64))))
            result = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("session_probe.py")),
                                     "--mode", "batch", "--ids", str(ids), "--slots", "2", "--count", "4",
                                     "--", sys.executable, "-B", "-c", worker, "--serve"],
                                    text=True, capture_output=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual(rows[0]["control"], {"0": "length", "1": "cancel"})
            self.assertEqual(rows[-1]["width"], 2)
            self.assertEqual(rows[-1]["mismatch"], [])

    def test_profile_delta(self):
        first = dict(rows=8, stage="moe_ep4", mode="replay", calls=1, us=4,
                     logical_flops=12000000, peak_devices=4)
        later = dict(first, calls=3, us=14, logical_flops=32000000)
        self.assertEqual(difference([first], [first]), [])
        delta, = difference([later], [first])
        self.assertEqual((delta["calls"], delta["mean_us"], delta["tflops"]), (2, 5, 2))
        self.assertAlmostEqual(delta["fp16_peak_pct"], 200 / (142 * 4))
        with self.assertRaises(ValueError):
            difference([first], [later])
        with self.assertRaises(ValueError):
            difference([], [first])

    def test_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            rows = [dict(calls=2, us=1.25, mean_us=.625)]
            for errors in [0, 1]:
                path.write_text(json.dumps(dict(version=1, errors=errors, stages=rows)))
                if errors:
                    with self.assertRaises(ValueError):
                        read_profile(path)
                else:
                    self.assertEqual(read_profile(path), rows)
            rows[0]["mean_us"] = 0
            path.write_text(json.dumps(dict(version=1, errors=0, stages=rows)))
            with self.assertRaises(ValueError):
                read_profile(path)


if __name__ == "__main__":
    unittest.main()
