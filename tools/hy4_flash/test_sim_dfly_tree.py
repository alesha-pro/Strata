# SPDX-License-Identifier: MIT
import json
from pathlib import Path
import struct
import tempfile
import unittest

if __package__:
    from .check_dfly_head_events import events
    from .sim_dfly_tree import audit, read_capture, replay
    from .fit_dfly_tree import Suffix, calibrate, header, plan, results
else:
    from check_dfly_head_events import events
    from sim_dfly_tree import audit, read_capture, replay
    from fit_dfly_tree import Suffix, calibrate, header, plan, results


def answer(ids):
    rows = []
    for i in range(len(ids)-2):
        slots = [(0.5, ((t, 2.), (t+10, 1.), (t+20, 0.))) for t in ids[i+1:-1][:7]]
        rows.append({"fast": list(slots), "full": slots})
    return dict(domain="fixture", ids=ids, rows=rows)


class Replay(unittest.TestCase):
    def test_pair_only_matching_device_steps(self):
        log = """DFLY_GRAPH_MS pos=20 k=7 device_ms=2.125
HY4_FLASH_EP_REPLAY pos=20 rows=8 device_ms=15.7
DFLY a=20 k=7 w=8 m=3 r=2 fin=- propose=2.2ms
DFLY_GRAPH_MS pos=23 k=5 device_ms=2.111
DFLY a=23 k=5 w=6 m=6 r=5 fin=length verify=22.3
"""
        steps = events(log, 20, 10, 7, 12)
        self.assertEqual(steps[0]["verify_ms"], 15.7)
        self.assertIsNone(steps[1]["verify_ms"])
        for bad in [log.replace("rows=8", "rows=7"), log.replace("pos=23", "pos=30"),
                    log.replace("a=23", "a=21")]:
            with self.assertRaises(ValueError):
                events(bad, 20, 10, 7, 12)

    def test_capture_requires_aligned_target_and_complete_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"answer.jsonl"
            path.write_text(json.dumps(dict(domain="code", ids=[3, 4, 5], prompt=[1, 2])))
            row = struct.pack("<5i", 2, 1, 3, 1, 3072) + struct.pack("<f", 1.)*3072
            scores = struct.pack("<fififif", .8, 4, 1., 5, 0., 6, -1.)
            data = row + scores*2
            binary = path.with_suffix(".bin")
            binary.write_bytes(data)
            case, = read_capture(path)
            self.assertEqual(case["rows"][0]["rms"], 1.)
            self.assertEqual(audit(case)["top2_set"], 1)
            self.assertEqual(replay(case), 1)
            for bad in [data+b"x", struct.pack("<i", 3)+data[4:], data[:-1]]:
                binary.write_bytes(bad)
                with self.assertRaises((ValueError, struct.error)):
                    list(read_capture(path))


    def test_budget(self):
        for n in range(2, 19):
            for w in (4, 8):
                self.assertEqual(replay(answer(list(range(n))), width=w), (n-2)//w+1)

    def test_rejection_restarts_at_correction(self):
        case = answer(list(range(9)))
        case["rows"][0]["fast"][1] = (0.5, ((12, 2.), (2, 1.), (22, 0.)))
        seen = []

        def record(slots, pos):
            seen.append(pos)
            return [(p[0][0],) for _, p in slots]

        self.assertEqual(replay(case, policy=record), 2)
        self.assertEqual(seen, [0, 2])
        self.assertEqual(replay(case, "full"), 1)
        stats = audit(case)
        self.assertEqual(stats["common"], 23)
        self.assertEqual(stats["top2_set"], 23)
        self.assertEqual(stats["top1"], 22)

    def test_sibling_gets_bonus_but_no_grandchildren(self):
        case = answer(list(range(9)))
        case["rows"][0]["fast"][0] = (0.5, ((11, 2.), (1, 1.), (21, 0.)))
        seen = []

        def fork(slots, pos):
            seen.append(pos)
            return [tuple(t for t, _ in p[:2]) for _, p in slots[:3]]

        self.assertEqual(replay(case, policy=fork), 3)
        self.assertEqual(seen, [0, 2, 6])

    def test_tree_over_budget(self):
        with self.assertRaises(ValueError):
            replay(answer(list(range(9))), policy=lambda slots, pos: [(1, 2)]*4)


class Grid(unittest.TestCase):
    def test_gate_conserves_budget(self):
        slots = answer(list(range(12)))["rows"][0]["fast"]
        self.assertEqual(plan(slots, 0, layout=(2, 1), gap=1.), [(1, 11), (2,)])
        self.assertEqual(plan(slots, 0, layout=(2, 1), gap=.5), [(1,), (2,), (3,)])
        self.assertEqual(plan(slots, 0, layout=(2, 1), gap=.5, scale=[.5]*7),
                         [(1, 11), (2,)])

    def test_suffix_considers_only_committed_tokens(self):
        case = dict(prompt=list(range(20))+[0,1,2,3], ids=list(range(4, 20))+[99]*10)
        copy = Suffix(case)
        self.assertEqual(copy.next(0, 3), [5,6,7])
        self.assertEqual(copy.next(4, 3), [9,10,11])
        case["ids"][4] = 102
        copy = Suffix(case)
        self.assertEqual(copy.next(0, 3), [5,6,7])
        self.assertEqual(copy.next(4, 3), [])

    def test_no_test_leakage(self):
        dev = dict(answer(list(range(10))), prompt=[1], split="dev")
        test = dict(answer(list(range(10))), prompt=[1], split="test")
        with self.assertRaises(ValueError):
            list(results([dev], [test]))
        test["prompt"] = [2]
        self.assertEqual(calibrate([dev]), [3.]*7)
        report = list(results([dev], [test]))
        self.assertEqual(len(report), 12)
        policy = header(report)
        test["ids"] = list(range(11,21))
        self.assertEqual(header(list(results([dev], [test]))), policy)


if __name__ == "__main__":
    unittest.main()
