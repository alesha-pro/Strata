"""Small transcript checks for grouped Hy4 two-turn inference."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_prefill_handoff import check


class HandoffTest(unittest.TestCase):
    stdout = ("READY 8192\nT 1\nT 2\nDONE 2 1024 450 50 length 1 1 0\n"
              "T 3\nT 4\nDONE 2 1282 200 55 length 1 1 1025\n")
    stderr = """HY4_FLASH_SMART_INIT resident=10
HY4_FLASH_SMART_LOAN phase=prefill
HY4_FLASH_EXPERT_MAJOR tokens=768 cold=20 active=38 weight_h2d=40
HY4_FLASH_SMART_LOAN phase=prefill
HY4_FLASH_SMART_LOAN phase=decode transition_ms=59
HY4_FLASH_EXPERT_MAJOR tokens=256 cold=2 active=4 weight_h2d=4
HY4_FLASH_DFLY_STATS rounds=1 fallbacks=0 accepted=1
HY4_FLASH_SMART_LOAN phase=prefill
HY4_FLASH_SMART_LOAN phase=decode transition_ms=12
HY4_FLASH_EXPERT_MAJOR tokens=257 cold=3 active=5 weight_h2d=6
HY4_FLASH_DFLY_STATS rounds=1 fallbacks=0 accepted=1
HY4_FLASH_SMART_STATS seed_bytes=4 prompt_d2d_bytes=21
"""

    def test_cold_then_rewind(self):
        report = check(self.stdout, self.stderr, 1024, 256, 2)
        self.assertEqual(report["turns"][0]["grouped_weight_bytes"], 44)
        self.assertEqual(report["turns"][1]["fresh"], 257)
        self.assertEqual(report["prompt_d2d_bytes"], 21)

    def test_two_ranks(self):
        trace = self.stderr.replace("SMART_LOAN", "EP_LOAN").replace("EXPERT_MAJOR", "EP_MAJOR ranks=2")
        trace = "\n".join(x for x in trace.splitlines() if not x.startswith("HY4_FLASH_SMART_"))
        self.assertEqual(check(self.stdout, trace, 1024, 256, 2, ep=True)["mode"], "EP")
        with self.assertRaises(ValueError):
            check(self.stdout, trace.replace("ranks=2", "ranks=1"), 1024, 256, 2, ep=True)

    def test_corrupt_transcripts(self):
        for old, new in [("1025", "1016"), ("1025", "1027"), ("T 1\n", ""), ("T 2", "ERR oom"),
                         ("T 4", "T 120832"), ("length", "stop"), ("READY", "READY\nREADY")]:
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                check(self.stdout.replace(old, new), self.stderr, 1024, 256, 2)
        for old, new in [("cold=20", "cold=39"), ("phase=decode", "phase=prefill"),
                         ("tokens=257", "tokens=256"), ("transition_ms=59", "transition_ms=nan"),
                         ("fallbacks=0", "fallbacks=1"), ("resident=10", "resident=0"),
                         ("rounds=1", "rounds=0"), ("SMART_STATS", "SMART_ERROR")]:
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                check(self.stdout, self.stderr.replace(old, new), 1024, 256, 2)


if __name__ == "__main__":
    unittest.main()
