"""Small format and protocol checks. No model or GPU required."""
import hashlib
import io
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_basalt as basalt  # noqa: E402
from hy41_smoke import check_answer  # noqa: E402


class Hy41(unittest.TestCase):
    def test_directory_and_checksums(self):
        payload = b"123456"
        with tempfile.TemporaryFile() as f:
            f.write(struct.pack("<8sIIQ40x", b"BASALTMF", 2, 1, 192 + len(payload)))
            f.write(struct.pack("<64sQQ32s16x", b"meta", 192, len(payload), hashlib.sha256(payload).digest()))
            f.write(payload)
            f.seek(0)
            section = basalt.directory(f)["meta"]
            self.assertEqual(b"".join(basalt.chunks(f, section, 4)), payload)
            f.seek(192)
            f.write(b"X")
            with self.assertRaisesRegex(ValueError, "checksum"):
                list(basalt.chunks(f, section))
            f.truncate(195)
            with self.assertRaisesRegex(ValueError, "truncated"):
                list(basalt.chunks(f, section))
            f.seek(0)
            with self.assertRaisesRegex(ValueError, "complete"):
                basalt.directory(f)

    def test_two_layers_three_roles(self):
        buf = io.BytesIO()
        buf.write(b"prefix")
        basalt.transpose_experts(buf, [b"aabbcc", b"ddeeff", b"gghhii", b"jjkkll"], 2, count=2)
        self.assertEqual(buf.getvalue(), b"prefixaaddbbeeccffggjjhhkkiill")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            basalt.transpose_experts(buf, [b"aa"], 2, count=2)

    def test_two_turn_gate(self):
        first = "DONE 2 34 120 20 stop 0 0 0"
        second = "DONE 3 56 60 18 stop 0 0 34"
        self.assertTrue(check_answer("Paris.", "Paris", first))
        self.assertTrue(check_answer("The Seine", "Seine", second))
        self.assertFalse(check_answer("Seine", "Seine", first))
        self.assertFalse(check_answer("Not Paris", "Paris", first))
        self.assertFalse(check_answer("Paris", "Paris", first.replace("stop", "nonfinite")))
        self.assertFalse(check_answer("Seine", "Seine", second.replace("stop", "length")))


if __name__ == "__main__":
    unittest.main()
