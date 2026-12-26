import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .profile_diff import markdown
else:
    from profile_diff import markdown


class ProfileDiffTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b = (Path(tmp.name) / name for name in ("a", "b"))
        self.row = dict(rows=8, mode="replay", stage="projection", calls=8,
                        us=4000, mean_us=500, logical_flops=4000000000, tflops=1)

    def report(self, path, *rows, errors=0):
        path.write_text(json.dumps(dict(version=1, errors=errors, stages=rows)))

    def diff(self, **kwargs):
        return "\n".join(markdown(self.a, self.b, **kwargs))

    def test_different_pass_counts(self):
        self.report(self.a, dict(self.row, steps=2, nodes=12))
        self.report(self.b, dict(self.row, steps=4, nodes=20))
        out = self.diff()
        self.assertIn("2.000 / 1.000", out)
        self.assertIn("6.000 / 5.000", out)
        self.assertIn("2.000x/step", out)

    def test_legacy_and_unpaired(self):
        self.report(self.a, self.row, dict(self.row, stage="removed"))
        self.report(self.b, self.row, dict(self.row, mode="eager"))
        self.assertIn("1.000x/call", self.diff())
        out = self.diff(rows=8, mode="replay", before_steps=2, after_steps=4)
        self.assertIn("2.000x/step", out)
        self.assertIn("removed | 4000.000 / -", out)
        self.assertNotIn("eager", out)
        with self.assertRaises(ValueError):
            self.diff(before_steps=2)

    def test_invalid(self):
        self.report(self.a, self.row)
        for extra in (dict(steps=0), dict(nodes=-1), dict(us=-1), dict(tflops=float("nan"))):
            self.report(self.b, dict(self.row, **extra))
            with self.assertRaises(ValueError):
                self.diff()
        self.report(self.b, self.row, self.row)
        with self.assertRaises(ValueError):
            self.diff()
        self.report(self.b, self.row, errors=1)
        with self.assertRaises(ValueError):
            self.diff()


if __name__ == "__main__":
    unittest.main()
