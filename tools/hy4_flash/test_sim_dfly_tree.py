# SPDX-License-Identifier: MIT
import unittest

from sim_dfly_tree import audit, replay


def answer(ids):
    rows = []
    for i in range(len(ids)-2):
        slots = [(0.5, ((t, 2.), (t+10, 1.), (t+20, 0.))) for t in ids[i+1:-1][:7]]
        rows.append({"fast": list(slots), "full": slots})
    return dict(domain="fixture", ids=ids, rows=rows)


class Replay(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
