#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fit leaf-only DFly policies on dev. Evaluate frozen policies on other prompts."""
import argparse
from collections import defaultdict
from functools import partial
import itertools
import json
from pathlib import Path

if __package__:
    from .sim_dfly_tree import replay
else:
    from sim_dfly_tree import replay


def layouts(n):
    if not n:
        yield ()
    for size in range(1, min(n, 3)+1):
        for rest in layouts(n-size):
            yield (size,) + rest


def plan(slots, pos, *, layout, gap, scale=None):
    # Spend skipped sibling slots extending the trunk, never beyond the budget.
    left = min(len(slots), sum(layout))
    result = []
    for j, (_, p) in enumerate(slots):
        if not left:
            break
        take = min(left, layout[j] if j < len(layout) else 1)
        factor = scale[j] if scale else 1
        while take > 1 and (p[0][1]-p[take-1][1])*factor > gap:
            take -= 1
        result.append(tuple(x[0] for x in p[:take]))
        left -= take
    return result


def bucket(tokens, end):
    h = 2166136261
    for x in tokens[end-5:end]:
        h = ((h ^ x)*16777619) & 0xffffffff
    return (h ^ (h >> 16)) & 65535


class Suffix:
    """Port of DflySuffix::next. The copy is an independent linear path."""
    def __init__(self, case):
        self.tokens = case["prompt"] + case["ids"]
        self.offset = len(case["prompt"]) + 1
        self.index = defaultdict(list)
        self.end = 5
        self.start = self.issued = 0
        self.chain = []

    def next(self, pos, cap):
        n = self.offset + pos
        h = self.tokens
        used = n - self.start
        if (used != self.issued+1 or used >= len(self.chain)
                or h[self.start:n] != self.chain[:used]):
            self.start, used, self.chain = n, 0, []
            remaining = min(32, len(h)-n-1)
            if remaining >= 6 and n >= 11:
                while self.end <= n-6:
                    self.index[bucket(h, self.end)].append(self.end)
                    self.end += 1
                longest = 4
                for end in reversed(self.index[bucket(h, n)][-16:]):
                    m = 0
                    while m < min(end, 32) and h[n-m-1] == h[end-m-1]:
                        m += 1
                    if m > longest:
                        longest = m
                        self.chain = h[end:min(n, end+remaining)]
        take = min(cap, len(self.chain)-used, len(h)-n-1)
        self.issued = used+take
        return self.chain[used:self.issued]


def score(case, layout, gap, scale=None, suffix=False):
    policy = partial(plan, layout=layout, gap=gap, scale=scale)
    if not suffix:
        return replay(case, width=sum(layout)+1, policy=policy)
    copy = Suffix(case)
    pos = rounds = 0
    while pos < len(case["ids"])-1:
        cap = min(sum(layout), len(case["ids"])-2-pos)
        chain = copy.next(pos, cap) if cap else []
        slots = case["rows"][pos]["fast"][:cap] if cap else []
        choices = [(x,) for x in chain] if chain else policy(slots, pos)
        for j, candidates in enumerate(choices):
            target = case["ids"][pos+1]
            if target not in candidates:
                break
            pos += 1
            if not chain and target != slots[j][1][0][0]:
                break
        pos += 1
        rounds += 1
    return rounds


def calibrate(cases):
    # Temperature scaling on the conditional top-two distribution. Include
    # only slots whose preceding path is correct. Positive scale preserves
    # greedy IDs and can affect only allocation of sibling slots.
    import math
    rows = [[] for _ in range(7)]
    for case in cases:
        for i, row in enumerate(case["rows"]):
            for j, (_, p) in enumerate(row["fast"]):
                truth = case["ids"][i+j+1]
                if truth in (p[0][0], p[1][0]):
                    rows[j].append((p[0][1]-p[1][1], truth == p[0][0]))
                if truth != p[0][0]:
                    break

    def loss(data, s):
        return sum(math.log1p(math.exp(-s*g)) + (0 if y else s*g) for g, y in data)

    return [min((1., .25, .5, .75, 1.25, 1.5, 2., 3.), key=lambda s: loss(d, s)) for d in rows]


def fit(dev, width, suffix=False):
    scale = calibrate(dev)
    # Exhaust the specified layout/threshold grid. Prefer the uncalibrated
    # chain on ties. No test case contributes to the objective or tie break.
    grid = itertools.product([None, scale], layouts(width-1), [.25, .5, 1., 1.5, 2., 3., 1e9])
    best = {}
    for factor, layout, gap in grid:
        if max(layout) == 1 and gap != .25:
            continue
        cost = sum(score(c, layout, gap, factor, suffix) for c in dev)
        k = "scaled" if factor else "raw"
        if k not in best or cost < best[k][0]:
            best[k] = cost, layout, gap, factor
    return best


def results(dev, test):
    if (not dev or not test or any(c["split"] != "dev" for c in dev)
            or any(c["split"] != "test" for c in test)
            or {tuple(c["prompt"]) for c in dev} & {tuple(c["prompt"]) for c in test}):
        raise ValueError("need disjoint dev/test prompts")
    for width in [4, 8]:
        for suffix in [False, True]:
            arms = fit(dev, width, suffix)
            arms["chain"] = (None, (1,)*(width-1), 0, None)
            for label, (_, layout, gap, factor) in arms.items():
                row = dict(width=width, arm=label, layout=layout, gap=gap, scale=factor, suffix=suffix)
                for split, cases in [("dev", dev), ("test", test)]:
                    rounds = [score(c, layout, gap, factor, suffix) for c in cases]
                    row[split] = dict(rounds=rounds, tau=sum(len(c["ids"])-1 for c in cases)/sum(rounds))
                yield row


def header(rows):
    """Export only dev winners, never select on held-out tau."""
    lines = ["#pragma once", "namespace dfly_grid {",
             "struct Plan { int width, count, slots[7]; double gap, scale[7]; bool suffix; };"]
    for width in (4, 8):
        winner = min((row for row in rows if row["width"] == width),
                     key=lambda r: sum(r["dev"]["rounds"]))
        layout = winner["layout"]
        slots = ", ".join(map(str, layout))
        scale = ", ".join(map(str, winner["scale"] or [1.]*7))
        suffix = str(winner["suffix"]).lower()
        lines.append(f"inline constexpr Plan w{width} = {{{width}, {len(layout)}, "
                     f"{{{slots}}}, {winner['gap']}, {{{scale}}}, {suffix}}};")
    return "\n".join(lines+["}", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--header", type=Path, help="export dev winners as C++17 constants")
    args = parser.parse_args()
    rows = list(results(json.loads(args.dev.read_text()), json.loads(args.test.read_text())))
    if args.header:
        args.header.write_text(header(rows))
    for result in rows:
        print(json.dumps(result))
