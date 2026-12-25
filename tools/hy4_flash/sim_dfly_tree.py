#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Sequential greedy replay of dense schema-2 DFly captures (short contexts).

One row per possible anchor, including anchors skipped by the original draft.
The first token comes from prefill. Tau counts all subsequent tokens, including
the correction or bonus and the budget-limited final AR step, per target pass.
Branch proposals are leaves. Never extend an alternative with logits conditioned
on a different token. W=4 caps verification of the K=7 proposals at three.
"""
import argparse
import json
import math
from pathlib import Path
import struct


def read_capture(path):
    """Validate binary row alignment against independent server output."""
    with path.with_suffix(".bin").open("rb") as f:
        for line in path.read_text().splitlines():
            case = json.loads(line)
            rows = []
            for i, token in enumerate(case["ids"][:-2]):
                a, source, anchor, k, dim = struct.unpack("<5i", f.read(20))
                expected = len(case["prompt"]) + i
                if ((a, source, anchor, k, dim) !=
                        (expected, expected-1, token, min(7, len(case["ids"])-2-i), 3072)):
                    raise ValueError(f"bad anchor at {case['domain']} {i}")
                h = struct.unpack("<3072f", f.read(4*dim))
                rms = math.sqrt(sum(x*x for x in h) / dim)
                if not 0 < rms < math.inf:
                    raise ValueError("invalid hidden")
                row = {"rms": rms}
                for arm in ("full", "fast"):
                    slots = []
                    for _ in range(k):
                        conf, x, u, y, v, z, w = struct.unpack("<fififif", f.read(28))
                        if (not all(map(math.isfinite, (conf, u, v, w))) or not u >= v >= w
                                or len({x, y, z}) < 3 or min(x, y, z) < 0 or max(x, y, z) >= 120832):
                            raise ValueError("invalid top three")
                        slots.append((conf, ((x, u), (y, v), (z, w))))
                    row[arm] = slots
                rows.append(row)
            case["rows"] = rows
            yield case
        if f.read(1):
            raise ValueError("unmatched trace data")


def replay(case, arm="fast", width=8, policy=None):
    ids = case["ids"]
    pos = rounds = 0
    while pos < len(ids)-1:
        slots = case["rows"][pos][arm][:width-1] if pos < len(ids)-2 else []
        plan = policy(slots, pos) if policy else [(p[0][0],) for _, p in slots]
        if sum(map(len, plan)) > width-1 or len(plan) > len(slots):
            raise ValueError("proposal exceeds verification budget")
        accepted = 0
        for j, candidates in enumerate(plan):
            target = ids[pos+j+1]
            if target not in candidates:
                break
            accepted += 1
            if target != slots[j][1][0][0]:
                break  # sibling leaf gets its own target bonus
        pos += accepted + 1
        rounds += 1
    return rounds


def audit(case):
    # Compare shortlist coverage only until a different previous prediction
    # changes the correction. Replay above uses each chain in its entirety.
    common = top1 = pair = 0
    for row in case["rows"]:
        for (_, exact), (_, screened) in zip(row["full"], row["fast"]):
            common += 1
            pair += {p[0] for p in exact[:2]} == {p[0] for p in screened[:2]}
            if exact[0][0] != screened[0][0]:
                break
            top1 += 1
    return dict(domain=case["domain"], tokens=len(case["ids"]), common=common, top1=top1,
                top2_set=pair, **{arm: replay(case, arm) for arm in ("full", "fast")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--compact", type=Path, help="save all candidates without hidden vectors")
    args = parser.parse_args()
    cases = list(read_capture(args.capture))
    if not cases:
        parser.error("no complete answers")
    for case in cases:
        result = audit(case)
        for arm in ("full", "fast"):
            result[arm + "_tau"] = (result["tokens"]-1) / result[arm]
        print(json.dumps(result))
    if args.compact:
        args.compact.write_text(json.dumps(cases, separators=(",", ":")))


if __name__ == "__main__":
    main()
