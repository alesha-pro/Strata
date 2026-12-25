#!/usr/bin/env python3
"""Check a two-turn Hy4 --serve transcript with grouped prefill and DFly.

The second request must append the entire first reply and a known suffix.
Capture stdout and stderr separately, with OFFLOAD_STATS enabled. This
checks execution coverage and reuse, not the quality of generated text.
"""

import argparse
import json
import math
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(stdout, stderr, prompt, suffix, new, ep=False):
    require(prompt >= 256 and suffix >= 256 and new >= 2, "need two grouped prompts and a decode")
    ready = 0
    turns = []
    emitted = 0
    for line in stdout.splitlines():
        if line.startswith("ERR "):
            raise ValueError(line)
        if line == "READY" or line.startswith("READY "):
            ready += 1
        elif line.startswith("T "):
            require(ready == 1 and 0 <= int(line.split()[1]) < 120832, "invalid token")
            emitted += 1
        elif line.startswith("DONE "):
            row = line.split()
            require(len(row) >= 9 and row[5] == "length" and int(row[1]) == new == emitted,
                    "short or incomplete generation")
            turns.append((int(row[2]), int(row[8]), float(row[3]), float(row[4])))
            emitted = 0
    require(ready == 1 and len(turns) == 2 and not emitted, "expected one session and two completed turns")
    require(turns[0][:2] == (prompt, 0), "first turn was not a cold prompt")
    require(turns[1][0] == prompt + new + suffix, "second request length mismatch")
    # DFly can leave the last speculative window outside the checkpoint.
    require(0 <= prompt + new - turns[1][1] <= 8, "wrong prefix reuse on turn two")

    mode = "EP" if ep else "SMART"
    major = "EP_MAJOR" if ep else "EXPERT_MAJOR"
    grouped = []
    returns = []
    spec = []
    cache = []
    restored = {}
    opened = False
    for line in stderr.splitlines():
        if not line.startswith("HY4_FLASH_"):
            continue
        tag, *items = line.split()
        values = dict(x.split("=", 1) for x in items if "=" in x)
        if tag == "HY4_FLASH_" + mode + "_LOAN":
            if values["phase"] == "prefill":
                require(len(returns) == len(spec), "prefill reopened before decode")
                opened = True
            else:
                require(opened and values["phase"] == "decode", "unpaired loan return")
                returns.append(float(values["transition_ms"]))
                opened = False
        elif tag == "HY4_FLASH_" + major:
            if ep:
                require(int(values["ranks"]) == 2, "expected two EP ranks")
            else:
                require(0 <= int(values["cold"]) <= int(values["active"]), "invalid routed counts")
            grouped.append((int(values["tokens"]), int(values["weight_h2d"])))
        elif tag == "HY4_FLASH_DFLY_STATS":
            require(not opened and len(returns) == len(spec) + 1, "missing return before decode")
            require(int(values["fallbacks"]) == 0 and int(values["rounds"]) > 0, "DFly bypass or fallback")
            spec.append(int(values["accepted"]))
        elif tag == "HY4_FLASH_SMART_STATS" and "prompt_d2d_bytes" in values:
            restored = dict(prompt_d2d_bytes=int(values["prompt_d2d_bytes"]), seed_bytes=int(values["seed_bytes"]))
        elif tag == "HY4_FLASH_SMART_INIT":
            cache.append(int(values["resident"]))
        elif tag == "HY4_FLASH_SMART_ERROR":
            raise ValueError(line)
    require(not opened and len(returns) == len(spec) == 2, "missing handoff or speculative pass")
    require(ep or (len(cache) == 1 and cache[0] > 0), "missing or recreated SmartCache")
    require(all(math.isfinite(t) and t >= 0 for t in returns), "invalid transition time")
    results = []
    for (length, reused, prefill_ms, decode_ms), transition, accepted in zip(turns, returns, spec):
        require(all(math.isfinite(t) and t > 0 for t in (prefill_ms, decode_ms)), "invalid elapsed time")
        fresh = length - reused
        rows = traffic = 0
        while grouped and rows < fresh:
            n, count = grouped.pop(0)
            require(n > 0 and count >= 0, "invalid group size or traffic")
            rows += n
            traffic += count
        require(rows == fresh, "ungrouped or missing prompt rows")
        results.append(dict(fresh=fresh, reused=reused, transition_ms=transition, accepted=accepted,
                            grouped_weight_bytes=traffic, prefill_tok_s=1000 * fresh / prefill_ms,
                            decode_tok_s=1000 * new / decode_ms))
    require(not grouped, "extra grouped prompt")
    return dict(mode=mode, resident=cache[0] if cache else None, turns=results, **restored)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stdout", type=Path)
    parser.add_argument("stderr", type=Path)
    parser.add_argument("--prompt", type=int, default=262144)
    parser.add_argument("--suffix", type=int, default=256)
    parser.add_argument("--new", type=int, default=448)
    parser.add_argument("--ep", action="store_true")
    parser.add_argument("--max-transition-ms", type=float)
    args = parser.parse_args()
    try:
        result = check(args.stdout.read_text(), args.stderr.read_text(), args.prompt, args.suffix, args.new, args.ep)
        print(json.dumps(result, indent=2))
        if args.max_transition_ms is not None:
            require(all(row["transition_ms"] < args.max_transition_ms for row in result["turns"]),
                    "handoff exceeded the requested time")
    except (KeyError, IndexError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
