#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare greedy AR and DFly2.1 full/screened heads on a resident peer build.

Use the --events build of build_dfly_trace.py and an engine that logs
HY4_FLASH_EP_REPLAY for complete peer verifier graph replays. The input
is an array of six {name, prompt, interrupt, followup} token-ID cases.
The command includes --serve but no draft options.
"""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess


def events(log, prompt, count, accepted, offered):
    """Pair device intervals only within a request at the same anchor."""
    proposals, verifies = {}, {}
    for pattern, dest in [(r"DFLY_GRAPH_MS pos=(\d+) k=(\d+) device_ms=([\d.]+)", proposals),
                          (r"HY4_FLASH_EP_REPLAY pos=(\d+) rows=(\d+) device_ms=([\d.]+)", verifies)]:
        for pos, width, duration in re.findall(pattern, log):
            if int(pos) in dest or float(duration) <= 0:
                raise ValueError("invalid graph event")
            dest[int(pos)] = (int(width), float(duration))
    steps = []
    anchor = prompt
    for match in re.finditer(r"^DFLY a=(\d+) k=(\d+) w=(\d+) m=(\d+) r=(\d+) ", log, re.M):
        pos, k, w, m, r = map(int, match.groups())
        if pos != anchor or w != k+1 or m != r+1 or m > w:
            raise ValueError("bad greedy step")
        kp, p = proposals.pop(pos, (0, None))
        wv, v = verifies.pop(pos, (w, None))
        if kp != k or wv != w:
            raise ValueError("missing proposal or mismatched event")
        steps.append(dict(pos=pos, k=k, accepted=r, propose_ms=p, verify_ms=v))
        anchor += m
    if (anchor != prompt+count-1 or accepted != count-1-len(steps) or
            sum(s["k"] for s in steps) != offered or proposals or verifies):
        raise ValueError("unpaired events or incorrect transition count")
    return steps


def collect(args, cases, arm):
    env = dict(os.environ, STRATA_HY4_FLASH_DFLY_GRAPH="1", STRATA_HY4_FLASH_DFLY_LOG="1",
               STRATA_HY4_FLASH_DFLY_PROPOSAL_GRAPH="1", STRATA_HY4_FLASH_PREFILL_PROFILE="1",
               STRATA_HY41_DFLY_Q8="1", STRATA_HY41_DFLY_FAST_HEAD=str(int(arm == "fast")),
               STRATA_HY4_FLASH_SUFFIX="0")
    flags = [] if arm == "ar" else ["--draft", "dfly", "--draft-model", args.draft, "--draft-max", "7"]
    path = args.out/(arm+".stderr")
    rows = []
    with path.open("xb") as err, subprocess.Popen(args.command+flags, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=err, text=True, env=env) as proc:
        def read():
            line = proc.stdout.readline()
            if not line or line.startswith("ERR "):
                raise RuntimeError(f"server failed {line!r}, see {path}")
            return line.split()

        def generate(prompt, n, cache, keep):
            start = path.stat().st_size
            print(f"GEN {n} temperature=0 seed=42 cache_prompt={int(cache)} ckpt={int(keep)} ignore_eos=1 "
                  + ",".join(map(str, prompt)), file=proc.stdin, flush=True)
            ids = []
            while True:
                parts = read()
                if parts[0] == "T":
                    ids.append(int(parts[1]))
                if parts[0] == "DONE":
                    break
            _, made, size, pp_ms, ms, why, accepted, offered, reused = parts
            if int(size) != len(prompt) or int(made) != len(ids) or len(ids) != n or why != "length":
                raise ValueError(parts)
            return dict(ids=ids, reused=int(reused), accepted=int(accepted), offered=int(offered),
                        prompt=len(prompt), log_start=start, log_end=path.stat().st_size,
                        host_ms=float(ms), prompt_ms=float(pp_ms))

        try:
            while read()[0] != "READY":
                pass
            generate(cases[0]["interrupt"], 12, False, False)
            for case in cases:
                first = generate(case["prompt"], 24, False, True)
                generate(case["interrupt"], 1, True, True)
                second = generate(case["prompt"]+first["ids"]+case["followup"], 24, True, True)
                expected = (len(case["prompt"])+23)//4*4
                if first["reused"] or second["reused"] != expected:
                    raise ValueError(f"bad restore in {case['name']}")
                for turn, row in enumerate([first, second], 1):
                    rows.append(dict(name=case["name"], turn=turn, **row))
                (args.out/(arm+".json")).write_text(json.dumps(rows)+"\n")
                print(arm, case["name"], second["reused"], flush=True)
        finally:
            if proc.poll() is None:
                print("QUIT", file=proc.stdin, flush=True)
    logs = path.read_text()
    if (proc.returncode or not re.search(r"HY4_FLASH_EP ranks=2 slots=20992 .*cpu=0", logs)
            or "cpu_picks=0 " not in logs or re.search(r"fallbacks=[1-9]", logs) or
            ("HY41_DFLY_FAST_HEAD type=" in logs) != (arm == "fast")):
        raise ValueError(f"unexpected engine configuration or exit, see {path}")
    return rows


def add_intervals(out, arm, rows):
    with (out/(arm+".stderr")).open("rb") as f:
        for row in rows:
            f.seek(row["log_start"])
            log = f.read(row["log_end"] - row["log_start"]).decode()
            row["steps"] = [] if arm == "ar" else events(
                log, row["prompt"], len(row["ids"]), row["accepted"], row["offered"])


def report(rows, oracle):
    hits = [sum(t == u for r, o in zip(rows, oracle) if r["turn"] == n
                for t, u in zip(r["ids"], o["ids"])) for n in [1, 2]]
    steps = [s for row in rows for s in row["steps"]]
    accepted = sum(r["accepted"] for r in rows)
    passes = len(rows)*23-accepted
    pairs = [s for s in steps if s["k"] == 7 and s["verify_ms"] is not None]
    out = dict(matches=hits, accepted=accepted, offered=sum(r["offered"] for r in rows),
               passes=passes, tau=len(rows)*23/passes, pairs_k7=len(pairs))
    if pairs:
        for key in ("propose_ms", "verify_ms"):
            v = [s[key] for s in pairs]
            out[key] = dict(mean=statistics.mean(v), median=statistics.median(v))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("draft")
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    cases = json.loads(args.cases.read_text())
    if len(cases) != 6 or not args.command:
        p.error("expected six prompts and a server command")
    args.out.mkdir()
    captured = {arm: collect(args, cases, arm) for arm in ("ar", "full", "fast")}
    results = {}
    for arm, rows in captured.items():
        add_intervals(args.out, arm, rows)
        results[arm] = report(rows, captured["ar"])
        print(arm, results[arm], flush=True)
        (args.out/"summary.json").write_text(json.dumps(results, indent=2)+"\n")
    if any(r["matches"] != [144, 144] for r in results.values()):
        raise SystemExit("target mismatch")
    if not all(results[a]["pairs_k7"] for a in ("full", "fast")):
        raise SystemExit("no paired verifier replays")
