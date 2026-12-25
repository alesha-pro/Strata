#!/usr/bin/env python3
"""Compare DFly windows without changing process, quantization or expert placement."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


def run(args):
    cases = json.loads(args.cases.read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    flags = ["--draft", "dfly", "--draft-model", str(args.draft), "--draft-max", "7",
             "--draft-window", "tree"]
    env = dict(os.environ, STRATA_HY4_FLASH_GPU_SAMPLE="1", STRATA_HY4_FLASH_DFLY_GRAPH="1",
               STRATA_HY4_FLASH_DFLY_PROPOSAL_GRAPH="1", STRATA_HY4_FLASH_OFFLOAD_STATS="1")
    env.pop("STRATA_HY4_FLASH_SUFFIX", None)  # K7 is linear. Tree and auto use the parallel lookup.
    with (args.out / "stderr").open("w") as err, (args.out / "stdout").open("w") as log:
        proc = subprocess.Popen(args.command + flags, text=True, env=env, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=err, bufsize=1)

        def read():
            line = proc.stdout.readline()
            log.write(line)
            log.flush()
            if not line or line.startswith("ERR "):
                raise RuntimeError(f"serve failed {line}, see {err.name}")
            return line.strip()

        def generate(ids, count, arm, reuse=True, keep=True):
            window, k = {"off": ("fixed", 0), "k7": ("fixed", 7), "auto": ("auto", 7),
                         "t2": ("tree", 1), "t4": ("tree", 3), "t8": ("tree", 7)}[arm]
            proc.stdin.write(f"GEN {count} temperature=0 seed=42 cache_prompt={int(reuse)} ckpt={int(keep)} "
                             f"ignore_eos=1 dfly_max={k} dfly_window={window} " + ",".join(map(str, ids)) + "\n")
            proc.stdin.flush()
            out = []
            while True:
                line = read()
                if line.startswith("T "):
                    out.append(int(line.split()[1]))
                if line.startswith("DONE "):
                    _, n, p, pp_ms, ms, why, accepted, offered, restored = line.split()
                    if len(out) != count or int(n) != count or int(p) != len(ids) or why != "length":
                        raise RuntimeError(f"incomplete generation {line}")
                    return dict(ids=out, prompt=int(p), pp_ms=float(pp_ms), ms=float(ms),
                                accepted=int(accepted), offered=int(offered), restored=int(restored))

        def batch(out, cases, arms, prefix=None):
            out.mkdir(exist_ok=True)
            warmup = args.warmup if prefix is None else 0
            if prefix is not None:
                if args.deadline and time.monotonic() >= args.deadline:
                    raise RuntimeError("time limit before long prefix")
                seed = generate(prefix, 1, "off", False)
                (out / "seed.json").write_text(json.dumps(seed) + "\n")
                print("prefix", seed["prompt"], seed["pp_ms"], flush=True)
            start = err.tell()
            results = []
            for arm in arms:
                if args.deadline and time.monotonic() >= args.deadline:
                    raise RuntimeError(f"time limit before {out.name} {arm}")
                if warmup:
                    generate(cases[0]["interrupt"], warmup, arm, False, False)
                for case in cases:
                    name = case["name"]
                    if args.deadline and time.monotonic() >= args.deadline:
                        raise RuntimeError(f"time limit before {out.name} {arm} {name}")
                    n = case.get("tokens", args.tokens)
                    prompt = case["prompt"] if prefix is None else prefix + case["prompt"]
                    first = generate(prompt, n, arm, prefix is not None)
                    if first["restored"] != (len(prefix) if prefix is not None else 0):
                        raise RuntimeError(f"{arm} {name} unexpected Turn 1 reuse {first['restored']}")
                    generate(case["interrupt"], 1, arm)
                    follow = prompt + first["ids"] + case["followup"]
                    second = generate(follow, n, arm)
                    parked = (len(prompt) + n - 1) // 4 * 4
                    if second["restored"] != parked or parked <= len(prompt):
                        raise RuntimeError(f"{arm} {name} missing parked answer, reuse {second['restored']}")
                    for turn, row in enumerate((first, second), 1):
                        results.append(dict(arm=arm, case=name, turn=turn, **row))
                    (out / "rows.json").write_text(json.dumps(results) + "\n")
                    print(arm, name, n, first["ms"], second["ms"], second["restored"], flush=True)
            with (args.out / "stderr").open("rb") as source:
                source.seek(start)
                logs = source.read().decode()
            return report(argparse.Namespace(out=out, arms=arms, warmup=warmup), results, logs)

        try:
            while not read().startswith("READY "):
                pass
            result = 0 if args.deep_only else batch(args.out, cases, args.arms)
            if args.probe_case:
                subset = [c for c in cases if c["name"] == args.probe_case]
                if len(subset) != 1:
                    raise ValueError("choose one named case for width measurements")
                result |= batch(args.out / "widths", subset, ["off", "t2", "t4", "t8"])
            if args.wrap and not args.deep_only:
                result |= batch(args.out / "wrap", json.loads(args.wrap.read_text()), args.arms)
            if args.prefix_ids:
                prefix = [int(v) for v in args.prefix_ids.read_text().strip().split(",") if v][:args.prefix_count]
                if args.prefix_count <= 0 or len(prefix) != args.prefix_count or len(prefix) % 4:
                    raise ValueError("supply a nonempty, four-aligned shared prefix with enough IDs")
                result |= batch(args.out / "long", cases, args.arms, prefix)
            if args.deep_only and args.wrap:
                result |= batch(args.out / "wrap", json.loads(args.wrap.read_text()), args.arms)
        finally:
            if proc.poll() is None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.close()
                    proc.wait(timeout=45)
                except (OSError, subprocess.TimeoutExpired):
                    proc.kill()
                    proc.wait()
            if proc.returncode:
                raise RuntimeError(f"serve exited {proc.returncode}, see {err.name}")
    return result


def report(args, rows, logs):
    if logs.count("conversation cache: restored") < len(rows) // 2:
        raise RuntimeError("missing A/B/A restore logs")
    baseline = {(r["case"], r["turn"]): r["ids"] for r in rows if r["arm"] == "off"}
    totals = {}
    checked = True
    # Every request, including a one-token evictor, ends with these counters.
    requests = re.split(r"^HY4_FLASH_OFFLOAD phase=decode [^\n]*\n", logs, flags=re.MULTILINE)[:-1]
    measured = iter(rows)
    at = 0
    for arm in args.arms:
        at += int(args.warmup > 0)
        for _ in range(len(rows) // (2 * len(args.arms))):
            for offset in (0, 2):
                row = next(measured)
                if at + offset >= len(requests):
                    raise RuntimeError("missing offload statistics")
                part = requests[at + offset]
                row["graph"] = {
                    int(w): dict(eager=int(e), captures=int(c), replays=int(r))
                    for w, e, c, r in re.findall(
                        r"HY4_FLASH_DFLY_WIDTH w=(\d+) eager=(\d+).*?captures=(\d+).*?replays=(\d+)", part)
                }
                row["costs"] = {
                    int(w): dict(steps=int(n), outputs=int(m), step_ms=float(ms))
                    for w, n, m, ms in re.findall(
                        r"HY4_FLASH_TREE_COST w=(\d+) steps=(\d+) outputs=(\d+) step_ms=([\d.]+)", part)
                }
                row["recaptures"] = sum(max(0, g["captures"] - 1) for g in row["graph"].values())
                if arm == "off":
                    continue
                if sum(sum(g.values()) for g in row["graph"].values()) != len(row["ids"]) - 1 - row["accepted"]:
                    raise RuntimeError(f"{arm} wrong number of verify rounds")
                proposal = re.search(r"HY4_FLASH_DFLY_STATS .*?propose_ms=([\d.]+)", part)
                if not proposal:
                    raise RuntimeError(f"{arm} no proposal statistics")
                row["propose_ms"] = float(proposal.group(1))
                row["proposals"] = [
                    dict(k=int(k), w=int(w), ms=float(ms))
                    for k, w, ms in re.findall(r"^DFLY a=\d+ k=(\d+) w=(\d+) .*?propose=([\d.]+)ms", part, re.MULTILINE)
                    if int(k)
                ]
                if arm != "k7":
                    packet = re.search(r"HY4_FLASH_TREE packets=(\d+) forks=(\d+) side_wins=(\d+) suffix=(\d+)", part)
                    if not packet or int(packet.group(1)) != len(row["ids"]) - 1 - row["accepted"]:
                        raise RuntimeError(f"{arm} wrong number of verdicts")
                    row.update(zip(("packets", "forks", "side_wins", "suffix"), map(int, packet.groups())))
            at += 3
    if at != len(requests):
        raise RuntimeError("request count changed")
    for row in rows:
        arm, name, turn = row["arm"], row["case"], row["turn"]
        gold = baseline[name, turn]
        exact = sum(x == y for x, y in zip(gold, row["ids"]))
        row["exact"] = exact
        row["steps"] = len(row["ids"]) - 1 - row["accepted"]
        if row["steps"] <= 0 or len(gold) != len(row["ids"]) or row["accepted"] > row["offered"]:
            raise RuntimeError("inconsistent round counts")
        if exact != len(gold):
            checked = False
            row["first_error"] = next(i for i, (x, y) in enumerate(zip(gold, row["ids"])) if x != y)
        d = totals.setdefault(arm, dict(exact=0, tokens=0, ms=0, accepted=0, offered=0, steps=0, decoded=0))
        for k in ("ms", "accepted", "offered", "exact", "steps"):
            d[k] += row[k]
        d["tokens"] += len(gold)
        d["decoded"] += len(gold) - 1
    for arm, d in totals.items():
        subset = [r for r in rows if r["arm"] == arm]
        d["recaptures_within_turn"] = sum(r["recaptures"] for r in subset)
        d["graphs"] = {}
        for row in subset:
            for w, counts in row["graph"].items():
                bucket = d["graphs"].setdefault(w, dict(captures=0, replays=0, eager=0))
                for key in bucket:
                    bucket[key] += counts[key]
        d["proposal_median_ms"] = {}
        for k in (1, 3, 7):
            times = [p["ms"] for r in subset for p in r.get("proposals", []) if p["k"] == k]
            if times:
                d["proposal_median_ms"][k] = statistics.median(times)
        d["domains"] = {}
        for name in dict.fromkeys(r["case"] for r in subset):
            pair = [r for r in subset if r["case"] == name]
            d["domains"][name] = 1000 * sum(len(r["ids"]) - 1 for r in pair) / sum(r["ms"] for r in pair)
        d["worst_tps"] = min(d["domains"].values())
        d.update(step_ms=d["ms"] / d["steps"], tau=d["decoded"] / d["steps"],
                 net_tps=d["decoded"] * 1000 / d["ms"],
                 acceptance=d["accepted"] / d["offered"] if d["offered"] else None)
    packets = [tuple(map(int, m)) for m in re.findall(
        r"HY4_FLASH_TREE packets=(\d+) forks=(\d+) side_wins=(\d+) suffix=(\d+)", logs)]
    counters = dict(zip(("packets", "forks", "side_wins", "suffix"), map(sum, zip(*packets))))
    graph = {}
    for w, captures, replays in re.findall(r"HY4_FLASH_DFLY_WIDTH w=(\d+).*?captures=(\d+).*?replays=(\d+)", logs):
        counts = graph.setdefault(w, dict(captures=0, replays=0))
        counts["captures"] += int(captures)
        counts["replays"] += int(replays)
    tree_arms = [a for a in args.arms if a not in ("off", "k7")]
    tree_rows = [r for r in rows if r["arm"] in tree_arms]
    if len(packets) != len(tree_rows) + len(tree_arms) * (args.warmup > 1):
        raise RuntimeError("missing device verdicts")
    if any(int(v) for v in re.findall(r"HY4_FLASH_DFLY_STATS .*?fallbacks=(\d+)", logs)):
        raise RuntimeError("DFly fallback")
    result = dict(exact=checked, arms=totals, tree_including_warmup=counters, graph_including_warmup=graph)
    (args.out / "rows.json").write_text(json.dumps(rows) + "\n")
    (args.out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return 0 if checked else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probe-case", help="repeat one case at fixed T=1,2,4,8 in the same process")
    parser.add_argument("--wrap", type=Path, help="additional ring-wrap cases, each with its own tokens count")
    parser.add_argument("--prefix-ids", type=Path, help="repeat paired cases after a shared real token prefix (CSV)")
    parser.add_argument("--prefix-count", type=int, default=261632, help="shared prefix length for the long panel")
    parser.add_argument("--deep-only", action="store_true",
                        help="start with the full prefix, then run the optional wrap test without short probes")
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--seconds", type=float, default=0, help="stop between cases after the given budget")
    parser.add_argument("--arms", nargs="+", default=["off", "k7", "auto"],
                        choices=["off", "t2", "t4", "t8", "k7", "auto"])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    if options.command[:1] == ["--"]:
        options.command.pop(0)
    if "off" not in options.arms or "--serve" not in options.command or len(set(options.arms)) != len(options.arms):
        parser.error("supply distinct arms including off and a plain --serve command")
    if options.deep_only and (options.probe_case or not options.prefix_ids):
        parser.error("--deep-only requires --prefix-ids and excludes --probe-case")
    options.deadline = time.monotonic() + options.seconds if options.seconds else 0
    raise SystemExit(run(options))
