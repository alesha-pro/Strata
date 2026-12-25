#!/usr/bin/env python3
"""Gate greedy DFly arms on identical token IDs before reporting decode throughput.

Pass bare engine argv after -- (including --serve, model, context and a fixed
expert budget). Input is a JSON list of tokenized dialogs. Each has 'prompt',
'interrupt' (an unrelated conversation) and 'followup' (tokens after answer 1,
including any turn delimiters and tool result). Use a new output directory.
"""
import argparse
import json
import os
from pathlib import Path
import queue
import random
import re
import subprocess
import threading


def target_replayed(stderr, width):
    # Separate graph caches exist for each width and sparse-indexer mode.
    # Both the persistent and DFly verifier paths execute the full target.
    captured = set()
    for path, event, rows, engaged in re.findall(
            r"HY4_FLASH_(DFLY|PERSISTENT)_GRAPH (captured T|replay w)=(\d+) "
            r"(?:engaged=([01])\b|carry=\d+\b)", stderr):
        if int(rows) != width:
            continue
        if event == "captured T":
            captured.add((path, engaged))
        # Old DFly captures logged only the carry. Replay still identifies
        # the indexer mode. Persistent captures always report both.
        elif engaged and ((path, engaged) in captured or (path == "DFLY" and (path, "") in captured)):
            return True
    return False


def run(args, label, flags, extra, cases):
    warmup = getattr(args, "warmup", 0)
    env = os.environ.copy()
    for key in ("DFLY_K_SEQ", "DFLY_KV_SEQ", "MTP_P_MIN", "DFLY_GATE", "DEVICE_CONTINUE", "DEVICE_LOOP",
                "DEVICE_ACCEPT", "SUFFIX", "MTP_GRAPH", "DFLY_PROPOSAL_GRAPH"):
        env.pop("STRATA_HY4_FLASH_" + key, None)
    env.update(extra)
    results = []
    responses = queue.Queue()
    with (args.out / f"{label}.stderr").open("w") as err, (args.out / f"{label}.stdout").open("w") as log:
        proc = subprocess.Popen(args.command + flags, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=err, text=True, bufsize=1, env=env)

        def pump():
            for line in proc.stdout:
                log.write(line)
                log.flush()
                responses.put(line.strip())
            responses.put(None)

        def read():
            line = responses.get(timeout=args.timeout)
            if line is None or line.startswith("ERR "):
                raise RuntimeError(f"{label} failed ({line}), see {err.name}")
            return line

        def generate(prompt, count, keep=True):
            proc.stdin.write(f"GEN {count} temperature=0 seed=42 cache_prompt={int(keep)} ckpt={int(keep)} ignore_eos=1 " +
                             ",".join(map(str, prompt)) + "\n")
            proc.stdin.flush()
            ids = []
            while True:
                line = read()
                if line.startswith("T "):
                    ids.append(int(line.split()[1]))
                elif line.startswith("DONE "):
                    _, n, p, _, ms, finish, accepted, offered, reuse = line.split()
                    if len(ids) != count or int(n) != count or int(p) != len(prompt) or finish != "length":
                        raise RuntimeError(f"{label} incomplete {line}")
                    return dict(ids=ids, ms=float(ms), accepted=int(accepted), offered=int(offered), reuse=int(reuse))

        thread = threading.Thread(target=pump, daemon=True)
        thread.start()
        try:
            while not read().startswith("READY "):
                pass
            if warmup:
                generate(cases[0]["interrupt"], warmup, keep=False)
            for case in cases:
                first = generate(case["prompt"], args.tokens)
                generate(case["interrupt"], 1)
                follow = case["prompt"] + first["ids"] + case["followup"]
                second = generate(follow, args.tokens)
                if second["reuse"] <= len(case["prompt"]) or second["reuse"] % 4:
                    raise RuntimeError(f"{label} did not restore answer 1 from a parked session")
                results.extend([first, second])
                (args.out / f"{label}.json").write_text(json.dumps(results) + "\n")
        finally:
            if proc.poll() is None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.close()
                    # A multi-card process can spend tens of seconds releasing
                    # mapped expert planes. Teardown is outside decode timing.
                    proc.wait(timeout=min(args.timeout, 180))
                except (OSError, subprocess.TimeoutExpired):
                    proc.kill()
                    proc.wait()
            thread.join(timeout=10)
            if proc.returncode:
                raise RuntimeError(f"{label} exited {proc.returncode}, see {err.name}")
    stderr = Path(err.name).read_text()
    if stderr.count("conversation cache: restored") < len(cases):
        raise RuntimeError(f"{label} missing A/B/A restoration evidence")
    if flags:
        if label == "suffix" or label.startswith("mtp"):
            kind = "LOOKUP" if label == "suffix" else "MTP"
            stats = [(*s, 0, 0) for s in re.findall(
                rf"HY4_FLASH_{kind}_STATS windows=(\d+) accepted=(\d+) offered=(\d+)", stderr)]
            graph = "HY4_FLASH_MTP_GRAPH captured" if kind == "MTP" else None
        else:
            kind = "DFLY"
            stats = re.findall(r"HY4_FLASH_DFLY_STATS rounds=(\d+) accepted=(\d+) offered=(\d+) "
                               r"one_row=(\d+) fallbacks=(\d+)", stderr)
            graph = "HY4_FLASH_DFLY_PROPOSAL_GRAPH captured"
        if len(stats) != 3 * len(cases) + bool(warmup) or any(int(s[4]) for s in stats):
            raise RuntimeError(f"{label} missing stats or neural failure")
        if graph and graph not in stderr:
            raise RuntimeError(f"{label} graph inactive")
        if kind == "DFLY" and args.require_verify_replay:
            width = args.require_verify_replay
            # Proposal graphs run on the drafter alone. Demand a launch of an
            # already instantiated target graph at the requested width.
            if not target_replayed(stderr, width):
                raise RuntimeError(f"{label} missing target graph capture and replay at width {width}")
        if warmup:
            stats = stats[1:]
            # The graph may have been captured on warmup, but a suffix hit
            # there cannot substitute for a measured hybrid round.
            stderr = stderr.split(f"HY4_FLASH_{kind}_STATS ", 1)[1]
        if label.endswith("hybrid") and "HY4_FLASH_SUFFIX rounds=" not in stderr:
            raise RuntimeError("no suffix hits, include a repeated edit")
        for row, stat in zip(results, (s for i, s in enumerate(stats) if i % 3 != 1)):
            steps, accepted, offered, single, _ = map(int, stat)
            if (accepted, offered) != (row["accepted"], row["offered"]) or offered < accepted:
                raise RuntimeError(f"{label} inconsistent acceptance counts")
            row["steps"] = steps + single
            if row["steps"] + accepted != len(row["ids"]) - 1:
                raise RuntimeError(f"{label} inconsistent step accounting")
        for turn in (0, 1):
            if not any(r["offered"] > r["accepted"] for r in results[turn::2]):
                raise RuntimeError(f"{label} missing rejection coverage on turn {turn + 1}")
    if label.startswith("tree") or label == "auto":
        packets = re.findall(r"HY4_FLASH_TREE packets=(\d+) forks=(\d+) side_wins=(\d+) suffix=(\d+)", stderr)
        if warmup > 1:
            packets = packets[1:]
        if len(packets) != len(results) or any(int(p[0]) != r["steps"] for p, r in zip(packets, results)):
            raise RuntimeError(f"{label} missing device commit packets")
        for row, counts in zip(results, packets):
            row.update(zip(("packets", "forks", "side_wins", "suffix"), map(int, counts)))
    (args.out / f"{label}.json").write_text(json.dumps(results) + "\n")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--nextn", action="store_true", help="include MTP on targets that have a NextN block")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=400)
    parser.add_argument("--warmup", type=int, default=0, help="unmeasured tokens on the interrupt prompt")
    parser.add_argument("--arm", action="append", help="repeat to select contenders, always including the baseline")
    parser.add_argument("--require-verify-replay", type=int, choices=range(1, 9), metavar="ROWS",
                        help="require each DFly arm to capture and replay a target graph with ROWS inputs")
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] == ["--"]:
        args.command.pop(0)
    if "--serve" not in args.command or "--draft" in args.command or "--mtp" in args.command:
        parser.error("pass the plain --serve command after --")
    cases = json.loads(args.cases.read_text())
    if not cases or args.tokens < 16:
        parser.error("need at least one dialog and 16 generated tokens")
    if args.warmup < 0:
        parser.error("warmup must be nonnegative")
    for case in cases:
        for key in ("prompt", "interrupt", "followup"):
            if not case[key] or not all(type(t) is int and t >= 0 for t in case[key]):
                parser.error(f"invalid {key} token IDs")
        if case["prompt"] == case["interrupt"]:
            parser.error("interrupt should use an unrelated prompt")
    lookup = {"STRATA_HY4_FLASH_SUFFIX": "1"}
    arms = [("off", [], {}), ("suffix", ["--draft", "suffix", "--draft-tokens", "7"], lookup)]
    if args.nextn:
        mtp = ["--mtp", "--draft-tokens"]
        mg = {"STRATA_HY4_FLASH_MTP_GRAPH": "1"}
        for k in range(1, 5):
            arms.append((f"mtp{k}", mtp + [str(k)], mg))
        for floor in ("0.35", "0.50", "0.65"):
            arms.append((f"mtp_p{floor}", mtp + ["4"], {**mg, "STRATA_HY4_FLASH_MTP_P_MIN": floor}))
        arms.append(("mtp_hybrid", mtp + ["2"], {**mg, **lookup}))
    graph = {"STRATA_HY4_FLASH_DFLY_PROPOSAL_GRAPH": "1"}
    draft = ["--draft", "dfly", "--draft-model", str(args.draft.resolve()), "--draft-max"]
    if args.arm:
        arms.append(("auto", draft + ["7", "--draft-window", "auto"], {**graph, **lookup}))
        for k in (1, 3, 7):
            arms.append((f"tree{k}", draft + [str(k), "--draft-window", "tree"], {**graph, **lookup}))
    for k in range(2, 8):
        arms.append((f"k{k}", draft + [str(k)], graph))
    for k in (3, 4, 7):
        arms.append((f"live{k}", draft + [str(k), "--draft-window", "confidence"],
                     {**graph, **lookup, "STRATA_HY4_FLASH_DFLY_GATE": "live=1,p_min=0.25"}))
    for floor in ("0.35", "0.50", "0.65"):
        arms.append((f"p{floor}", draft + ["7", "--draft-window", "confidence"],
                     {**graph, "STRATA_HY4_FLASH_DFLY_GATE": f"p_min={floor}"}))
    arms.append(("hybrid", draft + ["7"], {**graph, **lookup}))
    if args.arm:
        names = {name for name, _, _ in arms} - {"off"}
        if not set(args.arm) <= names:
            parser.error("choose --arm from " + ", ".join(sorted(names)))
        arms = [arm for arm in arms if arm[0] == "off" or arm[0] in args.arm]
    args.out.mkdir(parents=True, exist_ok=False)
    random.Random(args.seed).shuffle(arms)
    (args.out / "order.json").write_text(json.dumps(arms) + "\n")
    runs = {name: run(args, name, flags, env, cases) for name, flags, env in arms}
    report = {}
    for name, rows in runs.items():
        for i, (ref, row) in enumerate(zip(runs["off"], rows)):
            if ref["ids"] != row["ids"]:
                at = next(j for j, pair in enumerate(zip(ref["ids"], row["ids"])) if pair[0] != pair[1])
                raise RuntimeError(f"{name} case {i // 2} turn {i % 2 + 1} differs at token {at}")
        ms = sum(row["ms"] for row in rows)
        steps = sum(row.get("steps", args.tokens - 1) for row in rows)
        offered = sum(row["offered"] for row in rows)
        accepted = sum(row["accepted"] for row in rows)
        report[name] = dict(accepted=accepted, offered=offered, acceptance=accepted / offered if offered else None,
                            accepted_per_ms=accepted / ms,
                            tau=(steps + accepted) / steps, step_ms=ms / steps,
                            net_tps=1000 * len(rows) * (args.tokens - 1) / ms)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    winners = {key: max(report, key=lambda name: report[name][key])
               for key in ("accepted_per_ms", "net_tps")}
    if not any(row["accepted"] for row in report.values()):
        winners["accepted_per_ms"] = None
    (args.out / "selection.json").write_text(json.dumps(dict(seed=args.seed, warmup=args.warmup,
                                                            winners=winners), indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
