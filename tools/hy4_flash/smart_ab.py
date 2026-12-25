#!/usr/bin/env python3
"""Collect answer counts or compare plain and smart greedy decode on one Hy4.1 build.

Run under the machine's GPU reservation. Use disjoint prompt sets for profiling
and evaluation. This focused comparison does not replace a quality benchmark.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def calibration(model):
    """Small, reproducible fallback when no application-specific answer profile exists."""
    terminal = Path(__file__).resolve().parents[2] / "terminal"
    sys.path[:0] = [str(terminal), str(terminal / "tools")]
    from gguf_reader import GGUFFile
    from serve.frontend import ChatTemplate
    from strata_tokenizer import Tokenizer

    tok = Tokenizer.from_gguf(model)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "chat_template.jinja"
        path.write_text(GGUFFile(model).metadata["tokenizer.chat_template"], encoding="utf-8")
        template = ChatTemplate(path)
    weather = {"type": "function", "function": {
        "name": "get_forecast", "description": "Return the next three days of weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    questions = {
        "code": "Implement a Python generator merging sorted log streams by timestamp. Include a tie test.",
        "en": "Explain to a new gardener why a raised bed dries faster than the soil around it.",
        "ru": "Объясни школьнику, как работает шлюз на реке и зачем ему две пары ворот.",
        "zh": "给新同事写一封中文邮件，解释如何在不打断工作的情况下安排团队会议。",
        "reasoning": "A box has 4 red, 5 blue and 3 green marbles. Prove the minimum draws that guarantee two pairs of different colors.",
        "tool": "Use the forecast tool to check whether I should bring rain gear to Kyoto tomorrow.",
    }
    result = []
    for label, question in questions.items():
        text = template.render([{"role": "user", "content": question}],
                               tools=[weather] if label == "tool" else None,
                               enable_thinking=label == "reasoning")
        ids = tok.encode(text, parse_special=True)
        if tok.decode(ids) != text:
            raise ValueError(f"tokenizer round trip failed: {label}")
        result.append((label, ids))
    return result


def prompt(path):
    ids = [int(t) for t in path.read_text().replace(",", " ").split()]
    if not ids or min(ids) < 0 or max(ids) >= 120832:
        raise ValueError(f"invalid prompt in {path}")
    return ids


def receive(proc, marker):
    tokens = []
    for line in proc.stdout:
        if line.startswith("ERR "):
            raise RuntimeError(line.strip())
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        if line.startswith(marker + " "):
            return line.split(), tokens
    raise RuntimeError(f"missing {marker}, process status {proc.wait()}")


def fields(line):
    return dict(word.split("=", 1) for word in line.split() if "=" in word)


def measured_totals(replies):
    """DONE charges the first output to the prompt, not the decode loop."""
    prompt_ms = sum(r["prompt_ms"] for r in replies)
    decode_ms = sum(r["decode_ms"] for r in replies)
    outputs = sum(len(r["ids"]) for r in replies)
    hits = sum(r["hits"] for r in replies)
    misses = sum(r["misses"] for r in replies)
    return dict(prompt_ms=prompt_ms, decode_ms=decode_ms, outputs=outputs, hits=hits, misses=misses,
                hit_ratio=hits / (hits + misses) if hits + misses else None,
                tok_s=1000 * (outputs - len(replies)) / decode_ms,
                request_tok_s=1000 * outputs / (prompt_ms + decode_ms))


def first_difference(a, b):
    """One-based output position, including the first output from prefill."""
    for pos, (x, y) in enumerate(zip(a, b), 1):
        if x != y:
            return pos
    return None if len(a) == len(b) else min(len(a), len(b)) + 1


def arm(args, tag, prompts):
    smart = tag != "off"
    cmd = [str(args.engine.resolve()), "--model", str(args.model), "--hy41-direct",
           "--serve", "--context", str(args.context), "--expert-vram", str(args.expert_vram)]
    if args.scales:
        cmd += ["--hy41-scales", str(args.scales)]
    # Do not inherit an unrelated speculator, profiler, or CPU split.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("STRATA_HY4_FLASH_", "STRATA_HY41_", "STRATA_HY4_EXPERTNET_"))}
    cfg = {"OFFLOAD_STATS": "1", "PREFILL_OFFLOAD_MMQ": str(args.prefill_slots), "SMART_CACHE": str(int(smart))}
    if smart:
        cfg.update(WINDOW_GRAPH="1", CPU_WORKERS=str(args.workers), SMART_MIN_PICKS=str(args.min_picks),
                   SMART_MOVES=str(args.moves), SMART_PIN_PCT=str(args.pin_pct),
                   SMART_LOCKED_RAM=str(int(args.locked_ram)), SMART_FREEZE=str(int(args.freeze)))
        if args.peer_gib:
            cmd += ["--hy4-peer-device", "1"]
            cfg["SMART_PEER_GIB"] = str(args.peer_gib)
        if args.prefill_hits:
            cfg["PREFILL_RESIDENT_MMQ"] = "1"
        if args.profile:
            cfg["SMART_PROFILE"] = str(args.profile)
        if args.collect:
            cfg["SMART_SAVE_PROFILE"] = str(args.out / "answer_counts.txt")
    env["STRATA_HY41_ENGRAM_SHARD"] = str(args.engram_shard)
    env.update({"STRATA_HY4_FLASH_" + name: val for name, val in cfg.items()})
    log = args.out / (tag + ".log")
    replies = []
    with log.open("x") as stderr, subprocess.Popen(
            cmd, text=True, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr) as proc:
        try:
            receive(proc, "READY")
            for file, ids in prompts:
                line = f"GEN {args.new} temperature=0 cache_prompt=1 ignore_eos={int(not args.collect)} "
                proc.stdin.write(line + ",".join(map(str, ids)) + "\n")
                proc.stdin.flush()
                done, tokens = receive(proc, "DONE")
                valid = len(done) >= 9 and ((done[5] == "length" and len(tokens) == args.new) or
                                           (args.collect and done[5] == "stop" and 0 < len(tokens) <= args.new))
                if (not valid or int(done[1]) != len(tokens) or int(done[2]) != len(ids)
                        or (len(tokens) > 1 and float(done[4]) <= 0)):
                    raise RuntimeError(f"invalid or short generation: {done}")
                replies.append(dict(prompt=str(file), ids=tokens, prompt_ms=float(done[3]),
                                    decode_ms=float(done[4]), reused=int(done[8])))
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=60):
                raise RuntimeError(f"engine exited with status {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.terminate()
    lines = log.read_text(errors="replace").splitlines()
    decode = [fields(s) for s in lines if s.startswith("HY4_FLASH_OFFLOAD phase=decode ")]
    stats = [fields(s) for s in lines if s.startswith("HY4_FLASH_SMART_STATS ")]
    if len(decode) != len(replies) or len(stats) != int(smart):
        raise RuntimeError(f"missing telemetry or wrong execution mode in {log}")
    for reply, row in zip(replies, decode):
        hits, misses = int(row["hits"]), int(row["misses"])
        rows = len(reply["ids"]) - 1
        if int(row["rows"]) != rows:
            raise RuntimeError("expected greedy decoding, excluding the first token from the prompt")
        if smart and (int(row["entries"]) != rows * 41 * 16 or hits + misses != rows * 41 * 16):
            raise RuntimeError("incomplete smart coverage; check for eager fallback")
        reply.update(hits=hits, misses=misses)
    picks = sum(len(r["ids"]) - 1 for r in replies) * 41 * 16
    if smart and (int(stats[0]["picks"]) != picks or
                  int(stats[0]["hits"]) != sum(r["hits"] for r in replies)):
        raise RuntimeError("smart counts include prompt rows or missed answer rows")
    if args.collect:
        counts = (args.out / "answer_counts.txt").read_text().splitlines()
        if sum(int(s.split()[2]) for s in counts) != picks:
            raise RuntimeError("incomplete answer profile")
    measured = replies[int(bool(args.warmup)):]
    result = dict(command=cmd, settings=cfg, replies=replies, totals=stats[0] if smart else {},
                  captures=sum(s.startswith("HY4_FLASH_WINDOW_GRAPH captured ") for s in lines),
                  measured_rows=sum(len(r["ids"]) - 1 for r in measured))
    if not args.fixture and not args.collect:
        result.update(measured_totals(measured))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "model", "engram-shard", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--scales", type=Path)
    ap.add_argument("--ids", type=Path, nargs="+", help="one file per prompt; --collect defaults to six chat tasks")
    ap.add_argument("--warmup", type=Path, help="unscored prompt for graph capture and startup")
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--expert-vram", type=float, default=15.5)
    ap.add_argument("--prefill-slots", type=int, default=0, help="64 with mixed-stride prompt staging support")
    ap.add_argument("--prefill-hits", action="store_true", help="reuse committed primary slots during later prompts")
    ap.add_argument("--peer-gib", type=int, default=0, help="smart cache on CUDA device 1")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--min-picks", type=int, default=2)
    ap.add_argument("--moves", type=int, default=8)
    ap.add_argument("--pin-pct", type=int, default=50)
    ap.add_argument("--locked-ram", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--fixture", action="store_true", help="sparse smoke only; suppress performance metrics")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--profile", type=Path)
    mode.add_argument("--collect", action="store_true", help="write answer_counts.txt instead of A/B")
    args = ap.parse_args()
    if args.collect and args.warmup:
        ap.error("a warmup would leak into the profile")
    if not args.ids and not args.collect:
        ap.error("provide evaluation prompts with --ids")
    if args.prefill_hits and args.prefill_slots < 1:
        ap.error("--prefill-hits requires --prefill-slots")
    for path in filter(None, (args.model, args.engram_shard, args.scales)):
        info = path.stat()
        if not path.is_file() or ".incomplete" in str(path.resolve()) or not info.st_size:
            ap.error(f"unavailable weight file: {path}")
        if not args.fixture and getattr(info, "st_blocks", info.st_size) * 512 < info.st_size:
            ap.error("sparse weights require --fixture")
    files = ([args.warmup] if args.warmup else []) + (args.ids or [])
    prompts = [(f, prompt(f)) for f in files] if files else calibration(args.model)
    if args.new < 2 or any(len(ids) + args.new > args.context for _, ids in prompts):
        ap.error("need at least two outputs and enough context")
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(fixture=args.fixture, warmup=bool(args.warmup), engram=str(args.engram_shard))
    for tag in (["collect"] if args.collect else ["off", "on"]):
        result = report[tag] = arm(args, tag, prompts)
        print(tag, json.dumps({k: v for k, v in result.items() if k not in ("replies", "command", "settings")}),
              flush=True)
    if not args.collect:
        differences = [first_difference(a["ids"], b["ids"]) for a, b in
                       zip(report["off"]["replies"], report["on"]["replies"])]
        report["exact_greedy"] = not any(differences)
        report["measured_first_difference"] = differences[int(report["warmup"]):]
        print("exact_greedy", report["exact_greedy"], "measured_first_difference", report["measured_first_difference"])
    (args.out / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
