#!/usr/bin/env python3
"""Two greedy turns on one Hy4.1 process with the GGUF's own tokenizer and template."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

TERMINAL = Path(__file__).resolve().parents[2] / "terminal"
sys.path[:0] = [str(TERMINAL), str(TERMINAL / "tools")]
from gguf_reader import GGUFFile  # noqa: E402
from strata_tokenizer import Tokenizer  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402


def receive(p, marker):
    result = []
    for line in p.stdout:
        if line.startswith("ERR"):
            raise RuntimeError(line.strip())
        if line.startswith("T "):
            result.append(int(line.split()[1]))
        if line.startswith(marker + " "):
            return result, line.strip()
    raise RuntimeError(f"engine exited before {marker}, status {p.wait()}")


def check_answer(answer, expected, done):
    text = answer.strip().strip(" .*").casefold()
    choices = {"paris"} if expected == "Paris" else {"seine", "the seine", "river seine", "seine river",
                                                     "the river seine", "the seine river"}
    fields = done.split()
    return (text in choices and len(fields) == 9 and fields[5] == "stop"
            and (expected == "Paris" or int(fields[-1]) > 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--engram-shard", type=Path)
    ap.add_argument("--scales", type=Path)
    ap.add_argument("--engine", default="build/strata")
    ap.add_argument("--suffix", action="store_true")
    ap.add_argument("--gpu-experts", action="store_true")
    ap.add_argument("--render-only", action="store_true", help="check chat formatting only")
    args = ap.parse_args()
    md = GGUFFile(args.model).metadata
    tok = Tokenizer.from_gguf(args.model)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "chat_template.jinja"
        path.write_text(md["tokenizer.chat_template"], encoding="utf-8")
        template = ChatTemplate(path)
    env = os.environ.copy()
    if args.engram_shard:
        env["STRATA_HY41_ENGRAM_SHARD"] = str(args.engram_shard)
    cmd = [args.engine, "--model", str(args.model), "--hy41-direct", "--serve", "--context", "4096"]
    if args.scales:
        cmd.extend(["--hy41-scales", str(args.scales)])
    if not args.gpu_experts:
        cmd.append("--hy41-cpu-experts")
    if args.suffix:
        cmd.extend(["--draft", "suffix"])
    messages = []
    turns = [("What is the capital of France? Answer with the city name only.", "Paris"),
             ("Which river runs through that city? Reply with the river name only.", "Seine")]
    p = None
    try:
        if not args.render_only:
            p = subprocess.Popen(cmd, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            receive(p, "READY")
        for i, (question, expected) in enumerate(turns, 1):
            messages.append({"role": "user", "content": question})
            prompt = template.render(messages, enable_thinking=False)
            ids = tok.encode(prompt, parse_special=True)
            if tok.decode(ids) != prompt:
                raise ValueError("chat template did not round-trip through the model tokenizer")
            if args.render_only:
                print(json.dumps({"render_only": True, "turn": i, "prompt_ids": ids}))
                answer = expected
            else:
                print("GEN 24 temperature=0 cache_prompt=1", ",".join(map(str, ids)), file=p.stdin, flush=True)
                out, done = receive(p, "DONE")
                eos = md["tokenizer.ggml.eos_token_id"]
                answer = tok.decode(out[:-1] if out and out[-1] == eos else out)
                print(json.dumps({"turn": i, "prompt_ids": ids, "output_ids": out, "answer": answer, "done": done}),
                      flush=True)
                if not check_answer(answer, expected, done):
                    raise RuntimeError(f"failed turn {i} content or prefix reuse")
            messages.append({"role": "assistant", "content": answer})
    finally:
        if p is not None and p.poll() is None:
            try:
                print("QUIT", file=p.stdin, flush=True)
                p.wait(timeout=30)
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
    if p is not None and p.returncode:
        raise SystemExit(p.returncode)


if __name__ == "__main__":
    main()
