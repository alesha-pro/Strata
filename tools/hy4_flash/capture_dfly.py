#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Feed the diagnostic strata --serve build greedy answer continuations."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from tokenizers import Tokenizer


CASES = {
    "dev": {
        "code": "# Implement an LRU cache with TTL, type hints, and tests.\nfrom collections import OrderedDict\nimport time\n\nclass TTLCache:\n    def __init__(self, capacity",
        "json": '[\n' + ',\n'.join('  {"id": %d, "name": "node-%d", "active": true}' % (i, i) for i in range(3)) + ',\n  {"id": 3,',
        "prose": "Chapter One\n\nEvery morning the lighthouse keeper wrote down the names of ships that passed. On the first day of winter,",
        "math": "Find all integer solutions to x^2 - 2y^2 = 1 and prove completeness.\n<think:opensource>\n",
        "ru": "Глава первая\n\nКогда мы вернулись на станцию, поезд уже ушёл. На скамейке у кассы сидел человек, который",
        "zh": "第一章 归途\n\n离开故乡整整十年以后，我终于又回到了这座小城。走出车站的时候，",
    },
    "test": {
        "code": "# Parse a CSV stream, group by date, report missing data and test edge cases\nimport csv\nfrom datetime import datetime\n\ndef summarize(stream):\n    ",
        "json": '[\n' + ',\n'.join('  {"sku": "item%03d", "stock": %d, "tags": ["sale"]}' % (i, i*5) for i in range(6)) + ',\n  {"sku":',
        "prose": "Why are some lakes salty?\n\nTo understand how minerals build up in a lake over thousands of years, we first need to",
        "math": "Prove that the sum of reciprocals of primes diverges using elementary estimates.\n<think:opensource>\n",
        "ru": "Почему осенью листья меняют цвет?\n\nЧтобы ответить на этот вопрос, нужно сначала разобраться в том, как",
        "zh": "为什么海水是咸的，而大多数河流的水却是淡的？\n\n要回答这个问题，我们需要先了解",
    },
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=CASES)
    p.add_argument("tokenizer")
    p.add_argument("output", type=Path)
    p.add_argument("count", type=int)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.count < 3:
        p.error("need at least 3 tokens")
    if args.output.exists() or args.output.with_suffix(".bin").exists():
        p.error("choose a new output prefix")
    tokenizer = Tokenizer.from_file(args.tokenizer)
    env = dict(os.environ, DFLY_CAPTURE=str(args.output.with_suffix(".bin")),
               STRATA_HY4_FLASH_DFLY_KV_SEQ="0", STRATA_HY41_DFLY_FAST_HEAD="1",
               STRATA_HY41_DFLY_Q8="1", STRATA_HY4_FLASH_SUFFIX="0")
    env.pop("STRATA_HY4_FLASH_DFLY_PROPOSAL_GRAPH", None)
    with args.output.open("x") as out, subprocess.Popen(
            args.command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def until(prefix):
            for line in proc.stdout:
                if line.startswith("ERR "):
                    raise RuntimeError(line)
                if line.startswith(prefix):
                    return line
            raise RuntimeError("unexpected end of server output")

        try:
            until("READY ")
            for domain, text in CASES[args.split].items():
                prompt = tokenizer.encode(text, add_special_tokens=False).ids
                print(f"GEN {args.count} temperature=0 seed=42 cache_prompt=0 ckpt=0 ignore_eos=1 "
                      + ",".join(map(str, prompt)), file=proc.stdin, flush=True)
                ids = []
                for line in proc.stdout:
                    if line.startswith("T "):
                        ids.append(int(line.split()[1]))
                    elif line.startswith("ERR "):
                        raise RuntimeError(line)
                    elif line.startswith("DONE "):
                        done = line.split()
                        break
                else:
                    raise RuntimeError("unexpected end of generation")
                if len(ids) != args.count:
                    raise ValueError("incomplete generation")
                if int(done[1]) != args.count or int(done[2]) != len(prompt) or int(done[-1]):
                    raise ValueError(done)
                print(domain, done, tokenizer.decode(ids[:24]), flush=True)
                print(json.dumps(dict(split=args.split, domain=domain, prompt=prompt, ids=ids)),
                      file=out, flush=True)
        finally:
            if proc.poll() is None:
                print("QUIT", file=proc.stdin, flush=True)
    if proc.returncode:
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
