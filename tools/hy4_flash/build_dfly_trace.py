#!/usr/bin/env python3
"""Relink an isolated trace binary from a matching Ninja SM86 strata build."""
import argparse
from pathlib import Path
import shlex
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("build", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
build, out = args.build.resolve(), args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
commands = subprocess.check_output(["ninja", "-t", "commands", "strata"], cwd=build, text=True)
compile_cmd, = [shlex.split(line) for line in commands.splitlines() if "/dfly.cu " in line]
src = Path(compile_cmd[compile_cmd.index("-c") + 1])
call = "const DflyResult r = m.run(anchor, a, ctx, k, draft, confidence, err);"
source = src.read_text()
if source.count(call) != 1:
    raise ValueError("unexpected proposal implementation")
hook = Path(__file__).with_name("dfly_head_trace.inc").resolve()
(out / "trace.cu").write_text(source.replace(call, f'#include "{hook}"'))
obj = str(out / "trace.o")
subprocess.run(compile_cmd[:compile_cmd.index("-MD")] +
               ["-I" + str(src.parent), "-c", str(out / "trace.cu"), "-o", obj], cwd=out, check=True)
link, = [shlex.split(line) for line in commands.splitlines() if " -o strata " in line]
if link[:2] != [":", "&&"] or link[-2:] != ["&&", ":"]:
    raise ValueError("expected Ninja Linux link command")
link[link.index("-o") + 1] = str(out / "trace-strata")
link.insert(link.index("libstrata_hy4_flash.a"), obj)
subprocess.run(link[2:-2], cwd=build, check=True)
