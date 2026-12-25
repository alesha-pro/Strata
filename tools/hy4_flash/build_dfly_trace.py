#!/usr/bin/env python3
"""Relink an isolated trace binary from a matching Ninja SM86 strata build."""
import argparse
from pathlib import Path
import shlex
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("build", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--contexts", action="store_true", help="use CPU contexts and the proposal fixture")
parser.add_argument("--device-top3", action="store_true", help="reduce the logits before copying to host")
parser.add_argument("--events", action="store_true", help="time a single proposal graph instead of capturing logits")
args = parser.parse_args()
if args.events and (args.contexts or args.device_top3):
    parser.error("event timing requires live single-head execution")
build, out = args.build.resolve(), args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
target = "hy4_flash_dfly21_proposal" if args.contexts else "strata"
commands = subprocess.check_output(["ninja", "-t", "commands", target], cwd=build, text=True)
if args.contexts:
    commands = "\n".join(line for line in commands.splitlines() if f"CMakeFiles/{target}.dir/" in line)
compile_cmd, = [shlex.split(line) for line in commands.splitlines() if "/dfly.cu " in line]
src = Path(compile_cmd[compile_cmd.index("-c") + 1])
call = "const DflyResult r = m.run(anchor, a, ctx, k, draft, confidence, err);"
source = src.read_text()
if source.count(call) != 1:
    raise ValueError("unexpected proposal implementation")
hook = Path(__file__).with_name("dfly_head_trace.inc").resolve()
if args.device_top3:
    source = f'#define DFLY_TRACE_TOP3 1\n#include "{hook.with_name("dfly_trace_top3.cuh")}"\n' + source
if args.events:
    # Record immediately around the graph. Read after the existing host-ID
    # barrier, so no additional synchronization enters the measured interval.
    source = '#include "prefill_profile.hpp"\n' + source
    launch = '        check(cudaGraphLaunch(entry.exec, s), "launch DFly graph");'
    before = '    if (!graph) {\n        enqueue();'
    after = '        err = "dfly propose: the device failed at the end of the round";\n        return DflyResult::restart_worker;\n    }'
    if any(source.count(x) != 1 for x in (before, launch, after)):
        raise ValueError("unexpected proposal graph")
    source = source.replace(before, "    PrefillProfile::Series timing;\n" + before)
    source = source.replace(launch, "        timing.mark(s);\n" + launch + "\n        timing.mark(s);")
    source = source.replace(after, after + '\n    if (graph) std::fprintf(stderr, '
                            '"DFLY_GRAPH_MS pos=%d k=%d device_ms=%.6f\\n", a, k, timing.ms());')
else:
    source = source.replace(call, f'#include "{hook}"')
(out / "trace.cu").write_text(source)
obj = str(out / "trace.o")
subprocess.run(compile_cmd[:compile_cmd.index("-MD")] +
               ["-I" + str(src.parent), "-O3", "-c", str(out / "trace.cu"), "-o", obj], cwd=out, check=True)
link, = [shlex.split(line) for line in commands.splitlines() if f" -o {target} " in line]
if link[:2] != [":", "&&"] or link[-2:] != ["&&", ":"]:
    raise ValueError("expected Ninja Linux link command")
if args.contexts:
    link[link.index("-o")+1] = str(out/"trace-contexts")
    for line in commands.splitlines():
        cmd = shlex.split(line)
        if "-c" not in cmd:
            continue
        src = Path(cmd[cmd.index("-c")+1])
        old = cmd[cmd.index("-o")+1]
        if src.name == "dfly.cu":
            link[link.index(old)] = obj
            continue
        new = str(out/Path(old).name)
        if src.name == "dfly21_proposal_test.cpp":
            code = src.read_text()
            code = code.replace("    check_mtp_confidence();", "").replace("    check_carry();", "")
            begin = code.index("    std::vector<float> h(2 * g.hidden_dim);")
            end = code.index("} catch (const std::exception& ex)", begin)
            tail = Path(__file__).with_name("dfly_context_replay.inc").resolve()
            src = out/src.name
            src.write_text(code[:begin] + f'#include "{tail}"\n' + code[end:])
        subprocess.run(cmd[:cmd.index("-MD")]+["-O3", "-c", str(src), "-o", new], cwd=out, check=True)
        link[link.index(old)] = new
else:
    link[link.index("-o") + 1] = str(out / "trace-strata")
    link.insert(link.index("libstrata_hy4_flash.a"), obj)
subprocess.run(link[2:-2], cwd=build, check=True)
