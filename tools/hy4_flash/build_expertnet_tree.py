#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build an isolated EXPT reader for a single sequential DFly2.1 test process.

Use with a matching Ninja SM86 build, fixed K=7 and suffix disabled. Deliberately
keep these experiments out of the production loader and serving paths.
"""
import argparse
from pathlib import Path
import shlex
import subprocess


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"unexpected number of matches for {old}")
    return source.replace(old, new)


def instrument(name, source):
    if name == "dfly.cu":
        source = replace(source, '#include <cuda_runtime.h>', '#include <cuda_runtime.h>\n'
                         'extern "C" void update_draft_tree(int, const int*, int, const float*, cudaStream_t);')
        call = '    check(cudaMemcpyAsync(host_ids.data(), d_ids,'
        return replace(source, call,
                       '    if (std::getenv("S07_TREE") && v21 && vocab == 120832)\n'
                       '        update_draft_tree(anchor, d_ids, k, logits, s);\n' + call)
    hook = Path(__file__).with_name("expertnet_tree.inc").resolve()
    source = replace(source, "namespace strata::moe {", f'#include "{hook}"\nnamespace strata::moe {{')
    source = replace(source, "if (std::memcmp(header_.magic, kExpertNetMagic, 4) != 0)",
                     'if (std::memcmp(header_.magic, std::getenv("S07_TREE") ? "EXPT" : kExpertNetMagic, 4) != 0)')
    source = replace(source, "if (whist != nullptr && hist_ids != nullptr && lane < hist_k)", """
    if (hist_k == -1 && whist && shist) {
        if (lane < 8 && tree_keys[lane] >= 0) {
            int id = hash_token_id(tree_keys[lane], n_experts);
            hterm = float(whist[id * rank + r]) * __half2float(shist[id]);
        }
        hterm = warp_reduce_sum(hterm);
    } else if (whist != nullptr && hist_ids != nullptr && lane < hist_k)""")
    return replace(source, "d_hist_ids ? kExpertNetHistoryK : 0);\n        if (nt == 1)",
                   'std::getenv("S07_TREE") ? -1 : d_hist_ids ? kExpertNetHistoryK : 0);\n        if (nt == 1)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build, out = args.build.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    commands = subprocess.check_output(["ninja", "-t", "commands", "strata"], cwd=build, text=True)
    link, = [shlex.split(line) for line in commands.splitlines() if " -o strata " in line]
    link[link.index("-o")+1] = str(out/"tree-strata")
    for name in ("expert_predictor.cu", "dfly.cu"):
        cmd, = [shlex.split(line) for line in commands.splitlines() if f"/{name} " in line]
        src = Path(cmd[cmd.index("-c")+1])
        (out/name).write_text(instrument(name, src.read_text()))
        obj = str(out/(name+".o"))
        subprocess.run(cmd[:cmd.index("-MD")]+["-I"+str(src.parent), "-c", str(out/name), "-o", obj],
                       cwd=out, check=True)
        link.insert(link.index("libstrata_hy4_flash.a"), obj)
    subprocess.run(link[2:-2], cwd=build, check=True)


if __name__ == "__main__":
    main()
