#!/usr/bin/env python3
"""Exercise GPU trace ordering with distinct synthetic inputs and routes in every block."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from check_teacher import validate_trace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "terminal/tools"))
from gguf_reader import GGUFFile  # noqa: E402


def copy_header(source, path):
    meta = GGUFFile(source)
    with source.open("rb") as src, path.open("xb") as dst:
        dst.write(src.read(meta.data_start))
        dst.truncate(meta.data_start + max(t.offset + t.expected_bytes() for t in meta.tensors))
    return meta


def run(args, root):
    # Only the two header directories are used. All transformer products
    # are zero, so the initial embeddings survive all 42 residual additions.
    trunk, table = root / "trunk.gguf", root / "table.gguf"
    meta = copy_header(args.model, trunk)
    copy_header(args.engram_shard, table)
    tk = {t.name: t for t in meta.tensors}
    if tk["token_embd.weight"].type_id != 8 or meta.metadata["hy_v4_flash.block_count"] != 42:
        raise ValueError("expected a Maya header with Q8_0 token embeddings")
    n = 512
    rng = np.random.default_rng(41)
    tokens = rng.permutation(n).tolist()
    signs = rng.choice(np.array([-1, 1], dtype="i1"), size=(n, 3072))
    q = np.empty((n, 96), dtype=[("scale", "<f2"), ("values", "i1", 32)])
    q["scale"] = 1
    q["values"] = signs.reshape(n, 96, 32)
    gains = np.arange(17, 58, dtype="<f4") / 64
    routes = []
    with trunk.open("r+b") as f:
        f.seek(meta.data_start + tk["token_embd.weight"].offset)
        q.tofile(f)
        for block, gain in enumerate(gains, 1):
            f.seek(meta.data_start + tk[f"blk.{block}.ffn_norm.weight"].offset)
            np.full(3072, gain, "<f4").tofile(f)
            f.seek(meta.data_start + tk[f"blk.{block}.exp_probs_b.bias"].offset)
            bias = rng.permutation(512).astype("<f4") / 512
            bias.tofile(f)
            routes.append(np.argsort(-bias)[:16].tolist())
    (root / "tokens").write_text(" ".join(map(str, tokens)))
    out = root / "trace"
    env = dict(os.environ, STRATA_HY41_ENGRAM_SHARD=str(table), STRATA_HY41_TRACE_DIR=str(out),
               STRATA_HY4_FLASH_PREFILL_EXPERT_MAJOR="0" if args.fp32 else "1",
               STRATA_HY4_FLASH_PREFILL_LAYER_MAJOR="1", STRATA_HY4_FLASH_PREFILL_CHUNK="256",
               STRATA_HY4_FLASH_PREFILL_SUPERCHUNK="512", STRATA_HY4_FLASH_PREFILL_OFFLOAD_MMQ="128")
    subprocess.run([args.engine, "--model", trunk, "--hy41-direct", "--hy41-scales", args.scales,
                    "--tokens-file", root / "tokens", "--prefix-tokens", "384", "--expert-vram", "3",
                    *(["--hy41-teacher-fp32"] if args.fp32 else [])],
                   env=env, check=True)
    print(validate_trace(out, tokens, 384))
    data = np.memmap(out / "hidden.f16", mode="r", dtype="<f2", shape=(n, 41, 3072))
    for pos, token in enumerate(tokens):
        expected = gains[:, None] * signs[token]
        if not np.array_equal(data[pos], expected):
            raise ValueError(f"hidden mismatch at position {pos}")
    with (out / "router_trace.jsonl").open() as rows:
        for i, row in enumerate(rows):
            if json.loads(row)["true_top16"] != routes[i % 41]:
                raise ValueError(f"top-16 mismatch at record {i}")
    print("PASS 512 shuffled tokens, 41 distinct blocks, exact pre-router FP16 and top-16 IDs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--engram-shard", type=Path, required=True)
    ap.add_argument("--scales", type=Path, required=True)
    ap.add_argument("--scratch", type=Path, required=True, help="directory on a sparse-file-capable filesystem")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--engine", default="build/strata")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        run(args, Path(tmp))
