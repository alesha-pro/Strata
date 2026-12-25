#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Recompute teacher-forced context for short, independent generated histories.

Use the CPU reference for normalized output hiddens, sparse layer KV and MoE
inputs. These tensors can differ from the original GPU decode. Always report
the teacher's top-1 agreement with the recorded IDs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import functools
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile

import numpy as np

if __package__:
    from .. import hy41_parity_ref as ref
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import hy41_parity_ref as ref

ref.np = np
LAYERS = (25, 29, 33, 37, 41)


def recover(cases, model, cfg, pool, out):
    seq = [np.asarray(c["prompt"] + c["ids"], np.int64) for c in cases]
    if not seq or any(len(a) > 2040 or len(c["prompt"]) < 2 or len(c["ids"]) < 3
                      for c, a in zip(cases, seq)):
        raise ValueError("expected nonempty short contexts without sparse selection")
    ids = np.concatenate(seq)
    if ids.min() < 0 or ids.max() >= 120832:
        raise ValueError("token outside vocabulary")
    spans = [slice(end-len(a), end) for a, end in zip(seq, np.cumsum([len(a) for a in seq]))]
    state = np.repeat(model("token_embd.weight", ids)[:, None], 4, axis=1)
    routes = np.empty((len(ids), 41, 16), dtype="<u2")
    kv = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        # One pass over the experts for all cases. Attention and Engram
        # each restart at position zero for every independent answer.
        parts = [Path(tmp)/f"{j}.trc" for j in range(len(seq))]
        for i in range(42):
            @functools.lru_cache(maxsize=15)
            def dense(name):
                return model(f"blk.{i}."+name+("" if name.endswith(".bias") else ".weight"))

            def w(name, rows=None):
                if rows is not None:
                    return model(f"blk.{i}."+name+".weight", rows)
                return dense(name)

            def save(name, data):
                if name == "kv" and i in LAYERS:
                    kv.setdefault(i, []).append(data)

            if i in ref.ENGRAM:
                rows = np.concatenate([ref.engram_ids(cfg, a, ref.ENGRAM.index(i)) for a in seq])
                state += ref.inject(w, model, rows, state)
            for part in ("attn", "ffn"):
                cur, post = ref.hc(state, *(w(f"hc_{part}_{name}") for name in ("fn", "scale", "base")))
                x = ref.rms(cur, w(part+"_norm"))
                if part == "attn":
                    y = np.concatenate([ref.attention(w, x[s], i in ref.DSA, save, pool) for s in spans])
                else:
                    y = ref.ffn(w, x, i, save, routes, None, pool)
                    xx = x.astype("<f2")
                    for j, s in enumerate(spans):
                        with parts[j].open("ab") as f:
                            for pos, token in enumerate(seq[j]):
                                ix = pos+s.start
                                f.write(struct.pack("<IiiiIIII", 0x54524331, i, pos, token, 0,
                                                    3072, 16 if i else 0, 1))
                                f.write(xx[ix].tobytes())
                                if i:
                                    f.write(routes[ix, i-1].astype("<i4").tobytes())
                state += post*y[:, None]
            dense.cache_clear()
            if not np.isfinite(state).all():
                raise ValueError(f"nonfinite state in layer {i}")
            print("layer", i, flush=True)
        with (out/"all.trc").open("xb") as f:
            for part in parts:
                with part.open("rb") as src:
                    shutil.copyfileobj(src, f)
    head = ref.hc(state, *(model(f"output_hc_{key}.weight") for key in ("fn", "scale", "base")))
    norm = ref.rms(head, model("output_norm.weight"))
    weight = model("output.weight")
    top = np.concatenate([(norm[i:i+128]@weight.T).argmax(1) for i in range(0, len(ids), 128)])
    np.save(out/"top.npy", top)
    with (out/"input.bin").open("xb") as f, (out/"replay.jsonl").open("x") as meta:
        for j, (s, c) in enumerate(zip(spans, cases)):
            n, k = len(c["prompt"]), len(c["ids"])
            matches = int((top[s][n-1:-1] == seq[j][n:]).sum())
            print(c["domain"], matches, k, flush=True)
            print(json.dumps(dict(c, source="cpu_recomputed", cpu_agree=matches)), file=meta)
            f.write(struct.pack("<ii", n, k))
            f.write(seq[j].astype("<i4").tobytes())
            f.write(norm[s].astype("<f4").tobytes())
            for layer in LAYERS:
                f.write(kv[layer][j].astype("<f4").tobytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path, help="JSON list of prompt, ids, domain and split, dev before test")
    p.add_argument("out", type=Path)
    p.add_argument("files", nargs="+", type=Path, help="trunk and Engram")
    p.add_argument("--scales", type=Path, required=True)
    p.add_argument("--ggml", type=Path, required=True, help="trusted CPU reference dequantization library")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    cfg, tensors, locations = ref.audit(args.files, False)
    model = ref.Weights(tensors, locations, args.ggml, args.scales)
    args.out.mkdir(parents=True)
    with ThreadPoolExecutor(args.workers) as pool:
        recover(json.loads(args.cases.read_text()), model, cfg, pool, args.out)


if __name__ == "__main__":
    main()
