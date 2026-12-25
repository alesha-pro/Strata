#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Estimate per-row W05 recall with the contexts actually supplied by each caller.

CPU replay of the shipped Variant A INT8 file on the last 768 W01 teacher
positions. No multicolumn probability union, DMA or live throughput claims.
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np


def activation(rows):
    scale = abs(rows).max(axis=1, keepdims=True)/127
    scale[scale < 1e-8/127] = 1.
    return (rows/scale).round().clip(-127, 127)*scale


def audit(folder, model, export=None):
    start = 4352
    x = np.memmap(folder/"hidden.f16", dtype="<f2", mode="r", shape=(41, 5120, 3072))
    y = np.full((42, 5120-start, 16), -1, np.int32)
    with (folder/"router_trace.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["pos"] >= start:
                b, i = row["block_id"], row["pos"]-start
                if not 1 <= b <= 41 or row["phase"] != "decode" or y[b, i, 0] != -1:
                    raise ValueError("unexpected W01 route")
                y[b, i] = row["true_top16"]
    if np.any(y[1:] < 0) or y.max() >= 512 or not np.all(np.diff(np.sort(y[1:]), axis=2) > 0):
        raise ValueError("invalid expert labels")
    if export:
        with export.open("xb") as out:
            x[:38, start:].astype("<f4").tofile(out)
            y[1:].astype("<i4").tofile(out)
    blob = model.read_bytes()
    if struct.unpack_from("<4s15I", blob)[:11] != (b"EXPN", 1, 1, 0, 42, 3072, 512, 128, 3, 128, 39):
        raise ValueError("expected W05 Variant A INT8 delta 3")

    def half(offset, n):
        return np.frombuffer(blob, "<f2", n, offset).astype("f4")

    def matrix(off, sc, r, c):
        return np.frombuffer(blob, "i1", r*c, off).reshape(r, c)*half(sc, r)[:, None]

    hits = np.zeros(3, dtype=np.int64)
    picks = 0
    # Block zero is dense. W01 has no block-zero hidden. Do not duplicate layer one.
    for j in range(1, 39):
        src, dst, mode, rank, w, s, b, v, t, d, h, u = struct.unpack_from("<iiII8Q", blob, 64+80*j)
        if (src, dst, mode, rank) != (j, j+3, 1, 128) or bool(h) != bool(u):
            raise ValueError("invalid descriptor")
        a = activation(x[src-1, start:].astype("f4")) @ matrix(w, s, rank, 3072).T + half(b, rank)
        head = matrix(v, t, 512, rank)
        emb = matrix(h, u, 512, rank) if h else None
        for m, context in enumerate([0, src-1, src]):
            z = a + emb[y[context]].sum(1) if context and h else a
            logits = activation(z/(1+np.exp(-z))) @ head.T + half(d, 512)
            if not np.isfinite(logits).all():
                raise ValueError("invalid activation")
            top = np.argsort(-logits, axis=1, kind="stable")[:, :32]
            hits[m] += (top[:, :, None] == y[dst, :, None, :]).any(axis=1).sum()
        picks += y[dst].size
    return dict(picks=picks, contexts=["none", "previous", "source"],
                hits=hits.tolist(), recall32=(hits/picks).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("w01", type=Path)
    p.add_argument("v1", type=Path)
    p.add_argument("--export", type=Path, help="write held-out rows for bench_tree_router")
    args = p.parse_args()
    print(json.dumps(audit(args.w01, args.v1, args.export)))
