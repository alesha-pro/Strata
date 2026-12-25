#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Calibrate INT8 Variant A with hashed draft-tree features for the anchor.

Replay each generated answer with its own prompt as a teacher-forced batch.
Only generated rows with all seven proposals are used. Match every token
against TRC1 to avoid collisions across prompts restarting at position zero.
"""
import argparse
import json
from pathlib import Path
import struct
import tempfile

import numpy as np


def examples(cases, trace):
    if any(len(c["ids"]) < 9 or len(c["rows"]) != len(c["ids"])-2 for c in cases):
        raise ValueError("expected a complete capture with at least nine tokens per answer")
    offsets = np.cumsum([0]+[len(c["ids"])-8 for c in cases])
    size = offsets[-1]
    nodes = []
    x = np.empty((42, size, 3072), dtype=np.float16)
    y = np.full((42, size, 16), -1, dtype=np.int32)
    seen = np.zeros((42, size), dtype=bool)
    for c in cases:
        for anchor, row in zip(c["ids"][:-8], c["rows"]):
            slots = row["fast"]
            if len(slots) != 7:
                raise ValueError("expected a dense K=7 capture")
            nodes.append([anchor]+[p[0][0] for _, p in slots[:6]]+[slots[0][1][1][0]])
    case = -1
    with trace.open("rb") as f:
        while raw := f.read(32):
            magic, b, pos, token, phase, dim, k, flags = struct.unpack("<IiiiIIII", raw)
            if (magic != 0x54524331 or not 0 <= b < 42 or dim != 3072 or
                    k != (16 if b else 0) or flags != 1 or pos < 0 or phase > 2 or (pos == 0 and phase != 0)):
                raise ValueError("invalid TRC1 geometry")
            if b == pos == 0:
                case += 1
                if case >= len(cases):
                    raise ValueError("extra TRC1 sequence")
                c = cases[case]
                history = c["prompt"]+c["ids"]
            if case < 0 or pos >= len(history) or history[pos] != token:
                raise ValueError(f"misaligned token at {case}:{pos}")
            h = np.frombuffer(f.read(dim*2), "<f2", dim)
            ids = np.frombuffer(f.read(k*4), "<i4", k)
            if len(c["prompt"]) <= pos < len(history)-8:
                i = offsets[case] + pos-len(c["prompt"])
                if seen[b, i]:
                    raise ValueError("duplicate routing row")
                x[b, i] = h
                if k:
                    y[b, i] = ids
                seen[b, i] = True
    if (not seen.all() or not np.isfinite(x).all() or y[1:].min() < 0 or y.max() >= 512
            or not np.all(np.diff(np.sort(y[1:], axis=-1), axis=-1) > 0)):
        raise ValueError("missing or invalid hidden rows or routing IDs")
    return x, y, np.asarray(nodes), offsets


def main():
    import torch
    from torch.nn import functional as F
    from train_expertnet import (hash_token_id_np, pack_expertnet_bin_variant_a,
                                 quantize_row_i8, VariantALayerMLP)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dev", type=Path)
    p.add_argument("test", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("v1", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", default=4, type=int)
    args = p.parse_args()
    dev, test = [json.loads(path.read_text()) for path in (args.dev, args.test)]
    if (not dev or not test or any(c["split"] != "dev" for c in dev)
            or any(c["split"] != "test" for c in test)
            or {tuple(c["prompt"]) for c in dev} & {tuple(c["prompt"]) for c in test}):
        p.error("need independent dev and test prompts")
    torch.manual_seed(943)
    torch.set_num_threads(args.threads)
    hidden, ids, nodes, offsets = examples(dev+test, args.trace)
    keys = torch.from_numpy(hash_token_id_np(nodes, 512))
    n = offsets[len(dev)]
    print("train", n, "test", len(nodes)-n, flush=True)
    blob = args.v1.read_bytes()
    if struct.unpack_from("<4s15I", blob)[:11] != (b"EXPN", 1, 1, 0, 42, 3072, 512, 128, 3, 128, 39):
        p.error("expected W05 variant A delta 3")
    names = ["v1_nohist", "v1_ep", "v1_previous", "v2_zero_tree", "v2"]
    models, hits = {}, []
    # Idealized static placements, independent of the live cache and device.
    # The training answers alone determine the popularity ranking.
    cold = {slots: torch.zeros(1+len(names), dtype=torch.int64) for slots in (128, 396)}

    def weight(off, scale, rows, cols):
        q = np.frombuffer(blob, "i1", rows*cols, off).reshape(rows, cols)
        return torch.from_numpy(q*np.frombuffer(blob, "<f2", rows, scale).astype("f4")[:, None])

    def quant(v):
        scale = v.abs().amax(1, keepdim=True)/127
        return (v/scale.clamp_min(1e-12)).round().clamp(-127, 127)*scale

    def packed(v):
        q, scale = quantize_row_i8(v.detach().numpy())
        return torch.from_numpy(q*scale.astype("f4")[:, None])

    for j in range(39):
        src, dst, mode, rank, w1, s1, b1, w2, s2, b2, wh, sh = struct.unpack_from("<iiII8Q", blob, 64+j*80)
        if (src, dst, mode, rank) != (j, j+3, 1, 128):
            raise ValueError("unexpected W05 descriptor")
        model = VariantALayerMLP(3072, rank, 512)
        with torch.no_grad():
            for layer, w, sc, bias in [(model.w1, w1, s1, b1), (model.w2, w2, s2, b2)]:
                layer.weight.copy_(weight(w, sc, layer.out_features, layer.in_features))
                layer.bias.copy_(torch.from_numpy(np.frombuffer(blob, "<f2", layer.out_features, bias).copy()))
            model.w_hist.weight.zero_()
        x = quant(torch.from_numpy(hidden[src]).float())
        labels = torch.from_numpy(ids[dst]).long()
        truth = torch.zeros(len(nodes), 512).scatter_(1, labels, 1.)

        @torch.no_grad()
        def recall(emb=0.):
            z = F.linear(x[n:], packed(model.w1.weight), model.w1.bias.half().float())+emb
            logits = F.linear(quant(F.silu(z)), packed(model.w2.weight), model.w2.bias.half().float())
            return torch.zeros_like(logits).scatter_(1, logits.topk(32).indices, 1.)

        base = recall()
        hist = weight(wh, sh, 512, 128) if wh else None
        ep = recall(hist[ids[src, n:]].sum(1)) if wh else base
        previous = recall(hist[ids[src-1, n:]].sum(1)) if wh and src >= 2 else base
        # Preserve the W05 encoder. Refit the output and the tree embeddings
        # on answers only. No future target token or expert ID is an input.
        with torch.no_grad():
            z = model.w1(x[:n])
        opt = torch.optim.AdamW([dict(params=model.w2.parameters(), lr=.0007),
                                 dict(params=model.w_hist.parameters(), lr=.002)])
        for epoch in range(5):
            for idx in torch.randperm(n).split(128):
                pred = model.w2(F.silu(z[idx]+model.w_hist(keys[idx]).sum(1)))
                loss = F.binary_cross_entropy_with_logits(pred, truth[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        ablation = recall()
        tree = recall(packed(model.w_hist.weight)[keys[n:]].sum(1))
        predicted = torch.stack([base, ep, previous, ablation, tree])
        hits.append((predicted*truth[n:]).sum(-1))
        order = torch.argsort(truth[:n].sum(0), descending=True, stable=True)
        for slots, totals in cold.items():
            missing = truth[n:].clone()
            missing[:, order[:slots]] = 0.
            totals[0] += missing.sum().long()
            totals[1:] += (predicted*missing).sum((1, 2)).long()
        models[src, dst] = model
    counts = torch.stack(hits).sum(0).long()

    def summary(a, b):
        total = int(len(hits)*(b-a)*16)
        measured = counts[:, a:b].sum(1).tolist()
        return dict(picks=total, hits=measured, recall32=dict(zip(names, [h/total for h in measured])))

    report = summary(0, len(nodes)-n)
    report["by_prompt"] = [dict(domain=c["domain"], **summary(offsets[i]-n, offsets[i+1]-n))
                           for i, c in enumerate(test, start=len(dev))]
    report["static_model"] = {k: dict(cold=int(v[0]), covered=dict(zip(names, v[1:].tolist())))
                              for k, v in cold.items()}
    print(json.dumps(report))
    # Distinct magic prevents accidental loading as ordinary history weights.
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        tmp = Path(temp)/"candidate.bin"
        pack_expertnet_bin_variant_a(models, 42, 3072, 512, 128, 3, True, tmp)
        with args.out.open("xb") as out:
            out.write(b"EXPT"+tmp.read_bytes()[4:])


if __name__ == "__main__":
    main()
