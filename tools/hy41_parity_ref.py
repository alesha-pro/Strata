#!/usr/bin/env python3
"""Hy4.1 Flash GGUF audit (stdlib) and teacher-forced CPU oracle (NumPy).

Reads local files only. Dimensions in the inventory are GGML ne[0] first.
Use --headers-only for HTTP range prefixes, never for an inference run.
"""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import ctypes
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile


P = "hy_v4_flash."
TABLE = "per_layer_token_embd.weight"
ENGRAM = [1, 11, 21, 31]
DSA = [0, *range(1, 42, 4)]
ROWS = 660006416
# name, elements per block, bytes per block
TYPES = {0: ("f32", 1, 4), 1: ("f16", 1, 2), 8: ("q8_0", 32, 34),
         11: ("q3_K", 256, 110), 12: ("q4_K", 256, 144), 13: ("q5_K", 256, 176),
         14: ("q6_K", 256, 210), 16: ("iq2_xxs", 256, 66), 18: ("iq3_xxs", 256, 98),
         22: ("iq2_s", 256, 82), 23: ("iq4_xs", 256, 136), 30: ("bf16", 1, 2),
         40: ("nvfp4", 64, 36), 43: ("e4m3fn", 1, 1)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def header(path, prefix=False):
    """Bounded v3 reader. No tensor data, gguf-py version or CUDA required."""
    with path.open("rb") as f:
        size = path.stat().st_size

        def read(n):
            require(f.tell() + n <= min(size, 32 << 20), "short or oversized GGUF header")
            return f.read(n)

        def unpack(fmt):
            return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))

        def string():
            return read(unpack("Q")[0]).decode("utf-8")

        def value(kind):
            if kind == 8:
                return string()
            if kind == 9:
                elem, count = unpack("IQ")
                require(elem != 9 and count <= 1000000, "unsupported array")
                if elem == 8:
                    for _ in range(count):
                        read(unpack("Q")[0])
                    return {"strings": count}
                return list(unpack(str(count) + formats[elem]))
            return unpack(formats[kind])[0]

        formats = {i: v for i, v in enumerate("BbHhIif?  Qqd") if v != " "}
        magic, version, nt, nk = unpack("4sIQQ")
        require((magic, version) == (b"GGUF", 3) and nt <= 4096 and nk <= 512, "not a Hy4 GGUF v3")
        kv, tensors = {}, {}
        for _ in range(nk):
            key = string()
            require(key not in kv, "duplicate key " + key)
            kv[key] = value(unpack("I")[0])
        alignment = kv.get("general.alignment", 32)
        require(alignment == 32, "expected 32-byte alignment")
        for _ in range(nt):
            name, nd = string(), unpack("I")[0]
            require(name not in tensors and 1 <= nd <= 4, "bad tensor " + name)
            shape = list(unpack("Q" * nd))
            kind, offset = unpack("IQ")
            require(kind in TYPES, f"{name}: unsupported type {kind}")
            dtype, block, stride = TYPES[kind]
            require(min(shape) > 0 and shape[0] % block == 0 and offset % alignment == 0, name)
            tensors[name] = dict(ne=shape, type=kind, dtype=dtype, offset=offset,
                                 bytes=math.prod(shape) // block * stride)
        start = (f.tell() + 31) & ~31
        end = start
        for t in sorted(tensors.values(), key=lambda x: x["offset"]):
            t["offset"] += start
            require(t["offset"] >= end, "overlapping tensor data")
            end = t["offset"] + t["bytes"]
        require(prefix or end <= size, f"{path}: truncated payload ({end} bytes required)")
        return kv, tensors, start


def shapes(mtp):
    """Target + optional NextN, independently of quantization."""
    result = {"token_embd": [3072, 120832], "output": [3072, 120832], "output_norm": [3072],
              "output_hc_fn": [12288, 4], "output_hc_base": [4], "output_hc_scale": [1]}
    for i in range(42 + mtp):
        h = 32 if i in DSA or i == 42 else 64
        block = {
            "attn_norm": [3072], "attn_q_a": [3072, 1024], "attn_q_a_norm": [1024],
            "attn_q_b": [1024, h * 256], "attn_kv_a_mqa": [3072, 576], "attn_kv_a_norm": [512],
            "attn_k_b": [192, 512, h], "attn_v_b": [512, 256, h], "attn_sinks": [h],
            "attn_gate": [3072, h * 256], "attn_output": [h * 256, 3072],
            "post_attention_norm": [3072], "ffn_norm": [3072], "post_ffw_norm": [3072],
        }
        if h == 32:
            block.update({"indexer.attn_k": [3072, 128], "indexer.k_norm": [128],
                          "indexer.attn_q_b": [1024, 2048], "indexer.proj": [3072, 16],
                          "indexer_compressor_value": [128, 128], "indexer_compressor_gate": [128, 128],
                          "indexer_compressor_ape": [128, 4], "indexer_compressor_norm": [128]})
        if i in ENGRAM:
            block.update(engram_kv=[1536, 15360], engram_kv_b=[3072, 5], engram_gate=[3072, 4],
                         engram_hc_scale=[3072, 4], engram_lookup_norm=[96, 16], engram_pre_gamma=[3072])
        if i == 42:
            block.update({"nextn.eh_proj": [6144, 3072], "nextn.enorm": [3072],
                          "nextn.hnorm": [3072], "nextn.shared_head_norm": [3072]})
        else:
            for tag in ("hc_attn_", "hc_ffn_"):
                block.update({tag + "fn": [12288, 8], tag + "base": [8], tag + "scale": [2]})
        if i:
            block.update(ffn_gate_inp=[3072, 512], ffn_routed_down=[3072, 1536],
                         ffn_routed_up=[1536, 3072], ffn_down_shexp=[1536, 3072],
                         ffn_gate_shexp=[3072, 1536], ffn_up_shexp=[3072, 1536])
            block["exp_probs_b.bias"] = [512]
            for projection in ("gate", "up", "down"):
                block[f"ffn_{projection}_exps"] = [1536, 1536, 512]
        else:
            block.update(ffn_gate=[3072, 13824], ffn_up=[3072, 13824], ffn_down=[13824, 3072])
        result.update({f"blk.{i}.{key}": value for key, value in block.items()})
    return {k if k.endswith(".bias") else k + ".weight": v for k, v in result.items()}


def audit(paths, prefix=False):
    kv, tensors, locations = {}, {}, {}
    for i, path in enumerate(paths):
        meta, shard, _ = header(path, prefix)
        require(meta.get("split.no", 0) == i, "expected trunk first, then Engram")
        if not i:
            kv = meta
        else:
            require(meta.get("split.tensors.count") == kv.get("split.tensors.count")
                    and set(shard) == {TABLE}, "wrong Engram split")
        require(not (tensors.keys() & shard.keys()), "duplicate tensor")
        tensors.update(shard)
        locations.update(dict.fromkeys(shard, path))
    require(kv.get("general.architecture") == "hy_v4_flash", "wrong architecture")
    cfg = {k[len(P):]: v for k, v in kv.items() if k.startswith(P)}
    mtp = cfg.get("nextn_predict_layers", 0)
    require(mtp in (0, 1), "unexpected NextN depth")
    for k, v in {"context_length": 1048576, "block_count": 42 + mtp, "embedding_length": 3072,
                 "vocab_size": 120832, "expert_count": 512, "expert_used_count": 16,
                 "expert_shared_count": 1, "expert_latent_length": 1536,
                 "expert_feed_forward_length": 1536, "leading_dense_block_count": 1,
                 "rope.freq_base": 10000000, "rope.freq_base_swa": 10000,
                 "rope.dimension_count": 64, "attention.sliding_window": 512,
                 "attention.indexer.top_k": 2048, "attention.indexer.kpool": 4,
                 "attention.indexer.kpool_select_tail": True, "attention.indexer.head_count": 16,
                 "attention.indexer.key_length": 128, "attention.q_lora_rank": 1024,
                 "attention.kv_lora_rank": 512, "hyper_connection.count": 4,
                 "ple.layers": ENGRAM, "ple.ngram_size": 3, "ple.heads_per_ngram": 8,
                 "engram.pad_token_id": 120002}.items():
        require(cfg.get(k) == v, f"{k}: expected {v}, got {cfg.get(k)}")
    sizes = cfg["ple.head_vocab_sizes"]
    require(len(sizes) == 64 and min(sizes) > 0 and sum(sizes) == ROWS and
            cfg["ple.head_offsets"] == [sum(sizes[:i]) for i in range(64)], "Engram offsets")
    require(len(cfg["ple.layer_multipliers"]) == 12 and len(cfg["engram.token_map"]) == 120832,
            "Engram hash metadata")
    expected = shapes(mtp)
    for key, shape in expected.items():
        require(key in tensors and tensors[key]["ne"] == shape, f"{key}: expected {shape}")
    require(not tensors.keys() - expected.keys() - {TABLE}, "unknown tensor")
    require(kv.get("split.tensors.count", len(expected) + 1) == len(expected) + 1, "split count")
    require(prefix or TABLE in tensors, "pass the second GGUF shard")
    require(len(paths) <= 2 and (prefix or len(paths) == kv.get("split.count", 1)), "missing split")
    if TABLE in tensors:
        require(tensors[TABLE]["ne"] == [96, ROWS] and tensors[TABLE]["type"] in (43, 8), TABLE)
    for i in range(42 + mtp):
        sparse = i in DSA or i == 42
        require(bool(cfg["attention.sliding_window_pattern"][i]) != sparse and
                cfg["attention.head_count"][i] == (32 if sparse else 64), f"attention block {i}")
        if i < 42:
            require(bool(cfg["attention.indexer.types"][i]) == sparse, f"indexer block {i}")
    require(math.isclose(cfg["expert_weights_scale"], 3.998, rel_tol=1e-6)
            and all(x == 10 for x in cfg["swiglu_clamp_exp"][:42]), "expert scaling")
    return cfg, tensors, locations


def summary(tensors):
    amounts = collections.Counter()
    for name, t in tensors.items():
        part = ("engram" if name == TABLE else "nextn" if name.startswith("blk.42.")
                else "experts" if "_exps.weight" in name else "fixed")
        amounts[part] += t["bytes"]
    return {"tensors": len(tensors), "bytes": amounts,
            "types": collections.Counter(t["dtype"] for t in tensors.values())}


class Weights:
    """Only expand one projection / expert at a time. Never expand the full table."""

    def __init__(self, tensors, locations, ggml, scales):
        self.tensors = tensors
        self.locations = locations
        self.files = {p: np.memmap(p, dtype="u1", mode="r") for p in set(locations.values())}
        self.lib = ctypes.CDLL(str(ggml.resolve())) if ggml else None
        self.scale = None
        if scales:
            require(tensors[TABLE]["type"] == 43 and scales.stat().st_size == 2 * ROWS,
                    "expected 660006416 BF16 scales for E4M3")
            self.scale = np.memmap(scales, dtype="<u2", mode="r")
        code = np.arange(256)
        e, f = (code & 127) >> 3, code & 7
        mag = np.where(e == 0, f / 512, np.ldexp(1 + f / 8, e - 7))
        self.fp8 = np.where(code < 128, mag, -mag).astype("f")
        self.fp8[[127, 255]] = np.nan

    def __call__(self, key, rows=None):
        t = self.tensors[key]
        shape = t["ne"][::-1]
        raw = self.files[self.locations[key]][t["offset"]:t["offset"] + t["bytes"]]
        if rows is not None:
            raw = raw.reshape(shape[0], -1)[rows]
            shape = list(np.shape(rows)) + shape[1:]
        kind = t["type"]
        if kind == 43:
            require(rows is not None, "never expand the full Engram table")
            out = self.fp8[raw].reshape(shape)
            if self.scale is not None:
                out *= bf16(self.scale[rows])[..., None]
            return out
        if kind in (0, 1, 30):
            if kind == 30:
                return bf16(raw.view("<u2")).reshape(shape)
            return raw.view("<f4" if not kind else "<f2").reshape(shape).astype("f", copy=False)
        if self.lib:
            out = np.empty(shape, dtype="f")
            fn = getattr(self.lib, "dequantize_row_" + t["dtype"])
            fn.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)
            fn.restype = None
            require(raw.flags.c_contiguous, "unexpected strided quant block")
            fn(raw.ctypes.data, out.ctypes.data, out.size)
            return out
        from gguf import GGMLQuantizationType, dequantize
        return dequantize(raw.reshape(-1, TYPES[kind][2]), GGMLQuantizationType(kind)).reshape(shape)


def bf16(bits):
    return (bits.astype("<u4") << 16).view("<f4")


def rms(x, w=1, eps=1e-5):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -87, 87)))


def rope(x, theta, stride=1):
    """Adjacent-pair GGUF text RoPE, at the end of the head."""
    angle = np.outer(np.arange(len(x)) * stride, theta ** (-np.arange(32) / 32))
    c, s = (v.astype("f").reshape((len(x),) + (1,) * (x.ndim - 2) + (32,))
            for v in (np.cos(angle), np.sin(angle)))
    a, b = x[..., -64::2], x[..., -63::2]
    a[:], b[:] = a * c - b * s, a * s + b * c


def engram_ids(cfg, ids, index):
    mapped = np.asarray(cfg["engram.token_map"], dtype=np.int64)
    pad = mapped[cfg["engram.pad_token_id"]]
    seq = np.pad(mapped[ids], (2, 0), constant_values=pad)
    seq = np.where(seq < 0, pad, seq).astype("uint64")
    mul = np.array(cfg["ple.layer_multipliers"], dtype="uint64").reshape(4, 3)[index]
    hv = seq[2:] * mul[0] ^ seq[1:-1] * mul[1]
    hv = np.repeat(np.stack((hv, hv ^ seq[:-2] * mul[2]), axis=1), 8, axis=1)
    size, off = (np.array(cfg["ple." + k], dtype="uint64").reshape(4, 16)[index]
                 for k in ("head_vocab_sizes", "head_offsets"))
    return (hv % size + off).astype("i")


def inject(w, table, rows, state):
    eps = np.finfo("f").eps
    lookup = rms(table(TABLE, rows), w("engram_lookup_norm"), eps)
    kv = (lookup.reshape(len(rows), -1) @ w("engram_kv").T).reshape(-1, 5, 3072)
    kv += w("engram_kv_b")
    dot = (rms(kv[:, :4], eps=eps) * rms(state, eps=eps) * w("engram_gate")).sum(-1)
    dot /= np.float32(math.sqrt(3072))
    gate = sigmoid(np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot))
    return rms(kv[:, 4:], w("engram_pre_gamma"), eps) * (gate[..., None] + w("engram_hc_scale"))


def hc(state, fn, scale, base):
    z = rms(state.reshape(len(state), -1)) @ fn.T
    pre = sigmoid(z[:, :4] * scale[0] + base[:4]) + 1e-6
    cur = (pre[..., None] * state).sum(1)
    if len(scale) == 1:
        return cur
    post = 2 * sigmoid(z[:, 4:] * scale[1] + base[4:]) + 1e-6
    return cur, post[..., None]


def sparse_mask(w, x, qr):
    """True for selected positions. Always keep the causal part of the current group."""
    n = len(x)
    mask = np.tri(n, dtype=bool)
    if n <= 2048:
        return mask
    query = (qr @ w("indexer.attn_q_b").T).reshape(n, 16, 128)
    rope(query, 1e7)
    keys = rms(x[:n // 4 * 4] @ w("indexer.attn_k").T, w("indexer.k_norm"))
    gate = (keys @ w("indexer_compressor_gate").T).reshape(-1, 4, 128)
    gate += w("indexer_compressor_ape")
    gate = np.exp(gate - gate.max(1, keepdims=True))
    value = (keys @ w("indexer_compressor_value").T).reshape(-1, 4, 128)
    pooled = rms((value * gate).sum(1) / gate.sum(1), w("indexer_compressor_norm"))
    rope(pooled, 1e7, 4)
    proj = (x @ w("indexer.proj").T) / np.float32(math.sqrt(2048))
    for start in range(2048, n, 128):
        q = query[start:start + 128]
        score = np.maximum(q.reshape(-1, 128) @ pooled.T, 0).reshape(len(q), 16, -1)
        score = (score * proj[start:start + len(q), :, None]).sum(1)
        for pos, row in enumerate(score, start):
            group = pos // 4
            picked = np.argsort(-row[:group], kind="stable")[:511]
            mask[pos, :group * 4] = False
            mask[pos, :group * 4].reshape(-1, 4)[picked] = True
    return mask


def parallel_heads(pool, q, kv, kb, vb, sink, mask):
    """One head per job; keep the full head projections out of the tile loop."""
    from threadpoolctl import threadpool_limits

    n = len(q)
    result = np.empty_like(q)

    def compute(h):
        query = np.concatenate((q[:, h, :192] @ kb[h].T, q[:, h, 192:]), axis=1)
        latent = np.empty((n, 512), dtype="f")
        for start in range(0, n, 256):
            end = min(n, start + 256)
            lo = 0 if mask is not None else max(0, start - 511)
            scores = query[start:end] @ kv[lo:end].T
            scores *= 1 / 16
            if mask is None:
                delta = np.arange(start, end)[:, None] - np.arange(lo, end)
                keep = (delta >= 0) & (delta < 512)
            else:
                keep = mask[start:end, :end]
            scores[~keep] = -np.inf
            peak = np.maximum(scores.max(1, keepdims=True), sink[0, h, 0])
            scores -= peak
            np.exp(scores, out=scores)
            scores /= scores.sum(1, keepdims=True) + np.exp(sink[0, h, 0] - peak)
            latent[start:end] = scores @ kv[lo:end, :512]
        result[:, h] = latent @ vb[h].T

    with threadpool_limits(limits=1, user_api="blas"):
        list(pool.map(compute, range(q.shape[1])))
    return result


def attention(w, x, sparse, save, pool=None):
    n, heads, theta = len(x), 32 if sparse else 64, 1e7 if sparse else 1e4
    qr = rms(x @ w("attn_q_a").T, w("attn_q_a_norm"))
    q = (qr @ w("attn_q_b").T).reshape(n, heads, 256)
    kv = x @ w("attn_kv_a_mqa").T
    kv[:, :512] = rms(kv[:, :512], w("attn_kv_a_norm"))
    rope(q, theta)
    rope(kv, theta)
    save("kv", kv)
    mask = sparse_mask(w, x, qr) if sparse else None
    if sparse:
        save("selected_last", np.flatnonzero(mask[-1]).astype("i"))
    kb, vb = w("attn_k_b"), w("attn_v_b")
    sink = w("attn_sinks")[None, :, None]
    if pool is not None:
        result = parallel_heads(pool, q, kv, kb, vb, sink, mask)
    else:
        result = serial_heads(q, kv, kb, vb, sink, mask)
    gated = result.reshape(n, -1) * sigmoid(x @ w("attn_gate").T)
    return rms(gated @ w("attn_output").T, w("post_attention_norm"))


def serial_heads(q, kv, kb, vb, sink, mask):
    n, heads, _ = q.shape
    sparse = mask is not None
    result = np.empty_like(q)
    for start in range(0, n, 128):
        end, lo = min(start + 128, n), 0 if sparse else max(0, start - 511)
        chunk = q[start:end]
        absorbed = (chunk[:, :, :192].transpose(1, 0, 2) @ kb.transpose(0, 2, 1)).transpose(1, 0, 2)
        query = np.concatenate([absorbed, chunk[:, :, 192:]], axis=2)
        scores = (query.reshape(-1, 576) @ kv[lo:end].T).reshape(len(chunk), heads, -1) / 16
        if sparse:
            keep = mask[start:end, :end]
        else:
            delta = np.arange(start, end)[:, None] - np.arange(lo, end)
            keep = (delta >= 0) & (delta < 512)
        scores = np.where(keep[:, None], scores, -np.inf)
        peak = np.maximum(scores.max(-1, keepdims=True), sink)
        probs = np.exp(scores - peak)
        probs /= probs.sum(-1, keepdims=True) + np.exp(sink - peak)
        latent = (probs.reshape(-1, end - lo) @ kv[lo:end, :512]).reshape(len(chunk), heads, 512)
        result[start:end] = (latent.transpose(1, 0, 2) @ vb.transpose(0, 2, 1)).transpose(1, 0, 2)
    return result


def route(logits, bias):
    prob = sigmoid(logits)
    top = np.argsort(-(prob + bias), axis=1, kind="stable")[:, :16]
    coeff = np.take_along_axis(prob, top, axis=1)
    return top, coeff * (3.998 / coeff.sum(axis=1, keepdims=True))


def ffn(w, x, layer, save, routes, hidden, pool=None):
    def mlp(inp, suffix="", expert=None):
        gate = inp @ w("ffn_gate" + suffix, expert).T
        up = inp @ w("ffn_up" + suffix, expert).T
        if expert is not None:
            gate, up = np.minimum(gate, 10), np.clip(up, -10, 10)
        return (gate * sigmoid(gate) * up) @ w("ffn_down" + suffix, expert).T

    if layer == 0:
        return rms(mlp(x), w("post_ffw_norm"))
    logits = x @ w("ffn_gate_inp").T
    ids, coeff = route(logits, w("exp_probs_b.bias"))
    save("router", logits)
    routes[:, layer - 1] = ids
    if hidden:
        x.astype("<f2").tofile(hidden)
    z = x @ w("ffn_routed_down").T
    out = np.zeros_like(z)
    # Stable ordering within each expert. The reduction across experts is by ID.
    order = np.argsort(ids.ravel(), kind="stable")
    counts = np.bincount(ids.ravel(), minlength=512)
    offsets = np.cumsum(np.r_[0, counts])

    def compute(expert):
        tok, rank = np.divmod(order[offsets[expert]:offsets[expert + 1]], 16)
        return tok, coeff[tok, rank, None] * mlp(z[tok], "_exps", expert)

    # Each active expert is expanded once for the entire teacher-forced batch.
    # Workers do not write a shared accumulator. map yields results in expert order.
    limits = nullcontext()
    if pool is not None:
        from threadpoolctl import threadpool_limits
        limits = threadpool_limits(limits=1, user_api="blas")
    with limits:
        apply = map if pool is None else pool.map
        for tok, weighted in apply(compute, np.flatnonzero(counts)):
            out[tok] += weighted
    save("moe", out)
    return rms(out @ w("ffn_routed_up").T + mlp(x, "_shexp"), w("post_ffw_norm"))


def forward(model, cfg, ids, folder, routes, hidden, pool=None, *, all_logits=False):
    state = np.repeat(model("token_embd.weight", ids)[:, None], 4, axis=1)
    for i in range(42):
        def w(name, rows=None):
            suffix = "" if name.endswith(".bias") else ".weight"
            return model(f"blk.{i}." + name + suffix, rows)

        def save(name, data):
            if len(ids) <= 16 or name == "selected_last":
                np.save(folder / f"{i:02d}.{name}.npy", data)

        if i in ENGRAM:
            rows = engram_ids(cfg, ids, ENGRAM.index(i))
            save("rows", rows)
            delta = inject(w, model, rows, state)
            save("engram", delta)
            state += delta
        for part in ("attn", "ffn"):
            cur, post = hc(state, *(w(f"hc_{part}_{name}") for name in ("fn", "scale", "base")))
            x = rms(cur, w(part + "_norm"))
            y = (attention(w, x, i in DSA, save, pool) if part == "attn" else
                 ffn(w, x, i, save, routes, hidden, pool))
            save(part, y)
            state += post * y[:, None]
        require(np.isfinite(state).all(), f"nonfinite state in layer {i}")
        save("state", state)
        print(f"{len(ids)} tokens: layer {i} complete", flush=True)
    head = hc(state if all_logits else state[:16], *(model(f"output_hc_{key}.weight") for key in ("fn", "scale", "base")))
    norm = rms(head, model("output_norm.weight"))
    logits = norm @ model("output.weight").T
    require(np.isfinite(logits).all(), "nonfinite logits")
    np.save(folder / "result_norm.npy", norm)
    np.save(folder / "logits.npy", logits)
    return logits


def write_trace(folder, ids, routes, decode_start):
    require(routes.shape == (len(ids), 41, 16) and routes.min() >= 0 and routes.max() < 512
            and np.all(np.diff(np.sort(routes, axis=2), axis=2) > 0), "invalid route IDs")
    with (folder / "router_trace.jsonl").open("x") as f:
        for pos, token in enumerate(ids):
            phase = "decode" if decode_start is not None and pos >= decode_start else "prefill"
            for block, top in enumerate(routes[pos], 1):
                record = dict(pos=pos, token_id=int(token), phase=phase, block_id=block,
                              true_top16=top.tolist())
                print(json.dumps(record, separators=(",", ":")), file=f)
    # Select hot sets only from the earlier part of the SAME phase.
    stats = {}
    for phase, part in (("prefill", routes[:decode_start]),
                        ("decode", routes[decode_start:] if decode_start else [])):
        if len(part) < 2:
            continue
        cut = len(part) * 4 // 5
        layers = {}
        for i in range(41):
            counts = np.bincount(part[:cut, i].ravel(), minlength=512)
            order = np.argsort(-counts, kind="stable")
            p = counts[counts > 0] / counts.sum()
            held = np.bincount(part[cut:, i].ravel(), minlength=512)
            hits = np.cumsum(held[order]) / held.sum()
            layers[i + 1] = {"effective_experts": float(np.exp(-(p * np.log(p)).sum())),
                             "held_out_hit_rate": {k: float(hits[k - 1]) for k in (32, 64, 128, 256, 512)}}
        stats[phase] = {"train": cut, "test": len(part) - cut, "layers": layers}
    (folder / "coverage.json").write_text(json.dumps(stats, indent=2) + "\n")


def seal_trace(folder, ids, routes, decode_start):
    """Check the on-disk handoff, not just the in-memory routing arrays."""
    hidden = folder / "hidden.f16"
    require(hidden.stat().st_size == 41 * len(ids) * 3072 * 2, "truncated hidden.f16")
    x = np.memmap(hidden, dtype="<f2", mode="r", shape=(41, len(ids), 3072))
    require(all(np.isfinite(layer).all() for layer in x), "nonfinite router inputs")
    counts = collections.Counter()
    with (folder / "router_trace.jsonl").open() as stream:
        for pos, token in enumerate(ids):
            phase = "decode" if decode_start is not None and pos >= decode_start else "prefill"
            for block, top in enumerate(routes[pos], 1):
                record = json.loads(stream.readline())
                require(record == dict(pos=pos, token_id=int(token), phase=phase, block_id=block,
                                       true_top16=top.tolist()), f"bad trace record at {pos}/{block}")
                counts[phase] += 1
        require(not stream.read(1), "extra trace records")
    coverage = json.loads((folder / "coverage.json").read_text())
    for phase, count in counts.items():
        if count >= 82:
            group = coverage[phase]
            require(len(group["layers"]) == 41 and (group["train"] + group["test"]) * 41 == count,
                    "incomplete coverage")
    marker = folder / ".ready.tmp"
    marker.write_text(json.dumps(dict(records=sum(counts.values()), phases=counts,
                                      hidden_shape=list(x.shape), mode="teacher-forced")) + "\n")
    marker.rename(folder / "READY")


def compare(ref, other):
    require(ref.shape == other.shape and np.isfinite(other).all(), "invalid comparison logits")

    def logsoftmax(x):
        shifted = x.astype("d") - x.max(1, keepdims=True)
        return shifted - np.log(np.exp(shifted).sum(1, keepdims=True))

    p, q = logsoftmax(ref), logsoftmax(other)
    kl = (np.exp(p) * (p - q)).sum(1)
    return {"positions": len(ref), "top1_matches": int((p.argmax(1) == q.argmax(1)).sum()),
            "kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
            "max_abs": float(np.max(np.abs(ref - other)))}


def rename_exclusive(src, dst):
    """Do not replace even an empty output directory opened by another writer."""
    if os.name == "nt":
        os.rename(src, dst)  # Windows rename never replaces an existing path.
        return
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "linux" and hasattr(libc, "renameat2"):
        # AT_FDCWD, RENAME_NOREPLACE
        rc = libc.renameat2(-100, os.fsencode(src), -100, os.fsencode(dst), 1)
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        rc = libc.renamex_np(os.fsencode(src), os.fsencode(dst), 4)  # RENAME_EXCL
    else:
        raise OSError(errno.ENOTSUP, "exclusive directory rename unavailable")
    if rc:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(dst))


def publish_trace(dst, produce):
    """Publish a sealed directory or leave the winner untouched."""
    if os.path.lexists(dst):
        if (dst / "READY").is_file():
            return False
        raise FileExistsError(f"{dst} exists without READY; another writer may be active")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{dst.name}-", dir=dst.parent) as tmp:
        stage = Path(tmp) / "trace"
        produce(stage)
        require((stage / "READY").is_file(), "refusing to publish an unsealed trace")
        if (dst / "READY").is_file():
            return False
        try:
            rename_exclusive(stage, dst)
        except OSError as exc:
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY) and (dst / "READY").is_file():
                return False
            raise
    return True


def check_all_logits(folder, ids_path):
    """READY alone may describe a long router trace with only 16 logit rows."""
    import numpy as np

    ids = np.array([int(x) for x in ids_path.read_bytes().split()], dtype=np.int64)
    require(len(ids) and np.array_equal(np.load(folder / "tokens.npy"), ids), "oracle token mismatch")
    logits = np.load(folder / str(len(ids)) / "logits.npy", mmap_mode="r")
    require(logits.dtype == np.float32 and logits.shape == (len(ids), 120832),
            "expected one full-vocabulary FP32 logit row per token")
    require(all(np.isfinite(logits[i:i+16]).all() for i in range(0, len(ids), 16)),
            "nonfinite logit rows")


def run(args, cfg, tensors, locations):
    if args.hidden:
        if not publish_trace(args.out, lambda path: compute(args, cfg, tensors, locations, path)):
            if args.all_logits:
                check_all_logits(args.out, args.ids)
            print(f"Skipping CPU trace: {args.out}/READY already exists; output unchanged")
    else:
        compute(args, cfg, tensors, locations, args.out)


def compute(args, cfg, tensors, locations, out):
    global np
    import numpy as np

    raw = args.ids.read_bytes()
    ids = np.array([int(v) for v in raw.split()], dtype=np.int64)
    require(1 <= len(ids) <= 10000 and ids.min() >= 0 and ids.max() < 120832, "bad token IDs")
    require(args.decode_start is None or 0 < args.decode_start < len(ids), "bad answer boundary")
    require(args.scales or cfg.get("nextn_predict_layers"), "Maya needs --scales")
    require(1 <= args.workers <= 128, "invalid CPU worker count")
    if args.workers > 1:
        import threadpoolctl  # noqa: F401  fail before creating output if unavailable
    model = Weights(tensors, locations, args.ggml, args.scales)
    out.mkdir(parents=True, exist_ok=False)
    routes = np.empty((len(ids), 41, 16), dtype="<u2")
    np.save(out / "tokens.npy", ids)
    with (out / "run.json").open("x") as f:
        json.dump(dict(files=[str(p) for p in args.files], scales=str(args.scales),
                       ggml=str(args.ggml), ids_sha256=hashlib.sha256(raw).hexdigest(),
                       numpy=np.__version__, decode_start=args.decode_start, workers=args.workers,
                       mode="teacher-forced", **summary(tensors)), f, indent=2)
    with (out / "hidden.f16").open("xb") if args.hidden else nullcontext() as hidden:
        short = None
        for n in ([len(ids)] if args.batch_only else sorted({1, min(16, len(ids)), len(ids)})):
            folder = out / str(n)
            folder.mkdir()
            # Keep the short reference serial even when parallelizing a long batch.
            with (ThreadPoolExecutor(args.workers) if n > 16 and args.workers > 1 else nullcontext()) as pool:
                logits = forward(model, cfg, ids[:n], folder, routes[:n],
                                 hidden if n == len(ids) else None, pool, all_logits=args.all_logits)
            if n <= 16:
                with (folder / "SHA256SUMS").open("x") as hashes:
                    for stage in sorted(folder.glob("*.npy")):
                        print(hashlib.sha256(stage.read_bytes()).hexdigest(), stage.name, sep="  ", file=hashes)
            print("top1", n, logits.argmax(1).tolist(), flush=True)
            if short is not None:
                metrics = compare(short, logits[:len(short)])
                (folder / "prefix.json").write_text(json.dumps(metrics, indent=2) + "\n")
            short = logits
    if args.all_logits:
        check_all_logits(out, args.ids)
    write_trace(out, ids, routes, args.decode_start)
    if args.hidden:
        seal_trace(out, ids, routes, args.decode_start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="trunk [Engram]")
    parser.add_argument("--headers-only", action="store_true", help="allow range prefixes, no payload check")
    parser.add_argument("--inventory", type=Path, help="write tensor types, offsets, shapes and sizes")
    parser.add_argument("--ids", type=Path, help="whitespace-separated teacher-forced text token IDs")
    parser.add_argument("--out", type=Path, help="new directory for oracle outputs")
    parser.add_argument("--scales", type=Path, help="Maya raw per-row BF16 sidecar")
    parser.add_argument("--ggml", type=Path, help="trusted libggml-base with dequantize_row_*")
    parser.add_argument("--decode-start", type=int, help="first position of recorded answer tokens")
    parser.add_argument("--hidden", action="store_true", help="save router inputs [41,T,3072] FP16")
    parser.add_argument("--all-logits", action="store_true",
                        help="save and verify FP32 logits for every position (default: first 16)")
    parser.add_argument("--batch-only", action="store_true", help="do not rerun short prefixes")
    parser.add_argument("--workers", type=int, default=1,
                        help="parallel expert/head jobs for >16 tokens; >1 requires threadpoolctl")
    args = parser.parse_args()
    cfg, tensors, locations = audit(args.files, args.headers_only)
    print(json.dumps(dict(headers_only=args.headers_only, **summary(tensors))), flush=True)
    if args.inventory:
        with args.inventory.open("x") as output:
            json.dump(tensors, output, indent=1)
    if args.ids or args.out:
        require(args.ids and args.out and not args.headers_only, "need complete files, --ids and --out")
        run(args, cfg, tensors, locations)


if __name__ == "__main__":
    main()
