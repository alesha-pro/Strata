#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Train, benchmark (Blind Bakeoff: Variant A vs Variant B), and export ExpertNet (expertnet.bin)
for Hy4.1-Flash MoE lookahead prefetch in Strata.

Also converts binary TRC1 router/hidden traces to route_sim.py JSONL, emits W06 answer-only
expert counts (block_id expert_id answer_count), and simulates LiveExpertCache + PCIe 3.0
async lookahead prefetch to quantify synchronous miss reduction.
"""

import argparse
import json
import math
import os
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXPN_MAGIC = b"EXPN"
EXPN_VERSION = 1
TRC1_MAGIC = 0x54524331
TRC1_HDR_FMT = "<IiiiIIII"
TRC1_HDR_SIZE = struct.calcsize(TRC1_HDR_FMT)

FLAG_SHARED_ENCODER = 1 << 0
FLAG_TOKEN_HASH = 1 << 1
FLAG_HISTORY_EMB = 1 << 2


def hash_token_id_np(tok_ids: np.ndarray, buckets: int) -> np.ndarray:
    x = (tok_ids.astype(np.uint32) * np.uint32(2654435761))
    x ^= (x >> np.uint32(16))
    x = (x * np.uint32(0x45D9F3B))
    x ^= (x >> np.uint32(16))
    return (x % np.uint32(buckets)).astype(np.int64)


def load_trc1_trace(path: str, n_blocks: int = 42, max_tokens: int = 20000):
    """Load TRC1 binary trace captured by strata (STRATA_HY4_EXPERTNET_TRACE_OUT)."""
    hidden_by_block = defaultdict(dict)
    ids_by_block = defaultdict(dict)
    tok_by_pos = {}
    phase_by_pos = {}

    with open(path, "rb") as f:
        while True:
            raw = f.read(TRC1_HDR_SIZE)
            if len(raw) < TRC1_HDR_SIZE:
                break
            magic, block_id, pos, token_id, phase, hidden_dim, top_k, flags = struct.unpack(TRC1_HDR_FMT, raw)
            if magic != TRC1_MAGIC:
                raise ValueError(f"Bad TRC1 magic: {hex(magic)}")
            h_bytes = f.read(hidden_dim * 2)
            if len(h_bytes) < hidden_dim * 2:
                break
            h_f16 = np.frombuffer(h_bytes, dtype=np.float16).copy()
            ids = None
            if top_k > 0:
                i_bytes = f.read(top_k * 4)
                if len(i_bytes) < top_k * 4:
                    break
                ids = np.frombuffer(i_bytes, dtype=np.int32).copy()
            if len(tok_by_pos) >= max_tokens and pos not in tok_by_pos:
                continue
            tok_by_pos[pos] = token_id
            phase_by_pos[pos] = phase
            if 0 <= block_id < n_blocks:
                hidden_by_block[block_id][pos] = h_f16
                if ids is not None:
                    ids_by_block[block_id][pos] = ids

    # Intersect positions present across all blocks
    common_pos = sorted(set.intersection(*(set(hidden_by_block[b].keys()) for b in range(n_blocks))))
    T = len(common_pos)
    if T == 0:
        raise ValueError("No complete token positions across all blocks in trace")

    hidden_dim = hidden_by_block[0][common_pos[0]].shape[0]
    top_k = ids_by_block[1][common_pos[0]].shape[0]
    hiddens = np.empty((n_blocks, T, hidden_dim), dtype=np.float16)
    experts = np.full((n_blocks, T, top_k), -1, dtype=np.int32)
    tokens = np.array([tok_by_pos[p] for p in common_pos], dtype=np.int32)
    phases = np.array([phase_by_pos[p] for p in common_pos], dtype=np.int32)

    for b in range(n_blocks):
        hb = hidden_by_block[b]
        ib = ids_by_block[b]
        for idx, p in enumerate(common_pos):
            hiddens[b, idx] = hb[p]
            if p in ib:
                experts[b, idx] = ib[p]

    return {
        "hiddens": hiddens,   # [n_blocks, T, hidden_dim] fp16
        "experts": experts,   # [n_blocks, T, top_k] int32
        "tokens": tokens,     # [T] int32
        "phases": phases,     # [T] int32 (0=prefill, 1=decode, 2=verify)
        "positions": np.array(common_pos, dtype=np.int32),
        "synthetic_dryrun": False,
    }


def load_w01_trace(w01_dir: str, n_blocks: int = 42, hidden_dim: int = 3072, top_k: int = 16, max_tokens: int = 20000):
    """Load W01 teacher-forced trace directory containing router_trace.jsonl and hidden.f16."""
    w01_path = Path(w01_dir)
    jsonl_path = w01_path / "router_trace.jsonl"
    hidden_path = w01_path / "hidden.f16"
    if not jsonl_path.exists() or not hidden_path.exists():
        raise FileNotFoundError(f"Expected router_trace.jsonl and hidden.f16 in {w01_dir}")

    # Parse router_trace.jsonl: supports {layer/block, t/pos, experts/ids, token_id, phase}
    ids_by_block = defaultdict(dict)
    tok_by_pos = {}
    phase_by_pos = {}
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            blk = int(row.get("block", row.get("layer", -1)))
            pos = int(row.get("pos", row.get("t", -1)))
            ex = row.get("experts", row.get("ids", []))
            if blk < 0 or pos < 0 or not ex:
                continue
            if len(tok_by_pos) >= max_tokens and pos not in tok_by_pos:
                continue
            tok_by_pos[pos] = int(row.get("token_id", row.get("tok", pos % 120832)))
            ph_val = row.get("phase", "decode")
            if isinstance(ph_val, str):
                phase_by_pos[pos] = 0 if ph_val == "prefill" else (2 if ph_val == "verify" else 1)
            else:
                phase_by_pos[pos] = int(ph_val)
            ids_by_block[blk][pos] = np.array(ex[:top_k], dtype=np.int32)

    positions = sorted(tok_by_pos.keys())
    T = len(positions)
    if T == 0:
        raise ValueError(f"No routing records found in {jsonl_path}")

    raw_h = np.fromfile(hidden_path, dtype=np.float16)
    # W01 dumps hidden.f16 as [41, T_full, 3072] (blk.1..41) or [42, T_full, 3072] (blk.0..41)
    if raw_h.size % (42 * hidden_dim) == 0:
        t_full = raw_h.size // (42 * hidden_dim)
        h_all = raw_h.reshape(42, t_full, hidden_dim)[:, :T, :]
    elif raw_h.size % (41 * hidden_dim) == 0:
        t_full = raw_h.size // (41 * hidden_dim)
        h_41 = raw_h.reshape(41, t_full, hidden_dim)[:, :T, :]
        h_all = np.zeros((42, T, hidden_dim), dtype=np.float16)
        h_all[1:] = h_41
        h_all[0] = h_41[0]
    else:
        raise ValueError(f"Unexpected hidden.f16 size {raw_h.size} for hidden_dim={hidden_dim}")

    experts = np.full((n_blocks, T, top_k), -1, dtype=np.int32)
    for b in range(1, n_blocks):
        ib = ids_by_block.get(b, {})
        for idx, p in enumerate(positions):
            if p in ib:
                experts[b, idx, :len(ib[p])] = ib[p]

    tokens = np.array([tok_by_pos[p] for p in positions], dtype=np.int32)
    phases = np.array([phase_by_pos[p] for p in positions], dtype=np.int32)
    return {
        "hiddens": h_all[:n_blocks],
        "experts": experts,
        "tokens": tokens,
        "phases": phases,
        "positions": np.array(positions, dtype=np.int32),
        "synthetic_dryrun": False,
    }


def generate_synthetic_dryrun_trace(T: int = 4000, n_blocks: int = 42, hidden_dim: int = 3072, n_experts: int = 512, top_k: int = 16, seed: int = 42):
    """Generate a synthetic Hy4.1-geometry hidden+router trace ONLY for end-to-end pipeline dry-run validation.
    Models residual-stream drift across 42 layers, Zipfian expert bias, and token-conditioned domain topics.
    Strictly labeled synthetic_dryrun=True; never represents real Hy4.1-Flash weights.
    """
    rng = np.random.default_rng(seed)
    n_topics = 16
    topic_len = 64
    # Low-rank latent factors (rank 64) embedded in 3072-D residual stream
    latent_dim = 64
    basis = rng.normal(0.0, 1.0 / math.sqrt(latent_dim), size=(latent_dim, hidden_dim)).astype(np.float32)
    topic_vecs = rng.normal(0.0, 1.0, size=(n_topics, latent_dim)).astype(np.float32)
    tok_table = rng.normal(0.0, 0.4, size=(4096, latent_dim)).astype(np.float32)

    tokens = np.empty(T, dtype=np.int32)
    phases = np.ones(T, dtype=np.int32)
    phases[: min(512, T // 4)] = 0
    z0 = np.empty((T, latent_dim), dtype=np.float32)
    for t in range(T):
        topic = (t // topic_len) % n_topics
        tok = int(topic * 200 + rng.integers(0, 256))
        tokens[t] = tok
        z0[t] = topic_vecs[topic] + tok_table[tok % 4096] + rng.normal(0.0, 0.25, size=latent_dim)

    # Zipfian per-layer router bias + latent projection
    hiddens = np.empty((n_blocks, T, hidden_dim), dtype=np.float16)
    experts = np.full((n_blocks, T, top_k), -1, dtype=np.int32)
    z_cur = z0.copy()
    for b in range(n_blocks):
        hiddens[b] = (z_cur @ basis).astype(np.float16)
        if b >= 1:
            r_proj = rng.normal(0.0, 0.6, size=(latent_dim, n_experts)).astype(np.float32)
            # Zipfian popularity bias (matches real MoE skew)
            ranks = np.arange(1, n_experts + 1, dtype=np.float32)
            perm = rng.permutation(n_experts)
            bias = np.zeros(n_experts, dtype=np.float32)
            bias[perm] = 2.0 / np.power(ranks, 0.35) - 0.8
            scores = z_cur @ r_proj + bias[None, :] + rng.normal(0.0, 0.15, size=(T, n_experts)).astype(np.float32)
            topk_idx = np.argpartition(-scores, top_k, axis=1)[:, :top_k]
            # Sort top_k descending
            row_idx = np.arange(T)[:, None]
            order = np.argsort(-scores[row_idx, topk_idx], axis=1)
            experts[b] = topk_idx[row_idx, order].astype(np.int32)
        # Smooth residual evolution between layers
        drift = rng.normal(0.0, 0.18, size=(T, latent_dim)).astype(np.float32)
        rot = np.eye(latent_dim, dtype=np.float32) * 0.94 + rng.normal(0.0, 0.03, size=(latent_dim, latent_dim)).astype(np.float32)
        z_cur = z_cur @ rot + drift
        z_cur /= (np.linalg.norm(z_cur, axis=1, keepdims=True) / math.sqrt(latent_dim) + 1e-6)

    return {
        "hiddens": hiddens,
        "experts": experts,
        "tokens": tokens,
        "phases": phases,
        "positions": np.arange(T, dtype=np.int32),
        "synthetic_dryrun": True,
    }


def export_route_sim_jsonl(trace: dict, out_jsonl: str, out_w06_counts: str = None):
    """Export trace to route_sim.py JSONL format and W06 answer-only counts."""
    experts = trace["experts"]
    phases = trace["phases"]
    n_blocks, T, top_k = experts.shape
    phase_names = {0: "prefill", 1: "decode", 2: "decode"}

    counts_decode = defaultdict(Counter)
    with open(out_jsonl, "w") as f:
        for b in range(1, n_blocks):
            for t in range(T):
                ex = [int(e) for e in experts[b, t] if e >= 0]
                if not ex:
                    continue
                ph = phase_names.get(int(phases[t]), "decode")
                f.write(json.dumps({"t": t, "layer": b, "experts": ex, "phase": ph}) + "\n")
                if ph == "decode":
                    for e in ex:
                        counts_decode[b][e] += 1

    if out_w06_counts:
        with open(out_w06_counts, "w") as f:
            for b in sorted(counts_decode):
                for e, c in counts_decode[b].most_common():
                    f.write(f"{b} {e} {c}\n")


class VariantALayerMLP(nn.Module):
    def __init__(self, hidden_dim: int, rank: int, n_experts: int, use_history: bool = True):
        super().__init__()
        self.w1 = nn.Linear(hidden_dim, rank, bias=True)
        self.w2 = nn.Linear(rank, n_experts, bias=True)
        self.use_history = use_history
        if use_history:
            self.w_hist = nn.Embedding(n_experts, rank)
            nn.init.normal_(self.w_hist.weight, std=0.02)
        else:
            self.w_hist = None

    def forward(self, x, hist_ids=None):
        z = self.w1(x)
        if self.w_hist is not None and hist_ids is not None:
            valid = hist_ids >= 0
            safe_ids = hist_ids.clamp(min=0)
            h_emb = self.w_hist(safe_ids) * valid.unsqueeze(-1).to(z.dtype)
            z = z + h_emb.sum(dim=-2)
        z = F.silu(z)
        return self.w2(z)


class VariantBMultiLayerNet(nn.Module):
    def __init__(self, hidden_dim: int, enc_rank: int, n_experts: int, n_targets: int, tok_buckets: int = 4096):
        super().__init__()
        self.enc = nn.Linear(hidden_dim, enc_rank, bias=True)
        self.tok_buckets = tok_buckets
        self.tok_emb = nn.Embedding(tok_buckets, enc_rank) if tok_buckets > 0 else None
        if self.tok_emb is not None:
            nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.heads = nn.ModuleList([nn.Linear(enc_rank, n_experts, bias=True) for _ in range(n_targets)])

    def encode(self, x, tok_bucket_ids=None):
        z = self.enc(x)
        if self.tok_emb is not None and tok_bucket_ids is not None:
            z = z + self.tok_emb(tok_bucket_ids)
        return F.silu(z)

    def forward_all(self, x, tok_bucket_ids=None):
        z = self.encode(x, tok_bucket_ids)
        return [head(z) for head in self.heads]


def make_multihot(ids: torch.Tensor, n_experts: int) -> torch.Tensor:
    y = torch.zeros((ids.shape[0], n_experts), device=ids.device, dtype=torch.float32)
    valid = ids >= 0
    if valid.all():
        y.scatter_(1, ids.long(), 1.0)
    else:
        for i in range(ids.shape[0]):
            v = ids[i][valid[i]].long()
            if v.numel() > 0:
                y[i, v] = 1.0
    return y


def compute_recall_at_k(logits: torch.Tensor, true_ids: torch.Tensor, ks=(16, 24, 32)):
    out = {}
    max_k = max(ks)
    topk_pred = torch.topk(logits, k=max_k, dim=-1).indices  # [N, max_k]
    N = true_ids.shape[0]
    true_k = true_ids.shape[1]
    for k in ks:
        pred_k = topk_pred[:, :k]
        # Broadcast match: [N, true_k, 1] == [N, 1, k]
        hits = (true_ids.unsqueeze(2) == pred_k.unsqueeze(1)).any(dim=2).float().sum().item()
        out[k] = hits / (N * true_k)
    return out


def quantize_row_i8(w_f32: np.ndarray):
    amax = np.max(np.abs(w_f32), axis=1)
    scales = np.where(amax > 1e-8, amax / 127.0, 1.0).astype(np.float16)
    inv = 1.0 / scales.astype(np.float32)
    q = np.clip(np.rint(w_f32 * inv[:, None]), -127, 127).astype(np.int8)
    return q, scales


def pack_expertnet_bin_variant_a(models: dict, n_blocks: int, hidden_dim: int, n_experts: int,
                                 rank: int, delta: int, use_history: bool, out_path: str):
    """Export trained Variant A per-layer MLPs to INT8 expertnet.bin."""
    entries = sorted(models.keys())  # list of (src_block, dst_block)
    n_entries = len(entries)
    flags = FLAG_HISTORY_EMB if use_history else 0
    hdr = struct.pack(
        "<4s15I",
        EXPN_MAGIC, EXPN_VERSION, 1, 0,  # variant=1 (CrossLayerMLP), dtype=0 (Int8)
        n_blocks, hidden_dim, n_experts, rank, delta,
        rank if use_history else 0, n_entries, flags, 0, 0, 0, 0,
    )
    desc_fmt = "<iiIIQQQQQQQQ"
    desc_size = struct.calcsize(desc_fmt)
    buf = bytearray(hdr + bytes(n_entries * desc_size))

    def append_aligned(b: bytes) -> int:
        pad = (-len(buf)) & 63
        if pad:
            buf.extend(bytes(pad))
        off = len(buf)
        buf.extend(b)
        return off

    descs = bytearray()
    for src_b, dst_b in entries:
        m = models[(src_b, dst_b)].cpu()
        w1_q, w1_s = quantize_row_i8(m.w1.weight.detach().numpy().astype(np.float32))
        b1_h = m.w1.bias.detach().numpy().astype(np.float16)
        w2_q, w2_s = quantize_row_i8(m.w2.weight.detach().numpy().astype(np.float32))
        b2_h = m.w2.bias.detach().numpy().astype(np.float16)

        w1_off = append_aligned(w1_q.tobytes())
        w1_s_off = append_aligned(w1_s.tobytes())
        b1_off = append_aligned(b1_h.tobytes())
        w2_off = append_aligned(w2_q.tobytes())
        w2_s_off = append_aligned(w2_s.tobytes())
        b2_off = append_aligned(b2_h.tobytes())

        wh_off = 0
        wh_s_off = 0
        if use_history and m.w_hist is not None:
            wh_q, wh_s = quantize_row_i8(m.w_hist.weight.detach().numpy().astype(np.float32))
            wh_off = append_aligned(wh_q.tobytes())
            wh_s_off = append_aligned(wh_s.tobytes())

        descs.extend(struct.pack(
            desc_fmt, src_b, dst_b, 1, rank,
            w1_off, w1_s_off, b1_off, w2_off, w2_s_off, b2_off, wh_off, wh_s_off,
        ))

    buf[len(hdr):len(hdr) + len(descs)] = descs
    with open(out_path, "wb") as f:
        f.write(buf)
    return len(buf)


def pack_expertnet_bin_variant_b(model: VariantBMultiLayerNet, target_blocks: list, n_blocks: int,
                                 hidden_dim: int, n_experts: int, enc_rank: int, out_path: str):
    """Export trained Variant B shared-encoder + multi-layer heads to INT8 expertnet.bin."""
    m = model.cpu()
    n_entries = len(target_blocks)
    flags = FLAG_SHARED_ENCODER | (FLAG_TOKEN_HASH if m.tok_emb is not None else 0)
    hdr = struct.pack(
        "<4s15I",
        EXPN_MAGIC, EXPN_VERSION, 2, 0,  # variant=2 (SpecDecUnion), dtype=0 (Int8)
        n_blocks, hidden_dim, n_experts, enc_rank, 0, 0,
        n_entries, flags, m.tok_buckets, enc_rank if m.tok_buckets > 0 else 0, enc_rank, 0,
    )
    shared_fmt = "<8Q"
    desc_fmt = "<iiIIQQQQQQQQ"
    shared_size = struct.calcsize(shared_fmt)
    desc_size = struct.calcsize(desc_fmt)
    buf = bytearray(hdr + bytes(shared_size + n_entries * desc_size))

    def append_aligned(b: bytes) -> int:
        pad = (-len(buf)) & 63
        if pad:
            buf.extend(bytes(pad))
        off = len(buf)
        buf.extend(b)
        return off

    we_q, we_s = quantize_row_i8(m.enc.weight.detach().numpy().astype(np.float32))
    be_h = m.enc.bias.detach().numpy().astype(np.float16)
    we_off = append_aligned(we_q.tobytes())
    we_s_off = append_aligned(we_s.tobytes())
    be_off = append_aligned(be_h.tobytes())
    wt_off = 0
    wt_s_off = 0
    if m.tok_emb is not None:
        wt_q, wt_s = quantize_row_i8(m.tok_emb.weight.detach().numpy().astype(np.float32))
        wt_off = append_aligned(wt_q.tobytes())
        wt_s_off = append_aligned(wt_s.tobytes())
    shared_bytes = struct.pack(shared_fmt, we_off, we_s_off, be_off, wt_off, wt_s_off, 0, 0, 0)

    descs = bytearray()
    for idx, dst_b in enumerate(target_blocks):
        head = m.heads[idx]
        w2_q, w2_s = quantize_row_i8(head.weight.detach().numpy().astype(np.float32))
        b2_h = head.bias.detach().numpy().astype(np.float16)
        w2_off = append_aligned(w2_q.tobytes())
        w2_s_off = append_aligned(w2_s.tobytes())
        b2_off = append_aligned(b2_h.tobytes())
        descs.extend(struct.pack(desc_fmt, 0, dst_b, 2, enc_rank, 0, 0, 0, w2_off, w2_s_off, b2_off, 0, 0))

    p0 = len(hdr)
    buf[p0:p0 + shared_size] = shared_bytes
    buf[p0 + shared_size:p0 + shared_size + len(descs)] = descs
    with open(out_path, "wb") as f:
        f.write(buf)
    return len(buf)


def simulate_prefetch_cache(true_experts_test: np.ndarray, pred_topk_test: dict, slots_per_layer: int,
                            n_experts: int = 512, prefetch_k: int = 24, max_prefetch: int = 12,
                            pcie_bw_gbs: float = 13.2, expert_mb: float = 1.82, layer_compute_ms: float = 0.55,
                            delta_layers: int = 3, train_counts: dict = None):
    """Simulate LiveExpertCache (decaying heat) WITH vs WITHOUT ExpertNet lookahead prefetch."""
    n_blocks, T, top_k = true_experts_test.shape
    lead_time_ms = delta_layers * layer_compute_ms
    # How many experts can finish transferring over PCIe 3.0 during delta_layers of compute:
    pcie_slots_in_lead = int((pcie_bw_gbs * lead_time_ms) / expert_mb)
    effective_prefetch_cap = min(max_prefetch, max(1, pcie_slots_in_lead))

    tot_picks = 0
    base_hits = 0
    base_sync_misses = 0
    pref_hits_resident = 0
    pref_hits_hidden = 0
    pref_sync_misses = 0
    pref_bytes_mb = 0.0
    pref_issued = 0

    for b in range(1, n_blocks):
        if b not in pred_topk_test:
            continue
        # Initialize both caches identically from train profile top-S
        if train_counts and b in train_counts:
            order = sorted(range(n_experts), key=lambda e: (-train_counts[b].get(e, 0), e))
        else:
            order = list(range(n_experts))
        init_set = set(order[:slots_per_layer])

        res_base = set(init_set)
        heat_base = defaultdict(float)
        res_pref = set(init_set)
        heat_pref = defaultdict(float)

        preds_b = pred_topk_test[b]  # [T, K]
        for t in range(T):
            tr = [int(e) for e in true_experts_test[b, t] if e >= 0]
            tot_picks += len(tr)

            # 1) Baseline LiveExpertCache (heat with decay, 1 swap/tok/layer)
            missed_b = []
            for e in tr:
                heat_base[e] += 1.0
                if e in res_base:
                    base_hits += 1
                else:
                    base_sync_misses += 1
                    missed_b.append(e)
            if (t + 1) % 256 == 0:
                for k in heat_base:
                    heat_base[k] *= 0.9
            if missed_b:
                up = max(missed_b, key=lambda e: heat_base[e])
                down = min(res_base, key=lambda e: heat_base[e])
                if heat_base[up] > heat_base[down] * 1.25 + 1.0:
                    res_base.remove(down)
                    res_base.add(up)

            # 2) ExpertNet Async Lookahead Prefetch + LiveExpertCache
            # At layer b - delta, ExpertNet prefetches up to effective_prefetch_cap non-resident predicted experts
            staging = set()
            cand = preds_b[t][:prefetch_k]
            for e in cand:
                e = int(e)
                if e not in res_pref and len(staging) < effective_prefetch_cap:
                    staging.add(e)
                    pref_issued += 1
                    pref_bytes_mb += expert_mb

            missed_p = []
            for e in tr:
                heat_pref[e] += 1.0
                if e in res_pref:
                    pref_hits_resident += 1
                elif e in staging:
                    pref_hits_hidden += 1
                    missed_p.append(e)  # already landed in staging -> 0 ms stall, eligible to promote
                else:
                    pref_sync_misses += 1
                    missed_p.append(e)
            if (t + 1) % 256 == 0:
                for k in heat_pref:
                    heat_pref[k] *= 0.9
            if missed_p:
                up = max(missed_p, key=lambda e: heat_pref[e])
                down = min(res_pref, key=lambda e: heat_pref[e])
                if heat_pref[up] > heat_pref[down] * 1.25 + 1.0:
                    res_pref.remove(down)
                    res_pref.add(up)

    return {
        "slots_per_layer": slots_per_layer,
        "effective_prefetch_cap": effective_prefetch_cap,
        "total_picks": tot_picks,
        "base_hit_rate": base_hits / max(1, tot_picks),
        "base_sync_misses_per_tok": base_sync_misses / max(1, T),
        "pref_resident_hit_rate": pref_hits_resident / max(1, tot_picks),
        "pref_hidden_hit_rate": pref_hits_hidden / max(1, tot_picks),
        "pref_total_zero_stall_rate": (pref_hits_resident + pref_hits_hidden) / max(1, tot_picks),
        "pref_sync_misses_per_tok": pref_sync_misses / max(1, T),
        "sync_miss_reduction_pct": 100.0 * (base_sync_misses - pref_sync_misses) / max(1, base_sync_misses),
        "prefetch_mb_per_tok": pref_bytes_mb / max(1, T),
    }


def train_bakeoff(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.w01_dir:
        print(f"[ExpertNet] Loading W01 trace dir {args.w01_dir} on {device}...")
        trace = load_w01_trace(args.w01_dir, n_blocks=args.n_blocks, max_tokens=args.max_tokens)
    elif args.synthetic_dryrun > 0:
        print(f"[ExpertNet] Generating SYNTHETIC DRY-RUN trace (T={args.synthetic_dryrun}) on {device} (NOT real Hy4.1 weights)...")
        trace = generate_synthetic_dryrun_trace(T=args.synthetic_dryrun, n_blocks=args.n_blocks, n_experts=args.n_experts)
    else:
        print(f"[ExpertNet] Loading TRC1 trace {args.trace} on {device}...")
        trace = load_trc1_trace(args.trace, n_blocks=args.n_blocks, max_tokens=args.max_tokens)
    hiddens = trace["hiddens"]  # [B, T, D] fp16
    experts = trace["experts"]  # [B, T, 16] int32
    tokens = trace["tokens"]    # [T] int32
    n_blocks, T, D = hiddens.shape
    E = args.n_experts

    os.makedirs(args.out_dir, exist_ok=True)
    if args.export_jsonl:
        export_route_sim_jsonl(trace, args.export_jsonl, args.export_w06_counts)
        print(f"[ExpertNet] Exported route_sim JSONL to {args.export_jsonl}")

    n_train = int(T * 0.70)
    n_val = int(T * 0.85)
    print(f"[ExpertNet] Split T={T}: train=[0..{n_train}), val=[{n_train}..{n_val}), test=[{n_val}..{T})")

    train_counts = {b: Counter(experts[b, :n_train].reshape(-1).tolist()) for b in range(1, n_blocks)}
    results = {
        "synthetic_dryrun": bool(trace.get("synthetic_dryrun", False)),
        "T": T, "train": n_train, "val": n_val - n_train, "test": T - n_val,
        "variant_a": {}, "variant_b": {},
    }

    # --- VARIANT A: Cross-Layer Low-Rank MLP (delta sweep: 2, 3, 4) ---
    best_a_delta = None
    best_a_r24 = -1.0
    best_a_models = None
    best_a_preds = None

    for delta in [int(x) for x in args.deltas.split(",")]:
        t0 = time.time()
        models = {}
        r16_list, r24_list, r32_list = [], [], []
        test_preds = {}
        pos_weight = torch.full((E,), 12.0, device=device)

        for dst_b in range(1, n_blocks):
            src_b = max(0, dst_b - delta)
            use_hist = (src_b >= 1) and args.use_history
            x_tr = torch.from_numpy(hiddens[src_b, :n_train]).to(device=device, dtype=torch.float32)
            y_tr_ids = torch.from_numpy(experts[dst_b, :n_train]).to(device=device)
            h_tr = torch.from_numpy(experts[src_b, :n_train]).to(device=device) if use_hist else None

            x_te = torch.from_numpy(hiddens[src_b, n_val:]).to(device=device, dtype=torch.float32)
            y_te_ids = torch.from_numpy(experts[dst_b, n_val:]).to(device=device)
            h_te = torch.from_numpy(experts[src_b, n_val:]).to(device=device) if use_hist else None

            model = VariantALayerMLP(D, args.rank_a, E, use_history=use_hist).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
            bs = args.batch_size
            for epoch in range(args.epochs_a):
                perm = torch.randperm(n_train, device=device)
                for i in range(0, n_train, bs):
                    idx = perm[i:i + bs]
                    xb = x_tr[idx]
                    yb = make_multihot(y_tr_ids[idx], E)
                    hb = h_tr[idx] if use_hist else None
                    logits = model(xb, hb)
                    loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()

            model.eval()
            with torch.no_grad():
                logits_te = model(x_te, h_te)
                rec = compute_recall_at_k(logits_te, y_te_ids, ks=(16, 24, 32))
                r16_list.append(rec[16])
                r24_list.append(rec[24])
                r32_list.append(rec[32])
                test_preds[dst_b] = torch.topk(logits_te, k=32, dim=-1).indices.cpu().numpy()
            models[(src_b, dst_b)] = model

        mean_r16 = float(np.mean(r16_list))
        mean_r24 = float(np.mean(r24_list))
        mean_r32 = float(np.mean(r32_list))
        dt = time.time() - t0
        print(f"[Variant A] delta={delta} rank={args.rank_a} hist={args.use_history}: "
              f"Recall@16={mean_r16*100:.2f}% Recall@24={mean_r24*100:.2f}% Recall@32={mean_r32*100:.2f}% ({dt:.1f}s)")

        sim_1gpu_maya = simulate_prefetch_cache(
            experts[:, n_val:, :], test_preds, slots_per_layer=224, delta_layers=delta,
            expert_mb=1.82, train_counts=train_counts,
        )
        sim_1gpu_q3k = simulate_prefetch_cache(
            experts[:, n_val:, :], test_preds, slots_per_layer=108, delta_layers=delta,
            expert_mb=4.0, train_counts=train_counts,
        )
        results["variant_a"][f"delta_{delta}"] = {
            "recall_16": mean_r16, "recall_24": mean_r24, "recall_32": mean_r32,
            "train_sec": dt,
            "sim_1gpu_maya_s": sim_1gpu_maya,
            "sim_1gpu_q3_k": sim_1gpu_q3k,
        }
        if delta == args.export_delta or (best_a_models is None and mean_r24 > best_a_r24):
            best_a_delta = delta
            best_a_r24 = mean_r24
            best_a_models = models
            best_a_preds = test_preds

    # Export Variant A binary
    # Keep unique src_block -> dst_block entries (src = dst - delta, for dst >= delta)
    export_a_models = {k: v for k, v in best_a_models.items() if k[1] - k[0] == best_a_delta}
    out_a = os.path.join(args.out_dir, "expertnet_variant_a.bin")
    sz_a = pack_expertnet_bin_variant_a(export_a_models, n_blocks, D, E, args.rank_a, best_a_delta, args.use_history, out_a)
    print(f"[Variant A] Exported {out_a} ({sz_a / (1024*1024):.2f} MB, delta={best_a_delta})")

    # --- VARIANT B: SpecDec Token-Conditioned Lookahead (K=5..8 window union) ---
    t0 = time.time()
    target_blocks = list(range(1, n_blocks))
    model_b = VariantBMultiLayerNet(D, args.rank_b, E, len(target_blocks), tok_buckets=4096).to(device)
    opt_b = torch.optim.AdamW(model_b.parameters(), lr=args.lr, weight_decay=1e-3)
    pos_weight = torch.full((E,), 12.0, device=device)

    x0_tr = torch.from_numpy(hiddens[0, :n_train]).to(device=device, dtype=torch.float32)
    x0_te = torch.from_numpy(hiddens[0, n_val:]).to(device=device, dtype=torch.float32)
    tok_b_tr = torch.from_numpy(hash_token_id_np(tokens[:n_train], 4096)).to(device=device)
    tok_b_te = torch.from_numpy(hash_token_id_np(tokens[n_val:], 4096)).to(device=device)
    y_all_tr = torch.from_numpy(experts[1:, :n_train]).to(device=device)  # [41, n_train, 16]
    y_all_te = torch.from_numpy(experts[1:, n_val:]).to(device=device)    # [41, n_test, 16]

    bs = args.batch_size
    for epoch in range(args.epochs_b):
        perm = torch.randperm(n_train, device=device)
        for i in range(0, n_train, bs):
            idx = perm[i:i + bs]
            z = model_b.encode(x0_tr[idx], tok_b_tr[idx])
            loss = 0.0
            for li, head in enumerate(model_b.heads):
                yb = make_multihot(y_all_tr[li, idx], E)
                loss = loss + F.binary_cross_entropy_with_logits(head(z), yb, pos_weight=pos_weight)
            loss = loss / len(model_b.heads)
            opt_b.zero_grad(set_to_none=True)
            loss.backward()
            opt_b.step()

    model_b.eval()
    with torch.no_grad():
        logits_b_all = model_b.forward_all(x0_te, tok_b_te)  # list of 41 x [n_test, 512]
        r16_b, r24_b, r32_b = [], [], []
        union_recalls = {}
        for li in range(len(target_blocks)):
            rec = compute_recall_at_k(logits_b_all[li], y_all_te[li], ks=(16, 24, 32))
            r16_b.append(rec[16])
            r24_b.append(rec[24])
            r32_b.append(rec[32])

        # Evaluate whole-window SpecDec union prediction for K=6 and K=8
        n_test = x0_te.shape[0]
        for K in (5, 6, 8):
            u_hits_32, u_hits_64, u_tot = 0, 0, 0
            for li in range(len(target_blocks)):
                probs = torch.sigmoid(logits_b_all[li])  # [n_test, 512]
                y_te_np = y_all_te[li].cpu().numpy()
                for w0 in range(0, n_test - K, K):
                    # Analytic union probability: 1 - prod(1 - p_t)
                    p_union = 1.0 - torch.prod(1.0 - probs[w0:w0 + K], dim=0)
                    top64 = set(torch.topk(p_union, k=64).indices.cpu().tolist())
                    top32 = set(torch.topk(p_union, k=32).indices.cpu().tolist())
                    true_union = set(int(e) for e in y_te_np[w0:w0 + K].reshape(-1) if e >= 0)
                    u_tot += len(true_union)
                    u_hits_32 += len(true_union & top32)
                    u_hits_64 += len(true_union & top64)
            union_recalls[f"K{K}"] = {
                "union_recall_32": u_hits_32 / max(1, u_tot),
                "union_recall_64": u_hits_64 / max(1, u_tot),
                "avg_unique_true_experts": u_tot / max(1, len(target_blocks) * ((n_test - K) // K)),
            }

    dt_b = time.time() - t0
    out_b = os.path.join(args.out_dir, "expertnet_variant_b.bin")
    sz_b = pack_expertnet_bin_variant_b(model_b, target_blocks, n_blocks, D, E, args.rank_b, out_b)
    results["variant_b"] = {
        "per_tok_recall_16": float(np.mean(r16_b)),
        "per_tok_recall_24": float(np.mean(r24_b)),
        "per_tok_recall_32": float(np.mean(r32_b)),
        "union_windows": union_recalls,
        "vram_mb": sz_b / (1024 * 1024),
        "train_sec": dt_b,
    }
    print(f"[Variant B] enc_rank={args.rank_b} ({sz_b/(1024*1024):.2f} MB): "
          f"PerTok R@24={np.mean(r24_b)*100:.2f}% R@32={np.mean(r32_b)*100:.2f}% | "
          f"SpecDec K=6 Union R@64={union_recalls['K6']['union_recall_64']*100:.2f}% ({dt_b:.1f}s)")

    # Write default expertnet.bin symlink/copy of winner
    winner = out_a if best_a_r24 >= float(np.mean(r24_b)) else out_b
    default_bin = os.path.join(args.out_dir, "expertnet.bin")
    with open(winner, "rb") as src_f, open(default_bin, "wb") as dst_f:
        dst_f.write(src_f.read())
    results["winner_bin"] = os.path.basename(winner)

    with open(os.path.join(args.out_dir, "bakeoff_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[ExpertNet] Saved results to {os.path.join(args.out_dir, 'bakeoff_results.json')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--trace", help="TRC1 binary trace file from Strata")
    src.add_argument("--w01-dir", help="W01 trace directory containing router_trace.jsonl and hidden.f16")
    src.add_argument("--synthetic-dryrun", type=int, default=0,
                     help="Generate synthetic Hy4.1-geometry trace of N tokens for pipeline dry-run validation only")
    ap.add_argument("--out-dir", required=True, help="Output directory for expertnet.bin and metrics")
    ap.add_argument("--export-jsonl", help="Optional path to write route_sim.py JSONL trace")
    ap.add_argument("--export-w06-counts", help="Optional path to write W06 answer-only counts")
    ap.add_argument("--n-blocks", type=int, default=42)
    ap.add_argument("--n-experts", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=20000)
    ap.add_argument("--deltas", default="2,3,4")
    ap.add_argument("--export-delta", type=int, default=3)
    ap.add_argument("--rank-a", type=int, default=128)
    ap.add_argument("--rank-b", type=int, default=256)
    ap.add_argument("--use-history", action="store_true", default=True)
    ap.add_argument("--epochs-a", type=int, default=12)
    ap.add_argument("--epochs-b", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    args = ap.parse_args()
    train_bakeoff(args)


if __name__ == "__main__":
    main()
