"""Form-A pure-PyTorch/NumPy U-1 (Sloane Had.16.3 + Zero-Perm ActGram-EF) calibration helper.

Provides a zero-custom-CUDA, zero-new-dependency reference quantizer and
safetensors-compatible loader for compressing frozen base linear trunks (e.g.
Qwen3.8-27B BF16 ~54 GB -> ~15.5 GB at 4.500 bpw g=32 with L0/L63 MXFP8 cliff
protection) while staying 100% compatible with standard PyTorch / Transformers / vLLM.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import safetensors.torch as st_torch
import torch
from torch import nn

_HAD_16_3_STRINGS: tuple[str, ...] = (
    "++++++++++++++++",
    "+-+-+-+-+-+-+-+-",
    "++--++--++--++--",
    "+--++--++--++--+",
    "++++----++++----",
    "+-+--+-++-+--+-+",
    "++----++++----++",
    "+--+-++-+--+-++-",
    "++++++++--------",
    "+++-+------+-+++",
    "++-+---+--+-+++-",
    "++---++---+++--+",
    "+-++-+---+--+-++",
    "+-+---++-+-+++--",
    "+--++-+--++--+-+",
    "+---++-+-+++--+-",
)

SLOANE_HAD_16_3_INT: tuple[tuple[int, ...], ...] = tuple(
    tuple(1 if ch == "+" else -1 for ch in row) for row in _HAD_16_3_STRINGS
)

U1_GROUP_SIZE: int = 32
U1_BPW: float = 4.5
MXFP8_GROUP_SIZE: int = 32
MXFP8_BPW: float = 8.25


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def get_sloane_had16_3_matrix(
    *, dtype: torch.dtype = torch.float64, device: Optional[torch.device] = None
) -> torch.Tensor:
    """Return normalized 16x16 Sloane Had.16.3 orthogonal matrix ``R = 0.25 * H``."""
    h = torch.tensor(SLOANE_HAD_16_3_INT, dtype=dtype, device=device)
    return h * 0.25


def verify_had16_3_orthogonality() -> dict[str, Any]:
    """Verify exact integer ``H^T H = 16 I`` and normalized FP64 orthogonality of Sloane Had.16.3."""
    h_int = np.array(SLOANE_HAD_16_3_INT, dtype=np.int64)
    _require(h_int.shape == (16, 16) and bool(np.all((h_int == 1) | (h_int == -1))), "Invalid Had.16.3 entries")
    target = 16 * np.eye(16, dtype=np.int64)
    exact_hth = bool(np.array_equal(h_int.T @ h_int, target))
    exact_hht = bool(np.array_equal(h_int @ h_int.T, target))
    _require(exact_hth and exact_hht, "Sloane Had.16.3 failed exact integer H^T H = 16 I")
    row0_ones = bool(np.all(h_int[0] == 1))
    zero_sum_rows = int(np.sum(np.sum(h_int[1:], axis=1) == 0))
    _require(row0_ones and zero_sum_rows == 15, "Sloane Had.16.3 normalization mismatch")

    r = get_sloane_had16_3_matrix(dtype=torch.float64)
    eye = torch.eye(16, dtype=torch.float64)
    max_err = float(torch.max(torch.abs(r.t() @ r - eye)).item())
    return {
        "order": 16,
        "exact_hth_int": exact_hth,
        "exact_hht_int": exact_hht,
        "zero_sum_rows": zero_sum_rows,
        "max_orth_err_f64": max_err,
    }


def apply_had16_3(x: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    """Apply block-16 Sloane Had.16.3 rotation along the last dimension (``K % 16 == 0``)."""
    _require(x.ndim >= 1 and x.shape[-1] > 0 and (x.shape[-1] % 16) == 0,
             f"Last dim must be positive multiple of 16, got {tuple(x.shape)}")
    r = get_sloane_had16_3_matrix(dtype=x.dtype, device=x.device)
    mat = r if inverse else r.t()
    orig_shape = x.shape
    blocks = x.reshape(-1, orig_shape[-1] // 16, 16)
    rotated = blocks @ mat
    return rotated.reshape(orig_shape)


def check_a16_syndrome_torch(y: torch.Tensor) -> torch.Tensor:
    """Check Extended Hamming ``[16, 11, 4]`` parity syndrome across ``(..., 16)`` integer blocks."""
    _require(y.shape[-1] == 16, f"Expected last dim 16, got {tuple(y.shape)}")
    bits = (y.to(torch.int64).abs() & 1)
    p0 = bits.sum(dim=-1) & 1
    p1 = bits[..., 1::2].sum(dim=-1) & 1
    p2 = (bits[..., 2] ^ bits[..., 3] ^ bits[..., 6] ^ bits[..., 7] ^ bits[..., 10] ^ bits[..., 11] ^ bits[..., 14] ^ bits[..., 15]) & 1
    p4 = (bits[..., 4] ^ bits[..., 5] ^ bits[..., 6] ^ bits[..., 7] ^ bits[..., 12] ^ bits[..., 13] ^ bits[..., 14] ^ bits[..., 15]) & 1
    p8 = bits[..., 8:16].sum(dim=-1) & 1
    return (p0 | p1 | p2 | p4 | p8) == 0


def _exact_a16_trellis_flips(fc: torch.Tensor, p0: torch.Tensor, syn: torch.Tensor) -> torch.Tensor:
    """Exact minimum-distortion bit-flip decoder over all 2^16 floor/ceil points of A_16.

    Uses the 32-state 4-quadrant syndrome trellis of the [16, 11, 4] extended Hamming
    parity-check matrix (O(1) per 16D block, exact global optimum over all weights 0..16).
    """
    dev = fc.device
    dtype = fc.dtype

    m_vals = torch.arange(16, device=dev, dtype=torch.int64)
    m_bits = ((m_vals.unsqueeze(1) >> torch.arange(4, device=dev, dtype=torch.int64)) & 1).to(dtype)
    b0, b1, b2, b3 = [((m_vals >> k) & 1) for k in range(4)]
    c_idx = (b0 ^ b1 ^ b2 ^ b3) + 2 * (b1 ^ b3) + 4 * (b2 ^ b3)
    pair_masks = []
    for c in range(8):
        pair = m_vals[c_idx == c]
        pair_masks.append((int(pair[0].item()), int(pair[1].item())))

    q_costs = []
    q_masks = []
    for q in range(4):
        all_c = fc[:, 4 * q : 4 * q + 4] @ m_bits.t()
        best_c = []
        best_m = []
        for ma, mb in pair_masks:
            ca, cb = all_c[:, ma], all_c[:, mb]
            choose_a = ca <= cb
            best_c.append(torch.where(choose_a, ca, cb))
            best_m.append(
                torch.where(
                    choose_a,
                    torch.full_like(ca, ma, dtype=torch.int64),
                    torch.full_like(cb, mb, dtype=torch.int64),
                )
            )
        q_costs.append(torch.stack(best_c, dim=1))
        q_masks.append(torch.stack(best_m, dim=1))

    def _merge_halves(cost_a: torch.Tensor, cost_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_costs = []
        h_ca = []
        h_cb = []
        for c_h in range(16):
            p0_h = c_h & 1
            s0_h = (c_h >> 1) & 1
            s1_h = (c_h >> 2) & 1
            p0_b = (c_h >> 3) & 1
            p0_a = p0_h ^ p0_b
            cand_costs = []
            cand_a = []
            cand_b = []
            for s01_b in range(4):
                s0_b = s01_b & 1
                s1_b = (s01_b >> 1) & 1
                cb = p0_b + 2 * s0_b + 4 * s1_b
                ca = p0_a + 2 * (s0_h ^ s0_b) + 4 * (s1_h ^ s1_b)
                cand_costs.append(cost_a[:, ca] + cost_b[:, cb])
                cand_a.append(ca)
                cand_b.append(cb)
            stacked = torch.stack(cand_costs, dim=1)
            best_idx = torch.argmin(stacked, dim=1)
            ca_t = torch.tensor(cand_a, device=dev, dtype=torch.int64)[best_idx]
            cb_t = torch.tensor(cand_b, device=dev, dtype=torch.int64)[best_idx]
            h_costs.append(torch.gather(stacked, 1, best_idx.unsqueeze(1)).squeeze(1))
            h_ca.append(ca_t)
            h_cb.append(cb_t)
        return torch.stack(h_costs, dim=1), torch.stack(h_ca, dim=1), torch.stack(h_cb, dim=1)

    l_cost, l_c0, l_c1 = _merge_halves(q_costs[0], q_costs[1])
    r_cost, r_c2, r_c3 = _merge_halves(q_costs[2], q_costs[3])

    s0 = syn & 1
    s1 = (syn >> 1) & 1
    s2 = (syn >> 2) & 1
    s3 = (syn >> 3) & 1
    p0_r = s3
    p0_l = p0 ^ s3
    u_syn = s0 + 2 * s1 + 4 * s2

    u_grid = torch.arange(8, device=dev, dtype=torch.int64).unsqueeze(0)
    c_l = p0_l.unsqueeze(1) + 2 * u_grid
    c_r = p0_r.unsqueeze(1) + 2 * (u_grid ^ u_syn.unsqueeze(1))
    tot = torch.gather(l_cost, 1, c_l) + torch.gather(r_cost, 1, c_r)
    best_u = torch.argmin(tot, dim=1)
    best_cl = torch.gather(c_l, 1, best_u.unsqueeze(1)).squeeze(1)
    best_cr = torch.gather(c_r, 1, best_u.unsqueeze(1)).squeeze(1)

    c0 = torch.gather(l_c0, 1, best_cl.unsqueeze(1)).squeeze(1)
    c1 = torch.gather(l_c1, 1, best_cl.unsqueeze(1)).squeeze(1)
    c2 = torch.gather(r_c2, 1, best_cr.unsqueeze(1)).squeeze(1)
    c3 = torch.gather(r_c3, 1, best_cr.unsqueeze(1)).squeeze(1)

    m0 = torch.gather(q_masks[0], 1, c0.unsqueeze(1)).squeeze(1)
    m1 = torch.gather(q_masks[1], 1, c1.unsqueeze(1)).squeeze(1)
    m2 = torch.gather(q_masks[2], 1, c2.unsqueeze(1)).squeeze(1)
    m3 = torch.gather(q_masks[3], 1, c3.unsqueeze(1)).squeeze(1)
    mask16 = m0 | (m1 << 4) | (m2 << 8) | (m3 << 12)
    bit_pos = torch.arange(16, device=dev, dtype=torch.int64).unsqueeze(0)
    return ((mask16.unsqueeze(1) >> bit_pos) & 1).to(torch.bool)


def quantize_a16_fast_torch(x: torch.Tensor) -> torch.Tensor:
    """Exact minimum-distortion 16D Barnes-Wall / A_16 lattice quantizer (``0`` syndrome)."""
    _require(x.ndim >= 1 and x.shape[-1] > 0 and (x.shape[-1] % 16) == 0,
             f"Last dim must be positive multiple of 16, got {tuple(x.shape)}")
    orig_shape = x.shape
    xf = x.reshape(-1, 16).to(torch.float64)
    n_blk = xf.shape[0]
    if n_blk == 0:
        return torch.empty(orig_shape, dtype=torch.int32, device=x.device)

    e_val = 2 * torch.round(0.5 * xf).to(torch.int64)
    o_val = 2 * torch.floor(0.5 * xf).to(torch.int64) + 1
    de = (xf - e_val.to(torch.float64)).square()
    do = (xf - o_val.to(torch.float64)).square()

    is_odd = do < de
    out = torch.where(is_odd, o_val, e_val)
    alt = torch.where(is_odd, e_val, o_val)
    fc = torch.abs(de - do)
    bits = is_odd.to(torch.int64)

    p0 = bits.sum(dim=-1) & 1
    s0 = bits[:, 1::2].sum(dim=-1) & 1
    s1 = (bits[:, 2] ^ bits[:, 3] ^ bits[:, 6] ^ bits[:, 7] ^ bits[:, 10] ^ bits[:, 11] ^ bits[:, 14] ^ bits[:, 15]) & 1
    s2 = (bits[:, 4] ^ bits[:, 5] ^ bits[:, 6] ^ bits[:, 7] ^ bits[:, 12] ^ bits[:, 13] ^ bits[:, 14] ^ bits[:, 15]) & 1
    s3 = bits[:, 8:16].sum(dim=-1) & 1
    syn = s0 + (s1 << 1) + (s2 << 2) + (s3 << 3)

    need_fix = (p0 != 0) | (syn != 0)
    if bool(need_fix.any().item()):
        idx = torch.nonzero(need_fix, as_tuple=False).squeeze(-1)
        chunk = 65536
        for off in range(0, idx.shape[0], chunk):
            sub = idx[off : off + chunk]
            flips = _exact_a16_trellis_flips(fc[sub], p0[sub], syn[sub])
            out[sub] = torch.where(flips, alt[sub], out[sub])

    valid = check_a16_syndrome_torch(out)
    _require(bool(valid.all().item()), "A_16 algebraic decoder produced invalid syndrome")
    return out.to(torch.int32).reshape(orig_shape)


def pack_u1_group32_45bpw(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize and pack ``z [M, K]`` into 4.500 bpw ``g=32`` ``A_16`` nibbles + FP16 scales.

    Bit budget per 32 weights: 32 x 4-bit nibbles (16 bytes) + 1 FP16 scale (2 bytes)
    = 18 bytes / 32 weights = 4.500 bits/weight exact.
    """
    _require(z.ndim == 2 and z.shape[0] > 0 and z.shape[1] > 0 and (z.shape[1] % U1_GROUP_SIZE) == 0,
             f"Expected 2D [M, K] with K divisible by 32, got {tuple(z.shape)}")
    _require(bool(torch.isfinite(z).all().item()), "Input tensor contains non-finite values")
    m_rows, k_cols = z.shape
    n_groups = k_cols // U1_GROUP_SIZE
    zg = z.to(torch.float64).reshape(m_rows, n_groups, U1_GROUP_SIZE)
    amax = torch.amax(torch.abs(zg), dim=-1)  # [M, G]
    # Scale so |z / scale| <= 6.2 -> nearest A_16 point stays strictly inside [-8, 7].
    scales_f16 = torch.clamp(amax / 6.2, min=1e-6).to(torch.float16)
    _require(
        bool(torch.isfinite(scales_f16).all().item()),
        "FP16 scale overflow in pack_u1_group32_45bpw: input amax exceeds FP16 dynamic range",
    )
    sc = scales_f16.to(torch.float64).unsqueeze(-1)
    yq = quantize_a16_fast_torch(zg / sc).reshape(m_rows, n_groups, U1_GROUP_SIZE)

    # Safety bump on any rare group exceeding signed 4-bit range [-8, 7]
    for _ in range(4):
        oob = (yq.amin(dim=-1) < -8) | (yq.amax(dim=-1) > 7)
        if not bool(oob.any().item()):
            break
        scales_f16 = torch.where(oob, (scales_f16.to(torch.float32) * 1.15).to(torch.float16), scales_f16)
        _require(
            bool(torch.isfinite(scales_f16).all().item()),
            "FP16 scale overflow in pack_u1_group32_45bpw during range adjustment",
        )
        sc = scales_f16.to(torch.float64).unsqueeze(-1)
        idx_oob = torch.nonzero(oob, as_tuple=False)
        for r_i, g_i in idx_oob.tolist():
            yq[r_i, g_i] = quantize_a16_fast_torch(zg[r_i, g_i] / sc[r_i, g_i])

    _require(bool(((yq >= -8) & (yq <= 7)).all().item()), "A_16 coordinates exceeded [-8, 7] after scale search")
    u4 = (yq + 8).to(torch.uint8).reshape(m_rows, k_cols)
    packed = (u4[:, 0::2] & 0x0F) | ((u4[:, 1::2] & 0x0F) << 4)
    z_q = (yq.to(torch.float64) * sc).reshape(m_rows, k_cols)
    return packed.contiguous(), scales_f16.contiguous(), z_q


def unpack_u1_group32_45bpw(
    packed_nibbles: torch.Tensor,
    scales: torch.Tensor,
    *,
    return_int: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Unpack ``(packed_nibbles, scales)`` back into ``[M, K]`` rotated weights."""
    _require(packed_nibbles.ndim == 2 and scales.ndim == 2, "Expected 2D packed_nibbles and scales")
    m_rows, half_k = packed_nibbles.shape
    k_cols = half_k * 2
    _require(k_cols == scales.shape[1] * U1_GROUP_SIZE and scales.shape[0] == m_rows,
             "Packed shape does not match group_size=32 scales")
    lo = (packed_nibbles & 0x0F).to(torch.int32) - 8
    hi = ((packed_nibbles >> 4) & 0x0F).to(torch.int32) - 8
    y_int = torch.stack([lo, hi], dim=-1).reshape(m_rows, k_cols)
    syndrome_ok = check_a16_syndrome_torch(y_int.reshape(-1, 16))
    _require(bool(syndrome_ok.all().item()), "Corrupted packed A_16 nibbles failed parity check")
    sc = scales.to(torch.float32).unsqueeze(-1)
    z_hat = (y_int.reshape(m_rows, scales.shape[1], U1_GROUP_SIZE).to(torch.float32) * sc).reshape(m_rows, k_cols)
    return (z_hat, y_int) if return_int else z_hat


def compute_input_actgram(activations: torch.Tensor, *, normalize: bool = True) -> torch.Tensor:
    """Compute calibration input Gram matrix ``H = (X^T X) / N`` in FP64."""
    _require(activations.ndim in (2, 3) and activations.shape[-1] > 0,
             f"Expected 2D or 3D activations, got {tuple(activations.shape)}")
    x2d = activations.reshape(-1, activations.shape[-1]).to(torch.float64)
    h = x2d.t() @ x2d
    if normalize and x2d.shape[0] > 0:
        h = h / float(x2d.shape[0])
    return 0.5 * (h + h.t())


def _compute_actgram_ef_chol(h_rot: torch.Tensor, *, damp_rel: float = 0.01) -> torch.Tensor:
    """Compute Zero-Perm reverse-order Cholesky inverse factor ``L_chol = U^{-T}`` in FP64."""
    d = h_rot.shape[0]
    rev = torch.arange(d - 1, -1, -1, device=h_rot.device)
    h_rev = h_rot[rev][:, rev].clone()
    orig_diag = torch.diagonal(h_rev).clone()
    mean_diag = max(float(torch.mean(orig_diag).item()), 1e-12)
    eye = torch.eye(d, dtype=torch.float64, device=h_rot.device)

    for dm in (float(damp_rel), 0.05, 0.20, 0.50):
        h_rev.diagonal().copy_(orig_diag + max(dm * mean_diag, 1e-8))
        try:
            l_f = torch.linalg.cholesky(h_rev)
            c_inv = torch.linalg.solve_triangular(l_f, eye, upper=False)
            l_chol = torch.flip(c_inv.t(), dims=(0, 1)).contiguous()
            if bool(torch.isfinite(l_chol).all().item()):
                return l_chol
        except RuntimeError:
            continue
    raise ValueError("ActGram-EF Cholesky factorization failed even after damping")


@dataclass(frozen=True)
class U1QuantizedLinearState:
    """Standard safetensors-serializable payload for one 4.500 bpw U-1 linear layer."""

    packed_nibbles: torch.Tensor
    scales: torch.Tensor
    in_features: int
    out_features: int
    bpw: float
    mode: str


def quantize_linear_u1(
    weight: torch.Tensor,
    h_cal: Optional[torch.Tensor] = None,
    *,
    mode: str = "u1_actgram_ef",
    damp_rel: float = 0.01,
) -> U1QuantizedLinearState:
    """Compress a 2D weight matrix ``[M, K]`` at exact 4.500 bpw ``g=32``.

    Supported modes:
      * ``"contiguous"``: unrotated ``A_16`` g=32 baseline (for ablation comparison).
      * ``"had16_3"``: Sloane ``Had.16.3`` rotation without ActGram error feedback.
      * ``"u1_actgram_ef"``: ``Sloane Had.16.3`` + Zero-Perm ``ActGram-EF`` (default).
    """
    _require(weight.ndim == 2 and weight.shape[0] > 0 and weight.shape[1] > 0 and (weight.shape[1] % U1_GROUP_SIZE) == 0,
             f"weight must be 2D [M, K] with K divisible by 32, got {tuple(weight.shape)}")
    _require(mode in ("contiguous", "had16_3", "u1_actgram_ef"), f"Unknown quant mode {mode!r}")

    m_rows, k_cols = weight.shape
    wf = weight.to(torch.float64)

    if mode == "contiguous":
        packed, scales, _ = pack_u1_group32_45bpw(wf)
        return U1QuantizedLinearState(packed, scales, k_cols, m_rows, U1_BPW, mode)

    z = apply_had16_3(wf, inverse=False)
    if mode == "had16_3":
        packed, scales, _ = pack_u1_group32_45bpw(z)
        return U1QuantizedLinearState(packed, scales, k_cols, m_rows, U1_BPW, mode)

    if h_cal is None:
        h_use = torch.eye(k_cols, dtype=torch.float64, device=wf.device)
    else:
        _require(h_cal.shape == (k_cols, k_cols), f"h_cal must have shape {(k_cols, k_cols)}, got {tuple(h_cal.shape)}")
        h_use = 0.5 * (h_cal.to(device=wf.device, dtype=torch.float64) + h_cal.to(device=wf.device, dtype=torch.float64).t())

    h_rot = apply_had16_3(apply_had16_3(h_use, inverse=False).t(), inverse=False).t()
    l_chol = _compute_actgram_ef_chol(h_rot, damp_rel=damp_rel)

    n_groups = k_cols // U1_GROUP_SIZE
    z_cur = z.clone()
    packed_parts: list[torch.Tensor] = []
    scale_parts: list[torch.Tensor] = []
    for g in range(n_groups):
        c0 = g * U1_GROUP_SIZE
        c1 = c0 + U1_GROUP_SIZE
        zb = z_cur[:, c0:c1]
        pb, sb, zq = pack_u1_group32_45bpw(zb)
        packed_parts.append(pb)
        scale_parts.append(sb)
        if c1 < k_cols:
            inv_lt = torch.linalg.inv(l_chol[c0:c1, c0:c1].t())
            err = (zb - zq) @ inv_lt
            z_cur[:, c1:] = z_cur[:, c1:] - err @ l_chol[c1:, c0:c1].t()

    packed = torch.cat(packed_parts, dim=1).contiguous()
    scales = torch.cat(scale_parts, dim=1).contiguous()
    return U1QuantizedLinearState(packed, scales, k_cols, m_rows, U1_BPW, mode)


def dequantize_linear_u1(
    state: U1QuantizedLinearState,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct ``W_hat [M, K]`` from a 4.500 bpw ``U1QuantizedLinearState``."""
    z_hat = unpack_u1_group32_45bpw(state.packed_nibbles, state.scales)
    w_hat = z_hat if state.mode == "contiguous" else apply_had16_3(z_hat, inverse=True)
    return w_hat.to(dtype)


def measure_output_sqnr_db(
    w_ref: torch.Tensor,
    w_hat: torch.Tensor,
    h_eval: torch.Tensor,
) -> float:
    """Compute activation-weighted output SQNR in dB: ``10 log10(tr(W H W^T) / tr(dW H dW^T))``."""
    wr = w_ref.to(torch.float64)
    wh = w_hat.to(device=wr.device, dtype=torch.float64)
    he = h_eval.to(device=wr.device, dtype=torch.float64)
    diff = wr - wh
    sig = float(torch.sum((wr @ he) * wr).item())
    err = float(torch.sum((diff @ he) * diff).item())
    return 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30))


class U1QuantLinear(nn.Module):
    """Pure-PyTorch Form-A ``nn.Linear`` drop-in backed by 4.500 bpw safetensors buffers."""

    def __init__(
        self,
        state: U1QuantizedLinearState,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(state.in_features)
        self.out_features = int(state.out_features)
        self.mode = str(state.mode)
        self.register_buffer("packed_nibbles", state.packed_nibbles.clone())
        self.register_buffer("scales", state.scales.clone())
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    def dequantize_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        st = U1QuantizedLinearState(
            self.packed_nibbles,
            self.scales,
            self.in_features,
            self.out_features,
            U1_BPW,
            self.mode,
        )
        return dequantize_linear_u1(st, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize_weight(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return torch.nn.functional.linear(x, w, b)


def save_u1_state_safetensors(
    states: dict[str, U1QuantizedLinearState],
    path: str | Path,
) -> Path:
    """Save U-1 quantized layers into a standard ``.safetensors`` archive."""
    tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, str] = {"format": "u1_form_a_45bpw_g32"}
    for name, st in states.items():
        tensors[f"{name}.packed_nibbles"] = st.packed_nibbles.cpu().contiguous()
        tensors[f"{name}.scales"] = st.scales.cpu().contiguous()
        meta[f"mode.{name}"] = st.mode
    out_path = Path(path)
    st_torch.save_file(tensors, str(out_path), metadata=meta)
    return out_path


def load_u1_state_safetensors(path: str | Path) -> dict[str, U1QuantizedLinearState]:
    """Load U-1 quantized layers from a ``.safetensors`` archive."""
    out_path = Path(path)
    with st_torch.safe_open(str(out_path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        keys = list(f.keys())
        tensors = {k: f.get_tensor(k) for k in keys}
    prefixes = sorted({k[: -len(".packed_nibbles")] for k in keys if k.endswith(".packed_nibbles")})
    states: dict[str, U1QuantizedLinearState] = {}
    for pfx in prefixes:
        packed = tensors[f"{pfx}.packed_nibbles"]
        scales = tensors[f"{pfx}.scales"]
        out_f, half_k = packed.shape
        states[pfx] = U1QuantizedLinearState(
            packed_nibbles=packed,
            scales=scales,
            in_features=half_k * 2,
            out_features=out_f,
            bpw=U1_BPW,
            mode=meta.get(f"mode.{pfx}", "u1_actgram_ef"),
        )
    return states


def estimate_qwen38_27b_u1_footprint(
    *,
    num_layers: int = 64,
    hidden_size: int = 5120,
    intermediate_size: int = 17408,
    vocab_size: int = 248320,
    adapter_bytes: int = 240_000_000,
) -> dict[str, float]:
    """Estimate Form-A U-1 (L1..L62 @ 4.5 bpw + L0/L63 MXFP8 8.25 bpw) footprint on Qwen3.8-27B."""
    # Per-layer linear counts: 16 full GQA + 48 GatedDeltaNet + 64 MLP
    full_attn_per_layer = (
        hidden_size * (24 * 256 * 2)  # q_proj with output gate
        + hidden_size * (4 * 256) * 2  # k_proj, v_proj
        + (24 * 256) * hidden_size  # o_proj
    )
    gdn_per_layer = (
        hidden_size * (2 * 2048 + 2 * 6144)  # in_proj_qkvz
        + hidden_size * 96  # in_proj_ba
        + 6144 * hidden_size  # out_proj
    )
    mlp_per_layer = 3 * hidden_size * intermediate_size

    n_full = num_layers // 4
    n_gdn = num_layers - n_full
    # Assume L0 (gdn) and L63 (full) get MXFP8 8.25 bpw cliff protection
    cliff_params = (gdn_per_layer + mlp_per_layer) + (full_attn_per_layer + mlp_per_layer)
    interior_params = (
        (n_gdn - 1) * (gdn_per_layer + mlp_per_layer)
        + (n_full - 1) * (full_attn_per_layer + mlp_per_layer)
    )
    embed_lm_params = 2 * vocab_size * hidden_size
    total_params = cliff_params + interior_params + embed_lm_params

    bf16_gb = (total_params * 2.0) / 1e9
    u1_trunk_bytes = (
        interior_params * (U1_BPW / 8.0)
        + cliff_params * (MXFP8_BPW / 8.0)
        + embed_lm_params * (U1_BPW / 8.0)
    )
    u1_total_gb = (u1_trunk_bytes + float(adapter_bytes)) / 1e9
    return {
        "total_params": float(total_params),
        "bf16_gb": bf16_gb,
        "u1_total_gb": u1_total_gb,
        "compression_ratio": bf16_gb / max(u1_total_gb, 1e-9),
    }
