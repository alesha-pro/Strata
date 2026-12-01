"""Opt-in pure-PyTorch runtime guards for Looped Qwen3.8 inference.

Provides zero-dependency, backward-compatible stability and halting primitives:
  * ``rms_match_fp32``: shared FP32 per-token RMS norm alignment helper.
  * ``detect_outlier_mask_fp32`` & ``outlier_guarded_loopcd_hidden``:
    FP32 massive-outlier channel masking (M_out) and runtime thinking-state
    gating for LoopCD-Hidden extrapolation (preserving outlier channels untouched
    and ensuring non-thinking requests/tokens keep omega = 0).
  * ``riccati_damp_step``: contractive Riccati orbit damper (rho < 0.618034) for
    deep interior passes (p >= 3) with optional Double-GS QR keep-subspace
    orthogonality protection, leaving passes p < 3 untouched.
  * ``norm_gated_echolock_halt``: closed-loop innovation-driven adaptive halting
    (EchoLock hysteresis + outlier-cleaned relative step ratio sr_clean and
    exit cosine, enforcing T_min >= 2).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Union

import torch

PHI_INV: float = (math.sqrt(5.0) - 1.0) / 2.0
RICCATI_RHO_MAX: float = 0.618034


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def rms_match_fp32(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Match per-token RMS norm of ``src`` to ``ref`` in FP32."""
    sf = src.float()
    rf = ref.float()
    src_rms = torch.sqrt(torch.mean(sf * sf, dim=-1, keepdim=True) + float(eps))
    ref_rms = torch.sqrt(torch.mean(rf * rf, dim=-1, keepdim=True) + float(eps))
    return sf * (ref_rms / src_rms)


def detect_outlier_mask_fp32(
    h: torch.Tensor,
    outlier_rms_thresh: float = 8.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(keep_mask, rms)`` in FP32 where ``keep_mask`` is True on normal channels.

    Channels with ``|h_i| > outlier_rms_thresh * rms(h)`` are flagged False so
    LoopCD extrapolation does not amplify massive outlier coordinates.
    """
    _require(math.isfinite(float(outlier_rms_thresh)) and float(outlier_rms_thresh) >= 0.0,
             f"outlier_rms_thresh must be finite and >= 0, got {outlier_rms_thresh!r}")
    hf = h.float()
    rms = torch.sqrt(torch.mean(hf * hf, dim=-1, keepdim=True) + float(eps))
    if float(outlier_rms_thresh) == 0.0:
        return torch.ones_like(hf, dtype=torch.bool), rms
    lim = float(outlier_rms_thresh) * rms
    keep_mask = torch.abs(hf) <= lim
    return keep_mask, rms


def _is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    fn = getattr(compiler, "is_compiling", None) if compiler is not None else None
    return bool(fn()) if fn is not None else False


def _boundary_mask_from_offsets(
    offsets: torch.Tensor,
    seqlen: int,
    dev: torch.device,
    *,
    name: str,
) -> torch.Tensor:
    """Convert monotonic cumulative sequence offsets in ``0..seqlen`` into a ``[seqlen]`` start mask."""
    _require(offsets.ndim == 1 and offsets.numel() >= 1, f"{name} must be a non-empty 1D tensor")
    _require(
        (not offsets.is_floating_point()) and offsets.dtype != torch.bool,
        f"{name} must be an integer tensor, got {offsets.dtype}",
    )
    cu = offsets.to(device=dev, dtype=torch.int64)
    if not _is_compiling():
        out_of_range = bool(((cu < 0) | (cu > seqlen)).any().item())
        _require(not out_of_range, f"{name} entries must lie in [0, {seqlen}]")
        if cu.numel() > 1:
            non_mono = bool((cu[1:] < cu[:-1]).any().item())
            _require(not non_mono, f"{name} must be monotonically non-decreasing")
    if seqlen == 0 or cu.numel() <= 1:
        return torch.zeros(seqlen, dtype=torch.bool, device=dev)
    starts_idx = cu[:-1]
    valid = (starts_idx >= 0) & (starts_idx < seqlen)
    safe_idx = starts_idx.clamp(0, seqlen - 1)
    return (
        torch.zeros(seqlen, dtype=torch.int64, device=dev).scatter_add_(
            0, safe_idx, valid.to(torch.int64)
        )
        > 0
    )


def compute_thinking_token_mask(
    input_ids: torch.Tensor,
    think_start_id: int,
    think_end_id: int,
    *,
    positions: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    seq_start_mask: Optional[torch.Tensor] = None,
    default_thinking: bool = True,
    continuation_thinking: Optional[bool] = None,
    include_end_token: bool = True,
) -> torch.Tensor:
    """Compute a per-token boolean mask indicating active ``<think>...</think>`` spans.

    Pure-tensor implementation (zero ``.item()`` / ``.tolist()`` host syncs under
    ``torch.compile(fullgraph=True)``) supporting 1D ``[S]`` packed vLLM batches
    or 2D ``[B, S]`` token tensors.

    Sequence boundaries are reset at index ``0`` plus any boundary indicated by
    ``seq_start_mask``, ``cu_seqlens[:-1]``, ``query_start_loc[:-1]``,
    ``positions == 0``, or non-contiguous position steps
    (``positions[t] != positions[t - 1] + 1``). In eager execution,
    ``cu_seqlens`` / ``query_start_loc`` are validated to be integer, monotonic,
    and within ``[0, S]``. Within each segment:
      * If ``<think>`` or ``</think>`` appears in that segment, tags determine
        the per-token mask (never bleeding into adjacent packed sequences).
      * If no tag appears and ``positions`` shows the segment starts at a
        non-zero offset (a tagless decode/continuation slice), uses
        ``continuation_thinking`` if provided else ``False`` (stateless slices
        cannot infer prior KV tag state unless an explicit ``thinking_mask`` is
        passed).
      * Otherwise uses ``default_thinking``.
    """
    _require(input_ids.ndim in (1, 2), f"input_ids must be 1D or 2D, got shape {tuple(input_ids.shape)}")
    start_id = int(think_start_id)
    end_id = int(think_end_id)
    _require(start_id != end_id, "think_start_id and think_end_id must be distinct")

    was_1d = input_ids.ndim == 1
    ids_2d = input_ids.unsqueeze(0) if was_1d else input_ids
    bsz, seqlen = ids_2d.shape
    dev = ids_2d.device

    if seqlen == 0:
        for off_name, off_tensor in (("cu_seqlens", cu_seqlens), ("query_start_loc", query_start_loc)):
            if off_tensor is not None:
                _require(was_1d or bsz == 1, f"{off_name} requires 1D packed input_ids or batch size 1")
                _boundary_mask_from_offsets(off_tensor, 0, dev, name=off_name)
        return torch.empty_like(input_ids, dtype=torch.bool)

    seq_starts = torch.zeros((bsz, seqlen), dtype=torch.bool, device=dev)
    seq_starts[:, 0] = True

    if seq_start_mask is not None:
        sm = seq_start_mask.unsqueeze(0) if was_1d else seq_start_mask
        _require(
            sm.shape == ids_2d.shape,
            f"seq_start_mask shape {tuple(seq_start_mask.shape)} incompatible with input_ids shape {tuple(input_ids.shape)}",
        )
        seq_starts = seq_starts | sm.to(device=dev, dtype=torch.bool)

    pos_2d: Optional[torch.Tensor] = None
    if positions is not None:
        if positions.shape == input_ids.shape:
            pos_2d = positions.unsqueeze(0) if was_1d else positions
        elif was_1d and positions.ndim == 2 and positions.shape[-1] == seqlen:
            pos_2d = positions[:1]
        elif (not was_1d) and positions.ndim == 3 and positions.shape[1:] == ids_2d.shape:
            pos_2d = positions[0]
        else:
            raise ValueError(
                f"positions shape {tuple(positions.shape)} incompatible with input_ids shape {tuple(input_ids.shape)}"
            )
        pos_2d = pos_2d.to(device=dev)
        seq_starts = seq_starts | (pos_2d == 0)
        if seqlen > 1:
            pos_jump = torch.cat(
                [torch.zeros((bsz, 1), dtype=torch.bool, device=dev), pos_2d[:, 1:] != (pos_2d[:, :-1] + 1)],
                dim=-1,
            )
            seq_starts = seq_starts | pos_jump

    for off_name, off_tensor in (("cu_seqlens", cu_seqlens), ("query_start_loc", query_start_loc)):
        if off_tensor is not None:
            _require(was_1d or bsz == 1, f"{off_name} requires 1D packed input_ids or batch size 1")
            seq_starts = seq_starts | _boundary_mask_from_offsets(
                off_tensor, seqlen, dev, name=off_name
            ).unsqueeze(0)

    is_start = ids_2d == start_id
    is_end = ids_2d == end_id
    pos_idx = torch.arange(1, seqlen + 1, device=dev, dtype=torch.int64).unsqueeze(0)
    zero_pos = torch.zeros(1, 1, device=dev, dtype=torch.int64)

    seg_start_pos = torch.cummax(torch.where(seq_starts, pos_idx, zero_pos), dim=-1).values
    raw_last_start = torch.cummax(torch.where(is_start, pos_idx, zero_pos), dim=-1).values
    raw_last_end_inc = torch.cummax(torch.where(is_end, pos_idx, zero_pos), dim=-1).values

    last_start = torch.where(raw_last_start >= seg_start_pos, raw_last_start, zero_pos)
    last_end_inc = torch.where(raw_last_end_inc >= seg_start_pos, raw_last_end_inc, zero_pos)
    prev_end_inc = torch.cat(
        [torch.zeros((bsz, 1), dtype=torch.int64, device=dev), raw_last_end_inc[:, :-1]],
        dim=-1,
    )
    last_end_strict = torch.where(prev_end_inc >= seg_start_pos, prev_end_inc, zero_pos)

    if include_end_token:
        tag_mask = (last_start > last_end_strict) | is_end
    else:
        tag_mask = (last_start > last_end_inc) | is_start

    has_tag = is_start | is_end
    raw_last_tag = torch.cummax(torch.where(has_tag, pos_idx, zero_pos), dim=-1).values
    tag_le = raw_last_tag >= seg_start_pos
    if seqlen > 1:
        seq_ends = torch.cat(
            [seq_starts[:, 1:], torch.ones((bsz, 1), dtype=torch.bool, device=dev)],
            dim=-1,
        )
        rev_ends = torch.flip(seq_ends, dims=(-1,))
        rev_has_tag = torch.flip(has_tag, dims=(-1,))
        rev_seg_start = torch.cummax(torch.where(rev_ends, pos_idx, zero_pos), dim=-1).values
        rev_last_tag = torch.cummax(torch.where(rev_has_tag, pos_idx, zero_pos), dim=-1).values
        tag_ge = torch.flip(rev_last_tag >= rev_seg_start, dims=(-1,))
        has_any_tag = tag_le | tag_ge
    else:
        has_any_tag = tag_le

    if pos_2d is not None:
        cont_starts = seq_starts & (pos_2d > 0)
        last_cont_start = torch.cummax(torch.where(cont_starts, pos_idx, zero_pos), dim=-1).values
        is_cont_seg = last_cont_start == seg_start_pos
        cont_val = False if continuation_thinking is None else bool(continuation_thinking)
        fallback_mask = torch.where(
            is_cont_seg,
            torch.full_like(is_start, cont_val),
            torch.full_like(is_start, bool(default_thinking)),
        )
    else:
        fallback_mask = torch.full_like(is_start, bool(default_thinking))

    mask = torch.where(has_any_tag, tag_mask, fallback_mask)
    return mask.squeeze(0) if was_1d else mask


def outlier_guarded_loopcd_hidden(
    m_prev: torch.Tensor,
    m_ref: torch.Tensor,
    *,
    omega: Union[float, torch.Tensor],
    rms_match_enabled: bool = True,
    outlier_rms_thresh: float = 8.0,
    thinking: Union[bool, torch.Tensor] = True,
    eps: float = 1e-6,
    return_stats: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply LoopCD-Hidden extrapolation with FP32 outlier-channel masking and thinking gating.

    When ``outlier_rms_thresh == 0.0`` and ``thinking is True``, this matches
    standard ``LoopCD-Hidden`` extrapolation bit-for-bit. When ``outlier_rms_thresh > 0``,
    coordinates exceeding ``outlier_rms_thresh * rms(m_prev)`` remain exact and are
    excluded from ``rms_match`` so outlier magnitudes do not skew normal-channel scale.
    """
    _require(m_prev.shape == m_ref.shape, f"Shape mismatch: m_prev={tuple(m_prev.shape)}, m_ref={tuple(m_ref.shape)}")
    if isinstance(omega, torch.Tensor):
        omega_f = omega.to(device=m_prev.device, dtype=torch.float32)
        if return_stats and not _is_compiling():
            _require(bool(torch.isfinite(omega_f).all().item()), "omega tensor must be finite")
        omega_nonzero = omega_f != 0.0
    else:
        _require(math.isfinite(float(omega)), f"omega must be finite, got {omega!r}")
        if float(omega) == 0.0:
            return m_prev, {"applied": False, "outlier_count": 0, "thinking_gated": False}
        omega_f = float(omega)
        omega_nonzero = None

    if isinstance(thinking, bool) and not thinking:
        return m_prev, {"applied": False, "outlier_count": 0, "thinking_gated": True}

    mf = m_prev.float()
    rf = m_ref.float()
    keep_mask, _ = detect_outlier_mask_fp32(mf, outlier_rms_thresh=outlier_rms_thresh, eps=eps)

    if isinstance(thinking, torch.Tensor):
        t_mask = thinking.to(device=mf.device, dtype=torch.bool)
        while t_mask.ndim < mf.ndim:
            t_mask = t_mask.unsqueeze(-1)
        active_mask = keep_mask & t_mask
    else:
        t_mask = None
        active_mask = keep_mask

    delta = torch.where(active_mask, mf - rf, torch.zeros_like(mf))
    h_cd = mf + omega_f * delta
    if rms_match_enabled:
        if float(outlier_rms_thresh) == 0.0 and t_mask is None:
            h_cd = rms_match_fp32(h_cd, mf, eps=eps)
        else:
            km = keep_mask.to(dtype=mf.dtype)
            cnt = km.sum(dim=-1, keepdim=True)
            cnt_safe = cnt.clamp_min(1.0)
            src_ms = torch.sum((h_cd * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            ref_ms = torch.sum((mf * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            scale = torch.sqrt(ref_ms + float(eps)) / torch.sqrt(src_ms + float(eps))
            h_scaled = torch.where(cnt > 0.0, h_cd * scale, h_cd)
            h_cd = torch.where(active_mask, h_scaled, mf)

    h_out = h_cd.to(m_prev.dtype)
    if omega_nonzero is not None:
        h_out = torch.where(omega_nonzero, h_out, m_prev)

    if return_stats and not _is_compiling():
        outlier_count = int((~keep_mask).sum().item()) if float(outlier_rms_thresh) > 0.0 else 0
        thinking_gated = bool((~t_mask).any().item()) if t_mask is not None else False
        info: dict[str, Any] = {
            "applied": True,
            "outlier_count": outlier_count,
            "thinking_gated": thinking_gated,
        }
    else:
        info = {"applied": True, "outlier_count": None, "thinking_gated": None}
    return h_out, info


def orthonormalize_double_gs_torch(columns: torch.Tensor) -> torch.Tensor:
    """Build FP64 orthonormal rows ``Q`` via two-pass Modified Gram-Schmidt (Double-GS QR).

    Args:
        columns: Tensor of shape ``[rank, dim]``.
    """
    _require(columns.ndim == 2 and columns.shape[0] > 0 and columns.shape[1] >= columns.shape[0],
             f"Invalid basis shape {tuple(columns.shape)}")
    cols = columns.to(dtype=torch.float64)
    q_list: list[torch.Tensor] = []
    for r in range(cols.shape[0]):
        v = cols[r].clone()
        for _ in range(2):
            for prev in q_list:
                v = v - torch.dot(prev, v) * prev
        norm = float(torch.linalg.vector_norm(v).item())
        _require(math.isfinite(norm) and norm > 1e-12, "Rank-deficient or non-finite basis column in Double-GS QR")
        q_list.append(v / norm)
    return torch.stack(q_list, dim=0)


def project_out_keep_subspace_dgs_torch(vec: torch.Tensor, q_keep: torch.Tensor) -> torch.Tensor:
    """Apply two-pass Double-GS projection ``v <- (I - Q^T Q)^2 v`` in FP64."""
    q = q_keep.to(device=vec.device, dtype=torch.float64)
    out = vec.to(dtype=torch.float64)
    for _ in range(2):
        coeffs = out @ q.t()
        out = out - coeffs @ q
    return out


@dataclass(frozen=True)
class RiccatiStepStats:
    pass_idx: int
    damped: bool
    rho_hat: float
    keep_subspace_leak: float
    g3_bound: float


def riccati_damp_step(
    h_prev: torch.Tensor,
    h_cand: torch.Tensor,
    prev_delta: Optional[torch.Tensor] = None,
    *,
    pass_idx: int = 3,
    min_pass_idx: int = 3,
    rho_guard: float = 0.58,
    q_keep: Optional[torch.Tensor] = None,
    contract_keep_scale: float = 1.0,
    max_leak: float = 1e-7,
    return_stats: bool = True,
) -> tuple[torch.Tensor, RiccatiStepStats]:
    """Bound interior pass step contraction ``||h_next - h_prev|| / ||prev_delta|| <= rho_guard < 0.618034``.

    Passes with ``pass_idx < min_pass_idx`` (default ``3``, leaving initial pass ``0``
    and extra passes ``1..2`` untouched) are returned unmodified. Zero-norm
    ``prev_delta`` (``||prev_delta|| <= 1e-12``) contracts any non-zero step to zero
    so zero-velocity stationary tokens cannot bypass contraction.
    """
    _require(h_prev.shape == h_cand.shape and h_prev.numel() > 0, "h_prev and h_cand must have identical non-empty shape")
    _require(math.isfinite(float(rho_guard)) and 0.0 < float(rho_guard) < RICCATI_RHO_MAX,
             f"rho_guard must lie in (0, {RICCATI_RHO_MAX}), got {rho_guard!r}")
    if prev_delta is not None:
        _require(prev_delta.shape == h_prev.shape, "prev_delta shape mismatch")

    if int(pass_idx) < int(min_pass_idx) or prev_delta is None:
        return h_cand, RiccatiStepStats(
            pass_idx=int(pass_idx),
            damped=False,
            rho_hat=0.0,
            keep_subspace_leak=0.0,
            g3_bound=1.0,
        )

    delta = h_cand.to(dtype=torch.float64) - h_prev.to(dtype=torch.float64)
    if q_keep is not None:
        q = q_keep.to(device=delta.device, dtype=torch.float64)
        delta_perp = project_out_keep_subspace_dgs_torch(delta, q)
        delta_keep = delta - delta_perp
        step = float(contract_keep_scale) * delta_keep + delta_perp
    else:
        q = None
        delta_perp = None
        step = delta

    n_prev = torch.linalg.vector_norm(prev_delta.to(dtype=torch.float64), dim=-1, keepdim=True)
    n_step = torch.linalg.vector_norm(step, dim=-1, keepdim=True)
    max_step = float(rho_guard) * n_prev
    need_damp = n_step > max_step
    damp_scale = torch.where(
        n_prev > 1e-12,
        max_step / n_step.clamp_min(1e-12),
        torch.zeros_like(n_step),
    )
    scale = torch.where(need_damp, damp_scale, torch.ones_like(n_step))
    final_step = step * scale
    h_next = (h_prev.to(dtype=torch.float64) + final_step).to(h_cand.dtype)

    if not return_stats or _is_compiling():
        return h_next, RiccatiStepStats(
            pass_idx=int(pass_idx),
            damped=False,
            rho_hat=0.0,
            keep_subspace_leak=0.0,
            g3_bound=1.0,
        )

    leak = 0.0
    if q is not None and delta_perp is not None:
        perp_norm = torch.linalg.vector_norm(delta_perp, dim=-1)
        proj_norm = torch.linalg.vector_norm(delta_perp @ q.t(), dim=-1)
        valid = perp_norm > 1e-12
        leak = float(torch.where(valid, proj_norm / perp_norm.clamp_min(1e-12), torch.zeros_like(perp_norm)).max().item())
        _require(leak <= float(max_leak), f"Keep-subspace leak {leak:.3e} exceeded max_leak={max_leak:.3e}")

    n_final = torch.linalg.vector_norm(final_step, dim=-1, keepdim=True)
    rho_tokens = torch.where(n_prev > 1e-12, n_final / n_prev.clamp_min(1e-12), torch.zeros_like(n_final))
    rho_hat = float(rho_tokens.max().item())
    _require(rho_hat < RICCATI_RHO_MAX, f"Damped rho_hat={rho_hat:.6f} >= {RICCATI_RHO_MAX}")

    g3 = 1.0 + rho_hat + rho_hat * rho_hat
    return h_next, RiccatiStepStats(
        pass_idx=int(pass_idx),
        damped=bool(need_damp.any().item()),
        rho_hat=rho_hat,
        keep_subspace_leak=leak,
        g3_bound=g3,
    )


@dataclass(frozen=True)
class EchoLockHaltingConfig:
    """Configuration for closed-loop innovation-driven adaptive halting."""

    t_min: int = 2
    t_max: int = 8
    tau_sr: float = 0.25
    tau_cos: float = 0.85
    outlier_rms_thresh: float = 8.0
    burst_thresh: float = 0.35
    burst_hold_passes: int = 2
    ema_decay: float = 0.45

    def __post_init__(self) -> None:
        _require(1 <= self.t_min <= self.t_max, f"Invalid [t_min, t_max]=[{self.t_min}, {self.t_max}]")
        _require(0.0 <= self.ema_decay < 1.0, f"ema_decay must lie in [0, 1), got {self.ema_decay}")


@dataclass
class EchoLockHaltingState:
    """Mutable EchoLock burst hysteresis state across decoding tokens or passes."""

    innov_ema: float = 0.0
    burst_lock: int = 0


@dataclass(frozen=True)
class EchoLockHaltDecision:
    passes_run: int
    should_halt: bool
    sr_clean: float
    step_ratio: float
    exit_cos: float
    rho_hat: float
    innov_ema: float
    burst_lock: int
    outlier_count: int


def norm_gated_echolock_halt(
    prev_exit: torch.Tensor,
    cur_exit: torch.Tensor,
    *,
    passes_run: int,
    prev_delta: Optional[torch.Tensor] = None,
    config: Optional[EchoLockHaltingConfig] = None,
    state: Optional[EchoLockHaltingState] = None,
    eps: float = 1e-6,
) -> EchoLockHaltDecision:
    """Evaluate closed-loop innovation-driven adaptive halting with EchoLock burst hysteresis.

    Enforces ``passes_run >= config.t_min`` (default ``2``) before early exit and
    uses outlier-cleaned step ratio ``sr_clean`` + exit cosine ``exit_cos``.
    """
    cfg = config or EchoLockHaltingConfig()
    _require(prev_exit.shape == cur_exit.shape and prev_exit.numel() > 0,
             "prev_exit and cur_exit must share non-empty shape")
    _require(1 <= int(passes_run) <= cfg.t_max, f"passes_run={passes_run} outside [1, {cfg.t_max}]")
    if prev_delta is not None:
        _require(prev_delta.shape == prev_exit.shape, "prev_delta shape mismatch")

    pf = prev_exit.float()
    cf = cur_exit.float()
    _require(bool(torch.isfinite(pf).all().item() and torch.isfinite(cf).all().item()),
             "Non-finite state in norm_gated_echolock_halt")

    df = cf - pf
    keep_mask, _ = detect_outlier_mask_fp32(cf, outlier_rms_thresh=cfg.outlier_rms_thresh, eps=eps)
    outlier_count = int((~keep_mask).sum().item()) if cfg.outlier_rms_thresh > 0.0 else 0

    n_prev = float(torch.linalg.vector_norm(pf).item())
    n_cur = float(torch.linalg.vector_norm(cf).item())
    n_diff = float(torch.linalg.vector_norm(df).item())
    step_ratio = n_diff / (n_prev + eps)

    pf_clean = torch.where(keep_mask, pf, torch.zeros_like(pf))
    df_clean = torch.where(keep_mask, df, torch.zeros_like(df))
    sr_clean = float(torch.linalg.vector_norm(df_clean).item()) / (
        float(torch.linalg.vector_norm(pf_clean).item()) + eps
    )

    if n_prev > 0.0 and n_cur > 0.0:
        raw_cos = float((pf * cf).sum().item()) / (n_prev * n_cur)
        exit_cos = max(-1.0, min(1.0, raw_cos))
    elif n_prev == 0.0 and n_cur == 0.0:
        exit_cos = 1.0
    else:
        exit_cos = 0.0

    rho_hat = 0.0
    if prev_delta is not None:
        n_pd = float(torch.linalg.vector_norm(prev_delta.float()).item())
        if n_pd > 1e-12:
            rho_hat = n_diff / n_pd

    st = state if state is not None else EchoLockHaltingState()
    st.innov_ema = (1.0 - cfg.ema_decay) * sr_clean + cfg.ema_decay * st.innov_ema
    if sr_clean > cfg.burst_thresh or st.innov_ema > cfg.burst_thresh:
        st.burst_lock = max(st.burst_lock, cfg.burst_hold_passes)
    elif st.burst_lock > 0:
        st.burst_lock -= 1

    if int(passes_run) >= cfg.t_max:
        should_halt = True
    elif int(passes_run) < cfg.t_min:
        should_halt = False
    else:
        should_halt = (st.burst_lock == 0) and (sr_clean < cfg.tau_sr) and (exit_cos >= cfg.tau_cos)

    return EchoLockHaltDecision(
        passes_run=int(passes_run),
        should_halt=should_halt,
        sr_clean=sr_clean,
        step_ratio=step_ratio,
        exit_cos=exit_cos,
        rho_hat=rho_hat,
        innov_ema=st.innov_ema,
        burst_lock=st.burst_lock,
        outlier_count=outlier_count,
    )
