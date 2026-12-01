"""PyTorch/CUDA modules matching `looped_qwen38.py` mathematically bit-for-bit:
  * StandardRMSNorm (eps=1e-5, weight centered at 1.0, matching mlx.nn.RMSNorm)
  * PreFoldedWorkspaceEntry (FP32 RMS-matched anchor interpolation + entry gate)
  * PreFoldedCrossPassMixer (FP32 low-rank cross-pass message with delta_kappa)
  * SlicedLoRALinear (zero-copy wrapper around vLLM's fused QKV/GDN/MLP linears)

All `(p_idx, rem_idx)` pass gates are pre-folded once at checkpoint load time so
the hot forward path has zero dynamic indexing and is 100% compatible with
`torch.compile` and CUDA Graphs.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn


from .loop_guards import rms_match_fp32


def _clamp_slot(idx: int, n_slots: int, max_slot: Optional[int] = None) -> int:
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def _resolve_buf(mod: nn.Module, dotted: str) -> torch.Tensor:
    cur: nn.Module = mod
    parts = dotted.split(".")
    for part in parts[:-1]:
        cur = getattr(cur, part)
    return getattr(cur, parts[-1])


def _validate_staged_shapes(mod: nn.Module, staged: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    for name, val in staged.items():
        tgt = _resolve_buf(mod, name)
        if tuple(tgt.shape) != tuple(val.shape):
            raise ValueError(
                f"Buffer shape mismatch for {type(mod).__name__}.{name}: "
                f"expected {tuple(tgt.shape)}, got {tuple(val.shape)}"
            )
    return staged


def _commit_staged_buffers(mod: nn.Module, staged: Dict[str, torch.Tensor], *, dev: torch.device) -> None:
    first_buf = next(mod.buffers(), None)
    if first_buf is not None:
        if first_buf.is_meta:
            mod.to_empty(device=dev)
        elif first_buf.device != dev:
            mod.to(dev)
    for name, val in staged.items():
        tgt = _resolve_buf(mod, name)
        tgt.copy_(val.to(device=tgt.device, dtype=tgt.dtype))


def rms_match(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Match per-token RMS norm of ``src`` to ``ref`` in FP32."""
    return rms_match_fp32(src, ref, eps=eps)


def rms_per_stream(x: torch.Tensor, hc_count: int, eps: float = 1e-6) -> torch.Tensor:
    """Per-(token, stream) RMS in FP32 broadcast across each stream of width `D // hc_count`."""
    d = x.shape[-1] // hc_count
    grouped = x.reshape(*x.shape[:-1], hc_count, d)
    rms = torch.sqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + eps)
    return rms.expand_as(grouped).reshape(x.shape)


class GroupedStandardRMSNorm(nn.Module):
    """Per-stream RMSNorm matching `qwen4_exp_mlx.GroupedRMSNorm(hc_count * hidden, hidden)`."""

    def __init__(self, dims: int, group_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dims = int(dims)
        self.group_size = int(group_size)
        self.eps = float(eps)
        self.register_buffer("weight", torch.ones(self.dims, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        grouped = x.reshape(*orig_shape[:-1], -1, self.group_size)
        normed = grouped * torch.rsqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + self.eps)
        return normed.reshape(orig_shape) * self.weight


class HCPreFoldedWorkspaceEntry(nn.Module):
    """4-stream Hyper-Connection recurrent entry gate matching `HCWorkspaceEntry` bit-for-bit."""

    def __init__(self, hidden_size: int, hc_count: int, rank: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        hc_hidden = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), hc_hidden)
        self.norm_s = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.norm_a = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.register_buffer("entry_a_t", torch.zeros(hc_hidden * 2, eff_rank, dtype=torch.float32))
        self.register_buffer("entry_b_t", torch.zeros(eff_rank, hc_hidden, dtype=torch.float32))
        self.register_buffer("gs_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self.register_buffer("gm_eff", torch.zeros(hc_hidden, dtype=torch.float32))

    @torch.no_grad()
    def stage_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        gs = tensors["workspace_entry.g_state_base"].float().clone()
        gm = tensors["workspace_entry.g_mix_base"].float().clone()
        if per_pass and "workspace_entry.g_state_pass" in tensors:
            ns = tensors["workspace_entry.g_state_pass"].shape[0]
            pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
            gs = gs + tensors["workspace_entry.g_state_pass"][pi].float() + tensors["workspace_entry.g_state_rem"][ri].float()
            gm = gm + tensors["workspace_entry.g_mix_pass"][pi].float() + tensors["workspace_entry.g_mix_rem"][ri].float()
        staged = {
            "norm_s.weight": tensors["workspace_entry.norm_s.weight"].float(),
            "norm_a.weight": tensors["workspace_entry.norm_a.weight"].float(),
            "entry_a_t": tensors["workspace_entry.entry_a"].float().t().contiguous(),
            "entry_b_t": tensors["workspace_entry.entry_b"].float().t().contiguous(),
            "gs_eff": torch.tanh(gs),
            "gm_eff": gm,
        }
        return _validate_staged_shapes(self, staged)

    @torch.no_grad()
    def commit_staged(self, staged: Dict[str, torch.Tensor], *, dev: torch.device) -> None:
        _commit_staged_buffers(self, staged, dev=dev)

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: Optional[int] = None,
    ) -> None:
        staged = self.stage_from_ckpt(
            tensors, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, max_slot=max_slot
        )
        self.commit_staged(staged, dev=self.gs_eff.device)

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = anchor.dtype
        af = anchor.float()
        sf = s_prev.float()
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        s_hat = ns * rms_per_stream(af, self.hc_count, eps=1e-6)
        cat = torch.cat([ns, na], dim=-1)
        delta = (cat @ self.entry_a_t) @ self.entry_b_t
        out = af + self.gs_eff * (s_hat - af) + self.gm_eff * delta
        return out.to(orig_dtype)


class HCPreFoldedCrossPassMixer(nn.Module):
    """4-stream Hyper-Connection cross-pass mixer matching `HCCrossPassMixer` bit-for-bit."""

    def __init__(self, hidden_size: int, hc_count: int, rank: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        hc_hidden = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), hc_hidden)
        self.norm = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.register_buffer("mix_a_t", torch.zeros(hc_hidden, eff_rank, dtype=torch.float32))
        self.register_buffer("mix_b_t", torch.zeros(eff_rank, hc_hidden, dtype=torch.float32))
        self.register_buffer("g_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self.register_buffer("dk_eff", torch.zeros(hc_hidden, dtype=torch.float32))

    @torch.no_grad()
    def stage_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        step_idx: int,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        pfx = f"core_steps.{step_idx}.mixer."
        g = tensors[f"{pfx}gamma"].float().clone()
        dk = tensors[f"{pfx}delta_kappa"].float().clone()
        if per_pass and f"{pfx}gamma_pass" in tensors:
            ns = tensors[f"{pfx}gamma_pass"].shape[0]
            pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
            g = g + tensors[f"{pfx}gamma_pass"][pi].float() + tensors[f"{pfx}gamma_rem"][ri].float()
            dk = dk + tensors[f"{pfx}dkappa_pass"][pi].float() + tensors[f"{pfx}dkappa_rem"][ri].float()
        staged = {
            "norm.weight": tensors[f"{pfx}norm.weight"].float(),
            "mix_a_t": tensors[f"{pfx}mix_a"].float().t().contiguous(),
            "mix_b_t": tensors[f"{pfx}mix_b"].float().t().contiguous(),
            "g_eff": g,
            "dk_eff": dk,
        }
        return _validate_staged_shapes(self, staged)

    @torch.no_grad()
    def commit_staged(self, staged: Dict[str, torch.Tensor], *, dev: torch.device) -> None:
        _commit_staged_buffers(self, staged, dev=dev)

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        step_idx: int,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: Optional[int] = None,
    ) -> None:
        staged = self.stage_from_ckpt(
            tensors, step_idx=step_idx, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, max_slot=max_slot
        )
        self.commit_staged(staged, dev=self.g_eff.device)

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        u = self.norm(m_prev.float())
        delta = (u @ self.mix_a_t) @ self.mix_b_t
        xf = x.float()
        out = xf + self.dk_eff * xf + self.g_eff * delta
        return out.to(orig_dtype)


class StandardRMSNorm(nn.Module):
    """Exact match for `mlx.nn.RMSNorm(hidden, eps=1e-5)`."""

    def __init__(self, hidden: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", torch.ones(hidden, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps) * self.weight


class PreFoldedWorkspaceEntry(nn.Module):
    """Anchor-grounded recurrent entry gate for a specific pass `p >= 1` of fixed `T`.

    Computes in FP32 (matching `WorkspaceEntry.__call__` in `looped_qwen38.py`):
        ns = norm_s(s_prev)
        na = norm_a(anchor)
        s_hat = rms_match(ns, anchor)
        delta = (cat([ns, na]) @ entry_a.T) @ entry_b.T
        out = anchor + tanh(g_state_eff) * (s_hat - anchor) + g_mix_eff * delta
    """

    def __init__(self, hidden: int, rank: int) -> None:
        super().__init__()
        self.norm_s = StandardRMSNorm(hidden, eps=1e-5)
        self.norm_a = StandardRMSNorm(hidden, eps=1e-5)
        self.register_buffer("entry_a_t", torch.zeros(hidden * 2, rank, dtype=torch.float32))
        self.register_buffer("entry_b_t", torch.zeros(rank, hidden, dtype=torch.float32))
        self.register_buffer("gs_eff", torch.zeros(hidden, dtype=torch.float32))
        self.register_buffer("gm_eff", torch.zeros(hidden, dtype=torch.float32))

    @torch.no_grad()
    def stage_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        gs = tensors["workspace_entry.g_state_base"].float().clone()
        gm = tensors["workspace_entry.g_mix_base"].float().clone()
        if per_pass and "workspace_entry.g_state_pass" in tensors:
            ns = tensors["workspace_entry.g_state_pass"].shape[0]
            pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
            gs = gs + tensors["workspace_entry.g_state_pass"][pi].float() + tensors["workspace_entry.g_state_rem"][ri].float()
            gm = gm + tensors["workspace_entry.g_mix_pass"][pi].float() + tensors["workspace_entry.g_mix_rem"][ri].float()
        staged = {
            "norm_s.weight": tensors["workspace_entry.norm_s.weight"].float(),
            "norm_a.weight": tensors["workspace_entry.norm_a.weight"].float(),
            "entry_a_t": tensors["workspace_entry.entry_a"].float().t().contiguous(),
            "entry_b_t": tensors["workspace_entry.entry_b"].float().t().contiguous(),
            "gs_eff": torch.tanh(gs),
            "gm_eff": gm,
        }
        return _validate_staged_shapes(self, staged)

    @torch.no_grad()
    def commit_staged(self, staged: Dict[str, torch.Tensor], *, dev: torch.device) -> None:
        _commit_staged_buffers(self, staged, dev=dev)

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: Optional[int] = None,
    ) -> None:
        staged = self.stage_from_ckpt(
            tensors, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, max_slot=max_slot
        )
        self.commit_staged(staged, dev=self.gs_eff.device)

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = anchor.dtype
        af = anchor.float()
        sf = s_prev.float()
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        s_hat = rms_match(ns, af, eps=1e-6)
        cat = torch.cat([ns, na], dim=-1)
        delta = (cat @ self.entry_a_t) @ self.entry_b_t
        out = af + self.gs_eff * (s_hat - af) + self.gm_eff * delta
        return out.to(orig_dtype)


class PreFoldedCrossPassMixer(nn.Module):
    """Low-rank cross-pass message for a specific `(pass p >= 1, core layer i)`."""

    def __init__(self, hidden: int, rank: int) -> None:
        super().__init__()
        self.norm = StandardRMSNorm(hidden, eps=1e-5)
        self.register_buffer("mix_a_t", torch.zeros(hidden, rank, dtype=torch.float32))
        self.register_buffer("mix_b_t", torch.zeros(rank, hidden, dtype=torch.float32))
        self.register_buffer("g_eff", torch.zeros(hidden, dtype=torch.float32))
        self.register_buffer("dk_eff", torch.zeros(hidden, dtype=torch.float32))

    @torch.no_grad()
    def stage_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        step_idx: int,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        pfx = f"core_steps.{step_idx}.mixer."
        g = tensors[f"{pfx}gamma"].float().clone()
        dk = tensors[f"{pfx}delta_kappa"].float().clone()
        if per_pass and f"{pfx}gamma_pass" in tensors:
            ns = tensors[f"{pfx}gamma_pass"].shape[0]
            pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
            g = g + tensors[f"{pfx}gamma_pass"][pi].float() + tensors[f"{pfx}gamma_rem"][ri].float()
            dk = dk + tensors[f"{pfx}dkappa_pass"][pi].float() + tensors[f"{pfx}dkappa_rem"][ri].float()
        staged = {
            "norm.weight": tensors[f"{pfx}norm.weight"].float(),
            "mix_a_t": tensors[f"{pfx}mix_a"].float().t().contiguous(),
            "mix_b_t": tensors[f"{pfx}mix_b"].float().t().contiguous(),
            "g_eff": g,
            "dk_eff": dk,
        }
        return _validate_staged_shapes(self, staged)

    @torch.no_grad()
    def commit_staged(self, staged: Dict[str, torch.Tensor], *, dev: torch.device) -> None:
        _commit_staged_buffers(self, staged, dev=dev)

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        step_idx: int,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: Optional[int] = None,
    ) -> None:
        staged = self.stage_from_ckpt(
            tensors, step_idx=step_idx, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, max_slot=max_slot
        )
        self.commit_staged(staged, dev=self.g_eff.device)

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        u = self.norm(m_prev.float())
        delta = (u @ self.mix_a_t) @ self.mix_b_t
        xf = x.float()
        out = xf + self.dk_eff * xf + self.g_eff * delta
        return out.to(orig_dtype)


def _infer_linear_dims(base: nn.Module) -> Tuple[Optional[int], Optional[int]]:
    """Infer ``(in_features, out_features)`` from ``nn.Linear`` or vLLM linear modules."""
    in_dim: Optional[int] = None
    for attr in ("in_features", "input_size_per_partition", "input_size"):
        val = getattr(base, attr, None)
        if isinstance(val, int) and val > 0:
            in_dim = int(val)
            break

    out_dim: Optional[int] = None
    for attr in ("out_features", "output_size_per_partition", "output_size"):
        val = getattr(base, attr, None)
        if isinstance(val, int) and val > 0:
            out_dim = int(val)
            break
    if out_dim is None:
        out_sizes = getattr(base, "output_sizes", None)
        if out_sizes is not None:
            total = sum(int(x) for x in out_sizes)
            if total > 0:
                out_dim = total

    weight = getattr(base, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.ndim == 2:
        if out_dim is None and weight.shape[0] > 0:
            out_dim = int(weight.shape[0])
        if in_dim is None and weight.shape[1] > 0:
            in_dim = int(weight.shape[1])
    return in_dim, out_dim


class SlicedLoRALinear(nn.Module):
    """Wraps a frozen vLLM linear (`QKVParallelLinear`, `MergedColumnParallelLinear`,
    or `RowParallelLinear`) and adds one or more pre-folded BF16 low-rank LoRA
    deltas onto exact output column slices `[start:end]`.

    Proxies `quant_method` and other attributes to `self.base` so vLLM's fused
    Triton kernels (e.g. GDN gated RMSNorm) remain 100% enabled.
    """

    @staticmethod
    def validate_base_slices(
        base: nn.Module,
        slices: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]],
    ) -> None:
        """Validate slice bounds, rank, and tensor dimensions against ``base`` before attaching."""
        in_dim, out_dim = _infer_linear_dims(base)
        parsed_ranges: List[Tuple[int, int]] = []
        seen: set[Tuple[int, int]] = set()
        for start, end, a_t, b_eff_t in slices:
            s_i, e_i = int(start), int(end)
            if s_i < 0 or s_i >= e_i:
                raise ValueError(f"Invalid slice range ({s_i}, {e_i}); expected 0 <= start < end")
            rng = (s_i, e_i)
            if rng in seen:
                raise ValueError(f"Duplicate slice range {rng} in SlicedLoRALinear")
            seen.add(rng)
            parsed_ranges.append(rng)
            if a_t.ndim != 2 or b_eff_t.ndim != 2:
                raise ValueError(
                    f"LoRA slice tensors for {rng} must be 2D, got {tuple(a_t.shape)} and {tuple(b_eff_t.shape)}"
                )
            if a_t.shape[1] != b_eff_t.shape[0]:
                raise ValueError(
                    f"LoRA rank mismatch for {rng}: a_t={tuple(a_t.shape)} vs b_eff_t={tuple(b_eff_t.shape)}"
                )
            width = e_i - s_i
            if b_eff_t.shape[1] != width:
                raise ValueError(
                    f"Slice output width mismatch for {rng}: expected {width}, got b_eff_t={tuple(b_eff_t.shape)}"
                )
            if in_dim is not None and a_t.shape[0] != in_dim:
                raise ValueError(
                    f"Slice input feature mismatch for {rng}: expected {in_dim}, got a_t={tuple(a_t.shape)}"
                )
            if out_dim is not None and e_i > out_dim:
                raise ValueError(
                    f"Slice range {rng} exceeds base output dimension {out_dim}"
                )
        parsed_ranges.sort()
        for prev_rng, cur_rng in zip(parsed_ranges, parsed_ranges[1:]):
            if prev_rng[1] > cur_rng[0]:
                raise ValueError(f"Overlapping slice ranges {prev_rng} and {cur_rng}")

    def __init__(
        self,
        base: nn.Module,
        slices: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        fp32_eval: bool = False,
    ) -> None:
        super().__init__()
        self.validate_base_slices(base, slices)
        self.base = base
        self.fp32_eval = fp32_eval
        # Tell vLLM fusion passes to pass unquantized Tensor inputs to this wrapper,
        # and intentionally omit `quant_method` so `process_weights_after_loading`
        # runs only on `self.base` (never passing this wrapper as a LinearBase).
        self.requires_unquantized_input = True
        self._ranges: List[Tuple[int, int]] = []

        for idx, (start, end, a_t, b_eff_t) in enumerate(slices):
            self._ranges.append((int(start), int(end)))
            self.register_buffer(f"a_t_{idx}", a_t.contiguous())
            self.register_buffer(f"b_t_{idx}", b_eff_t.contiguous())

        self._n_slices = len(self._ranges)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "quant_method":
                raise
            base = self._modules.get("base")
            if base is not None:
                return getattr(base, name)
            raise

    @torch.no_grad()
    def zero_slices_(self) -> None:
        """Zero all pre-allocated LoRA slice buffers in-place without changing ``data_ptr()``."""
        for idx in range(self._n_slices):
            getattr(self, f"a_t_{idx}").zero_()
            getattr(self, f"b_t_{idx}").zero_()

    def validate_slices(
        self,
        slices: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        allow_partial: bool = False,
    ) -> None:
        """Validate slice counts, ranges, uniqueness, and tensor shapes before mutating buffers."""
        if not allow_partial:
            if len(slices) != self._n_slices:
                raise ValueError(f"Slice count mismatch: {len(slices)} != {self._n_slices}")
            for idx, (start, end, a_t, b_eff_t) in enumerate(slices):
                rng = (int(start), int(end))
                if rng != self._ranges[idx]:
                    raise ValueError(
                        f"Slice range mismatch at slot {idx}: {rng} != {self._ranges[idx]}"
                    )
                buf_a = getattr(self, f"a_t_{idx}")
                buf_b = getattr(self, f"b_t_{idx}")
                if tuple(buf_a.shape) != tuple(a_t.shape) or tuple(buf_b.shape) != tuple(b_eff_t.shape):
                    raise ValueError(
                        f"Slice shape mismatch for range {rng}: "
                        f"expected ({tuple(buf_a.shape)}, {tuple(buf_b.shape)}), "
                        f"got ({tuple(a_t.shape)}, {tuple(b_eff_t.shape)})"
                    )
            return

        range_to_idx = {rng: idx for idx, rng in enumerate(self._ranges)}
        seen: set[Tuple[int, int]] = set()
        for start, end, a_t, b_eff_t in slices:
            rng = (int(start), int(end))
            if rng in seen:
                raise ValueError(f"Duplicate slice range {rng} in hot-reload update")
            seen.add(rng)
            if rng not in range_to_idx:
                raise ValueError(
                    f"Slice range {rng} not in pre-allocated topology {self._ranges}; "
                    "cannot expand LoRA topology during hot-reload."
                )
            idx = range_to_idx[rng]
            buf_a = getattr(self, f"a_t_{idx}")
            buf_b = getattr(self, f"b_t_{idx}")
            if tuple(buf_a.shape) != tuple(a_t.shape) or tuple(buf_b.shape) != tuple(b_eff_t.shape):
                raise ValueError(
                    f"Slice shape mismatch for range {rng}: "
                    f"expected ({tuple(buf_a.shape)}, {tuple(buf_b.shape)}), "
                    f"got ({tuple(a_t.shape)}, {tuple(b_eff_t.shape)})"
                )

    @torch.no_grad()
    def update_slices_(
        self,
        slices: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        allow_partial: bool = False,
    ) -> None:
        """Overwrite LoRA slice buffers atomically in-place, preserving CUDA-Graph ``data_ptr()``s."""
        self.validate_slices(slices, allow_partial=allow_partial)
        if not allow_partial:
            for idx, (_start, _end, a_t, b_eff_t) in enumerate(slices):
                buf_a = getattr(self, f"a_t_{idx}")
                buf_b = getattr(self, f"b_t_{idx}")
                buf_a.copy_(a_t.to(device=buf_a.device, dtype=buf_a.dtype))
                buf_b.copy_(b_eff_t.to(device=buf_b.device, dtype=buf_b.dtype))
            return

        self.zero_slices_()
        range_to_idx = {rng: idx for idx, rng in enumerate(self._ranges)}
        for start, end, a_t, b_eff_t in slices:
            idx = range_to_idx[(int(start), int(end))]
            buf_a = getattr(self, f"a_t_{idx}")
            buf_b = getattr(self, f"b_t_{idx}")
            buf_a.copy_(a_t.to(device=buf_a.device, dtype=buf_a.dtype))
            buf_b.copy_(b_eff_t.to(device=buf_b.device, dtype=buf_b.dtype))

    def forward(self, x: torch.Tensor):
        res = self.base(x)
        if isinstance(res, tuple):
            out, bias = res
            is_tuple = True
        else:
            out, bias = res, None
            is_tuple = False

        if self._n_slices == 0:
            return (out, bias) if is_tuple else out

        # Single full-width target (e.g. o_proj, out_proj, down_proj)
        if self._n_slices == 1 and self._ranges[0][0] == 0 and self._ranges[0][1] == out.shape[-1]:
            a_t = getattr(self, "a_t_0")
            b_t = getattr(self, "b_t_0")
            if self.fp32_eval:
                delta = ((x.float() @ a_t.float()) @ b_t.float()).to(out.dtype)
            else:
                delta = (x @ a_t.to(x.dtype)) @ b_t.to(x.dtype)
            out = out + delta
            return (out, bias) if is_tuple else out

        # Fused column-parallel target (qkv_proj, in_proj_qkvz, in_proj_ba, gate_up_proj)
        # Clone once so slice updates remain out-of-place & torch.compile / CUDA-Graph safe
        out = out.clone()
        for idx in range(self._n_slices):
            start, end = self._ranges[idx]
            a_t = getattr(self, f"a_t_{idx}")
            b_t = getattr(self, f"b_t_{idx}")
            if self.fp32_eval:
                delta = ((x.float() @ a_t.float()) @ b_t.float()).to(out.dtype)
            else:
                delta = (x @ a_t.to(x.dtype)) @ b_t.to(x.dtype)
            out[..., start:end] = out[..., start:end] + delta
        return (out, bias) if is_tuple else out


def fold_lora_pair(
    tensors: dict[str, torch.Tensor],
    key_prefix: str,
    *,
    lora_alpha: float,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    per_pass: bool,
    dtype: torch.dtype = torch.bfloat16,
    max_slot: Optional[int] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Load `(lora_a, lora_b)` and fold `scale * (1 + pass_delta[p] + rem_delta[r])`
    into `b_eff_t`, returning `(a_t [in, r], b_eff_t [r, out])` or `None` if absent.
    """
    ka = f"{key_prefix}.lora_a"
    kb = f"{key_prefix}.lora_b"
    if ka not in tensors or kb not in tensors:
        return None
    a = tensors[ka].float()  # (r, in)
    b = tensors[kb].float()  # (out, r)
    rank = a.shape[0]
    scale = (lora_alpha / float(rank)) if (rank > 0 and lora_alpha > 0.0) else (1.0 if rank > 0 else 0.0)

    gate = torch.ones(rank, dtype=torch.float32)
    if per_pass and p_idx is not None and rem_idx is not None:
        kp = f"{key_prefix}.pass_delta"
        kr = f"{key_prefix}.rem_delta"
        if kp in tensors and kr in tensors:
            ns = tensors[kp].shape[0]
            pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
            gate = gate + tensors[kp][pi].float() + tensors[kr][ri].float()

    b_eff = b * (gate * scale).unsqueeze(0)  # (out, r)
    return a.t().to(dtype).contiguous(), b_eff.t().to(dtype).contiguous()


@torch.no_grad()
def zero_loop_modules(
    workspace_entries: Sequence[nn.Module],
    cross_pass_mixers: Sequence[Sequence[nn.Module]],
    loop_pass_layers: Sequence[Sequence[nn.Module]],
    coda_layers: Sequence[nn.Module],
    residual_gates: Sequence[nn.Module] = (),
) -> None:
    """Zero all pre-allocated adapter buffers in-place without mutating module topology."""
    for we in workspace_entries:
        if hasattr(we, "gs_eff"):
            we.gs_eff.zero_()
        if hasattr(we, "gm_eff"):
            we.gm_eff.zero_()
    for rg in residual_gates:
        if hasattr(rg, "gate"):
            rg.gate.zero_()
    for pass_mixers in cross_pass_mixers:
        for mx in pass_mixers:
            if hasattr(mx, "g_eff"):
                mx.g_eff.zero_()
            if hasattr(mx, "dk_eff"):
                mx.dk_eff.zero_()
    for pass_layers in loop_pass_layers:
        for lyr in pass_layers:
            for mod in lyr.modules():
                if isinstance(mod, SlicedLoRALinear):
                    mod.zero_slices_()
    for lyr in coda_layers:
        for mod in lyr.modules():
            if isinstance(mod, SlicedLoRALinear):
                mod.zero_slices_()
