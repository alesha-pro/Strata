"""vLLM model implementation for Looped Qwen3.8-Flash-Next (`LoopedQwen4ExpForCausalLM`
and `LoopedQwen4ExpForConditionalGeneration`).

Key invariants for `qwen4_exp` (48 layers, `hc_count=4`, 512-expert MoE, QSA + PLE):
  * **Zero 512-expert duplication & zero transient OOM:** Extra-pass `Qwen4ExpDecoderLayer`
    shells are constructed one layer at a time with immediate sharing of `mlp.experts`,
    `mlp.shared_expert_gate`, `attn_hyper_connection`, and `mlp_hyper_connection`,
    keeping `mlp` and `mlp.shared_expert` shells distinct for pass-specific LoRAs.
  * **Per-pass QSA + QSAIndexer + GDN cache isolation:** Every extra-pass QSA layer
    allocates its own `Attention(prefix=...)` AND its own `QSAIndexer(prefix=...)`
    (sharing only stateless `index_qk_proj`, `q_layernorm`, `k_layernorm`, `rotary_emb`),
    preventing pass `p >= 1` from overwriting pass `0`'s sparse-indexer cache in
    `forward_context`.
  * **PLE prelude enforcement & 4-stream HC recurrence:** Asserts all `ple_layer_ids`
    live inside `prelude` (`0..core_start-1`), tiles `embed_input_ids` / spliced
    multimodal embeddings `4x` before L0, applies ratio-preserving `LoopCD-Hidden`
    before Coda, and collapses via `self.hyper_connection_mixer` after L47.
"""
from __future__ import annotations

import gc
import inspect
import math
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any, List, Optional, Tuple

import safetensors.torch as st_torch
import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, maybe_prefix
from vllm.sequence import IntermediateTensors

from .layers import (
    HCPreFoldedCrossPassMixer,
    HCPreFoldedWorkspaceEntry,
    SlicedLoRALinear,
    _clamp_slot,
    fold_lora_pair,
    rms_match,
    zero_loop_modules,
)
from .loop_guards import (
    compute_thinking_token_mask,
    outlier_guarded_loopcd_hidden,
    riccati_damp_step,
)
from .modeling_looped_qwen3_5 import (
    LoopedRuntimeConfig,
    _effective_max_slot,
    _resolve_forward_context_query_start_loc,
    refresh_loop_cfg_from_ckpt_json,
    resolve_adapter_checkpoint,
    resolve_loop_config,
    sync_loop_cd_buffers,
    validate_loop_cd_buffers,
)

logger = init_logger(__name__)


def _resolve_flash_loop_config(vllm_config: VllmConfig) -> LoopedRuntimeConfig:
    return resolve_loop_config(
        vllm_config,
        default_core_start=16,
        default_core_end=32,
        default_coda_lora_layers=8,
    )


def _share_qwen4_layer_base_modules(dst_layer: nn.Module, src_layer: nn.Module) -> None:
    """Share all frozen weight-bearing submodules from `src_layer` into `dst_layer`
    while preserving distinct stateful cache owners (`linear_attn`, `self_attn.attn`,
    and `self_attn.indexer`) and distinct `mlp` / `shared_expert` shells for LoRA.
    """
    dst_layer.attn_hyper_connection = src_layer.attn_hyper_connection
    dst_layer.mlp_hyper_connection = src_layer.mlp_hyper_connection

    # MoE: share 512 routed experts + shared_expert_gate; keep `mlp`, `mlp.experts`
    # (when already sharing `routed_experts`), and `shared_expert` shells distinct so
    # pass-specific `mlp.gate` and `shared_expert.*` LoRAs don't alias across passes.
    if hasattr(src_layer.mlp, "experts"):
        dst_exp = getattr(dst_layer.mlp, "experts", None)
        src_exp = src_layer.mlp.experts
        already_shared_routed = (
            dst_exp is not None
            and dst_exp is not src_exp
            and getattr(dst_exp, "routed_experts", None) is getattr(src_exp, "routed_experts", object())
        )
        if not already_shared_routed:
            dst_layer.mlp.experts = src_exp
    if hasattr(src_layer.mlp, "gate"):
        dst_layer.mlp.gate = src_layer.mlp.gate
        dst_exp = getattr(dst_layer.mlp, "experts", None)
        if dst_exp is not None and dst_exp is not getattr(src_layer.mlp, "experts", None) and hasattr(dst_exp, "gate"):
            dst_exp.gate = dst_layer.mlp.gate
    if hasattr(src_layer.mlp, "shared_expert_gate"):
        dst_layer.mlp.shared_expert_gate = src_layer.mlp.shared_expert_gate
        dst_exp = getattr(dst_layer.mlp, "experts", None)
        if (
            dst_exp is not None
            and dst_exp is not getattr(src_layer.mlp, "experts", None)
            and getattr(dst_exp, "shared_expert_gate", None) is not None
        ):
            dst_exp.shared_expert_gate = dst_layer.mlp.shared_expert_gate
    if hasattr(src_layer.mlp, "shared_expert") and hasattr(dst_layer.mlp, "shared_expert"):
        dst_se = dst_layer.mlp.shared_expert
        src_se = src_layer.mlp.shared_expert
        for attr in ("gate_up_proj", "gate_proj", "up_proj", "down_proj", "expert_gate"):
            if hasattr(src_se, attr):
                setattr(dst_se, attr, getattr(src_se, attr))

    if getattr(src_layer, "layer_type", "") == "linear_attention" or hasattr(src_layer, "linear_attn"):
        dst_la = dst_layer.linear_attn
        src_la = src_layer.linear_attn
        for attr in (
            "in_proj_qkvz",
            "in_proj_ba",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_b",
            "in_proj_a",
            "out_proj",
            "conv1d",
            "A_log",
            "dt_bias",
            "norm",
        ):
            if hasattr(src_la, attr):
                setattr(dst_la, attr, getattr(src_la, attr))
    else:
        dst_sa = dst_layer.self_attn
        src_sa = src_layer.self_attn
        for attr in ("qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "rotary_emb"):
            if hasattr(src_sa, attr):
                setattr(dst_sa, attr, getattr(src_sa, attr))
        # CRITICAL: Keep `dst_sa.indexer` as its own distinct QSAIndexer instance
        # (owning its own `prefix` in vLLM's forward_context) and share ONLY its weights!
        if hasattr(src_sa, "indexer") and src_sa.indexer is not None and hasattr(dst_sa, "indexer") and dst_sa.indexer is not None:
            for i_attr in ("index_qk_proj", "q_layernorm", "k_layernorm", "rotary_emb"):
                if hasattr(src_sa.indexer, i_attr):
                    setattr(dst_sa.indexer, i_attr, getattr(src_sa.indexer, i_attr))


def _plan_qwen4_layer_loras(
    layer: nn.Module,
    tensors: dict[str, torch.Tensor],
    *,
    key_prefix: str,
    lora_alpha: float,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    per_pass: bool,
    fp32_eval: bool,
    dtype: torch.dtype,
    device: torch.device,
    config: Any,
    max_slot: Optional[int] = None,
    allow_new_wrappers: bool = True,
) -> Tuple[int, List[Callable[[], None]]]:
    n_attached = 0
    commits: List[Callable[[], None]] = []

    def _to_dev(pair):
        return (pair[0].to(device=device), pair[1].to(device=device)) if pair is not None else None

    def _stage(owner: nn.Module, attr: str, slices) -> None:
        mod = getattr(owner, attr)
        if isinstance(mod, SlicedLoRALinear):
            mod.validate_slices(slices, allow_partial=True)
            commits.append(lambda m=mod, s=slices: m.update_slices_(s, allow_partial=True))
            return
        if not allow_new_wrappers:
            raise RuntimeError(
                "Cannot attach new SlicedLoRALinear topology during adapter hot-reload; "
                "reload requires matching or subset LoRA projections to preserve CUDA graphs."
            )
        SlicedLoRALinear.validate_base_slices(mod, slices)
        commits.append(
            lambda o=owner, a=attr, m=mod, s=slices: setattr(
                o, a, SlicedLoRALinear(m, s, fp32_eval=fp32_eval)
            )
        )

    hidden = int(config.hidden_size)
    if getattr(layer, "layer_type", "") == "linear_attention" or hasattr(layer, "linear_attn"):
        la = layer.linear_attn
        key_dim = int(config.linear_num_key_heads) * int(config.linear_key_head_dim)
        val_dim = int(config.linear_num_value_heads) * int(config.linear_value_head_dim)
        qkv_dim = 2 * key_dim + val_dim
        num_v = int(config.linear_num_value_heads)

        pqkv = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.linear_attn.in_proj_qkv",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype, max_slot=max_slot,
        ))
        pz = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.linear_attn.in_proj_z",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype, max_slot=max_slot,
        ))
        if hasattr(la, "in_proj_qkvz"):
            qkvz_slices = []
            if pqkv is not None:
                qkvz_slices.append((0, qkv_dim, pqkv[0], pqkv[1]))
            if pz is not None:
                qkvz_slices.append((qkv_dim, qkv_dim + val_dim, pz[0], pz[1]))
            if qkvz_slices:
                _stage(la, "in_proj_qkvz", qkvz_slices)
                n_attached += len(qkvz_slices)
        else:
            if pqkv is not None and hasattr(la, "in_proj_qkv"):
                _stage(la, "in_proj_qkv", [(0, qkv_dim, pqkv[0], pqkv[1])])
                n_attached += 1
            if pz is not None and hasattr(la, "in_proj_z"):
                _stage(la, "in_proj_z", [(0, val_dim, pz[0], pz[1])])
                n_attached += 1

        pb = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.linear_attn.in_proj_b",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype, max_slot=max_slot,
        ))
        pa = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.linear_attn.in_proj_a",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype, max_slot=max_slot,
        ))
        if hasattr(la, "in_proj_ba"):
            ba_slices = []
            if pb is not None:
                ba_slices.append((0, num_v, pb[0], pb[1]))
            if pa is not None:
                ba_slices.append((num_v, 2 * num_v, pa[0], pa[1]))
            if ba_slices:
                _stage(la, "in_proj_ba", ba_slices)
                n_attached += len(ba_slices)
        else:
            if pb is not None and hasattr(la, "in_proj_b"):
                _stage(la, "in_proj_b", [(0, num_v, pb[0], pb[1])])
                n_attached += 1
            if pa is not None and hasattr(la, "in_proj_a"):
                _stage(la, "in_proj_a", [(0, num_v, pa[0], pa[1])])
                n_attached += 1

        po = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.linear_attn.out_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype, max_slot=max_slot,
        ))
        if po is not None:
            _stage(la, "out_proj", [(0, hidden, po[0], po[1])])
            n_attached += 1
    else:
        sa = layer.self_attn
        q_dim = int(config.num_attention_heads) * int(config.head_dim) * 2
        kv_dim = int(config.num_key_value_heads) * int(config.head_dim)
        pq = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.self_attn.q_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype, max_slot=max_slot,
        ))
        pk = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.self_attn.k_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype, max_slot=max_slot,
        ))
        pv = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.self_attn.v_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype, max_slot=max_slot,
        ))
        if hasattr(sa, "qkv_proj"):
            qkv_slices = []
            if pq is not None:
                qkv_slices.append((0, q_dim, pq[0], pq[1]))
            if pk is not None:
                qkv_slices.append((q_dim, q_dim + kv_dim, pk[0], pk[1]))
            if pv is not None:
                qkv_slices.append((q_dim + kv_dim, q_dim + 2 * kv_dim, pv[0], pv[1]))
            if qkv_slices:
                _stage(sa, "qkv_proj", qkv_slices)
                n_attached += len(qkv_slices)
        else:
            if pq is not None and hasattr(sa, "q_proj"):
                _stage(sa, "q_proj", [(0, q_dim, pq[0], pq[1])])
                n_attached += 1
            if pk is not None and hasattr(sa, "k_proj"):
                _stage(sa, "k_proj", [(0, kv_dim, pk[0], pk[1])])
                n_attached += 1
            if pv is not None and hasattr(sa, "v_proj"):
                _stage(sa, "v_proj", [(0, kv_dim, pv[0], pv[1])])
                n_attached += 1

        po = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.self_attn.o_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype, max_slot=max_slot,
        ))
        if po is not None:
            _stage(sa, "o_proj", [(0, hidden, po[0], po[1])])
            n_attached += 1

    # MoE router + shared_expert LoRA
    mlp = layer.mlp
    pr = _to_dev(fold_lora_pair(
        tensors, f"{key_prefix}.mlp.gate",
        lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype, max_slot=max_slot,
    ))
    if pr is not None and hasattr(mlp, "gate"):
        n_exp = int(config.num_experts)
        _stage(mlp, "gate", [(0, n_exp, pr[0], pr[1])])

        def _sync_runner_gate(m=mlp) -> None:
            exp = getattr(m, "experts", None)
            if exp is not None and hasattr(exp, "gate"):
                exp.gate = m.gate
                if hasattr(exp, "_fse_fuse_gate"):
                    exp._fse_fuse_gate = False
                if hasattr(exp, "_combined_gate_weight"):
                    exp._combined_gate_weight = None

        commits.append(_sync_runner_gate)
        n_attached += 1

    if hasattr(mlp, "shared_expert"):
        se = mlp.shared_expert
        se_inter = int(config.shared_expert_intermediate_size)
        pg = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.mlp.shared_expert.gate_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype, max_slot=max_slot,
        ))
        pu = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.mlp.shared_expert.up_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype, max_slot=max_slot,
        ))
        if hasattr(se, "gate_up_proj"):
            gu_slices = []
            if pg is not None:
                gu_slices.append((0, se_inter, pg[0], pg[1]))
            if pu is not None:
                gu_slices.append((se_inter, 2 * se_inter, pu[0], pu[1]))
            if gu_slices:
                _stage(se, "gate_up_proj", gu_slices)
                n_attached += len(gu_slices)
        else:
            if pg is not None and hasattr(se, "gate_proj"):
                _stage(se, "gate_proj", [(0, se_inter, pg[0], pg[1])])
                n_attached += 1
            if pu is not None and hasattr(se, "up_proj"):
                _stage(se, "up_proj", [(0, se_inter, pu[0], pu[1])])
                n_attached += 1

        pd = _to_dev(fold_lora_pair(
            tensors, f"{key_prefix}.mlp.shared_expert.down_proj",
            lora_alpha=lora_alpha, p_idx=p_idx, rem_idx=rem_idx, per_pass=per_pass, dtype=dtype, max_slot=max_slot,
        ))
        if pd is not None and hasattr(se, "down_proj"):
            _stage(se, "down_proj", [(0, hidden, pd[0], pd[1])])
            n_attached += 1

    return n_attached, commits


def _attach_qwen4_layer_loras(
    layer: nn.Module,
    tensors: dict[str, torch.Tensor],
    *,
    key_prefix: str,
    lora_alpha: float,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    per_pass: bool,
    fp32_eval: bool,
    dtype: torch.dtype,
    device: torch.device,
    config: Any,
    max_slot: Optional[int] = None,
    allow_new_wrappers: bool = True,
) -> int:
    n_attached, commits = _plan_qwen4_layer_loras(
        layer,
        tensors,
        key_prefix=key_prefix,
        lora_alpha=lora_alpha,
        p_idx=p_idx,
        rem_idx=rem_idx,
        per_pass=per_pass,
        fp32_eval=fp32_eval,
        dtype=dtype,
        device=device,
        config=config,
        max_slot=max_slot,
        allow_new_wrappers=allow_new_wrappers,
    )
    for fn in commits:
        fn()
    return n_attached


def _import_vllm_qwen4_exp():
    """Import real vLLM 0.34+ `vllm.models.qwen4_exp.{nvidia,amd}.model` or
    fallback `vllm.model_executor.models.qwen4_exp`.
    """
    try:
        from vllm.platforms import current_platform

        if current_platform.is_rocm():
            from vllm.models.qwen4_exp.amd import model as vq4
        else:
            from vllm.models.qwen4_exp.nvidia import model as vq4
        return vq4
    except ImportError:
        from vllm.model_executor.models import qwen4_exp as vq4
        return vq4


def build_qwen4_exp_classes():
    """Dynamically bind onto vLLM's `qwen4_exp` module when present."""
    vq4 = _import_vllm_qwen4_exp()

    Qwen4ExpModel = vq4.Qwen4ExpModel
    Qwen4ExpDecoderLayer = vq4.Qwen4ExpDecoderLayer
    Qwen4ExpForCausalLMBase = (
        getattr(vq4, "Qwen4ExpForCausalLM", None)
        or getattr(vq4, "Qwen4ExpForCausalLMBase", None)
    )
    if Qwen4ExpForCausalLMBase is None:
        raise ImportError(
            f"{vq4.__name__} lacks Qwen4ExpForCausalLM / Qwen4ExpForCausalLMBase"
        )
    Qwen4ExpForConditionalGenerationBase = vq4.Qwen4ExpForConditionalGeneration
    ignored_missing_suffixes = getattr(vq4, "_QWEN4_EXP_IGNORED_MISSING_SUFFIXES", None)
    enable_low_latency_gemm = getattr(vq4, "enable_qwen4_exp_low_latency_gemm", None)
    request_hc_warmup = getattr(vq4, "request_hc_down_silu_warmup", None)

    class LoopedQwen4ExpModel(Qwen4ExpModel):
        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            if get_tensor_model_parallel_world_size() != 1:
                raise ValueError("LoopedQwen4ExpModel currently requires tensor_parallel_size == 1")
            if get_pp_group().world_size != 1:
                raise ValueError("LoopedQwen4ExpModel currently requires pipeline_parallel_size == 1")

            self.loop_cfg = _resolve_flash_loop_config(vllm_config)
            self._init_loop_cfg = replace(self.loop_cfg)
            T = self.loop_cfg.num_passes
            cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
            ple_ids = list(getattr(self.config, "ple_layer_ids", None) or [])
            for pid in ple_ids:
                if (int(pid) - 1) < 0 or (int(pid) - 1) >= cs:
                    raise ValueError(
                        f"PLE layer {pid} (0-indexed {int(pid)-1}) must precede core_start={cs}"
                    )

            hidden = int(self.config.hidden_size)
            hc_count = int(getattr(self.config, "hc_count", 4))
            hc_hidden = hidden * hc_count
            eps = float(getattr(self.config, "rms_norm_eps", 1e-6))

            self.loop_pass_layers = nn.ModuleList()
            self.workspace_entries = nn.ModuleList()
            self.cross_pass_mixers = nn.ModuleList()
            self.residual_gates = nn.ModuleList()
            self.register_buffer("cd_omega_buf", torch.zeros(1, dtype=torch.float32), persistent=False)
            self.register_buffer(
                "cd_thinking_buf",
                torch.tensor([1.0 if self.loop_cfg.loop_cd_thinking else 0.0], dtype=torch.float32),
                persistent=False,
            )

            layer_sig = inspect.signature(Qwen4ExpDecoderLayer.__init__)
            try:
                from vllm.model_executor.models import qwen3_next as _qwen3_next_mod
            except Exception:
                _qwen3_next_mod = None
            if T > 1:
                for p in range(1, T):
                    pass_tag = chr(ord("a") + p)
                    pass_layers = nn.ModuleList()
                    pass_mixers = nn.ModuleList()
                    for i in range(ce - cs):
                        lid = cs + i
                        extra_prefix = f"{prefix}.loop_pass_{pass_tag}.layers.{lid}"
                        kwargs: dict[str, Any] = {"prefix": extra_prefix}
                        if "vllm_config" in layer_sig.parameters:
                            kwargs["vllm_config"] = vllm_config
                        if "config" in layer_sig.parameters:
                            kwargs["config"] = self.config
                        if "layer_idx" in layer_sig.parameters:
                            kwargs["layer_idx"] = lid
                        if "layer_type" in layer_sig.parameters:
                            kwargs["layer_type"] = self.config.layer_types[lid]
                        if "topk_indices_buffer" in layer_sig.parameters:
                            kwargs["topk_indices_buffer"] = getattr(self, "topk_indices_buffer", None)
                        src_experts = getattr(getattr(self.layers[lid], "mlp", None), "experts", None)
                        reuse_runner = (
                            _qwen3_next_mod is not None
                            and hasattr(_qwen3_next_mod, "FusedMoEFactory")
                            and src_experts is not None
                            and hasattr(src_experts, "routed_experts")
                            and hasattr(src_experts, "router")
                            and hasattr(src_experts, "moe_config")
                        )
                        if reuse_runner:
                            orig_factory = _qwen3_next_mod.FusedMoEFactory

                            def _shared_moe_factory(*_a, _se=src_experts, **f_kw):
                                return type(_se)(
                                    layer_name=f_kw["prefix"],
                                    moe_config=_se.moe_config,
                                    router=_se.router,
                                    routed_experts=_se.routed_experts,
                                    enable_dbo=_se.enable_dbo,
                                    gate=f_kw.get("gate"),
                                    shared_experts=f_kw.get("shared_experts"),
                                    shared_expert_gate=f_kw.get("shared_expert_gate"),
                                    routed_input_transform=_se.routed_input_transform,
                                    routed_output_transform=_se.routed_output_transform,
                                    routed_scaling_factor=_se.routed_scaling_factor,
                                )

                            _qwen3_next_mod.FusedMoEFactory = _shared_moe_factory
                            try:
                                extra_layer = Qwen4ExpDecoderLayer(**kwargs)
                            finally:
                                _qwen3_next_mod.FusedMoEFactory = orig_factory
                        else:
                            extra_layer = Qwen4ExpDecoderLayer(**kwargs)
                        _share_qwen4_layer_base_modules(extra_layer, self.layers[lid])
                        pass_layers.append(extra_layer)
                        pass_mixers.append(
                            HCPreFoldedCrossPassMixer(hidden, hc_count, self.loop_cfg.mixer_rank, eps=eps)
                        )
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    self.loop_pass_layers.append(pass_layers)
                    if self.loop_cfg.mode == "gated_workspace":
                        self.workspace_entries.append(
                            HCPreFoldedWorkspaceEntry(hidden, hc_count, self.loop_cfg.entry_rank, eps=eps)
                        )
                    elif self.loop_cfg.mode == "residual_refine":
                        gate_mod = nn.Module()
                        gate_mod.register_buffer("gate", torch.zeros(hc_hidden, dtype=torch.float32))
                        self.residual_gates.append(gate_mod)
                    self.cross_pass_mixers.append(pass_mixers)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            self._loop_adapters_loaded = False
            self._loras_topology_frozen = False
            self._layer_fwd_params = set(inspect.signature(self.layers[0].forward).parameters)
            self._uses_deferred_hc = (
                "prev_block_output" in self._layer_fwd_params
                and "prev_injection" in self._layer_fwd_params
            )

        def _materialize_hc(
            self,
            layer: nn.Module,
            hidden_states: torch.Tensor,
            block_output: Optional[torch.Tensor],
            injection: Optional[torch.Tensor],
        ) -> torch.Tensor:
            if block_output is None:
                return hidden_states
            return layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)

        def _call_layer_deferred(
            self,
            layer: nn.Module,
            hidden_states: torch.Tensor,
            block_output: Optional[torch.Tensor],
            injection: Optional[torch.Tensor],
            positions: torch.Tensor,
            ple_toks: Optional[torch.Tensor] = None,
            query_start_loc: Optional[torch.Tensor] = None,
            ngram_context: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
            if self._uses_deferred_hc:
                h, bo, inj = layer(
                    hidden_states=hidden_states,
                    prev_block_output=block_output,
                    prev_injection=injection,
                    positions=positions,
                    input_ids=ple_toks,
                    query_start_loc=query_start_loc,
                    ngram_context=ngram_context,
                )
                return h, bo, inj
            kw: dict[str, Any] = {
                "positions": positions,
                "hidden_states": hidden_states,
            }
            if "ple_input_ids" in self._layer_fwd_params:
                kw["ple_input_ids"] = ple_toks
            elif "input_ids" in self._layer_fwd_params:
                kw["input_ids"] = ple_toks
            out = layer(**kw)
            if isinstance(out, tuple):
                if len(out) == 2 and out[1] is not None and isinstance(out[1], torch.Tensor):
                    return out[0] + out[1], None, None
                return out[0], None, None
            return out, None, None

        @torch.no_grad()
        def _zero_all_adapters(self) -> None:
            ce = self.loop_cfg.core_end
            n_coda = min(self.loop_cfg.coda_lora_layers, len(self.layers) - ce)
            zero_loop_modules(
                self.workspace_entries,
                self.cross_pass_mixers,
                self.loop_pass_layers,
                self.layers[ce : ce + n_coda],
                residual_gates=self.residual_gates,
            )

        def load_loop_adapters(self, ckpt_override: Optional[str] = None) -> None:
            if self.loop_cfg.num_passes <= 1:
                return
            if self._loop_adapters_loaded and ckpt_override is None:
                return
            target_ckpt = (
                resolve_adapter_checkpoint(ckpt_override)
                if ckpt_override is not None
                else self.loop_cfg.ckpt_path
            )
            dev = self.embed_tokens.weight.device
            dtype = self.embed_tokens.weight.dtype

            if not target_ckpt:
                new_cfg = (
                    replace(
                        self._init_loop_cfg,
                        ckpt_path=None,
                        t_max=None,
                        loop_cd_omega=0.0,
                    )
                    if ckpt_override is not None
                    else self.loop_cfg
                )
                validate_loop_cd_buffers(
                    self, dev, topology_frozen=self._loras_topology_frozen, loop_cfg=new_cfg
                )
                self._zero_all_adapters()
                self.loop_cfg = new_cfg
                sync_loop_cd_buffers(
                    self, self.loop_cfg, dev, topology_frozen=self._loras_topology_frozen
                )
                logger.warning(
                    "LoopedQwen4ExpModel running with num_passes=%d and no VLLM_LOOPED_CKPT; "
                    "adapters remain zero-initialized (exact T=1 identity).",
                    self.loop_cfg.num_passes,
                )
                self._loras_topology_frozen = True
                self._loop_adapters_loaded = True
                return

            if not Path(target_ckpt).is_file():
                raise FileNotFoundError(f"Adapter checkpoint not found: {target_ckpt}")

            # Phase 1: Stage & validate metadata, checkpoint tensors, shapes, and topology
            # BEFORE zeroing or mutating any live weight, buffer, or loop_cfg field.
            staged_cfg = replace(self.loop_cfg, ckpt_path=target_ckpt)
            if ckpt_override is not None:
                refresh_loop_cfg_from_ckpt_json(staged_cfg, target_ckpt, defaults=self._init_loop_cfg)
            else:
                staged_cfg.t_max = self.loop_cfg.t_max

            max_slot = _effective_max_slot(staged_cfg)
            allow_new = not self._loras_topology_frozen

            tensors = st_torch.load_file(target_ckpt, device="cpu")
            T = staged_cfg.num_passes
            cs, ce = staged_cfg.core_start, staged_cfg.core_end
            total_loras = 0

            staged_we: List[Tuple[HCPreFoldedWorkspaceEntry, dict[str, torch.Tensor]]] = []
            staged_rg: List[Tuple[nn.Module, torch.Tensor]] = []
            staged_mx: List[Tuple[HCPreFoldedCrossPassMixer, dict[str, torch.Tensor]]] = []
            lora_commits: List[Callable[[], None]] = []

            rg_indices = sorted(
                int(k.split(".", 1)[1])
                for k in tensors
                if k.startswith("residual_gates.") and k.split(".", 1)[1].isdigit()
            )
            n_rg_slots = (max(rg_indices) + 1) if rg_indices else 0

            for p in range(1, T):
                p_idx = p - 1
                rem_idx = T - 1 - p
                if staged_cfg.mode == "gated_workspace":
                    we = self.workspace_entries[p - 1]
                    staged_we.append(
                        (
                            we,
                            we.stage_from_ckpt(
                                tensors,
                                p_idx=p_idx,
                                rem_idx=rem_idx,
                                per_pass=staged_cfg.per_pass_conditioning,
                                max_slot=max_slot,
                            ),
                        )
                    )
                elif staged_cfg.mode == "residual_refine":
                    gm = self.residual_gates[p - 1]
                    if n_rg_slots > 0:
                        rg_slot = _clamp_slot(p_idx, n_rg_slots, max_slot)
                        rk = f"residual_gates.{rg_slot}"
                        if rk in tensors:
                            g_val = tensors[rk].float()
                            if tuple(g_val.shape) != tuple(gm.gate.shape):
                                raise ValueError(
                                    f"Residual gate shape mismatch for {rk}: "
                                    f"expected {tuple(gm.gate.shape)}, got {tuple(g_val.shape)}"
                                )
                            staged_rg.append((gm, g_val))
                for i in range(ce - cs):
                    mx_mod = self.cross_pass_mixers[p - 1][i]
                    staged_mx.append(
                        (
                            mx_mod,
                            mx_mod.stage_from_ckpt(
                                tensors,
                                step_idx=i,
                                p_idx=p_idx,
                                rem_idx=rem_idx,
                                per_pass=staged_cfg.per_pass_conditioning,
                                max_slot=max_slot,
                            ),
                        )
                    )
                    n_l, commits = _plan_qwen4_layer_loras(
                        self.loop_pass_layers[p - 1][i],
                        tensors,
                        key_prefix=f"core_steps.{i}.layer",
                        lora_alpha=staged_cfg.lora_alpha,
                        p_idx=p_idx,
                        rem_idx=rem_idx,
                        per_pass=staged_cfg.per_pass_conditioning,
                        fp32_eval=staged_cfg.fp32_lora_eval,
                        dtype=dtype,
                        device=dev,
                        config=self.config,
                        max_slot=max_slot,
                        allow_new_wrappers=allow_new,
                    )
                    total_loras += n_l
                    lora_commits.extend(commits)

            n_coda = min(staged_cfg.coda_lora_layers, len(self.layers) - ce)
            for j in range(n_coda):
                n_l, commits = _plan_qwen4_layer_loras(
                    self.layers[ce + j],
                    tensors,
                    key_prefix=f"coda.{j}",
                    lora_alpha=staged_cfg.lora_alpha,
                    p_idx=None,
                    rem_idx=None,
                    per_pass=False,
                    fp32_eval=staged_cfg.fp32_lora_eval,
                    dtype=dtype,
                    device=dev,
                    config=self.config,
                    max_slot=max_slot,
                    allow_new_wrappers=allow_new,
                )
                total_loras += n_l
                lora_commits.extend(commits)

            validate_loop_cd_buffers(
                self, dev, topology_frozen=self._loras_topology_frozen, loop_cfg=staged_cfg
            )

            # Phase 2: Atomic commit (cannot fail on missing keys, topology, or shape mismatch)
            self._zero_all_adapters()
            for we, st_bufs in staged_we:
                we.commit_staged(st_bufs, dev=dev)
            for gm, g_val in staged_rg:
                first_buf = next(gm.buffers(), None)
                if first_buf is not None:
                    if first_buf.is_meta:
                        gm.to_empty(device=dev)
                    elif first_buf.device != dev:
                        gm.to(dev)
                gm.gate.copy_(g_val.to(device=gm.gate.device, dtype=gm.gate.dtype))
            for mx_mod, st_bufs in staged_mx:
                mx_mod.commit_staged(st_bufs, dev=dev)
            for commit_fn in lora_commits:
                commit_fn()

            sync_loop_cd_buffers(
                self, staged_cfg, dev, topology_frozen=self._loras_topology_frozen
            )
            self.loop_cfg = staged_cfg
            self._loras_topology_frozen = True
            self._loop_adapters_loaded = True
            msg = (
                f"Loaded LoopedQwen3.8-Flash-Next adapters from {target_ckpt} "
                f"(T={T}, mode={self.loop_cfg.mode}, {total_loras} LoRA hooks, "
                f"cd_omega={float(self.cd_omega_buf.item()):.3f})"
            )
            logger.info("%s", msg)
            print(f"[looped-qwen4-exp] {msg}", flush=True)

        @torch.no_grad()
        def set_loop_cd_omega(self, omega: float) -> float:
            val = float(omega)
            if not math.isfinite(val):
                raise ValueError(f"omega must be finite, got {omega!r}")
            self.loop_cfg.loop_cd_omega = val
            self.cd_omega_buf.fill_(val)
            return val

        @torch.no_grad()
        def set_loop_cd_thinking(self, thinking: bool) -> bool:
            """Engine-wide global toggle gating `LoopCD-Hidden` for homogeneous thinking vs direct batches."""
            flag = bool(thinking)
            self.loop_cfg.loop_cd_thinking = flag
            self.cd_thinking_buf.fill_(1.0 if flag else 0.0)
            return flag

        def forward(
            self,
            input_ids: torch.Tensor | None,
            positions: torch.Tensor,
            intermediate_tensors: IntermediateTensors | None = None,
            inputs_embeds: torch.Tensor | None = None,
            ple_input_ids: torch.Tensor | None = None,
            thinking_mask: Optional[torch.Tensor] = None,
            cu_seqlens: Optional[torch.Tensor] = None,
            query_start_loc: Optional[torch.Tensor] = None,
            ngram_context: Optional[torch.Tensor] = None,
            **kwargs: Any,
        ) -> torch.Tensor | IntermediateTensors:
            T = self.loop_cfg.num_passes
            if T <= 1:
                sup_params = inspect.signature(super().forward).parameters
                fwd_kw: dict[str, Any] = {}
                if ple_input_ids is not None and "ple_input_ids" in sup_params:
                    fwd_kw["ple_input_ids"] = ple_input_ids
                if "query_start_loc" in sup_params:
                    fwd_kw["query_start_loc"] = query_start_loc
                if "ngram_context" in sup_params:
                    fwd_kw["ngram_context"] = ngram_context
                for k, v in kwargs.items():
                    if k in sup_params:
                        fwd_kw[k] = v
                return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds, **fwd_kw)

            ple_toks = ple_input_ids if ple_input_ids is not None else input_ids
            if ple_toks is None and inputs_embeds is not None and hasattr(self, "reverse_embedding"):
                ple_toks = self.reverse_embedding(inputs_embeds)

            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)

            # Tile 4x AFTER embed / multimodal feature splice into 4 Hyper-Connection streams
            hc_count = int(getattr(self.config, "hc_count", 4))
            if hidden_states.shape[-1] == int(self.config.hidden_size):
                hidden_states = hidden_states.repeat(*([1] * (hidden_states.ndim - 1)), hc_count)

            cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
            has_prefetch = hasattr(self, "_start_layer_ple_prefetch")

            # 1. Prelude (0 .. core_start - 1), preserving PLE prefetch & deferred HC
            block_output = None
            injection = None
            if has_prefetch and cs > 0:
                self._start_layer_ple_prefetch(self.layers[0], ple_toks, query_start_loc, ngram_context)
            for lid in range(0, cs):
                if has_prefetch and lid + 1 < cs:
                    self._start_layer_ple_prefetch(
                        self.layers[lid + 1], ple_toks, query_start_loc, ngram_context
                    )
                hidden_states, block_output, injection = self._call_layer_deferred(
                    self.layers[lid],
                    hidden_states,
                    block_output,
                    injection,
                    positions,
                    ple_toks,
                    query_start_loc,
                    ngram_context,
                )
            if cs > 0:
                hidden_states = self._materialize_hc(self.layers[cs - 1], hidden_states, block_output, injection)
            anchor = hidden_states

            # 2. Core Pass 0 (core_start .. core_end - 1)
            hidden_states = anchor
            block_output = None
            injection = None
            for lid in range(cs, ce):
                hidden_states, block_output, injection = self._call_layer_deferred(
                    self.layers[lid], hidden_states, block_output, injection, positions, None
                )
            if ce > cs:
                hidden_states = self._materialize_hc(self.layers[ce - 1], hidden_states, block_output, injection)
            m0 = hidden_states
            m_prev = m0
            m_penult = m0
            prev_m_before = m0

            mode = self.loop_cfg.mode
            max_slot = _effective_max_slot(self.loop_cfg)
            for p in range(1, T):
                m_penult = m_prev
                prev_delta = (m_prev - prev_m_before) if p >= 2 else None
                prev_m_before = m_prev
                if mode == "gated_workspace":
                    x = self.workspace_entries[p - 1](anchor, m_prev)
                elif mode == "anchor_reset":
                    x = anchor
                else:
                    x = m_prev
                pass_layers = self.loop_pass_layers[p - 1]
                pass_mixers = self.cross_pass_mixers[p - 1]
                for i in range(ce - cs):
                    x = pass_mixers[i](x, m_prev)
                    x, bo_p, inj_p = self._call_layer_deferred(
                        pass_layers[i], x, None, None, positions, None
                    )
                    x = self._materialize_hc(pass_layers[i], x, bo_p, inj_p)
                if mode == "residual_refine":
                    rg_idx = _clamp_slot(p - 1, len(self.residual_gates), max_slot)
                    g = self.residual_gates[rg_idx].gate
                    xf = m_prev.float()
                    x = (xf + g * (x.float() - xf)).to(x.dtype)
                if self.loop_cfg.riccati_rho_guard > 0.0 and p >= 3 and prev_delta is not None:
                    x, _ = riccati_damp_step(
                        m_prev,
                        x,
                        prev_delta,
                        pass_idx=p,
                        rho_guard=self.loop_cfg.riccati_rho_guard,
                        return_stats=False,
                    )
                m_prev = x

            # Global ratio-preserving LoopCD-Hidden across all 4 Hyper-Connection streams
            m_ref = m0 if self.loop_cfg.loop_cd_ref == "first" else m_penult
            if thinking_mask is not None:
                omega_eff = self.cd_omega_buf
                thinking_arg: bool | torch.Tensor = thinking_mask
            elif (
                self.loop_cfg.think_start_token_id is not None
                and self.loop_cfg.think_end_token_id is not None
                and input_ids is not None
            ):
                qsl_eff = query_start_loc
                if (
                    qsl_eff is None
                    and cu_seqlens is None
                    and (input_ids.ndim == 1 or input_ids.shape[0] == 1)
                ):
                    qsl_eff = _resolve_forward_context_query_start_loc()
                omega_eff = self.cd_omega_buf * self.cd_thinking_buf
                thinking_arg = compute_thinking_token_mask(
                    input_ids,
                    self.loop_cfg.think_start_token_id,
                    self.loop_cfg.think_end_token_id,
                    positions=positions,
                    cu_seqlens=cu_seqlens,
                    query_start_loc=qsl_eff,
                    default_thinking=False,
                    continuation_thinking=False,
                    include_end_token=False,
                )
            else:
                omega_eff = self.cd_omega_buf * self.cd_thinking_buf
                thinking_arg = True
            m_prev, _ = outlier_guarded_loopcd_hidden(
                m_prev,
                m_ref,
                omega=omega_eff,
                rms_match_enabled=self.loop_cfg.loop_cd_rms_match,
                outlier_rms_thresh=self.loop_cfg.loop_cd_outlier_thresh,
                thinking=thinking_arg,
                return_stats=False,
            )

            # 3. Coda (core_end .. num_layers - 1) + final hyper_connection_mixer
            hidden_states = m_prev
            block_output = None
            injection = None
            for lid in range(ce, len(self.layers)):
                hidden_states, block_output, injection = self._call_layer_deferred(
                    self.layers[lid], hidden_states, block_output, injection, positions, None
                )

            if self._uses_deferred_hc and hasattr(self.hyper_connection_mixer, "combine_and_mix"):
                if block_output is not None:
                    multi_hidden, sample_hidden_states, _ = self.hyper_connection_mixer.combine_and_mix(
                        hidden_states, block_output, injection
                    )
                else:
                    multi_hidden, sample_hidden_states, _ = self.hyper_connection_mixer.mix(hidden_states)
                # MTPFIX: capture pre-final-mixer multi-stream hidden
                # [T, hc_count*H] into _mtp_hidden_buffer so the MTP drafter
                # (get_mtp_target_hidden_states) reads real hidden instead of
                # the never-written torch.empty. Mirrors base model.py L605-610.
                if self._mtp_hidden_buffer is not None:
                    num_tokens = multi_hidden.shape[0]
                    self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
                return sample_hidden_states
            return self.hyper_connection_mixer(hidden_states)

    class LoopedQwen4ExpForCausalLM(Qwen4ExpForCausalLMBase):
        hf_to_vllm_mapper = WeightsMapper(
            orig_to_new_prefix={
                "model.language_model.": "model.",
                "model.visual.": None,
                "visual.": None,
                "mtp.": None,
            },
        )

        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            # Initialize nn.Module directly (never super().__init__) so Qwen4ExpModel
            # is instantiated ONCE with zero duplicate prefix registrations or 2x VRAM!
            nn.Module.__init__(self)
            config = vllm_config.model_config.hf_text_config
            self.vllm_config = vllm_config
            self.model_config = vllm_config.model_config
            self.scheduler_config = getattr(vllm_config, "scheduler_config", None)
            self.quant_config = getattr(vllm_config, "quant_config", None)
            self.config = config

            self.model = LoopedQwen4ExpModel(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
            )

            from vllm.model_executor.layers.logits_processor import LogitsProcessor
            from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if getattr(config, "tie_word_embeddings", False):
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)

            self.logits_processor = LogitsProcessor(config.vocab_size)
            self.make_empty_intermediate_tensors = getattr(
                self.model, "make_empty_intermediate_tensors", lambda *a, **kw: {}
            )
            if hasattr(self, "set_moe_parameters"):
                self.set_moe_parameters(self.model.layers)
            if enable_low_latency_gemm is not None:
                enable_low_latency_gemm(self, self.model_config.dtype)
            if request_hc_warmup is not None and self.model_config.dtype == torch.bfloat16:
                request_hc_warmup(
                    vllm_config.compilation_config.cudagraph_capture_sizes or (),
                    self.config.hc_lowrank,
                    self.config.hc_count,
                    self.config.hidden_size * self.config.hc_count,
                )

        def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
            loader_kw: dict[str, Any] = {}
            if ignored_missing_suffixes is not None:
                loader_kw["ignore_unexpected_suffixes"] = ignored_missing_suffixes.copy()
            loader = AutoWeightsLoader(self, **loader_kw)
            loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
            self.model.load_loop_adapters()
            for name, _ in self.named_parameters():
                if name not in loaded and ".base." in name:
                    orig_name = name.replace(".base.", ".")
                    if orig_name in loaded:
                        loaded.add(name)
            return loaded

        def forward(
            self,
            input_ids: torch.Tensor | None,
            positions: torch.Tensor,
            intermediate_tensors: IntermediateTensors | None = None,
            inputs_embeds: torch.Tensor | None = None,
            ple_input_ids: torch.Tensor | None = None,
            thinking_mask: Optional[torch.Tensor] = None,
            cu_seqlens: Optional[torch.Tensor] = None,
            query_start_loc: Optional[torch.Tensor] = None,
            **kwargs: Any,
        ) -> torch.Tensor | IntermediateTensors:
            fwd_kw: dict[str, Any] = dict(kwargs)
            if ple_input_ids is not None:
                fwd_kw["ple_input_ids"] = ple_input_ids
            if thinking_mask is not None:
                fwd_kw["thinking_mask"] = thinking_mask
            if cu_seqlens is not None:
                fwd_kw["cu_seqlens"] = cu_seqlens
            if query_start_loc is not None:
                fwd_kw["query_start_loc"] = query_start_loc
            return self.model(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                **fwd_kw,
            )

        def reload_loop_adapters(self, ckpt_path: str) -> str:
            self.model.load_loop_adapters(ckpt_override=ckpt_path)
            return ckpt_path

        def set_loop_cd_omega(self, omega: float) -> float:
            return self.model.set_loop_cd_omega(omega)

        def set_loop_cd_thinking(self, thinking: bool) -> bool:
            return self.model.set_loop_cd_thinking(thinking)

    class LoopedQwen4ExpForConditionalGeneration(Qwen4ExpForConditionalGenerationBase):
        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
            # Swap vq4's language-model symbol during super().__init__ so the VLM
            # base builds its vision tower + LoopedQwen4ExpForCausalLM ONCE with
            # zero duplicate static_forward_context layer prefixes!
            had_causal = hasattr(vq4, "Qwen4ExpForCausalLM")
            orig_causal = getattr(vq4, "Qwen4ExpForCausalLM", None)
            orig_model = vq4.Qwen4ExpModel
            vq4.Qwen4ExpForCausalLM = LoopedQwen4ExpForCausalLM
            vq4.Qwen4ExpModel = LoopedQwen4ExpModel
            try:
                super().__init__(vllm_config=vllm_config, prefix=prefix)
            finally:
                vq4.Qwen4ExpModel = orig_model
                if had_causal:
                    vq4.Qwen4ExpForCausalLM = orig_causal
                elif hasattr(vq4, "Qwen4ExpForCausalLM"):
                    delattr(vq4, "Qwen4ExpForCausalLM")

            if not isinstance(getattr(self, "language_model", None), LoopedQwen4ExpForCausalLM):
                with self._mark_language_model(vllm_config):
                    self.language_model = LoopedQwen4ExpForCausalLM(
                        vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
                    )
            self.make_empty_intermediate_tensors = (
                self.language_model.make_empty_intermediate_tensors
            )

        def reload_loop_adapters(self, ckpt_path: str) -> str:
            return self.language_model.reload_loop_adapters(ckpt_path)

        def set_loop_cd_omega(self, omega: float) -> float:
            return self.language_model.set_loop_cd_omega(omega)

        def set_loop_cd_thinking(self, thinking: bool) -> bool:
            return self.language_model.set_loop_cd_thinking(thinking)

    return (
        LoopedQwen4ExpModel,
        LoopedQwen4ExpForCausalLM,
        LoopedQwen4ExpForConditionalGeneration,
    )


def __getattr__(name: str):
    if name in (
        "LoopedQwen4ExpModel",
        "LoopedQwen4ExpForCausalLM",
        "LoopedQwen4ExpForConditionalGeneration",
    ):
        m_cls, c_cls, cg_cls = build_qwen4_exp_classes()
        globals()["LoopedQwen4ExpModel"] = m_cls
        globals()["LoopedQwen4ExpForCausalLM"] = c_cls
        globals()["LoopedQwen4ExpForConditionalGeneration"] = cg_cls
        return globals()[name]
    raise AttributeError(name)
