"""vLLM general plugin registering Looped Qwen3.8-27B architectures."""
from __future__ import annotations


def register() -> None:
    """Register Looped Qwen3.8-27B (`qwen3_5`) and Looped Qwen3.8-Flash-Next
    (`qwen4_exp`) architectures using lazy string imports so parent processes
    never initialize CUDA early.
    """
    import importlib.util
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "LoopedQwen3_5ForCausalLM",
        "vllm_looped_qwen38.modeling_looped_qwen3_5:LoopedQwen3_5ForCausalLM",
    )
    ModelRegistry.register_model(
        "LoopedQwen3_5ForConditionalGeneration",
        "vllm_looped_qwen38.modeling_looped_qwen3_5:LoopedQwen3_5ForConditionalGeneration",
    )
    import sys
    has_qwen4 = False
    for mod_name in ("vllm.models.qwen4_exp", "vllm.model_executor.models.qwen4_exp"):
        try:
            if mod_name in sys.modules or importlib.util.find_spec(mod_name) is not None:
                has_qwen4 = True
                break
        except (ModuleNotFoundError, ValueError):
            if mod_name in sys.modules:
                has_qwen4 = True
                break
    if has_qwen4:
        ModelRegistry.register_model(
            "LoopedQwen4ExpForCausalLM",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4ExpForCausalLM",
        )
        ModelRegistry.register_model(
            "LoopedQwen4ExpForConditionalGeneration",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4ExpForConditionalGeneration",
        )
        # Register vLLM hybrid-cache & PLE config adapters so LoopedQwen4Exp gets
        # identical Mamba/QSA/PLE setup as stock Qwen4ExpForCausalLM.
        try:
            from vllm.model_executor.models import config as _model_cfg

            cfg_map = getattr(_model_cfg, "MODELS_CONFIG_MAP", None)
            if isinstance(cfg_map, dict):
                if "Qwen4ExpForCausalLM" in cfg_map:
                    cfg_map["LoopedQwen4ExpForCausalLM"] = cfg_map["Qwen4ExpForCausalLM"]
                if "Qwen4ExpForConditionalGeneration" in cfg_map:
                    cfg_map["LoopedQwen4ExpForConditionalGeneration"] = cfg_map[
                        "Qwen4ExpForConditionalGeneration"
                    ]
        except Exception:
            pass
        # Register PLE n-gram layer fields so EngramConfig(cpu_offload=True) offloads
        # the 51.2B N-gram table to pinned host RAM instead of allocating 51 GB in VRAM!
        try:
            from vllm.config import engram as _engram_cfg

            ngram_fields = getattr(_engram_cfg, "_NGRAM_LAYER_FIELDS", None)
            if isinstance(ngram_fields, dict):
                ngram_fields["LoopedQwen4ExpForCausalLM"] = "ple_layer_ids"
                ngram_fields["LoopedQwen4ExpForConditionalGeneration"] = "ple_layer_ids"
        except Exception:
            pass
