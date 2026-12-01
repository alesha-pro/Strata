# `vllm-looped-qwen38` — Zero-Fork CUDA `vLLM` Plugin

Standalone `vllm.general_plugins` package for **Looped Qwen3.8-27B** (`LoopedQwen3_5ForCausalLM` / `LoopedQwen3_5ForConditionalGeneration`) and **Looped Qwen3.8-Flash-Next** (`LoopedQwen4ExpForCausalLM` / `LoopedQwen4ExpForConditionalGeneration`).

- **Zero base-weight duplication:** Extra recurrent passes share pass-0 projections by reference (`0` extra GB of trunk weights; works cleanly with BF16, FP8, and quantized weights, including 512-expert `qwen4_exp` MoE).
- **Direct HuggingFace adapter loading:** Pass any `"org/repo:file.safetensors"` via `VLLM_LOOPED_CKPT` (e.g. `alesha-pro/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors`), a local path, or omit it on `Qwen3.8-27B` to auto-download `v3.1/ckpt_200.safetensors` from [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B).
- **Native V1 Hybrid KV + GatedDeltaNet / QSA Cache + `LoopCD-Hidden`:** Full continuous batching, prefix caching, and CUDA Graphs.

## Install (from this unified Strata repo)

```bash
pip install "git+https://github.com/alesha-pro/Strata.git@feat/looped-qwen4exp#subdirectory=vllm_looped_qwen38"
# or from a local checkout of Strata:
pip install -e ./vllm_looped_qwen38
```

## Quickstart: Looped Qwen3.8-Flash-Next (`125B-A6B`, `vLLM 0.34+` FP8)

```bash
VLLM_LOOPED_CKPT=alesha-pro/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors \
VLLM_LOOPED_NUM_PASSES=2 \
VLLM_LOOPED_CD_OMEGA=0.0 \
vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
  --hf-overrides '{"architectures":["LoopedQwen4ExpForCausalLM"]}' \
  --max-model-len 65536 \
  --port 8000
```

## Quickstart: Looped Qwen3.8-27B (`qwen3_5`)

```bash
# 80 GB+ GPU (H100 / H200 / A100-80GB) — BF16:
vllm serve Qwen/Qwen3.8-27B \
  --hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"]}' \
  --dtype bfloat16 \
  --max-model-len 81920
```

For **48 GB GPUs** (`L40S`, `RTX 6000 Ada`, `A6000`; currently requires single-GPU `tensor_parallel_size == 1`), use the official FP8 base checkpoint:

```bash
vllm serve Qwen/Qwen3.8-27B-FP8 \
  --hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"]}' \
  --max-model-len 65536
```

## Runtime Environment Variables

| Variable | Default | Description |
|---|---|---|
| `VLLM_LOOPED_CKPT` | `v3.1` *(auto-downloaded)* | `"v3.1"`, `"v3"`, `"org/repo:path.safetensors"`, `/local/path/ckpt.safetensors`, or `"none"` (zero-init `T=1` identity) |
| `VLLM_LOOPED_NUM_PASSES` | `3` | Recurrent core passes `T` (`1..8`) |
| `VLLM_LOOPED_CD_OMEGA` | `0.15` *(when `T>=3`)* | `LoopCD-Hidden` extrapolation weight (`0.0` disables) |
| `VLLM_LOOPED_CD_REF` | `prev` | `"prev"` (`m_{T-2}`) or `"first"` (`m_0`) |
| `VLLM_LOOPED_CD_RMS_MATCH` | `1` | Per-token RMS matching to `m_{T-1}` (`1` or `0`) |
| `VLLM_LOOPED_THINKING` | `1` | Engine-wide global batch toggle (`1` or `0`) for `LoopCD-Hidden` (use explicit `thinking_mask` or `VLLM_LOOPED_THINK_START_ID` / `VLLM_LOOPED_THINK_END_ID` for mixed per-token gating) |
| `VLLM_LOOPED_THINK_START_ID` | *(unset)* | Optional `<think>` token ID; restricts `LoopCD-Hidden` to visible `<think>...</think>` spans reset at packed-sequence boundaries (`positions == 0` / `cu_seqlens`) |
| `VLLM_LOOPED_THINK_END_ID` | *(unset)* | Optional `</think>` token ID paired with `VLLM_LOOPED_THINK_START_ID` |
| `VLLM_LOOPED_CD_OUTLIER_THRESH` | `0.0` *(OFF)* | Opt-in FP32 massive-outlier channel preservation threshold (e.g. `8.0`); `torch.compile(fullgraph=True)` safe when fixed per compile |
| `VLLM_LOOPED_RICCATI_RHO_GUARD` | `0.0` *(OFF)* | Opt-in Riccati step contraction bound (`< 0.618034`) for interior passes `p >= 3`; `torch.compile(fullgraph=True)` safe when fixed per compile |
| `VLLM_LOOPED_CLAMP_PASS_IDX` | *(unset)* | Optional integer cap on pass-conditioning slot index (parsed once at config load) |

> **Mixed thinking/non-thinking batches:** `set_loop_cd_thinking(bool)` (and `VLLM_LOOPED_THINKING`) is an engine-wide global batch toggle meant for homogeneous batches or offline eval sweeps. Pass an explicit `thinking_mask` tensor to `ForCausalLM.forward(...)` / `Model.forward(...)` to override `cd_thinking_buf` per token (even when `set_loop_cd_thinking(False)` is active). When `VLLM_LOOPED_THINK_START_ID` + `VLLM_LOOPED_THINK_END_ID` are set, `compute_thinking_token_mask` resets state at packed-batch sequence boundaries (`positions == 0`, backwards position drops, or `cu_seqlens`) and activates `LoopCD-Hidden` only inside visible `<think>...</think>` spans (tagless decode continuations at `positions > 0` stay gated off unless an explicit `thinking_mask` is supplied).
