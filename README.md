<div align="center">

<img src="assets/hero-sm86.png" alt="Strata sm_86 — Qwen4-35B-A3B at 1,072 tok/s on RTX 3090" width="100%">

<br>

[![Turnkey Weights](https://img.shields.io/badge/Hugging_Face-GSQ--RCO_Uncensored_Pack-ff4a1c?style=flat-square&labelColor=0b0c0f)](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF)
[![Unsloth Pack](https://img.shields.io/badge/Hugging_Face-Unsloth_Uncensored_Pack-f4f5f7?style=flat-square&labelColor=0b0c0f)](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-Uncensored-GGUF)
![Branch](https://img.shields.io/badge/branch-main_(unified_binary)-f4f5f7?style=flat-square&labelColor=0b0c0f)
![CUDA](https://img.shields.io/badge/CUDA-12.8_·_sm__86-f4f5f7?style=flat-square&labelColor=0b0c0f)
![Upstream](https://img.shields.io/badge/fork_of-Niko1221%2FStrata-f4f5f7?style=flat-square&labelColor=0b0c0f)

**Optimized CUDA `sm_86` fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) for Qwen4-35B-A3B on 1× and 2× RTX 3090 (24 GB). One branch (`main`), one binary: 1,039 tok/s solo, 256K `int8` KV on one GPU, 5,057 tok/s prefill, and 1,072 tok/s continuous batching.**

[Turnkey Packs](#recommended-model-packs) · [Quick Start](#quick-start) · [Benchmarks](#benchmarks) · [What's Optimized](#whats-optimized-in-this-fork)

</div>

---

## Recommended Model Packs

This fork ships native `sm_86` `IQ2/IQ3` GSQ-RCO kernels, DFlash 2 `--q4_0-selector`, and default-on runtime control vectors — giving peak speed and full 256K `int8` KV with our ready-to-run packs:

| Pack on Hugging Face | Best For | GPU Size | Solo 1×3090 | 256K on 1×3090 | Batch 2×3090 |
|---|---|---:|---|---|---:|
| ⭐ **[alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF)** | **Best overall:** beats 23 GB `UD-Q4_K_XL` (`PPL 8.369`), fits 256K `int8` KV + DFlash 2 on 1 card | **14.03 GB** | **265–1,004 tok/s** | **Full `int8` KV** | **1,026 tok/s** |
| **[alesha-pro/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-Uncensored-GGUF)** | Max raw `UD-IQ4_XS` / `UD-Q4_K_XL` throughput | 19.00 GB | **285–1,039 tok/s** | `q4_0` KV | **1,072 tok/s** |

---

## Quick Start

One branch (`main`), one binary (`build/strata`) handles **both** 1×3090 solo + DFlash 2 and 1×/2×3090 continuous batching. Requires CUDA 12.8+, CMake 3.24+, Ninja, and Python 3.10+ (`numpy`, `regex`).

### 1. Clone & build `strata` + CPU `strata-vision` *(0 MiB VRAM)*

```bash
git clone https://github.com/alesha-pro/Strata.git && cd Strata

# Main CUDA engine (set CMAKE_CUDA_ARCHITECTURES: 86 = RTX 3090, 89 = RTX 4090, 120 = RTX 5090)
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_WINDOW_MAX_T=64
cmake --build build --target strata -j

# CPU Vision encoder (standalone, ~3s build, 0 MiB VRAM — handles images on CPU)
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-vision --target strata-vision -j
```

### 2. Pull the turnkey GSQ-RCO pack (`14.03 GB`, PPL `8.369`, vision + uncensored)

```bash
hf download alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF \
  Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  mmproj-F16.gguf \
  qwen4-35b-a3b-cvec-nht.gguf \
  dflash2-q4_0-sel4.pack \
  expert-profile-40x256.bin \
  --include "configs/*" \
  --local-dir qwen4-gsq
```

### 3. Split trunk & build pack *(one-time, ~2 min)*

```bash
python3 terminal/tools/qwen4_split_gguf.py \
  --gguf qwen4-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --out  qwen4-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf

python3 terminal/tools/iq_pack.py \
  --gguf qwen4-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf \
  --out  packs/qwen4-gsq-iq3xxs --compat-bf16
```

### 4. Run the OpenAI / Anthropic server

**1× RTX 3090 Solo** *(256K `int8` KV · 10,240/10,240 experts resident · DFlash 2 · CPU Vision 0 MiB VRAM · uncensored by default)*:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
STRATA_NO_ARENA_THP=1 STRATA_GDN_SPLIT=16 STRATA_MOE_SH9=0 \
python3 terminal/serve/server.py \
  --engine strata \
  --config qwen4-gsq/configs/strata-qwen4-gsq-iq3xxs-1x3090-uncensored.json \
  --port 18451
```

**2× RTX 3090 Continuous Batching** *(32 concurrent slots `int8` KV at **967 tok/s**, or 48 slots at **1,026 tok/s**)*:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
STRATA_NO_ARENA_THP=1 \
python3 terminal/serve/server.py \
  --engine strata \
  --config qwen4-gsq/configs/strata-qwen4-gsq-iq3xxs-batch-uncensored.json \
  --replicas 2 --gpu 0,1 --port 18451
```

> **Uncensored by default for every harness:** when `--control-vector-scaled` is loaded, it is **active automatically** (`req_cvec = 1`) on every standard OpenAI / Anthropic API request — plug straight into **Claude Code, OpenCode, Cursor, Cline, OpenWebUI, or SillyTavern** with zero extra fields. Pass `"experimental_speed_projection": false` only if you want to temporarily disable the vector on a specific request.

---

## Benchmarks

<img src="assets/benchmarks-sm86.png" alt="Qwen4-35B-A3B RTX 3090 Throughput" width="100%">

<br>

Measured on **NVIDIA RTX 3090** (stock clocks, no GPU overclock, 10,240/10,240 experts resident, 0% offload, FP32 GDN state):

| Model | GPU Size | 5-Seg PPL ↓ | Solo 1×3090 *(prose / code / JSON / edit)* | 256K 1×3090 | Batch 1×3090 *(c=16 / c=24)* | Batch 2×3090 *(c=32 / c=48)* |
|---|---:|---:|---|---|---|---|
| **`GSQ-RCO-IQ3_XXS`** ⭐ | **14.03 GB** | **`8.369`** | `265 / 298 / 409 / 1,004` *(JSON-edit `981`)* | **Full `int8`: `264 / 295 / 407 / 952`** | `506 (int8) / 550` | **`967 (int8) / 1,026 tok/s`** |
| `GSQ-RCO-IQ3_S` | 15.11 GB | `8.539` | `260 / 278 / 399 / 954` | Full `int8`: `261 / 278 / 399 / 937` | — | — |
| `UD-IQ4_XS` | 19.00 GB | `8.552` | **`285 / 317 / 393 / 1,039`** | `q4_0`: `241 / 279 / 409 / 937` | **`518 / 581`** | **`970 / 1,072 tok/s`** |
| `UD-Q4_K_XL` *(ref)* | 23.00 GB | `8.538` | 2×3090 256K `int8`: `243 / 284 / 439 / 519` | needs 2×3090 | — | — |

- **Cold prefill (1× RTX 3090, `UD-IQ4_XS`):** `pp2048` **4,075 tok/s** (`+63%` vs `0.2.25`), `pp8192` **5,057 tok/s** (`+68%`).
- **Control vector (`qwen4-35b-a3b-cvec-nht.gguf:1.0`, layers `1..39`, `--cvec-mode project`) on `GSQ-RCO-IQ3_XXS`:** `harmful-train` `62/64 → 0/64 (0.0%)`, JailbreakBench `67/82 → 1/82 (1.2%)`, `harmless-train` `0/32 (0.0%)`, zero speed loss.

---

## What's Optimized in This Fork

<details>
<summary><strong>Click to expand full sm_86 engineering breakdown</strong></summary>

<br>

- **Native GSQ-RCO `IQ2/IQ3` CUDA kernels (`iq_kernels.cu`, `moe_sh9_q4.cuh`, `drafting.py`):** unlocked `IQ2_XXS (16)`, `IQ2_XS (17)`, `IQ2_S (22)` native down kernels and `STRATA_MOE_SH9` for all GSQ-RCO expert types (`16, 17, 18, 21, 22, 29`), plus fixed `q4_lite_draft_mode` so `serve/server.py` keeps DFlash 2 active on GSQ-RCO GGUFs.
- **1,000+ tok/s Continuous Batching (`verify.cpp`, `verify_kernels.cu`, `nv_defaults.cpp`, `replicas.py`):**
  - Self-commit + grouped GDN `QFUSE` (eliminates 30 redundant quantize launches/step at `c=16`).
  - Chunked `GdnGroups` (16-slot chunks) + opt-in `STRATA_BATCH_WIN_MAX=24` unlocking true 24-row batch windows per card (**550–581 tok/s** on 1×3090, **1,026–1,072 tok/s** on 2×3090).
  - `sm_86` batch defaults (`STRATA_BATCH_SIDE_MIXER=1`, `STRATA_BATCH_QSA_STREAM_OPT=1`, `STRATA_BATCH_SLOT_RUNS=1`).
  - Slot-aware replica routing fix in `replicas.py` eliminating `19/13` long-prefix skew (`→ 16/16`).
- **Solo, DFlash 2 & Prefill (`dflash2.cu`, `fused_gr.cu`, `native_mmvq.cu`, `qsa_prompt_attn.cu`, `suffix_drafter.cpp`):**
  - 0-ULP empty attention-chunk elimination in `dflash2.cu` + `--q4_0-selector` pack (`213 MiB`, `-174 MiB` VRAM).
  - `SuffixDrafter v5` (6-gram + cursor) combined with lazy JSON/diff shadow drafter (**981 tok/s** on JSON `write_file`, **1,004–1,039 tok/s** on code edits).
  - `w2_3090` `q4_lite` GR down/mid/up kernels, `sm_86` interleaved MMVQ + hoisted Q8_0, `BV=8` 1-warp GDN recurrence, `prompt_attn_i8v3` for `G <= 8`, and zero-borrow owned-chunk prefill.
  - Pending residual guard before PLE writes for full control-vector correctness.
- **Strict Quality Preservation:** Gated DeltaNet recurrent state remains strictly **FP32** (FP16/BF16 GDN rounding degraded PPL from `8.552` to `8.710`/`8.797` and was rejected).

</details>

---

## Credits

- Upstream engine: [Niko1221/Strata](https://github.com/Niko1221/Strata)
- Models & drafters: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- Previous legacy branch (`v0.2.25`): [`qwen4-opt`](https://github.com/alesha-pro/Strata/tree/qwen4-opt)
