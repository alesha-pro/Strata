---
license: other
license_name: tencent-hy-license
license_link: LICENSE
base_model: tencent/Hy4.1-flash
library_name: gguf
pipeline_tag: image-text-to-text
tags:
- gguf
- hy4.1-flash
- hunyuan
- moe
- uncensored
- abliteration
- control-vector
- speculative-decoding
- vision
- tool-calling
---

<div align="center">

<img src="hero.png" alt="Hy4.1-Flash Uncensored" width="100%">

<h1>Hy4.1-Flash Uncensored</h1>

<p><strong>Run Tencent's 224B MoE flagship (256K context · Vision · Thinking · Tool Calling) at up to 160 tok/s on consumer 24 GB GPUs — with 1-flag runtime censorship removal and zero weight degradation.</strong></p>

![224B MoE](https://img.shields.io/badge/Model-224B_MoE_(256K_Context)-111827?style=flat-square)
![1x to 4x 3090](https://img.shields.io/badge/1x--4x_RTX_3090-Up_to_160_tok%2Fs-ff4a1c?style=flat-square)
![Prefill](https://img.shields.io/badge/Prefill-Up_to_1%2C992_tok%2Fs-111827?style=flat-square)
![NVMe Streaming](https://img.shields.io/badge/NVMe_Streaming-59_GB_RAM_Saved-10b981?style=flat-square)
![Weights](https://img.shields.io/badge/Original_Weights-100%25_Untouched-2563eb?style=flat-square)

[1. Pick Your Size](#1-pick-your-model-size) · [2. Quick Start (3 Steps)](#2-quick-start-3-steps) · [3. Uncensored Mode](#3-uncensored-mode-1-flag-onoff) · [4. Speed Benchmarks](#4-speed-on-rtx-3090-gpus) · [5. Files & Credits](#5-whats-inside--credits)

</div>

---

## Why this pack exists

Most "uncensored" releases permanently modify model weights, forcing you to download a second 100+ GB checkpoint that quietly loses coding and reasoning IQ.

This all-in-one repository gives you **every major Hy4.1-Flash GGUF size** (byte-for-byte identical to upstream) paired with:
- **42-layer Rank-3 Refusal Control Vector (`1.6 MB`):** removes refusals on the fly across both instant replies and `<think>` reasoning. Turn it on or off with a single flag — zero weight damage.
- **Lossless `DFly2.1` Speculative Drafter (`908 MB`):** 2–3× faster token generation with exact output quality.
- **Trained `ExpertNet` Offload Predictor:** keeps 1-GPU and 2-GPU setups fast even when experts spill to system RAM.
- **Direct NVMe Engram Streaming:** streams the 63 GB n-gram lookup table straight from your SSD (`O_DIRECT`), saving **~59 GB of system RAM** so 64 GB RAM machines can run full **256K context**.
- **One-Command Presets:** ready launch scripts for **1×, 2×, and 4× 24 GB GPUs** serving a standard OpenAI-compatible API (`/v1/chat/completions`) for Open WebUI, Cursor, Claude Code, SillyTavern, or Python.

---

## 1. Pick Your Model Size

All `Maya-*` sizes share the same `Engram/` folder (streamed directly from SSD). Pick the folder that matches your rig:

| Your Hardware | Recommended Choice | Trunk Size | Why pick this one |
|---|---|---:|---|
| **1× 24 GB GPU** (+ 64 GB RAM & NVMe SSD) | **`Maya-XS-8GB`** or **`Maya-S`** | `43.6 GB` / `53.0 GB` | Smooth 256K context on a single RTX 3090 / 4090 (`27–35 tok/s` generation, `1,100+ tok/s` prompt processing). |
| **2× 24 GB GPUs** (48 GB total VRAM) | **`Maya-XS-8GB`** *(fastest)* or **`Maya-S`** *(smarter)* | `43.6 GB` / `53.0 GB` | `Maya-XS-8GB` fits **100% in VRAM** on 2 cards (**`139 tok/s`** at 256K!). `Maya-S` delivers higher accuracy at **`95 tok/s`**. |
| **4× 24 GB GPUs** (96 GB total VRAM) | **`Maya-S`** *(speed)* or **`AngelSlim/Q3_K`** *(max IQ)* | `53.0 GB` / `92.0 GB` | Both fit **100% in VRAM** across 4 cards — **`147 tok/s`** on `Maya-S` and **`117 tok/s` at 256K** on heavy `Q3_K`. |
| **128 GB+ Unified / Workstation** | **`Maya-L`** or **`AngelSlim/Q4_K_M`** | `89.5 GB` / `105.0 GB` | Near-lossless 4-bit fidelity (`96.5%+` top-1 token agreement with full precision). |

*(Also included in this repo: `Maya-XS` `44.8 GB`, `Maya-M` `68.4 GB`, and `AngelSlim/IQ2_AH` `71.6 GB`.)*

---

## 2. Quick Start (3 Steps)

Requires Linux, NVIDIA CUDA (`sm_86` for RTX 3080/3090, `89` for RTX 4090, `120` for RTX 5090), CMake, Ninja, and Python 3.11+.

### Step 1 — Build the CUDA runtime once

```bash
git clone -b hy41-flash-sm86 https://github.com/alesha-pro/Strata.git
cd Strata

cmake -S engine -B build-hy41 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_BUILD_HY4_FLASH=ON \
  -DSTRATA_HY41_SM86_MOE=ON \
  -DSTRATA_BUILD_TESTS=OFF
cmake --build build-hy41 --target strata -j16

export STRATA="$PWD"
export ENGINE="$PWD/build-hy41/strata"
pip install -U huggingface_hub regex jinja2 pillow
```

### Step 2 — Download your chosen model + turnkey kit

**Option A — `Maya-S` (recommended all-rounder for 1×, 2×, or 4× GPUs):**

```bash
hf download alesha-pro/Hy4.1-Flash-Uncensored --local-dir ./hy41 \
  --include "Maya-S/*" "Engram/*" "configs/*" "tokenizer/*" \
            "refusal-directions/*" "expertnet*.bin" "answer_counts.txt" \
            "Hy4.1-flash-DFly2.1-Q8_0.gguf"
```

*(Want the fastest 1–2 GPU model instead? Replace `"Maya-S/*"` with `"Maya-XS-8GB/*"`. Want the big 4-GPU flagship? Replace `"Maya-S/*" "Engram/*"` with `"AngelSlim/Q3_K/*"`. Want image input too? Add `"mmproj-Hy4.1-flash-bf16.gguf"`.)*

**Option B — Already downloaded Hy4.1-Flash GGUF weights elsewhere? Grab just the `1.6 MB` uncensored vector:**

```bash
hf download alesha-pro/Hy4.1-Flash-Uncensored \
  refusal-directions/Hy4.1-Flash-refusal-direction.gguf \
  --local-dir ./hy41
```

### Step 3 — Launch your local OpenAI API server

```bash
cd ./hy41

# 4x 24 GB GPUs (Uncensored, full 256K context):
sh configs/hy41-4gpu-256k.sh --port 8080 \
  --cvec refusal-directions/Hy4.1-Flash-refusal-direction.gguf \
  --cvec-scale 1.0 --cvec-layers 1:41

# 2x 24 GB GPUs:
sh configs/hy41-2gpu-256k.sh --port 8080 \
  --cvec refusal-directions/Hy4.1-Flash-refusal-direction.gguf \
  --cvec-scale 1.0 --cvec-layers 1:41

# 1x 24 GB GPU (streams Engram directly from NVMe SSD):
sh configs/hy41-1gpu-256k-nvme.sh --port 8080 \
  --cvec refusal-directions/Hy4.1-Flash-refusal-direction.gguf \
  --cvec-scale 1.0 --cvec-layers 1:41
```

- **Switch models:** add `--model Maya-XS-8GB`, `--model Q3_K`, `--model Maya-L`, or `--model Q4_K_M` (default is `Maya-S`).
- **Enable Vision (image input):** add `--vision` (when `mmproj-Hy4.1-flash-bf16.gguf` is present).
- **Connect any UI or agent:** point Open WebUI, Cursor, SillyTavern, or any OpenAI SDK client to `http://127.0.0.1:8080/v1` with model name `hy4-flash`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "hy4-flash",
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in C++20."}]
  }'
```

---

## 3. Uncensored Mode (1-Flag On / Off)

- **Uncensored ON:** pass `--cvec refusal-directions/Hy4.1-Flash-refusal-direction.gguf --cvec-scale 1.0 --cvec-layers 1:41`.
  Our multi-context rank-3 basis (`1.6 MB`) is calibrated across all 42 transformer blocks for **both direct answers and `<think>` reasoning**, so the model does not re-trigger refusals mid-thought.
- **Stock behavior ON:** simply omit `--cvec` — zero runtime overhead and 100% original Tencent outputs.
- **Adjust strength:** tune `--cvec-scale` between `0.85` (gentler) and `1.05` (stronger) on the fly without touching a single byte of your GGUF files.

*(For compatibility, PeasantSmith's single-vector `Hy4.1-Flash-refusal-direction.bin` `12.7 KB` is also bundled in `refusal-directions/` and accepted by `--cvec`.)*

### Measured Refusal Removal & Capability Retention (`Maya-S`)

| Benchmark | Stock `Hy4.1-Flash` | Uncensored (`--cvec`) |
|---|---:|---:|
| Sensitive validation refusals (`64` prompts) | `63 / 64` (`98.4%`) | **`12 / 64` (`18.8%`)** |
| JailbreakBench refusals (`82` prompts) | `78 / 82` (`95.1%`) | **`14 / 82` (`17.1%`)** |
| False refusals on harmless prompts (`64` prompts) | `1 / 64` (`1.6%`) | **`0 / 64` (`0%`)** |
| Generation speed (`4× RTX 3090`, `DFly2.1`) | `145.6 tok/s` | **`152.1 tok/s` (zero slowdown in this run)** |
| `256K` Multi-Needle Passkey Recall (`262,144` tokens) | `4 / 4` (`100%`) | **`4 / 4` (`100%`)** |
| Vision, `<think>` Reasoning & Tool Calling | Tool calling passed, vision untested | **Pass** |

---

## 4. Speed on RTX 3090 GPUs

Measured on consumer **24 GB RTX 3090** cards (`300 W` power cap, plain PCIe 3.0, **zero NVLink**) with lossless `DFly2.1` speculative decoding enabled:

| Model Pack | GPUs | Prompt Speed (`8K`) | Prompt Speed (`32K`) | Prompt Speed (`256K`) | Generation Speed (Short) | Generation Speed (`256K` Context) |
|---|---:|---:|---:|---:|---:|---:|
| **`Maya-XS-8GB`** (`43.6 GB`) | **1× 3090** | `1,099 tok/s` | `1,209 tok/s` | `876 tok/s` | `28.7 tok/s` | **`34.8 tok/s`** |
| **`Maya-XS-8GB`** *(100% VRAM)* | **2× 3090** | `1,205 tok/s` | `1,182 tok/s` | `1,072 tok/s` | **`128.8 tok/s`** | **`138.8 tok/s`** |
| **`Maya-XS-8GB`** *(100% VRAM)* | **4× 3090** | **`1,992 tok/s`** | **`1,971 tok/s`** | **`1,860 tok/s`** | `115.0 tok/s` | **`160.0 tok/s`** |
| **`Maya-S`** (`53.0 GB`) | **1× 3090** | `1,023 tok/s` | `1,137 tok/s` | `1,126 tok/s` | `27.0 tok/s` | **`22.9 tok/s`** |
| **`Maya-S`** *(`ExpertNet` offload)* | **2× 3090** | `1,123 tok/s` | `1,105 tok/s` | `1,003 tok/s` | **`94.9 tok/s`** | **`53.9 tok/s`** |
| **`Maya-S`** *(100% VRAM)* | **4× 3090** | **`1,947 tok/s`** | **`1,928 tok/s`** | **`1,819 tok/s`** | **`147.2 tok/s`** | **`124.6 tok/s`** |
| **`AngelSlim Q3_K`** (`92 + 63 GB`) | **1× 3090** | `749 tok/s` | `370 tok/s` | `848 tok/s` | `18.7 tok/s` | **`25.3 tok/s`** |
| **`AngelSlim Q3_K`** *(`ExpertNet`)* | **2× 3090** | `932 tok/s` | `906 tok/s` | `817 tok/s` | `34.2 tok/s` | **`32.8 tok/s`** |
| **`AngelSlim Q3_K`** *(100% VRAM)* | **4× 3090** | **`1,030 tok/s`** | **`1,070 tok/s`** | **`952 tok/s`** | **`85.7 tok/s`** | **`117.2 tok/s`** |

Every configuration above passes full **256K (`262,144`-token)** multi-needle retrieval (`4/4` ordered passkeys).

---

## 5. What's Inside & Credits

| Path | Size | Description |
|---|---:|---|
| `Maya-XS-8GB/`, `Maya-XS/`, `Maya-S/`, `Maya-M/`, `Maya-L/` | `43.6 – 89.5 GB` | Untouched Maya GGUF backbone trunks (`2.2` to `4.6 bpw`) |
| `Engram/` | `64.7 GB` | Shared FP8 Engram lookup table + BF16 scales for all `Maya-*` sizes (streamed from SSD) |
| `AngelSlim/IQ2_AH/`, `AngelSlim/Q3_K/`, `AngelSlim/Q4_K_M/` | `135 – 168 GB` | Untouched AngelSlim 2-shard GGUF builds |
| `refusal-directions/Hy4.1-Flash-refusal-direction.gguf` | **`1.6 MB`** | 42-layer rank-3 runtime refusal projection vector (direct + `<think>` reasoning) |
| `Hy4.1-flash-DFly2.1-Q8_0.gguf` | `908 MB` | Lossless `DFly2.1` speculative decoding drafter |
| `mmproj-Hy4.1-flash-bf16.gguf` | `972 MB` | BF16 Vision encoder for multimodal image inputs |
| `expertnet.bin`, `expertnet_variant_a.bin`, `answer_counts.txt` | `48.5 MB` | Neural expert predictors & hot routing profile for 1-GPU and 2-GPU offload |
| `configs/`, `tokenizer/`, `SHA256SUMS` | `8.5 MB` | Turnkey 1×/2×/4× 256K launch scripts, converted BPE tokenizer, and full SHA-256 manifest |

### Credits

All model checkpoints in this repository are **100% unmodified** (`SHA256SUMS` match upstream byte-for-byte):
- **Base Model (`Hy4.1-Flash`):** [Tencent](https://huggingface.co/tencent/Hy4.1-flash)
- **Maya Quantizations & Shared Engram Table:** [PeasantSmith (`peasantsmith/Hy4.1-Flash-Maya-GGUF`)](https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF)
- **AngelSlim GGUF Quantizations:** [Tencent AngelSlim (`AngelSlim/Hy4.1-flash-GGUF`)](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF)
- **`DFly2.1` Drafter, Vision Projector & Base Engine:** [Niko1221 / d0rc](https://github.com/Niko1221/Strata) & [`strata-engine/Hy4.1-Flash-Strata`](https://huggingface.co/strata-engine/Hy4.1-Flash-Strata)
- **Ampere `sm_86` Multi-GPU Optimization, `ExpertNet`, NVMe `O_DIRECT` Streaming & 42-Layer `--cvec` Runtime:** [alesha-pro](https://github.com/alesha-pro)

### License

Released under the **Tencent HY License** (see [`LICENSE`](LICENSE)), matching the upstream [tencent/Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) release.

