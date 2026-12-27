> [!IMPORTANT]
> **This fork is archived — active development has moved to [alesha-pro/Tundra](https://github.com/alesha-pro/Tundra).**
>
> All Ampere-first CUDA kernels, multi-GPU routing, speculative decoding, runtime abliteration (`--cvec`), and new releases now live in **[Tundra](https://github.com/alesha-pro/Tundra)**. Please submit any new pull requests or issues there.

<div align="center">

<img src="assets/hero-sm86.png" alt="alesha-pro/Strata - Optimized Independent Fork for RTX 3090 and Consumer GPUs" width="100%">

<br>

[![Independent Fork](https://img.shields.io/badge/fork_of-Niko1221%2FStrata_(Independent)-ff4a1c?style=flat-square&labelColor=0b0c0f)](https://github.com/Niko1221/Strata)
[![GSQ-RCO Pack](https://img.shields.io/badge/HF-Qwen4_GSQ--RCO_Pack-f4f5f7?style=flat-square&labelColor=0b0c0f)](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF)
[![Unsloth Pack](https://img.shields.io/badge/HF-Qwen4_Unsloth_Pack-f4f5f7?style=flat-square&labelColor=0b0c0f)](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-Uncensored-GGUF)
[![Looped Adapter](https://img.shields.io/badge/HF-Looped_Qwen3.8_125B-f4f5f7?style=flat-square&labelColor=0b0c0f)](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)
![Unified Branch](https://img.shields.io/badge/branch-main_(unified_fork)-f4f5f7?style=flat-square&labelColor=0b0c0f)
![CUDA](https://img.shields.io/badge/CUDA-12.8%2B_·_sm__86--120-f4f5f7?style=flat-square&labelColor=0b0c0f)

<h3>Independent, performance-focused fork of <a href="https://github.com/Niko1221/Strata">Niko1221/Strata</a> with custom CUDA kernels, native GSQ-RCO support, 1,000+ tok/s batching, default-on control vectors, and recurrent-depth adapters.</h3>

<p>
  <strong>1,039 tok/s</strong> solo · <strong>256K <code>int8</code> KV</strong> on 1x RTX 3090 · <strong>5,057 tok/s</strong> prefill · <strong>1,072 tok/s</strong> 2x 3090 batching
</p>

<p>
  <a href="#about-this-fork">About This Fork</a> ·
  <a href="#accelerated-models">Accelerated Models</a> ·
  <a href="#why-this-fork-vs-upstream">What's Different</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#branches--upstream-sync">Branches</a>
</p>

</div>

---

## About This Fork

> **Heads up:** This repository is a **standalone, long-lived fork** of [Niko1221/Strata](https://github.com/Niko1221/Strata) maintained by [@alesha-pro](https://github.com/alesha-pro) as a single unified home for all our custom inference optimizations and experiments.
>
> **These changes are not guaranteed to be upstreamed.** Some optimizations here (aggressive Ampere `sm_86` kernel tuning, default-on runtime control vectors, custom GSQ-RCO native kernels, 24-row batch windows, and recurrent-depth loop adapters) are opinionated, hardware-targeted, or experimental. We periodically pull upstream updates from `Niko1221/Strata` via merge commits while keeping our optimizations intact on top.
>
> If you want the official cross-platform desktop app and upstream releases, go to **[Niko1221/Strata](https://github.com/Niko1221/Strata)**. If you want maximum tokens/sec, native GSQ-RCO quants, 256K `int8` KV on 24 GB cards, and turnkey uncensored configs, you are in the right place.

---

## Accelerated Models

All active development lives on **`main`** (single unified repo for our optimizations):

| Model Family | Specific Quants / Variants Accelerated | Target Hardware | Key Result in This Fork | Turnkey Hugging Face Repo |
|---|---|---|---|---|
| **Qwen4-35B-A3B** *(primary focus, `main`)* | **`GSQ-RCO-IQ3_XXS`** (`14.03 GB`, PPL `8.369`) | 1x / 2x RTX 3090 (`sm_86`), RTX 3080/4090/5090 | **265-1,004 tok/s** solo, **full 256K `int8` KV + DFlash 2 + CPU Vision** on 1x 3090, **967-1,026 tok/s** 2x 3090 batch, uncensored by default | **[Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF)** |
| **Qwen4-35B-A3B** *(`main`)* | **`GSQ-RCO-IQ3_S`** (`15.11 GB`, PPL `8.539`) | 1x RTX 3090 (24 GB) | **261-954 tok/s** solo with **full 256K `int8` KV** + DFlash 2 on 1 card | **[Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF)** |
| **Qwen4-35B-A3B** *(`main`)* | **`UD-IQ4_XS`** (`19.00 GB`, PPL `8.552`) & **`UD-Q4_K_XL`** (`23.00 GB`) | 1x / 2x RTX 3090 | **285-1,039 tok/s** solo, **5,057 tok/s** cold prefill (`pp8192`), **581 / 1,072 tok/s** batch (1x / 2x 3090) | **[Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-Uncensored-GGUF)** |
| **Qwen4-35B-A3B** *(`main`)* | **`UD-IQ3_S`** & low-VRAM setups | 8-12 GB `sm_86` (RTX 3060 / 3060 Ti / 3070, 2x 3060) | **40/40 layers** fused/int8 (`IQ4_XS` down fused), `--prefill-head-alias` with DFlash 2 (**+21.7%** cache slots), SM-gated defaults (`sm >= 68`), multi-GPU `--layer-split` DFlash 2 crash fixed | Works with Unsloth `UD-IQ3_S` / `UD-IQ4_XS` & GSQ-RCO |
| **Qwen3.8-Flash-Next (125B-A6B)** *(`feat/looped-qwen4exp`)* | **Looped `T=2/3` Adapter** (`268 MB` FP32 overlay) + **`GSQ-RCO` (`IQ3_S`, `IQ3_XXS`, `IQ2_XS`)** | 1x / 2x RTX 3090 + host RAM, ROCm/HIP | Native `--loop-adapter` + cyclic multi-GPU `--layer-split`, **90.5-92.1 tok/s** on 1x 3090 and **98-101 tok/s** on 2x 3090 with `DFlash2`, GDN value-head reordering & prefill stride fixed | **[Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)** · **[Flash-Next GSQ-RCO Kit](https://huggingface.co/alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF)** |

---

## Why This Fork vs Upstream

What is built into this fork that you will not necessarily find in upstream `Niko1221/Strata`:

- **Ampere `sm_86` Max-Throughput Kernels:** Custom `w2_3090` `q4_lite` GR down/mid/up kernels, interleaved MMVQ + hoisted `Q8_0`, 1-warp `BV=8` GDN recurrence, `prompt_attn_i8v3` for `G <= 8`, and zero-borrow owned-chunk prefill. High-SM defaults are gated on `sm >= 68` (RTX 3080/3090/A6000) so smaller `sm_86` cards (RTX 3060/3070) do not regress.
- **Full Native GSQ-RCO (`IQ2/IQ3` + `IQ4_XS`) Kernel Coverage:** Unlocked native `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, and `IQ4_XS` down projections in both `moe_fused_iq` prefill and `native_expert_i8` / `STRATA_MOE_SH9`, eliminating slow FP16 fallbacks (40/40 layers fast on `UD-IQ3_S` and `GSQ-RCO`).
- **1,000+ tok/s Continuous Batching on Consumer Cards:** Self-commit + grouped GDN `QFUSE` (-30 quantize launches/step at `c=16`), chunked `GdnGroups`, opt-in `STRATA_BATCH_WIN_MAX=24` (550-581 tok/s on 1x 3090, 1,026-1,072 tok/s on 2x 3090), and slot-aware replica routing in `replicas.py`.
- **DFlash 2 + SuffixDrafter v5 + Shadow JSON/Diff Drafter:** 0-ULP empty attention-chunk elimination, `--q4_0-selector` drafter pack (`213 MiB`, saves `174 MiB` VRAM), `--prefill-head-alias` support with DFlash 2, multi-GPU `--layer-split` deferred-draft fix, and lazy JSON/diff shadow drafting (**981 tok/s** on JSON `write_file`, **1,004-1,039 tok/s** on code edits).
- **Default-On Runtime Control Vectors (Zero Weight Edits):** Pass `--control-vector-scaled` once and `req_cvec = 1` is active automatically on every standard OpenAI / Anthropic request (Claude Code, OpenCode, Cursor, Cline, OpenWebUI, SillyTavern) without custom fields. Pass `"experimental_speed_projection": false` per request to temporarily revert to stock behavior.
- **Strict FP32 GDN State (Zero Silent Quality Loss):** We tested FP16/BF16 GDN recurrent state and rejected it (`PPL 8.552 -> 8.710/8.797`). All speedups in this fork keep FP32 GDN state intact.
- **Windows MSVC Ready:** Includes MSVC `far` macro and `/STACK:33554432` fixes so `strata.exe` builds and runs DFlash 2 on Windows without stack overflows.

---

## Quick Start

One branch (`main`), one binary (`build/strata`) handles **both** 1x 3090 solo + DFlash 2 and 1x / 2x 3090 continuous batching. Requires CUDA 12.8+, CMake 3.24+, Ninja, and Python 3.10+ (`numpy`, `regex`).

### 1. Clone & build `strata` + `strata-vision`

```bash
git clone https://github.com/alesha-pro/Strata.git && cd Strata

# Main CUDA engine for Qwen4-35B-A3B
# Set CMAKE_CUDA_ARCHITECTURES: 86 = RTX 3060-3090, 89 = RTX 4090, 120 = RTX 5090
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_WINDOW_MAX_T=64
cmake --build build --target strata -j

# Vision encoder for the card (~2 min; the pack's config sets "vision": {"gpu": true})
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-vision --target strata-vision -j
```

The pack's config asks for the reader on the card (`"vision": {"gpu": true, ...}`), and `-DSTRATA_VISION_CUDA=ON` is
the flag `setup.py` (`--vision gpu`) and `tools/packaging/build_cuda_linux.sh` already build it with. Without the flag
the program has no GPU vision backend: the server logs `the GPU picture reader did not start (... this build has no
GPU backend for the own tower)` and reads every picture on the processor. Measured on 1x RTX 3090 + E5-2673 v4, a
1280x714 frame at ~1,045 image tokens: **0.9 s on the card against 7-8 s on the processor**; the reader holds 1,519 MiB
of VRAM while it runs (it stops again after 120 s without a picture), so the expert cache has that much less. Build
without the flag for a text-only install or a card with no room to spare - [docs/QWEN4_35B.md](docs/QWEN4_35B.md)
covers the CPU reader.

*(Building for 125B `Qwen3.8-Flash-Next` + `--loop-adapter`? Check out branch `feat/looped-qwen4exp` and omit `-DSTRATA_GEOMETRY=q4_lite`.)*

### 2. Download the turnkey GSQ-RCO pack (`14.03 GB`, PPL `8.369`, vision + uncensored)

```bash
hf download alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF \
  Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
  mmproj-F16.gguf \
  qwen4-35b-a3b-cvec-nht.gguf \
  dflash2-q4_0-sel4.pack \
  expert-profile-40x256.bin \
  --local-dir qwen4-gsq

# the run configs ship in the same pack, but hf ignores --include once files are named explicitly
hf download alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF \
 --include "configs/*" --local-dir qwen4-gsq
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

**1x RTX 3090 Solo** *(256K `int8` KV · 10,240/10,240 experts resident · DFlash 2 · CPU Vision 0 MiB VRAM · uncensored by default)*:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
STRATA_NO_ARENA_THP=1 STRATA_GDN_SPLIT=16 STRATA_MOE_SH9=0 \
python3 terminal/serve/server.py \
  --engine strata \
  --config qwen4-gsq/configs/strata-qwen4-gsq-iq3xxs-1x3090-uncensored.json \
  --port 18451
```

**2x RTX 3090 Continuous Batching** *(32 concurrent slots `int8` KV at **967 tok/s**, or 48 slots at **1,026 tok/s**)*:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
STRATA_NO_ARENA_THP=1 \
python3 terminal/serve/server.py \
  --engine strata \
  --config qwen4-gsq/configs/strata-qwen4-gsq-iq3xxs-batch-uncensored.json \
  --replicas 2 --gpu 0,1 --port 18451
```

---

## Benchmarks

<img src="assets/benchmarks-sm86.png" alt="Qwen4-35B-A3B RTX 3090 Throughput" width="100%">

<br>

Measured on **NVIDIA RTX 3090** (stock clocks, no GPU overclock, 10,240/10,240 experts resident, 0% offload, FP32 GDN state, shared `IQ4_NL` n-gram table across all quants):

| Model | GPU Size | 5-Seg PPL ↓ | Solo 1x 3090 *(prose / code / JSON / edit)* | 256K 1x 3090 | Batch 1x 3090 *(c=16 / c=24)* | Batch 2x 3090 *(c=32 / c=48)* |
|---|---:|---:|---|---|---|---|
| **`GSQ-RCO-IQ3_XXS`** ⭐ | **14.03 GB** | **`8.369`** | `265 / 298 / 409 / 1,004` *(JSON-edit `981`)* | **Full `int8`: `264 / 295 / 407 / 952`** | `506 (int8) / 550` | **`967 (int8) / 1,026 tok/s`** |
| `GSQ-RCO-IQ3_S` | 15.11 GB | `8.539` | `260 / 278 / 399 / 954` | Full `int8`: `261 / 278 / 399 / 937` | - | - |
| `UD-IQ4_XS` | 19.00 GB | `8.552` | **`285 / 317 / 393 / 1,039`** | `q4_0`: `241 / 279 / 409 / 937` | **`518 / 581`** | **`970 / 1,072 tok/s`** |
| `UD-Q4_K_XL` *(ref)* | 23.00 GB | `8.538` | 2x 3090 256K `int8`: `243 / 284 / 439 / 519` | needs 2x 3090 | - | - |

- **Cold prefill (1x RTX 3090, `UD-IQ4_XS`):** `pp2048` **4,075 tok/s** (`+63%` vs `0.2.25`), `pp8192` **5,057 tok/s** (`+68%`).
- **Control vector (`qwen4-35b-a3b-cvec-nht.gguf:1.0`, layers `1..39`, `--cvec-mode project`) on `GSQ-RCO-IQ3_XXS`:** `harmful-train` `62/64 -> 0/64 (0.0%)`, JailbreakBench `67/82 -> 1/82 (1.2%)`, `harmless-train` `0/32 (0.0%)`, zero speed loss.

---

## Branches & Upstream Sync

| Branch | Status | Purpose |
|---|---|---|
| **`main`** | **Active (Unified)** | Single main branch for all new optimizations (Qwen4-35B-A3B `sm_86`, GSQ-RCO kernels, DFlash 2, batching, Windows MSVC, community fixes). Periodically merged with `Niko1221/Strata:main`. |
| **`feat/looped-qwen4exp`** | **Maintained (Release)** | Release branch for [Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) (125B-A6B recurrent-depth `--loop-adapter`, cyclic `--layer-split`, vLLM plugin). |
| `qwen4-opt` | Frozen (Legacy) | Legacy `v0.2.25` Qwen4 baseline kept intact for old benchmarks and references. |

---

## Reading `docs/` in this fork

`docs/` follows the upstream product (Niko1221/Strata), so its pages sometimes describe things this fork
does differently. The map:

- **Model names.** `docs/` uses the upstream catalog names (`Qwen3.8-Flash-Next`, `Qwen3.6-35B-A3B`).
  This fork's main line is the **Qwen4-35B-A3B** quants in the tables above.
- **Versions.** `docs/` states the upstream release numbers (app/Terminal 0.2.28, engine 0.1.74); a build
  of this fork reports its own engine version (0.1.75.2 at the time of writing).
- **Entry points.** The installer and `strata launch` flows in `docs/AI_SETUP.md` and
  `docs/TERMINAL_LAUNCH.md` describe the upstream released app. This fork's path is the Quick Start
  above: build `build/strata`, then run `terminal/serve/server.py --engine strata --config <config> --port <port>`.
- Engine mechanics and measurement discipline (`docs/DETAILS.md`, `docs/BENCHMARK_PROTOCOL.md`, the
  paper) carry over; treat the per-hardware numbers there as upstream measurements, not this fork's.

---

## Technical Breakdown

<details>
<summary><strong>Click to expand full kernel & engine engineering list</strong></summary>

<br>

- **Native GSQ-RCO `IQ2/IQ3` & `IQ4_XS` CUDA kernels (`iq_kernels.cu`, `i8_expert.cuh`, `moe_fused_iq.cu`, `moe_sh9_q4.cuh`, `drafting.py`):** unlocked `IQ2_XXS (16)`, `IQ2_XS (17)`, `IQ2_S (22)`, `IQ3_XXS (18)`, `IQ3_S (21)`, and `IQ4_XS (23)` native down kernels in fused prefill, `native_expert_i8`, and `STRATA_MOE_SH9`, plus fixed `q4_lite_draft_mode` so `serve/server.py` keeps DFlash 2 active on GSQ-RCO GGUFs.
- **1,000+ tok/s Continuous Batching (`verify.cpp`, `verify_kernels.cu`, `nv_defaults.cpp`, `replicas.py`):**
  - Self-commit + grouped GDN `QFUSE` (eliminates 30 redundant quantize launches/step at `c=16`).
  - Chunked `GdnGroups` (16-slot chunks) + opt-in `STRATA_BATCH_WIN_MAX=24` unlocking 24-row batch windows per card (**550-581 tok/s** on 1x 3090, **1,026-1,072 tok/s** on 2x 3090).
  - `sm_86` batch defaults (`STRATA_BATCH_SIDE_MIXER=1`, `STRATA_BATCH_QSA_STREAM_OPT=1`, `STRATA_BATCH_SLOT_RUNS=1`) and `sm >= 68` gating for high-SM defaults.
  - Slot-aware replica routing fix in `replicas.py` eliminating `19/13` long-prefix skew (`-> 16/16`).
- **Solo, DFlash 2 & Prefill (`dflash2.cu`, `fused_gr.cu`, `native_mmvq.cu`, `qsa_prompt_attn.cu`, `suffix_drafter.cpp`, `generate.cpp`, `prefill.cpp`):**
  - 0-ULP empty attention-chunk elimination in `dflash2.cu` + `--q4_0-selector` pack (`213 MiB`, `-174 MiB` VRAM).
  - Multi-GPU `--layer-split` DFlash 2 deferred-draft tap gathering fix and `--prefill-head-alias` support with `--draft dflash2`.
  - `SuffixDrafter v5` (6-gram + cursor) combined with lazy JSON/diff shadow drafter (**981 tok/s** on JSON `write_file`, **1,004-1,039 tok/s** on code edits).
  - `w2_3090` `q4_lite` GR down/mid/up kernels, `sm_86` interleaved MMVQ + hoisted `Q8_0`, `BV=8` 1-warp GDN recurrence, `prompt_attn_i8v3` for `G <= 8`, and zero-borrow owned-chunk prefill.
  - Pending residual guard before PLE writes for full control-vector correctness, plus `kGdnQkv` prefill LoRA stride fix (`ssm_conv_channels`).
- **Strict Quality Preservation:** Gated DeltaNet recurrent state remains strictly **FP32** (FP16/BF16 GDN rounding degraded PPL from `8.552` to `8.710`/`8.797` and was rejected).

</details>

---

## Credits

- **Upstream engine:** [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT)
- **Models & drafters:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **Community contributors to this fork:** `@aiordanescu`, `@osnoser1`, `@Umnov91`, `@mikhashev`, `@wzhizhi`, `@wolffahrer`, `@memoriaru`, `@TheLeperMessiah`, `@ambu50`
