# Strata · Mistral 5 Nano (95B-A7B) `sm_86` CUDA Rewrite (1× to 4× RTX 3090)

Custom Ampere (`sm_86`) CUDA and CPU-offload optimization of `strata-nemochonk` for **Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95B total / 7B active, native MXFP4, ~59 GiB)** running on used **RTX 3090 (24 GB)** cards over **PCIe 3.0 x16** with **zero NVLink**.

- **Zero weight modification or GGUF conversion** — loads official safetensors and Tekken tokenizer directly.
- **Scales cleanly from 1× to 4× RTX 3090 (24 GB to 96 GB VRAM):**
  - **1× RTX 3090 (24 GB + RAM offload):** `21.0 → 99.5 tok/s` (`p2048` MTP, **4.74×**), `94.9–99.0 tok/s` on 512-token code/prose topic switches, and **`103.7–108.5 tok/s`** on warmed real prompts (`~90%+` live VRAM hit rate).
  - **2× RTX 3090 (48 GB + RAM offload):** `43.5 → 157.4 tok/s` (`p2048` MTP, **3.62×**), **`173.5 tok/s`** real, **`182.2 tok/s`** `p512` (`99.5%` VRAM hit rate, 100% resident draft).
  - **3× RTX 3090 (72 GB, 100% VRAM resident):** **`187.6 tok/s`** `p512` MTP, **`5,980 tok/s`** 8K prefill.
  - **4× RTX 3090 (96 GB, TP=4, zero NVLink):** **`346.3 tok/s`** `p512` MTP (**4.3×**), **`299.9 tok/s`** `p2048` MTP, **`318.4 tok/s`** at 8K context, **`5,462 tok/s`** prefill (**6.82×**).
- **Strict quality gates:** `36/36` KL divergence checks `< 0.008` nats vs stock BF16 (max `0.00774`), `4,990/4,990` exact frozen Base==MTP token IDs, `271/271` `sm_86` kernels with zero register spills and zero stack frames.

---

## Benchmark Results (1× to 4× RTX 3090, PCIe 3.0 x16, No NVLink)

Measured on 1–4× NVIDIA GeForce RTX 3090 (24 GB, `sm_86`, PCIe 3.0 x16, P2P enabled, no NVLink), AMD EPYC 7642 (48C, AVX2), 8-channel DDR4, CUDA 12.6, `ctx=8704`.

### Stock vs Final (`p2048`, 128 timed output tokens + real/peak highlights)

| GPUs | Mode | Stock `p2048` (Base / MTP) | Final `p2048` (Base / MTP) | Real / Peak MTP | Prefill (`2K` / `8K`) | VRAM Hit % | Max Mean KL |
|---|---|---:|---:|---:|---:|---:|---:|
| **1× RTX 3090** | Split + RAM offload (`203` slots, live L16, floor `0.65`) | `28.0 / 21.0` | **`80.8 / 99.5 tok/s`** (**4.74×**) | **`95–99`** *(A/B/A 512)* · **`103.7–108.5`** *(warmed)* | `356` *(1,487 staged)* | **`88.8–94.6%`** *(stock 30%)* | `0.0059` |
| **2× RTX 3090** | Split + RAM offload (`442/456` + `512` draft, live L4, floor `0.50`) | `49.5 / 43.5` | **`109.7 / 157.4 tok/s`** (**3.62×**) | **`173.5`** *(real)* · **`182.2`** *(p512 L16)* | `1,969` *(2,661 staged)* | **`99.4–99.7%`** *(stock 78%)* | `0.0066` |
| **3× RTX 3090** | 100% VRAM resident split (`CUDA_SCALE_LAUNCH_QUEUES=4x`) | `63.3 / 81.3` | **`129.0 / 177.8 tok/s`** (**2.19×**) | **`187.6`** *(p512)* | **`4,196`** / **`5,980`** *(8K)* | **`100%`** | `0.0063` |
| **4× RTX 3090** | TP=4 full CUDA Graph (direct P2P butterfly, zero NVLink) | `62.9 / 79.6` | **`214.5 / 299.9 tok/s`** (**3.77×**) | **`346.3`** *(p512)* · **`318.4`** *(8K)* | **`5,462 tok/s`** (**6.82×**) | **`100%`** | `0.0077` |

### Real Multi-Topic Workload on 1× RTX 3090 (`code → prose → code`, 512 tokens each)

| Mode (1× RTX 3090, Adaptive MTP `0.65`, `203` slots) | Cold Short | Warm Short | Code A (512 tok) | Prose B (512 tok) | Return Code A2 (512 tok) |
|---|---:|---:|---:|---:|---:|
| Static calibrated profile | `59.6 tok/s` | `61.4 tok/s` | `78.2 tok/s` | `56.2 tok/s` | `79.1 tok/s` |
| **Live Cache (`D2D warm 64 + async H2D budget 16`)** | **`75.8 tok/s`** | **`103.7 tok/s`** *(108.5 fresh)* | **`94.9 tok/s`** *(90.4% hit)* | **`96.0 tok/s`** *(89.8% hit)* | **`99.0 tok/s`** *(90.4% hit)* |

> **Why Q4 dense was rejected:** We also tested `Q4_H64` low-bit dense weights for extra decode bandwidth, but 2K teacher-forced KL divergence jumped to `0.0224` (nearly 3× above our `0.008` ceiling). It was dropped immediately — every preset shipped here stays strictly under `0.008` KL.

---

## Key Engineering Changes

- **1× / 2× Offload Engine:**
  - **Inline Device-to-Device Prefill Cache Warm (`~936 GB/s`):** promotes hot experts directly from the GPU prefill staging buffer into VRAM slots with zero post-prefill stall.
  - **Async CPU-Lane Admission:** misses compute on a tuned **AVX2 grouped Q8 MXFP4** CPU lane while hot missed experts transfer asynchronously over a dedicated CUDA copy stream with event-fenced spare slots (`--freeze-cache` available for deterministic verification).
  - **Probability-Gated Adaptive MTP (`--mtp-floor`)** + **Early CPU Dispatch (`--split-early-cpu`)** + unified route packets and tight VRAM budgets (`203` slots on 1×; `442/456` trunk + `512/512` resident draft on 2×).
- **3× / 4× Resident & TP=4 Engine:**
  - **Custom `sm_86` kernels (zero spills):** `Q6_B32` & sub-warp small-K `Q8` dense GEMV/GEMM, coalesced native `MXFP4` decode/prefill, WY32 Gated Delta Product (`GDP`), split fast `MQA`, and stable parallel `DSA` top-K selection.
  - **Zero-NVLink PCIe 3.0 TP=4:** probed direct P2P vector butterfly all-reduce + pairwise reduce-scatter / all-gather prefill + fused wide residual reads + single full-step **CUDA Graph** capture per GPU covering both Base decode and 4-row MTP-3 verification.

---

## Quick Start

Full build, profiling, launch presets, and validation commands for `1×`, `2×`, `3×`, and `4×` RTX 3090 are documented in **[engine/src/nemochonk/SM86_FINAL.md](engine/src/nemochonk/SM86_FINAL.md)**.

### 1. Build (`sm_86`, CUDA 12.6+)

```bash
cmake -S engine/src/nemochonk -B build/nano-sm86 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DNEMOCHONK_PTXAS_VERBOSE=ON
cmake --build build/nano-sm86 -j16
```

### 2. Launch Presets

Set `WEIGHTS` to the official `mistralai/NemoChonk-Nano-95B-A7B-Preview` checkpoint directory (and `HOT` to a routing profile built with `nc_profile.py` for 1×/2× — see [SM86_FINAL.md](engine/src/nemochonk/SM86_FINAL.md)).

**1× RTX 3090 (24 GB, live cache + adaptive MTP):**
```bash
CUDA_VISIBLE_DEVICES=0 build/nano-sm86/strata-nemochonk \
  --model "$WEIGHTS" --ctx 8704 --dense-quant q6all --stable --tp-wy 1 \
  --placement split --split-fast --cpu-q8 --cpu-threads 24 \
  --chunk 256 --stage-min 128 --stage-batch 4 --vram-reserve-gb 0.50 \
  --tp-mx-q8 0 --route-packet --split-early-cpu \
  --gpus 1 --expert-profile "$HOT" --fixed-slots 203 \
  --mtp 1 --mtp-depth 3 --mtp-floor 0.65 --cache-warm 64 --cache-budget 16 \
  --chat "Compute gcd(84,30). Reply with just the integer." --gen 256
```

**2× RTX 3090 (48 GB, resident draft + live cache):**
```bash
CUDA_VISIBLE_DEVICES=0,1 build/nano-sm86/strata-nemochonk \
  --model "$WEIGHTS" --ctx 8704 --dense-quant q6all --stable --tp-wy 1 \
  --placement split --split-fast --cpu-q8 --cpu-threads 24 \
  --chunk 256 --stage-min 128 --stage-batch 4 --vram-reserve-gb 0.50 \
  --tp-mx-q8 0 --route-packet --split-early-cpu \
  --gpus 2 --expert-profile "$HOT" --fixed-slots 442 --last-slots 456 --draft-slots 512 \
  --mtp 1 --mtp-depth 3 --mtp-floor 0.50 --cache-warm 64 --cache-budget 4 \
  --chat "Compute gcd(84,30). Reply with just the integer." --gen 256
```

**3× RTX 3090 (72 GB, 100% VRAM resident):**
```bash
CUDA_VISIBLE_DEVICES=0,1,2 CUDA_SCALE_LAUNCH_QUEUES=4x build/nano-sm86/strata-nemochonk \
  --model "$WEIGHTS" --ctx 8704 --dense-quant q6all --stable --tp-wy 1 \
  --gpus 3 --placement split --split-fast --chunk 1024 --tp-mx-q8 0 \
  --graphs --split-pipe --cpu-threads 1 --mtp 1 --mtp-depth 3 --freeze-cache \
  --chat "Compute gcd(84,30). Reply with just the integer." --gen 256
```

**4× RTX 3090 (96 GB, TP=4 full CUDA Graph, zero NVLink):**
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 build/nano-sm86/strata-nemochonk \
  --model "$WEIGHTS" --ctx 8704 --dense-quant q6all --stable --tp-wy 1 \
  --gpus 4 --placement tp4 --graphs --chunk 2048 \
  --tp-replicate-shared 1 --tp-local 1 --tp-stripes 16 --tp-rsag 1 \
  --tp-wire fp32 --tp-pp-bf16 1 --tp-mx-q8 1 --tp-pack 1 \
  --tp-parallel 1 --tp-wide 1 --tp-wide-verify 1 --cpu-threads 1 \
  --mtp 1 --mtp-drafts 3 --freeze-cache \
  --chat "Compute gcd(84,30). Reply with just the integer." --gen 256
```

---

## Uncensored Control Vector (`--cvec`)

`strata-nemochonk` supports opt-in runtime NCV1 refusal projection (`--cvec FILE --cvec-scale F --cvec-layers A B`) across **all** modes (`1×`, `2×`, `3×` split and `4×` TP=4 with full CUDA Graph capture) without modifying the 59 GiB model weights on disk.

- **Turnkey Hugging Face pack (untouched weights + 1 MB NCV1 vector):** [alesha-pro/Mistral-5-Nano-95B-A7B-Uncensored-Strata](https://huggingface.co/alesha-pro/Mistral-5-Nano-95B-A7B-Uncensored-Strata)
- Append `--cvec ./mistral-5-nano/mistral5-nano-cvec-uncensored.ncb --cvec-scale 0.7` to any `1×–4×` preset above (`0/64` refusals on `harmful-val`, `0/64` on `harmless-val`, `~4%` decode overhead).

---

## Validation

```bash
CUDA_VISIBLE_DEVICES=0,1 build/nano-sm86/nc_unit_test
CUDA_VISIBLE_DEVICES=0 build/nano-sm86/nc_unit_test --split-refill "$WEIGHTS" "$HOT"
CUDA_VISIBLE_DEVICES=0 build/nano-sm86/nc_unit_test --split-live "$WEIGHTS" "$HOT"
```

---

Upstream Strata base: [Strata](https://github.com/d0rc/Strata) (branched from commit `5434229`).
