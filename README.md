# Strata (`qwen4-opt`) - Qwen4-35B-A3B at 319.6 tok/s on a Single RTX 3090

Optimized fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.25` + PR `#7774`) tuned for **Qwen4-35B-A3B** on a **single 24 GB NVIDIA RTX 3090** (`sm_86`, 300W, CUDA 12.8).

- **100% MoE experts resident in VRAM** (10,240 / 10,240 experts, zero RAM offload)
- **262,144-token (256K) context** (`int8` KV cache) + **native Qwen4 MTP** + **CPU `strata-vision`** (`mmproj-F16.gguf`, 0 MiB VRAM) all loaded simultaneously inside **23,954 / 24,576 MiB** VRAM
- **288.8 tok/s** decode on prose and **319.6 tok/s** decode on code (`UD-IQ4_XS`)
- **2,496.9 tok/s** (`pp2048`) and **3,006.4 tok/s** (`pp8192`, **+52.4%** over `1,638.4 tok/s` baseline)

---

## Benchmarks (1x RTX 3090, 24 GB VRAM, 300W, CUDA 12.8)

All runs below keep 100% of MoE experts in VRAM (0 RAM expert offload), the 20B n-gram table (`per_layer_token_embd`) in system RAM (`--ple-io ram`), and `mmproj-F16.gguf` (858 MiB) on CPU via `strata-vision` (`0 MiB` VRAM).

| Quant (`unsloth/Qwen4-35B-A3B-GGUF`) | Max Context & KV | MTP | VRAM Used | Decode (Prose) | Decode (Code) | Prefill `pp2048` / `pp8192` |
| --- | --- | --- | --- | --- | --- | --- |
| **`UD-IQ4_XS`** *(recommended)* | **262,144 (`int8`)** | Yes (`Q4_0` + 40.5K vocab) | **23,954 / 24,576 MiB** | **288.8 tok/s** | **319.6 tok/s** | **2,496.9 / 3,006.4 tok/s** |
| **`UD-IQ4_NL`** | **262,144 (`q4_0`)** | Yes (`Q4_0` + 40.5K vocab) | **23,708 / 24,576 MiB** | **279.6 tok/s** | - | **2,406.9 tok/s** (`pp2048`) |
| `UD-Q4_K_M` | 16,384 (`int8`) | Yes | fits 24 GB | - | - | - |
| `UD-Q4_K_XL` | 8,192 (`q4_0`) | No | fits 24 GB | - | - | - |

Pure `T=1` decode (MTP off) on `UD-IQ4_XS` improved from **165.6 tok/s** (baseline `v0.2.25` + PR `#7774`) to **181.4 tok/s**, while `pp8192` prefill jumped from **1,638.4 tok/s** to **3,006.4 tok/s** (`+52.4%`).

---

## What Changed in `qwen4-opt`

1. **Fused `256x8` router + resident expert planner (`route_and_plan_256x8`)**: Upstream `native_router` fast path only handled `512x10` (Qwen3.8-Flash-Next). `qwen4-opt` fuses Qwen4's `256x8` top-k routing and `resident_plan` into a single CUDA kernel launch (`verify_kernels.cu`, `verify.cpp`, `native_router.cu`).
2. **Ampere (`sm_86`) default tuning & kernel fusion (`nv_defaults.cpp`, `native_bf16.cu`, `iq_kernels.cu`, `i8_expert.cuh`)**: Enabled `STRATA_QFUSE=1`, `STRATA_Q8_INPLACE=1`, `STRATA_SMALL_UNR=3`, `STRATA_Q8_SM60_BPS=6`, plus `lfuse_on(n >= 1)` and `self_commit` paths for single-token and speculative decode, Gated DeltaNet (`gdn_ab_body`), and `native_bf16` GEMV optimizations.
3. **40-block trunk split & native Qwen4 MTP pack (`terminal/tools/qwen4_split_gguf.py`, `terminal/tools/qwen4_mtp_rt.py`)**: Cleanly splits the 40-layer trunk from the in-file `blk.40` MTP block and `per_layer_token_embd`, and packs `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` into a fast `Q4_0` + `40.5K` EN draft-vocab runtime pack.

---

## Quickstart (Build & Run on 1x RTX 3090)

### 1. Build `strata` and CPU `strata-vision`

```bash
git clone https://github.com/alesha-pro/Strata.git
cd Strata

# Main CUDA engine (sm_86 for RTX 3090; adjust CMAKE_CUDA_ARCHITECTURES for your GPU)
cmake -B build -S engine -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCUDAToolkit_ROOT=/usr/local/cuda \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j --target strata
# STRATA_ENABLE_CUDA defaults to OFF (no `strata` target without it), and STRATA_GEOMETRY defaults to
# flash_next; Qwen4-35B-A3B needs the q4_lite kernels.

# Optional CPU Vision encoder (0 MiB VRAM)
cmake -B build-vision -S terminal/tools/vision -DCMAKE_BUILD_TYPE=Release
cmake --build build-vision -j
```

### 2. Prepare `Qwen4-35B-A3B` Weights

Download `UD-IQ4_XS` (both shards), `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, and `mmproj-F16.gguf` from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), then split the 40-layer trunk and pack the native MTP head:

```bash
# 1. Extract 40-layer trunk GGUF (leaves blk.40 MTP and per_layer_token_embd out)
python3 terminal/tools/qwen4_split_gguf.py \
  --gguf Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --out Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf

# 2. Pack the trunk (expert pack + tokenizer) and write a 40x256 expert profile
python3 terminal/tools/iq_pack.py \
  --gguf Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf \
  --out UD-IQ4_XS/pack-trunk40 --compat-bf16
python3 terminal/tools/qwen4_profile.py expert-profile-40x256.bin

# 3. Build native Qwen4 MTP runtime pack (Q4_0 experts + 40.5K EN draft vocab)
python3 terminal/tools/qwen4_mtp_rt.py \
  --gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --out MTP/rt-q4_0-dvocab --experts q4_0
# the English draft vocabulary (40,525 ids; Qwen4 shares Qwen3.8's tokenizer)
cp terminal/data/draft_vocab_en.bin MTP/rt-q4_0-dvocab/draft_vocab.bin
```

### 3. Launch (256K `int8` KV + Native MTP + CPU Vision, 1x RTX 3090)

```bash
CUDA_VISIBLE_DEVICES=0 ./build/strata \
  --pack UD-IQ4_XS/pack-trunk40 \
  --native Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf \
  --ple-gguf Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --ple-io ram --kv int8 --max-context 262144 --vram-reserve-mib 64 \
  --expert-profile expert-profile-40x256.bin --expert-cache 10240 \
  --mtp MTP/rt-q4_0-dvocab --mtp-hnorm stream --mtp-q4 all \
  --spec 4 --spec-min-p 0.35 --prefill 512 --vision --serve
```

---

## Upstream & License

Forked from [Niko1221/Strata](https://github.com/Niko1221/Strata) under the [MIT License](LICENSE).
