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

# Main CUDA engine (sm_86 for RTX 3090; adjust CMAKE_CUDA_ARCHITECTURES for your GPU).
# STRATA_ENABLE_CUDA is OFF by default: without it cmake builds a CPU-only engine and only warns that
# -DCUDAToolkit_ROOT / -DCMAKE_CUDA_COMPILER were unused.
# STRATA_GEOMETRY=q4_lite is this model's shape (2048 hidden, 40 trunk layers, 16:2 heads, 32 GDN value
# heads, 256 experts top-8, ff 512, hyper-connection rank 256).  With the default flash_next geometry the
# engine refuses the model at load ("the kernels are compiled for 48 / 2560"); qwen4_intake.py reports this
# as verdict "case B".
cmake -B build -S engine -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_GEOMETRY=q4_lite \
  -DCUDAToolkit_ROOT=/usr/local/cuda \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
# CUDA 13.4 rejects newer distro compilers (gcc 16 on Arch): add
#   -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15
# Build the `strata` target explicitly: a full build also builds tools/strata-device, which currently fails
# to link (undefined reference to strata::kernels::cpu::expert_layout) and leaves the documented command
# exiting non-zero even though the engine links fine.
cmake --build build --target strata -j

# Optional CPU Vision encoder (0 MiB VRAM); the binary lands at build-vision/bin/strata-vision
cmake -B build-vision -S terminal/tools/vision -DCMAKE_BUILD_TYPE=Release
cmake --build build-vision --target strata-vision -j
```

### 2. Prepare `Qwen4-35B-A3B` Weights

Download `UD-IQ4_XS` (both shards), `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, and `mmproj-F16.gguf` from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), then split the 40-layer trunk and pack the native MTP head:

```bash
# 1. Extract 40-layer trunk GGUF (leaves blk.40 MTP and per_layer_token_embd out)
python3 terminal/tools/qwen4_split_gguf.py \
  --gguf Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --out Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf

# 2. Pack the trunk: index/dense/tokenizer; the experts are read from the GGUF in place
python3 terminal/tools/iq_pack.py \
  --gguf Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf \
  --out UD-IQ4_XS/pack-trunk40 --compat-bf16

# 3. Expert-cache profile for this model's 40 x 256 (10,240 pairs).  Without a traced profile pass
#    --no-base: the shipped data/expert-profile.bin is Flash-Next's 48 x 512.
python3 terminal/tools/make_profile.py \
  --pack UD-IQ4_XS/pack-trunk40 --no-base \
  --out expert-profile-40x256.bin

# 4. Build native Qwen4 MTP runtime pack (Q4_0 experts + 40.5K EN draft vocab)
python3 terminal/tools/qwen4_mtp_rt.py \
  --gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --out MTP/rt-q4_0-dvocab --experts q4_0
# `--mtp-q4 all` needs the draft head's token subset and the tool does not write it:
cp terminal/data/draft_vocab_en.bin MTP/rt-q4_0-dvocab/draft_vocab.bin
```

`make_profile.py` takes the 40 x 256 shape from `--pack` only with [alesha-pro/Strata#11](https://github.com/alesha-pro/Strata/pull/11); before that it carries the shape as a `N_LAYER, N_EXPERT = 48, 512` constant, so either patch that line to `40, 256` or pass `--n-layer 40 --n-expert 256` once the change is in. A profile written with the constant left alone claims 48 layers and the engine refuses it.

### 3. Launch (256K `int8` KV + Native MTP + CPU Vision, 1x RTX 3090)

```bash
CUDA_VISIBLE_DEVICES=0 ./build/strata \
  --pack UD-IQ4_XS/pack-trunk40 \
  --native Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf \
  --ple-gguf Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --ple-io ram --kv int8 --max-context 262144 \
  --expert-profile expert-profile-40x256.bin --expert-cache 10240 \
  --mtp MTP/rt-q4_0-dvocab --mtp-hnorm stream --mtp-q4 all \
  --spec 4 --spec-min-p 0.35 --prefill 512 --vision --serve
```

The engine's `--serve` speaks a line protocol; the OpenAI/Anthropic endpoint is the Python front, which reads the same flags from a JSON config (`exe`, `args`, `tokenizer: <pack>/tokenizer`, `model_name`, `host`, `port`):

```bash
PATH=$PWD/build-vision/bin:$PATH terminal/.venv/bin/python terminal/serve/server.py \
  --engine strata --config strata-qwen4.json --port 8081
```

`--vram-reserve-mib` is not a flag in this engine (0.1.70-era `--help`); the VRAM knob that matters is `--expert-cache`, and 10,240 slots already lands at 23.7 of 24.0 GiB with the 256K `int8` window.

Measured on this Quickstart, 1x RTX 3090 at a 320 W cap, CUDA 13.4.92, driver 615.78.08: 225-249 tok/s decode on prose/code (14-prompt mixed corpus, mean 229.7), 2,413-2,490 tok/s prefill at ~1-1.5k-token prompts, 23,702 MiB VRAM, MTP accepting 52-58% of drafts. Arabic decodes at 150-161 tok/s — draft acceptance drops to ~10-20% on Arabic text, which is worth knowing before reading that as a regression. Detail and the CUDA-13.4-specific corrections are in [Niko1221/Strata#7832](https://github.com/Niko1221/Strata/issues/7832).

---

## Upstream & License

Forked from [Niko1221/Strata](https://github.com/Niko1221/Strata) under the [MIT License](LICENSE).
