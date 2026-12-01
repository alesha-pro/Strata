<div align="center">

<h1>Looped Qwen3.8-Flash-Next — Strata Fork + vLLM Plugin</h1>

<p>
  <strong>First public trained recurrent-depth adapter for frozen <code>Qwen3.8-Flash-Next</code> (<code>125B-A6B</code> MoE + <code>51.2B</code> PLE)</strong><br/>
  <code>268 MB</code> FP32 overlay (<code>70.2M</code> params = <code>0.056%</code> of base) · Zero base-weight edits · Switchable depth <code>T = 1 / 2 / 3</code> at runtime
</p>

<p>
  <a href="https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next"><img src="https://img.shields.io/badge/HuggingFace-Adapter%20%2B%2064k%20Evals-FFD21E?logo=huggingface&logoColor=000" alt="HuggingFace Model"></a>
  <a href="https://huggingface.co/alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF"><img src="https://img.shields.io/badge/HuggingFace-Uncensored%20GSQ--RCO%20Kit-FF6B35?logo=huggingface&logoColor=fff" alt="Uncensored GSQ-RCO Kit"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0ab887" alt="MIT license"></a>
</p>

<p>
  <a href="#quick-start">Quick Start</a> ·
  <a href="#full-64k-paired-benchmark-731-items">64k Benchmarks</a> ·
  <a href="#consumer-gpu-performance-1x--2x-rtx-3090">RTX 3090 Speed</a> ·
  <a href="docs/LOOPED_ADAPTER.md">Strata Loop Docs</a> ·
  <a href="vllm_looped_qwen38/README.md">vLLM Plugin</a>
</p>

</div>

---

This branch (**`feat/looped-qwen4exp`**) is a unified fork of [`Niko1221/Strata`](https://github.com/Niko1221/Strata) containing everything needed to run **Looped `Qwen3.8-Flash-Next`** locally on consumer GPUs and in production on datacenter `vLLM`:

- **Consumer CUDA Engine (`engine/`):** Native `--loop-adapter` support for `Qwen3.8-Flash-Next` with zero base-weight duplication, cuBLAS prefill acceleration, isolated per-pass GDN + QSA state, 8-channel host RAM expert arena, `DFlash2` speculative decoding, and **cyclic multi-GPU `--layer-split`** inside the recurrent core.
- **Zero-Fork Datacenter Plugin (`vllm_looped_qwen38/`):** Drop-in `vllm.general_plugins` package for `vLLM 0.34+` FP8 (`H100` / `H200`) with full continuous batching, prefix caching, and CUDA Graphs.

> Because `ckpt_final.safetensors` is a **pure `268 MB` overlay**, your base weights stay 100% frozen — quantization, abliteration (`--control-vector-scaled`), and recurrent depth all stack cleanly at runtime.

---

## Quick Start

### Option 1: Consumer GPU (`1×` or `2× RTX 3090` + RAM Offload, Strata CUDA)

Build the CUDA `strata` binary from source (Linux / NVIDIA Ampere+ `sm_80`):

```bash
git clone -b feat/looped-qwen4exp https://github.com/alesha-pro/Strata.git
cd Strata/engine
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF
cmake --build build --target strata --parallel
```

Download the `268 MB` Stage 2 RLVR adapter and recommended uncensored consumer pack ([`alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF`](https://huggingface.co/alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF)):

```bash
hf download alesha-pro/Looped-Qwen3.8-Flash-Next \
  ckpt_final.safetensors ckpt_final.json --local-dir ./looped-adapter

hf download alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF \
  IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf \
  Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf \
  --local-dir ./flash-next-ablit
```

Run **Uncensored + Looped (`T=2`, `48 -> 64` effective layers)** on `1× 24 GB` GPU + RAM:

```bash
./build/strata \
  --pack /path/to/packs/iq3_s \
  --native ./flash-next-ablit/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --ple-gguf ./flash-next-ablit/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf \
  --control-vector-scaled ./flash-next-ablit/Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf:1.0 \
  --control-vector-layer-range 4 44 --cvec-mode project --cvec-dir per-layer \
  --expert-profile ../terminal/data/expert-profile.bin \
  --expert-cache auto --prefill auto --max-context 32768 --kv int8 \
  --loop-adapter ./looped-adapter/ckpt_final.safetensors --loop-passes 2 \
  --tokens-file prompt.txt --max-new 512
```

- **2 GPUs (`--gpu 0,2 --layer-split auto`):** Automatically balances the `T`-weighted recurrent core (`K=25` on two equal RTX 3090s with `T=2`) and hops across GPUs cyclically with `98.8%` VRAM expert hit rate (`+23%` decode speed vs 1 GPU).
- **Raw speed on direct non-thinking prompts:** Pass `--loop-passes 1` at runtime for exact stock `T=1` execution.
- Full CLI reference, `DFlash2` speculative setup, and multi-GPU notes: [`docs/LOOPED_ADAPTER.md`](docs/LOOPED_ADAPTER.md).

---

### Option 2: Datacenter `vLLM 0.34+` FP8 (`H100` / `H200`)

Install the zero-fork `vLLM` plugin directly from this repository and serve `Qwen/Qwen3.8-Flash-Next-FP8`:

```bash
pip install "git+https://github.com/alesha-pro/Strata.git@feat/looped-qwen4exp#subdirectory=vllm_looped_qwen38"

VLLM_LOOPED_CKPT=alesha-pro/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors \
VLLM_LOOPED_NUM_PASSES=2 \
VLLM_LOOPED_CD_OMEGA=0.0 \
vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
  --hf-overrides '{"architectures": ["LoopedQwen4ExpForCausalLM"]}' \
  --max-model-len 65536 --port 8000
```

See [`vllm_looped_qwen38/README.md`](vllm_looped_qwen38/README.md) for all environment variables and `LoopedQwen3_5ForCausalLM` (`27B`) support.

---

## Full `64k` Paired Benchmark (`731` items)

Paired evaluation of frozen `Qwen/Qwen3.8-Flash-Next-FP8` (`Stock T=1`) vs. **`Stage 2 RLVR ckpt_final` (`Looped T=2`, `ω=0.0`)** on `vLLM 0.34.0` FP8 (`H200`), `max_tokens = 65,536`, official Qwen3.8 thinking sampling (`temperature=1.0, top_p=0.95, top_k=20`, greedy for EvalPlus Direct). All 731 raw per-item JSONL traces are published in [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/tree/main/eval_flash_full).

| Benchmark (`n`, `64k` cap) | Stock `T=1` | **Looped `T=2` (`Stage 2 RLVR`)** | Score Delta | Token &amp; Wall-Clock Delta |
|---|---:|---:|---:|---:|
| **LiveCodeBench v6** (`175`) | `77.71%` (`136/175`, `26,265` tok, `30` caps, `7,504s`) | **`85.71%`** (`150/175`, `17,479` tok, `11` caps, `7,124s`) | **`+8.00 pp`** (`+18/-4`) | **`-33.5%` tok** (`-5.1%` wall!) |
| **GPQA-Diamond** (`198`) | `91.41%` (`181/198`, `14,062` tok, `6` caps, `4,680s`) | **`91.41%`** (`181/198`, `8,818` tok, `4` caps, `4,495s`) | **`0.00 pp`** (`+5/-5`) | **`-37.3%` tok** (`-3.9%` wall!) |
| **AIME 2025** (`30`) | `96.67%` (`29/30`, `19,059` tok, `1` cap, `1,018s`) | **`93.33%`** (`28/30`, `12,790` tok, `1` cap, `1,122s`) | `-3.34 pp` (`+0/-1`) | **`-32.9%` tok** |
| **HumanEval+ Think** (`164`) | `82.32%` (`135/164`, `648` tok, `0` caps) | **`82.93%`** (`136/164`, `627` tok, `0` caps) | **`+0.61 pp`** (`+5/-4`) | **`-3.2%` tok** |
| **HumanEval+ Direct** (`164`, no-think) | `84.15%` (`138/164`, `252` tok, `0` caps) | `79.88%` (`131/164`, `222` tok, `0` caps) | `-4.27 pp` (`+1/-8`) | `-12.0%` tok |
| **Total (All 5 Suites, `731` items)** | `84.68%` (`619/731`, `37` caps, `13,456s`) | **`85.64%`** (`626/731`, `16` caps, `13,175s`) | **`+0.96 pp`** (`+29/-22`) | **`-34.2%` tok** (`-2.1%` wall!) |

---

## Consumer GPU Performance (`1×` &amp; `2× RTX 3090`)

Measured on `Qwen3.8-Flash-Next` Unsloth `UD-IQ4_XS` (`125B-A6B` MoE + `51.2B` PLE N-gram) with 8-channel host RAM expert arena, `--expert-cache auto`, `--kv int8`, and stock `DFlash2` (`--spec 4 --draft-conf 0.5`), `512` generated tokens (`greedy`):

| Hardware &amp; Mode | Prompt | Prefill | Decode | `DFlash2` Accept | VRAM Hit Rate |
|---|---:|---:|---:|---:|---:|
| **1× RTX 3090 (24 GB)** — Stock `T=1` (48 layers) | `4.4K` tok | `1,743 tok/s` | `132.6 tok/s` | `88.0%` | — |
| **1× RTX 3090 (24 GB)** — **Looped `T=2`** (64 layers) | `4.4K` tok | **`1,205 tok/s`** | **`90.5–92.1 tok/s`** | **`88.5–91.1%`** | — |
| **2× RTX 3090 (`--layer-split auto`, `K=24`)** — Stock `T=1` | `17.3K` tok | `3,390–3,508 tok/s` | `171.5–193.4 tok/s` | `83.7%` | `98.2%` |
| **2× RTX 3090 (Cyclic `--layer-split auto`, `K=25`)** — **Looped `T=2`** | `17.3K` tok | **`2,128–2,149 tok/s`** | **`98–100 tok/s`** (`+23%` vs 1 GPU) | — | **`98.8%`** |
| **2× RTX 3090 (Cyclic `--layer-split 24`, balanced 32/32)** — **Looped `T=2`** | `17.3K` tok | **`2,077–2,149 tok/s`** | **`98–101 tok/s`** (`+23%` vs 1 GPU) | — | — |

---

## Architecture Summary

- **Recurrent Core:** Core layers `[16..31]` execute `T = 2` (or `T = 3+`) passes wrapped by a 4-stream `HCWorkspaceEntry`, per-step `HCCrossPassMixer`, pre-folded per-pass core LoRAs (GDN `qkv/z/a/b/out`, QSA `q/k/v/o`, MoE router `gate`, shared expert `gate/up/down`), and coda LoRAs on layers `[32..39]`.
- **Stage 1A + 1B:** `1,200` steps (`600` @ `2k` + `600` @ `4k`) distilled on `Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed` + `Jackrong/Qwen3.8-Flash-Next-Distill` with KL + stop-guard (`λ_stop = 0.50`) + `DFlash2` alignment (`λ_dflash = 0.02`).
- **Stage 2 RLVR:** `200` steps of on-policy GSPO RLVR over verified `T=2 / T=3` rollouts.

## Repository Map

- [`docs/LOOPED_ADAPTER.md`](docs/LOOPED_ADAPTER.md) — full `--loop-adapter` flags, cyclic multi-GPU `--layer-split` architecture & benchmark notes
- [`vllm_looped_qwen38/`](vllm_looped_qwen38/README.md) — zero-fork `vLLM` plugin for `LoopedQwen4ExpForCausalLM` and `LoopedQwen3_5ForCausalLM`
- [`engine/`](engine/) — Strata C++20/CUDA engine (`0.1.71` base + looped adapter & cyclic split)
- Upstream Strata documentation: [`docs/MODELS.md`](docs/MODELS.md) · [`docs/SOURCE_INSTALL.md`](docs/SOURCE_INSTALL.md) · [`AGENTS.md`](AGENTS.md)

## Credits & License

- **Engine Base:** Built on [`Niko1221/Strata`](https://github.com/Niko1221/Strata) ([MIT](LICENSE)).
- **Recurrent Core Architecture:** Inspired by and adapted from [`@jasontitus`](https://github.com/jasontitus)'s [`loopedqwen`](https://github.com/jasontitus/loopedqwen) (MIT).
- **Compute Sponsor:** **[Vast.ai](https://vast.ai)** for the `$500` H200 compute grant covering Stage 1, Stage 2 RLVR, and full `64k` paired evaluation.
