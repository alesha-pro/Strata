# Run hy4-flash on a single NVIDIA GPU

[简体中文](README.zh-CN.md) · [Apple Silicon (Metal)](README_MAC-Metal.md)

## Models

Keep both GGUF shards in the same directory. Pass the directory or the first shard as `MODEL`.

| Model | GGUF files | Description |
|---|---|---|
| `Hy4-flash-Q4_K_M_MTP_Q8_0` | `Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf`, `Hy4-flash-Q4_K_M_MTP_Q8_0-00002-of-00002.gguf` | Full expert set with built-in MTP. |
| `Hy4-flash-Q4_K_M_MTP_Q8_0_Prune25` | `Hy4-flash-Q4_K_M_MTP_Q8_0_Prune25-00001-of-00002.gguf`, `Hy4-flash-Q4_K_M_MTP_Q8_0_Prune25-00002-of-00002.gguf` | 25% of the experts pruned, reducing host RAM requirements. |

## Hardware and memory

This guide uses Linux x86_64, CUDA Toolkit 12.8, CMake 3.24+, Ninja, a C++20 compiler and Python 3.10+.

**We recommend a GPU with at least 16 GiB of VRAM.** With the full model, a 64K context limit and Q8_0 KV, the launcher budgets about 12 GiB for resident weights, the KV cache and workspace before allocating the GPU expert pool. On a 16 GiB card, start with `CTX=32768` and try [DFly](#speculative-decoding) for generation (about 5% faster for prose and 27% faster for code than the default with drafting off in the test below).

Use `--plan` on the target card to check the GPU expert pool, especially after changing the context limit or enabling a drafter. The Engram table in the second shard is read on demand. Accessed pages can remain in the OS page cache.

By default, RAM holds a complete copy of the trunk experts (about 83.4 GiB for the full model), and VRAM caches active experts. Allow at least 128 GiB of available host RAM for this configuration. If RAM is tight, use `--resident-experts` to split the experts between VRAM and RAM. For the full model, subtract the GPU expert pool size shown by `--plan` from 83.4 GiB to estimate the expert weights in RAM. Allow additional RAM for swap slots, transfer buffers and other process memory.

## Build

Run these commands from the checkout root. The RTX 4090D uses `CMAKE_CUDA_ARCHITECTURES=89`. For another GPU, use its compute capability or `native`.

```bash
cmake -S engine -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -G Ninja
cmake --build build --target strata --parallel 16

python3 -m venv .venv
.venv/bin/python -m pip install -r terminal/requirements.txt -r terminal/requirements-monitor.txt
```

- The CUDA build uses the GGML sources shipped under `engine/third_party`. Keep `libstrata_kq.so` beside `strata` for K-quant prefill. Offline Python installation requires local wheels.
- `requirements-monitor.txt` installs Textual for the terminal screens. A headless HTTP service can use `requirements.txt` alone and launch with `--no-tui`.
- The CUDA build includes the GGUF vision projector reader. Pillow is in `requirements.txt`. Keep `libstrata_kq.so` beside `build/strata` for quantized prefill.

## Launch and query

The launcher selects the engine from the main model file. A hy4-flash GGUF uses `strata`. A native SQ `.strata` model uses `strata-hy4`. The steps below use GGUF.

With the build above, the launcher finds `build/strata` automatically. Set `MODEL` once in your shell to the model directory or first GGUF shard.

```bash
export MODEL=/path/to/Hy4-flash-Q4_K_M_MTP_Q8_0
./tools/hy4_flash/launch-hy4-flash.sh --plan
./tools/hy4_flash/launch-hy4-flash.sh
```

The first launch prepares `pack/` in the model directory. Set `PACK` to a writable directory if necessary. The launcher plans the expert pool, MTP depth, prefill chunk and CPU expert settings using the model and available hardware. The plan is an estimate; actual memory usage depends on the request.

When the service is ready, query its OpenAI-compatible endpoint from another terminal:

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"hy4-flash","messages":[{"role":"user","content":"What is two plus two?"}],"temperature":0,"reasoning_effort":"none","max_tokens":20}'
```

Add `--no-tui` for headless operation. Stop the default service with `.venv/bin/python terminal/strata.py launch --stop --preset hy4-flash`. If you set `PRESET` or `PORT`, use that preset when stopping or that port when calling the API.

### Speculative decoding

The launcher selects built-in MTP automatically when the model and available VRAM support it. To enable DFly, download the published [hy4-flash DFly Q8_0 drafter](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/blob/main/hy4-flash_dfly_Q8_0.gguf) to a separate directory. Keep `MODEL` set to the main model, as in the launch example above.

```bash
./tools/hy4_flash/launch-hy4-flash.sh --dfly-model /path/to/drafts/hy4-flash_dfly_Q8_0.gguf
```

With a 16 GiB VRAM budget and a 33,024-token context limit, the Q8_0 DFly drafter needed about 1 GiB of the planned budget. The GPU pool for trunk experts was 4.90 GiB with DFly and 4.22 GiB when MTP was enabled with its draft experts in host RAM. With the full model, we measured each workload once using 4,096 input tokens and 512 generated tokens. DFly increased decode speed from 36.8 to 38.7 tok/s for prose and from 37.5 to 47.6 tok/s for code relative to the default with drafting off.

Passing `--dfly-model` selects DFly. The default is three draft tokens per verification window. Add `--draft-tokens 4` to try four or `--plan` to preview the settings.

### Experimental Hy4.1-Flash verification

The [DFly2.1 Q8_0 GGUF](https://huggingface.co/strata-engine/Hy4.1-Flash-Strata) contains the five draft layers from the Hy4.1 checkpoint. Pass it as `--draft-model` to the engine. The target supplies the embedding, output head, hidden state, MLA cache and sparse selections at blocks 25, 29, 33, 37 and 41. The separate NextN arm needs a target with a NextN block. SPARK-4Bit is a full target.

Use these options with the CUDA GGUF engine. Keep the same context, KV format and expert budget across runs.

| Experiment | Engine arguments | Environment |
|---|---|---|
| DFly2.1 chain | `--draft dfly --draft-model "$DRAFT" --draft-max 7` | `STRATA_HY4_FLASH_DFLY_PROPOSAL_GRAPH=1` |
| Adaptive verification | Add `--draft-window confidence` to the chain | `STRATA_HY4_FLASH_DFLY_GATE=p_min=0.50` |
| NextN | `--mtp --draft-tokens 4` | `STRATA_HY4_FLASH_MTP_GRAPH=1 STRATA_HY4_FLASH_MTP_P_MIN=0.50` |
| Indexed lookup alone | `--draft suffix --draft-tokens 7` | `STRATA_HY4_FLASH_SUFFIX=1` |

Set `STRATA_HY4_FLASH_SUFFIX=1` with either neural drafter to try copying from the prompt or accepted output first. A miss uses the neural proposal in the same round. With DFly, a lookup can find up to 32 tokens even when the neural limit is two or three. Each target pass still verifies at most seven drafts plus the anchor. A mismatch, including a different bonus token, discards the unused continuation. Both confidence thresholds are experimental. The DFly threshold applies after calibration. The MTP threshold uses top-token softmax probability. Leave device continuation and device loop off for MTP with either feature.

For a partial expert tier, try `--draft-window confidence` with `STRATA_HY4_FLASH_DFLY_GATE=live=1,p_min=0.25`. The policy divides expected output tokens by estimated round time. It starts with expert residency, then uses recent routing hits and misses, the cost of the current proposal and measured verification time for each width. Compare `--arm k2 --arm k3 --arm k4 --arm k7` against `--arm live3`, `--arm live4` or `--arm live7` in the checker. The live runs enable suffix lookup.

For a local check, build `hy4_flash_dfly21_proposal` with engine tests enabled on Linux. Set `STRATA_DFLY_GGUF` and `STRATA_HY4_FLASH_GGUF` to the draft and first target shard. Optional `STRATA_DFLY_LONG=1` exercises sparse positions up to the 256K limit. The fixture uses synthetic target states and deterministic verification logits. Its timings cover only the proposal.

Compare the token IDs and hexadecimal confidence scores for both KV layouts. Each run also checks eager and graph execution. The tiered run crosses the 4096-row ring boundary, rejects each possible draft position, and checks live and parked prefixes after a rewind.

```bash
for tier in 0 1; do
  STRATA_DFLY_LONG=1 STRATA_DFLY_BENCH=1 STRATA_HY4_FLASH_DSA_TIERED=$tier \
    build/hy4_flash_dfly21_proposal > "proposal-$tier.log" || exit 1
  grep '^draft k=' "proposal-$tier.log" > "draft-$tier.txt" || exit 1
done
diff -u draft-0.txt draft-1.txt
```

For full-target validation, put tokenized dialogs in a JSON list. Each object needs three arrays of token IDs. Use `prompt` for the initial message, `interrupt` for an unrelated request that replaces the active conversation, and `followup` for the next message including turn delimiters and tool results. Include repeated edits and changes to those edits so both turns exercise rejection. This example uses AngelSlim Q3_K and the synchronous host expert reference. Set `TARGET` and `ENGRAM` to the two shards. For Maya, omit `--nextn` and add `--hy41-scales "$SCALES"` to the engine command for the BF16 scale file.

```bash
STRATA_HY4_FLASH_KV=q8_0 STRATA_DF_PDL=0 STRATA_HY41_ENGRAM_SHARD="$ENGRAM" \
python3 tools/hy4_flash/check_dfly21.py --draft "$DRAFT" --nextn \
  --cases dialogs.json --out results --tokens 400 -- \
  build/strata --model "$TARGET" --hy41-direct --hy41-cpu-experts \
  --serve --context 8192 \
  --conversation-cache-mib 1024 --conversation-cache-slots 2
```

The script shuffles the runs with a recorded seed, checks exact greedy IDs on both turns, checks cache restoration and rejects silent fallbacks. It writes `report.json` only after those checks. Decode time excludes the first token from prefill. The acceptance denominator counts proposals sent to verification.

Use `--warmup 32` for a separate request with checkpointing disabled before each run. To compare a subset, pass for example `--arm k7 --arm p0.50 --arm hybrid`. The baseline always runs. The two rankings in `selection.json` identify the best accepted drafts per millisecond and the best net throughput on the tested cases. Run each GPU layout separately with the same cases and verify the winners on held-out dialogs.

For a partial expert tier on one RTX 3090, remove `--hy41-cpu-experts` and supply a fixed `--expert-vram` budget. The SM86 build with `-DSTRATA_HY41_SM86_MOE=ON` can use `STRATA_HY41_HYBRID=1` to handle misses on the CPU for all eight rows. Leave `STRATA_HY4_FLASH_ASYNC_MOE` and `STRATA_HY4_FLASH_WINDOW` off in this mode. To test the asynchronous offload window separately, disable hybrid routing and set both switches to `1` with `STRATA_DF_PDL=0`.

To test the target CUDA graph at K=7, set `STRATA_HY4_FLASH_DFLY_GRAPH=1` and pass `--arm k7 --require-verify-replay 8` to the checker. The eight rows include the anchor. This check requires a capture and a subsequent replay of the target in addition to the proposal graph. It needs repeated windows of the same width. A fully resident peer team can capture the whole pass across cards. Partial peer placement still needs synchronous CPU joins. On one card, set `STRATA_HY4_FLASH_WINDOW_GRAPH=1` with the asynchronous window to allow capture, including with SmartCache.

Use `STRATA_HY4_FLASH_SMART_PROFILE` for SmartCache or `STRATA_HY4_FLASH_EP_PROFILE` for peer placement. Set `STRATA_HY4_FLASH_OFFLOAD_STATS=1` to log the actual hits and misses. The DFly decode counters include rejected rows. Keep the profile training prompts separate from the test dialogs.

## Launch options

| Option | Default | Meaning |
|---|---|---|
| `MODEL` | Required | Main model directory or first GGUF shard. |
| `STRATA_BIN` | Auto-detected | Optional path to the GGUF engine if you built it elsewhere or want to select a specific build. |
| `PACK` | `<model directory>/pack` | Prepared pack directory, created on first launch. |
| `GPU` / `PORT` / `PRESET` | `0` / `8080` / `hy4-flash` | GPU index, HTTP port and saved preset. |
| `CTX` | `196608` | Maximum context in tokens. |
| `EXPERT_VRAM` | Automatic | GPU trunk expert budget in GiB. See `--plan` for the selected context and drafter. |
| `MTP=on/off` or `--mtp on/off` | Automatic | Enable or disable built-in MTP. |
| `DRAFTING` or `--drafting` | `auto` | `auto`, `mtp`, `dfly` or `off`. |
| `DFLY_MODEL` or `--dfly-model PATH` | Unset | External Q8_0 DFly GGUF. |
| `DRAFT_TOKENS=N` or `--draft-tokens N` | MTP automatic, DFly `3` | MTP accepts 1–7, DFly 1–5 and DFly2.1 1–7. When MTP is enabled, the full model typically drafts three and Prune25 drafts one. |
| `KV` | `int8` | Latent KV precision, `int8` (Q8_0) or `fp16`. |
| `CPU_MISS_MAX` | `16` | Maximum cache misses computed on the CPU per layer. Zero disables CPU expert execution. |
| `--resident-experts` | Off | Split expert storage between VRAM and RAM. |
| `--vision on/off` | `off` | Accept `image_url` in chat requests. The main model decodes image requests. Text-only requests can use the selected drafter. |
| `STRATA_HY4_FLASH_VISION_SHARD` | Auto-detected with vision on | Select the mmproj GGUF if it is outside the model directory or there are multiple candidates. With a single `mmproj*.gguf` beside the main model, use `--vision on` alone. |
| `--set KEY=VAL` | Unset | Override a generated environment setting or advanced engine argument. |

### Engine settings

Use `--set KEY=VAL` to override the launcher's settings.

| Setting | Default | Meaning |
|---|---|---|
| `STRATA_HY4_FLASH_CPU_WORKERS` | `32` | CPU expert worker threads. |
| `STRATA_HY4_FLASH_CPU_TIER` | best available | CPU expert row kernels: `scalar`, `avx2` or (default on CPUs with AVX-512 VNNI) the VNNI tier. All tiers give the same bits; this only caps the speed tier, for tests and diagnosis. |
| `STRATA_HY4_FLASH_PREFILL_CHUNK` | Hardware-dependent | Tokens per prefill chunk, for example `512`, `1024`, `2048`, `4096` or `auto`. |
| `STRATA_HY4_FLASH_PREFILL_BORROW` | Selected by the launcher | `1` allows prefill to borrow VRAM from the trunk expert pool. Use `0` to disable it. Split residency (`--resident-experts`) skips borrowing. |
| `STRATA_HY4_FLASH_PREFILL_LAYER_MAJOR` | `1` | Process long prompts layer by layer. Can be disabled under a tight VRAM budget. |
| `STRATA_HY4_FLASH_PREFILL_GROUP_ROWS` | `1024` | Prefill row capacity per expert. For an `exceeds row capacity` error, try `2048`. |
| `STRATA_HY4_FLASH_MTP_HOST_EXPERTS` | Automatic | Place the MTP experts in host RAM under tight VRAM budgets, saving about 3.6 GiB on the full model. |
| `STRATA_HY4_FLASH_ENGRAM_IO` | `mmap` | Read Engram rows through the page cache or request `direct` for direct I/O. |

For supported single-GPU configurations with a full host copy, the launcher considers available VRAM, chunk size and the expert pool budget. With borrowing enabled, it can allocate the allowance for larger prefill chunks to the decode expert pool. When prefill needs workspace, the engine temporarily reduces the number of GPU expert slots. On return to decode it restores pool capacity and refills slots. KV cache, dense weights and the drafter retain their own budgets.

Append `--plan --output json` to your launch command and inspect `plan.hy4_flash_prefill.borrow` and `chunk`. Add `--set STRATA_HY4_FLASH_PREFILL_BORROW=0` to compare the budget with borrowing disabled. In the engine log, `HY4_FLASH_PREFILL_LOAN phase=prefill` and `phase=decode` record the actual loan and return. The `scratch` field is in bytes.
