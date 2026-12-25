# Hy4.1-Flash direct GGUF

This experimental text path runs in the CUDA `strata` binary. It uses the
existing Hy4-Flash graph. Use `--hy41-direct` to read the GGUF and the
Engram token map without making a Strata pack. Leave the flag off for an
existing packed model.

## Build and check the files

Run these commands at the repository root with the CUDA toolkit on PATH.

```sh
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_HY4_FLASH=ON \
    -DSTRATA_BUILD_TESTS=ON -DSTRATA_HY41_SM86_MOE=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --target strata hy4_flash_geometry_test
python3 tools/hy4_flash/test_hy41.py
```

Use the publisher's checksums to verify every file. Set `TRUNK` to the
first shard. For Maya, set `TABLE` to the common
`Engram/Hy4.1-Flash-engram-00002-of-00002.gguf_file` and `SCALES` to
`Engram/Hy4.1-Flash-engram-scales.bf16`. Maya shares the same table
across trunks. The 660,006,416 BF16 values multiply decoded FP8 rows by
global row ID before lookup normalization.

```sh
STRATA_HY41_ENGRAM_SHARD="$TABLE" build/hy4_flash_geometry_test --hy41 "$TRUNK"
python3 tools/hy4_flash/hy41_smoke.py --model "$TRUNK" \
    --engram-shard "$TABLE" --scales "$SCALES"
```

For AngelSlim Q3_K, set `TABLE` to the matching second GGUF. Omit
`--engram-shard` if both numbered shards share a directory.

```sh
unset STRATA_HY41_ENGRAM_SCALES
python3 tools/hy4_flash/hy41_smoke.py --model "$TRUNK" --engram-shard "$TABLE"
```

The smoke test uses the selected GGUF's tokenizer and chat template.
It asks for the capital of France and then the river through that city.
It requires both stop tokens, the expected names and prefix reuse on the
second turn. The two publishers use different special tokens. Use
`--render-only` to check formatting without generation. For logits
comparisons, freeze one set of input IDs.

The default smoke command adds `--hy41-cpu-experts`. It keeps the full
expert set in the host file cache and uses 16 workers for Q8_K activation
dots. Attention, routing and the dense weights still use CUDA. Allow enough
host RAM for the trunk. This baseline requires eager execution. Leave
asynchronous transfer, layer-major prefill and resident expert placement
off. Use `--gpu-experts` only with a build that supports the GGUF's actual
expert types. A filename such as Maya-S-IQ2_S does not identify each
layer's encoding. SPARK-4Bit is an NVFP4 target. Its header alone gives
no evidence of executable NVFP4 kernels.

For a custom server, pass `--model "$TRUNK" --hy41-direct --serve --context
4096 --hy41-cpu-experts` to `build/strata`. Supply the second path via
`STRATA_HY41_ENGRAM_SHARD` and Maya scales via `--hy41-scales` or
`STRATA_HY41_ENGRAM_SCALES`. The command line wins for scales.

## Graph and extension points

The reader checks 42 target blocks, four iHC streams, vocabulary 120,832,
one 13,824-wide dense FFN and 41 latent MoE blocks. Each routes 16 of 512
experts and also uses a shared expert. The hidden and latent widths are
3,072 and 1,536. Sparse MLA runs at blocks 0, 1, 5, 9 through 41 in steps
of four after block 1. The other 30 blocks use a 512-token sliding window.
Each sparse indexer pools four keys and selects up to 2,048 entries.
Engram runs at blocks 1, 11, 21 and 31, with eight bigram and eight trigram
heads each. The RoPE bases are 10,000,000 for sparse blocks and 10,000 for
sliding blocks. The 1,048,576-position metadata limit is separate from
the allocated context. Requesting 262,144 positions needs a suitable KV
layout and memory budget. Neither long context nor recall is implied by
a successful header check.

Include `strata/hy4flash_gguf/hooks.hpp` and attach a borrowed
`strata::hy4_flash::Hooks` to `ForwardOptions::hooks`. Keep it and each
object alive for the whole request. All fields default to null.

- `IExpertPredictor::lookahead` sees normalized hidden rows before top-k.
  `SmartExpertCache::routed` sees the selected IDs and weights in token
  order. Device pointers are borrowed. Enqueue reads on the supplied
  stream before returning. Route observers disable graph paths that would
  bypass callbacks.
- `EngramProvider::gather` fills batch rows synchronously in host memory.
  Preserve duplicate IDs and the source encoding. Return false and set
  the error on failure. The engine decodes and scales the rows.
- `SpecDrafter::propose` returns up to the requested number of token IDs
  given committed history. The target verifies each proposal by sampling
  and matching. Try `--draft suffix --draft-tokens 3` in serve mode.
  External proposals, `--mtp` and `--draft dfly` are mutually exclusive.
  AngelSlim's optional block 42 is NextN. Maya omits it. The five-layer
  DFly2.1 model needs its own compatible implementation and weights.

## Basalt text import

`python3 tools/hy4_flash/import_basalt.py MODEL.basalt` checks the
BASALTMF v2 directory, metadata and experts.layout v6. Add an output
filename to stream the Q6_K text target into a single GGUF. This requires
space for another full text model. The importer checks section digests as
it copies and publishes the output only after the last check. It assumes
gate, up, down expert triples and preserves their quantized bytes. Vision
and drafter sections are excluded. Full-file conversion and numerical
parity require independent validation against the source model.

## CUDA routing and teacher data

For the Ampere expert kernels configure with `-DSTRATA_HY41_SM86_MOE=ON`.
To compare the 96-wide CUDA Engram lookup to the CPU formula, build
`hy41_engram_lookup_test` and run the following on a free GPU.

```sh
python3 tools/hy4_flash/check_engram_scale.py build/hy41_engram_lookup_test
```

The test varies both row magnitude and BF16 scale. It checks the relative
L2 error against a limit of 1e-6 and checks that deliberately applying
scales after normalization fails on the same inputs.

Set `TRUNK`, `TABLE` and `SCALES` for Maya as above. Use a 5,120-ID
whitespace-delimited file, its first 16 IDs in `first16.ids`, and the
matching CPU reference directory in `REF`. For the original sequential
scorer, supply the first 17 IDs and use `--prefix-tokens 1` in place of
`--hy41-all-logits`. The extra ID is the label for the last logit row.

```sh
export STRATA_HY41_ENGRAM_SHARD="$TABLE" STRATA_HY41_ENGRAM_SCALES="$SCALES"
export STRATA_HY4_FLASH_PREFILL_OFFLOAD_MMQ=128
build/strata --model "$TRUNK" --hy41-direct --expert-vram 4 \
  --tokens-file first16.ids --hy41-all-logits --dump-logits batch.f32
python3 tools/hy4_flash/check_teacher.py --reference "$REF" \
  --ids engine-5120.ids --logits batch.f32
```

Check the exit code before exporting training data. The comparison uses
all 120,832 logits for every position, computes KL from the CPU
distribution to the GPU distribution and requires mean KL below 1e-4.
It also prints maximum KL and both sets of top-1 IDs.

Maya-S has a separate precision check for the FP32 CPU oracle. Add
`--hy41-teacher-fp32` to **both** the batched logits and trace commands
and use `STRATA_HY4_FLASH_PREFILL_LAYER_MAJOR=1` in place of expert-major
packing. This path uses FP32 KV, dequantized dense SGEMM and native
IQ2_XXS and IQ3_XXS projections without Q8 or FP16 activation rounding.
It requires the SM86 MoE build. The optional `--hy41-states states.f32`
with `--hy41-all-logits` stores up to 16 tokens as [42,T,4,3072]. Pass
`--states states.f32` to the checker with the corresponding 16-token
oracle to report relative L2 per block. Report FP32 and fast-mode
results separately. Only export a trace from a mode that passed the check.
The FP32 teacher is unavailable for serving or speculative verification.

```sh
STRATA_HY4_FLASH_PREFILL_EXPERT_MAJOR=1 STRATA_HY4_FLASH_PREFILL_CHUNK=1024 \
  STRATA_HY4_FLASH_PREFILL_SUPERCHUNK=5120 STRATA_HY41_TRACE_DIR="$TRACE" \
  build/strata --model "$TRUNK" --hy41-direct --expert-vram 4 \
    --tokens-file engine-5120.ids --prefix-tokens 4096
python3 tools/hy4_flash/check_teacher.py --trace "$TRACE" --ids engine-5120.ids
```

`--dump-router-trace DIR` also sets the destination. Choose a new or empty
directory. The phase boundary defaults to position 4,096. Both phases use
causal teacher forcing. The engine skips the output head. The tap converts
the normalized pre-router input to FP16 before copying it to the host and
captures the actual top-16 selections. `trace.json` is published last.

- `router_trace.jsonl` has one row per position and MoE block, with fields
  `pos`, `token_id`, `phase`, `block_id` (1 to 41) and `true_top16`.
- `hidden.f16` is little-endian **token-major** `[N, 41, 3072]`. The CPU
  exporter uses **block-major** `[41, N, 3072]`. Transpose axes 0 and 1
  when comparing them. Add `--trace-reference "$CPU_TRACE"` to the trace
  checker to compare the two layouts, first differing selection, exact
  top-16 sets, rank order, and hidden-state errors by context range.
  Keep route labels and hidden inputs from the same run.

## Two-turn DFly2.1 check

Use the same target setup for both runs. Add `--dfly "$DRAFT"` to the
second command for the Q8_0 proposal graph with a fixed maximum of 7.
Compare the recorded output IDs on both turns before interpreting the
additional code prompt's acceptance and decode rate.

```sh
export STRATA_HY4_FLASH_WINDOW=1 STRATA_HY4_FLASH_ASYNC_MOE=1 STRATA_DF_PDL=0
python3 tools/hy4_flash/hy41_smoke.py --model "$TRUNK" --engram-shard "$TABLE" \
    --scales "$SCALES" --gpu-experts --expert-vram 4 --measure
```

The engine includes the first sampled token in prompt time. The script
counts the remaining output IDs over the reported decode time. This is a
short diagnostic with one code prompt, separate from a throughput suite.

### Verifier graphs and live cache

To compare eager and graph execution, run the same DFly command twice with
`STRATA_HY4_FLASH_DFLY_GRAPH=0` and then `=1`. Keep the GPU, weights,
prompt IDs, worker count and cache profile fixed. Use `--draft-max 7` for
one anchor plus up to seven proposals. `HY4_FLASH_DFLY_WIDTH` separates
the first eager pass, the first launch including capture, and later
replays for each width. A partially resident peer team replays attention
per layer and services expert misses outside those graphs. Look for
`HY4_FLASH_EP_ATTN_GRAPH` on that path.

For one GPU, enable `STRATA_HY4_FLASH_SMART_CACHE=1` and
`STRATA_HY4_FLASH_WINDOW_GRAPH=1`, or choose `STRATA_HY41_HYBRID=1`
with the native sm86 build. The Smart cache reports the actual arena in
`HY4_FLASH_SMART_BUDGET`. With `STRATA_HY4_EXPERTNET_PATH` set, the
predictor breaks ties among equally frequent routed misses. Only the
Smart worker submits those transfers. `HY4_FLASH_SMART_HINTS` counts
layers with a prediction and moves matching one, including matches that
would also have happened without the predictor.

The line protocol accepts `dfly_max=1` through the startup maximum
and `dfly_window=fixed` or `dfly_window=confidence` on each `GEN`.
For live cost estimates use the confidence window and set
`STRATA_HY4_FLASH_DFLY_GATE=live=1,p_min=0.25`. Successive requests
can reuse hot experts even with `cache_prompt=0`. Restart the process
for independent cold measurements.
