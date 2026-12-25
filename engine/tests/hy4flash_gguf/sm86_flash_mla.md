# Hy4.1 streaming attention experiments

All switches default to zero. Enable one at a time to isolate changes.

* `STRATA_HY41_FLASH_MLA=1` uses 32-head single-plane attention above eight tokens on SM86.
* `STRATA_HY41_FLASH_VERIFY=1` enables the same path for one through eight queries.
  The linear API accepts a separate optional device byte per query in the launch helper.
  With the tree API present, the helper reads the ancestor mask from the MLA arguments.
  Logical positions map to physical rows before ring and page translation. Gathered physical
  slot lists must already be filtered and pass a null tree mask.
* `STRATA_HY41_FLASH_BMM=1` uses Q8_0 and Q6_K shared panels for supported head projections
  from two tokens. Mode 2 starts at nine tokens. Mode 3 adds Q4_K to mode 1. Per-query exact verification and the FP32
  teacher retain their own projection paths. New products use FP16 operands with FP32 sums.
  Activation rounding differs from the quantized matvec path.
* `STRATA_HY41_SAMPLED_TOPK=1` enables a conservative sampled threshold before exact selection
  on SM80+ from 12288 pools in the fast indexer. Mode 2 also fuses F16 scoring and selection at T >= 256.
  The selector works on pools. A 262144-token context has at most 65536 complete pools
  of four. Hy4.1 keeps 511 pools plus a forced tail. Invalid survivor counts, overflow
  or unsupported shapes take the original radix pass.

## Working set

The model has 30 SWA layers with 64 heads and 12 sparse layers with 32 heads.
A full FP16 projection cache would cost 2304 x 512 x (256 + 192) x 2 bytes,
576 MiB for V and 432 MiB for K. Raw INT8 would halve both before scales.
The projection kernels instead expand 16 rows into 16 KiB or 6 KiB of block-local
storage. Each panel feeds up to 128 tokens.

Each query has its own selected keys and position. A block covers 32 heads sharing
one query, with a 32-key double buffer and a running FP32 max, denominator and
rescaled output. Common SWA geometry uses a 512-token visible window with a larger
ring. Sparse lists are read directly from GPU KV when resident. A host-tiered cache
still needs the engine's existing staging step. Neither path creates a global
attention probability matrix. A single 256-key FP16 stage at width 576 would take
288 KiB. The streaming implementation does not use a 256-key resident tile.

## Standalone tests

From the repository root, set B to a CUDA 12.8 SM86 build of engine with the
Hy4 Flash and SM86 MoE options enabled. Set OUT to an existing run directory.

```sh
nvcc -O3 -std=c++17 -arch=sm_86 -Iengine/include -Iengine/src/hy4flash_gguf \
  engine/tests/hy4flash_gguf/sm86_flash_mla_test.cu "$B/libstrata_kernels.a" -o "$OUT/mla"
nvcc -O3 -std=c++17 -arch=sm_86 -Iengine/include -Iengine/src/hy4flash_gguf \
  -Xcompiler=-ffunction-sections -Xlinker=--gc-sections \
  engine/tests/hy4flash_gguf/sm86_select_test.cu -o "$OUT/select"
```

Run `mla`, `mla bench`, and `select` under the GPU lease. Run both test binaries
under compute-sanitizer memcheck with a nonzero error exit code. The attention test
compares selected heads and queries after host merge to a double reference.
Latent softmax KL is a synthetic diagnostic only. Model quality requires separate
full-vocabulary logits, two-turn greedy checks and long-context retrieval.
The selector compares every output cell to ordered CPU selection and the original
radix kernel. Fused tests compare every cell with separate scoring and selection.
