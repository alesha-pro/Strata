# Hy4.1 streaming attention experiments

All switches default to zero. Enable one at a time to isolate changes.

* `STRATA_HY41_FLASH_MLA=1` uses 32-head single-plane attention above eight tokens on SM86.
  `STRATA_HY41_FLASH_SWA` overrides this switch for sliding-window prefill.
* `STRATA_HY41_FLASH_VERIFY=1` enables the same path for one through eight queries.
  The linear API accepts a separate optional device byte per query in the launch helper.
  With the tree API present, the helper reads the ancestor mask from the MLA arguments.
  Logical positions map to physical rows before ring and page translation. Gathered physical
  slot lists must already be filtered and pass a null tree mask.
* `STRATA_HY41_FLASH_BMM=1` uses Q8_0 and Q6_K shared panels for supported head projections
  from two tokens. Mode 2 starts at nine tokens. Mode 3 adds Q4_K to mode 1. Per-query exact verification and the FP32
  teacher retain their own projection paths. New products use FP16 operands with FP32 sums.
  Mode 4 changes only the prefill value projection. Modes 1 through 4 can change
  activation rounding. Mode 5 keeps the native grouped prefill GEMM and delays
  matvec quantization until a fallback needs it. Verification keeps the native matvec.
* `STRATA_HY41_SAMPLED_TOPK=1` shares FP16 pooled keys across eight query
  rows on SM80+ for T >= 8. The fast indexer uses a parallel prefix scan,
  with a sampled threshold from 12288 pools for more than eight queries.
  Short verification keeps the full radix scan. Mode 2 uses a separate fused
  FP16 scorer and selector at T >= 256.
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
one query. Two groups of eight warps reuse the same 16-key double buffer.
Scores combine four 144-wide FP32 sums in order. Each online update handles
16 keys and maintains a running FP32 maximum, denominator and rescaled output. Common SWA geometry uses a 512-token visible window with a larger
ring. Sparse lists are read directly from GPU KV when resident. A host-tiered cache
still needs the engine's existing staging step. Neither path creates a global
attention probability matrix. A single 256-key FP16 stage at width 576 would take
288 KiB. The streaming implementation does not use a 256-key resident tile.

The FP16 indexer stages two tiles of 32 pooled keys each (16 KiB total) with
`cp.async`. Eight warps read the same keys with `ldmatrix`. Each warp holds
one query and keeps the original eight tensor-core dot-product steps per
head, followed by ReLU, head weighting and the original reduction tree.
The local path reads its live pool count on device for graph replay. Peer
queries use the supplied pool count. Both keep the same output stride.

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

Run `mla`, `mla bench`, `select` and `select bench` under the GPU lease. Run both test binaries
under compute-sanitizer memcheck with a nonzero error exit code. The attention test
compares every partial and softmax state bitwise with the native kernel. It
also checks selected heads and queries after host merge against a double reference.
Latent softmax KL is a synthetic diagnostic only. Model quality requires separate
full-vocabulary logits, two-turn greedy checks and long-context retrieval.
The selector compares every output cell to ordered CPU selection and the original
radix kernel. The FP16 tests compare raw FP32 scores, the extra carry slot and
every selected cell with separate scoring and selection. Bench mode covers
T = 8, 512, 1024 and 2048 at 65536 and 262144 tokens.
