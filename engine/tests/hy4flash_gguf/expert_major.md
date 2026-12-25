# Hy4 GGUF: expert-major prefill

This is an opt-in CUDA path. The ATTN tile controls the shape of the dense
operations. The superblock controls how many tokens share one expert upload.
Use an explicit tile, not `PREFILL_CHUNK=auto`.

```sh
cmake -S engine -B build -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_HY4_FLASH=ON \
  -DSTRATA_HY41_SM86_MOE=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
cmake --build build --target strata hy4_flash_expert_major_test -j4
export STRATA_HY4_FLASH_PREFILL_EXPERT_MAJOR=1
export STRATA_HY4_FLASH_PREFILL_CHUNK=2048
export STRATA_HY4_FLASH_PREFILL_SUPERCHUNK=32768
export STRATA_HY4_FLASH_PREFILL_OFFLOAD_MMQ=64
export STRATA_HY4_FLASH_KV=q8_0
```

The switch enables layer-major traversal, mmap registration for expert
weights, two staging banks and a temporary loan from the GPU expert tier.
If registration fails, the log reports a fallback to pinned host buffers.
The slot budget selects two banks of 32 experts (default) or 64 (budget >=128).
The copy stream waits for the last reader before reusing a bank. A hot expert
is read directly from its physical slot. Only one histogram per layer goes to
the host; the device groups the original token/rank pairs by counting sort.
The MMQ route stores one Q8_1 row per token. The sm86 route stores one FP16
row and uses the same 64-column MMA as the ordinary native prompt path.
Compare against the same build and KV precision, not against another quant.

The superblock is capped at 65536. Attention and the shared expert run in
tiles. Gate/up scratch is capped at 32768 routed rows. To preserve the sum
order, the full per-pick FP32 outputs stay live until all batches finish.
For B tokens, hidden 3072, HC 4 and latent 1536, those outputs require
`B * 16 * 1536 * 4` bytes and the residual requires `B * 3072 * 4 * 4` bytes.
Account separately for shared outputs, scratch, model weights and KV. If
the loan does not fit, lower the superblock (e.g. 16384), then the tile.
`STRATA_HY4_FLASH_PREFILL_BORROW=0` allocates the workspace outside the
expert tier instead. Exclusive placement does not lend expert slots.

The last logit request returns the loan. Original permanent slots are restored
first, then empty slots are filled in descending prompt-count order. This
refill is a separate transfer, reported in `HY4_FLASH_PREFILL_LOAN`. Disable
admission with `STRATA_HY4_FLASH_PREFILL_ADMIT=0` for a frozen comparison.
One eager decode rebuilds scratch before graph capture. Use
`STRATA_HY4_FLASH_PREFILL_VERIFY_RESTORE=1` to compare restored bytes; it
adds device-to-host copies and must be off for timings.

Look for `HY4_FLASH_EXPERT_MAJOR` with active and cold counts, weight bytes,
arena bytes, tile and bank size. A single tile, all-row hidden export, or
a short tail requiring different arithmetic uses the prior implementation.
Unsupported kernels fail explicitly. This path is not expert parallelism.

## Bitwise regression

The test writes raw FP32 rows in one process and compares them in another.
Row zero is the final prompt logit. Later rows use forced input IDs, not
samples. Each line of output identifies synthetic versus model input.
Use an empty scratch directory; 2048 rows of 120832 logits take 944 MiB.

```sh
t=build/hy4_flash_expert_major_test
export STRATA_HY4_FLASH_PREFILL_CHUNK=256 STRATA_HY4_FLASH_PREFILL_SUPERCHUNK=1024
export STRATA_HY4_FLASH_PREFILL_PIPELINE=1 STRATA_HY4_FLASH_PREFILL_RESIDENT_MMQ=1
export STRATA_HY4_FLASH_PREFILL_DIRECT_DMA=1 STRATA_HY4_FLASH_PIN_EXPERT_MMAP=1
"$t" --make-fixture "$scratch/mixed.gguf"
STRATA_HY4_FLASH_PREFILL_EXPERT_MAJOR=0 "$t" "$scratch/mixed.gguf" fixture - 2048 2048 160 write "$scratch/ref.bin"
STRATA_HY4_FLASH_PREFILL_EXPERT_MAJOR=1 STRATA_HY4_FLASH_PREFILL_VERIFY_RESTORE=1 \
  "$t" "$scratch/mixed.gguf" fixture - 2048 2048 160 check "$scratch/ref.bin"
```

For the native path use `--make-native FILE SAMPLES_DIR` with the `16-16.bin`
and `11-12.bin` triplets from the sm86 sample tool. Use mode `native`, tile
2048, superblock 8192, prefix 8192 and expert budget 2250 MiB. This fixture
rotates the rows of one expert per layer. It tests actual matrix dimensions
but has only two sliding layers, hidden 512, no DSA and no Engram reads.
Neither fixture measures model throughput or quality.

For a model, replace `fixture` with its pack directory and `-` with a fixed
file of comma- or whitespace-separated token IDs. Provide at least
`prefix + positions - 1` IDs. Keep the model, placement, tile, input IDs and
all other switches identical. Time fresh prefill separately from parity.
