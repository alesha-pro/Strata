# Hy4 GGUF: expert-major prefill

In the native sm86 build, set `STRATA_HY4_FLASH_PREFILL_AUTO=1` for
single-card `--hy41-direct` prompts of at least 2048 tokens with
offloaded experts. Keep this opt-in until the real-model gates pass.
The choice is made per fresh prompt after the KV allocation. The original
planner excludes CPU reference, peer, hybrid, exclusive, all-row hidden
export and unsupported quant paths.
An explicit `STRATA_HY4_FLASH_PREFILL_EXPERT_MAJOR=0` disables it; `=1`
forces the manual settings below. `PREFILL_CHUNK=auto` still selects the
older tile planner and is incompatible with forced expert-major.

Two configurations have their own planner in the sm86 build. A local
SmartCache of at least 4 GiB or a partially resident two-rank EP team
selects grouped direct prompts from 256 fresh tokens. This includes the
DFly prompt and the new suffix on a later turn. Set `PREFILL_EXPERT_MAJOR=0`
to retain ordinary staging. Both planners honor the fixed tile and
superblock limits. They leave decode and speculative verification alone.
For last-row SmartCache prompts of at least 16384 rows, the final 256
rows run as a separate group to recover cache slots before generation.
Its two banks each hold up to 16 experts. An all-row logits request
retains the original tile boundaries for parity checks.

On an initialized local SmartCache, grouped tiles of up to 512 rows
share the attention scratch with Engram, absorption, the sparse indexer
and the FFN in stream order. Their outputs remain separate. Where both
banks fit in the unused ordinary overflow slots, the transfer stream
can use those slots. Check `SMART_LOAN phase=prefill` on the last tile.
`scratch=0` means the prompt did not displace any more cache slots.
The allocator retains space for the output head until its first use.

For the mixed tile regression, run a 32768-row last-logit prompt with
2048-row attention tiles, a 65536-row cap and context 263680. Check the
grouped row counts of 32512 and 256. The first group ends with a 1792-row
tile. Its MLA split count can require a larger workspace than a full tile.
Repeat with a 262144-row prompt to cover a change of shape between groups.

A short follow-up with 9 to 255 new rows on an initialized local
SmartCache keeps the ordinary prompt math. Its scratch and staging bank
use free space first, then borrow from the cache if needed. A two-row
rollback needs at most 32 staging slots.
The next forward call releases those resources before building a verify
graph. Exercise this separately from the 256-row test below. A long
prompt with a larger suffix does not cover the short fallback.

For the short rollback test, use a frozen answer profile, context 8192
and a 256 MiB two-entry conversation cache. Compare greedy DFly OFF and
ON for code, turn one, rollback and turn two at 64 tokens each. With
Maya-XS at 15.8 GiB the 205 fresh rows after 152 reused rows can exhaust
the FP32 router workspace. Leave 256 MiB free for ordinary short prompts
or take a cache loan. Treat router initialization failure as an error.

The two-rank path defers the routed FFN until all tiles have supplied
their FP32 inputs, IDs and weights. Each rank stages its cold planes once
per superblock and reuses them across its local GEMM tiles. Set
`STRATA_HY4_FLASH_EP_PREFETCH=1` to overlap the next transfer. The primary
needs room for the attention workspace and deferred rows in addition to
the rank slots. The limits are 16384 rows per superblock and 1024 per
attention tile. Check `HY4_FLASH_EP_MAJOR` for traffic on both ranks.

The attention tile (default 2048) sets the dense operation shapes. The
superblock controls how many tokens share one expert upload. Automatic
planning probes 65536 and 32768, then smaller powers of two if necessary.
It accounts for the actual input length, KV-dependent scratch, grouped
workspace, and both device banks. It uses either free memory after
reserves or a loan against the live or projected expert tier, never
counting the same bytes twice. Check `HY4_FLASH_PREFILL_AUTO` for the
selected sizes, available and required bytes, and loan choice. Manual
superchunk and bank overrides are honored when they fit.

```sh
cmake -S engine -B build -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_HY4_FLASH=ON \
  -DSTRATA_HY41_SM86_MOE=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
cmake --build build --target strata hy4_flash_expert_major_test hy4_flash_router_bounds hy4_flash_smart_cache_test -j4
# On Linux, check that the linked runtime matches the toolkit used for compilation.
ldd build/hy4_flash_smart_cache_test | grep libcudart
build/hy4_flash_smart_cache_test
compute-sanitizer --tool memcheck --error-exitcode 33 build/hy4_flash_router_bounds
# Example of a forced configuration (replace these four exports with STRATA_HY4_FLASH_PREFILL_AUTO=1 for auto).
export STRATA_HY4_FLASH_PREFILL_EXPERT_MAJOR=1
export STRATA_HY4_FLASH_PREFILL_CHUNK=2048
export STRATA_HY4_FLASH_PREFILL_SUPERCHUNK=32768
export STRATA_HY4_FLASH_PREFILL_OFFLOAD_MMQ=64
export STRATA_HY4_FLASH_KV=q8_0
```

Each nonresident batch is gathered from mmap by parallel CPU workers
(AVX2 streaming stores on supported aligned x86 hosts) into two
`cudaMallocHost` buffers sized for a complete bank. A producer thread submits
packed transfers on the nonblocking copy stream. Each host packet waits for its own
previous DMA; each device bank waits for its previous GEMM consumer.
Device slot budgets 64 and 128 select two banks of 32 and 64 respectively.
Use `STRATA_HY4_FLASH_PREFILL_DIRECT_DMA=1` to compare registered mmap;
failed registration retains pinned staging. Set
`STRATA_HY4_FLASH_PREFILL_GATHER_OVERLAP=0` to alternate CPU gather and DMA
when host memory is contended. This still overlaps the producer with GPU
compute. `STRATA_HY4_FLASH_PREFILL_HOST_ASYNC=0` runs submission inline.
The copy stream waits for the last reader before reusing a bank. A hot expert
is read directly from its physical slot. The first tile can identify a
full bank before all rows are ready. Long repeated superblocks can use
the previous histogram to start the next layer's transfer. The final
histogram validates the bank and excludes zero-count keys from compute.
The device groups the original token/rank pairs by counting sort.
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

For a plain tier, each layer gets a share of its pool's free slots. Its
most frequently routed cold experts enter those slots by device copy
before their staging bank is reused. The last logit request returns the
loan. Newly released slots stay free for decode. There is no host warmup
of those slots. On subsequent plain GPU-only direct prompts a larger loan
can evict the keys that occupied the new scratch area. Decode reloads
them on demand. Keys outside that area retain their physical slot.
For a forced expert-major turn shorter than one tile, the layer-major
fallback also admits from device storage and skips the extra host warmup.
Placement-sensitive modes, hot caches and frozen comparisons can still
require host transfers to restore displaced keys.
`HY4_FLASH_PREFILL_LOAN` reports those bytes
and the separate cost of moving the planes within the device. Disable
admission with `STRATA_HY4_FLASH_PREFILL_ADMIT=0` for a frozen comparison.
One eager decode rebuilds scratch before graph capture. Use
`STRATA_HY4_FLASH_PREFILL_VERIFY_RESTORE=1` to compare restored bytes; it
adds device-to-host copies and must be off for timings.

Look for `HY4_FLASH_EXPERT_MAJOR` with active and cold counts, weight bytes,
arena bytes, tile and bank size. All-row hidden export or
a short tail requiring different arithmetic uses the prior implementation.
Unsupported kernels fail explicitly. `early` counts banks submitted ahead
of the final histogram and `reused` counts matching plans.

When the expert tier lends space, `HY4_FLASH_PREFILL_REUSE` reports the
attention scratch bytes placed in the routed output buffer. The first
`kv_reserved` bytes remain available for the tiered KV image. The expert
kernels overwrite both regions only after the last tile finishes attention.
Changing the superblock size rebuilds these temporary addresses.

`STRATA_HY4_FLASH_PREFILL_PROFILE=1` records CUDA events for weight H2D
only, the grouped expert kernels after each bank wait, and attention
including the indexer. `h2d_GBs` uses decimal bytes per second, not the
whole superblock time. Host gather and loan refill use host clocks.
These times overlap; they cannot be added to obtain prefill wall time.
Reloads during loan return are excluded from bank traffic. For end-to-end
measurements use the server's fresh prompt count and DONE prompt time.
An ordinary single-token direct prediction can fill the entire KV context:
the predicted token itself is not forwarded.

For direct parity tests above 512 tokens, use `--hy41-all-logits` with
`--dump-logits FILE` and a fixed tokens file. This runs the output head
in groups of up to 128 rows on completed residuals and writes each group
as raw FP32. Compare the same head grouping on both arms. This diagnostic
cost is excluded from timing runs. The FP32 teacher keeps its 512-token
limit. A 4096-token run produces 1,979,711,488 bytes at vocab 120832.

## Bitwise regression

The test writes raw FP32 rows in one process and compares them in another.
Row zero is the final prompt logit. Later rows use forced input IDs, not
samples. Each line of output identifies synthetic versus model input.
Use an empty scratch directory; 2048 rows of 120832 logits take 944 MiB.

```sh
t=build/hy4_flash_expert_major_test
export STRATA_HY4_FLASH_PREFILL_CHUNK=256 STRATA_HY4_FLASH_PREFILL_SUPERCHUNK=1024
export STRATA_HY4_FLASH_PREFILL_PIPELINE=1 STRATA_HY4_FLASH_PREFILL_RESIDENT_MMQ=1
# Use the same staged expert arithmetic in the control and grouped passes.
export STRATA_HY4_FLASH_PREFILL_OFFLOAD_MMQ=64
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

For a hybrid KV regression, use `--make-indexed FILE SAMPLES_DIR` and mode
`indexed`. The second layer uses a 16 x 128 indexer with kpool 4 and top-k
2048. Compare a prefix longer than 4096 at the same attention tile with
expert-major disabled and automatic. The first layer then wraps its SWA
ring and the second engages the indexer. The router-only memcheck target
executes two M=64 launches including all-NaN, mixed and tied rows. It is
not a full-model memory check.

For a model, replace `fixture` with its pack directory and `-` with a fixed
file of comma- or whitespace-separated token IDs. Provide at least
`prefix + positions - 1` IDs. Keep the model, placement, tile, input IDs and
all other switches identical. Time fresh prefill separately from parity.

## Checking the transition to speculative decode

Run a single `--serve` process with `--hy41-direct`, `--expert-vram`,
`--draft dfly`, the draft model, and a context of at least 263680 rows.
Enable `STRATA_HY4_FLASH_SMART_CACHE=1`, set
`STRATA_HY4_FLASH_SMART_PROFILE` to the answer profile and collect
`STRATA_HY4_FLASH_OFFLOAD_STATS=1`. The requested expert budget is an upper
bound. Check `HY4_FLASH_SMART_BUDGET` for the actual arena after reserving
the split model's lazy trunk, sparse index, verification and graph space.
`HY4_FLASH_SMART_INIT` reports admitted slots.

Save stdout and stderr separately. Keep the conversation and suppress
early stopping for this length test. Send 262144 IDs, request 448 tokens,
then resend the same IDs, the exact reply and 256 more IDs for another
448 tokens. Check both transcripts together.

```sh
python3 tools/hy4_flash/check_prefill_handoff.py serve.out serve.err
python3 tools/hy4_flash/check_prefill_handoff.py serve.out serve.err --max-transition-ms 120
```

Use `--ep` for a partial two-rank run. A speculative checkpoint may replay
up to eight IDs. The check counts every fresh row including these IDs and
rejects new cache instances, missing grouped rows, short replies and DFly
fallbacks. The optional limit checks each reported return to decode. It
excludes work overlapped with the prompt. Compare generated IDs, retrieval
and logit divergence separately. Forced length can repeat an answer.
