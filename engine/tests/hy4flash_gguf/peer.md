# Hy4.1 CUDA peer execution

This is an experimental, opt-in path for a single request. It changes the order
of the floating-point sum. Do not infer whole-model quality or generation speed
from a collective or one MoE layer.

## Build and launch

Use a CUDA build of the GGUF engine. The following commands start in the
repository root. Set B to a new build directory on the test machine.

```sh
cmake -S engine -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_HY4_FLASH=ON -DSTRATA_HY41_SM86_MOE=ON -DSTRATA_BUILD_TESTS=OFF
cmake --build "$B" --target strata hy4_flash_peer_plan_test \
  hy4_flash_peer_team_test hy4_flash_peer_sample_test
"$B/hy4_flash_peer_plan_test"
```

Reserve the devices first. Set CUDA_DEVICE_ORDER=PCI_BUS_ID and expose only
the selected cards. Local ordinal 0 owns the trunk. On the two-card lane:

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3
export STRATA_HY4_FLASH_EP=2 STRATA_HY4_FLASH_KV=q8
export STRATA_HY4_FLASH_SWA_RING=1 STRATA_HY4_FLASH_DSA_TIERED=1
export STRATA_HY41_ENGRAM_SHARD="$ENGRAM"
"$B/strata" --model "$MAYA_S_TRUNK" --hy41-direct --hy41-scales "$SCALES" \
  --serve --context 262144 --draft dfly --draft-model "$DFLY_Q8" --draft-max 7
```

For four reserved devices set CUDA_VISIBLE_DEVICES=0,1,2,3 and
STRATA_HY4_FLASH_EP=4. For AngelSlim Q3_K omit the Maya scale option.
Set STRATA_HY4_FLASH_EP=0 or unset it to return to the single-device tier.
Do not combine EP with the host-only reference, expert-major packing, automatic chunk size,
borrowed prefill arena, or the single-device async/window scheduler. At startup
each ordered pair must pass a peer copy and a direct 64-bit store followed by
a system fence. A clean capability or data mismatch reports HY4_FLASH_EP_FALLBACK
and returns to the ordinary tier. CUDA runtime errors abort the load. Require
HY4_FLASH_EP_PROBE and HY4_FLASH_EP with the requested rank count in a benchmark.

## Placement and arithmetic

- **Placement:** Each router ID has one owner for its gate, up and down planes.
  The automatic plan uses free bytes after KV allocation, actual quantized
  strides and mapped dense tensor sizes. Device 0 reserves the chunk's scratch,
  matrix buffers and indexer, plus 3072 MiB for staging, draft and runtime.
  Other devices reserve 1024 MiB each in addition to TP weights. The planner
  deals slots evenly until a card is full.
  These are estimates, not a guarantee that the draft, indexer, and temporary
  buffers will fit. Check HY4_FLASH_EP_PLAN and HY4_FLASH_EP on every load.
- **Controls:** STRATA_HY4_FLASH_EP_SLOTS=160,256 forces per-block capacities.
  Use 128,128,128,128 to require equal four-way residency. The sum cannot exceed
  512. A positive --expert-vram limits the primary's expert bytes. Set
  STRATA_HY4_FLASH_EP_PROFILE to a whitespace-separated file of block ID,
  expert ID, and answer count triples. STRATA_HY4_FLASH_SMART_PROFILE is the
  fallback. Higher counts are placed first on the least loaded rank with room.
  Without a file this is a deterministic count-based layout, not prediction.
- **Decode and verification:** For 1 to 9 rows one producer kernel publishes
  inputs, IDs, and weights. A graph per rank, layer, and width computes the
  owned experts, combines them locally, then posts tagged FP16 pairs in
  64-bit words. Two ranks and four ranks below four rows exchange the entire vector.
  For four or more rows, four ranks each
  reduce one quarter in FP32 in rank order and broadcast that quarter
  rounded to FP16. In partial mode a persistent AVX2 pool groups repeated misses
  in windows of up to eight positions. The primary adds one weighted FP16
  vector per token after the GPU sum. STRATA_HY4_FLASH_EP_THREADS controls
  workers. A miss-heavy request can be slower than the resident control.
- **Tensor split:** Attention output and shared down projections use independent
  row ranges of the quantized weight on each device for small MMVQ calls.
  The primary keeps the original matrix for prompt GEMM. By default it owns
  attention, KV, other dense matrices, the head, and drafter. Set
  STRATA_HY4_FLASH_TP=0 to isolate EP. Mode 2 posts the packed Q8 input
  once and writes each MMVQ shard directly into its output columns on
  the primary. After the weight shards are cached, a projection graph
  has one publication node and one matrix kernel per device. Use
  STRATA_HY4_FLASH_TP=2 on the peer team test to verify this topology
  and replay the graph with alternating inputs.
- **Prefill:** Each owner stages its cold complement once per input chunk.
  The SM86 kernel works in tiles up to 8192 rows. Partial vectors use an
  FP16 peer-DMA reduce-scatter, FP32 sum in rank order and FP16 all-gather.
  In partial mode the hit and miss counters cover decode windows only;
  prompt staging is reported in bytes and expert transfers.
  STRATA_HY4_FLASH_EP_PREFETCH=1 overlaps the cold copy with local computation
  and queues the next layer after the current layer's final tile. This
  deterministic prompt prefetch does not predict decode routes.
- **Decode lookahead:** In partial SM86 mode, STRATA_HY4_EXPERTNET_PATH may
  name a trained cross-layer EXPN v1 model (3072 inputs, 512 outputs).
  The predictor stages up to two cold experts per destination layer in a
  separate buffer on rank 0. Only ready entries matching the actual top-16
  are used. Late or unpredicted picks still run on CPU. The answer profile
  is independent of the predictor. No trained weights are bundled.

## Larger prompts and verification

The following experiments are independently opt-in. Unset a switch or set it
to zero to return to ordinary EP.

- STRATA_HY4_FLASH_PREFILL_PROFILE=1 records CUDA events on prompt tiles.
  HY4_FLASH_EP_TIMING reports attention and FFN intervals. The project, index,
  KV/attention/value and output intervals are inside attention. Routed time
  includes transport and falls inside the FFN interval. Do not sum them twice.
- STRATA_HY4_FLASH_EP_UPLOAD=1 loads all-resident models with one host
  worker and a reusable pinned staging plane per rank. Mode 2 registers
  one read-only GGUF plane at a time and copies experts directly into their
  owner's final slots. When registration is unavailable, the log reports
  a fallback to pageable memory. Models with a cold tier keep the serial
  uploader except in the ordered check with mode 2 uploads.
- STRATA_HY4_FLASH_EP_DSA_STAGE=1 serves tiered sparse prompts directly from
  the recent ring until it wraps. After wrapping, one layer of compressed KV
  is copied to GPU0 for all queries. Budget an extra 672 bytes per reserved
  token with Q8 latent and F16 rope. Layer-major execution reuses that copy
  across consecutive tiles of the layer.
- STRATA_HY4_FLASH_EP_INDEXER=1 distributes sparse query rows across ranks
  on contiguous text prompts of at least 256 rows with the fast indexer.
  Each peer scores its queries against the compact pooled keys and sends
  only the selected cell IDs back. The position of each query still limits
  its visible keys. Scores use idle expert scratch in stripes, freeing the
  primary's full prompt score matrix. At 4096 rows and 65601 pools that
  matrix would occupy 1,074,806,784 bytes. Verification keeps the device
  counters on the primary. Run the peer team test with this switch enabled
  to compare every selected cell with the unsharded Q8 and F16 paths.
- STRATA_HY4_FLASH_EP_ROOT=1 sends a contiguous input packet to each peer
  for prompts. Only GPU0 consumes the reduced latent. Each peer copies its
  FP32 output back once. For decode, each 64-bit posted store contains a
  float and a replay counter. Both paths accumulate ranks in ascending
  order. Changing the number of ranks still changes the partial sums.
  EP_ORDERED takes precedence for comparisons across different layouts.
  With EP_ROOT=2 a coordinated multi-device graph writes partial FP32
  sums directly into disjoint primary rows. One rank-ordered kernel
  consumes those rows after the graph join. Independent rank graphs
  keep the tagged stores because they have no cross-device join.
  Mode 3 uses 16 divided by the rank count warps to combine local picks.
  Mode 4 also packs the input of fully resident fused windows once on
  GPU0. One peer receives 1728 activation bytes per token, 16 local slot
  IDs, 16 FP32 weights and a bitmask. Extra picks revisit the same gate
  grid row. The mask does not change the order of FP32 accumulation.
  STRATA_HY4_FLASH_PREFILL_PROFILE=1 also reports HY4_FLASH_EP_REPLAY.
  Its device_ms is a CUDA event interval around one whole verifier graph
  replay, including the peer join. DFLY_WIDTH counts host elapsed time
  for the entire verification call.
- STRATA_HY4_FLASH_EP_DMA=1 with EP_ROOT moves prefill packets and return
  vectors to a separate nonblocking stream per remote rank. The primary's
  expert kernel can run during transfers. The local product waits for the
  input event, and the final reduction waits for all the return copies.
  EP_DMA=2 also runs the grouped kernel's own input packer once on the
  primary. Each remote rank receives 3072 activation bytes per token
  instead of 6144. Route IDs, weights and output sums keep their original
  precision. Smaller tiles retain the original packet layout.
- STRATA_HY4_FLASH_EP_WO=1 partitions FP16 prompt output projections
  from 128 rows across ranks by token. Replicating the complete quantized
  output matrices on each peer costs additional VRAM. Each token's dot
  products stay on one GPU. Short windows still use output-row TP.
- STRATA_HY4_FLASH_EP_HEADS=1 shards prompt attention. Use 2 for decode
  and verifier windows or 3 for both. Supported layers use Q8 KV, 64 sliding
  or 32 sparse heads, and 512 latent channels. Each rank absorbs the key
  projection, scores its query heads and applies the matching value weights.
  Sliding attention refreshes the union of live windows on each call. Sparse
  prompts copy the visible prefix to peer scratch. Add 4 to place the
  query projection and rotary positions on the corresponding head owners.
  Add 8 to send a selected linear key once per verifier window, even if
  multiple queries request it. The automatic split planner uses the original
  head count to keep key ranges consistent across ranks. Without bit 8
  short sparse queries read primary KV directly. Tiered sparse layers stay
  on the primary. Budget
  additional room on every rank for weights, KV and attention scratch.
- STRATA_HY4_FLASH_EP_CANONICAL=1 caps tiles at 128 and permits reuse only
  through a complete prompt tile. Mode 2 caps tiles at four, uses the
  verifier's per-query visibility and permits reuse of generated rows.
  Mode 3 runs complete prefill chunks (superchunks for expert-major
  prompts) at the configured width and processes the remaining tokens
  in groups of four. Generated rows from that tail can be reused until
  a new prompt would turn the tail into a full chunk. At that boundary
  the server recomputes the changed chunk from its first token. Short
  prompts and a long final remainder can take substantially longer.
  These are correctness diagnostics. Check both the restored token count and
  the complete output against a fresh request with identical input IDs.

Set STRATA_HY4_FLASH_PREFILL_CHUNK=4096 to use 4096-row tiles. To keep
attention small while grouping routed tokens across multiple tiles, set
STRATA_HY4_FLASH_PREFILL_EXPERT_MAJOR=1, STRATA_HY4_FLASH_PREFILL_BORROW=0,
STRATA_HY4_FLASH_PREFILL_CHUNK=512 and STRATA_HY4_FLASH_PREFILL_SUPERCHUNK=4096.
The full-precision projected input, shared outputs and HC state stay on
the primary. Each team arena holds up to 8192 rows. A larger superchunk
uses multiple expert calls. Set STRATA_HY4_FLASH_PREFILL_SUPERCHUNK=8192
on the sample test to exercise this limit. Increase the allocation only
when every rank has space for 8192 x 16 x 1536 FP32 parts plus its inputs,
outputs, packed activations and other workspaces.

For a partial tier, STRATA_HY4_FLASH_PREFILL_LAYER_MAJOR=1 with
STRATA_HY4_FLASH_PREFILL_SUPERCHUNK=16384 keeps the cold complement of a
layer in its staging buffer for four tiles. The next layer waits until those
tiles finish. This disables next-layer prefetch. Host activation storage is
the default. STRATA_HY4_FLASH_PREFILL_LM_R=vram uses additional device memory.
STRATA_HY4_FLASH_OFFLOAD_STATS=1 reports staged bytes and grouped layer rows.
The latter counts prompt rows per layer once across ranks, including only
tiles at or above the SM86 tensor core threshold.

STRATA_HY4_FLASH_DFLY_GRAPH=1 captures the full verification pass on resident
peers. With host misses, it captures each attention half for widths 3 to 8
and leaves the CPU joins outside capture. Look for a replay message, since
the first pass warms buffers and the second creates the graph.
STRATA_HY41_DFLY_FAST_HEAD=1 screens proposals before rescoring 512 rows.
The target options STRATA_HY4_FLASH_FUSED_ROUTER=1 and
STRATA_HY4_FLASH_FUSED_GLUE=1 enable fused operations. For DFly serving,
STRATA_HY4_FLASH_HEAD_SCREEN=1 restricts the target search to provable
candidates for greedy sampling without a repetition penalty. When EOS is
excluded, screening preserves at least two candidates.

STRATA_HY4_FLASH_EP_LIVE_SLOTS=8 reserves up to eight additional experts per
rank per MoE layer, above EP_SLOTS. Budget for these weights on each card.
After a prompt tile, the GPU copies recent cold experts out of staging.
During generation, each rank can replace one slot per layer per step.
The host scores all verified picks with a 0.94 decay per step, including
rejected proposals. Promotions share the copy stream and drain at the pass
boundary. HY4_FLASH_EP_TOTAL reports promotion bytes separately from forecasts.
For a cross-rank diagnostic set STRATA_HY4_FLASH_EP_ORDERED=1 on both
layouts. It requires SM86 coverage of every expert layer. Each owner writes
unweighted parts into rank zero in router order. A single FP32 combine
replaces the FP16 exchange. Cold weights stage on every layer, even during
decode, to use the same arithmetic on both layouts. This disables CPU
misses, live slots and forecasting and can be very slow. EP_ORDERED=2
keeps the same FP32 reduction and lets short windows read only the selected
cold experts from mapped pinned memory. This avoids copying the entire
cold tier for every teacher-forced token. Keep attention
tile, KV format, indexer, draft and sampler identical across layouts.

## Checks

The CUDA tests require two or four visible devices. The first uses a full-size
synthetic Q8_0 layer and compares both projection sites with monolithic MMVQ.
The sample test takes one encoded expert, rotates rows to fill 512 slots,
and compares equal input routes with the single-device SM86 kernel. Use
the sample format described in hy41_moe.md. No real routing distribution
or model-level accuracy is implied.

```sh
"$B/hy4_flash_peer_team_test"
STRATA_HY4_FLASH_EP_PREFETCH=1 "$B/hy4_flash_peer_team_test"
STRATA_HY4_FLASH_EP_PREFETCH=1 STRATA_HY4_FLASH_PREFILL_LAYER_MAJOR=1 "$B/hy4_flash_peer_team_test"
STRATA_HY4_FLASH_EP_LIVE_SLOTS=4 "$B/hy4_flash_peer_team_test"
STRATA_HY4_FLASH_EP_SLOTS=256,256 "$B/hy4_flash_peer_sample_test" 16 16 "$IQ2_SAMPLE"
STRATA_HY4_FLASH_EP_SLOTS=160,256 "$B/hy4_flash_peer_sample_test" 16 16 "$IQ2_SAMPLE"
STRATA_HY4_FLASH_EP_ORDERED=1 STRATA_HY4_FLASH_EP_SLOTS=160,256 \
  "$B/hy4_flash_peer_sample_test" 16 16 "$IQ2_SAMPLE"
STRATA_HY4_FLASH_EP_ORDERED=1 STRATA_HY4_FLASH_EP_SLOTS=128,128,128,128 \
  "$B/hy4_flash_peer_sample_test" 16 16 "$IQ2_SAMPLE"
python3 engine/tests/hy4flash_gguf/peer_forecast.py "$B/synthetic-forecast.bin"
STRATA_HY4_EXPERTNET_PATH="$B/synthetic-forecast.bin" STRATA_HY4_FLASH_EP_SLOTS=160,256 \
  "$B/hy4_flash_peer_sample_test" 16 16 "$IQ2_SAMPLE"
```

The two ordered checks above require a byte-identical match to a single
device for widths 1, 8 and 4096. Use the matching visible device count.
The last command forces a ready hit on expert 511 and compares against the
unsplit layer. It drains the copy stream before the timed loop. It measures
neither the predictor's recall nor the latency of real lookahead.

For the transport benchmark set R to the number of reserved devices (2 or 4).
It links the existing Split kernels for the comparison, not a host-loop imitation.
Hy4 GGUF had no corresponding collective. Compare only like widths: Split uses
2560, while the Hy4 hidden and latent widths are 3072 and 1536.

```sh
nvcc -std=c++17 -O3 -arch=sm_86 -DFNX_27B=0 -DFNX_NCARD="$R" -DFNX_KPART=0 \
  -Iengine/include -Iengine/src/hy4flash_gguf -Iengine/src/split/src \
  tools/hy4_flash/peer_bench.cu engine/src/split/src/kernels.cu -lcuda -o "$B/peer$R"
"$B/peer$R"
```

The program checks posted writes and peer copies in both directions before
running. The queued 8-byte copy interval is not a round trip. The dependent
posted-write ping-pong reports the full round trip. Large copies use 16 MiB.
Collective timings are wall-clock medians of 11 batches, including identical
input generation and a final stream join. Small batches replay 64 reductions
per graph per rank, four times per sample. Large batches run twice.
Exactly representable test values check all ranks before and after timing.
The stock and peer reductions do not in general have identical rounding.

### Checking the peer timers

Pass an optional output path after the sample file to record CUDA events
for the three row counts in `hy4_flash_peer_sample_test`. Run the same
sample with root DMA and with ordered reduction. Both profiles must have
zero errors and a `p2p_exchange` stage at each row count. Use a separate
run without profiling for timing comparisons.
