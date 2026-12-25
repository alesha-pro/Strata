# Hy4.1 Flash CUDA routed experts

Build with `-DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_HY4_FLASH=ON -DSTRATA_HY41_SM86_MOE=ON -DCMAKE_CUDA_ARCHITECTURES=86`.
The last MoE option defaults to OFF. It changes arithmetic. For host-offloaded prompt batches set
`STRATA_HY4_FLASH_PREFILL_OFFLOAD_MMQ` to a positive ring size in slots that fits the GPU.
Check the `HY4_FLASH_PREFILL_BATCH` line. A fetch callback without a staging ring can supply only
one token's 16 slots at a time. The new kernel still fuses the projections in that case.

## Prompt arithmetic on SM86

Leave `STRATA_HY41_MOE_TC` unset for the original FP16 input and FP32
accumulation. The two experimental settings below apply to both the
device sort and the expert-major prompt pass. They change the arithmetic.

* `int8` uses 32-element activation blocks with an FP32 scale and scaled
  sum. A pair of asynchronous stages feeds integer matrix products.
  Two separate integer sums preserve split weight scales at 16 channels.
  Each integer product is rescaled into an FP32 accumulator. The gate and
  up share the activation tile. The kernel applies SwiGLU and packs the
  result before writing it. The dense entry point accepts the same GGUF
  formats and Q8_0 for aligned matrices. The engine does not select that
  entry point for ordinary dense layers.
* `half` accumulates 64 input channels in FP16 and adds each partial to
  the running FP32 total. The shorter interval limits rounding but
  does not eliminate overflow. Check logits for each model.

Run the routed benchmark below for each setting at 257 and 4096 tokens.
It checks both routing orders and compares integer dense output against
pedantic FP32 SGEMM. Pass `22 22 4096 synthetic` to cover IQ2_S. GGUF
type 16 in the actual Maya-S file is IQ2_XXS.

## Verify windows on GA102

Set `STRATA_HY41_FUSED_MOE=1 STRATA_HY41_MOE_REUSE=1` to test the single
cooperative node at widths 2 through 8. This requires CUDA cooperative
launch support. Each replay builds the job list on the device. A job
combines picks only if both the router ID and physical slot match.
Negative slots leave the corresponding unweighted output untouched.
Rank-local weighted output skips those slots, including on an empty
rank. The fold keeps the top-16 order. Reserve `scratch(m)` after setting
the options. The verify workspace includes the deterministic FP32 parts.

The cooperative path handles type pairs 16/16, 18/18, 22/22, 11/12 and
12/12. Other pairs and width 1 retain the regular path. When no experts
repeat, synchronization can cost more than the weight traffic saved.
Leave the option off for that workload.

From the repository root, on the assigned devices, use the sample
triplets from the routed benchmark. The last two arguments are the
verify width and the number of experts common to every token.

```sh
nvcc -O3 -std=c++17 -arch=sm_86 -Iengine/include -Iengine/src/hy4flash_gguf \
  engine/src/hy4flash_gguf/own/hy41_moe.cu engine/tests/hy4flash_gguf/sm86_moe_graph.cu -o graph
STRATA_HY41_FUSED_MOE=1 STRATA_HY41_MOE_REUSE=1 ./graph 16 16 blk1-16-16-16.bin 8 5
```

The graph benchmark interleaves expert IDs across the visible GPUs.
It first checks each rank against single-token calls. It reports the
median CUDA event time on each rank, with the slowest median shown
separately. Peer transfers and other layers are outside the interval.

## All-row model check

Run the direct engine with `--tokens-file`, `--hy41-all-logits` and
`--dump-logits`. Give the scorer a CPU reference directory containing
`tokens.npy` and `N/logits.npy` for the complete prompt. The text IDs
must include the next token after the final input row.

```sh
python3 engine/tests/hy4flash_gguf/sm86_moe_logits.py ref candidate.f32 ids4097
```

The scorer reads 32 rows at a time. It reports KL from the CPU reference
to the candidate and the change in next-token negative log likelihood.
The 95% interval uses 4096 bootstrap samples with seed 42. It resamples
contiguous blocks of 32 for complete multi-block prompts and individual
positions for the short probe. A pass requires at least one reference
prediction with probability at least 0.90, agreement on every such
prediction, mean KL at most 0.004 and an interval containing zero.
This test does not exercise speculative acceptance or cache restore.

## GGUF inventory

Read GGUF v3 tensor directories at these revisions.

* AngelSlim/Hy4.1-flash-GGUF at `68a67da720ac2fe79f950a713855cbf538ee4915`
* peasantsmith/Hy4.1-Flash-Maya-GGUF at `aa76eaa985a566c411e2cc555c7f1b6b4e7e7dfe`

Every routed trunk plane in blocks 1 through 41 is [1536,1536,512], top 16. Gate and up always have the same type.
The middle column counts trunk blocks by (gate and up, down). The last column counts **all** tensors in the first file by GGUF type ID, including any MTP block.

| Pack | Blocks x (GU, DN) | Type ID x tensors |
|---|---|---|
| IQ2_AH | 41 x (16,12) | 0 x 715, 8 x 84, 12 x 41, 16 x 82, 30 x 493 |
| IQ2_CH | 41 x (16,18) | 0 x 715, 8 x 84, 16 x 82, 18 x 41, 30 x 493 |
| Q3_K | 22 x (11,12), 19 x (12,12) | 0 x 715, 8 x 555, 11 x 44, 12 x 79, 30 x 22 |
| Q4_K_M | 22 x (12,12), 19 x (12,14) | 0 x 715, 8 x 555, 12 x 104, 14 x 19, 30 x 22 |
| SPARK-4Bit | 41 x (40,40) | 0 x 618, 8 x 675, 40 x 123 |
| Maya-XS | 41 x (16,16) | 0 x 748, 8 x 252, 14 x 256, 16 x 123 |
| Maya-XS-8GB | 41 x (16,16) | 0 x 748, 8 x 252, 12 x 252, 14 x 4, 16 x 123 |
| Maya-S | 23 x (16,16), 18 x (18,18) | 0 x 748, 8 x 255, 14 x 253, 16 x 69, 18 x 54 |
| Maya-M | 34 x (18,18), 7 x (23,23) | 0 x 748, 8 x 508, 18 x 102, 23 x 21 |
| Maya-L | 36 x (23,23), 5 x (13,13) | 0 x 748, 8 x 508, 13 x 15, 23 x 108 |

0 F32, 1 F16, 8 Q8_0, 11 Q3_K, 12 Q4_K, 13 Q5_K, 14 Q6_K, 16 IQ2_XXS, 18 IQ3_XXS,
22 IQ2_S, 23 IQ4_XS, 30 BF16, 40 NVFP4, 43 F8_E4M3.
IQ2_S is absent even from Maya-S. Test type 22 separately with the synthetic option.
Each AngelSlim split second file and the Maya Engram file has one type 43 tensor. Maya mmproj has
279 F32, 27 F16 and 135 Q8_0 tensors. AngelSlim block 42 uses BF16 expert planes except SPARK (Q8_0).
Maya has no block 42 expert planes. This option only covers trunk routed weights.

## Static dispatch audit

Line numbers refer to base `115eccf26` under `engine/src/hy4flash_gguf`.

* `attention.cu:2677-2679` requests bytes even before choosing a tier.
  `own/decode_mv.cu:445-454,531-543` accepts only types 8, 12 and 14 for this route.
  An unsupported type can throw here, before any slow path can run.
* `prefill_moe.cu:257-274,471-503,540-627` checks the enable flag, M > 8, all three types and tile fit.
  `pgemm/prompt_gemm.cu:532,572-574` covers 8/12/14. The ordinary path writes separate FP32 gate and up
  products. Without a plan it reads back the maximum row count and synchronizes.
* `attention.cu:2822-2868,2899-3051` tries full residency, stripes or batches from a staging ring.
  Missing slots, scratch limits, unsupported products or a disabled ring can lead to the token loop.
  `forward.cu:5352-5398` wires the tier and optional host staging callbacks.
  `attention.cu:3052-3128` also has a window path with an optional diagnostic replay.
  `attention.cu:3129-3265` iterates tokens and hit/miss phases. It launches separate gate and up
  when pairing declines, then clamped SwiGLU, down and ordered combine.
  `window_kernels.inc:113-185` also has a compact per-token mode and a split pair path.
  These are grouped across ranks within a token. They do not normally launch once per expert.
* `attention.cu:1908-1952,2398-2420` contains diagnostic F32 dense matvecs.
  `mtp.cu:331-379,498-531` has separate CPU, Q8_0 and BF16 draft paths.
  The generic fused-IQ prefill switches in `../prefill/moe_fused_iq.cu` belong to another engine.
  No routed GGUF trunk branch inspected here expands a whole weight matrix into global FP16.
* `upstream/hy4-flash-hpc` at `6a6db7ff5` has no such GGUF directory.
  Its `../hy4flash/run/skmoe.hip.h` is identical to the base. Lines 1492-1614 take S_K section-4
  bodies through slot kernels, bucketed GEMVs or grouped GEMMs. A CUDA build without MMA can use
  `moe_experts_ref` above the decode limit. Hybrid staging calls the expert path per group
  in `hy4_graph.hip.h`. F16 latent rows and tiled unpack there are distinct from full weight expansion.

## Kernel and test scope

The opt-in path covers direct and resident planes, split slots, verify windows and staged passes.
It uses device routing, 16-value signed codes, Q8_1 and dp4a for short batches.
A CTA keeps both projections until clamped SwiGLU and writes only its quantized result for down.
M >= 256 uses double-buffered cp.async activation loads, 64x64x64 WMMA tiles, 27,648 bytes
of shared memory and FP32 accumulators. Only the activation rows and the activated hidden rows
use global half storage. Down writes FP32 parts, reduced in rank order. The CPU split uses separate
arithmetic. Routing traces retain IDs, with null first_gate and first_up for fused calls. Full-model quality, CPU/GPU equivalence,
multi-GPU and throughput with offload require independent tests.

From the project root, choose an existing output directory in OUT and run on an idle RTX 3090.

```sh
nvcc -std=c++17 -arch=sm_86 -O3 -Iengine/include -Iengine/src/hy4flash_gguf \
  engine/tests/hy4flash_gguf/hy41_moe_bench.cu engine/src/hy4flash_gguf/own/hy41_moe.cu \
  engine/src/quant/dequant.cpp -lcublas -o "$OUT/bench"
python3 engine/tests/hy4flash_gguf/hy41_samples.py "$IQ2_AH_FIRST_SHARD" --samples "$OUT/ah"
for m in 1 8 4096; do
  "$OUT/bench" 16 12 "$m" "$OUT/ah/blk1-16-16-12.bin" loop
done
"$OUT/bench" 22 22 8 synthetic
```

The extractor also accepts `repo@revision/path` with huggingface_hub and prints SHA256.
Use separate directories per file. Each sample is expert 0 of the first matching block, with
gate, up and down concatenated. The benchmark fills independent device addresses for all 512
slots by rotating each matrix's rows by slot, twice slot and three times slot respectively.
Inputs are seeded normal variates, clamp 10 and route sum 3.998. Two experts recur across all
tokens and the other 14 are sampled without replacement.

The oracle uses the CPU scalar dequantizer and pedantic FP32 cuBLAS with corresponding row permutations.
Compare all M x 1536 outputs. Report maximum absolute error, flattened cosine, mean and maximum
per-token KL(softmax(reference) || softmax(candidate)) over latent coordinates. The maximum must be below
0.005. This is not a vocabulary-logit gate. Repeated launches and disjoint slot passes must match
exactly, as must grouped versus sequential decode for M <= 16.

CUDA event time covers device grouping, activation conversion, projections, activation and top-16 sum.
Report median of five samples, ten iterations per sample for M <= 16, one otherwise. Effective GB/s
counts each distinct active expert's packed bytes once, excluding activation traffic and tile rereads.
It is a lower bound on useful weight traffic per second, not a DRAM counter. TFLOP/s counts
6 x M x 16 x 1536 squared useful operations. Optional loop_us times M calls to the same M=1 path
plus one reduction. It is not the stock engine baseline.

## Single-GPU hybrid execution

Add `STRATA_HY41_HYBRID=1` to the build above at runtime. Use a mapped direct
GGUF, a partial `--expert-vram` tier, and eager execution. Leave
`--resident-experts`, `--hy41-cpu-experts`, layer-major and async MoE off.
The environment switches are read once per process.

For M=1..8 the cache callback snapshots the pool-local slot map for this
layer. It forwards the route to any caller-supplied observer. The GPU
computes ranks with a nonnegative slot. A CUDA event fences only the
input and route transfers, so the persistent 16-worker CPU pool can
compute the complementary ranks while the GPU runs. Each CPU row returns
one weighted binary16 vector, which is added in FP32 to the GPU sum.
A change in residency can change rounding. The per-expert trace is
unavailable for this mode. A fully resident tier keeps its GPU path.

Larger prompts reuse two pinned banks. The default total is 32 slots.
Set `STRATA_HY4_FLASH_PREFILL_OFFLOAD_MMQ` to an even total of at least
two to tune it. Each bank reserves the maximum per-plane stride across
pools. Each transfer uses the current pool's stride. The next upload
waits for the bank's previous consumer, while the host can refill its
pinned source after the previous DMA. Each staged pass writes only the
matching ranks. M >= 256 selects the grouped tensor-core kernel.

## DFly2.1

`STRATA_HY41_DFLY_Q8=1` enables a lossless load-time layout change for
45 two-dimensional Q8_0 matrices. Set `STRATA_HY4_FLASH_DFLY_PROPOSAL_GRAPH=1`
for graph replay. The ten head-local three-dimensional K/V tensors keep
their GGUF layout. The seven proposal columns share the weight loads.
The logit correction still depends on the previous token.

The tested GGUF contains 96 tensors with 905,285,632 bytes of Q8_0 weights.
Each of five layers has the following input and output widths.

| Projection | Input | Output |
|---|---:|---:|
| Q A, Q B | 3072, 1024 | 1024, 8192 |
| KV A | 3072 | 576 |
| K B, V B per head, 32 heads | 192, 512 | 512, 256 |
| Attention gate, output | 3072, 8192 | 8192, 3072 |
| FFN gate and up | 3072 | 9216 |
| FFN down | 9216 | 3072 |

The five global Q8_0 matrices are fusion and correction gate/up
(6144 to 3072), correction down (3072 to 128) and correction output
(128 to 120832).

On one RTX 3090, CUDA 12.8, sm_86, 300 W, with a real Schema 2 draft,
real Q3_K target embedding and output, and synthetic context, the K=7
graph results were as follows. The FFN test uses synthetic activations
and CUDA events for 50 replays. The proposal test measures 32 calls by
wall clock including proposal readback.

| Work | Original ms | Packed ms |
|---|---:|---:|
| Five FFNs | 2.23472 | 0.76153 |
| Proposal, no index selection | 6.1288 | 4.4708 |
| Proposal, 2048 selections | 6.4804 | 4.8488 |

Even one cold read of the 451,215,360 FFN bytes takes 0.482 ms at
936 GB/s. A full proposal in 0.4 ms exceeds the single-card bandwidth
budget. These times exclude target verification.

## Additional checks

Enable `STRATA_BUILD_TESTS` when configuring. Use the same CUDA toolkit
for nvcc, cudart and cuBLAS. Check the linked libraries with `ldd` on
hosts with multiple toolkits. Run the following from the repository root
with the build directory in `B`, extracted triplets in `SAMPLES` and a
fresh scratch directory in `TMPDIR`.

```sh
cmake --build "$B" --target hy41_hybrid_test hy41_ring_test hy41_draft_test hy4_flash_dfly21_proposal
for pair in 11-12 12-12 12-14 13-13 16-12 16-16 16-18 18-18 23-23 40-40; do
    "$B/hy41_hybrid_test" "${pair%-*}" "${pair#*-}" "$SAMPLES/$pair.bin"
done
python3 -B engine/tests/hy4flash_gguf/hy41_ring_fixture.py "$SAMPLES" "$TMPDIR/ring.gguf"
"$B/hy41_ring_test" "$TMPDIR/ring.gguf" 256
"$B/hy41_ring_test" "$TMPDIR/ring.gguf" 4096
"$B/hy41_draft_test" "$STRATA_DFLY_GGUF"
export STRATA_DFLY_BENCH=1 STRATA_DFLY_GGUF STRATA_HY4_FLASH_GGUF
for mode in 0 1; do
    STRATA_HY41_DFLY_Q8=$mode "$B/hy4_flash_dfly21_proposal" > "$TMPDIR/draft-$mode.log"
    grep '^draft ' "$TMPDIR/draft-$mode.log" > "$TMPDIR/ids-$mode.txt"
done
diff "$TMPDIR/ids-0.txt" "$TMPDIR/ids-1.txt"
```

The mixed test compares 128 CPU rows per plane with the scalar tier
and dequantized dot products, then checks all widths and 0, 7 and 16 hits
against serial GPU and CPU execution. The sparse ring fixture populates
16 of 512 experts per layer with rotated samples. Three visits alternate
IQ2/IQ3 and Q4_K/Q6_K. Six batches per visit exercise reuse and a short
tail. Every routed output must equal the resident result. The proposal
test checks eager versus graph IDs, confidence and KV tails for K=1..7.
The final diff compares all 42 ID and hexadecimal confidence traces.

### DFly2.1 fast draft head

With the CUDA build above, set `STRATA_HY41_DFLY_FAST_HEAD=1` to opt in.
At bind, the drafter fits a symmetric two-bit codebook per 128 weights
of the resident 3072 by 120832 output matrix. Codes take 88.5 MiB and
FP16 scales take 5.53 MiB. The full target weights stay in place.
Rebinding a different head discards the old accelerator and its graphs.

Schema 2 projects the whole window together. Each slot then adds its
sequential logit correction to all vocabulary scores. A radix selection
keeps the 512 highest corrected scores, breaking ties by lower token ID.
Only those rows are scored again with the original matvec and correction.
A true winner can fall outside this shortlist. The target verifier still
uses its original full head and sampler. The option has no effect on
other geometries or schema 1.

Run `hy41_draft_test` as above to check the selector against a CPU
partial sort on eight consecutive graph replays. This includes tied
cutoffs and signed zeros. For the proposal test, use a target GGUF
containing both the embedding and output tensors.

```sh
export STRATA_HY41_DFLY_Q8=1 STRATA_HY4_FLASH_DFLY_PROPOSAL_GRAPH=1
export STRATA_HY4_FLASH_INDEXER_FMT=f32 STRATA_DFLY_BENCH=1
for mode in 0 1; do
    STRATA_HY41_DFLY_FAST_HEAD=$mode "$B/hy4_flash_dfly21_proposal" > "$TMPDIR/head-$mode.log"
    grep '^draft ' "$TMPDIR/head-$mode.log" > "$TMPDIR/head-$mode.ids"
done
diff "$TMPDIR/head-0.ids" "$TMPDIR/head-1.ids"
```

For a separate quality run set `STRATA_HY41_DFLY_FAST_HEAD_AUDIT=1`
with the fast head enabled. Sum the logged matches and slots to compare
picks against the full head with identical activations and correction
history. This doubles up on projections, so exclude audit runs from
timings. A match here measures proposal agreement. The server's
`HY4_FLASH_DFLY_STATS` measures acceptance by the target separately.

### Device-routed verify and cache hits

With the sm86 build, `STRATA_HY41_FUSED_MOE=1` selects the two-launch path
for 1 to 8 rows. A block resolves its slot on the device and packs the
1536-channel input in shared memory. The first kernel writes the packed
SwiGLU result. In the second, one warp per pick computes four down rows.
The reduction reads picks in router order and inserts zero for absent
slots. Each rank can use its own slot map. The existing exchange still
runs once after this local product. A trace requesting per-pick outputs
uses the two projections and a separate combine.

The shared FFN reads 3072 channels. For peer execution the fused setting
keeps its output projection on rank zero, so it can use the existing
shared stream without reusing a peer scratch buffer. Set
`STRATA_HY4_FLASH_SHEXP_STREAM=0` to serialize that branch.

For partial offload, `STRATA_HY41_FUSED_MOE=2` uses one block per hit on
Maya IQ2_XXS and IQ3_XXS layers with matching down type. Both packed rows
stay in shared memory through the down projection. Inactive picks leave
the caller's parts untouched. This path can underfill the GPU with few
hits. Mode 1 uses separate gate/up and down grids for these calls.

The default prompt transition remains 256 rows. To experiment with
smaller tensor core batches, set `STRATA_HY41_MOE_MMA_MIN` between 16
and 256. This changes input rounding and can waste work on unfilled
tiles. Check the FP32 oracle for those sizes separately from Q8 verify.
The standalone bench captures the local weighted product and checks two
nodes and three replays with different slot maps. For a whole-pass node
histogram, set `STRATA_HY41_GRAPH_CENSUS=1` on CUDA 12.8 or newer.

With packed DFly2.1 weights, `STRATA_HY4_FLASH_FUSED_GLUE=1` also folds
the residual into the next 3072-channel RMSNorm and activation pack.
The initial and correction projections pack two independent RMS norms
in one 6144-channel row. Run the proposal fixture with `STRATA_DFLY_BENCH=1`
to compare token IDs, hexadecimal confidences and K=2 through K=7 timings
with the flag disabled and enabled on the same inputs.
