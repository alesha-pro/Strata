# Hy4.1 Flash CUDA routed experts

Build with `-DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_HY4_FLASH=ON -DSTRATA_HY41_SM86_MOE=ON -DCMAKE_CUDA_ARCHITECTURES=86`.
The last MoE option defaults to OFF. It changes arithmetic. For host-offloaded prompt batches set
`STRATA_HY4_FLASH_PREFILL_OFFLOAD_MMQ` to a positive ring size in slots that fits the GPU.
Check the `HY4_FLASH_PREFILL_BATCH` line. A fetch callback without a staging ring can supply only
one token's 16 slots at a time. The new kernel still fuses the projections in that case.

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
