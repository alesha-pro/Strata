# Tree-conditioned router experiment

This opt-in diagnostic uses the W05 Variant A INT8 file with delta 3.
It forecasts the destination router's 16 choices at the anchor. Cross-layer
predictions remain advisory. They never change the target router's selections.

## Train and evaluate on generated answers

1. Follow dfly_replay.md to obtain two independent sets of full K=7 proposals.
2. Replay each prompt concatenated with its own generated IDs as one fresh
   prefill in a single server. Request one output. Disable prefix reuse and
   checkpoints. Use all dev cases first, then all test cases, in file order.
   Set STRATA_HY4_EXPERTNET_TRACE_OUT to a fresh TRC1 file,
   STRATA_HY4_EXPERTNET_TRACE_MAX_TOKENS to cover all the rows, and both
   STRATA_HY4_FLASH_GRAPHS and STRATA_HY4_FLASH_DFLY_GRAPH to 0.
   Inspect the trace for block 0, all router blocks, and the same tokens.
3. Run the following commands in tools/hy4_flash. Use the matching SM86
   Ninja build from the capture, Python, NumPy and CPU PyTorch.

```sh
python train_tree_router.py "$run/dev.json" "$run/test.json" "$scratch/all.trc" \
  "$weights/expertnet_variant_a.bin" "$scratch/candidate.expt"
python build_expertnet_tree.py "$build" "$scratch/tree"
```

The encoder is frozen. The output and a table of 512 hashed token embeddings
are calibrated on answer rows that have all seven proposal slots available.
The eight inputs are the anchor, six main-path picks and the second candidate
of the first slot. The sum of their embeddings replaces the history term.
The eight tokens are already available before target verification. Each
target hidden row in a verification batch shares the bag. The trainer
scores only the anchor, before combining predictions across multiple rows.

CPU recall uses dequantized INT8 weights, quantized activations, FP32 products
and exact top-32 logits. Counts include all 39 source layers for full traces.
The ablation zeros the learned tree contribution at evaluation. Static cache
figures count the true choices absent from the most popular 128 or 396
experts by dev label frequency per layer. Covered counts are an upper bound
for a predictor with immediate delivery and the same shortlist. No transfers,
evictions or GPU top-k approximations enter that metric.

## Component check

```sh
python audit_expertnet_context.py "$w01" "$weights/expertnet_variant_a.bin" \
  --export "$scratch/w01.bin"
g++ -O3 -std=c++20 -I../../engine/src/moe -I"$cuda/include" -I"$cuda/include/cccl" \
  bench_tree_router.cpp "$scratch/tree/expert_predictor.cu.o" -L"$cuda/lib" \
  -l:libcudart.so.13 -o "$scratch/tree/bench"
```

Under the GPU lease, run the resulting bench with the weight path and
w01.bin as positional arguments. For the candidate set S07_TREE=1 and
pass its EXPT file. Teacher replay uses the last 768 W01 rows, blocks 1..38.
Block 0 was absent from that capture. W01 context indices 0, 1 and 2 mean
no IDs, previous IDs and current IDs. CUDA Graph timing uses 100 replays
after 10 warmups, 38 distinct layers and a synthetic tree update per graph
for EXPT. It includes mailbox writes. It excludes DMA prefetch and the target.

## Live gate

The isolated tree-strata binary accepts EXPT only when S07_TREE is set.
For the baseline, unset S07_TREE and use the original EXPN file or no path.
Set STRATA_HY4_EXPERTNET_PATH to select a file. Keep fixed K=7, suffix
disabled and one sequential request on the primary GPU. Keys live in device
storage refreshed by the proposer. Do not use this test path with concurrent
requests, alternate drafters or target-only requests. Use separate processes
for the control arms. Require equal output IDs, measured decode gains and
passing bandwidth checks with frozen placement before deploying a candidate.
