# DFly2.1 capture and replay

Use a clean Linux Ninja SM86 build of the same revision with the Hy4 Flash target enabled.
The diagnostic relinks a separate executable. It needs Python and tokenizers.
From tools/hy4_flash, run these commands inside the appropriate resource allocation.

```sh
python build_dfly_trace.py "$build" "$scratch"
python capture_dfly.py dev "$tokenizer" "$scratch/dev.jsonl" 256 \
  "$scratch/trace-strata" --model "$target" --hy41-direct --serve --context 16384 \
  --expert-vram 12.5 --draft dfly --draft-model "$draft" --draft-max 7
python sim_dfly_tree.py "$scratch/dev.jsonl" --compact "$run/dev.json"
python test_sim_dfly_tree.py
```

Use your normal Engram shard, scale and placement settings. For one-card offload,
set STRATA_DF_PDL=0 and STRATA_HY4_FLASH_{WINDOW,ASYNC_MOE,SMART_CACHE,SMART_FREEZE}=1
individually. Leave FAST_HEAD_AUDIT and proposal graphs off. Repeat with
the test split and a fresh output path. Use the same target, layout and
software for paired conclusions. Ignore EOS is set for fixed-length continuations.
Math uses the native opening reasoning tag. Inspect the decoded answers for
end markers, repetition and language drift.

The server verifies one anchor per invocation (DFLY_KV_SEQ=0). The trace
runs the same proposer twice on that committed prefix. The second call
replaces the first call's speculative KV tail before verification.
DFLY_Q8 packs the drafter projections. DFLY_FAST_HEAD separately selects
512 candidates after logit correction. The reference uses all shared output
rows at the target's stored precision. It is not an FP32 model oracle.
Compare top-1 and unordered top-2 agreement only through the first different
pick, inclusive. Subsequent correction inputs can differ.

Binary records are little endian. Each starts with five int32 fields
(position, source position, anchor ID, K, hidden width), then one FP32
hidden vector. Each arm (full then screened) writes K records of an FP32
confidence followed by three (int32 ID, FP32 score) pairs. The reader
cross-checks anchors with stdout, requires every eligible position and
rejects trailing bytes. Short prompts stay below indexer engagement.
Keep compact JSON for replay. Remove the raw binary after analysis.

The simulator counts decode transitions per pass, excluding the token
sampled from prefill. For a mismatch at slot j (zero based), it advances
by j+1. An accepted sibling ends the branch and gets a target bonus.
No alternative borrows descendants from the original correction chain.
Replay is exact for the recorded greedy trajectory and these decisions.
It does not establish that live multi-row verification reproduces that
trajectory. Compare live IDs and round counts separately.

## Tree allocation and temperature

Run `python fit_dfly_tree.py "$run/dev.json" "$run/test.json" --header "$run/plan.hpp"`.
The two prompt sets must be disjoint. For each of W=4 and W=8, the
search covers every ordered partition of W-1 into groups of 1 to 3
candidates. Each group expands only the trunk. Confidence gating removes
the lowest-scoring sibling while the top-to-sibling logit gap times the
slot scale exceeds the threshold. Spend leftover capacity on more trunk
slots, including one candidate per slot beyond the end of the table.
The gap grid includes 0.25, 0.5, 1, 1.5, 2, 3 and an effectively open gate.
A positive scale per depth minimizes conditional top-two log loss on
reachable dev prefixes. Scaling can only affect branching.

The search separately scores policies with and without the stock suffix
copy trigger. Suffix hits use a linear proposal instead of branching.
The C++17 table minimizes total dev passes, breaking ties in favor of the
first candidate in search order. The held-out report includes a linear
baseline and the unscaled and scaled winners in each group. These are
offline pass counts at fixed K=7. Limiting the verifier to W=4 does not
recompute K=3 draft activations. Check live throughput and all target IDs
before enabling any policy. Keep calibration experimental unless held-out
tau improves by at least 0.35 and the live gate also passes.
