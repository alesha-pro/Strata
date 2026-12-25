# W13 — CUDA 13 device-loop audit for Hy4.1-Flash (`STRATA_HY4_FLASH_DEVICE_LOOP=1`)

Trace of `device_loop.inc` (the CUDA 13 conditional while-graph decode loop) against the real
Hy4.1-Flash geometry (43 blocks: 1 dense + 41 MoE + 1 MTP, top-16 of 512, kpool 4, 4 Engram
tables, DSA indexer top-k 2048) at `hy41/wt-13-quant-hybrid` (post rebase,
`5364fa295`). Read full: device_loop.inc, its callers (serve.cpp:455-500), the gates
(forward.cu `window_decode`/`token_path`/`verify_path`), `Mtp::loop_ready`, and
`indexer_commit_loop`.

## Verdict: no Hy4.0-hardcoded layer counts; the loop is geometry-driven

- Layer count: `nb = g.trunk_blocks`, and `trunk_blocks = block_count - n_mtp_blocks` is read
  from the GGUF kv (`nextn_predict_layers` = 1 -> trunk = 42 blocks incl the dense blk.0);
  the loop services `g.layers[il].engram_table >= 0` for il in 0..nb-1 — the 4 Engram layers
  (zero-based 1, 11, 21, 31 in this model) come from the geometry, not a literal list.
- Routing width: top-16 is the window engine's `kWindowTopK = 16` (window.hpp:8), and
  `forward.cu`'s window gate pins `g.top_k == kWindowTopK`; expert_used_count is 16 in the
  model kv, so a top-8 leftover would refuse, and it does not. T bounds: `T=draft+1` in
  2..8 -> up to 7 drafted tokens, i.e. DFly2.1 K=7 fits the window shape exactly.
- Window-graph carries: `window_graph[9][4]`, one per (T, base%kpool), matching kpool=4.
- `remaining` 2..8192 tokens per graph replay; `max_base` = KV capacity while the indexer is
  engaged, else `idx_top_k - kpool` (the pre-selection region) — both from geometry.
- Indexer commit: `indexer_commit_loop` iterates `c.vg.size()` indexer layers (a geometry
  count), nothing fixed at 12 or 13.
- The host service loop reads Engram rows via `gg.at()` and `dequant_f8_e4m3_row` per table
  block found in the geometry (not a hardcoded [1,11,21,31]); uploads are per-table stable
  buffers that were validated before capture (`forward.cu` async Engram preupload).

## Hard gates that decide whether the loop runs (all quant/layout, none layer-count)

In `forward_device_loop` (device_loop.inc:68-79) plus the serving checks (serve.cpp:151-172):

| Gate | What it requires | Hy4.1-Flash status |
|---|---|---|
| CUDA >= 13 + `STRATA_HY4_FLASH_GPU_SAMPLER` | conditional-graph + on-device sampler | bench-env nvcc 13.3 ok |
| T=draft+1 in 2..8, `remaining>=T`, <=8192 | replay shape | draft K<=7 (DFly2.1) fine |
| `g.idx_kpool == 4`, `g.engram_ngram_size == 3` | model layout | kv says 4 and 3: ok |
| `token_embd.weight` type == 8 (Q8_0) | loop embed kernel reads Q8_0 rows | Maya-* and AngelSlim Q3_K/Q4_K_M: Q8_0 ok; **AngelSlim IQ2_AH/IQ2_CH: BF16 embd -> loop declines** |
| `per_layer_token_embd.weight` type == 43 | FP8 Engram rows | all current packs: ok |
| window graphs for (T, carry) exist | built by window_decode passes | requires the PARTIAL-tier path (below) |
| `mtp.loop_ready(T, idx_engaged)` | MTP chain warm, draft graphs captured per carry, `cache_warm_tokens>=T`, MTP embedding Q8_0 | same embd gate as above |
| serve flags | `DEVICE_ACCEPT=1`, `DEVICE_CONTINUE=0`, `MTP_GRAPH=1`, `MTP_CACHE_ONLY=1` | config |

So the only real compatibility work for Hy4.1-flash was already architecture, not constants:
the loop declines cleanly (`return false` -> the ordinary serve round) instead of running wrong.

## Two findings worth flagging to W08/W09 (not bugs, no patch from W13)

1. **Full-tier (4-card) runs never enter the device loop by design**: `window_decode` requires
   `!wk.slices.complete`, so with the whole Q3_K resident the loop's window graphs are never
   built and `forward_device_loop` returns false at its warmup check. On the 4-card profile
   the steady path stays token/verify graphs. If the swarm wants the loop on the 96 GB
   profile too, the gate is a policy choice, not a Hy4.1 blocker.
2. **The loop drafts with the integrated MTP chain, not DFly2.1**: `record_loop_draft` is
   `Mtp`-specific; the DFly2.1 Q8_0 drafter (W08) has no recorded window body, so
   DEVICE_LOOP + DFly2.1 K=7 is out of scope unless W08 adds a recorded draft body for it.
   With the embedded BF16 blk.42 MTP the loop covers draft lengths 1..7 already.
3. **Per-window Engram service is the loop's only host wake** (device_loop.inc:136-152):
   2 async H2D + one copy-stream sync per window, then `ready=request`. A per-table readiness
   split (4 waits minimum granularity instead of one combined) is the follow-up, noted in
   the Wave-1 X-ray; the table gathers themselves run inside pinned staging now.

Everything above was confirmed statically against the rebased tree at `5364fa295`; a runtime
smoke (DEVICE_LOOP=1, T=2..8, greedy) belongs with the next full build run, queued for the
gpu1 lane like the stream microbenchmark.
