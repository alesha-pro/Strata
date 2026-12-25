# Hybrid GGUF expert cache

This is an opt-in decode path for Hy4 with 512 experts per routed block,
top 16 and 1,536-wide routed projections. An unset
`STRATA_HY4_FLASH_SMART_CACHE` keeps the ordinary path. The Hy4.1 commands
below need the direct GGUF loader and native sm86 routed products in the
same build. The component tests do not need the direct loader.

## Run

Build with CUDA, `STRATA_BUILD_HY4_FLASH=ON`, `STRATA_BUILD_TESTS=ON` and
`CMAKE_CUDA_ARCHITECTURES=86`. Enable `STRATA_HY41_SM86_MOE=ON` when the
native product is available. The cache also has its own indexed integer
product for tests and for formats outside that product. It does not add
low-bit support to unrelated prompt or dense kernels.

The comparison tool uses the same engine, model, context, prompt files,
greedy sampler and primary budget in both processes. Start it from the
repository root, inside the machine's GPU reservation. Verify all model
shards before use. For Maya-S set `MODEL`, `ENGRAM` and `SCALES` to the
first GGUF, the separate FP8 table and its BF16 sidecar. Omit `--scales`
on Q3_K. Use new output directories for each run.

```bash
common=(--engine "$BUILD/strata" --model "$MODEL" --engram-shard "$ENGRAM"
        --scales "$SCALES" --context 1024 --prefill-slots 64 --locked-ram)
python3 -B tools/hy4_flash/smart_ab.py "${common[@]}" --collect --new 96 \
    --expert-vram 17 --out "$RUN/profile"

evaluate=(--profile "$RUN/profile/answer_counts.txt" --new 64 --prefill-hits
          --expert-vram 15.5 --warmup "$CORPUS/t6_code_refactor_diff.ids"
          --ids "$CORPUS/t1_cuda_python_code.ids" "$CORPUS/t4_russian_tech.ids"
                "$CORPUS/t5_agent_turn1.ids" "$CORPUS/t7_zh_en_bilingual.ids")
python3 -B tools/hy4_flash/smart_ab.py "${common[@]}" "${evaluate[@]}" \
    --out "$RUN/one"
# Reserve both devices before this command. Device numbers are CUDA-local.
python3 -B tools/hy4_flash/smart_ab.py "${common[@]}" "${evaluate[@]}" \
    --peer-gib 22 --out "$RUN/two"
```

Set `CORPUS` to the frozen evaluation directory or substitute your own
ID files. Omit `--locked-ram` if the lock allowance is insufficient.
Use `--prefill-slots 64` only with a prompt ring sized across all format
pools. The default 0 uses ordinary per-token staging. A ring sized from
just the first pool fails at the first larger expert. The legacy control
allocates its entire requested budget early: it can fail even when the
smart arm with the same cap fits. Reduce the budget for both arms.

- `--prefill-hits` lets the prompt ring read the smart arm's committed
  **local** slots on later prompts. It needs `--prefill-slots`. It never
  reads a spare, promotes a prompt ID or copies a peer address into the
  primary map. A first prompt still has to stage every distinct expert.
- `--collect` uses the GGUF tokenizer, its chat template and the Terminal
  Python dependencies. The six built-in tasks cover code, English,
  Russian, Chinese, reasoning and a forecast tool call. It stops at EOS.
  Supply `--ids` instead for a representative application corpus. Give one
  file per prompt, with whitespace- or comma-separated token IDs. Use a
  separate evaluation set. A short profile need not fill the cache.
- Evaluation requests a fixed output length with EOS suppressed. Each
  `DONE` prompt time includes the first output. Throughput divides the
  remaining output rows by the sum of decode seconds (`tok_s`). The hit
  ratio uses the same scored rows. `request_tok_s` counts all reply IDs
  over prompt plus decode seconds. Both exclude process startup and the
  optional warmup. The two-card control is the unchanged single-device
  legacy cache; it does not run a separate tensor-parallel engine.
- The per-arm logs and `result.json` retain timing, settings, token IDs,
  prefix reuse, routing counters and greedy equality. `exact_greedy`
  and the `totals` field include any warmup. `measured_first_difference`
  excludes it: one result per scored prompt, 1-based or null for identical
  IDs. The tool fails on partial smart routing coverage.
  `--fixture` permits sparse files for wiring checks and suppresses
  throughput and hit ratios. It cannot certify real weights.
- For an accuracy run, use a fixed profile and `--freeze`. In the default mode the CPU rounds
  the weighted miss sum to FP16. The GPU product and reduction order may
  also differ. A matching routing test is not a logit or quality guarantee.

## Runtime contract

Set `STRATA_HY4_FLASH_SMART_CACHE=1` and a positive `--expert-vram` in
GiB. Set `STRATA_HY4_FLASH_WINDOW_GRAPH=1` for eligible whole-window
graphs and `STRATA_HY4_FLASH_OFFLOAD_STATS=1` for per-request prompt and
decode counters. Do not combine with resident-only weights, the CPU
reference path, another expert-parallel executor or
the staged device loop. A route observer can require eager execution.
DFly capture has its own graph restrictions.

The following names all start with `STRATA_HY4_FLASH_`:

| Suffix | Default | Meaning |
|---|---:|---|
| `CPU_WORKERS` | 32 | Physical cores, spread over LLCs, then NUMA nodes. |
| `CPU_MISS_MAX` | 16 | Leave unset or set to 16. All current misses go to CPU. |
| `SMART_PROFILE` | empty | Whitespace triples: GGUF block, expert ID, answer count. Duplicate rows add. |
| `SMART_SAVE_PROFILE` | empty | Write observed one-row decode counts on clean shutdown. Do not profile speculative candidates. |
| `SMART_PIN_PCT` | 50 | Up to this percentage of usable slots is immutable. Zero-count experts are not seeded in a partial tier. |
| `SMART_MIN_PICKS` | 2 | Minimum decayed count for a future promotion. |
| `SMART_MOVES` | 8 | Rotating admission budget per answer row, at most one pending move per layer. |
| `SMART_CANONICAL` | 0 | Return FP32 miss rows by rank. Use the same 32-lane products, SiLU and rank-ordered FMA on hot and cold paths. |
| `SMART_INTERLEAVE` | 0 | With locked RAM on Linux, interleave the private copy over allowed NUMA nodes before first touch. A single node cannot select individual DDR channels. |
| `SMART_FREEZE` | 0 | No admissions or evictions. Without a profile this can test the all-CPU path. |
| `SMART_LOCKED_RAM` | 0 | Linux only. Extra contiguous copy, 2 MiB aligned, mlocked, then advised for THP. |
| `SMART_PEER_GIB` | 22 | Peer cap with `--hy4-peer-device 1`; otherwise leave unset. |
| `PREFILL_RESIDENT_MMQ` | 0 | With `PREFILL_OFFLOAD_MMQ` staging, read committed local smart slots on subsequent prompts. |

For a live versus frozen comparison, set `SMART_CANONICAL=1` on both sides.
For Q8_1 layers the graph sends one packed activation per token through
the mapped mailbox. The primary or peer merges all 16 ranks in order.
The canonical mode limits `SMART_MOVES` to two candidates per window
across all layers. It releases them after the last routed block. The
DMA worker checks a completion event before publishing each spare.
The rank transfer costs 6144 bytes per missed rank for a 1536-wide layer. It changes
the arithmetic from the default sm86 path. Compare full greedy IDs with
the same mode and prompt history. Leave the switch unset to roll back.

The CPU-only target `hy4_flash_smart_miss_bench 32 7` runs seven timed
42-layer synthetic passes per format, width and miss fraction, after
one warmup. Its CSV reports compressed bytes for distinct expert jobs.
The model has 41 routed layers. The synthetic test includes CPU FP16
reduction and excludes GPU handoff, promotion and routing time.

The loader warms the host weights before serving. Locked mode copies
46,459,256,832 bytes for Maya-S and needs the corresponding RAM and
memlock allowance in addition to the mapped file. THP advice is not a
guarantee that the kernel supplies huge pages. No machine settings are
changed. A nonregistered source uses a pinned bounce buffer on the DMA
thread. Registered GGUF pages can be read directly by the copy engine.

The local sm86 direct path can lend the high end of the cache to a
[grouped prompt](expert_major.md). The prefix stays in its original
slots. A partially covered layer is treated as entirely cold. The
host policy and pending replacement survive the loan. On a grouped cold
start or when the loan shrinks, the trunk copies each staged hot expert
into its assigned slot before releasing the bank. The copy stream fills
unrouted hot slots and any unpublished spare. A stream event orders those
writes before the next consumer. Returning directly to decode fills any
remaining displaced layers from the host after the prompt stream drains.

`HY4_FLASH_SMART_STATS` separates prompt device copies (`prompt_d2d_bytes`)
from initial and recovery uploads (`seed_bytes`). Check both counters in
addition to cold-bank traffic. `HY4_FLASH_SMART_LOAN` reports transition
time, scratch and free bytes. `HY4_FLASH_SMART_BUDGET` reports the actual
arena size. A requested budget is an upper bound.

The ordinary path retains two top-16 staging groups per format. Whole routed layers are split
over devices proportional to the budgets. This is not TP. The peer reads
the routed inputs and returns a weighted FP32 row via mapped memory.

The GPU owns a 512-entry int16 slot table per layer. A graph node applies
one completed patch, maps all picks and publishes a 16-bit miss mask per
row. While the GPU runs indexed hits, the AVX2+FMA pool deduplicates
misses across 1 to 8 rows, processes native weight planes and returns one
weighted FP16 row per nonempty mask. That is 3,072 bytes per row, not a
copy of each missed expert. The join still waits for the slower compute
branch. There is no wait for a promotion.

The CPU follows the selected GPU product at both quantization boundaries.
For native sm86 it uses Q8_1: 32 signed bytes rounded to nearest even,
with independently rounded FP16 scale and scaled integer sum. The CPU
widens those halves once into its existing 40-byte scratch layout, not
once per dot product. The indexed fallback keeps rule E (FP32 scale and
sum, ties away from zero). The ordinary CPU path is unchanged.
`HY4_FLASH_SMART_INIT q8_1_layers` counts layers on the native contract.

Counts halve every 100 processed rows. A rotating sample of up to 32
unpinned slots selects a victim with hysteresis. A background stream
fills a spare slot. Only after all three planes arrive does the worker
publish a 32-bit patch. The graph applies it before its next lookup; the
old slot cannot be reused before acknowledgement. A late arrival is
another CPU miss, not a stale hit. The live state tracks recent routed
windows, including candidates during verification. Use greedy, non-draft
collection for the permanent tier.

`HY4_FLASH_SMART_INIT` reports actual plane bytes, physical slots per
layer and usable capacity. `HY4_FLASH_SMART_STATS` separates seed bytes,
scheduled and committed moves, evictions, pinned hits, peer hits, unique
CPU jobs and return bytes. Peer and pinned hits can overlap. DMA totals
count acknowledged patches, not trailing unconsumed copies. The serve
log's `HY4_FLASH_OFFLOAD phase=decode` line excludes prompt traffic.

## Component measurements

EPYC 7642, Linux, 47 physical cores online, one NUMA node, 16 last-level
caches, RTX 3090, CUDA 12.8.93, sm_86. The selected 32-worker pool used
two physical cores from each LLC. The microbenchmark cloned one actual concatenated
gate/up/down expert per format into 512 distinct aligned, locked and
registered RAM positions. It varied the selected IDs and measured M=1
under concurrent H2D traffic, 120 timed repetitions after warmup. The
separate copy measurement is a CUDA event around three plane transfers
from registered RAM, not the latency of a full promotion. In the Q8_1
calibration (`q8-load`, GPU 2), 32-thread STREAM Triad was 16.45 before
and 18.66 GB/s after. These are loaded-machine measurements, not an
assumed peak bandwidth.

| Gate/up, down | Expert bytes | One CPU miss median / p90 (ms), 32 workers | H2D median / p90 (ms) | Fitted ms per miss, 8 / 16 / 24 / 32 workers |
|---|---:|---:|---:|---:|
| IQ2_XXS, IQ2_XXS | 1,824,768 | 0.1416 / 0.1592 | 0.1479 / 0.1483 | 0.1558 / 0.1361 / 0.1393 / 0.1253 |
| IQ3_XXS, IQ3_XXS | 2,709,504 | 0.1482 / 0.1633 | 0.2153 / 0.2160 | 0.2190 / 0.2415 / 0.2161 / 0.1956 |
| Q3_K, Q4_K | 3,354,624 | 0.1854 / 0.2138 | 0.2653 / 0.3068 | 0.3624 / 0.3102 / 0.2634 / 0.2293 |

The fitted marginal cost across 1, 2, 4, 8 and 16 misses favored 32
workers in all three cases. They also won all three single-miss cases.
The earlier rule E run (`loaded23`, Triad 15.68 / 15.59 GB/s) also
favored 32 in the fits, but 24 for an isolated Q3_K/Q4_K miss. In both
runs rounding the copy time divided by the 32-worker slope up gives two
picks for all three formats. This is a reuse heuristic for later requests,
not a measured optimum on generated text. Some fitted intercepts were negative;
do not extrapolate these fits to zero misses or model tokens per second.

```bash
cmake --build "$BUILD" --target hy4_flash_smart_rows_test hy4_flash_smart_policy_test \
  hy4_flash_smart_cache_test hy4_flash_smart_lane_bench
"$BUILD/hy4_flash_smart_rows_test"
"$BUILD/hy4_flash_smart_policy_test"
"$BUILD/hy4_flash_smart_cache_test" 16 16 "$SAMPLE"
"$BUILD/hy4_flash_smart_cache_test" 16 16 "$SAMPLE" peer
"$BUILD/hy4_flash_smart_lane_bench" 16 16 "$SAMPLE" 120 q8_1 > "$RUN/ms.csv"
for w in 8 16 24 32; do
  python3 "$PLAYBOOK/tools/fit_cost.py" \
    <(awk -F, -v w="$w" 'NR==1 || ($3==w && $4==1)' "$RUN/ms.csv")
done
```

The graph test changes routes on replay, varies down scales by expert,
forces live replacements and compares with a rounded all-CPU result.
Across the 16/16, 18/18, 11/12, 16/18 and 12/14 samples on one and two
cards, the worst observed relative L2 with native sm86 fell from
0.0029674 to 0.0002987 or less when the CPU started matching Q8_1.
The indexed fallback with rule E was below 0.000296. All ten device
and format combinations passed the same 0.002 limit on both products.
Compute Sanitizer on the mixed 16/18 peer case reported no memcheck
errors or leaks. The test uses synthetic routes and tiny capacities,
so neither its hit ratio nor its time is a model benchmark.

## Real Maya-S comparison

RTX 3090 24 GiB at 350 W, EPYC 7642, CUDA 12.8.93, sm_86, 25 Dec 2026.
The integration build used the direct GGUF loader, native routed product
and mixed-stride prompt staging on top of `f5c9b08a8`. Model: verified
Maya-S IQ2_S, FP8 Engram and BF16 scales. The routed weights are
actually IQ2_XXS and IQ3_XXS.
Calibration used six generated answers (96, 96, 96, 96, 96, 15 IDs).
Excluding their first outputs gave 489 rows, 320,784 picks over 41 layers,
18,129 distinct layer/expert pairs. No prompt IDs were counted. All
comparisons reused the same pre-Q8_1 profile, SHA256
`432287e8c8ca2de5c898ecd9426ad113f17c6d13c744f3191518670d2800acd2`.
Recollecting on another build need not reproduce the profile.

Context 1,024, 64 prompt slots, 15.5 GiB primary cap, 22 GiB extra
for a peer. The smart arm used locked RAM, 32 workers, window graphs,
50% pinned, two picks and eight moves. The control used ordinary offload.
Same tokenizer and fixed prompt IDs in both arms. The unscored warmup was
`t6_code_refactor_diff`. The scored prompts were `t1_cuda_python_code`,
`t4_russian_tech`, `t5_agent_turn1`, `t7_zh_en_bilingual`, in that order.
Each generated 64 IDs, ignoring EOS. Hit rate and decode throughput use
252 rows (165,312 picks); whole requests use 256 outputs. These are
single paired runs on a shared machine. Do not compare different runs as
if only the number of devices changed. Equality here is over the first
64 IDs, not necessarily complete answers. Some outputs were still in
the thinking phase. The code prompt started with the same three IDs
(3061, 1265, 3145) in both arms. That is a smoke check, not an oracle.

### Native Q8_1 and prompt reuse

The final engine (`574cbad16` integrated with the loader and sm86 product)
used Q8_1 on all 41 routed layers. Each pair starts two separate processes
with the same primary cap. The ordinary path takes no peer. Comparing it
to two cards measures the complete configuration, not the benefit of
adding only the CPU lane at fixed total VRAM.

| Run | Hits / 165,312 | Hit % | Decode tok/s | Slowest reply tok/s | Prompt s | Decode s | Request tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPU 2, ordinary | 131,994 | 79.85 | 14.43 | 13.96 | 13.02 | 17.46 | 8.40 |
| GPUs 2, 3, smart | 160,012 | 96.79 | 49.55 | 47.73 | 13.88 | 5.09 | 13.50 |

On GPUs 2 and 3 the smart arm held 39.91 GB of planes across 20 local
and 21 peer layers. Scored expert H2D was 68.84 GB during prompt processing
and 1.11 GB during decode, versus 61.13 and 71.73 GB on GPU 2 alone.
Expert host initialization was 3.07 s off, 26.73 s on. Triad was
17.44 / 19.58 GB/s. Greedy matched for t1 and t4; t5 and t7 first
differed at outputs 41 and 3. Q8_1 reduced component error but did not
make the two engines identical.

One additional pair on GPU 2 alone (`real-q8-one-primary`) failed the
timing check. Triad fell from 11.56 to 10.72 GB/s (7.27%, limit 3%).
The counts are still useful: 131,994 / 165,312 ordinary hits vs
117,214 / 165,312 smart hits (70.90%), with 71.73 vs 4.06 GB of decode
expert transfers. Only t5 differed, starting at output 41. The four
GPU 1 reservation attempts for this build expired before launch. There
is no valid final single-card timing; do not substitute the earlier
rule E speed for Q8_1.

The counters include real replacements. Including warmup, the single
GPU 2 run committed 2,266 promotions (all replacements) and returned
38,664,192 bytes of CPU sums. The two-card run committed 642 promotions
(403 replacements) and returned 14,828,544 bytes of CPU sums. These
exclude peer FP32 rows and transfers in the other direction.

This is a short throughput comparison, not a 256K run, a teacher-forced
quality gate, a speculative acceptance benchmark or evidence of bit parity.
Keep the feature opt-in. Unset the smart cache switch to go back to ordinary
offload. No driver, power, CPU-online or memory-policy changes are needed.

### Initial split and prompt reuse

These measurements precede CPU Q8_1 matching. All three runs used the
same profile and rule E for misses. On the two-card row the control used
only GPU 2. The smart arm used GPU 2 plus GPU 3. Values are off / on.

| Run | Triad before / after, GB/s | Hits, % | Decode tok/s | Prompt s | Decode s | Request tok/s |
|---|---:|---:|---:|---:|---:|---:|
| One card, initial | 16.26 / 16.04 | 79.85 / 71.13 | 11.57 / 23.39 | 15.74 / 35.11 | 21.78 / 10.78 | 6.82 / 5.58 |
| Two cards, initial | 15.31 / 17.33 | 79.85 / 96.82 | 10.94 / 48.17 | 13.96 / 22.84 | 23.03 / 5.23 | 6.92 / 9.12 |
| One card, prompt reuse | 18.03 / 17.81 | 79.85 / 71.13 | 14.53 / 17.95 | 13.90 / 13.77 | 17.34 / 14.04 | 8.19 / 9.21 |

The one-card arena held 16.33 GB of planes (7,339 usable slots, 3,649
pinned); the pair held 39.91 GB (18,034 usable, 17,520 initially filled,
9,017 pinned). Decode expert copies fell from 71.73 GB to 4.07 GB on one
card and to 1.10 GB on two. But the initial smart version restaged all
prompt weights, 111.88 GB versus 61.13 GB in the control. Reusing primary
slots cut that to 63.65 GB on one card without changing any output ID
or decode hit count versus the earlier smart arm. Locked expert setup
alone took 54.34 s vs 2.94 s in the initial one-card pair, outside the
timed requests.

In all three comparisons t1 and t4 matched control. First differences
were t5 output 41, t7 output 4 on one card and t5 output 41, t7 output 3
on two. These are not lossless results. The two arms then follow different
routes, so the hit ratios need not be over identical continuations.
