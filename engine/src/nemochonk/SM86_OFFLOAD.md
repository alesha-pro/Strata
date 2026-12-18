# Nano on one to three Ampere cards

Use the official 95B Nano preview safetensors and the standalone CUDA 12.6
build in [SM86_WAVE4.md](SM86_WAVE4.md). The new split implementation is
opt-in. Keep the GPU reservation and idle checks in the launch wrapper on a
shared rig. Check capacity again after changing the context or chunk size.

## Settings

Use `--placement split --split-fast --stable --dense-quant q6all --tp-mx-q8 0 --tp-wy 1 --ctx 8704 --chunk 1024`.
Choose `--mtp 0` for Base or `--mtp 1 --mtp-depth 3` for verification with three
drafts. The official routed latent and intermediate dimensions are 768 and
4096. Each of the 28 trunk MoEs has 512 experts, each 3,342,336 bytes.
The draft adds one more MoE on the final device.

| RTX 3090 cards | Other flags for the paired comparison |
|---|---|
| One | `--gpus 1 --fixed-slots 183 --cpu-threads 24 --cpu-q8 --expert-profile hot` |
| Two | `--gpus 2 --fixed-slots 400 --cpu-threads 24 --cpu-q8 --expert-profile hot` |
| Three | `--gpus 3 --graphs --split-pipe --cpu-threads 1` |
| Three, limited expert storage | `--gpus 3 --vram-experts-gb 11 --fixed-slots 350 --cpu-threads 24 --cpu-q8 --expert-profile hot` |

Add `--model "$WEIGHTS" --gen 128 --chat "Compute gcd(84,30)."` or
`--bench --pp 512,2048,8192 --tg 128 --repeats 2`. The CLI benchmark finishes
the last draft batch and prints the actual count. The paired run driver
reduces the draft depth at the boundary for exactly 128 tokens.

Fixed slots require sufficient free memory on each GPU. Omitting the flag
lets each stage fill available memory after allocating shared weights and
scratch. This can give Base and MTP different placements and different
answers. Preserve the same counts and profile when checking exactness.
Dense Q6 and Q8 packing happens at load time. Only the Q6 all-matrix
preset in the tested combinations was qualified for split execution.

## Expert placement

A profile ranks experts by frequency within each partial layer. A tie
keeps ascending expert ID. Without a profile, the first IDs are resident.
A fully resident layer always keeps expert ID equal to slot ID. CPU Q8 packs
each 32-value activation block on AVX2 machines. Repeated hits share a
weight read across up to eight rows. The CPU lane starts before the masked
GPU work runs. With no misses, the partial path skips the latent copy and
CPU work, though it still reads the router. Full residency allows graph
replay and prefill overlap across the three consecutive block ranges.

To obtain a new profile, add `--route-trace routes.1` to a partial run,
leave `--expert-profile` out, and repeat with separate file names and
representative prompts. Include MTP in the corpus to profile its extra
layer. Tracing writes all top-k IDs for partial layers and can affect timing.

```sh
python3 nc_profile.py routes.1 routes.2 > hot
```

Each output line holds a checkpoint layer prefix and 512 integer counts.
Missing layers keep the default order. Changing this file changes the
CPU/GPU arithmetic mix. Repeat the full quality checks after recalibration.

## Early CPU dispatch and optional lookahead

For partial placement add `--split-early-cpu` to the split-fast commands.
Keep shortcut overlap enabled. For one to four trunk rows a single kernel
publishes the real IDs, weights and needed input to mapped pinned memory.
The host waits once, groups just the misses in ascending expert order,
then starts the existing CPU pool. A single all-hot row skips the latent
transfer unless an admission may change the map at the router fence.
The same packet handles a partial draft layer, but only trunk layers emit
hints. Full layers and larger prefill batches are unchanged. Omit both
`--route-packet` and `--split-early-cpu` for the original dispatch.

On the fixed 66-token warehouse request with 24 CPU threads and Q6 all,
two mirrored Base trials on RTX 3090 measured 50.78 to 52.34 tokens/s
with 183 slots on one device and 103.87 to 106.68 with 400 on two.
These are short workload-specific measurements, not service projections.
Neither speculative DMA nor speculative CPU warming is enabled.

An embedding application can also set `NcEngineOpts::hint_sink` and
`hint_context` with `split_early_cpu=true`. Choose `hint_ahead=1` or
`2`. A null sink does no future projection. The callback runs on the
submitting host thread while this layer can be busy. Copy the borrowed
`NcExpertHint` if needed and return without blocking or reentering the
engine. It names the target trunk MoE ordinal (0..27), distance, row within
the batch and ten IDs ordered by the target's bias-adjusted score.
`confidence` is the normalized sigmoid mass on that list, not a calibrated
probability. Cross-device edges and nonexistent targets emit nothing.

Use hints only to prioritize already planned cache work. Expire them at
the target visit or end of this pass, including discarded verification
rows. Never edit a resident map in the callback. Recheck residency and
the real router before consumption. The engine does not move experts,
change arithmetic or replace the actual route based on a prediction.

## Longer prompts

For resident three-card runs set `CUDA_SCALE_LAUNCH_QUEUES=4x` in the process
environment before CUDA starts. With `--graphs --split-pipe` and the 1024-row
chunk, Nsight showed concurrent kernels on all three cards during the 8192-token
prefill. With default submission queues the third card did not overlap the
other two in the same trace. The larger queue passed the same full-logit and
greedy checks.

For prompt-heavy offload replace `--chunk 1024` with `--chunk 4096 --stage-min 512`
and change `--fixed-slots` to 155 on one card, 360 on two or 350 with the
11 GiB expert cap on three. Keep the calibrated profile, 24 CPU threads and
`--cpu-q8`. The cold experts needed by the chunk cross PCIe once per distinct
expert, then the GPU runs those rows. This trades VRAM for faster long-prompt
processing. On one card, the p8192 Base repeat measured 1539 prompt tokens/s
and 56.69 generated tokens/s, versus 379 and 67.94 with the 1024-row CPU
configuration. The additional memory pressure makes the CPU configuration
a better choice for long generation or short questions.

## Live cache (optional, split-fast only)

Use the paired partial-placement settings above. Add the options below
independently, or combine them. They default to zero.

| Option | Behavior |
|---|---|
| `--stage-min 512 --cache-warm 64` | Replace up to 64 residents per layer per staged chunk from the existing device slabs. |
| `--cache-budget 4` | Allow up to four async admissions per Base step or MTP draft plus verify cycle. Range 0..28. |
| `--freeze-cache` | Turn off both policies, the older `--stage-warm` and legacy `--promote`. Keep the selected prefill path. |

Use `--cpu-q8` for fast misses. The map starts from `--expert-profile`.
Prefill counts accumulate within a multi-chunk prompt. An incoming expert
must beat its victim by at least two heat units. With async enabled, recent
decode accesses also count against eviction. Only staged chunks can warm
the cache. There is no post-prefill copy pass. The inline device copies
still use bandwidth. Keep `--stage-min` the same in both arms of a test.
Do not combine these options with the old `--stage-warm` policy.

Decode counts halve every 128 routed rows per layer, including speculative
rows. A candidate needs at least two accesses and more heat than an eligible
resident, with recency breaking ties. Copy opportunities rotate across the
model. The CPU still evaluates the miss. A dedicated copy stream writes an
unmapped slot from registered host weights. The next router fence retires
earlier readers. If the copy event is ready, publish the new mapping before
dispatch and reuse the retired slot as scratch. Otherwise keep the old map.
The policy never waits for an admission to finish on the decode path.

Plan host memory for a copy of every expert in each movable layer. Async
mode also needs one extra physical slot (3.1875 MiB) per partial layer,
including the draft if present. `--fixed-slots` counts usable residents,
not scratch. Auto placement budgets the spare before allocating. Fully
resident layers retain identity placement. Cache state survives KV reset;
start a fresh process to restore the initial profile.

Stable reduction alone does not guarantee repeatable generation when the
GPU/CPU arithmetic mix changes. Freeze both sides, fix the same slot count
and profile, and match the staging threshold and chunk size for ID checks.
Statistics separate `cache_d2d`, `cache_submits` and `cache_commits`.
The last submission in a request may first become visible in the next.

## Controls and rollback

For staging experiments, `--stage-min 512` registers the cold host arena
and uses two 48-expert slabs per device. Large chunks consume more scratch
and may require fewer slots. Adding `--stage-warm 64` can replace up to
64 low-frequency residents per MoE per chunk by device copies. This option
changes placement even with stable reduction. Leave both options off in
the paired configuration. This branch accepts chunks up to 4096.

The older split path remains available with `--placement split --stable`
and the default BF16 weights. Remove split-specific flags to return to it.
For four-way TP, use the separate Wave 4 instructions.
