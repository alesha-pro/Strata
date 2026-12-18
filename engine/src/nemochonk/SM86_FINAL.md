# Nano 95B-A7B on one to four RTX 3090s

These are opt-in presets for the official Nano preview safetensors and Tekken
tokenizer. They target 24 GiB Ampere cards, CUDA 12.6 and an 8,704-token
context. Dense matrices are packed at load time. The checkpoint is not changed.

## Build and inputs

Run the following in Bash from the repository root. Set `WEIGHTS` to the
checkpoint directory containing `params.json` and `tekken.json`. On one or
two cards, set `HOT` to a routing profile made from representative prompts.
The profile affects both throughput and the exact greedy output.

```bash
src=engine/src/nemochonk
build=build/nano-sm86
cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DNEMOCHONK_PTXAS_VERBOSE=ON
cmake --build "$build" -j16
bin="$build/strata-nemochonk"
: "${WEIGHTS:?Set WEIGHTS to the Nano checkpoint directory}"
common=(--model "$WEIGHTS" --ctx 8704 --dense-quant q6all --stable --tp-wy 1)
question=(--chat "Compute gcd(84,30). Reply with just the integer." --gen 256)
split=(--placement split --split-fast --cpu-q8 --cpu-threads 24
       --chunk 256 --stage-min 128 --stage-batch 4 --vram-reserve-gb 0.50
       --tp-mx-q8 0 --route-packet --split-early-cpu)
live=(--cache-warm 64 --cache-budget 16)
```

To make a profile, use an idle card and a separate output file for each
sample. Repeat the trace command with your own tasks and merge their counts.
Do not trace while timing.

```bash
CUDA_VISIBLE_DEVICES=0 "$bin" "${common[@]}" "${split[@]}" --gpus 1 \
  --fixed-slots 203 --mtp 1 --mtp-depth 3 --freeze-cache \
  --route-trace routes.1 --chat "Implement and test a stable priority queue." --gen 256
python3 "$src/nc_profile.py" routes.1 > hot
export HOT="$PWD/hot"
```

## Launch

Pick one command after the setup block. Adjust the visible device list to
select idle cards. Fixed capacity is a requirement, not an automatic
fallback. The half-GiB reservation is tight. If allocation fails, reduce
the slot counts and recheck quality. The reservation is checked at
placement. Driver allocations and host registration can leave less than
512 MiB free after loading. Keep the companion `nc_tp_probe`
executable next to the CLI. The four-card fast path uses direct peer access.

### One card, CPU offload

```bash
CUDA_VISIBLE_DEVICES=0 "$bin" "${common[@]}" "${split[@]}" --gpus 1 \
  --expert-profile "${HOT:?Set HOT to the routing profile}" --fixed-slots 203 \
  --mtp 1 --mtp-depth 3 --mtp-floor 0.65 "${live[@]}" "${question[@]}"
```

### Two cards, CPU offload with a resident draft

```bash
CUDA_VISIBLE_DEVICES=0,1 "$bin" "${common[@]}" "${split[@]}" --gpus 2 \
  --expert-profile "${HOT:?Set HOT to the routing profile}" \
  --fixed-slots 442 --last-slots 456 --draft-slots 512 \
  --mtp 1 --mtp-depth 3 --mtp-floor 0.50 --cache-warm 64 --cache-budget 4 \
  "${question[@]}"
```

For reproducible placement or a smaller host-memory footprint, replace
`--cache-warm 64 --cache-budget 4` with `--freeze-cache`. On two cards,
the four-swap budget reached 165.97 tokens/s on a first arithmetic request
and 173.48 on repeat. The three longer code, prose and return-to-code
generations reached 143.20, 142.08 and 143.96. For a repeated 2,048-token
prompt, time to first token fell from 1.63 s frozen to 1.13 s live, with
little change in generation speed (157.08 vs 157.35 tokens/s).

### Three cards, resident split

```bash
CUDA_VISIBLE_DEVICES=0,1,2 CUDA_SCALE_LAUNCH_QUEUES=4x \
  "$bin" "${common[@]}" --gpus 3 --placement split --split-fast \
  --chunk 1024 --tp-mx-q8 0 --graphs --split-pipe --cpu-threads 1 \
  --mtp 1 --mtp-depth 3 --freeze-cache "${question[@]}"
```

### Four cards, tensor parallel

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 "$bin" "${common[@]}" --gpus 4 --placement tp4 \
  --graphs --chunk 2048 --tp-replicate-shared 1 --tp-local 1 --tp-stripes 16 \
  --tp-rsag 1 --tp-wire fp32 --tp-pp-bf16 1 --tp-mx-q8 1 --tp-pack 1 \
  --tp-parallel 1 --tp-wide 1 --tp-wide-verify 1 --cpu-threads 1 \
  --mtp 1 --mtp-drafts 3 --freeze-cache "${question[@]}"
```

## Choosing the policy

- **Base:** replace all MTP arguments, including `--draft-slots`, with
  `--mtp 0`. A zero floor with MTP enabled requests fixed depth.
- **Live cache:** the examples use 16 admissions on one card and four on
  two cards. Use the smaller budget to reduce transfer traffic. The budget covers
  a complete draft and verify step, not each output token. Each partial
  layer needs one spare slot, in addition to its advertised residents.
  A movable layer also needs all its expert weights in host RAM. Allow
  about 46.2 GiB for host expert data alone on a single card with MTP.
- **Prompt staging:** two four-expert slabs use 25.5 MiB per card. The
  64-swap limit applies to each layer and staged chunk, not each slab.
  Chunks below 128 rows do not warm from the GPU. Reusing the cache does
  not imply reusing the previous KV state.
- **Exact checks:** use `--freeze-cache` on both sides and keep the profile,
  staging, chunk size and trunk placement fixed. A live swap changes which
  processor evaluates an expert. Exact IDs are not guaranteed with swaps.
  Never combine mutable placement and `--reclaim-prefill`. The optional
  borrowed arena is separate from the fixed capacities shown here.
- **Timing:** replace `"${question[@]}"` with
  `--bench --pp 512,2048,8192 --tg 128 --repeats 2` for a CLI sweep.
  The CLI can finish a speculative window past the requested count. Use
  actual emitted counts and distinguish first requests from repeats.

## Measured trade-offs

On one RTX 3090 with a calibrated profile, budget 16 and a 0.65 floor,
a 66-token arithmetic question reached 75.78 generated tokens/s on first
use and 103.70 on repeat. Three consecutive 512-token generations on code,
prose and code again reached 94.85, 95.97 and 98.99 tokens/s. These are
individual observations, not a guaranteed minimum.

On three resident cards a fixed depth of three reached 187.60 generated
tokens/s after a 512-token prompt on repeat. Four-way TP reached 346.27
tokens/s at the same length across two primed runs. Both rates exclude
prefill. The optional 0.50 floor improved the four-card 2,048-token case,
but lost at 512 and 8,192. Use fixed depth unless a local comparison
shows a benefit.

## Validation

```bash
CUDA_VISIBLE_DEVICES=0,1 "$build/nc_unit_test"
CUDA_VISIBLE_DEVICES=0 "$build/nc_unit_test" --split-refill "$WEIGHTS" "$HOT"
CUDA_VISIBLE_DEVICES=0 "$build/nc_unit_test" --split-live "$WEIGHTS" "$HOT"
```

The optional checkpoint tests exercise two prefill and decode transitions,
compare fixed and borrowed slots, compare conventional and mapped routes with
the same staged warmup, and check asynchronous admission with real weights.
