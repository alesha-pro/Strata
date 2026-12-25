# Hy4 CUDA profiling and independent requests

## CUDA stages

Add `--hy41-profile-json run.json` to a Hy4 run. Alternatively
`STRATA_HY41_PROFILE=1` writes `hy41-profile.json` in the current directory.
Use a fresh destination. The file is replaced on each report and contains
cumulative totals for this process. With neither option the engine records
no timing events for this feature.

Run `python3 tools/hy4_flash/profile_table.py run.json --rows 8` for a table.
Add `--after previous.json` to measure only the work since an earlier
saved report from the same process. The width counts rows in a forward pass.
Proposal width counts drafts.
Use `STRATA_HY4_FLASH_DFLY_K_SEQ=0` for single-row target verification,
or fixed K=7 with suffix disabled for eight-row verification. The final
window can be shorter. To compare with ordinary execution disable
`STRATA_HY4_FLASH_GRAPHS`, `STRATA_HY4_FLASH_DFLY_GRAPH` and
`STRATA_HY4_FLASH_DFLY_PROPOSAL_GRAPH` by setting them to zero.
Some peer kernels use their own local graphs even in this configuration.

- CUDA events time stream intervals. Events in captured graphs are read
  after execution. Initial graph launches and replays have separate rows.
  A proposal interval around capture also includes submission delay.
- Elapsed time includes stream dependencies. Windows may overlap. The
  decode peer interval includes the wait for contributions from other
  ranks. The nested expert interval measures the primary rank. CPU lane
  time is host wall time for masked work. Avoid summing these intervals.
- Rates use estimated logical operations or payload sizes only where
  available. The denominators are 142 dense FP16 TFLOP/s, 936 GB/s of
  device bandwidth and 31.508 GB/s per PCIe 4 x16 direction. Rates do not
  measure hardware counters. Graph replay uses workload estimates from
  capture, including the original attention length. The output is intended
  for RTX 3090. Use ordinary unprofiled runs for production throughput.

## Pinned sessions

For serial text requests set `STRATA_HY41_SESSION_SLOTS=2` through `4`
before starting `--serve`. The count includes the live session. Host
allocations are made before READY. Check `HY41_SESSIONS` for their size.
Mapped DSA pages change owners when a request is restored. Each parked
slot needs its own host DSA backing. The device images use pinned RAM and
include the sliding ring and aligned index pools. A non-tiered DSA cache
also transfers its latent and rotary rows. One pinned image is reserved
for exchanges. The standard cache remains available at zero or one slot.

Use ordinary `GEN` with `cache_prompt=1 ckpt=1`. Exact token comparison
determines the longest safe prefix. Reuse is rounded down to a complete
index group and leaves the last prompt row for logits. This reconstructs
the final intra-token streams and any incomplete pool. Old ring positions
cannot be rewound after overwrite. `HY41_SESSION swap_ms` measures the
exchange only. `continue_rng=1` requests the previous host sampler state
on a full matching saved prefix. Normally each request starts its own RNG.
Pinned sessions support target-only and DFly generation. Native MTP is
excluded.

## Concurrent text decode

Run `python3 tools/hy4_flash/slot_http.py --slots 8 -- <engine command including --serve>`.
It prints the loopback URL. Send POST requests to `/tokens` with JSON
`{"ids":[1,2,3],"max_tokens":16}`. The response contains one JSON
object per line with an `event` field. T carries a token ID and DONE ends
the stream. This local token API uses greedy decoding. It does not add a
tokenizer or OpenAI chat serialization.

The bridge sets `STRATA_HY41_BATCH_SLOTS` to enable multiplexing at 2 to
16 slots. At one slot it uses standard GEN for snapshot testing. Direct
engine clients use `SLOT <number> GEN <count> temperature=0 <comma-separated ids>`
and receive events prefixed with the same SLOT number. Use unique IDs.
The worker accepts ordinary GEN references before the first SLOT line.
The first SLOT switches it to multiplexed requests for the rest of its lifetime.
The batch mode admits fresh prompts between decode steps, supports
independent stop conditions and uses the host sampler. Prompt ingestion is
serial. Live rows share projections, experts and the output head. The
current decode kernels process up to eight rows per pass. A singleton
resumes DFly when available. More slots require additional KV and index
allocations. Use a context size that fits all active requests. Snapshot
reuse, MTP, external drafters and GPU sampling are separate modes.

For validation import `session_probe.switch(port, ids, depth)` with at least
depth + 128 corpus IDs. It compares the 128 generated IDs after A, B, A
with a live A continuation using the same 128 additional prompt tokens.
`session_probe.batch(port, ids)` compares concurrent streams with their
own singleton results. Its decode interval runs from first observed token
until all replies complete, including any straggling prompt work.

To check the exchange independently of the model, build the optional
`hy41_session_test` target. Run it on one GPU with no arguments for
tiered DSA, or with `linear` for device-only DSA. This test checks sentinel
words in all layers and the index and sampler state after repeated swaps and
LRU eviction. Its synthetic exchange time excludes prompt work and HTTP.

For an optional parallel upload on a peer team set
`STRATA_HY41_EP_STAGE_THREADS` to 1 through 32. It packs expert planes
in a reusable pinned buffer before copying them. The default is unchanged.

`session_probe.batch` also reports `all_admitted_tps`. This interval begins
at the last first token. It is omitted (null) if any second token was
already emitted by then. `session_probe.transition` checks two unequal
request lengths against singleton references with DFly enabled.

For tiered DSA prompts, `STRATA_HY41_SESSION_STAGE=1` lets attention read a
long prompt from a device buffer in place of repeated mapped-host reads.
It first uses the unwrapped recent ring, then stages one layer per chunk.
The extra device allocation at 262144 positions is 168 MiB for Q8. It
does not replace the expert-major prefill path. In the profiler, `dsa_h2d`
is nested in `dsa_gather`. `moe_ep2` and `moe_ep4` measure the team including
exchange and use the aggregate FP16 peak across two or four devices.

When batch slots are enabled, Strata's terminal server can use its existing
text protocol as well. The engine announces `INFO batch_slots=N` and
accepts `BGEN <slot> <count> ...` with slot numbers from zero through N-1.
Admission sends T, DONE and BADM. A continuing slot receives BT and BDONE.
`BSTOP <slot>` cancels that stream. Ordinary GEN is available again after
these slots drain. Switching back to GEN clears the shared prefix. Use
`session_probe.control` to check cancellation and the return to GEN.

## Reproduce the probes

Pass a corpus of space- or comma-separated token IDs and the full engine
command after `--`. Redirect stdout to a file to retain the JSON lines.
The worker diagnostics go to stderr.

```sh
python3 tools/hy4_flash/session_probe.py --mode snap --ids corpus.ids --depth 131072 -- \
  build/strata --serve --context 262144 --model "$MODEL" --hy41-direct --hy41-scales "$SCALES"
python3 tools/hy4_flash/session_probe.py --mode batch --ids corpus.ids --slots 16 -- \
  build/strata --serve --context 8192 --model "$MODEL" --hy41-direct --hy41-scales "$SCALES"
```

The commands inherit the placement and Engram shard from the environment.
Add `--transition` before `--` and the DFly options to the worker command
to test reactivation when one request finishes first.
Use `--resume-k 1` to cap the surviving request at one neural draft.
Both the native and HTTP requests accept `dfly_max` (1 through the worker
limit) and `dfly_window` (fixed or confidence). These settings follow the
request when other slots finish. Suffix copies have a separate limit.

For ragged groups, `STRATA_HY4_FLASH_VERIFY_PQ_MERGED=1` can share the
key and value head matrix products across rows. Each row still uses its
own KV storage, selection and position. Test with
`hy4_flash_attention_window_parity` to compare these products against
independent rows for widths one through eight.

Set `STRATA_HY41_SESSION_STAGE=2` to use the union of selected absolute
positions on short sparse continuations (17 to 256 rows). This retains
the device buffer, adds a one-bit map per position and skips repeated
host reads for overlapping selections. It uses the same prefix, recent
ring and rollback guard as decode. Longer prompts use mode 1. The CUDA
test checks repeated, padded, cold and ring-boundary positions. The
`dsa_selected` profile interval includes the map construction. Its byte
count depends on the selected positions and is omitted.
