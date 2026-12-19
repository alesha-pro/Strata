# Glimmer runner

Build the standalone CMake project one level above this directory. Keep
`tp_probe` beside `glimmer_runner` for peer access detection. CUDA ordinals
refer to the devices visible to the process.

## Plan mode

Run `build/glimmer_runner MODEL_ROOT PLAN.txt`. Each non-comment line is
`topology mode precision wire max_tokens token_file`. Whitespace separates
the fields. The token file contains integer IDs as a flat JSON array or
whitespace-separated text. Example plans for each device count follow.

```text
1 graph a8 fp32 1024 input.json
2 graph mix bf16 1024 input.json
4 graph mix bf16 1024 input.json
```

For multi-GPU plans set `GLIMMER_DRAFT_TP=2`. The equivalent single-case
invocation is `build/glimmer_runner MODEL_ROOT 1 graph a8 fp32 1024 input.json`.
Use `serial` instead of `graph` for single-token target decoding. Plan mode
keeps its original minimum of two output tokens. In both modes the graph
captures one round per device and may be recaptured as the context grows.

## Resident mode

```sh
build/glimmer_runner MODEL_ROOT --serve-stdio --gpus 1 --capacity 12288
```

The runner first verifies and packs the weights, then emits a JSON ready
record. Send a single object per line on stdin. For example, the following
is a transport check with a beginning-of-text token. Use the Python
frontend for chat formatting.

```json
{"ids":[200000],"max_tokens":16}
```

Every response is a JSON line. A successful line includes the generated
`ids`, input length `n`, `setup_s`, `pp_s`, decode `seconds`, `rounds`,
`ms` per round, `tok_s`, and total `wall_s`. Decode timing excludes the
first token. Statistics exclude the initial weight load. Invalid input
returns an error object. An inference failure exits the process. Diagnostics
go to stderr. Close stdin to release all ranks.

Use 1 to 16384 output tokens. Input length plus the output budget plus
16 speculative slots must fit the configured capacity (32 to 32768).
Supply the full history for each request. The model stays in memory and
the sequence starts from position zero each time. The Python server
serializes requests and does not implement batching or prefix reuse.

## Optional projection

Both modes accept `--cvec FILE.gguf`, `--cvec-scale 1.0` and
`--cvec-layers 1:51`. Their environment equivalents are `GLIMMER_CVEC`,
`GLIMMER_CVEC_SCALE` and `GLIMMER_CVEC_LAYERS`. Explicit flags take
precedence. Settings stay fixed for the life of the process.

Use a little-endian GGUF v3 controlvector with 32-byte alignment and
51 contiguous F32 vectors of length 6656 named `direction.1` through
`direction.51`. The loader requires the architecture and layer count,
checks the optional model hint (`muse-glimmer`) and accepts string or
uint32 metadata. NCV1 files are unsupported.

The block index is zero-based. The inclusive range starts at index 1
(the second block). The host normalizes each direction once. For each
selected block the GPU computes `h -= scale * dot(h, v) * v` in FP32,
rounds to the BF16 residual format and recomputes the next normalized
input and quantization before the draft taps or final head. Each rank
uses the replicated residual after the existing sum. No extra transfer
is needed. With no vector or zero scale, no projection kernel is captured.

## SM80 build and mapped-host transport checks

The default CUDA target remains SM86. To build for SM80, configure with
`-DCMAKE_CUDA_ARCHITECTURES=80`; this compiles the existing kernels for that
architecture without changing their numerical references or tolerances.

On GPUs without peer access, the runner already selects the mapped-host
transport. The direct-peer `tp_probe 0 1` can report unsupported peer access
on such hardware; that result does not qualify the mapped-host path.
Run the existing two-rank mapped-host checks explicitly with:

```sh
build/test_block_de /tmp/unused /tmp/unused host2
```

This mode exposes the existing `Bench(2, false).run()` checks, does not open
model weights, and does not attempt a four-GPU test. The original `tp2`
mode retains its direct-peer requirement. A passing component test does not
establish full-model correctness, throughput, or supported context length.
