# Glimmer runner

Build the standalone CMake project one level above this directory. Keep
`tp_probe` beside `glimmer_runner` for peer access detection. CUDA ordinals
refer to the devices visible to the process.

## Native mixed GGUF (optional)

Select `-DGLIMMER_GGUF=ON` and use the full Strata tree: the reader and
quantization tables come from `engine/include/strata`. This backend
targets the 52-layer Muse Glimmer 1.5 30B GSQ-RCO files and the matching
Q4_K DFlash-2 draft, not arbitrary GGUF architectures.

```sh
cmake -S engine/src/glimmer15 -B build -DCMAKE_BUILD_TYPE=Release \
  -DNVCC="$CUDA_ROOT/bin/nvcc" -DGLIMMER_GGUF=ON
cmake --build build --target runner -j8
build/glimmer_runner "$MODEL_ROOT" 1 graph a16 fp32 128 ids.json \
  --gguf "$TARGET" --draft-gguf "$DRAFT"
python engine/src/glimmer15/glimmer_serve.py serve --model-dir "$MODEL_ROOT" \
  --runner build/glimmer_runner --gguf "$TARGET" --draft-gguf "$DRAFT"
```

The loader reorders each matrix into tiles of 8 rows by 256 columns. The
codes and their total size do not change. The kernels quantize the BF16
inputs to 8 bits with one scale per 256 columns, whatever precision the
plan names. Token embeddings live in mapped pinned host memory by default.
Each rank has its own copy. Pass `--gpu-embed` to store them on the GPU.

| Option | Effect |
| --- | --- |
| `--max-ctx N` | Context up to 262144. The KV cache is allocated in full at startup. |
| `--kv-type q4`, `int8`, `auto` | Global KV cache. With GGUF weights `int8` (the default) takes 6968 bytes per token on one GPU, and `q4` stores the values in 4 bits, 5512 bytes. Packed INT4 defaults to its own `q4` format, 4160 bytes. |
| `--vram-budget 12G` | Pick the KV type and prefill width that fit in 96% of the budget on each GPU, or fail before loading. |
| `--no-draft` | Run the target alone in server mode. |

One RTX 3090 processed 260656 input tokens with IQ3_XXS and no draft in
11760 MiB of process memory (`--vram-budget 12G`), and with the draft in
14104 MiB (`--vram-budget 16G`).

Attention multiplies the 8-bit cache with INT8 tensor cores and never expands
it to BF16. All projection, attention and norm kernels return the same bits
for a row whatever the number of rows in the launch. Greedy text is therefore
the same with and without the draft, and a fixed seed repeats whatever the
state of the prefix cache. Results still depend on the number of GPUs, because
partial sums are rounded for the exchange.

Omit `--draft-gguf` to use `MODEL_ROOT/packed-int4-assistant` in graph
mode. A serial-only plan does not load either draft. The HTTP frontend
uses the official tokenizer, chat template and optional vision tower
from `MODEL_ROOT/packed-int4`. It does not load a GGUF projector.
The image path and the control-vector options are unchanged.

For the numerical test, add `-DGLIMMER_LLAMA_ROOT=/path/to/llama.cpp`
at configure time. This tree must have a matching `build/bin/libggml-base.so`
with Q2_0 support. Build the `gguf_parity` target and run
`CUDA_VISIBLE_DEVICES=0 build/check_gguf`. The test compares the 15
projection formats with ggml at M=1 through 16, 64 and 128, with the
half-block offset of TP4 down projections. It also runs four ranks on the
visible devices, which they share if there are fewer: the exchanges and the
fused norm, and an LM head of four shards with 50512 rows. `test_attention`
compares 8-bit attention with a double-precision reference. The inference
binary itself does not link llama.cpp or ggml.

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
go to stderr. Send a line containing `QUIT` between requests or close stdin to release all ranks.

Use 1 to 16384 output tokens. Input length plus the output budget plus
16 speculative slots must fit the configured capacity. Use `--capacity`
or `--max-context` (32 to 262144, default 12288). Above 32768 the runner uses
the tiled global attention fallback and checks free VRAM on each device
before allocating the split workspace. If startup fails, choose a smaller
capacity. A single RTX 3090 ran a 36864-token input at capacity 65536.
This checks allocation and execution, not long-context answer quality.

For packed INT4 on one rank with the default 512-row prefill and 256-token chunks, global KV
uses 4160 bytes per capacity slot (13 layers, two heads, K and V, 80 bytes
each). The attention workspace uses 8519680 bytes per split (512 rows, 32
heads, 520 bytes per partial), with `ceil(max(capacity, 2432) / 256)` splits.
At capacities up to 32768 the decoded K/V buffers also use 1024 bytes per slot.
The prompt ID buffer adds four bytes per slot. These figures exclude the
weights, fixed rings, other scratch, graphs and the optional image encoder.

Supply the full history for each request. The runner compares token IDs
with the previous prompt and restores the longest common prefix. At least
one input token always runs to recover next-token logits. Global target KV
stays in device memory. Local target and draft KV use different rings.
The runner copies completed prompt windows to host RAM before they wrap,
then restores the last 2048 rows ending at the match. It excludes speculative
and generated rows. Host storage grows in 2048-token pages up to the largest
prompt seen (about 59 KiB per token on one rank, 39.5 KiB per token per rank
with split attention). Use `"reuse":false` for a cold pass. The resulting
prompt still becomes the next cache entry. `cached_tokens` reports the actual
match used. `setup_s` includes restoration, `pp_s` includes new snapshots.

The following JSON fields are optional.

- `temperature` defaults to 0 (greedy DFlash-2). Positive values through
  2 switch to serial target decoding. The host samples from the complete
  soft-capped vocabulary across ranks. Filters are `top_k` (0 to vocabulary
  size), `min_p` (0 to 1), `top_p` (greater than 0 through 1), in that order.
  `seed` sets a per-request integer RNG seed.
- `stream:true` sends a `{"delta":[...]}` line after the first token and
  each decode round, followed by the normal final record with all IDs.
  With `feedback:true` the runner waits for a line containing `next` or
  `stop` after **every** delta. The HTTP frontend uses this only for stop
  strings. A client must drain the final record before the next request.
- For local parity tests, setting `GLIMMER_STDIO_LOGITS` to a writable file
  appends 202048 FP32 first-token scores per greedy request. Use a fresh
  file and disable this diagnostic for normal serving.

The [Python frontend](../glimmer_serve.py) renders tool definitions and
assistant/tool history with the installed chat template. The template
supports `low`, `medium`, `high` and `xhigh`. Recipient priming implements
`enable_thinking`. Self messages become `reasoning_content`, commentary and
user messages become `content`, and ATEM invocations become `tool_calls`.
The frontend accepts auto, none, required and named tool choices. It
serializes requests and can stream SSE deltas while the model runs. See
the [HTTP examples](../../../../README.md#local-openai-compatible-api).

## Image prefill

For HTTP use [image content arrays](../../../../README.md#images). The frontend
uses the native template, expands each patch marker between the image start and
end tokens, and runs the packed 50-layer vision tower, adapter, projection and
perception RMS norm on demand. The CPU path computes in FP32 with BF16-rounded
weights. The GPU path uses BF16. Both send normalized BF16 rows to the runner.

For a direct stdio client include `image_rows` from 1 to 8192. The prompt
must contain exactly that many patch IDs (200092). Wait for the runner's
`{"image_bytes":N}` line, then write exactly N bytes with no delimiter:
6656 little-endian BF16 values per row, in prompt order. Do not send binary
data on a validation error. Each rank scatters those rows before target
prefill. The prefix match compares the row bytes as well as token IDs.
The frontend also keeps one image batch in host memory; `prefix_cache: false`
disables KV reuse, not reuse of these independent image features.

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

### Experimental global KV offload (CUDA, one GPU)

For GGUF models only, `--kv-offload 32768` keeps the first 32,768 positions
of global KV on the GPU and places the rest in mapped pinned system RAM. Pass
it to `glimmer_serve.py` or `glimmer_runner`. The number must be a positive
multiple of 64. Use `--kv-type q4` to reduce RAM and GPU memory further; Q4
changes values, while keys remain INT8. The option is off by default. Local KV,
model weights and the draft model stay on the GPU. CUDA Graph uses the same
stable allocations. Without `--kv-stage`, no separate VRAM staging buffer is allocated.

For example, add `--max-ctx 262144 --kv-type q4 --kv-offload 32768` to a
working GGUF server command. The runner reports the pinned KV allocation;
this excludes the embedding, prefix snapshots and other host allocations.
`--vram-budget` estimates GPU KV from the resident part, but remains an
estimate, not a guarantee of peak memory. Prefix snapshots can grow with the
prompt. Mapped reads and writes cross PCIe and long prefill may be very slow.
The usable prompt plus output must fit the server's 16-token reserve.

This path is experimental. Initial attention parity and short-model tests do
not establish 128K/256K retrieval quality, peak memory, cancellation behavior,
or long-context performance. Do not raise client limits or replace a working
server until those are measured on the intended system. Remove the option to
return to GPU-only KV.

For experimental staging, also pass `--kv-stage prefill` or `--kv-stage all`.
The latter stages for decode as well. A single shared GPU buffer holds one
layer of offloaded KV; its size is reported and included in `--vram-budget`.
At Q4, 32K on GPU and a 128K allocation, this buffer uses about 40 MiB; at
256K it uses about 93 MiB. Staging copies only live blocks, preserves split
order and requires `--kv-offload`. Both modes remain opt-in.

One A/B test on an RTX 3060, IQ2_S GGUF, Q4 KV, DFlash, no control vector,
prefill width 256, and a 130,198-token cold prompt measured 310 to 643 prefill
tokens/s and 46.6 to 52.0 decode tokens/s with `--kv-stage all`. Both runs
produced the same tokens, including on a repeated prompt using prefix cache.
VRAM was 11,539 versus 11,581 MiB in sampled `nvidia-smi` readings.

In another test on the same GPU and model, a 255,198-token prompt reused
65,164 cached tokens. Prefill of the remaining tokens took 1,517 seconds
without staging and 402 seconds with staging, both with width 256. Decode was
26.0 and 27.5 tokens/s, respectively. The generated tokens matched. A later
repeat with 255,197 cached tokens returned all three test facts in the final
answer. With staging, sampled VRAM was 11,633 MiB. This width was forced
without `--vram-budget`; its conservative estimate rejects it at 12G. These
are single runs of synthetic prompts, not general performance guarantees.
