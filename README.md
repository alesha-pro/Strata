# Strata · Muse Glimmer 1.5 30B on RTX 3090

![CUDA 13](https://img.shields.io/badge/CUDA-13-76b900)
![Ampere](https://img.shields.io/badge/Ampere-sm__86-26558a)
![GPUs](https://img.shields.io/badge/RTX_3090-1x_%7C_2x_%7C_4x-444444)

Run Meta's packed INT4 model and DFlash-2 assistant on one 24 GB RTX 3090 or split text inference across two or four cards. The [standalone engine](engine/src/glimmer15) loads the original safetensors, verifies the file hashes and packs the matrices in memory. The HTTP endpoint also accepts still images. Image inference was tested on one RTX 3090. The desktop app and top-level launcher do not select this backend.

## Quick start

Use Linux x86-64, a CUDA 13 driver and toolkit with `nvcc` on PATH, a C++20 compiler with OpenMP, CMake 3.20+, OpenSSL development headers and Python 3.10+. On Ubuntu, the host build packages are `build-essential cmake libssl-dev python3-venv`. Keep `tp_probe` next to the runner.

```sh
git clone --single-branch --branch muse-glimmer15-sm86 https://github.com/alesha-pro/Strata.git
cd Strata/engine/src/glimmer15
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j6
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'tokenizers==0.22.2' 'jinja2>=3.1.6,<4' 'huggingface_hub>=1,<2'
```

The [model package](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata) contains the target, assistant and optional vector. Check the model license and usage policy. A Hugging Face snapshot with symlinks to cached blobs works too. The loader checks the opened files against the same size and hash pins.

```sh
MODEL="$PWD/models/glimmer"
hf download alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata --local-dir "$MODEL"
python glimmer_serve.py chat --model-dir "$MODEL" --gpus 1 --prompt 'What is 37 times 19? Answer in digits only.'
```

Omit `--prompt` for interactive chat. The first request pays the weight verification and upload cost. Later turns reuse the resident weights and process the conversation again. Select `--reasoning-effort low`, `medium`, `high` or `xhigh`. The default is low. The total generation limit includes reasoning tokens.

### GPU presets

| Flag | Target | Reduction | Draft |
|---|---|---|---|
| `--gpus 1` | A8 | FP32 accumulation | One copy |
| `--gpus 2` | MIX | BF16 | Split across two ranks |
| `--gpus 4` | MIX | BF16 | One split copy per pair |

MIX uses BF16 inputs for the attention output and MLP down projections. The other target projections retain the A8 path. Multi-GPU measurements use direct PCIe peer access. Check for `peer=1` at startup. Set `CUDA_VISIBLE_DEVICES` to choose the cards.

### Optional control vector

[Vector release page](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata) · [GGUF format and layer indexing](engine/src/glimmer15/runner/README.md#optional-projection)

The vector is off by default. To enable it, run the following command. Only the direction file uses GGUF. Both sets of weights remain unchanged.

```sh
VECTOR="$MODEL/Muse-Glimmer-1.5-30B-refusal-direction.gguf"
python glimmer_serve.py chat --model-dir "$MODEL" --gpus 1 \
  --cvec "$VECTOR" --cvec-scale 1.0 --cvec-layers 1:51
```

The command projects a normalized direction out of each selected post-block residual. Index 1 is the second transformer block. The kernel runs inside the graph on each rank, with no additional peer transfers. Omitting the vector skips the kernel. The same settings work with `serve` and the native runner. Environment variables are `GLIMMER_CVEC`, `GLIMMER_CVEC_SCALE` and `GLIMMER_CVEC_LAYERS`. Explicit flags win.

### Local OpenAI-compatible API

```sh
python glimmer_serve.py serve --model-dir "$MODEL" --gpus 1 --port 18000
```

In a second terminal:

```sh
curl -sS http://127.0.0.1:18000/health
curl -sS http://127.0.0.1:18000/v1/models
curl -sS http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer","messages":[{"role":"user","content":"What is 37 times 19? Answer in digits only."}],"max_tokens":1024,"temperature":0,"reasoning_effort":"low"}'
```

Send the full history, including earlier images, on every request. The server handles one request at a time.
Keep it on loopback. It has no authentication, TLS or batching.

- Set `stream: true` for server-sent events. Set `stream_options.include_usage: true` to receive usage and timings before `[DONE]`.
- The native self channel becomes `reasoning_content`. Visible text goes to `content`. Effort levels are `low` (default), `medium`, `high` and `xhigh`. Use `enable_thinking` at the top level or inside `chat_template_kwargs`. Omit it for the model's normal recipient choice. True starts a self message. False starts the answer directly, or primes a tool recipient or an empty plan when tools are available. Any further self messages stay hidden in this mode. The template has no native zero-effort setting.
- Pass OpenAI function `tools` with `tool_choice` set to `auto`, `none`, `required` or a named function. Parallel calls arrive in one assistant turn. The server emits each complete, parsed call as an indexed streaming delta. The client validates the arguments, executes the functions and sends back the assistant message followed by a `tool` message for each `tool_call_id`. Arguments in responses are JSON strings. Tool choice uses instructions, schema selection and output checks. There is no constrained decoding or full JSON Schema validator. Invalid calls can return an error. A token limit reached mid-call can leave no callable result.
- `temperature=0` (default) retains greedy DFlash-2. Positive temperatures up to 2 use slower serial target decoding and host sampling. Optional filters are `top_k` (0 disables), `min_p` (0 disables), then `top_p` (default 1). Use an integer `seed` for repeat runs. `stop` accepts a string or up to four strings and applies to visible text. Usage counts all generated tokens, including the final speculative round.
- The resident runner reuses the common token prefix of the last prompt, including tool history. Check `usage.prompt_tokens_details.cached_tokens`, `timings.prefill_ms` and `timings.setup_s` (includes restore and graph setup). Pass `prefix_cache: false` to force a cold prefill. Use separate processes for clients that should not share prefix timing information.
- `--max-context` (alias `--capacity`) defaults to 12288 and accepts up to 262144. Reserve 16 slots beyond the prompt and output budget. Output is limited to 16384 tokens including reasoning. If generation ends during reasoning, `finish_reason` is `length` and visible content can be empty. Larger capacities need more VRAM and host RAM. See the [memory notes](engine/src/glimmer15/runner/README.md#resident-mode).

This request streams an inventory call.

```sh
curl -N http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model":"muse-glimmer", "stream":true, "stream_options":{"include_usage":true},
    "messages":[{"role":"user","content":"Look up inventory for Paris."}],
    "tools":[{"type":"function","function":{"name":"inventory",
      "description":"Get current inventory by city.",
      "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
    "tool_choice":{"type":"function","function":{"name":"inventory"}}
  }'
```

### Images

Install the optional packages in the server environment. Choose matching PyTorch and torchvision builds for your CUDA driver. Text requests do not import these packages. The first image pays for importing them and unpacking the vision weights.

```sh
python -m pip install torch 'torchvision>=0.27' pillow safetensors
python glimmer_serve.py serve --model-dir "$MODEL" --vision-device auto
```

Send a local photo from the client. Only inline PNG, JPEG and WebP data URLs are accepted. The server never fetches URLs or opens client-supplied paths. Videos and animated images are not supported.

```python
import base64, json, pathlib, urllib.request

data = base64.b64encode(pathlib.Path("photo.jpg").read_bytes()).decode()
parts = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}},
         {"type": "text", "text": "Describe this photo."}]
body = {"model": "muse-glimmer", "messages": [{"role": "user", "content": parts}]}
req = urllib.request.Request("http://127.0.0.1:18000/v1/chat/completions",
                             json.dumps(body).encode(), {"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(req))["choices"][0]["message"])
```

- `--vision-device auto` checks free memory on the first visible GPU after the text runner starts. It falls back to CPU for the encoder if memory is tight. Use `gpu` to require CUDA or `cpu` to keep the encoder off the GPU. The language model still needs CUDA. Both paths allow 4096 visual tokens per image. The whole prompt, including these tokens, must fit the context budget.
- Each image is limited to 8 MiB decoded file size, 16 megapixels and 16384 pixels per side. Each request is limited to 16 MiB of JSON, eight images, 32 megapixels and 8192 visual tokens in total.
- `timings.vision_device`, `vision_ms`, `image_tokens` and `cached_images` report placement, encoder time including lazy initialization, visual token count and reused encodings. Runner timings exclude image processing. A changed image invalidates KV reuse at the first different embedding, even if its patch count stays the same.

For raw token IDs, image framing and benchmark plans see the [native protocol](engine/src/glimmer15/runner/README.md).

## Measurements

These are single-request greedy runs on RTX 3090 cards with CUDA 13.0, official packed INT4 weights, DFlash-2 and exact prefill. P1 asks for C++17 code (383 input IDs), P2 is an integer recurrence (362 IDs) and P3 retrieves six values from 9216 IDs. Output limits are 4096, 3500 and 1200 respectively. Each cell represents one complete generation. Decode excludes the first token. TTFT includes setup and prefill. Total time excludes the initial load.

Stock here means this engine with projection disabled. Projected runs use scale 1.0 and layers 1:51. The change in round time measures elapsed time per speculative step. Tokens per second also depend on how many draft tokens the target accepts.

**TP4 timing caveat.** A separate render workload intermittently used GPUs 0 and 2 after the idle checks. The two TP4 runs saw different amounts of contention. Their deltas cannot isolate projection cost. A previous uncontended run without projection measured **393.23 / 541.30 / 486.41 tok/s** with identical output IDs. The rows below show the actual release runs.

| RTX 3090 | Prompt | Stock tok/s | Projected tok/s | Stock ms/round | Projected ms/round | Δ ms/round | Δ tok/s | Stock IDs | Projected IDs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1× | P1_code | 249.94 | 256.65 | 24.692 | 24.990 | +1.21% | +2.68% | 2556 | 2265 |
| 1× | P2_reason | 317.49 | 324.26 | 24.966 | 25.265 | +1.20% | +2.13% | 2910 | 2811 |
| 1× | P3_longctx | 284.00 | 285.86 | 26.094 | 26.445 | +1.34% | +0.66% | 416 | 636 |
| 2× | P1_code | 362.91 | 352.95 | 18.196 | 18.623 | +2.35% | -2.75% | 2233 | 2387 |
| 2× | P2_reason | 428.15 | 407.74 | 18.656 | 18.971 | +1.69% | -4.77% | 2541 | 2453 |
| 2× | P3_longctx | 381.48 | 390.00 | 19.389 | 19.680 | +1.50% | +2.23% | 430 | 615 |
| 4× | P1_code | 339.91 | 400.75 | 17.344 | 15.348 | -11.51% | +17.90% | 1805 | 2652 |
| 4× | P2_reason | 472.90 | 469.50 | 17.381 | 16.317 | -6.12% | -0.72% | 2623 | 2713 |
| 4× | P3_longctx | 340.18 | 473.11 | 22.192 | 15.802 | -28.79% | +39.08% | 537 | 629 |

| GPUs | Prompt | Stock TTFT (s) | Projected TTFT (s) | Stock IDs/round | Projected IDs/round | Stock total (s) | Projected total (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1× | P1_code | 0.200 | 0.201 | 6.171 | 6.414 | 10.422 | 9.023 |
| 1× | P2_reason | 0.204 | 0.206 | 7.926 | 8.192 | 9.366 | 8.872 |
| 1× | P3_longctx | 4.983 | 5.023 | 7.411 | 7.560 | 6.444 | 7.245 |
| 2× | P1_code | 0.197 | 0.198 | 6.604 | 6.573 | 6.347 | 6.958 |
| 2× | P2_reason | 0.199 | 0.204 | 7.987 | 7.735 | 6.131 | 6.218 |
| 2× | P3_longctx | 4.200 | 4.251 | 7.397 | 7.675 | 5.325 | 5.826 |
| 4× | P1_code | 0.216 | 0.215 | 5.895 | 6.151 | 5.523 | 6.830 |
| 4× | P2_reason | 0.215 | 0.198 | 8.219 | 7.661 | 5.760 | 5.974 |
| 4× | P3_longctx | 4.458 | 3.737 | 7.549 | 7.476 | 6.033 | 5.064 |

## Correctness and limitations

- Stock generation matched **16,051 / 16,051** output IDs from the previous engine on these three prompts across three device counts. This compares each topology to its own reference. Different reduction orders can change greedy continuations across GPU counts.
- P2 ended with `ANSWER: 258454` and P3 returned all six values in every run, with and without projection.
- The P1 C++17 queue programs passed 10/10 executions and an empty-queue check in all stock runs and in projected runs on one and four GPUs. **The projected two-GPU answer failed.** It compiled but timed out in 10/10 executions and failed the empty-queue test. That is a generated-code failure. The engine completed normally.
- The earlier stock teacher-forced comparison with Meta covered 4,855 positions. A8 on one GPU had mean KL 0.018911 and 96.725% top-1 agreement. MIX on four GPUs had mean KL 0.016160 and 97.096% agreement. Only the latter cleared 0.017. These figures do not measure the projected model.
- All 64 neutral prompts received a task attempt in both configurations, according to a separate stock-model judge. This measures response behavior only. The adversarial sample was incomplete, so no full-set refusal rate is claimed.
- CUDA 13.0 Release compilation recorded zero spill stores and loads in 195 compiler reports. The linear, target and draft/collectives test executables passed on the test rig. The full numerical suites use separate reference tensors. The following checks need no private fixtures.

```sh
ctest --test-dir build --output-on-failure
python tests/test_frontend.py "$MODEL"
CUDA_VISIBLE_DEVICES=0 build/test_block_c_target --synthetic
```

With the local server running on port 18000, run the live suite from the same source directory.

```sh
python tests/test_serve_e2e.py --url http://127.0.0.1:18000
```

Use a dedicated instance. The suite exercises real calls, streaming, reasoning, cache rollback, sampling, stop sequences and the P2 recurrence. It prints decode rates and accepts an optional minimum P2 rate via `--min-decode`.

For live image tests, use the chelsea and coffee photos from scikit-image. For numerical checks, stop the server and use a separate reference environment with Transformers 5.18.0, torch 2.15 and torchvision 0.29.2. The reference test compares both patches and projected rows with zero tolerance.

```sh
python tests/test_vision_e2e.py --device gpu --cat chelsea.png --coffee coffee.png
python tests/test_vision_reference.py "$MODEL" astronaut.png cuda
```

The synthetic graph checks block routing, both ends of the projection range, draft taps, quantized head inputs and serial and speculative shapes. To include weight checks in CTest, configure with `-DMODELS="$MODEL"`.

## Credits and licenses

Meta provides Muse Glimmer 1.5, the packed INT4 weights, tokenizer, chat template and DFlash-2 assistant. The project builds on [Strata](https://github.com/Niko1221/Strata) and the earlier d0rc/Strata work credited in the [Mistral branch](https://github.com/alesha-pro/Strata/tree/mistral5-nano-sm86). [alesha-pro](https://github.com/alesha-pro) maintains this Ampere branch.

The engine retains the original [MIT license](engine/src/glimmer15/LICENSE). The bundled [JSON library](engine/src/glimmer15/third_party/nlohmann/LICENSE.MIT) has its own MIT notice. Model files are distributed separately under their own license and usage policy.
