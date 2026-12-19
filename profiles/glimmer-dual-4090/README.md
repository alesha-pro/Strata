# Muse Glimmer 1.5 30B · batched verification on dual RTX 4090

One INT4 model is split over two 24 GiB GPUs using TP2 over PCIe. Four active slots have private KV caches and DFlash-2 state. The gateway schedules bounded prefill chunks and groups ready decode lanes. Two or four lanes share dense target projections over 32 or 64 rows. With three ready lanes the oldest two run together and the third stays at the head of the queue. Draft generation, causal attention, output heads and acceptance remain per conversation.

The TP2 exchange keeps BF16 on the wire and converts the summed result directly into the residual branch buffer. Set GLIMMER_PAIR_BRANCH=0 before starting the runner to disable this optimization. Both changes were benchmarked together. The deployment uses CUDA 13, sm_86, no NVLink, no peer access and no optional cuBLASLt path.

## LiteLLM measurements

| Concurrent requests | Baseline TTFT (s) | Batched TTFT (s) | Baseline TPS | Batched TPS | Decode change |
|---:|---:|---:|---:|---:|---:|
| 1 | ~0.176 | ~0.170 | ~253.2 | ~253.5 | +0.1% |
| 2 | ~0.340 | ~0.367 | ~123.8 | ~135.4 | +9.3% |
| 4 | ~0.649 | ~0.660 | ~60.5 | ~87.9 | +45.3% |

[Raw measurements](batched-decode.csv) · [Median calculator](summarize.py) · [Baseline source](https://github.com/fuad00/Strata/tree/e6fb388eff879aebffd54ef661cd513ae104abc6)

Each cell is the median across requests at that concurrency, with three synchronized runs per level per build. The 42 streaming requests used 184 input tokens, greedy generation, low reasoning effort and a 384-token cap. All reached the cap. These short code prompts measure speed only. At two and four requests, median TTFT increased by ~27 ms and ~11 ms respectively.

TTFT measures time from the client HTTP request to the first nonempty reasoning, content or tool delta, including queue and proxy time. Decode TPS is (completion tokens − 1) / seconds between the first and last nonempty deltas per request. Streaming chunk sizes affect this estimate. The CSV identifies the original round-robin build as `orig` and the new one as `batch`.

### Long context and functional checks

Through LiteLLM the 262,144-token profile accepted 258,196 prompt tokens, retrieved `CITRUS-7284` from the opening line and stopped normally after 51 completion tokens. TTFT was ~187.83 s.

While the long prefill was active, three simultaneous short requests returned their own identifiers with TTFT ~1.114 / ~1.442 / ~1.131 s. This tests one large prompt alongside three small ones. Four full windows in parallel remain untested.

Streaming and non-streaming calls emitted `get_stock` for SKU `LAMP42` and integer quantity 7. Returning a tool result with its call ID yielded `ALPHA732`. Four concurrent calls with distinct SKUs and quantities returned all four matching warehouse codes. A typed argument check covered a leading-zero string, integer, boolean, list and nested object. After disconnecting one of two active clients, its neighbor continued to the 1,000-token cap.

## Build

Use Linux, two visible RTX 4090s, a compatible driver, CUDA **13.x** toolkit, CMake 3.20+, a C++20 compiler, OpenMP, OpenSSL development headers and Python 3.11+. Check that nvcc points to CUDA 13 before configuring.

```bash
git clone --branch glimmer-tp2-batched-decode --single-branch https://github.com/fuad00/Strata.git
cd Strata
P=profiles/glimmer-dual-4090
python3 -m venv .venv
source .venv/bin/activate
pip install tokenizers==0.22.2 'jinja2>=3.1.6,<4' 'huggingface_hub>=1,<2'
nvcc --version
cmake -S engine/src/glimmer15 -B build-glimmer -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DNVCC="$(command -v nvcc)"
cmake --build build-glimmer --target runner test_requests -j4
./build-glimmer/test_requests
```

Download the [model pack](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata) outside the checkout. Check the 26 files against the tested snapshot. If hashes differ, inspect the upstream revision before continuing.

```bash
export GLIMMER_MODEL_DIR="$HOME/models/glimmer15"
hf download alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata --local-dir "$GLIMMER_MODEL_DIR"
manifest="$PWD/$P/SHA256SUMS"
(cd "$GLIMMER_MODEL_DIR" && sha256sum -c "$manifest")
python engine/src/glimmer15/tests/test_frontend.py "$GLIMMER_MODEL_DIR"
```

## Start the gateway

Use this profile's gateway for slot scheduling and tool calling. The supplied backend loads the pack's control vector at scale 1.0 on layers 1–51. This changes model behavior. Keep the endpoint private and validate tool arguments and permissions in the client before execution.

```bash
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8
export STRATA_API_KEY="$(openssl rand -hex 32)"
python -u "$P/gateway.py"
```

Keep the generated key available to LiteLLM via a secret store. Default bind is 127.0.0.1:8000. Check readiness from a second terminal with `curl -fsS http://127.0.0.1:8000/health`. Use a protected network and restrict access to the proxy if setting GLIMMER_HOST to a private interface. Use TLS for remote traffic.

For persistent service, stop the foreground process first. Adapt [glimmer.service](glimmer.service) to the checkout path and a service account with GPU access and read access to the weights. Place STRATA_API_KEY and an absolute GLIMMER_MODEL_DIR in root-only /etc/glimmer.env as KEY=value lines. Install the unit under /etc/systemd/system, run `sudo systemctl daemon-reload` and `sudo systemctl enable --now glimmer`. Optional [nginx configuration](monitor.nginx.conf) serves a local dashboard at http://127.0.0.1:8081/ and forwards only the metrics route.

## Connect LiteLLM and replay

Merge the entry from [litellm.example.yaml](litellm.example.yaml) into the proxy's model list. Set GLIMMER_API_BASE to the gateway URL ending in /v1 and STRATA_API_KEY to the same backend key in the LiteLLM environment. Reload the proxy configuration. Clients use their own LiteLLM key.

- Chat Completions supports text, SSE, function calls and tool results. No image input, custom stop sequences, response_format or multiple choices. Generation is greedy.
- The window is 262,144 tokens per slot. The gateway reserves 16 tokens and clamps generation to the remaining budget, up to 16,384 tokens (default 4,096). Allow more than 200 s before the first token on cold long prompts in every proxy and client.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:4000/v1  # replace with your LiteLLM URL
read -rsp 'LiteLLM key: ' OPENAI_API_KEY; echo
export OPENAI_API_KEY
P=profiles/glimmer-dual-4090
python "$P/verify.py" tools
python "$P/verify.py" load
# Optional, expensive. Run separately.
python "$P/verify.py" context
python "$P/verify.py" long
```

The replay script prints per-request results. The tools check supplies a synthetic warehouse response locally. The context and long modes reproduce the numbered and repetitive prompts respectively. Token counts can change with tokenizer or template revisions.

### Replay the A/B comparison

Use the same LiteLLM route, GPU pair and weights for both services. Keep this branch's verification scripts on the client for both runs. Warm each server with the tools check before measuring. Run only the command corresponding to the active build.

```bash
# Baseline server
VARIANT=orig python "$P/verify.py" bench > orig.csv
# Batched server
VARIANT=batch python "$P/verify.py" bench > batch.csv
(head -1 orig.csv; tail -n +2 orig.csv; tail -n +2 batch.csv) > comparison.csv
python "$P/summarize.py" comparison.csv
# Recompute the published results without making API calls
python "$P/summarize.py"
```

To reproduce the mixed-load check, start `verify.py context` in one terminal. When the monitor shows active prefill, start `verify.py mixed` in another terminal. The long prompt is expensive and may exceed short client timeouts.

### Rollback

Keep a separate checkout of the baseline at commit `e6fb388` and build it in its own directory. Before switching, drain active requests. Stop the service and restore the previous runner **and** its Python backend together. The batched gateway uses a new stdio command. Keep the same model directory, key and proxy route. Start the service, check /health and repeat the tools check through LiteLLM.
