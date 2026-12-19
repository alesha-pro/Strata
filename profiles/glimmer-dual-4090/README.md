# Muse Glimmer 1.5 30B on two RTX 4090s

This profile serves one INT4 model across two 24 GiB cards over PCIe. It supports **six active chats**, streaming Chat Completions, tool calls and a two-tier prompt cache. The public LiteLLM ID is `muse-glimmer-1.5-30b-uncensored`.

[Build](#build) · [Start the gateway](#start-the-gateway) · [LiteLLM](litellm.example.yaml) · [Monitor](monitor.nginx.conf) · [Replay](#replay-the-six-slot-and-cache-tests) · [Rollback](#rollback)

## Capacity and scheduling

| Slots | Total tokens per request | Routing |
|---|---:|---|
| 1–4 | 1,000,000 | Eligible for any request within the global budget |
| 5–6 | 262,144 | Eligible when prompt + allowed output + 16 fits |

The gateway clamps generation to 16,384 tokens and the remaining global budget. The default is 4,096. Large requests wait if all four large slots are busy. The slot limit includes the chat template, tools, output and a 16-token reserve. Six simultaneous **1M** reservations exhausted VRAM during decode. Use the mixed profile above. The successful six-request run left ~3.06 GiB free per card. Hardware and other processes can change that margin.

The supplied backend starts the runner with GLIMMER_SLOTS=6 and capacity 1000000. Keep the default 512-row prefill, 256 starting chunk and context bucketing. The runner sizes attention chunks by request budget, tiles wide global attention and bounds the number of cached verification graphs. With only one active chat the runner uses its single-lane path. With six busy slots it dispatches groups of up to four. Each slot retains separate attention and draft state.

## Prompt cache and monitoring

The gateway prefers the longest matching saved token prefix among eligible idle slots. On a miss it favors an empty slot, then the least recently used idle slot. Each checkpoint leaves a short suffix to recompute. Global KV below the checkpoint remains valid. Rolling attention and draft buffers are snapshotted before generation.

When an idle slot is reassigned, the runner can spill its completed checkpoint from both GPUs to host RAM. On an exact token-prefix hit it restores that checkpoint and evaluates the suffix. Transfers run synchronously during slot opening. The cache retains state in memory until eviction or restart. It is shared within the running service and has no per-user partition. Use separate deployments for separate trust domains.

| Setting | Behavior |
|---|---|
| GLIMMER_RAM_GIB=128 | Maximum host snapshot budget in GiB. Allocated on demand. Values are clamped to 0–128. Set 0 to disable new spills. |
| Host headroom | Skip a spill if Linux MemAvailable would fall below 16 GiB. Account for container limits separately. |
| GLIMMER_PAIR_BRANCH=1 | Write the TP2 sum directly to BF16 branch storage. Set 0 to disable this fast path. |

The [dashboard](glimmer.html) displays free VRAM, per-slot limits, retained and reused tokens, RAM occupancy, restores, spills and evictions. The runner exposes aggregate counters at loopback /metrics. The completion usage field `prompt_tokens_details.cached_tokens` counts reused input tokens. A proxy may omit that field. The monitor's last source refers to the latest completed request across the service.

## Six-slot measurements

[Request-level CSV](million6.csv) · [Long-context results](context-results.csv)

| Configuration | Concurrent | Median TTFT | Median decode per request |
|---|---:|---:|---:|
| Previous 4 × 256K | 1 | ~0.091 s | ~253.7 TPS |
| 4 × 1M + 2 × 256K | 1 | ~0.103 s | ~254.1 TPS |
| 4 × 1M + 2 × 256K | 6 | ~1.393 s | ~58.5 TPS |

Single-client rows cover four sequential calls each, including repeated prompts. The six-client row covers one synchronized group, range ~55.1–69.5 TPS. Each request used 184 input tokens and generated 384 tokens. These are short serving tests through LiteLLM.

- **Completed lookup:** 270,191 input tokens, 144 cached. The model recovered `PINE-8742` from the opening line at ~177.03 s TTFT. A follow-up reused 270,144 of 270,214 tokens and returned the same identifier at ~1.263 s TTFT. A separate admission probe briefly overlapped the first prefill.
- **Admission only:** LiteLLM accepted 999,181 input tokens with a 512-token output budget. The client cancelled during prefill after observing 4,752 tokens read. End-to-end retrieval at 1M and four full 1M windows together remain untested.

## Earlier four-slot cache measurements

The [eight-chat run](ram8.csv) used the [four-slot RAM build](https://github.com/fuad00/Strata/tree/1137b9acc768a112d1f7cccb5c5be5cd8898653c). Eight different prompts of ~32K tokens were sent sequentially, then each chat was revisited with a new lookup question. All eight identifiers matched. Median cold TTFT was ~13.656 s and median RAM-return TTFT was ~0.362 s. Peak reported snapshot storage was ~1.14 GiB. The full 128 GiB budget was not filled.

| First chat | Input | Cached | TTFT |
|---|---:|---:|---:|
| Initial prompt | 32,182 | 0 | ~13.626 s |
| Follow-up after seven other chats, RAM | 32,206 | 32,144 | ~0.427 s |
| Immediate repeat, VRAM | 32,206 | 32,160 | ~0.251 s |

The earlier VRAM-only A → B → A test reused 40,144 of 40,209 tokens on return to A (~0.286 s TTFT). See [context-results.csv](context-results.csv) for both chats.

## Earlier four-slot batching comparison

The TP2 exchange keeps BF16 on the wire and converts the summed result directly into the residual branch buffer. Set GLIMMER_PAIR_BRANCH=0 before starting the runner to disable this optimization. Both changes were benchmarked together. The deployment uses CUDA 13, sm_86, no NVLink, no peer access and no optional cuBLASLt path.

### LiteLLM measurements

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
git clone --branch glimmer-tp2-1m-ram --single-branch https://github.com/fuad00/Strata.git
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
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8 GLIMMER_RAM_GIB=128
export STRATA_API_KEY="$(openssl rand -hex 32)"
python -u "$P/gateway.py"
```

Keep the generated key available to LiteLLM via a secret store. Default bind is 127.0.0.1:8000. Check readiness from a second terminal with `curl -fsS http://127.0.0.1:8000/health`. Use a protected network and restrict access to the proxy if setting GLIMMER_HOST to a private interface. Use TLS for remote traffic.

For persistent service, stop the foreground process first. Adapt [glimmer.service](glimmer.service) to the checkout path and a service account with GPU access and read access to the weights. Place STRATA_API_KEY and an absolute GLIMMER_MODEL_DIR in root-only /etc/glimmer.env as KEY=value lines. Install the unit under /etc/systemd/system, run `sudo systemctl daemon-reload` and `sudo systemctl enable --now glimmer`. Optional [nginx configuration](monitor.nginx.conf) serves a local dashboard at http://127.0.0.1:8081/ and forwards only the metrics route.

## Connect LiteLLM and replay

Merge the entry from [litellm.example.yaml](litellm.example.yaml) into the proxy's model list. Set GLIMMER_API_BASE to the gateway URL ending in /v1 and STRATA_API_KEY to the same backend key in the LiteLLM environment. Reload the proxy configuration. Clients use their own LiteLLM key.

- Chat Completions supports text, SSE, function calls and tool results. No image input, custom stop sequences, response_format or multiple choices. Generation is greedy.
- The service advertises the largest supported window of 1,000,000 tokens. The gateway reserves 16 tokens and clamps generation to the remaining budget, up to 16,384 tokens (default 4,096). Allow more than 200 s before the first token on cold long prompts in every proxy and client.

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

### Replay the six-slot and cache tests

Run the following commands from the repository root with the client variables above. Use a quiet test server. Start with an empty cache for the eight-chat run. For the exact earlier geometry use the four-slot RAM revision linked above on the server and this branch's client scripts. Cache residency depends on other requests and the number of slots.

```bash
# Optional, only when the client can reach the local monitor
export GLIMMER_METRICS_URL=http://127.0.0.1:8081/strata/metrics
python "$P/verify.py" six
python "$P/verify.py" single4
# Expensive. Run each separately.
python "$P/verify.py" ram8
python "$P/verify.py" lookup270
```

Unset GLIMMER_METRICS_URL if the monitor is unavailable. The scripts report API usage and check expected identifiers. For RAM provenance also check that the RAM hit counter advanced and the last source was RAM. The dashboard URL and LiteLLM URL can be on different hosts. The six-slot throughput test uses one synchronized group. The single4 mode runs four serial requests. Align client and proxy timeouts with the configured 3,600 s upstream timeout for long prompts.

### Replay the earlier four-slot A/B comparison

Use the round-robin server at e6fb388 and the batched server at 42315d1 for the historical comparison.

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

Keep the previous [four-slot RAM snapshot](https://github.com/fuad00/Strata/tree/1137b9acc768a112d1f7cccb5c5be5cd8898653c) in a separate checkout with its own build. Save your current proxy configuration before changing it. Drain traffic, stop the gateway and restore the runner, gateway, backend and dashboard from the same revision. Restore the proxy limits to 262,144 total and 262,128 input tokens for the old profile. Restart the gateway, check /health, reload the proxy and rerun the tools check. A restart clears both cache tiers.
