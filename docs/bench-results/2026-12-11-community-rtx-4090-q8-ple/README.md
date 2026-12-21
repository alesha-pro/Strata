# Q8_0 PLE prefill on a 48 GB RTX 4090

On a 61,330-token Chinese prompt, enabling compact Q8_0 PLE reduced time to first output by **0.64%** and complete request time by **0.56%**, measured as the median of four paired differences. Each pair improved on both metrics. On a second, 25,924-token prompt from Strata's community benchmark generator, all three pairs also finished sooner. Short-request results varied by prompt.

These measurements cover one modified RTX 4090 with 48 GB of memory, one model pack, and greedy generation. The compact path and its CUDA parity test come from Zachary Blasczyk's [upstream implementation](https://github.com/Niko1221/Strata/commit/1fe49ec9cf67e1d8cf3ceb1a2a9f63a1f3310549). This contribution provides the independent measurements and replay materials.

## Results

Each change below is the median of the within-pair percentage changes. Positive percentages mean faster. “Total” runs from sending the request until the streaming completion ends. Time to first output (TTFT) stops at the first nonempty content or reasoning delta. Decode and prompt throughput come from the engine. The two absolute total-time columns are the medians of each arm.

| Workload | Input / output tokens | Total off → on (seconds) | TTFT change | Total change | Decode tok/s change | Prompt tok/s change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chinese explanation | 53 / 479 | 1.7982 → 1.7974 | +4.47% | −0.04% | −0.13% | +1.90% |
| English coding | 53 / 900 | 1.6652 → 1.6594 | +1.71% | +0.44% | +0.29% | −0.47% |
| Chinese coding | 55 / 900 | 1.6286 → 1.6396 | −4.29% | −0.67% | −0.20% | +0.12% |
| Synthetic Chinese logistics log | 61,330 / 384 | 7.5486 → 7.5064 | +0.64% | +0.56% | +0.00% | +0.52% |

Long-log TTFT improved by **0.43–1.14%** across the four pairs, complete request time by **0.37–0.91%**, and prompt throughput by **0.40–0.94%**. Decode throughput varied from −0.42% to +0.20%. On Chinese coding, all four TTFT measurements were slower. On the explanation task the paired median and the difference between the arm medians have opposite signs. Both observations matter at this effect size.

| Long-log pair | Order | TTFT off → on (seconds) | Total off → on (seconds) |
| --- | --- | ---: | ---: |
| 1 | off → on | 6.4624 → 6.4345 | 7.5389 → 7.5108 |
| 2 | on → off | 6.4859 → 6.4117 | 7.5542 → 7.4855 |
| 3 | off → on | 6.4730 → 6.4359 | 7.5448 → 7.5056 |
| 4 | on → off | 6.4801 → 6.4341 | 7.5525 → 7.5072 |

### Held-out prompt

The independent check uses the repository's `strata_bench.long_prompt(24576)`, its HTTP client and its digest. It produced 25,924 prompt tokens, read them all, then generated 24 tokens. The output text matched in all six runs. Within every pair both TTFT and total time improved. The median paired changes were +1.20% and +1.17%, respectively. This check uses one workload from the repository and the recorded client timings are rounded to milliseconds.

| Pair | Order | TTFT off → on (seconds) | Total off → on (seconds) |
| --- | --- | ---: | ---: |
| 1 | off → on | 2.825 → 2.791 | 2.915 → 2.881 |
| 2 | on → off | 2.819 → 2.784 | 2.908 → 2.874 |
| 3 | off → on | 2.791 → 2.786 | 2.881 → 2.877 |

## Setup and comparison

- **Hardware and software.** Single NVIDIA GeForce RTX 4090, modified to 48 GB, 128 SMs, SM 8.9. AMD Ryzen 9 9950X, Ubuntu 26.04.1, NVIDIA driver 615.71.09, CUDA Toolkit 12.8.1. Measurements took place on December 11, 2026.
- **Engine.** Base source was alesha-pro/Strata `ead3842d1` with [upstream parser fix `a16119dac`](https://github.com/Niko1221/Strata/commit/a16119dac) applied. Both timed arms used the same SM 89 executable built from that source plus the seven-file [Q8_0 subset](q8-ple-upstream.patch.gz). SHA-256 of the measured executable was `90c81e6dc0b64913ba06960e4857812894588147219d385f826959bee535006d`. Set `STRATA_PLE_COMPACT=0` for off and `1` for on. The separate native reference was built before applying the Q8_0 changes.
- **What changed.** The off arm expands Q8_0 PLE rows before upload. The on arm sends their packed bytes and dequantizes on the GPU. An independent diagnostic run observed the first launch of the Q8_0 CUDA dequantization kernel with the flag on. No matching launch was seen with it off. The timed runs used the ordinary binaries without diagnostic instrumentation. [Selected engine log lines](data/engine-runs.log) record the RAM PLE table, GPU, request counts and separate dispatch check.
- **Model.** Qwen4-35B-A3B GSQ-RCO IQ3_XXS, trunk40 native experts and dense GGUF, Q8_0 PLE n-gram table, int8 KV, 262,144-token context, 4,096-token prefill, 1,536 MiB VRAM reserve. The run used DFlash2 Q4_0 sel4 block-input draft, draft confidence 0.35, draft cap 64 and spec 8. It retained the scaled control vector (1.0, project mode, layers 1–39) and a fixed expert profile. [Model distribution](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF)
- **Request protocol.** Each arm started a fresh engine, generated a short unmeasured warmup, then served the four prompts in the table order. Only the 4090 served requests. Prompt and conversation caches were disabled. HTTP sampling used temperature 0, seed 314159 and thinking off. All reported primary requests had zero cached tokens. Timing and parity used separate fresh processes. The held-out check also used fresh engines and the same warmup followed by the screening Chinese explanation request capped at 128 output tokens. The held-out request itself used Strata's benchmark client defaults.
- **Precision.** The separate raw-ID capture compared the pristine reference, patched off and patched on. All three produced identical raw output token IDs and matching input-token SHA-256 for the warmup (21 output IDs), explanation (479), English coding (900), Chinese coding (900) and long log (384). Complete HTTP text, reasoning, finish reasons and usage matched between arms across the primary rounds. The [CUDA parity test](data/gpu-parity.log) checked Q8_0 fixtures covering all 65,536 fp16 scale bit patterns with random codes, odd row counts and out-of-table rows. Non-NaN outputs were compared bit for bit. Two NaNs counted as equal regardless of their payload bits. The token check applies to these specific prompts. The held-out client saved text and counts only.
- **Limits.** Four primary pairs and three held-out pairs describe observed variation on this machine. The controlled timing comparison is patched off versus patched on. The native reference serves as an output check. Neither the short requests nor the long-prompt decode timings establish a general decode speedup.

## Reproduce

1. From the alesha fork, check out `ead3842d1a8f8020e54ddaa24da26d77bce071ca` in a clean checkout and apply upstream `a16119dac`. Build the native reference before applying [the compressed Q8_0 patch](q8-ple-upstream.patch.gz) with `gzip -dc "$BENCH/q8-ple-upstream.patch.gz" | git apply -`. The SHA-256 of the **decompressed patch** is `b440eff396f51a667027aff095eeac76bbc85de608883fe02c0d6b8b58ef0b86`. The patch contains the Q8_0 PLE hunks from the credited upstream commit. Build and retain the patched executable for both measured arms.

   ```sh
   cmake -S engine -B build-sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=ON -DSTRATA_NATIVE_EXPERTS=ON \
     -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
     -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64
   cmake --build build-sm89 --target strata -j 16
   # In the patched build:
   cmake --build build-sm89 --target ple_iq4nl_dequant_test -j 16
   build-sm89/ple_iq4nl_dequant_test
   ```

2. Generate a private local service config for each arm. Supply the model and matching derived assets, including the expert profile. Its SHA-256 was `f0eef27456a0425c73ca7716305f1cd847d43d908823df699ad0badaf4f887fa`; the draft vocabulary's was `b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91`. These generated assets are external prerequisites. Select the 4090 explicitly using its current nvidia-smi index or full GPU UUID. It was index 0 in this experiment. The helper resolves a UUID to the numeric index required by this version of the server. Repeat config generation if the index changes. The helper accepts extra library directories if your build needs them.

   ```sh
   python3 make_config.py --gpu "$TEST_GPU" --terminal "$TERMINAL" --engine "$PATCHED_BINARY" \
     --model-dir "$MODEL_DIR" --ple-gguf "$Q8_PLE_GGUF" --expert-profile "$EXPERT_PROFILE" \
     --draft-vocab "$DRAFT_VOCAB" --compact 0 --out off.json
   # Repeat with --compact 1 --out on.json using the same patched binary.
   ```

3. From the checkout's terminal directory, start the service using its Python environment on the test GPU. Use one fresh process for each arm in the order shown. Wait for model readiness, issue the warmup and then run the client from this benchmark directory. All addresses used by the scripts are loopback.

   ```sh
   python serve/server.py --engine strata \
     --config "$ABS_CONFIG" --host 127.0.0.1 --port 28295
   # In another terminal in this benchmark directory:
   python3 warmup.py "$ABS_CONFIG"
   python3 bench_client.py --config "$ABS_CONFIG" --profile full --label pair1-a --out pair1-a.json
   ```

4. For the independent confirmation, start a fresh service and issue these requests in order. The screening request uses the fixed Chinese explanation prompt with a 128-token cap.

   ```sh
   python3 warmup.py "$ABS_CONFIG"
   python3 bench_client.py --config "$ABS_CONFIG" --profile screen --cases zh-chat --label stock1-a-screen --out stock1-a-screen.json
   python3 stock_confirmation.py "$ABS_CONFIG" stock1-a.json "$TERMINAL/tools"
   ```

   For exact-ID checks, start the service from the checkout's terminal directory using `python "$BENCH/capture_tokens.py" --config "$ABS_CONFIG" --trace "$TRACE"` in place of the usual server command. Run the same warmup and four full requests against each freshly started service. The capture file contains actual IDs returned by `StrataEngine.generate`, including any terminal IDs passed to the frontend.

## Inspect the evidence

Run `python3 verify.py` here to independently validate the archived records and print raw measurements, within-pair changes, medians and ranges. The verifier regenerates every primary request from the fixed prompts, checks its recorded SHA-256, and checks each arm's saved output digests against the full text. It compares all three raw-ID traces token by token. No model, network or GPU is required.

- [Raw HTTP metrics](data/http.json) include warm-start GPU conditions, engine timings, usage and finish reasons for every measured request. The original rendered request payloads are generated by [the client](bench_client.py). The long log is synthetic. [Complete responses](data/responses.json) are stored once per prompt with per-arm SHA-256 checks.
- [Held-out records](data/stock.json) contain the six independent measurements, full returned text, prompt digest and token counts. [The held-out client](stock_confirmation.py) imports the repository's benchmark implementation at the measured revision.
- [Native reference IDs](traces/token-ref.jsonl.gz), [patched-off IDs](traces/token-off.jsonl.gz) and [patched-on IDs](traces/token-on.jsonl.gz) preserve independent captures. Each file contains five generation records in request order.
