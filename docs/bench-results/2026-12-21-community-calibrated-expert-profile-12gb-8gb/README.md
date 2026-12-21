# Calibrated vs flat expert profile for Qwen4-35B-A3B GSQ-RCO on 12 GB and 8 GB cards

Measured on 2026-12-21. The only change between the two runs is the file given to `--expert-profile`:

- **flat:** `expert-profile-40x256.bin` from `alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF` (the file the README's step 2 downloads)
- **calibrated:** `terminal/data/qwen4_strp_ranks.bin`, the calibrated hot-expert order upstream Strata ships since 0.2.33
  (Niko1221/Strata, STRP v1, 40 x 256, sha256 `0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628`)

Same engine build, model files and all other flags. When the card cannot hold all 10,240 experts, the profile decides which ones
pre-fill the VRAM expert cache; with the calibrated order far fewer decode lookups miss.

## RTX 4070 12 GB (desktop)

- RTX 4070 12 GB, Ryzen 9 7900X, 61 GB RAM, Ubuntu 22.04, driver 595.112, CUDA 13.0
- Engine: this fork at `6328e2f1e`, built `sm_89`, `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64`
- Model: `GSQ-RCO-IQ3_XXS` trunk40 + pack, IQ4_NL n-gram table in RAM, DFlash2 (`dflash2-q4_0-sel4.pack`), cvec-nht `--cvec-mode project`
- Expert cache: 6,479 of 10,240 slots (`--expert-cache auto`)

```text
--pack packs/qwen4-gsq-iq3xxs --native Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf
--ple-gguf ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf --ple-io ram --kv int8 --max-context 327680
--expert-profile <flat or calibrated> --expert-cache auto
--draft dflash2 --draft-model dflash2-q4_0-sel4.pack --draft-tap block-input --draft-conf 0.5
--mtp-draft-vocab terminal/data/draft_vocab.bin --spec 8 --draft-cap 64 --lookup-max-t 64 --lookup-sizes 16,32,48,64 --prefill 512
--control-vector-scaled qwen4-35b-a3b-cvec-nht.gguf:1.0 --cvec-mode project --control-vector-layer-range 1 39
--kv-resident 20480 --vram-reserve-mib 200
```

Decode tok/s, streaming, thinking off, temperature 0, 400 new tokens (short) / 300 (at depth). Runs were interleaved
flat, calibrated, calibrated, flat (`raw/rtx4070-round5.txt`).

| | Short code | Short prose | 64K in context | 300K in context | Prefill 64K / 300K | Decode expert-cache hit rate |
|---|---|---|---|---|---|---|
| flat | 195-209 | 118-124 | 116-120 | 100-102 (earlier run) | 1,887 / 1,491 | 73-75% |
| **calibrated** | **281-301** | **162-164** | **140-153** | **120-130** | 2,031 / 1,579 | **96-99%** |

- Needle in a haystack (3 codes at 10/50/90% depth): 3/3 at 64K and 300K with both profiles.
- Quality (`scripts/quality.py`: 5 coding tasks run against unit tests, 10 short questions, thinking off, temperature 0):
  flat 5/5 + 8/10, calibrated 4/5 + 9/10. Greedy outputs shift a little because different experts are resident; the one
  code miss is a real bug in that sample (an LRU cache with mixed-up list indices). Upstream reports the calibrated order
  slightly closer to the full model (top-1 97.66% -> 97.73%).
- Refusals with the cvec: 0/5 with both profiles.
- 1M context (`--max-context 1048576`, calibrated, `raw/rtx4070-round8.txt`): 5,274 slots, code 268-284, prose 159-168,
  needle 3/3 at 500K, prefill 1,284 tok/s, decode at 500K 111-112 tok/s.

## RTX 5060 Laptop 8 GB

- RTX 5060 Laptop GPU 8 GB (50 W), Core Ultra 9 285H, 62 GB DDR5-4800, Ubuntu 24.04, kernel 6.14, driver 580.95, PCIe gen5 x8
- Engine: this fork at `6328e2f1e`, built `sm_120`, same flags as above except `--vram-reserve-mib 800 --draft-conf 0.35`
- Expert cache: 2,079 of 10,240 slots (20%)
- Machine idle (no browser, no build) during the run; flat, calibrated, calibrated, flat interleaved (`raw/rtx5060-laptop-round.txt`)

| | Short code | Short prose | 64K in context | 300K in context | Prefill 64K / 300K | Decode expert-cache hit rate |
|---|---|---|---|---|---|---|
| flat | 58-65 | 43-44 | 42-44 | 8 (earlier run, 2026-12-07) | 591 / ~430 | 39-43% |
| **calibrated** | **92-112** | **76-79** | **73-74** | **68-75** | 618 / 482 | **84-89%** |

- Needle 3/3 at 64K (both profiles) and at 300K (calibrated).
- With only a fifth of the experts in VRAM, the calibrated order still serves ~87% of decode lookups from the card, and the
  long-context collapse of the flat profile is gone: at 300K, 8 -> ~70 tok/s.
- Refusal and quality checks were not repeated on this card (same model files and flags as the 4070 run).

## Files

- `raw/`: raw output of the runs (answer previews of the refusal prompts removed).
- `scripts/stream-short.py <port> <label> [runs]`: short code/prose decode speed + refusal check.
- `scripts/needle-stream.py <port> <tokens>`: needle recall, prefill and decode at depth.
- `scripts/quality.py <port> <label>`: the quality check above.
