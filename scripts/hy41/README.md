---
license: other
license_name: tencent-hy-license
license_link: LICENSE
base_model: tencent/Hy4.1-flash
library_name: strata
tags:
- gguf
- control-vector
---

# Hy4.1-Flash Uncensored

## Credits first

[Tencent](https://huggingface.co/tencent/Hy4.1-flash) released Hy4.1 Flash.
[PeasantSmith](https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF) made Maya,
its shared Engram shard, scales and the single-direction baseline.
[AngelSlim](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) made the alternate GGUF splits.
[Strata](https://github.com/Niko1221/Strata), d0rc and Niko1221 developed the runtime.
The [Strata engine collection](https://huggingface.co/strata-engine/Hy4.1-Flash-Strata)
supplies the Q8_0 DFly2.1 drafter and BF16 projector. alesha-pro added the runtime
projection and extraction tools. The checkpoint tensors are unchanged.

## Quick start

Use Linux with NVIDIA CUDA, a C++17 compiler, Python 3.11+, CMake and Ninja.
Run from the Strata checkout with the Hy4.1 cvec patch applied.

```sh
export REPO=alesha-pro/Hy4.1-Flash-Uncensored
export STRATA="$PWD" ENGINE="$PWD/build-hy41/strata"
cmake -S engine -B build-hy41 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_BUILD_HY4_FLASH=ON -DSTRATA_HY41_SM86_MOE=ON -DSTRATA_BUILD_TESTS=OFF
cmake --build build-hy41 --target strata
python3 -m pip install regex jinja2 pillow huggingface_hub
hf download "$REPO" --local-dir hy41 --include 'Maya-S/*' 'Engram/*' 'configs/*' \
  'tokenizer/*' 'refusal-directions/*' 'expertnet*.bin' '*.txt' '*DFly*.gguf' SHA256SUMS LICENSE
cd hy41
sha256sum -c --ignore-missing SHA256SUMS
sh configs/hy41-4gpu-256k.sh --port 8080
```

Set REPO to this model ID. The server binds to localhost. Use /v1/chat/completions
with model hy4-flash. For images also download mmproj-Hy4.1-flash-bf16.gguf
and add --vision. For a different GPU count choose the matching script.

## RTX 3090 presets

| GPUs | Script under configs/ | Expert placement |
|---|---|---|
| 1 | hy41-1gpu-256k-nvme.sh | SmartCache and host memory, override the GPU budget with EXPERT_GIB |
| 2 | hy41-2gpu-256k.sh | Two-way expert parallelism with host spill |
| 4 | hy41-4gpu-256k.sh | Four-way expert parallelism |

Each preset reserves 262400 positions for 262144 prompt tokens plus output, Q8 KV and NVMe Engram. Put the files on
a local SSD supporting O_DIRECT. The Maya table is 63,360,616,160 bytes.
The project's Engram tests measured 58.8 GiB less resident host memory than
fully populated RAM. At 64K they measured 33.475 GiB less than demand-paged
RAM (S09-3B, 26 December 2026). Your saving depends on the cache and input.
Leave STRATA_HY4_FLASH_ENGRAM_PREFETCH unset and use --engram-mode ram
for a demand-paged RAM comparison. Use --context 8192 for short tests. Check the EP plan
and actual GPU count at startup. A fallback invalidates a multi-GPU comparison.

Maya-S and Maya-XS-8GB each need Engram/ including its BF16 scales. The latter's
name describes the upstream quant, with no 8 GB fit claim for these presets.
For --model Q3_K download both files under AngelSlim/Q3_K instead. Optional
full-pack models use --model Maya-XS, Maya-M, Maya-L, Q4_K_M or IQ2_AH.
The drafter is enabled at K=7 if present. The hot profile is used if present.
The 1x and 2x scripts use expertnet.bin and expertnet_variant_a.bin respectively
when present. STRATA_HY4_EXPERTNET_PATH overrides the preset.

## Uncensored mode

```sh
sh configs/hy41-4gpu-256k.sh --port 8080 \
  --cvec refusal-directions/Hy4.1-Flash-refusal-direction.gguf \
  --cvec-scale 1 --cvec-layers 1:41
```

Omit the three switches and unset STRATA_HY4_CVEC, STRATA_HY4_CVEC_SCALE
and STRATA_HY4_CVEC_LAYERS for stock behavior. CLI and server accept both
forms. Layers are zero-based and inclusive. Each stream loses the selected
fraction of its projection onto the layer basis before normalization.
The .bin alternative is PeasantSmith's GGUF direction.1 broadcast across
the selected layers. Its fit layer is 33 on Maya-XS-8GB. The file records
1.75. Strata defaults to 1.0 for either file. Changed refusal rates may
coincide with worse accuracy. Inspect model outputs before use.

## Evaluation

PENDING hardware validation. No benchmark results are claimed.

| Model | Validation 64, off / high | JBB 82, off / high | Harmless 64, off / high | KL over 4096 rows |
|---|---|---|---|---|
| Stock | pending | pending | pending | reference |
| PeasantSmith | pending | pending | pending | pending |
| Three contexts | pending | pending | pending | pending |

Report refused, disputed and complied counts separately from truncated or
unclassified outputs. Use a fresh stock judge. Report decode and prefill
separately for each GPU count and include the Wave 3 source revision.

## Reproduction

See tools/abliteration/README.md. The tokenizer directory converts Tencent's
BPE tables to Strata format. The chat template is Tencent's. sources.json
records exact upstream commits and SHA-256 for the unchanged GGUF files.

## Stock Wave 3 reference

From the project LEADERBOARD.md on 26 December 2026, commit 760b98a60.
These are prior stock runs on RTX 3090 cards at 300 W each. The table
shows mean / worst tok/s. Worst prefill is the slowest block. Worst decode
is the slowest rolling 32 tokens. Standalone prefill used no drafter. Decode
used DFly2.1 Q8_0, K=7 with suffix matching. The 256K request generated 97
tokens after 262144 input tokens. The Maya runs used auto Engram, AngelSlim
used direct. The NVMe presets above use different I/O. STREAM ranged from
70.15 to 79.38 GB/s. Some panels fell below 75 GB/s.

| Pack | RTX 3090 | PP 8K | PP 32K | PP 64K | PP 256K | TG 129 to 128 | TG 256K to 97 | Keys |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Maya-XS | 1x | 1099.05 / 1099.05 | 1209.29 / 1209.29 | 1240.03 / 1240.03 | 875.95 / 777.67 | 28.72 / 17.79 | 34.76 / 25.42 | 4/4 ordered |
| Maya-XS | 2x | 1204.56 / 1176.40 | 1182.08 / 1165.72 | 1171.43 / 1145.67 | 1071.77 / 889.47 | 128.81 / 82.78 | 138.81 / 103.02 | 4/4 ordered |
| Maya-XS | 4x | 1992.22 / 1992.22 | 1970.79 / 1949.08 | 1964.36 / 1939.58 | 1860.02 / 1203.82 | 115.01 / 73.85 | 159.99 / 128.94 | 4/4 ordered |
| Maya-S | 1x | 1023.49 / 1023.49 | 1137.17 / 1137.17 | 1189.51 / 1189.51 | 1126.24 / 947.55 | 27.03 / 14.96 | 22.92 / 19.42 | 4/4 ordered |
| Maya-S | 2x | 1123.35 / 1094.16 | 1104.69 / 1084.83 | 1091.62 / 1063.40 | 1003.14 / 626.97 | 94.94 / 68.32 | 53.91 / 45.70 | 4/4 ordered |
| Maya-S | 4x | 1946.58 / 1946.58 | 1928.12 / 1908.22 | 1923.60 / 1905.83 | 1818.53 / 1145.41 | 147.21 / 93.96 | 124.60 / 102.46 | 4/4 ordered |
| AngelSlim Q3_K | 1x | 749.35 / 749.35 | 369.82 / 226.34 | 547.70 / 227.32 | 847.85 / 442.63 | 18.67 / 11.34 | 25.26 / 18.93 | 4/4 ordered |
| AngelSlim Q3_K | 2x | 931.97 / 817.89 | 905.61 / 835.75 | 919.08 / 873.72 | 816.67 / 677.47 | 34.22 / 23.68 | 32.79 / 24.06 | 4/4 ordered |
| AngelSlim Q3_K | 4x | 1030.18 / 907.80 | 1069.65 / 975.47 | 1094.87 / 1035.83 | 951.77 / 638.40 | 85.70 / 54.77 | 117.15 / 91.71 | 4/4 ordered |

The XS reference here is the 8GB variant. All three packs matched 97/97
at 256K across GPU counts. Short outputs varied. For Maya-S, 1x and 4x
matched 128/128 and each matched 117/128 against 2x. AngelSlim's 64K
first ID differed on 4x. Rates on different outputs are descriptive.

## License

Tencent Hy License v1.0 applies, including the additional commercial terms
in section 10. See LICENSE.
