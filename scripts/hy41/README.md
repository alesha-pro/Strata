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
  'tokenizer/*' 'refusal-directions/*' '*.txt' '*DFly*.gguf' SHA256SUMS LICENSE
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

Each preset requests 262144 positions, Q8 KV and NVMe Engram. Put the files on
a local SSD supporting O_DIRECT. The Maya table is 63,360,616,160 bytes.
The change in working RAM depends on cache settings. Use --engram-mode ram
for a RAM comparison. Use --context 8192 for short tests. Check the EP plan
and actual GPU count at startup. A fallback invalidates a multi-GPU comparison.

Maya-S and Maya-XS-8GB each need Engram/ including its BF16 scales. The latter's
name describes the upstream quant, with no 8 GB fit claim for these presets.
For --model Q3_K download both files under AngelSlim/Q3_K instead. Optional
full-pack models use --model Maya-XS, Maya-M, Maya-L, Q4_K_M or IQ2_AH.
The drafter is enabled at K=7 if present. The hot profile is used if present.
Set STRATA_HY4_EXPERTNET_PATH to the absolute path of a compatible predictor
to opt into forecasting.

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

## License

Tencent Hy License v1.0 applies, including the additional commercial terms
in section 10. See LICENSE.
