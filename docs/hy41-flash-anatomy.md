# Hy4.1 Flash: weights, geometry and a CPU reference

Engineering snapshot, 2026-12-25. The **target still has 42 blocks**. The
model called SPARK-4Bit is a 162.51 GB target, not a draft model. The extra
block in AngelSlim files is NextN, not Tencent's five-layer DFly2.1. A Maya
trunk has neither. Choose a draft path by tensor inventory, not the model name.

## Evidence and scope

These are pinned, public weight revisions. Counts below come from the shard
headers, not a parameter estimate from file names. Model data has its own
[Tencent HY license](https://huggingface.co/tencent/Hy4.1-flash/blob/e08355106a4203e212bc512c809912a28d2509ff/LICENSE);
the code in this change is under Strata's MIT license.

| Repository and revision | Files inspected | Header result |
|---|---|---|
| [Tencent Hy4](https://huggingface.co/tencent/Hy4-flash/tree/2c4299ecfbd53930f020d0ce4068d6682bf6e41d) | 148 SafeTensors, config, index, template | 1,964 tensors, 440,520,833,910 payload bytes |
| [Tencent Hy4.1](https://huggingface.co/tencent/Hy4.1-flash/tree/e08355106a4203e212bc512c809912a28d2509ff) | 132 SafeTensors and metadata | 1,968 tensors, 440,533,691,524 bytes |
| [Tencent INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4/tree/511b3709fccd1889fbc2f5abb8b957fbdbaf1872) | 132 SafeTensors and metadata | 2,213 tensors, 215,391,551,556 bytes |
| [AngelSlim](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF/tree/68a67da720ac2fe79f950a713855cbf538ee4915) | IQ2_AH, IQ2_CH, Q3_K, Q4_K_M, SPARK-4Bit | 1,416 tensors each, including the table and 36 NextN tensors |
| [Maya](https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF/tree/aa76eaa985a566c411e2cc555c7f1b6b4e7e7dfe) | XS-8GB, XS, S, M, common Engram, scales | 1,379 + 1 tensors, plus a raw scale file |
| [L3Digital Unbound](https://huggingface.co/L3Digital/Hy4.1-flash-Unbound-v1.0-Q6_K-Basalt/tree/02aef5f3128e0e0103674ffe19137109e0585a9a) | BASALTMF v2 directory, meta, dense.index, experts.layout | 13 sections, 195,358,239,748 file bytes. Different fine-tune, not a numerical control |
| [bulletshimeji oQ3.5e](https://huggingface.co/bulletshimeji/Hy4.1-flash-oQ3.5e-mtp/tree/4e764ff6171b1de2ad8f80a3be35ecc133ba3452) | 18 model + 4 Engram SafeTensors | 3,422 tensors, 207,282,416,818 payload bytes |

All 434 SafeTensors headers matched the corresponding index name sets. For
each shard the last data offset plus the header length matched the repository
file size. For all nine GGUF variants the names and dimensions matched the
ledger in [the checker](../tools/hy41_parity_ref.py); calculated extents matched
the advertised sizes up to alignment. These checks do not prove payload
integrity or numerical parity. The download job checks whole-file SHA-256
against the pinned LFS metadata before handing a pack to the reference.

## Changes since Hy4

- **Tencent:** identical text and vision configs, including the SWA mask,
  primes and RoPE. Of 1,959 common names, 1,958 have identical shape and
  dtype. Only `model.dfly_layers.confidence_head.proj.weight` changes shape:
  BF16 [1,3072] to [1,3200]. Same shape does not imply same values.
- **Removed:** all five `model.dfly_layers.hidden_correction` weights
  (embed_norm, hidden_norm, gate_proj, up_proj, down_proj).
- **Added:** `mtp_fusion.gate1`, `gate2` and seven `logit_correction`
  tensors (two norms, gate/up/down/out projections, slot_scale). The target
  and vision tensor names, shapes and dtypes did not change.
- **GGUF:** compared the new Q3_K trunk with [AngelSlim Hy4 Q3_K](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/tree/c50d4dd30be42f2b91138e5731de0e2f32ad56b2)
  and [the prior Maya control](https://huggingface.co/alesha-pro/Hy4-flash-Q3_K-MTP-GGUF/tree/239e9f9b7edf36c96eebe3d17ccdb83302bf228d).
  All 1,415 names and shapes match both. Gate/up move Q3_K to Q4_K at
  blocks 6 and 9, the reverse at 28 and 38. The Maya control also differs
  on 21 NextN tensors: 17 Q8_0, three Q3_K and one F32 become BF16.
- **Strata:** checked upstream `hy4-flash-hpc` at `6a6db7ff58c2`,
  `engine/src/hy4flash/{run/hy4_manifest.h,cpu/hy4_cpu.cpp,run/hy4_dfly2.hip.h}`.
  Its .strata path reads HF-like names, a separate expert directory and
  Engram metadata. The old slot-0 fusion and hidden correction are not
  DFly2.1. The fork at `115eccf26c9f` also has a separate [GGUF geometry
  reader](../engine/src/hy4flash_gguf/geometry.cpp). It reads NextN as a
  required field; the Maya header omits it. Handle absence as zero only
  after checking the 42-block, no-NextN schema.
- **Maya:** the [Hy4 port at 82a77bf](https://github.com/alesha-pro/project-maya/blob/82a77bf/docs/HY4-FLASH.md)
  and its [geometry reader](https://github.com/alesha-pro/project-maya/blob/82a77bf/src/core/hy4f_geometry.cpp)
  use the same latent widths, iHC, grouped DSA and Engram geometry. That
  reader also requests the NextN key. Do not transfer old throughput numbers
  or a routing profile as measurements for these new weights.

## Target and tensor ledger

The [model card](https://huggingface.co/tencent/Hy4.1-flash/blob/e08355106a4203e212bc512c809912a28d2509ff/README.md)
rounds to 220B total and 12B active. Counting floating entries gives
220,257,147,493 including 852,115,240 DFly and 466,629,360 vision entries.
Excluding those and the 63,360,615,936 lookup values leaves 155,577,786,957.
The four I32 lookup maps are not trainable weights. The 1,968 HF entries
split as 1,430 block, 6 global, 91 DFly and 441 vision tensors.

All block numbers below are zero-based. Dense FFN only at 0; 41 latent MoEs
at 1..41. Sparse MLA (DSA) at **0,1,5,9,13,17,21,25,29,33,37,41**; all
30 others use SWA. SWA sees the current token plus up to 511 predecessors.
Use H=32 on DSA and H=64 on SWA. Latent KV heads=1 on disk, not 32 copies
of KV. Each head has 192 plain QK + 64 rotated QK and 256 V channels.

The following is the full repeated schema. HF uses outermost dimension
first. GGUF uses ne[0] first. In the block rows prepend `model.layers.i.`
or `blk.i.`; append `.weight` where omitted except named biases, HF
parameters without a weight suffix and HF packed expert arrays. Braces
denote separate tensors. A=HF `self_attn`, F=`mlp`, C=`A.compressed_indexer`,
E=`engram_layer`. One row per family rather than thousands of repeated lines.
The checker's `--inventory` expands every name to its exact GGUF type, shape,
byte length and absolute offset in its containing shard.

| Occurrences | HF name and shape | GGUF name and shape |
|---|---|---|
| global | model.embed_tokens, lm_head [120832,3072] each | token_embd, output [3072,120832] |
| global | model.norm [3072] | output_norm [3072] |
| global | model.hc_head.hc_head_{fn,base,scale} [4,12288], [4], [1] | output_hc_{fn,base,scale} [12288,4], [4], [1] |
| 42 x 2 | hc_{attn,mlp}_layer.hc_pre.hc_{fn,base,scale} [8,12288], [8], [2] | hc_{attn,ffn}_{fn,base,scale} [12288,8], [8], [2] |
| 42 | input_layernorm, post_attention_layernorm [3072] | attn_norm, ffn_norm [3072] |
| 42 | A.q_a_proj [1024,3072], A.q_a_layernorm [1024] | attn_q_a [3072,1024], attn_q_a_norm [1024] |
| 42 | A.q_b_proj [256H,1024] | attn_q_b [1024,256H] |
| 42 | A.kv_a_proj_with_mqa [576,3072], A.kv_a_layernorm [512] | attn_kv_a_mqa [3072,576], attn_kv_a_norm [512] |
| 42 | A.kv_b_proj [448H,512] split in each head | attn_k_b [192,512,H], attn_v_b [512,256,H] |
| 42 | A.learnable_sink_param [H], A.linear_gate [256H,3072] | attn_sinks [H], attn_gate [3072,256H] |
| 42 | A.o_proj [3072,256H], A.post_proj_norm [3072] | attn_output [256H,3072], post_attention_norm [3072] |
| 12 | C.query_projection [2048,1024], C.head_weight_projection [16,3072] | indexer.attn_q_b [1024,2048], indexer.proj [3072,16] |
| 12 | C.token_key_projection [128,3072], C.token_key_norm [128] | indexer.attn_k [3072,128], indexer.k_norm [128] |
| 12 | C.key_{value,gate}_projection [128,128], C.intra_group_ape [4,128], C.key_norm [128] | indexer_compressor_{value,gate} [128,128], indexer_compressor_ape [128,4], indexer_compressor_norm [128] |
| 1 | F.{gate,up}_proj [13824,3072], F.down_proj [3072,13824] | ffn_{gate,up} [3072,13824], ffn_down [13824,3072] |
| 1 + 41 | F.post_fc2_norm or F.combine_output_norm [3072] | post_ffw_norm [3072] |
| 41 | F.gate.weight [512,3072], F.gate.e_score_correction_bias [512] | ffn_gate_inp [3072,512], exp_probs_b.bias [512] |
| 41 | F.routed_expert_{down,up}_proj [1536,3072], [3072,1536] | ffn_routed_{down,up} [3072,1536], [1536,3072] |
| 41 | F.experts.gate_up_proj [512,3072,1536], F.experts.down_proj [512,1536,1536] | ffn_{gate,up,down}_exps each [1536,1536,512] |
| 41 | F.shared_experts.{gate,up}_proj [1536,3072], down_proj [3072,1536] | ffn_{gate,up}_shexp [3072,1536], ffn_down_shexp [1536,3072] |
| 4 | E.lookup_table I32 [120818], E.multi_head_embedding.embedding [rows,96] | engram.token_map metadata [120832], one global per_layer_token_embd [96,660006416] |
| 4 x 16 | E.lookup_per_head_norms.j [96] | engram_lookup_norm [96,16] per module |
| 4 x 5 | E.key_projs.0..3 and E.value_proj [3072,1536], biases [3072] | engram_kv [1536,15360], engram_kv_b [3072,5] |
| 4 x 4 | E.norm_key.j and E.norm_query.j [3072] | combined engram_gate [3072,4] |
| 4 | E.unified_per_hc_scales.0..3 [3072], E.unified_pre_gamma [3072] | engram_hc_scale [3072,4], engram_pre_gamma [3072] |

The base SafeTensors weights are BF16 except the I32 maps and F32 iHC,
router biases, sinks, compressor gate/value, key norm and APE. In total:
1,578 BF16, 386 F32, four I32. Follow the actual header on quantized files.
For types 11/12/13/14/16/18/22/23 a 256-value block occupies respectively
110/144/176/210/66/98/82/136 bytes. Q8_0 uses 34 bytes per 32; NVFP4
uses 36 per 64. Counts exclude inter-tensor padding.

### Computation and GGUF keys

All keys in this table have prefix `hy_v4_flash.`. Values are from the
binary headers, cross-checked against the [Tencent config](https://huggingface.co/tencent/Hy4.1-flash/blob/e08355106a4203e212bc512c809912a28d2509ff/config.json).

| Key(s) | Value or rule |
|---|---|
| block_count, nextn_predict_layers, leading_dense_block_count | 43, 1, 1 AngelSlim; 42, absent, 1 Maya |
| context_length, embedding_length, feed_forward_length, vocab_size | 1048576, 3072, 13824, 120832 |
| hyper_connection.{count,epsilon,magnitude}, attention.layer_norm_rms_epsilon | 4, 1e-6, 2, 1e-5 |
| attention.{head_count,head_count_kv,sliding_window,sliding_window_pattern} | array of H, 1, 512, true for SWA; AngelSlim adds a final DSA element |
| attention.{q_lora_rank,kv_lora_rank,key_length,value_length,key_length_mla,value_length_mla} | 1024, 512, 576, 512, 256, 256 |
| attention.indexer.{head_count,key_length,top_k,kpool,kpool_select_tail,types} | 16, 128, 2048, 4, true, 42 booleans marking DSA only |
| rope.{dimension_count,freq_base,freq_base_swa} | 64, 10000000, 10000 |
| expert_{count,used_count,shared_count,latent_length,feed_forward_length} | 512, 16, 1, 1536, 1536 |
| expert_{gating_func,weights_norm,weights_scale}, swiglu_clamp_exp | 2 (sigmoid), true, 3.998, 10 per block |
| ple.{layers,ngram_size,heads_per_ngram}, embedding_length_per_layer_input | [1,11,21,31], 3, 8, 96 |
| ple.{layer_multipliers,head_offsets,head_vocab_sizes} | 12 multipliers, 64 global offsets, 64 distinct bucket counts |
| engram.{pad_token_id,token_map} | 120002, 120832 entries; tail 120818..120831 is identity |

- **Routing:** score all 512 from the full 3,072-vector. Rank by
  `sigmoid(logit) + bias`, then weight the selected 16 by the unbiased
  sigmoid divided by its selected sum, times 3.998. One shared expert is
  always on and is not one of the 16. Down-project to 1,536 before the
  routed experts. Clamp gate above at 10, up at both ±10, apply SwiGLU,
  reduce in the latent space, up-project and add the shared branch before
  the post-FFN norm. There are 20,992 routed expert slots, 656 picks/token.
- **DSA:** the normalized Q latent feeds 16 index heads of width 128. The
  normalized token key projects to value and gate. Pool groups of four by
  a channel-wise softmax of gate plus position bias; normalize and rotate
  at the group start. Score with weighted ReLU dot products scaled by
  1/sqrt(16 x 128). At up to 2,048 visible tokens use the whole prefix.
  Beyond that use 511 earlier groups plus the causal part of the current
  group: 2,045..2,048 positions. No second fine selection. A group containing
  future tokens must not supply a pooled key to its own queries.
- **RoPE:** default, interleaved MRoPE [12,10,10]. For text the rotated
  tail uses adjacent GGUF pairs with angle `p * theta^(-j/32)`, j=0..31.
  The same bases apply at 262,144 and 1,048,576; no YaRN factor or
  fourfold scaling. Keep absolute positions through SWA wrap. A declared
  length is not a validation result at either depth.
- **Tokenization:** GPT-2 BPE, `tokenizer.ggml.pre=hy_v4`, no automatic
  BOS/EOS, BOS 120000, EOS 120025, pad 120002. Tencent generation defaults
  are sampling, temperature 0.9, top_p 1, top_k -1. Use fixed IDs instead.
  Both Tencent generations, INT4, oQ and Maya share the `:opensource`
  template (SHA-256 `11b12531403da5726b7e1f6003f479043b05999e6746d39af949cbcdfd715c35`).
  AngelSlim embeds `:6124c78e` and different reasoning-effort options
  (SHA-256 `09a8ba8fb355300da43229ff491a47d64c98dcfd79eb5881b3c88738953c7b51`).
  Token strings and prompts must not be silently mixed across packages.

## Engram placement

Tencent config IDs are one-based. SafeTensors, oQ filenames and GGUF block
IDs are zero-based. The lookup values themselves total 63.361 billion,
not 63.5 billion rows. The [Maya sidecar specification](https://huggingface.co/peasantsmith/Hy4.1-Flash-Maya-GGUF/blob/aa76eaa985a566c411e2cc555c7f1b6b4e7e7dfe/Engram/README.md)
adds exactly two bytes per global row.

| Config / block | Rows | First global row | BF16 payload bytes | E4M3 payload bytes |
|---|---:|---:|---:|---:|
| 2 / 1 | 164,994,380 | 0 | 31,678,920,960 | 15,839,460,480 |
| 12 / 11 | 164,999,008 | 164,994,380 | 31,679,809,536 | 15,839,904,768 |
| 22 / 21 | 165,004,086 | 329,993,388 | 31,680,784,512 | 15,840,392,256 |
| 32 / 31 | 165,008,942 | 494,997,474 | 31,681,716,864 | 15,840,858,432 |
| Total | 660,006,416 | | 126,721,231,872 | 63,360,615,936 |

Each module uses eight bigram and eight trigram heads. Map the current and
previous two IDs, padding missing history with the mapped pad. Multiply
each by its module's corresponding unsigned 64-bit multiplier, XOR the
first two products and extend by XOR for trigrams. For each head take
the unsigned remainder by its own bucket count, then add its global offset.
Never restart offsets per module. Concatenate sixteen normalized 96-vectors.

Maya: `224 + row*96` in the .gguf_file; decode E4M3FN and multiply by
little-endian BF16 at `row*2` in the sidecar before RMSNorm (epsilon 2^-23).
AngelSlim split: `192 + row*96`, no scale file supplied. Positive scale
mostly cancels in RMSNorm, not exactly with epsilon. SPARK: use the actual
inline tensor offset and 102 bytes per Q8_0 row. A token requests 64 rows,
6,144 E4M3 bytes plus 128 scale bytes before page or direct-I/O overread.

On the first 64 rows of each module, the pinned Maya and AngelSlim Q3_K
E4M3 samples were identical. Relative L2 error vs Tencent BF16 was
0.02596 / 0.02617 / 0.02583 / 0.02589 after multiplying by Maya scales,
198.67..204.48 without them, **before** lookup normalization. This is a
256-row spot check, not a claim that the entire tables are interchangeable.

## Drafter and vision inventory

The [Tencent DFly2.1 description](https://huggingface.co/tencent/Hy4.1-flash/blob/e08355106a4203e212bc512c809912a28d2509ff/README.md#dfly21-for-speculative-decoding)
matches `num_nextn_predict_layers=0` in both HF releases: the DFly tensors
are under `model.dfly_layers`, not a sixth attention type or block 42.
The prior DFly2 block had six positions, slot0 fusion and hidden correction.
DFly2.1 uses a causal eight-position block (anchor plus up to seven drafts),
mask 120009, fuse012, no iHC and no hidden correction. Reuse the target's
KV and top-2,048 indices at 25,29,33,37,41. Do not allocate five extra
full-context caches. Keep scratch and rollback of unverified positions separate.

| Component | Names, shapes and counts |
|---|---|
| DFly2.1 BF16, 5 x 15 | Per layer: the two input norms [3072]; q_a [1024,3072], norm [1024], q_b [8192,1024]; kv_a [576,3072], norm [512], kv_b [14336,512]; sink [32], linear_gate [8192,3072], o_proj [3072,8192], post_proj_norm [3072]; dense gate/up [9216,3072], down [3072,9216] |
| Fusion, 6 | mtp_fusion.eh_proj [3072,6144], enorm/hnorm/gate/gate1/gate2 [3072] each |
| Correction, 7 | logit_correction.embed_norm/hidden_norm [3072], gate_proj/up_proj [3072,6144], down_proj [128,3072], out_proj [120832,128], slot_scale [7] |
| Output, 3 | final_norm [3072], confidence_head.proj weight [1,3200], bias [1]. BF16 DFly shares target head; INT4 stores its own FP8 copy |
| AngelSlim NextN, 36 | blk.42 repeats the non-Engram DSA + sparse FFN schema without the six hc tensors, plus nextn.eh_proj [6144,3072], nextn.{enorm,hnorm,shared_head_norm} [3072]. 21 matrices BF16 (SPARK Q8_0), 15 F32 tensors. No DFly tensors. Header presence does not prove draft quality or provenance |
| Vision embedding, 3 | vit.embeddings.patch_embedding [1152,3,16,16] + bias [1152], position_embedding [16385,1152] |
| Vision blocks, 27 x 16 | 16 heads; two layer norms with biases [1152]; Q/K/V/O [1152,1152] + bias [1152]; dense_h_to_4h [4304,1152] + bias [4304], dense_4h_to_h [1152,4304] + bias [1152] |
| Projector, 6 | vit.perceive.image_newline [3072], norm [1152], proj weights [4608,1152,2,2] and [3072,4608,1,1] with biases [4608] and [3072]. Vision not in the text-only budget |

### BF16 draft source for the K=7 packer

The [Tencent index](https://huggingface.co/tencent/Hy4.1-flash/blob/e08355106a4203e212bc512c809912a28d2509ff/model.safetensors.index.json)
maps every `model.dfly_layers.*` key to just
[model-00132-of-00132.safetensors](https://huggingface.co/tencent/Hy4.1-flash/blob/e08355106a4203e212bc512c809912a28d2509ff/model-00132-of-00132.safetensors).
That shard contains only the 91 BF16 tensors: 5 x 15 layer tensors, 6
fusion, 7 correction, 2 confidence and 1 final norm. The payload is
1,704,230,480 bytes (852,115,240 parameters); the file is 1,704,241,544
bytes. Expected SHA-256:
`0017e72ef2670e5b4ac205c8d5538b6ee4c6bd1ae5e94fc5c83c0fb61197e172`.

Use that file directly for conversion. No other Tencent shards are needed
to extract the draft weights. Inference still needs the target embedding,
LM head, KV and selected indices. The BF16 shard is not interchangeable
with a 96-tensor converted pack. No checked AngelSlim or Maya GGUF has
the five DFly layers. Neither SPARK nor a NextN block supplies them.

## Physical formats and working set

Values in GiB from GGUF block lengths, not unpacked allocations. Fixed is
all target weights except routed expert matrices and the table. File sizes
in the first column after the variant include metadata and padding; for
split packs this is shard 1 only. G/U/D means gate, up, down.

| Variant | File bytes | Fixed | Experts | NextN | G/U/D GGML types in 41 MoEs |
|---|---:|---:|---:|---:|---|
| Maya XS-8GB | 43,565,100,064 | 4.893 | 35.675 | 0 | 16/16/16 |
| Maya XS IQ2_XXS | 44,786,173,984 | 6.031 | 35.675 | 0 | 16/16/16 |
| Maya S IQ2_S | 52,970,756,128 | 6.059 | 43.269 | 0 | blocks 1..23 type 16; 24..41 type 18, all three. No type 22 |
| Maya M IQ3_XXS | 68,391,812,128 | 7.211 | 56.479 | 0 | 18 except 9,10,12..16 use 23 on all three |
| Angel IQ2_AH | 71,635,656,736 | 10.010 | 49.729 | 6.972 | 16/16/12 |
| Angel IQ2_CH | 62,736,392,224 | 10.010 | 41.440 | 6.972 | 16/16/18 |
| Angel Q3_K | 92,010,389,536 | 7.452 | 71.262 | 6.972 | 22 x 11/11/12, 19 x 12/12/12 |
| Angel Q4_K_M | 104,986,517,536 | 7.452 | 83.347 | 6.972 | 22 x 12/12/12, 19 x 12/12/14 |
| Angel SPARK-4Bit | 162,509,777,344 | 7.104 | 77.836 | 3.707 | 40/40/40 NVFP4; also 62.697 GiB inline Q8_0 table |

Q3_K uses type 12 gate/up on 1..6,9..11,13..15,17,20,23,27,32,33,36.
Q4_K_M uses type 14 down on 1..4,7,10,13,16,19,22,25,28,31,34,37..41.
All four Angel split tables share LFS SHA-256
`653156720fd560fea0f2c9b9cd5d25bef4b6946008d8624709e88bd3ad693ae3`.
Complete pack bytes including the second shard and, for Maya, the sidecar:
IQ2_AH 134,996,272,864; Q3_K 155,371,005,664; Maya S 117,651,385,120;
Maya M 133,072,441,120. Two Maya trunks can share one table and scale file.
Plan by actual GGML types, not the label. NVFP4 on sm_86 needs a suitable
unpack/kernel path; its file size is not evidence of a speed advantage.

- **Tencent INT4:** mixed compressed-tensors, not all INT4. All 41 packed
  gate_up/down are I32 [512,3072,192] / [512,1536,192], BF16 scales with
  last dimension 12 (groups of 128). FP8 block 128x128 on q_b, output
  and linear_gate in blocks 1..41, the same three plus three FFN matrices
  in each DFly layer, and a separate DFly head [120832,3072] with BF16
  [944,24] scales. Four logit-correction projections are packed I32,
  including out [120832,16], with scales and I64 shape pairs. Engram stays
  BF16. Totals: 1,579 BF16, 386 F32, 154 E4M3, 90 I32, four I64.
- **MLX oQ3.5e:** 683 U32, 2,349 BF16, 386 F32, four I32. In
  `language_model.model.layers.i.mlp.switch_mlp`, gate/up [512,1536,144]
  and down [512,1536,192] use 3/3/4 bits, each with BF16 scales and
  biases [512,1536,24]. Separate BF16 `engram-layer{1,11,21,31}.safetensors`
  and 96 DFly tensors under `language_model.dfly`. Not a GGUF pack.
- **Basalt:** metadata, layout and dense index sections passed directory
  SHA-256 checks. 1,257 names and shapes match the Maya target excluding
  123 routed tensors: 700 F32, 555 Q8_0, BF16 output and raw E4M3 table.
  Layout v6 stores each Q6_K expert in 5,806,080 bytes; 121,881,231,360
  bytes from offset 1,056,964,608. Table offset 130,946,170,880, vision
  1,044,398,496 bytes. Arch `hy4flash`; both mtp and dfly2 are null.

## RTX 3090 capacity at 262,144 tokens

Planning scenario, **not measured peak VRAM**. One sequence, text only,
no drafter, no snapshots, fixed weights counted once, complete sharding,
no replication. Allow 2.5 GiB per GPU for runtime, workspace and slack as
an assumption, not a measured upper bound. Quantized weights stay in their
stored format. Expanded/transposed weights, layer imbalance, pinned staging
and duplicated caches must be charged separately.

The fork's [KV layout](../engine/include/strata/hy4flash_gguf/kv_cache.hpp)
with explicit `STRATA_HY4_FLASH_KV=q8_0` uses 16 x 34 + 64 x 2 = 672 B
per position per layer. Default F16 is 1,152 B. The [indexer](../engine/src/hy4flash_gguf/indexer.cu)
stores 12 x (ceil(T/4) + 8) x 128 x 4 bytes plus tiny counters. The
[base engine](../engine/src/hy4flash_gguf/engine.cpp) reserves all 42
layers at T positions. A proposed SWA ring uses 12T + 30 x 512 rows,
before any extra verify history.

| Context | Linear Q8 + index | Ring Q8 + index | Linear F16 + index | Ring F16 + index |
|---|---:|---:|---:|---:|
| 262,144 | 7.266 | 2.353 | 12.188 | 3.767 |
| 1,048,576 | 29.063 | 9.385 | 48.750 | 15.017 |

Use the linear Q8 scenario for the table below, in GiB. Expert capacity
is `21.5 * GPUs - fixed - 7.26567`; cold is the minimum host weight
payload if only missing experts live in RAM. The percentage is **weight
bytes**, not a hit rate. A CPU lane keeping every expert in RAM needs the
full expert column of the previous table instead of just the cold amount.

| GPUs | Maya S: capacity / fraction / cold | Q3_K: capacity / fraction / cold | SPARK: capacity / fraction / cold |
|---|---|---|---|
| 1 x 24 | 8.18 / 18.9% / 35.09 | 6.78 / 9.5% / 64.48 | 7.13 / 9.2% / 70.71 |
| 2 x 24 | 29.68 / 68.6% / 13.59 | 28.28 / 39.7% / 42.98 | 28.63 / 36.8% / 49.21 |
| 4 x 24 | 72.68 / 100% / 0 | 71.28 / 100% / 0 nominal | 71.63 / 92.0% / 6.21 |

The nominal four-card Q3_K margin is **only 0.020 GiB**. Do not promise
all-resident operation. A ring would free about 4.91 GiB; full BF16
NextN would consume 6.97 GiB plus cache and scratch. DFly shares target
indices/KV but still needs its own weights and workspace. On the host,
budget 59.009 GiB for an in-RAM E4M3 table plus 1.229 GiB for Maya scales
(or 62.697 GiB for SPARK). Disk-backed access removes the requirement to
pin the table, not page-cache traffic or staging. With all expert weights,
an in-RAM table and no other costs, host totals are 103.51 GiB Maya S,
130.27 GiB Q3_K or 140.53 GiB SPARK; with NVMe and resident Maya scales
they are respectively 44.50, 71.26 or 77.84 GiB. These are not process RSS.

### Time model for W05 and W06

For one decode step fit `t_ms = a + misses * cost`. Here
`misses = sum_i 16 * (1 - held_out_hit_rate_i(N_i))`. Use actual byte
budgets by layer. Mean G/U/D bytes per expert are 2.111 MiB Maya S,
3.476 MiB Q3_K and 3.797 MiB SPARK. They are not all equal within a pack.
For PCIe, estimate exposed time from bytes divided by measured concurrent
link bandwidth plus launch and wait. Fit CPU misses separately. Regress
measured per-token times against missed picks at fixed placement, depth,
batch, KV and clocks. The intercept includes attention, dense work and
the all-hit path. If overlap or contention changes the slope, fit separate
regimes. Prefill uses unique misses per block, not one charge per pick.
No throughput, intercept or cost is inferred from these file sizes.

## Reference and reproduction

[hy41_parity_ref.py](../tools/hy41_parity_ref.py) reads local data only.
Metadata needs Python 3.10+; the CPU path uses NumPy and either gguf-py
or an explicit trusted libggml-base for block dequantization. No GPU,
remote model code or server is required. The 10,000-token bound is for
this diagnostic, not the model. It uses a quadratic causal mask. Use the
production engine for full-context testing.

```sh
python3 -B tools/test_hy41_parity_ref.py -v
python3 -B tools/hy41_parity_ref.py --headers-only "$trunk_prefix" "$table_prefix"
python3 -B tools/hy41_parity_ref.py "$trunk" "$table" --inventory inventory.json
head -n 1 engine-5120.ids | cut -d ' ' -f 1-16 > engine-16.ids
OPENBLAS_NUM_THREADS=4 python3 -B tools/hy41_parity_ref.py "$trunk" "$table" \
  --scales "$maya_scales" --ggml "$ggml_base" --ids engine-16.ids --out parity-16
OPENBLAS_NUM_THREADS=32 python3 -B tools/hy41_parity_ref.py "$trunk" "$table" \
  --scales "$maya_scales" --ggml "$ggml_base" --ids engine-5120.ids \
  --decode-start 4096 --workers 32 --batch-only --hidden --out teacher-5120
```

Omit `--scales` for standard AngelSlim and omit the second shard for SPARK.
Never substitute a prefix or partial transfer for complete inference inputs.
The separate commands publish fresh 1- and 16-token passes before the
full-length pass. They use FP32 dequantized weights and arithmetic, no
speculative decoding, no KV quantization. The small runs store each
stage, including the four-stream state after each block, plus a file-level
`SHA256SUMS` in each subdirectory. The long run saves logits for its first
16 positions, selected groups expanded to token IDs at the last position,
and all router choices. Compare the following in order:

1. Token IDs, mapped pad, global row IDs and Engram delta. Ensure history
   survives chunk boundaries and rolls back on rejected drafts.
2. Normalized, rotated KV, selected positions at 511/512 and 2047/2048,
   sink denominator and gated attention output. Verify sparse group ties.
3. FP32 router logits, selected IDs, latent expert sum, post-FFN and
   four-stream residual. The CPU oracle sums experts in ascending ID
   order, so other reduction orders need numerical comparison.
4. Result norm and `logits.npy` [positions,120832]. Compare top-1,
   max absolute error and KL; `prefix.json` is a self-consistency check,
   not agreement with an independent engine. Strata's `--dump-logits`
   stops before the last supplied token; append one extra ID and use
   `--prefix-tokens 1` to compare every causal row.
5. Separately test incremental decode, chunked prefill, multi-position
   verify, a second tool turn, rollback/eviction and the 256K edge. The
   short CPU checks do not pass a 2,048-position quality gate by themselves.

The rig run uses the first 5,120 tokens of `engine/src/hy4flash_gguf/engine.cpp`
at `115eccf26c9f`, tokenized with Tencent tokenizers JSON, no special IDs.
Space-separated decimal IDs with trailing LF have SHA-256
`3c6db9036770704b2a3446f6b0654c40597b0b37db8bf6a92fa01de99f05561f`.
Positions 0..4095 are a code prefix, the last 1,024 a teacher-forced
continuation. The label `decode` denotes those supplied continuation IDs,
not free generation. Do not train an answer profile as if they were live
answers. For captured sessions provide actual boundaries; without
`--decode-start` all rows are prefill.

The output contract is 209,920 JSONL records in token then block order,
`{pos,token_id,phase,block_id,true_top16}`, plus optional little-endian
`hidden.f16` [41,5120,3072] in block-major order. `coverage.json` computes
per-phase, per-layer exp(entropy) and held-out top-N coverage (80/20 time
split). With `--hidden` the tool writes the entire run in a private
temporary directory on the output filesystem. It validates every JSONL
record against the in-memory choices, checks the size and finiteness of
the hidden inputs and the per-phase coverage totals, then seals the
staged directory with `READY`. A single exclusive directory rename
publishes all files at once. Existing `READY` means skip, including when
another writer finishes during this run. An existing incomplete directory
is left untouched and reported as a conflict, even if it is empty.

Always compare distinct runs in distinct directories. The original CPU
run at `w01/teacher-5120` was already complete before the directory-level
publication change. It has block-major hidden inputs [41,5120,3072].
The separate GPU run at `20261225T115055Z-1c7f8ca0/fp32-5120` has
token-major inputs [5120,41,3072]. Do not mix hidden inputs and router
labels from different runs. Replaying the CPU command against the
completed directory skipped computation and preserved all three SHA-256
values recorded below. A fresh one-token smoke run using the staged path
matched all 272 checksums from the serial reference.

Tokens using the same expert share one dequantization of each of its
three projections per layer, not one per token. `--workers N` for N > 1
requires threadpoolctl. It runs long-batch heads and groups of routed
tokens in a thread pool, limits BLAS to one thread inside these jobs,
and reduces expert outputs in ascending expert order. Dense projections
outside the pool can still use threaded BLAS. The short runs retain the
serial schedule. `--batch-only` skips the two short passes during a
separate long run. Use fresh output directories.

### What was exercised

All 12 unit tests passed on the EPYC host with Python 3.10, NumPy
2.2.6 and threadpoolctl 3.6.0. The six stdlib tests also passed on the Mac; six numerical tests
were skipped there without NumPy. On the rig, a separate **partial** smoke
test used an available Maya-S prefix, the 16 actual table rows for token
653 fetched by range, and the SHA-verified scale file. With four BLAS
threads, blocks 0..2 produced finite states. The first sparse FFN picked
`218 242 6 245 454 288 402 185 33 488 304 176 37 358 169 471`.
The block-0 residual at token zero differed by at most 3.66e-7 between
one-token and 16-token inputs. Sampled Q8_0, Q6_K and IQ2_XXS values
matched between libggml-base and gguf-py. See `partial-smoke.json` for
the block norms and selected rows. This earlier smoke test was not an
end-to-end comparison.

### Verified Maya S run

The SSD2 trunk and NVMe2 table resumed at 7,109,243,994 and 8,921,001,945
bytes after checking contiguous extents and comparing the last 64 KiB
to the pinned remote ranges. Two 16-connection aria2c transfers completed
the remaining 100,301,126,349 bytes in 1,884 seconds (53.2 MB/s combined,
decimal). Both SHA checks and final renames completed 1,958 seconds after
start. This is a transfer measurement on this rig, not inference speed.

| File | Verified SHA-256 |
|---|---|
| Maya-S trunk | `2735a8f7fcb677122e5724da64f1b05392de485030a4930e67e165931157fa60` |
| Engram | `c05b98537a3753f2084b158a028435f0df41edf52452a21344790a17868def88` |
| BF16 scales | `93d1419ee6328e04dcbcc9e1a68028022c5336d3dd9336c6f7f8aac376ba503d` |
| 1/logits.npy | `d9d654b91dfc746e63d17207b8768ef890f1260283b023b85f5938ed8c4e8059` |
| 16/logits.npy | `95eb54dc3c3f624944c48f4d3e4fa43cccb22430b79962d20bb37312dde7eb96` |

After verification, the 1- and 16-token CPU passes together took 214.11 s
on the EPYC 7642 with four BLAS threads. Both sets of 272 files passed
their checksums, including all 42 post-FFN states. Position zero had top-1
20739 in both runs, KL 9.38e-13 and maximum absolute logit delta 9.30e-6.

An independent W02 run on GPU1 (RTX 3090, CUDA 13.3.33, engine 44307362c)
compared all 120,832 logits at these 16 positions. In
`--hy41-teacher-fp32`, 16/16 top tokens matched; mean KL(ref||GPU)
was 1.3652e-11, maximum 3.5899e-11. The default fast batch also matched
16/16 top tokens, but its mean KL 0.00493046 and maximum 0.01229677
**failed** the 1e-4 gate. This does not validate fast decoding. The
FP32 measurement is in the rig project under
`runs/20261225T115055Z-1c7f8ca0/fp32.metrics`; the fast comparison is
recorded in the W02 12:23 UTC entry of `SWARM_BOARD.md`.

### Teacher-forced trace

The 32-worker, 32-thread BLAS run on the same EPYC host finished in
557.36 s, including serialization and validation. The first 16 logits
rows matched the short CPU run on 16/16 top tokens with mean KL 3.60e-12,
maximum KL 1.25e-11 and maximum absolute logit difference 2.17e-5. All
656 ordered top-16 lists in those positions matched. This tests the
parallel schedule against the serial reference, not free generation.

| Output | Bytes | SHA-256 |
|---|---:|---|
| router_trace.jsonl | 28,447,297 | `93c1ed0cbcfe3de163fac8c7abab77436f31bf19e13ff36538fdf825f617e700` |
| hidden.f16 | 1,289,748,480 | `39fb16f58f73d49b122e942f5ffd7b072af316c149cad947f3e20d795146fc75` |
| coverage.json | 22,931 | `b16b1a28710abb6a911846918a259067f94fb31dd537702324023e177e0f5878` |

The marker covers 167,936 prefill and 41,984 forced continuation records.
Use the `teacher-5120` directory itself, not `teacher-5120/16`, as the
trace source. The following means give each of the 41 blocks equal weight.
The fixed top-N sets are fitted within each phase, not across phases.

| Phase (train/test tokens) | Effective experts | Top 32 | Top 64 | Top 128 | Top 256 |
|---|---:|---:|---:|---:|---:|
| Prefix (3276/820) | 249.01 | 37.75% | 53.35% | 70.76% | 88.49% |
| Continuation (819/205) | 233.96 | 35.57% | 50.64% | 66.60% | 84.96% |

For example, 128 slots per block on the held-out continuation miss 219.10
of the 656 picks per token on average. The fitted model would be
`a + 219.10 * cost` for that workload only. Neither parameter was measured
by this reference run. This is one code sequence, not an application mix.

### Verified AngelSlim Q3_K pack

Both final files matched the pinned LFS SHA-256 values. The checker
also compared all 1,416 tensor entries in the complete pack to the
earlier byte-range inventory, including types, shapes, offsets and sizes.

| Shard | File bytes | SHA-256 |
|---|---:|---|
| 1, target + NextN on SSD2 | 92,010,389,536 | `f254417f51860a692a5a09b3785704fc0befa26d162e21ef2f8c018a2a0ab335` |
| 2, Engram on NVMe2 | 63,360,616,128 | `653156720fd560fea0f2c9b9cd5d25bef4b6946008d8624709e88bd3ad693ae3` |

The Xet transfer averaged 38.08 MB/s in a 120-second sample before
handoff. The contiguous prefixes were 30,304,503,450 and 40,169,600,746
bytes with matching 64 KiB remote tails. Two 16-connection aria2c jobs
finished the remaining 84,896,901,468 bytes in 2,483.54 seconds (34.18 MB/s).
Both checksums and publications finished 2,727.52 seconds after handoff.
Another transfer shared the link for part of this run. This is not a
controlled comparison of download backends or a Q3_K inference result.

The separate Q3_K CPU check used the same 16 input IDs as Maya S, with
the native AngelSlim E4M3 table at offset 192 and no Maya scale sidecar.
Only the 42 target blocks ran; NextN was not used. With the two verified
shards, the trusted dequantization library and the saved input file:

```sh
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 -B tools/hy41_parity_ref.py \
  "$q3k_trunk" "$q3k_table" --ggml "$ggml_base" --ids engine-16.ids \
  --hidden --out parity-16-q3k
```

On the EPYC host the two passes and verification took 115.78 s. Each
pass had 272 valid checksums, including 42 block states. At position
zero the 1- and 16-token runs both selected ID 20739; KL was 9.23e-13
and maximum absolute logit difference was 1.29e-5. This is a CPU prefix
self-check, not a GPU parity or cross-quant quality measurement.

| FP32 file | Shape | SHA-256 |
|---|---|---|
| 1/logits.npy | [1,120832] | `bc40241afd3b105d1c818b4c7a665fbf356721580562ba3269e801f2f772865a` |
| 16/logits.npy | [16,120832] | `7ea5bf46431665a49acab280e6b13183475ad9fc9b2512f87abe422b42e49a92` |

### Verified Maya XS-8GB trunk

The existing W13 aria2c download passed a second full SHA-256 check:
`63dc212300285ae74f78e26cf0b58f0bc9b38b4f3c32f4ec0196beb340f4e02f`.
All 1,379 trunk shapes match ordinary XS. Exactly 252 attention matrices
change from Q6_K to Q4_K: q_a, q_b, kv_a_mqa, output, gate and v_b in
each of 42 layers. All 123 routed expert projections remain IQ2_XXS.
All eight Engram/PLE metadata fields match Maya S, including every token
map entry, head offset, bucket count and multiplier. The complete pack
with shared table and scales is 108,245,729,056 bytes, but only the
40.57 GiB trunk is incremental.

Under the same 1 x 24 GiB, 262,144-position planning assumptions, that
leaves 9.34 GiB for routed weights with linear Q8 KV (26.2% by bytes)
or 14.25 GiB with the SWA ring (40.0%). These are storage calculations,
not measured residency, throughput or evidence of an 8 GB fit.

## Rig handoff

- **Metadata:** project `/mnt/nvme/projects/hy41-strata-opt`, run
  `runs/20261225T111943Z-3871c2b1`. Pinned manifests at the run root;
  card/config/index/template files in repository-named subdirectories,
  shard headers, Basalt sections, sampled rows and expanded inventories
  in `headers/`. The old Maya documentation is from git object 82a77bf.
- **SSD2:** under `/mnt/ssd2/models/hy4.1-flash/`, Maya trunks in
  `peasantsmith/Maya-S/` and `peasantsmith/Maya-XS-8GB/` (the latter ends
  in `.gguf_file`), Q3_K shard 1 in `AngelSlim/`.
- **NVMe2:** under `/mnt/nvme2/models/hy4.1-flash/`, shared Maya table
  and scales in `peasantsmith/Engram/`, Q3_K shard 2 in `AngelSlim/`, and
  only Tencent shard 132 in `tencent/DFly2.1/` for the hot drafter. Maya S,
  XS-8GB, Q3_K and this BF16 shard total 318,291,732,392 bytes (296.43 GiB)
  with the common Maya table and scales counted once.
  SPARK transfer was cancelled; only its header sample is retained.
  No additional IQ2_AH download.
- **Verification:** `/mnt/nvme/projects/model-downloads/runs/20261225T111943Z-cd0564e9/w01.log`.
  Only a `verified` entry means full SHA-256 passed. The CPU jobs logged
  to `stages.log` and `q3k-parity-16.log` in the run. Outputs under
  `/mnt/nvme2/scratch/hy41-strata-opt/w01/` are `parity-16/` for Maya S,
  `teacher-5120/` for the long Maya S trace and `parity-16-q3k/` for
  Q3_K. Each short run includes both 1- and 16-position outputs. No GPU
  performance, measured VRAM or 256K pass is implied.
