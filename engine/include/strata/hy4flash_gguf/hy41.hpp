#pragma once

#include "strata/hy4flash_gguf/geometry.hpp"
#include "strata/hy4flash_gguf/model_file.hpp"

namespace strata::hy4_flash {

// The direct path has no pack index to cross-check. Validate dimensions
// before constructing any fixed-width CUDA views. GGUF dimension 0 is inner.
inline void load_hy41(const GgufModel& model, Geometry& g) {
    if (g.trunk_blocks != 42 || g.dense_blocks != 1 || g.n_mtp_blocks > 1 ||
        g.hidden_dim != 3072 || g.hc_mult != 4 || g.vocab_size != 120832 || g.dense_ff != 13824 ||
        g.n_experts != 512 || g.top_k != 16 || g.expert_dim != 1536 || g.expert_ff != 1536 ||
        g.n_shared_experts != 1 || g.gating_func != 2 || !g.routed_scale_normalized ||
        g.sliding_window != 512 || g.q_lora_rank != 1024 || g.kv_lora_rank != 512 ||
        g.qk_head_dim != 256 || g.v_head_dim != 256 || g.rope_dim != 64 || g.kv_a_width != 576 ||
        g.rope_theta_sparse != 10000000.f || g.rope_theta_sliding != 10000.f ||
        g.idx_heads != 16 || g.idx_key_dim != 128 || g.idx_kpool != 4 || g.idx_top_k != 2048 ||
        !g.idx_select_tail || g.engram_tables.size() != 4 || g.engram_total_rows != 660006416 ||
        g.engram_heads != 16 || g.engram_head_dim != 96 || g.engram_ngram_size != 3 ||
        (g.engram_table_type != 43 && g.engram_table_type != 8) ||
        g.max_context != 1048576)
        throw std::runtime_error("unexpected Hy4.1-Flash target geometry");

    const auto& meta = model.meta();
    const auto* map = meta.get("hy_v4_flash.engram.token_map");
    if (!map || map->type != MetaType::ARRAY || map->elem != MetaType::I32 ||
        map->count != static_cast<uint64_t>(g.vocab_size))
        throw std::runtime_error("expected hy_v4_flash.engram.token_map with one int32 per token");
    g.token_map.resize(map->count);
    if (!meta.pread_at(map->array_offset, g.token_map.data(), map->count * sizeof(int32_t)))
        throw std::runtime_error("short read on hy_v4_flash.engram.token_map");

    std::string prefix;
    const auto require = [&](const char* name, std::vector<uint64_t> shape, bool f32 = false) {
        size_t shard = 0;
        const auto* t = model.find(prefix + name, &shard);
        if (!t || t->shape != shape || (f32 && t->type != 0) || !model.in_bounds(*t, shard))
            throw std::runtime_error("missing, truncated or incompatible tensor: " + prefix + name);
    };
    require("per_layer_token_embd.weight", {96, 660006416});
    require("token_embd.weight", {3072, 120832});
    require("output.weight", {3072, 120832});
    require("output_hc_fn.weight", {12288, 4});
    require("output_hc_base.weight", {4}, true);
    require("output_hc_scale.weight", {1}, true);
    require("output_norm.weight", {3072}, true);
    for (const auto& l : g.layers) {
        const int b = l.block_id;
        prefix = "blk." + std::to_string(b) + ".";
        const bool sparse = b == 0 || b % 4 == 1 || l.is_mtp;
        const uint64_t heads = sparse ? 32 : 64;
        const bool lookup = b < 32 && b % 10 == 1;
        if (l.has_indexer != sparse || l.n_heads != int(heads) || (l.engram_table >= 0) != lookup)
            throw std::runtime_error("wrong Hy4.1 attention or Engram pattern at " + prefix);
        for (auto name : {"attn_norm.weight", "ffn_norm.weight", "post_attention_norm.weight", "post_ffw_norm.weight"})
            require(name, {3072}, true);
        require("attn_sinks.weight", {heads}, true);
        require("attn_q_a.weight", {3072, 1024});
        require("attn_q_a_norm.weight", {1024}, true);
        require("attn_q_b.weight", {1024, 256 * heads});
        require("attn_kv_a_mqa.weight", {3072, 576});
        require("attn_kv_a_norm.weight", {512}, true);
        require("attn_k_b.weight", {192, 512, heads});
        require("attn_v_b.weight", {512, 256, heads});
        require("attn_gate.weight", {3072, 256 * heads});
        require("attn_output.weight", {256 * heads, 3072});
        if (l.is_mtp) {
            require("nextn.eh_proj.weight", {6144, 3072});
            for (auto name : {"nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight"})
                require(name, {3072}, true);
        } else {
            for (auto name : {"hc_attn_fn.weight", "hc_ffn_fn.weight"}) require(name, {12288, 8});
            for (auto name : {"hc_attn_base.weight", "hc_ffn_base.weight"}) require(name, {8}, true);
            for (auto name : {"hc_attn_scale.weight", "hc_ffn_scale.weight"}) require(name, {2}, true);
        }
        if (sparse) {
            require("indexer.attn_k.weight", {3072, 128});
            require("indexer.attn_q_b.weight", {1024, 2048});
            require("indexer.k_norm.weight", {128}, true);
            require("indexer.proj.weight", {3072, 16});
            require("indexer_compressor_ape.weight", {128, 4}, true);
            require("indexer_compressor_gate.weight", {128, 128});
            require("indexer_compressor_value.weight", {128, 128});
            require("indexer_compressor_norm.weight", {128}, true);
        }
        if (lookup) {
            require("engram_gate.weight", {3072, 4}, true);
            require("engram_hc_scale.weight", {3072, 4}, true);
            require("engram_kv.weight", {1536, 15360});
            require("engram_kv_b.weight", {3072, 5}, true);
            require("engram_lookup_norm.weight", {96, 16}, true);
            require("engram_pre_gamma.weight", {3072}, true);
        }
        if (b == 0) {
            require("ffn_down.weight", {13824, 3072});
            require("ffn_gate.weight", {3072, 13824});
            require("ffn_up.weight", {3072, 13824});
        } else {
            require("exp_probs_b.bias", {512}, true);
            require("ffn_gate_inp.weight", {3072, 512}, true);
            for (auto name : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
                require(name, {1536, 1536, 512});
            for (auto name : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_routed_down.weight"})
                require(name, {3072, 1536});
            for (auto name : {"ffn_down_shexp.weight", "ffn_routed_up.weight"}) require(name, {1536, 3072});
        }
    }
}
} // namespace strata::hy4_flash
