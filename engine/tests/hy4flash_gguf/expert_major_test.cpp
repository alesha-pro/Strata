// Cross-process, full-vocabulary teacher forcing. The reference and candidate
// use separate runtimes because prompt policy switches are cached at startup.
#include "../core/gguf_fixture.hpp"
#include "pgemm_ref.hpp"
#include "strata/hy4flash_gguf/forward.hpp"
#include "strata/hy4flash_gguf/geometry.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/model_file.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>

using namespace strata::hy4_flash;
namespace {

// This is a scheduling fixture, not model weights or a throughput benchmark.
// Real routing width, two weight pools, a wider down plane after the first
// layer, no Engram reads. The indexed variant uses a 16 x 128 indexer and
// the engine's hybrid KV allocator. The real-model mode uses GGUF geometry.
Geometry small_geometry(bool native, bool indexed = false) {
    Geometry g;
    g.hidden_dim = 512; g.hc_mult = 4; g.hc_eps = 1e-6f; g.hc_magnitude = 2;
    g.rms_norm_eps = 1e-5f; g.vocab_size = 120832; g.dense_ff = 2048;
    g.n_experts = 512; g.top_k = 16; g.expert_dim = g.expert_ff = native ? 1536 : 256;
    g.routed_scale = 3.998f; g.swiglu_clamp = 10;
    g.q_lora_rank = 256; g.kv_lora_rank = 512; g.rope_dim = 64;
    g.qk_head_dim = g.v_head_dim = 256; g.rope_theta_sliding = 10000;
    g.sliding_window = 512; g.engram_head_dim = 96;
    g.trunk_blocks = g.block_count = native ? 2 : 3;
    for (int i = 0; i < g.trunk_blocks; ++i) g.layers.push_back({i, Attention::Sliding, 4, i});
    if (indexed) {
        g.layers.front().n_heads = 64;
        g.layers.back().n_heads = 32;
        g.layers.back().attention = Attention::Sparse;
        g.layers.back().has_indexer = true;
        g.rope_theta_sparse = 1e7f;
        g.idx_heads = 16; g.idx_key_dim = 128; g.idx_kpool = 4;
        g.idx_top_k = 2048; g.idx_select_tail = true;
    }
    return g;
}

void make_fixture(const std::string& path, bool wide_first, const std::string& samples = {}, bool indexed = false) {
    if (std::filesystem::exists(path)) throw std::runtime_error("fixture path already exists");
    std::vector<fixture::Tensor> ts;
    auto matrix = [&](const std::string& name, uint64_t x, uint64_t y, uint32_t type = 8, uint64_t z = 1) {
        ts.push_back({name + ".weight", {x, y}, type});
        if (z > 1) ts.back().shape.push_back(z);
    };
    auto vec = [&](const std::string& name, uint64_t n) { ts.push_back({name + ".weight", {n}, 0}); };
    const bool native = !samples.empty();
    const auto g = small_geometry(native, indexed);
    const int d = g.expert_dim;
    matrix("token_embd", 512, g.vocab_size);
    matrix("output", 512, g.vocab_size);
    matrix("output_hc_fn", 2048, 4);
    vec("output_hc_scale", 1); vec("output_hc_base", 4); vec("output_norm", 512);
    matrix("per_layer_token_embd", 96, 1);
    for (int i = 0; i < g.trunk_blocks; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        for (const char* h : {"hc_attn", "hc_ffn"}) {
            matrix(b+h+"_fn", 2048, 8); vec(b+h+"_scale", 2); vec(b+h+"_base", 8);
        }
        for (const char* name : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"})
            vec(b+name, 512);
        matrix(b+"attn_q_a", 512, 256); vec(b+"attn_q_a_norm", 256);
        const int heads = g.layers[i].n_heads;
        matrix(b+"attn_q_b", 256, heads*256); matrix(b+"attn_kv_a_mqa", 512, 576);
        vec(b+"attn_kv_a_norm", 512); vec(b+"attn_sinks", heads);
        matrix(b+"attn_k_b", 192, 512, 8, heads); matrix(b+"attn_v_b", 512, 256, 8, heads);
        matrix(b+"attn_gate", 512, heads*256); matrix(b+"attn_output", heads*256, 512);
        if (g.layers[i].has_indexer) {
            matrix(b+"indexer.attn_k", 512, 128);
            matrix(b+"indexer.attn_q_b", 256, 16 * 128);
            matrix(b+"indexer.proj", 512, 16, 0);
            vec(b+"indexer.k_norm", 128);
            matrix(b+"indexer_compressor_value", 128, 128);
            matrix(b+"indexer_compressor_gate", 128, 128);
            vec(b+"indexer_compressor_norm", 128);
            matrix(b+"indexer_compressor_ape", 128, 4, 0);
        }
        matrix(b+"ffn_gate_inp", 512, 512, 0);
        matrix(b+"ffn_routed_down", 512, d); matrix(b+"ffn_routed_up", d, 512);
        matrix(b+"ffn_gate_shexp", 512, d); matrix(b+"ffn_up_shexp", 512, d);
        matrix(b+"ffn_down_shexp", d, 512);
        const int gu = native ? (i ? 11 : 16) : 12;
        const int dn = native ? (i ? 12 : 16) : (i == (wide_first ? 0 : 1) ? 14 : 12);
        matrix(b+"ffn_gate_exps", d, d, gu, 512); matrix(b+"ffn_up_exps", d, d, gu, 512);
        matrix(b+"ffn_down_exps", d, d, dn, 512);
    }
    const auto file = fixture::write(path, {fixture::str("general.architecture", "hy_v4_flash")}, ts);
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    pgref::Rng random(14041);
    std::ifstream sample;
    for (size_t i = 0; i < ts.size(); ++i) {
        f.seekp(file.data_start + file.offsets[i]);
        const auto& t = ts[i];
        const size_t n = std::accumulate(t.shape.begin(), t.shape.end(), size_t{1}, std::multiplies<>());
        if (t.type == 0) {
            std::vector<float> x(n, 1.f);
            if (t.shape.size() > 1) for (float& v : x) v = float(random.uni() - 0.5) * .03f;
            f.write((const char*)x.data(), n * 4);
        } else if (native && t.name.find("_exps.weight") != std::string::npos) {
            // The input samples are one gate/up/down triplet each, as used by
            // hy41_moe_bench. Vary row order so a wrong slot cannot pass parity.
            if (t.name.find("gate_exps") != std::string::npos)
                sample = std::ifstream(samples + (t.type == 16 ? "/16-16.bin" : "/11-12.bin"), std::ios::binary);
            strata::TensorInfo info;
            info.shape = {1536,1536}; info.type = t.type;
            std::vector<char> plane(strata::tensor_payload_bytes(info));
            if (!sample.read(plane.data(), plane.size())) throw std::runtime_error("missing expert sample");
            for (int e = 0; e < g.n_experts; ++e) {
                const auto shift = (plane.size() / d) * e;
                f.write(plane.data()+shift, plane.size()-shift);
                f.write(plane.data(), shift);
            }
        } else {
            auto x = pgref::random_matrix(random, t.type, n / t.shape[0], t.shape[0]);
            // The single-product stress generator includes large scales that
            // overflow FP16 after several chained projections. Keep quant codes,
            // but give the synthetic network bounded, format-specific scales.
            for (size_t off = 0; off < x.size(); off += pgref::block_bytes(t.type)) {
                if (t.type == 8) pgref::wr16(x.data()+off, 0x0c00); // 2^-12
                if (t.type == 12) {
                    pgref::wr16(x.data()+off, 0x0400);
                    pgref::wr16(x.data()+off+2, 0x1000);
                }
                if (t.type == 14) pgref::wr16(x.data()+off+208, 0x0100);
            }
            f.write((const char*)x.data(), x.size());
        }
        if (!f) throw std::runtime_error("fixture write failed");
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 3 && std::string(argv[1]) == "--make-fixture") { make_fixture(argv[2], false); return 0; }
    if (argc == 3 && std::string(argv[1]) == "--make-wide-first") { make_fixture(argv[2], true); return 0; }
    if (argc == 4 && std::string(argv[1]) == "--make-native") { make_fixture(argv[2], false, argv[3]); return 0; }
    if (argc == 4 && std::string(argv[1]) == "--make-indexed") { make_fixture(argv[2], false, argv[3], true); return 0; }
    if (argc != 9) throw std::runtime_error(
        "usage: hy4_flash_expert_major_test MODEL PACK|fixture|native|indexed IDS|- PREFIX POSITIONS EXPERT_MiB write|check FILE");
    const bool indexed = std::string(argv[2]) == "indexed";
    const bool native = indexed || std::string(argv[2]) == "native";
    const bool synthetic = native || std::string(argv[2]) == "fixture", write = std::string(argv[7]) == "write";
    const int prefix = std::stoi(argv[4]), positions = std::stoi(argv[5]), mib = std::stoi(argv[6]);
    if (prefix <= 0 || positions < 1 || mib <= 0 || (!write && std::string(argv[7]) != "check"))
        throw std::runtime_error("invalid test parameters");
    const int context = prefix + positions - 1;
    Geometry g;
    std::string err;
    if (synthetic) g = small_geometry(native, indexed);
    else {
        auto model = strata::GgufModel::open(argv[1]);
        err = read_geometry(model.meta(), g, context, model.find("per_layer_token_embd.weight"));
        if (!err.empty()) throw std::runtime_error(err);
    }
    std::vector<int32_t> ids(context);
    if (synthetic && std::string(argv[3]) == "-") {
        pgref::Rng r(41);
        for (int32_t& id : ids) id = (int32_t)(r.u() % g.vocab_size);
    } else {
        std::ifstream in(argv[3]);
        for (int32_t& id : ids) {
            if (!(in >> id) || id < 0 || id >= g.vocab_size)
                throw std::runtime_error("short or invalid token sequence");
            if (in.peek() == ',') in.get();
        }
    }
    if (write && std::filesystem::exists(argv[8])) throw std::runtime_error("reference path already exists");
    std::fstream rows(argv[8], std::ios::binary | (write ? std::ios::out : std::ios::in));
    if (!rows) throw std::runtime_error("cannot open reference rows");
    KvCache cache;
    const char* tile = std::getenv("STRATA_HY4_FLASH_PREFILL_CHUNK");
    const bool initialized = indexed ?
        kv_cache_init(cache, g, context, tile ? std::max(2048, std::atoi(tile)) : 2048, err) :
        kv_cache_init(cache, g.trunk_blocks, g.kv_lora_rank, g.rope_dim, context, err);
    if (!initialized)
        throw std::runtime_error(err);
    DenseResidency dense;
    if (synthetic) dense.token_map = {0};
    ForwardOptions opt;
    opt.cache = &cache; opt.dense = &dense; opt.history = &ids; opt.logits_last_only = true;
    opt.expert_vram_bytes = (size_t)mib << 20;
    if (!prepare_experts(argv[1], g, opt, err)) throw std::runtime_error(err);
    opt.hy41_direct = native;
    const int block = prefill_prompt_chunk(g, opt, prefix);
    std::vector<float> logits, ref(g.vocab_size);
    auto run = [&](int at, int count, bool want) {
        opt.want_logits = want;
        std::vector<int32_t> tokens(ids.begin()+at, ids.begin()+at+count);
        if (!forward_prefill(argv[1], g, argv[2], tokens, logits, err, opt)) throw std::runtime_error(err);
        if (cache.len != at + count) throw std::runtime_error("incorrect KV position");
    };
    const auto start = std::chrono::steady_clock::now();
    for (int at = 0; at < prefix; at += block) {
        const int n = std::min(block, prefix-at);
        run(at, n, at+n == prefix);
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("input=%s prefix=%d block=%d prefill_s=%.6f slots=%d filled=%d\n",
                synthetic ? "synthetic" : "model", prefix, block, seconds, dense.tier_slots, dense.tier_filled);
    if (!synthetic) std::printf("cold_prefill_tps=%.3f\n", prefix / seconds);
    for (int pos = 0; pos < positions; ++pos) {
        if (pos) run(prefix + pos - 1, 1, true);
        if (logits.size() != ref.size() || !std::all_of(logits.begin(), logits.end(), [](float x){return std::isfinite(x);})
            || *std::max_element(logits.begin(), logits.end()) == *std::min_element(logits.begin(), logits.end()))
            throw std::runtime_error("invalid logit row");
        if (write) rows.write((const char*)logits.data(), logits.size()*4);
        else {
            rows.read((char*)ref.data(), ref.size()*4);
            if (std::memcmp(ref.data(), logits.data(), ref.size()*4))
                throw std::runtime_error("first FP32 row mismatch at continuation position " + std::to_string(pos));
        }
        if (!rows) throw std::runtime_error("reference I/O failed");
    }
    if (!write && rows.peek() != EOF) throw std::runtime_error("trailing reference rows");
    std::printf("%s rows=%d vocab=%d\n", write ? "wrote" : "bitwise match", positions, g.vocab_size);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"expert-major test: %s\n", e.what());
    return 1;
}
