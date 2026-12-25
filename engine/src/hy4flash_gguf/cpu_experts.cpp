#include "strata/hy4flash_gguf/cpu_experts.hpp"
#include "strata/hy4flash_gguf/cpu/pool.hpp"
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "strata/quant/fp16.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <stdexcept>

namespace strata::hy4_flash {


struct CpuExperts::Impl {
    cpu::ExpertPool pool;
    std::mutex mutex;
    std::mutex reduce_mutex;
    std::vector<float> masked_parts;
    alignas(64) std::array<uint8_t, cpu::kNativeActBytes> activation{};
    std::array<cpu::NativeFmt, 16> formats{};
    std::array<cpu::ExpertJobMulti, 16> jobs{};
    alignas(64) uint8_t window_activations[kWindowTokens][cpu::kNativeActBytes]{};
    std::array<cpu::NativeFmt, kWindowEntries> window_formats{};
    std::array<cpu::ExpertJobMulti, kWindowEntries> window_jobs{};
    Impl(int workers, bool spread) : pool(workers > 0 ? workers : 8, true, !spread, cpu::PoolAffinity::All, 0, spread) {
        if (spread) std::fprintf(stderr,"HY4_FLASH_SMART_CPU tier=%s %s\n",
                                 cpu::own_rows::best().name, pool.placement_line().c_str());
        // The adaptive split uses the first CPU job to estimate execution cost.
        pool.prepare_split_multi_native();
    }
};

CpuExperts::CpuExperts(int workers, bool spread_ccx) {
    if (!cpu::native_experts_available())
        throw std::runtime_error("hy4-flash CPU experts require native CPU kernels");
    impl_ = std::make_unique<Impl>(workers, spread_ccx);
}
CpuExperts::~CpuExperts() = default;

bool CpuExperts::weighted_half(const float* parts, const float* weights, const uint32_t* masks,
                               int tokens, int dim, uint16_t* sums) {
    if (!parts || !weights || !masks || !sums || tokens < 1 || tokens > kWindowTokens || dim <= 0) return false;
    for (int t = 0; t < tokens; ++t) {
        if (masks[t] >> kWindowTopK) return false;
        const auto* p = parts + size_t(t)*kWindowTopK*dim;
        const auto* w = weights + t*kWindowTopK;
        auto* dst = sums + size_t(t)*dim;
#if defined(STRATA_OWN_ROWS_X86)
        if (dim % 8 == 0 && cpu::own_rows::best().tier != cpu::own_rows::Tier::Scalar) {
            if (!cpu::own_rows::weighted_half_avx2(p,w,masks[t],dim,dst)) return false;
            continue;
        }
#endif
        for (int i=0; i<dim; ++i) {
            float sum = 0;
            for (int j=0; j<kWindowTopK; ++j)
                if (masks[t] & (1u<<j)) sum = std::fmaf(p[size_t(j)*dim+i],w[j],sum);
            dst[i] = quant::fp32_to_fp16(sum);
            if ((dst[i] & 0x7c00) == 0x7c00) return false;
        }
    }
    return true;
}

static bool make_base_format(int gu_type, int down_type, int64_t dim, int64_t ff, float clamp,
                             cpu::NativeFmt& out, std::string& err) {
    // Native Q4_K/Q6_K trunk rows, plus the Q8_0 rows the MTP draft block is stored in. Every plane type, width and
    // buffer limit is checked by native_fmt, with a message; nothing is silently switched to another format.
    if (!std::isfinite(clamp) || clamp < 0.f) {
        err = "hy4-flash CPU experts: invalid SwiGLU clamp"; return false;
    }
    cpu::NativeFmt f{};
    if (!cpu::native_fmt(gu_type, down_type, dim, ff, f, err)) { err = "hy4-flash CPU experts: " + err; return false; }
    f.swiglu_clamp = clamp;
    out = f;
    return true;
}

// Keep legacy callers on rule E. The smart cache selects its activation contract per layer.
bool CpuExperts::make_format(int gu_type, int down_type, int64_t dim, int64_t ff, float clamp,
                             cpu::NativeFmt& out, std::string& err, bool /*gpu_compatible*/) {
    return make_base_format(gu_type, down_type, dim, ff, clamp, out, err);
}

static bool validate_layer(const cpu::NativeFmt& layer, cpu::NativeFmt& f, std::string& err) {
    if (!make_base_format(layer.gu_type, layer.d_type, layer.n_embd, layer.n_ff,
                     layer.swiglu_clamp, f, err)) return false;
    // The adapter accepts the unrotated native hy4-flash layout, not a hidden Hadamard/scaled variant.
    if (layer.had_gu || layer.had_d) {
        err = "hy4-flash CPU experts: rotated/scaled layouts are unsupported"; return false;
    }
    f.q8_1 = layer.q8_1;
    return true;
}

bool CpuExperts::compute(const cpu::NativeFmt& layer,
                         const uint8_t* const gates[16], const uint8_t* const ups[16],
                         const uint8_t* const downs[16], const int* ranks, int count,
                         const float* input, float* parts, std::string& err) {
    if (count < 0 || count > 16) { err = "hy4-flash CPU experts: count must be in [0,16]"; return false; }
    if (count == 0) return true;
    if (!gates || !ups || !downs || !ranks || !input || !parts) {
        err = "hy4-flash CPU experts: null batch argument"; return false;
    }
    cpu::NativeFmt f{};
    if (!validate_layer(layer, f, err)) return false;
    unsigned seen = 0;
    for (int j = 0; j < count; ++j) {
        if (ranks[j] < 0 || ranks[j] >= 16 || (seen & (1u << ranks[j])) ||
            !gates[j] || !ups[j] || !downs[j]) {
            err = "hy4-flash CPU experts: invalid/duplicate rank or null weight plane"; return false;
        }
        seen |= 1u << ranks[j];
    }
    for (int64_t i = 0; i < f.n_embd; ++i)
        if (!std::isfinite(input[i])) { err = "hy4-flash CPU experts: non-finite input"; return false; }
    try {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        cpu::native_quant_act(f, input, impl_->activation.data());
        for (int j = 0; j < count; ++j) {
            auto& fmt = impl_->formats[j];
            fmt = f;
            fmt.gate_data = gates[j]; fmt.up_data = ups[j]; fmt.down_data = downs[j];
            auto& job = impl_->jobs[j];
            job = cpu::ExpertJobMulti{};
            job.blob = gates[j]; job.fmt = &fmt; job.nt = 1;
            job.nact[0] = impl_->activation.data();
            job.out[0] = parts + (size_t) ranks[j] * (size_t) f.n_embd;
        }
        impl_->pool.run_split_multi_native(f, impl_->jobs.data(), count,
                                           cpu::NativeArithmetic::WindowInvariant);
        for (int j = 0; j < count; ++j)
            for (int64_t i = 0; i < f.n_embd; ++i)
                if (!std::isfinite(parts[(size_t) ranks[j] * (size_t) f.n_embd + i])) {
                    err = "hy4-flash CPU experts: non-finite result"; return false;
                }
        return true;
    } catch (const std::exception& e) {
        err = std::string("hy4-flash CPU experts: ") + e.what(); return false;
    }
}

bool CpuExperts::compute_masked(const cpu::NativeFmt& layer, const uint8_t* const planes[3],
                                const int32_t* ids, const float* weights, const uint32_t* masks,
                                int tokens, const float* input, uint16_t* sums, std::string& err, int* unique,
                                float* rank_parts, const void* packed_q81) {
    if (!planes || !planes[0] || !planes[1] || !planes[2] || !ids || !weights || !masks ||
        (!input && !packed_q81) || (!sums && !rank_parts) || tokens < 1 || tokens > kWindowTokens) {
        err = "invalid masked expert batch"; return false;
    }
    cpu::NativeFmt f;
    if (!validate_layer(layer, f, err)) return false;
    std::lock_guard<std::mutex> lock(impl_->reduce_mutex);
    const size_t size = kWindowEntries * size_t(f.n_embd);
    if (!rank_parts && impl_->masked_parts.size() < size) impl_->masked_parts.resize(size);
    WindowJob jobs[kWindowEntries];
    int16_t index[512] = {}; // one-based: zero means not selected yet
    int count = 0;
    for (int t=0; t<tokens; ++t) {
        if (masks[t] >> kWindowTopK) { err = "invalid CPU mask"; return false; }
        for (int r=0; r<kWindowTopK; ++r) if (masks[t] & (1u<<r)) {
            const int e=t*kWindowTopK+r, id=ids[e];
            if (id<0 || id>=512 || !std::isfinite(weights[e])) { err = "invalid CPU route"; return false; }
            if (!index[id]) {
                auto& j=jobs[count];
                j.plane[0]=planes[0]+size_t(id)*f.up_off;
                j.plane[1]=planes[1]+size_t(id)*f.up_off;
                j.plane[2]=planes[2]+size_t(id)*(f.bytes-f.down_off);
                index[id]=int16_t(++count);
            }
            auto& job=jobs[index[id]-1];
            if (job.count && job.entries[job.count-1]/kWindowTopK == t) {
                err = "duplicate CPU expert in token"; return false;
            }
            job.entries[job.count++]=e;
        }
    }
    if (unique) *unique = count;
    float* parts = rank_parts ? rank_parts : impl_->masked_parts.data();
    if (count && !compute_window(f,jobs,count,tokens,input,parts,err,packed_q81)) return false;
    if (rank_parts) return true;
    if (!weighted_half(parts,weights,masks,tokens,int(f.n_embd),sums)) {
        err = "non-finite FP16 expert sum"; return false;
    }
    return true;
}

bool CpuExperts::compute_window(const cpu::NativeFmt& layer, const WindowJob* jobs, int count,
                                int tokens, const float* input, float* parts, std::string& err,
                                const void* packed_q81) {
    static_assert(kWindowTokens <= cpu::MAXT);
    if (!jobs || (packed_q81 ? !layer.q8_1 : !input) || !parts || tokens < 1 || tokens > kWindowTokens ||
        count < 1 || count > tokens * kWindowTopK) {
        err = "invalid CPU expert window";
        return false;
    }
    cpu::NativeFmt f{};
    if (!validate_layer(layer, f, err)) return false;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    bool quantized[kWindowTokens] = {};
    bool assigned[kWindowEntries] = {};
    for (int j = 0; j < count; ++j) {
        const auto& source = jobs[j];
        if (source.count < 1 || source.count > tokens ||
            !source.plane[0] || !source.plane[1] || !source.plane[2]) {
            err = "invalid CPU window expert";
            return false;
        }
        auto& fmt = impl_->window_formats[j];
        fmt = f;
        fmt.gate_data = source.plane[0];
        fmt.up_data = source.plane[1];
        fmt.down_data = source.plane[2];
        auto& job = impl_->window_jobs[j];
        job.fmt = &fmt;
        job.blob = fmt.gate_data;
        job.nt = source.count;
        for (int i = 0; i < source.count; ++i) {
            const int entry = source.entries[i];
            if (entry < 0 || entry >= tokens * kWindowTopK || assigned[entry]) {
                err = "invalid CPU window output rank";
                return false;
            }
            assigned[entry] = true;
            const int t = entry / kWindowTopK;
            if (!packed_q81 && !quantized[t]) {
                const float* x = input + size_t(t) * f.n_embd;
                for (int d = 0; d < f.n_embd; ++d) {
                    if (!std::isfinite(x[d])) {
                        err = "non-finite CPU window input";
                        return false;
                    }
                }
                cpu::native_quant_act(f, x, impl_->window_activations[t]);
                quantized[t] = true;
            }
            job.nact[i] = packed_q81 ? static_cast<const uint8_t*>(packed_q81) + t*f.act_bytes
                                     : impl_->window_activations[t];
            job.out[i] = parts + size_t(entry) * f.n_embd;
        }
    }
    impl_->pool.run_split_multi_native(f, impl_->window_jobs.data(), count,
                                       cpu::NativeArithmetic::WindowInvariant);
    for (int j = 0; j < count; ++j) {
        const auto& job = impl_->window_jobs[j];
        for (int i = 0; i < job.nt; ++i) {
            for (int d = 0; d < f.n_embd; ++d) {
                if (!std::isfinite(job.out[i][d])) {
                    err = "non-finite CPU window output";
                    return false;
                }
            }
        }
    }
    return true;
}
} // namespace strata::hy4_flash
