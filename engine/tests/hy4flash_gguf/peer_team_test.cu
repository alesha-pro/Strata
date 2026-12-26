// SPDX-License-Identifier: MIT
// One synthetic Hy4 layer with distinct Q8_0 experts. No model required.
#include "peer_team.hpp"
#include "peer_plan.hpp"
#include "peer_prompt.hpp"
#include "peer_reduce.cuh"
#include "peer_attention.hpp"
#include "pgemm/dense_gemm.hpp"
#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/mat.hpp"
#include "strata/hy4flash_gguf/cpu_experts.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::hy4_flash;
using namespace strata::hy4_flash::peer;

// A resumed prompt may reuse complete identical GEMMs followed by
// verifier columns, but must not turn a generated row into part of a GEMM.
static_assert(prompt_batch(3,8192,129)==128 && prompt_passes(3,8192,129)==2);
static_assert(prompt_passes(3,8192,8192+4096+128+9)==5);
static_assert(saved_rows(129,577,8192)==255);
static_assert(saved_rows(4100,4520,8192)==4223);
static_assert(reusable_rows(184,184,262,4,8192)==128);
static_assert(reusable_rows(184,184,251,4,8192)==184);
static_assert(reusable_rows(4190,4224,4200,4,8192)==4096);
static_assert(reusable_rows(4188,4188,8200,4,8192)==0);

template<class T> T* gpu(size_t n, const T* src = nullptr) {
    T* p;
    check(cudaMalloc(&p, n*sizeof(T)), "test buffer");
    if (src) check(cudaMemcpy(p, src, n*sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}

static void check_moe_layout(Team& team, const void* matrix, cudaStream_t s) {
    // Exercise the caller too. A Team::moe test alone cannot detect a
    // mismatch between the primary's scratch planner and latent_moe.
    constexpr int m = 257, width = 3072;
    const auto compact = latent_moe_scratch_bytes(width,dim,dim,experts,picks,m,8,8,8,0,0,false,true);
    const auto full = latent_moe_scratch_bytes(width,dim,dim,experts,picks,m,8,8,8);
    auto* arena = gpu<char>(full);
    std::vector<float> input(m*width,0.125f), norm(width,1.f);
    auto* x = gpu(input.size(),input.data());
    auto* y = gpu<float>(input.size());
    auto* post = gpu(norm.size(),norm.data());
    auto* router = gpu<float>(experts*width);
    check(cudaMemsetAsync(router,0,experts*width*sizeof(float),s),"router");
    LatentMoeWeights w{};
    w.block = 1;
    w.team = &team;
    w.gate_inp = router;
    w.post_norm = post;
    w.routed_down = w.routed_up = w.gate_shexp = w.up_shexp = w.down_shexp = matrix;
    w.routed_down_type = w.routed_up_type = w.gate_shexp_type = w.up_shexp_type = w.down_shexp_type = 8;
    w.gate_exps_type = w.up_exps_type = w.down_exps_type = 8;
    LatentMoeTrace trace{};
    latent_moe(x,w,width,dim,dim,experts,picks,m,1.f,7.f,1e-6f,y,arena,s,&trace);
    check(cudaStreamSynchronize(s),"layer synchronization");
    const auto within = [&](const float* p, size_t elems) {
        return p && reinterpret_cast<const char*>(p) >= arena &&
            reinterpret_cast<const char*>(p+elems) <= arena+compact;
    };
    if (trace.parts || !within(trace.latent,m*dim) || !within(trace.shexp,m*width) ||
        !within(trace.first_up,dim))
        throw std::runtime_error("peer MoE offsets exceed compact scratch");
    std::printf("peer MoE T=%d within %zu bytes\n",m,compact);
    for (void* ptr : std::vector<void*>{arena,x,y,post,router}) check(cudaFree(ptr),"free layer");
}

static void check_index(Team& team, int m, int live, int fmt, cudaStream_t s) {
    // Uneven rank boundaries, the four-position tail and a non-vector-aligned
    // pool count. At 256K the two-rank test crosses a local score stripe.
    constexpr int cells = 2048, top = 511;
    std::mt19937 gen(73);
    std::vector<float> q(m*16*128), weights(m*16), keys(live*128);
    for (auto* a : {&q, &weights, &keys})
        for (float& f : *a) f = (int(gen()%4096)-2048)/2048.f;
    std::vector<int32_t> pos(m), ref(m*cells), result(m*cells);
    for (int t = 0; t < m; ++t) pos[t] = live*4-m+t;
    auto* dq = gpu(q.size(),q.data());
    auto* dw = gpu(weights.size(),weights.data());
    auto* dk = gpu(keys.size(),keys.data());
    auto* pooled = gpu<char>(live*indexer_pool_row_bytes(128,fmt));
    auto* dp = gpu(pos.size(),pos.data());
    auto* out = gpu<int32_t>(ref.size());
    auto* scores = gpu<float>(size_t(live)*m);
    indexer_quantize_pooled(dk,pooled,128,live,fmt,s);
    indexer_score_and_select(dq,dw,pooled,fmt,scores,out,live,live,m,4,top,cells,dp,true,true,s);
    check(cudaMemcpyAsync(ref.data(),out,ref.size()*4,cudaMemcpyDeviceToHost,s),"index reference");
    check(cudaMemsetAsync(out,0x80,ref.size()*4,s),"poison selection");
    team.index({dq,dw,pooled,dp,out,fmt,live,m,4,top,cells,true},s);
    check(cudaMemcpyAsync(result.data(),out,result.size()*4,cudaMemcpyDeviceToHost,s),"index result");
    check(cudaStreamSynchronize(s),"index join");
    if (ref != result) throw std::runtime_error("EP index mismatch");
    std::printf("index rows=%d pools=%d format=%d exact=%zu\n",m,live,fmt,result.size());
    if (sequence_parallel() && fmt == kIdxF16) {
        // Odd split point exercises the pool that straddles the two calls.
        // Invalidate at the exact continuation position on the second pass.
        const int split = m/2, base = live*4-m;
        auto part = [&](int first, int n) {
            Team::IndexPass pass(&team,0,base+first,live);
            team.index({dq+first*2048,dw+first*16,pooled,dp+first,out+first*cells,fmt,
                        (base+first+n)/4,n,4,top,cells,true},s);
        };
        for (int pass=0; pass<2; ++pass) {
            check(cudaMemsetAsync(out,0x80,ref.size()*4,s),"poison pooled selections");
            part(0,split);
            if (pass) {
                team.invalidate_prefix();
                check(cudaMemsetAsync(pooled,0,size_t(live/2)*indexer_pool_row_bytes(128,fmt),s),
                      "replace pooled prefix");
                const int n = m-split;
                indexer_score_and_select(dq+split*2048,dw+split*16,pooled,fmt,scores,out+split*cells,
                                         live,live,n,4,top,cells,dp+split,true,true,s);
                check(cudaMemcpyAsync(ref.data()+split*cells,out+split*cells,n*cells*4,
                                      cudaMemcpyDeviceToHost,s),"replaced pool reference");
                check(cudaMemsetAsync(out+split*cells,0x80,n*cells*4,s),"poison replaced tail");
            }
            part(split,m-split);
            check(cudaMemcpyAsync(result.data(),out,result.size()*4,cudaMemcpyDeviceToHost,s),
                  "pooled prefix result");
            check(cudaStreamSynchronize(s),"pooled prefix join");
            if (ref != result) throw std::runtime_error("EP pooled prefix mismatch");
        }
        std::puts("incremental and replaced index pools exact");
    }
    for (void* buf : std::vector<void*>{dq,dw,dk,pooled,dp,out,scores}) check(cudaFree(buf),"index free");
}

static bool check_heads(Team& team, int heads, int window, cudaStream_t stream) {
    bool matched = true;
    // Compare a contiguous primary result to the peer slices with real Q8
    // layouts, nonuniform values, per-query visibility and unequal sinks.
    const int stride = sequence_parallel() ? 4096 : window ? 256 : 2048;
    std::mt19937 gen(9217 + heads);
    auto scalar = [&] { return (int(gen()%256)-128)/256.f; };
    auto matrix = [&](int in, int out) {
        std::vector<uint8_t> v(heads * own::mmvq_weight_bytes(8, in, out));
        for (size_t i = 0; i < v.size(); i += 34) {
            const auto scale = __float2half(1.f/4096);
            std::memcpy(v.data()+i, &scale, 2);
            for (int j = 2; j < 34; ++j) v[i+j] = uint8_t(gen());
        }
        return gpu(v.size(), v.data());
    };
    auto* k = matrix(192,512);
    auto* v = matrix(512,256);
    auto* qb = matrix(1024,256);
    std::vector<uint8_t> lat(stride*544);
    std::vector<__half> pe(stride*64);
    std::vector<float> sink(heads);
    for (int t = 0; t < stride; ++t) {
        for (int j = 0; j < 512; ++j) lat[t*544+j] = uint8_t(gen());
        for (int j = 0; j < 16; ++j) {
            const auto d = __float2half((1.f+scalar())/256);
            std::memcpy(lat.data()+t*544+512+2*j, &d, 2);
        }
    }
    for (auto& f : pe) f = __float2half(scalar());
    for (auto& f : sink) f = scalar();
    auto* dl = gpu(lat.size(), lat.data());
    auto* dp = gpu(pe.size(), pe.data());
    auto* ds = gpu(sink.size(), sink.data());
    std::vector<int32_t> positions(stride);
    std::iota(positions.begin(),positions.end(),0);
    auto* kp = gpu(stride, positions.data());
    // Prime a 128-row prefix with a deliberately invalid tail. Append a
    // second tile and then replace the prefix as a fresh request would.
    const bool mirror = (attention_mode() & 16) != 0;
    for (int pass = window ? 2 : 0; pass < (mirror ? 11 : window ? 6 : 8); ++pass) {
        if (window && (pass==6 || pass==7)) continue;
        // With the automatic split planner, 64 queries and 2048 keys exercise
        // different split choices for the full and sharded geometries.
        const int m = pass == 7 ? 64 : (pass == 3 || pass >= 5 ? 8 : 128);
        const int cells = pass == 6 || (!window && pass>=8) ? 64 : 0;
        const int live = pass == 0 ? m : pass == 7 ? stride : pass>=9 ? 259 : 256;
        if (mirror) {
            if (pass==10) {
                team.verifier_prefix(false,0,nullptr);
                check(cudaMemsetAsync(dl,0,190*544,stream),"invalidate earlier prefix");
            } else if (pass==9) {
                check(cudaMemsetAsync(dl+251*544,0,5*544,stream),"overwrite rejected proposals");
            }
            team.verifier_prefix(m==8,live-m,stream);
        }
        if (pass == 7) {
            std::iota(positions.begin(),positions.end(),0);
            check(cudaMemcpyAsync(kp,positions.data(),stride*4,cudaMemcpyHostToDevice,stream),"restore linear keys");
        }
        if (pass == 0) {
            check(cudaMemsetAsync(dl + m*544,0xff,m*544,stream), "poison tail");
            check(cudaMemsetAsync(dp + m*64,0xff,m*128,stream), "poison tail rope");
        } else if (pass == 1) {
            check(cudaMemcpyAsync(dl + m*544,lat.data()+m*544,m*544,cudaMemcpyHostToDevice,stream), "append tail");
            check(cudaMemcpyAsync(dp + m*64,pe.data()+m*64,m*128,cudaMemcpyHostToDevice,stream), "append tail rope");
        } else if (!window && pass == 2) {
            check(cudaMemsetAsync(dl,0,m*544,stream), "replace prefix");
            check(cudaMemsetAsync(dp,0,m*128,stream), "replace prefix rope");
        }
        int ne = heads*m;
        std::vector<float> q(ne*256), rope(ne*64), ref(ne*256), got(ne*256);
        for (auto& f : q) f = scalar();
        for (auto& f : rope) f = scalar();
        auto* dq = gpu(q.size(), q.data());
        auto* dr = gpu(rope.size(), rope.data());
        auto* qa = gpu<float>(ne*512);
        auto* out = gpu<float>(ne*256);
        auto* sc = gpu<char>(std::max(mla_absorb_scratch_bytes(192,m,heads),
            mla_attention_scratch_bytes(512,256,heads,m,stride,cells,m==8,window)));
        std::vector<int32_t> pos(m), len(m), groups(ne);
        for (int i=0; i<m; ++i) { pos[i]=live-m+i; len[i]=pos[i]+1; }
        for (int i=0; i<ne; ++i) groups[i] = i/m;
        auto* at = gpu(m, pos.data());
        void* residual = nullptr;
        if (pass >= 4) {
            std::vector<float> in(1024*m);
            for (auto& f : in) f = scalar();
            if (m == 8) {
                auto* raw = gpu(in.size(),in.data());
                residual = gpu<char>(own::act_size(1024,m));
                own::quantize_act(raw,residual,1024,m,stream);
                own::mmvq(8,qb,residual,dq,1024,heads*256,m,stream);
                check(cudaFree(raw),"free query input");
            } else {
                std::vector<__half> half(in.size());
                for (size_t i=0; i<in.size(); ++i) half[i] = __float2half(in[i]);
                auto* image = gpu(in.size(),half.data());
                residual = image;
                constexpr size_t elems = 1024*16384, workspace = 32u << 20;
                auto* tmp = gpu<uint16_t>(elems);
                auto* ws = gpu<char>(workspace);
                pgemm::DenseGemm gemm;
                std::string err;
                if (!gemm.init_external(stream,tmp,elems,ws,workspace,err) ||
                    !gemm.native(reinterpret_cast<const uint16_t*>(image),8,qb,dq,m,heads*256,1024))
                    throw std::runtime_error("query reference GEMM: " + err);
                check(cudaStreamSynchronize(stream),"query reference");
                check(cudaFree(tmp),"free weights");
                check(cudaFree(ws),"free workspace");
            }
            rope_norm(dq,dr,64,64,heads,m,at,10000.f,stream,256,192);
        }
        auto* ends = gpu(m, len.data());
        auto* map = gpu(ne, groups.data());
        int32_t* selection = nullptr;
        if (cells) {
            // Overlapping queries with padding, reordered storage and a
            // replacement prefix. A stale peer copy cannot match all rows.
            std::vector<int32_t> indices(m*cells);
            for (int i=0; i<m; ++i) for (int j=0; j<cells; ++j)
                indices[i*cells+j] = j == cells-1 ? -1 : (pass>=8 && j==0 ? pos[i] : 3*j + i);
            selection = gpu(indices.size(),indices.data());
            if (pass == 6) std::swap(positions[0],positions[10]);
            check(cudaMemcpyAsync(kp,positions.data(),stride*4,cudaMemcpyHostToDevice,stream),"swap key indices");
            if (pass==6) check(cudaMemcpyAsync(dl,lat.data(),lat.size(),cudaMemcpyHostToDevice,stream),"refresh sparse prefix");
        }
        MlaPerQuery meta{ends, map};
        const auto* pq = m == 8 ? &meta : nullptr;
        const int ring = window ? stride-1 : 0;
        mla_absorb(dq,k,8,256,192,512,heads,m,qa,sc,stream,pq);
        mla_attention(qa,dr,dl,dp,kKvQ8,ds,v,8,512,64,256,heads,m,live,at,kp,
                      window,1.f/16,out,sc,stream,stride,nullptr,selection,cells,cells,pq,ring,pass!=6,false);
        check(cudaMemcpyAsync(ref.data(),out,ref.size()*4,cudaMemcpyDeviceToHost,stream), "heads reference");
        check(cudaMemsetAsync(out,0xff,got.size()*4,stream), "heads poison");
        team.attend({heads,heads,m,live,stride,window,ring,dq,dr,ds,k,v,dl,dp,8,8,
                     at,kp,nullptr,selection,cells,cells,pass!=6,false,pq,out,pass==1 ? m : 0,
                     residual ? qb : nullptr,residual,8,10000.f},stream);
        check(cudaMemcpyAsync(got.data(),out,got.size()*4,cudaMemcpyDeviceToHost,stream), "heads result");
        check(cudaStreamSynchronize(stream), "heads join");
        float delta = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) throw std::runtime_error("nonfinite head");
            delta = std::max(delta,std::abs(ref[i]-got[i]));
        }
        std::printf("heads=%d T=%d window=%d live=%d pass=%d max_abs=%g\n",heads,m,window,live,pass,delta);
        if (delta != 0) throw std::runtime_error("peer head mismatch");
        if (residual) check(cudaFree(residual),"free query image");
        if (selection) check(cudaFree(selection),"free selection");
        for (void* p : std::vector<void*>{dq,dr,qa,out,sc,at,ends,map}) check(cudaFree(p), "free");
    }
    if (mirror) team.verifier_prefix(false,0,nullptr);
    if (sequence_parallel()) for (int m : {512,2048}) {
        // The first shape exercises small padded GEMMs. The second runs
        // wider token partitions including the 512-column boundary. Treat the
        // independently generated weights as different immutable layers.
        const int layer = heads + int(m > 512);
        const int width = heads*256, ring = window ? stride-1 : 0;
        const int cells = window ? 0 : 64;
        if (!team.plan_sequence({layer,heads,m,stride,ring,window,cells,8,8,8,8,8,8,8}))
            throw std::runtime_error("sequence plan declined");
        std::string err;
        auto* mc = mat_ctx(m,width,13824*3072,stream,err);
        if (!mc) throw std::runtime_error("sequence reference context: "+err);
        auto* gate = matrix(3072,256);
        auto* wo = matrix(256,3072);
        std::vector<float> hidden(m*4096), ref(m*3072), got(m*3072);
        for (auto& f : hidden) f = scalar();
        auto* src = gpu(hidden.size(),hidden.data());
        auto* q8 = gpu<char>(own::act_size(4096,m));
        auto* q = gpu<float>(m*width);
        auto* qr = gpu<float>(m*heads*64);
        auto* qa = gpu<float>(m*heads*512);
        auto* y = gpu<float>(m*width);
        auto* raw = gpu<float>(m*width);
        auto* out = gpu<float>(m*3072);
        auto* sc = gpu<char>(std::max({mla_absorb_scratch_bytes(192,m,heads),
            mla_attention_scratch_bytes(512,256,heads,m,stride,cells,false,window),
            mla_output_scratch_bytes(3072,width,m)}));
        auto* at = gpu<int32_t>(m);
        auto* sel = cells ? gpu<int32_t>(m*cells) : nullptr;
        std::vector<int32_t> pos(m), list(m*cells);
        if (!window) {
            // Independent QA, normalization, compressed keys and rotary rows
            // must match the primary implementation before scoring any query.
            KvCache cache;
            if (!kv_cache_init(cache,layer+1,512,64,stride,kKvQ8,err)) throw std::runtime_error(err);
            mat_pass_begin(mc);
            auto in = mat_stage(mc,src,q8,3072,m,stream);
            auto* proj = gpu<char>(mla_project_scratch_bytes(3072,1024,512,256,64,heads,m));
            auto* residual = gpu<float>(m*1024);
            auto* packed = gpu<char>(own::act_size(1024,m));
            auto* kva = gate+own::mmvq_weight_bytes(8,3072,1024);
            MlaProjected expected{};
            expected.peer_query = true;
            mla_project(src,gate,8,src,qb,8,kva,8,src+1024,3072,1024,512,256,64,heads,m,kp,
                        1e-6f,10000.f,proj,expected,in,stream);
            if (!kv_cache_append(cache,0,0,expected.kv_cmpr,expected.k_pe,m,err,stream))
                throw std::runtime_error(err);
            team.project_sequence({layer,m,0,8,8,in.f16,gate,kva,src,src+1024,kp,1e-6f,10000.f,
                                   &cache,residual,packed},stream);
            auto compare = [&](const void* a,const void* b,size_t bytes,const char* label) {
                std::vector<char> ref(bytes), got(bytes);
                check(cudaMemcpyAsync(ref.data(),a,bytes,cudaMemcpyDeviceToHost,stream),label);
                check(cudaMemcpyAsync(got.data(),b,bytes,cudaMemcpyDeviceToHost,stream),label);
                check(cudaStreamSynchronize(stream),label);
                if (got!=ref) throw std::runtime_error(label);
            };
            compare(expected.q_resid,residual,m*4096,"sequence QA residual");
            compare(expected.q_resid_q8,packed,own::act_size(1024,m),"sequence QA packed");
            compare(cache.kv_cmpr[0],cache.kv_cmpr[layer],m*544,"sequence compressed KV");
            compare(cache.k_pe[0],cache.k_pe[layer],m*128,"sequence rotary KV");
            for (void* p : std::vector<void*>{proj,residual,packed}) check(cudaFree(p),"free latent");
            std::puts("sequence QA, Q8 residual, compressed and rotary KV exact");
        }
        bool exact = true;
        for (int pass=0; pass<3; ++pass) {
            const int base = pass == 2 ? (ring ? stride : m) : pass*m, live = base+m;
            std::iota(pos.begin(),pos.end(),base);
            check(cudaMemcpyAsync(at,pos.data(),m*4,cudaMemcpyHostToDevice,stream),"query offsets");
            if (pass == 2 && !ring) {
                // Simulate a restore with a different prefix of the same length.
                team.invalidate_prefix();
                check(cudaMemsetAsync(dl,0,m*544,stream),"replace prefix");
            }
            if (sel) {
                for (int t=0; t<m; ++t) for (int j=0; j<cells; ++j)
                    list[t*cells+j] = (11*j+t)%(pos[t]+1);
                check(cudaMemcpyAsync(sel,list.data(),list.size()*4,cudaMemcpyHostToDevice,stream),"selections");
            }
            mat_pass_begin(mc);
            const auto input = mat_stage(mc,src,q8,3072,m,stream);
            const auto latent = mat_stage(mc,src+3072*m,q8+own::act_size(3072,m),1024,m,stream);
            if (!input.f16 || !latent.f16) throw std::runtime_error("sequence test needs FP16 images");
            mat_apply(latent,8,qb,q,1024,width,m,stream,kSiteQB);
            rope_norm(q,qr,64,64,heads,m,at,10000.f,stream,256,192);
            mla_absorb(q,k,8,256,192,512,heads,m,qa,sc,stream);
            mla_attention(qa,qr,dl,dp,kKvQ8,ds,v,8,512,64,256,heads,m,live,at,kp,
                          window,1.f/16,y,sc,stream,stride,nullptr,sel,cells,cells,nullptr,ring,true,false);
            check(cudaMemcpyAsync(q,y,m*width*4,cudaMemcpyDeviceToDevice,stream),"before gate");
            mla_output(y,src,gate,8,wo,8,src,3072,width,m,1e-6f,out,sc,stream,input,nullptr,nullptr,0,true);
            check(cudaMemcpyAsync(ref.data(),out,ref.size()*4,cudaMemcpyDeviceToHost,stream),"sequence reference");
            check(cudaMemsetAsync(out,0xff,got.size()*4,stream),"sequence poison");
            team.sequence({layer,heads,m,live,stride,window,ring,q,qr,ds,k,v,dl,dp,8,8,at,kp,nullptr,
                           sel,cells,cells,true,false,nullptr,y,0,qb,latent.f16,8,10000.f},
                          {input.f16,gate,wo,8,8,out,false,raw},stream);
            check(cudaMemcpyAsync(got.data(),out,got.size()*4,cudaMemcpyDeviceToHost,stream),"sequence result");
            check(cudaStreamSynchronize(stream),"sequence join");
            float delta = 0;
            for (size_t i=0; i<got.size(); ++i) {
                if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) throw std::runtime_error("nonfinite sequence");
                delta = std::max(delta,std::abs(got[i]-ref[i]));
            }
            std::vector<float> ref_y(m*width), got_y(m*width);
            check(cudaMemcpy(ref_y.data(),q,m*width*4,cudaMemcpyDeviceToHost),"raw reference");
            check(cudaMemcpy(got_y.data(),raw,m*width*4,cudaMemcpyDeviceToHost),"raw shard result");
            const bool same = !std::memcmp(ref_y.data(),got_y.data(),ref_y.size()*sizeof(float));
            std::printf("sequence heads=%d rows=%d window=%d pass=%d before_gate=%d max_abs=%g\n",
                        heads,m,window,pass,int(same),delta);
            exact = exact && same && !std::memcmp(ref.data(),got.data(),ref.size()*sizeof(float));
        }
        mat_ctx_release();
        for (void* p : std::vector<void*>{gate,wo,src,q8,q,qr,qa,y,raw,out,sc,at,sel})
            if (p) check(cudaFree(p),"free sequence");
        matched &= exact;
    }
    for (void* p : std::vector<void*>{k,v,qb,dl,dp,ds,kp}) check(cudaFree(p), "free");
    return matched;
}

static void check_growth(cudaStream_t stream) {
    constexpr int width = 16384, weights = 1024 * 1024;
    auto* input = gpu<float>(1024*width);
    check(cudaMemsetAsync(input,0,1024*width*sizeof(float),stream), "growth input");
    for (int m : {129,512,123,1024,129}) {
        std::string err;
        MatCtx* mc = mat_ctx(m,width,weights,stream,err);
        if (!mc) throw std::runtime_error(err);
        mat_pass_begin(mc);
        for (int i=0; i<8; ++i)
            if (!mat_staged(mc,input,nullptr,width,m,stream).f16)
                throw std::runtime_error("missing FP16 peer activation image");
        check(cudaStreamSynchronize(stream), "growth sync");
        if (mat_ctx_owned_bytes() < mat_ctx_plan_bytes(m,width,weights))
            throw std::runtime_error("peer activation arena below plan");
    }
    mat_ctx_release();
    check(cudaFree(input), "free");
    std::puts("peer activation growth 129/512/123/1024/129 passed");
}

int main() try {
    int ranks;
    check(cudaGetDeviceCount(&ranks), "visible devices");
    if (ranks != 2 && ranks != 4) return 77;
    check(cudaSetDevice(0), "primary");
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "test stream");
    const char* ep = std::getenv("STRATA_HY4_FLASH_EP");
    if (ep && std::atoi(ep) == ranks && !std::getenv("STRATA_PGEMM_DENSE_INT8"))
        check_growth(s);
    const auto stride = own::mmvq_weight_bytes(8,dim,dim);
    std::vector<uint8_t> weights(stride*experts);
    for (int e = 0; e < experts; ++e) {
        auto* row = weights.data()+e*stride;
        for (int k = 0; k < dim/32; ++k) {
            const auto scale = __float2half(1.f/4096.f);
            std::memcpy(row+k*34, &scale, 2);
            std::memset(row+k*34+2, 1 + e%7, 32);
        }
        for (int i = 1; i < dim; ++i) std::memcpy(row+i*(stride/dim), row, stride/dim);
    }
    Layer l{1, 7.f, {8,8,8}, {stride,stride,stride}, {weights.data(),weights.data(),weights.data()}};
    const char* ahead = std::getenv("STRATA_HY4_FLASH_EP_PREFETCH");
    const bool overlap = ranks == 2 && ahead && std::atoi(ahead);
    std::vector<Layer> layers{l};
    std::vector<uint8_t> negative;
    if (overlap) {
        negative = weights;
        for (size_t off = 1; off < negative.size(); off += 34) negative[off] ^= 0x80;
        layers.push_back(l);
        layers.back().block = 2;
        layers.back().data[2] = negative.data();
    }
    // A 257-row prompt crosses two tile boundaries in the DMA overlap test.
    auto team = Team::create(ranks, layers, 0, {}, overlap ? 128 : sequence_parallel() ? 4096 : 2048);
    if (sequence_parallel()) team->limit_projection(13824*3072);
    constexpr int m = 257;
    std::vector<float> x(m*dim, 0.5f), rw(m*picks), output(m*dim);
    std::vector<int32_t> ids(m*picks);
    for (int i = 0; i < m*picks; ++i) {
        ids[i] = 16 + ((i + i/picks)%picks)*31;
        rw[i] = (1 + i%picks)/136.f;
    }
    auto *dx = gpu(x.size(), x.data()), *dr = gpu(rw.size(), rw.data()), *dy = gpu<float>(m*dim);
    auto* di = gpu(ids.size(), ids.data());
    CpuExperts cpu(4);
    cpu::NativeFmt fmt{};
    std::string err;
    if (!CpuExperts::make_format(8,8,dim,dim,7.f,fmt,err)) throw std::runtime_error(err);
    const uint8_t* plane[picks];
    int order[picks];
    for (int j = 0; j < picks; ++j) { plane[j] = l.data[0] + ids[j]*stride; order[j] = j; }
    std::vector<float> ref(dim*picks);
    if (!cpu.compute(fmt, plane, plane, plane, order, picks, x.data(), ref.data(), err))
        throw std::runtime_error(err);
    const char* major = std::getenv("STRATA_HY4_FLASH_PREFILL_LAYER_MAJOR");
    const char* ordered = std::getenv("STRATA_HY4_FLASH_EP_ORDERED");
    const bool reuse = overlap && major && std::atoi(major);
    const std::vector<int> calls = reuse ? std::vector<int>{1,8,1,9,m,m,m,-m,-m,8,m,m} :
                                   overlap ? std::vector<int>{1,8,1,9,m,-m,m,8,m,-m} :
                                             ranks == 4 ? std::vector<int>{1,4,3,8,1,9,2,4,m,8} :
                                             std::vector<int>{1,8,1,9,m,8};
    for (int call : calls) {
        const int rows = std::abs(call);
        team->moe(call < 0 ? 2 : 1, dx, di, dr, dy, rows, s);
        check(cudaMemcpyAsync(output.data(), dy, rows*dim*4, cudaMemcpyDeviceToHost,s), "download");
        check(cudaStreamSynchronize(s), "test sync");
        auto stats = team->finish();
        float worst = 0;
        for (int t = 0; t < rows; ++t) for (int k = 0; k < dim; ++k) {
            float sum = 0;
            for (int j = 0; j < picks; ++j) sum = std::fma(ref[((t+j)%picks)*dim+k], rw[t*picks+j], sum);
            if (call < 0) sum = -sum;
            float actual = output[t*dim+k];
            if (!std::isfinite(actual) || std::abs(actual-sum) > 0.002f*std::abs(sum))
                throw std::runtime_error("EP mismatch: " + std::to_string(actual) + " vs " + std::to_string(sum));
            worst = std::max(worst,std::abs(actual-sum));
        }
        std::printf("rows=%d slots=%d gpu_picks=%ld cpu_picks=%ld staged_bytes=%zu max_abs=%g\n",
                    rows, stats.slots, stats.gpu_picks, stats.cpu_picks, stats.staged_bytes, worst);
    }
    auto stats = team->finish();
    const char* cache = std::getenv("STRATA_HY4_FLASH_EP_LIVE_SLOTS");
    const bool live = cache && std::atoi(cache) > 0;
    if (live && ranks == 2 && stats.slots == 376 && (!stats.promotions || !stats.live_bytes ||
                                                    stats.cpu_picks >= 4*27 || stats.staged_experts != 136))
        throw std::runtime_error("live placement did not reduce CPU work");
    if (!live && ranks == 2 && stats.slots == 376 &&
        (stats.cpu_picks != (ordered && std::atoi(ordered) ? 0 : 4*27) || stats.staged_experts != 136))
        throw std::runtime_error("partial placement counters");
    if (overlap && stats.slots == 2*376 && ((!live && stats.cpu_picks != 4*27) ||
        stats.staged_experts != (reuse ? 3 : 6)*136))
        throw std::runtime_error("overlap staging counters");
    if (stats.slots == int(layers.size())*experts && (stats.cpu_picks || stats.staged_bytes))
        throw std::runtime_error("resident miss");
    if (stats.slots == experts) {
        // Compare all eight rows with the final eager pass. A replay must
        // read live inputs and account for the rows even though it bypasses moe().
        const int bytes = 8*dim*sizeof(float);
        const auto eager = output;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "EP capture");
        team->capture_steps(s);
        const int steps = (attention_mode() & 32) ? 5 : 1;
        for (int j=0; j<steps; ++j)
            team->moe(1, dx, di, dr, dy, 8, s);
        team->capture_status(s);
        check(cudaStreamEndCapture(s, &graph), "EP end");
        check(cudaGraphInstantiate(&exec, graph, 0), "EP instantiate");
        check(cudaGraphDestroy(graph), "EP graph destroy");
        for (int i = 0; i < 3; ++i) {
            if (i == 1) check(cudaMemsetAsync(dx, 0, bytes, s), "EP clear input");
            if (i == 2) check(cudaMemcpyAsync(dx, x.data(), bytes, cudaMemcpyHostToDevice, s), "EP restore input");
            check(cudaMemsetAsync(dy, 0xff, bytes, s), "EP poison");
            check(cudaGraphLaunch(exec, s), "EP whole pass");
            check(cudaMemcpyAsync(output.data(), dy, bytes, cudaMemcpyDeviceToHost, s), "EP output");
            check(cudaStreamSynchronize(s), "EP whole pass sync");
            const auto counts = team->finish(i ? 8 : 0,i != 0);
            if (counts.gpu_picks != stats.gpu_picks + (steps+i)*8*picks || counts.cpu_picks)
                throw std::runtime_error("EP replay counters");
            for (int j = 0; j < 8*dim; ++j)
                if (output[j] != (i == 1 ? 0.f : eager[j]))
                    throw std::runtime_error("EP replay mismatch");
        }
        check(cudaGraphExecDestroy(exec), "EP exec destroy");
        std::puts("resident whole-pass replay T=8 passed");
        for (int rows : {9,10,15,16}) {
            std::vector<float> independent(rows*dim);
            team->moe(1,dx,di,dr,dy,8,s);
            team->moe(1,dx+8*dim,di+8*picks,dr+8*picks,dy+8*dim,rows-8,s);
            check(cudaMemcpyAsync(independent.data(),dy,rows*dim*4,cudaMemcpyDeviceToHost,s),"EP separate windows");
            check(cudaMemsetAsync(dy,0xff,rows*dim*4,s),"EP poison ragged");
            {
                Team::RaggedPass batch(team.get(),rows);
                team->moe(1,dx,di,dr,dy,rows,s);
            }
            check(cudaMemcpyAsync(output.data(),dy,rows*dim*4,cudaMemcpyDeviceToHost,s),"EP ragged");
            check(cudaStreamSynchronize(s),"EP ragged join");
            if (std::memcmp(output.data(),independent.data(),rows*dim*4))
                throw std::runtime_error("ragged peer windows changed output");
        }
        std::puts("resident ragged T=9,10,15,16 exact");
        const auto* root = std::getenv("STRATA_HY4_FLASH_EP_ROOT");
        if (root && (std::atoi(root) >= 2 && std::atoi(root) <= 5) && !(ordered && std::atoi(ordered))) {
            for (int rows : {7,5,1,4,6,3,2,8}) {
                team->moe(1,dx,di,dr,dy,rows,s);
                check(cudaMemcpyAsync(output.data(),dy,rows*dim*4,cudaMemcpyDeviceToHost,s),"EP tail");
                check(cudaStreamSynchronize(s),"EP tail join");
                if (team->finish().rank_graphs || std::memcmp(output.data(),eager.data(),rows*dim*4))
                    throw std::runtime_error("EP resident tail changed output or retained a graph");
            }
            std::puts("resident T=1..8 no retained per-rank graphs");
        }
    }
    constexpr int cols = 3072;
    for (int i = 0; i < cols; ++i)
        std::memcpy(weights.data()+i*(stride/dim), weights.data()+(i%17+2)*stride, stride/dim);
    auto* w = gpu(2*stride, weights.data());
    auto* q = gpu<uint8_t>(own::act_size(dim,8));
    auto* baseline = gpu<float>(cols*8);
    std::vector<float> expected(cols*8);
    own::quantize_act(dx, q, dim, 8, s);
    own::mmvq(8, w, q, baseline, dim, cols, 8, s);
    for (bool shared : {false, true, false}) {
        if (!team->project(1, shared, 8, w, q, dy, dim, cols, 8, s))
            throw std::runtime_error("TP declined");
        check(cudaStreamSynchronize(s), "TP join");
        check(cudaMemcpy(expected.data(), baseline, cols*8*4, cudaMemcpyDeviceToHost), "TP baseline");
        check(cudaMemcpy(output.data(), dy, cols*8*4, cudaMemcpyDeviceToHost), "TP result");
        if (std::memcmp(expected.data(), output.data(), cols*8*4)) throw std::runtime_error("TP mismatch");
    }
    std::puts("TP attention/shared output projections: bit exact");
    const char* tp = std::getenv("STRATA_HY4_FLASH_TP");
    if (tp && std::strcmp(tp, "2") == 0) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "TP capture");
        if (!team->project(1, false, 8, w, q, dy, dim, cols, 8, s))
            throw std::runtime_error("posted projection declined");
        check(cudaStreamEndCapture(s, &graph), "TP end");
        size_t count = 0;
        check(cudaGraphGetNodes(graph, nullptr, &count), "TP node count");
        if (count != size_t(ranks + 1)) throw std::runtime_error("extra TP graph nodes");
        check(cudaGraphInstantiate(&exec, graph, 0), "TP instantiate");
        check(cudaGraphDestroy(graph), "TP graph destroy");
        for (int i = 0; i < 3; ++i) {
            if (i == 1) check(cudaMemsetAsync(q, 0, own::act_size(dim,8), s), "TP clear input");
            if (i == 2) own::quantize_act(dx, q, dim, 8, s);
            check(cudaMemsetAsync(dy, 0xff, cols*8*4, s), "TP poison");
            check(cudaGraphLaunch(exec, s), "TP posted replay");
            check(cudaStreamSynchronize(s), "TP sync");
            check(cudaMemcpy(output.data(), dy, cols*8*4, cudaMemcpyDeviceToHost), "TP replay result");
            for (int j = 0; j < cols*8; ++j)
                if (output[j] != (i == 1 ? 0.f : expected[j])) throw std::runtime_error("TP replay mismatch");
        }
        check(cudaGraphExecDestroy(exec), "TP exec destroy");
        std::printf("posted TP replay T=8 nodes=%zu passed\n", count);
    }
    if (!overlap && stats.slots == experts) check_moe_layout(*team,w,s);
    // The optional query projection and sparse key bits must not skip the head checks.
    bool heads_match = true;
    if ((attention_mode() & 3) == 3) {
        heads_match &= check_heads(*team,32,0,s);
        heads_match &= check_heads(*team,64,128,s);
    }
    if (indexer_enabled(m) && !overlap) {
        check_index(*team,257,535,kIdxQ8,s);
        check_index(*team,1537,65535,kIdxF16,s);
    }
    const char* sequence = std::getenv("STRATA_HY4_FLASH_EP_WO");
    if (sequence && std::atoi(sequence) && !overlap) {
        // Uneven partitions and different values across the boundaries.
        std::vector<__half> tokens(m*dim);
        for (int t = 0; t < m; ++t)
            std::fill_n(tokens.begin()+t*dim, dim, __float2half(float(1+t%13)));
        auto* x16 = gpu(tokens.size(), tokens.data());
        auto* y32 = gpu<float>(m*cols);
        output.resize(m*cols);
        if (!team->project_prompt(1, 8, w, reinterpret_cast<const uint16_t*>(x16),
                                  y32, dim, cols, m, s))
            throw std::runtime_error("sequence projection declined");
        check(cudaStreamSynchronize(s), "WO join");
        check(cudaMemcpy(output.data(), y32, output.size()*4, cudaMemcpyDeviceToHost), "WO result");
        for (int t = 0; t < m; ++t) for (int j = 0; j < cols; ++j)
            if (output[t*cols+j] != float(dim*(1+t%13)*(1+(j%17+2)%7))/4096.f)
                throw std::runtime_error("sequence projection mismatch");
        check(cudaFree(x16), "free");
        check(cudaFree(y32), "free");
        std::puts("sequence projection T=257: bit exact");
    }
    team.reset();
    for (void* ptr : std::vector<void*>{dx, dr, dy, di, w, q, baseline}) check(cudaFree(ptr), "free");
    check(cudaStreamDestroy(s), "destroy");
    if (!heads_match) throw std::runtime_error("sequence result mismatch");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "peer_team_test: %s\n", e.what());
    return 1;
}
