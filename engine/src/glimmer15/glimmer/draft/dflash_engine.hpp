#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "glimmer/runtime/graph.cuh"

namespace glimmer::draft {
using B=__nv_bfloat16;
constexpr int H=6656,I=19968,W=2048,Q=4096,K=1024,M=16;
constexpr int tap_layers[5]={1,13,25,37,49};
struct Candidate {float score;int id;};
struct State {
    int anchor,pos,committed_count,remaining,stopped,commit_k;
};
// [SAMPLED-DRAFT] Host-side verification of sampled drafts (speculative sampling
// with the walk's recorded probabilities). Decision prepared on the host after a
// round, applied by accept_sampled before the next round. Kept bit-compatible
// with the greedy path: same State/RoundOutput semantics.
struct DraftDecision {
    int count;              // emitted tokens this round (<=16)
    int emitted[M];         // accepted drafts, then the residual token
    int stop;               // set when a stop token or the budget ended the chain
};
struct RoundOutput {
    int count,emitted_ids[M],stop_flag,pos,reserved;
};
static_assert(sizeof(RoundOutput)==80 && sizeof(Candidate)==8);
// [SAMPLED-DRAFT] walk-time snapshot of the candidate pool + chosen chain + q
// rows, copied by the walk kernel itself (selector_sm86.cu) — the authoritative
// pool the host verifier must use, because the live buf->candidates is
// clobbered by later graph work before the host can read it (2026-12-26).
struct WalkMirror { Candidate c[15*16]; int ids[16]; float qd[15*16]; unsigned epoch; unsigned stage; };
struct Selector {
    const B *projection,*predecessor,*successor;
};
struct Conv { const B *projection,*base; };
struct Layer {
    // Opaque handles to Block B W4A16 objects, W[N,K].
    const void *q,*k,*v,*o,*gate,*up,*down;
    const B *input_norm,*post_attn_norm,*q_norm,*k_norm;
    Conv attention,mlp;
};
struct Model {
    const void *fc;
    const B *hidden_norm,*norm;
    Layer layers[5];
    Selector selector;
    int parts=1;
};
struct Cache {B key[W*K],value[W*K];};
struct Scratch {
    B taps[M*5*H],ctx[M*H],x[M*H],norm[M*H],prepared[M*H],branch[M*H],delta[M*1664];
    B q[M*Q],k[M*K],v[M*K],attention[M*Q],gate[M*I],up[M*I],projected[15*256];
    Candidate candidates[15*16];
    float lattice[15*16*16];
    int ids[M],target[M];
    // [SAMPLED-DRAFT] walk temperature uniforms + recorded proposal probabilities.
    // u[15]: one uniform per slot, drawn on the host (deterministic per seed).
    // q[15*16]: per slot, softmax(u-row at walk temp) over the 16 candidates of
    // the row taken by the walk (predecessor == chosen chain), in candidate order.
    // q_rows: 0 = greedy walk (no q recorded).
    float u[15],qd[15*16];
    int q_rows;
};
// Callbacks enqueue on the supplied stream, with stable device addresses.
// embed returns raw shared embeddings (no target tok_norm). head uses scale 1, no softcap,
// skips row 0 and merges global top-16. verify writes shadow KV and [5,16,H]
// post-residual taps. publish only promotes state.committed_count rows from
// pos-committed_count; the bonus has not been evaluated. No host reads.
struct Ops {
    void* user;
    cudaError_t (*linear)(void*,const void*,const B*,B*,int m,int n,int k,cudaStream_t);
    cudaError_t (*embed)(void*,const int*,B*,cudaStream_t);
    cudaError_t (*head)(void*,const B*,Candidate*,cudaStream_t);
    cudaError_t (*verify)(void*,const State*,const int*,int*,B*,cudaStream_t);
    cudaError_t (*publish)(void*,const State*,cudaStream_t);
    cudaError_t (*conv_projection)(const B*,const B*,B*,int,int,cudaStream_t)=nullptr;
    // Fused QKV when context and noise are separate, or gate/up with
    // the two BF16 roundings used by the drafter.
    cudaError_t (*project_pair)(void*,const Layer&,Scratch*,bool qkv,cudaStream_t)=nullptr;
    // K and V of all five layers from one context, count rows of outputs.
    cudaError_t (*context_kv)(void*,const Model&,const B* ctx,B*const* out,cudaStream_t)=nullptr;
};
void project(const B*,const B*,B*,int,int,cudaStream_t);
void convolve(const B*,const B*,const B*,B*,int,cudaStream_t);
void select(const Selector&,const State*,const Candidate*,const B*,B*,float*,int*,
            const float* u,float* q,float walk_temp,const int* sampled,cudaStream_t);
void commit(State*,const int*,const int*,RoundOutput*,cudaStream_t);
void commit_sampled(State*,const DraftDecision*,RoundOutput*,cudaStream_t);
void attention(const State*,const Cache*,const B*,const B*,const B*,B*,cudaStream_t,int heads=32);
// taps may alias verify output. Populate the last W committed positions before
// decode (append successive chunks <=16 with state.pos at their end).
cudaError_t prefix(const Model&,const Ops&,State*,const B*,Cache*,int,B*,B*,B*,B*,B*,cudaStream_t);
cudaError_t append(const Model&,const Ops&,State*,const B*,Cache*,Scratch*,cudaStream_t);
cudaError_t draft16(const Model&,const Ops&,State*,Cache*,Scratch*,cudaStream_t);
// [SAMPLED-DRAFT] GLIMMER_SDUMP3 diagnostics: contents of the walk-time snapshot
// (Candidate c[240], int ids[16], float qd[240] — 2944 bytes) from the last draft.
cudaError_t walk_pool_snapshot(void* dst,cudaStream_t st);
// [HEADDUMP] the drafter's candidate pool at head exit (240 Candidates), snapshotted
// by a kernel inside the graph right after the head (capture-safe).
cudaError_t head_cands_snapshot(void* dst,cudaStream_t st);
// [WATCH] mirror-region watchdog: 64B per checkpoint (mirror pool c0..7 ids,
// then chain ids[0..7]) so the host can see WHICH op zeroes the mirror.
void watch_mirror(int pt,cudaStream_t st);
cudaError_t watch_snapshot(void* dst,cudaStream_t st);
// Same for the full Scratch copy (sizeof(Scratch) bytes) taken at walk time.
cudaError_t full_scratch_snapshot(void* dst,cudaStream_t st);
// SDUMP5: record 24 bytes of the candidate region + (layer,op) tags per call.
void probe_candidates(int layer,int op,const void* candidates,cudaStream_t st);
// Reset the probe slot counter (call at each decode round start).
void probe_reset(cudaStream_t st);
// Read all probe slots back (1024*32 bytes).
cudaError_t probe_snapshot(void* dst,cudaStream_t st);
class Round {
    Graph graph;
public:
    cudaError_t capture(const Model&,const Ops&,State*,B* taps,Cache*,Scratch*,RoundOutput*,RoundOutput* pinned_or_null,cudaStream_t);
    cudaError_t replay(cudaStream_t stream){return graph.replay(stream);}
};
}
