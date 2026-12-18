// Included after NcEngine::Impl. Each rank owns one ordinary single-device
// loader with a rank-local checkpoint view and a stream-private workspace.
namespace tp {
struct Result {int count,ids[6];unsigned fault;float probability;};
__global__ void confidence(const float* sums,Result* result,const Local* state){
    float total=sums[threadIdx.x];
    for(int d=16;d;d>>=1)total+=__shfl_down_sync(0xffffffff,total,d);
    if(!threadIdx.x){
        result->probability=1.f/total;
        result->fault=state->fault;
    }
}
struct Input {int pos,token,teacher;};
__global__ void stage(const Input* pinned,Input* in,int* ids){
    *in=*pinned;
    ids[0]=in->token;
}
__global__ void begin(const Input* in,int* live,int delta){
    *live=in->pos+delta;
}
__global__ void candidate(float* pairs,const int* id,const float* score,int rank,int n){
    int i=threadIdx.x;
    if(i<n){
        pairs[2*i]=score[33*i];
        pairs[2*i+1]=float(id[33*i]+rank*65536);
    }else if(i<6){
        pairs[2*i]=-FLT_MAX;pairs[2*i+1]=0;
    }
}
__global__ void decision(const float* pairs,int* ids,int depth,Result* result,
                         const Local* state,const Input* in){
    if(!result){*ids=int(pairs[1]);return;}
    result->fault=state->fault;
    int emitted=0;
    do{
        int t=int(pairs[2*emitted+1]);
        result->ids[emitted++]=t;
        if(emitted>depth || in->teacher || t==2 || ids[emitted]!=t)break;
    }while(true);
    result->count=emitted;
}
__global__ void commit(const Result* result,const GdpState* all,
                       const __nv_bfloat16* hs,__nv_bfloat16* saved,int rows){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int row=result?result->count-1:rows-1;
    if(blockIdx.y==0 && i<3072)saved[i]=hs[row*3072+i];
    if(row==rows-1)return;
    const auto& a=all[blockIdx.y];
    constexpr int q=768*3,k=2304*3,v=1152*3,s=6*64*128;
    if(i<q)a.q_conv[i]=a.q_conv_hist[q*row+i];
    if(i<k)a.k_conv[i]=a.k_conv_hist[k*row+i];
    if(i<v)a.v_conv[i]=a.v_conv_hist[v*row+i];
    if(i<s)a.ssm[i]=a.ssm_hist[s*row+i];
}
struct Workspace {
    Link l{};
    Scatter scatter{};
    sm86::butterfly::Exchange<float> wide{};
    float* sum=nullptr;
    int* inverse=nullptr;
    GdpState* gdp=nullptr;
    Input *input=nullptr,*device_input=nullptr;
    Result *result=nullptr;
    cudaGraphExec_t exec[45]={}; // 6 widths x 5 regimes, then 5 draft offsets x 3 regimes
    int dev=-1;
    ~Workspace(){
        if(dev<0)return;
        cudaSetDevice(dev);
        for(auto x:exec)if(x)cudaGraphExecDestroy(x);
        if(input)cudaFreeHost(input);
    }
};
} // namespace tp

struct NcEngine::Tp {
    using B=__nv_bfloat16;
    static constexpr int H=3072,L=768,V=65536;
    tp::Fabric fabric;
    NcEngine ranks[4];
    tp::Workspace work[4];
    tp::Result* host=nullptr;
    bool wire16=false;
    // The graph threads park outside generation. An acquire/release rendezvous
    // immediately before graph launch avoids waking one device ahead of its peers.
    struct alignas(64) Worker {
        std::thread thread;
        std::atomic<unsigned> ready{0},done{0};
        cudaError_t status=cudaSuccess;
        int core=-1;
        std::chrono::steady_clock::time_point time;
    };
    Worker lanes[4];
    std::atomic<unsigned> ticket{0},go{0};
    std::mutex lock;
    std::condition_variable wake;
    int command=-1;
    bool measure=false;
    double skew=0;
    unsigned launches=0;
    sm86::butterfly::Bells* bells=nullptr;
    static void pause(){
#ifdef __x86_64__
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }
    static void wait(std::atomic<unsigned>& flag,unsigned target){
        while(flag.load(std::memory_order_acquire)!=target)pause();
    }
    void serve(int r){
        auto& lane=lanes[r];
        auto& w=work[r];
#ifdef __linux__
        if(lane.core>=0){
            cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(lane.core,&mask);
            if(pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask))lane.core=-1;
        }
#endif
        auto stream=ranks[r].impl_->gpus[0].stream;
        auto init=cudaSetDevice(w.dev);
        unsigned last=0;
        for(;;){
            if(ticket.load(std::memory_order_acquire)==last){
                std::unique_lock<std::mutex> guard(lock);
                wake.wait(guard,[&]{return ticket.load(std::memory_order_acquire)!=last;});
            }
            last=ticket.load(std::memory_order_acquire);
            int slot=command;
            if(slot<0)break;
            lane.ready.store(last,std::memory_order_release);
            wait(go,last);
            if(measure)lane.time=std::chrono::steady_clock::now();
            auto status=init?init:cudaGraphLaunch(w.exec[slot],stream);
            if(!status && r==0)status=cudaMemcpyAsync(host,w.result,sizeof(*host),cudaMemcpyDeviceToHost,stream);
            if(!status)status=cudaStreamSynchronize(stream);
            lane.status=status;
            lane.done.store(last,std::memory_order_release);
            for(int i=0;i<8192 && ticket.load(std::memory_order_acquire)==last;i++)pause();
        }
    }
    unsigned submit(int slot){
        unsigned next;
        {
            std::lock_guard<std::mutex> guard(lock);
            command=slot;
            next=ticket.load(std::memory_order_relaxed)+1;
            ticket.store(next,std::memory_order_release);
        }
        wake.notify_all();
        return next;
    }
    bool start(std::string& err){
#ifdef __linux__
        cpu_set_t mask;
        if(!sched_getaffinity(0,sizeof(mask),&mask)){
            int n=0;
            for(int c=0;c<CPU_SETSIZE&&n<4;c++)
                if(CPU_ISSET(c,&mask)&&c!=sched_getcpu())lanes[n++].core=c;
        }
#endif
        try{
            for(int r=0;r<4;r++)lanes[r].thread=std::thread([this,r]{serve(r);});
        }catch(const std::exception& ex){err=ex.what();return false;}
        return true;
    }
    bool run(int slot,std::string& err){
        unsigned next=submit(slot);
        for(auto& w:lanes)wait(w.ready,next);
        go.store(next,std::memory_order_release);
        for(auto& w:lanes)wait(w.done,next);
        for(auto& w:lanes)if(w.status!=cudaSuccess){err=cudaGetErrorString(w.status);return false;}
        return true;
    }
    void record(){
        auto lo=lanes[0].time,hi=lo;
        for(auto& w:lanes){lo=std::min(lo,w.time);hi=std::max(hi,w.time);}
        skew+=std::chrono::duration<double,std::micro>(hi-lo).count();launches++;
    }
    ~Tp(){
        submit(-1);
        for(auto& w:lanes)if(w.thread.joinable())w.thread.join();
        if(measure&&launches)std::fprintf(stderr,"[launch] count=%u mean_us=%.4f cpus=%d,%d,%d,%d\n",
            launches,skew/launches,lanes[0].core,lanes[1].core,lanes[2].core,lanes[3].core);
        for(auto& w:work)if(w.dev>=0){
            cudaSetDevice(w.dev);
            cudaStreamSynchronize(ranks[w.l.rank].impl_->gpus[0].stream);
        }
        if(host)cudaFreeHost(host);
        if(bells)cudaFreeHost(bells);
    }
    template<class F> bool parallel(F fn,std::string& err){
        std::thread threads[4];
        std::string errors[4];
        for(int r=0;r<4;r++)threads[r]=std::thread([&,r]{
            try{if(!fn(r,errors[r])&&errors[r].empty())errors[r]="unknown rank failure";}
            catch(const std::exception& e){errors[r]=e.what();}
        });
        for(auto& t:threads)t.join();
        for(int r=0;r<4;r++)if(!errors[r].empty()){
            err="rank "+std::to_string(r)+": "+errors[r];return false;
        }
        return true;
    }

    bool init(NcEngine& root,std::string& err){
        auto& o=root.opts_;
        Cvec cvec;
        if(!cvec.read(o,root.cfg_,err))return false;
        auto& ids=o.gpu_ids;
        bool peer=tp::probe(ids);
        for(int id:ids)if(nc_device_sm_version(id)<80){
            err="TP4 requires sm_80 or newer";return false;
        }
        wire16=o.tp_wire=="bf16";
        if(!fabric.init(ids,o.max_chunk*(H+L),peer)){
            err="cannot initialize TP4 transport";return false;
        }
        NC_CUDA_CHECK(cudaMallocHost(&host,sizeof(tp::Result)));
        bool ok=parallel([&](int r,std::string& err){
            auto opts=o;
            // The root alone gates drafts, after all four shards reduce mass.
            opts.mtp_floor=0;
            opts.placement="split";opts.gpu_ids={ids[r]};
            opts.stable=opts.graphs=true;opts.cpu_threads=1;
            opts.promote_thresh=0;opts.quiet=true;
            opts.fixed_slots=512;
            auto& e=ranks[r];
            if(!e.load_local(opts,r,err,&cvec))return false;
            auto& a=*e.impl_;
            auto& g=a.gpus[0];
            auto& w=work[r];w.l=fabric.link[r];w.dev=g.dev_id;
            NC_CUDA_CHECK(cudaSetDevice(w.dev));
            NC_CUDA_CHECK(cudaMallocHost(&w.input,sizeof(tp::Input)));
            if(!(w.device_input=g.dev_alloc<tp::Input>(1,err)))return false;
            a.gate_counts=g.dev_alloc<unsigned>(6*6,err);
            if(!a.gate_counts)return false;
            NC_CUDA_CHECK(cudaMemset(a.gate_counts,0,36*sizeof(unsigned)));
            a.partial=g.dev_alloc<float>(o.max_chunk*(H+L),err);
            w.sum=g.dev_alloc<float>(o.max_chunk*(H+L),err);
            w.result=g.dev_alloc<tp::Result>(1,err);
            w.gdp=g.dev_alloc<GdpState>(32,err);
            if(!w.gdp||!w.result||!w.sum||!a.partial)return false;
            NC_CUDA_CHECK(cudaMemcpy(w.gdp,a.gdp_states.data(),32*sizeof(GdpState),cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaDeviceSynchronize());
            a.tok_embeddings.reset();
            return true;
        },err);
        if(!ok)return false;
        measure=o.tp_measure_launch;
        if(peer&&o.tp_rsag&&o.max_chunk>=256){
            int elems=o.max_chunk*(H+L);
            for(int r=0;r<4;r++){
                auto& w=work[r];
                auto& g=ranks[r].impl_->gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(w.dev));
                auto* ptr=g.dev_alloc<uint8_t>(tp::Scatter::size(elems),err);
                if(!ptr)return false;
                NC_CUDA_CHECK(cudaMemsetAsync(ptr,0,sizeof(tp::Mail),g.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                for(auto& j:work)j.scatter.box[r]=reinterpret_cast<tp::Mail*>(ptr);
                w.scatter.rank=r;
                w.scatter.stride=elems/16;
                w.scatter.fault=&w.l.state->fault;
            }
        }
        if(peer&&o.tp_wide&&!wire16){
            // GA102 over PCIe has no native peer atomics. Only the naturally
            // aligned flags are mapped. Payloads stay in probed peer memory.
            NC_CUDA_CHECK(cudaHostAlloc(&bells,4*sizeof(*bells),cudaHostAllocPortable|cudaHostAllocMapped));
            for(int r=0;r<4;r++){
                auto& w=work[r];auto& x=w.wide;
                auto& g=ranks[r].impl_->gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(w.dev));
                x.stride=(o.tp_wide_verify?4:1)*(H+L);x.rank=r;x.T=1;x.x=ranks[r].impl_->partial;
                x.sum=w.sum+H;x.fault=&w.l.state->fault;
                bells[r]={};
                x.counter=g.dev_alloc<sm86::butterfly::Epoch>(1,err);
                float* payload=g.dev_alloc<float>(4*x.stride,err);
                if(!x.counter||!payload)return false;
                NC_CUDA_CHECK(cudaMemsetAsync(x.counter,0,sizeof(*x.counter),g.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                for(auto& j:work){j.wide.box[r]=payload;j.wide.bells[r]=bells+r;}
            }
        }
        if(o.tp_parallel&&o.graphs&&!start(err))return false;
        auto& pl=root.placement_=ranks[0].placement_;
        pl.num_gpus=4;pl.gpu_ids=ids;
        pl.block_start.assign(4,0);pl.block_end.assign(4,40);
        pl.vram_slots_per_moe.assign(4,512);
        for(int r=1;r<4;r++){
            auto& p=ranks[r].placement_;
            pl.dense_gib.push_back(p.dense_gib[0]);pl.kv_state_gib.push_back(p.kv_state_gib[0]);
            pl.expert_vram_gib.push_back(p.expert_vram_gib[0]);
        }
        if(!o.quiet)std::fprintf(stderr,"[tp4] %s %s wire=%s q8/rank=%d shared=%s collectives=%d graphs=%d\n",
            peer?"direct":"mapped-host",o.dense_quant.c_str(),o.tp_wire.c_str(),ranks[0].impl_->q8_count,
            o.tp_replicate_shared?"replicated":"sharded",o.tp_replicate_shared?44:72,int(o.graphs));
        if(!o.quiet)std::fprintf(stderr,"[tp4] rsag=%d local=%d\n",int(bool(work[0].scatter.stride)),int(o.tp_local));
        if(!o.quiet && ranks[0].impl_->low_bits){
            auto& a=*ranks[0].impl_;
            std::fprintf(stderr,"[tp4] low=%d matrices=%d saved_bytes=%zu/rank\n",
                a.low_bits,a.low_count,a.low_bytes_saved);
        }
        if(!o.quiet)std::fprintf(stderr,"[tp4] mx_q8=%d wy=%d pack=%d relu=%d wide_rows=%d parallel=%d pp_bf16=%d stripes=%d\n",
            int(ranks[0].impl_->mx_q8),int(o.tp_wy),int(bool(ranks[0].impl_->gpus[0].packed)),
            int(ranks[0].impl_->gpus[0].pack_relu),work[0].wide.stride/(H+L),int(lanes[0].thread.joinable()),
            int(o.tp_pp_bf16),o.tp_stripes);
        return true;
    }

    struct Pass {
        Impl& a;
        GpuCtx& g;
        NcConfig& c;
        tp::Workspace& w;
        bool wire16;
        cudaStream_t s;
        // Keep the same stripe owners across a multi-chunk prefill. A local
        // stream sync does not mean that every peer has consumed its inbox.
        int prefill_rows=0;
        using Slot=GpuCtx::Slot;
        void linear(const B* x,const NcLinearWeight& weight,B* y,int n){
            nc_linear(g.cublas,x,weight,y,n,g.d_fp8_deq,s);
        }
        void activated(const B* x,NcLinearWeight weight,B* y,int n){
            if(n<=6 && (weight.bf16 || weight.act))weight.relu_scale=c.clamp_scale;
            weight.pack_relu=g.slot(Slot::Relu,n);
            linear(x,g.prepared(weight,Slot::Ffn,n),y,n);
            if(!weight.relu_scale)nc_clamped_relu2_inplace(y,n*weight.N,c.clamp_scale,s);
        }
        void project(const B* x,const NcLinearWeight& weight,float* y,int n){
            nc_linear_f32(g.cublas,x,weight,y,n,g.d_fp8_deq,s);
        }
        void reduce(int n,bool shortcut,const WideConnWeights* wc,B* out=nullptr,B* extra=nullptr){
            tp::Epilogue ep{out,H*n};
            if(wc){
                ep.streams=g.d_streams;ep.write=wc->d_write_logit;ep.ret=wc->d_ret_logit;
                ep.extra=extra;ep.forget=c.wide_max_forget;
            }
            int count=n*(H+(shortcut?L:0));
            int rows=std::max(n,prefill_rows);
            int blocks=rows>6?a.stripes:(rows>1?4:1);
            if(n>=256 && w.scatter.stride){
                if(wire16||a.pp_bf16)
                    tp::reduce_scatter_gather<__nv_bfloat16><<<blocks,256,0,s>>>(w.scatter,a.partial,w.sum,count,ep);
                else tp::reduce_scatter_gather<float><<<blocks,256,0,s>>>(w.scatter,a.partial,w.sum,count,ep);
            }
            else if(wire16 || (a.pp_bf16 && n>6))tp::butterfly<__nv_bfloat16><<<blocks,256,0,s>>>(w.l,a.partial,w.sum,count,ep);
            else tp::butterfly<float><<<blocks,256,0,s>>>(w.l,a.partial,w.sum,count,ep);
        }
        void route(MoeLayerWeights& m,const B* x,int n){
            auto& eb=a.eb;
            int k=c.num_experts_per_tok;
            project(x,m.gate,g.d_router_logits,n);
            nc_moe_router_topk(g.d_router_logits,m.router_biases,g.d_topk_ids,g.d_topk_wts,
                n,512,k,c.routed_scale,c.router_bias_in_score_space,s);
            linear(x,g.prepared(m.down_proj,Slot::Shortcut,n),g.d_latent_in,n);
            sm86::mx::Pool pool{m.d_expert_pool,eb.total(),eb.w1_packed,eb.w1_packed+eb.w1_scale,
                                eb.w1_packed+eb.w1_scale+eb.w2_packed};
            auto path=a.mx_q8&&n<=6?sm86::mx::Path::Q8:sm86::mx::Path::Fast;
            // Six-row verification uses exactly the same arithmetic as one-row decode.
            int tile=n<=6?4:n;
            for(int i=0;i<n;i+=tile)
                sm86::nc_mxfp4_decode_sm86(g.d_latent_in+i*L,pool,g.d_topk_ids+i*k,
                    g.d_topk_wts+i*k,g.mx_work,a.partial+n*H+i*L,std::min(tile,n-i),1024,s,path,c.clamp_scale);
        }
        bool shared(MoeLayerWeights& m,const WideConnWeights* wc,int n,size_t next=0,bool fuse_read=true){
            nc_rmsnorm_f32_to_bf16(w.sum+n*H,m.latent_norm,g.d_latent_normed,n,L,c.norm_eps,s,g.slot(Slot::Latent,n));
            linear(g.d_latent_normed,g.prepared(m.up_proj,Slot::Latent,n),g.d_routed_out,n);
            activated(g.d_ffn_in,m.shared_w1,g.d_shared_inter,n);
            if(a.replicated){
                linear(g.d_shared_inter,g.prepared(m.shared_w2,Slot::Relu,n),g.d_shared_out,n);
                if(wc && a.local_wide && n<=4 && fuse_read){
                    auto wide=readers(n,*wc,next,false);
                    wide.extra=g.d_shared_out;
                    sm86::butterfly::local_wide<<<n,256,0,s>>>(wide,g.d_routed_out);
                    return true;
                }
                if(wc)nc_wide_write(g.d_streams,g.d_routed_out,g.d_shared_out,
                    wc->d_write_logit,wc->d_ret_logit,c.wide_max_forget,n,H,3,s);
            }else{
                project(g.d_shared_inter,g.prepared(m.shared_w2,Slot::Relu,n),a.partial,n);
                reduce(n,false,wc,wc?nullptr:g.d_shared_out,g.d_routed_out);
            }
            return false;
        }
        sm86::butterfly::Wide readers(int n,const WideConnWeights& wc,size_t next,bool ffn){
            sm86::butterfly::Wide wide{};
            wide.streams=g.d_streams;wide.write=wc.d_write_logit;wide.retention=wc.d_ret_logit;
            wide.max_forget=c.wide_max_forget;
            if(ffn){
                auto& b=a.blocks[next-1];
                wide.main={b.ffn_conn.d_read_logit,b.ffn_norm,g.d_ffn_in,c.norm_eps,g.slot(Slot::Ffn,n)};
            }else if(next<a.blocks.size()){
                auto& b=a.blocks[next];
                wide.main={b.attn_conn.d_read_logit,b.attn_norm,g.d_normed,c.norm_eps,g.slot(Slot::Attn,n)};
                if(b.spec.ffn==FfnKind::MOE)
                    wide.shortcut={b.moe.d_shortcut_read_logit,b.moe.shortcut_pre_norm,g.d_shortcut,c.norm_eps,g.slot(Slot::Shortcut,n)};
            }else wide.main={g.d_readout_logit,g.d_final_norm_w,g.d_final_h,c.norm_eps,g.slot(Slot::Head,n)};
            return wide;
        }
        // Graphs and eager tail chunks use the same arithmetic on every rank.
        bool mixer_read(int n,bool shortcut,const WideConnWeights& wc,size_t next,bool ffn,bool fuse_read){
            if(!fuse_read||!w.wide.counter||n>w.wide.stride/(H+L)){
                reduce(n,shortcut,&wc);
                return false;
            }
            auto x=w.wide;
            x.D=shortcut?H+L:H;
            x.T=n;x.sum=w.sum+n*H;
            x.w=readers(n,wc,next,ffn);
            sm86::nc_butterfly_wide_sm86<float,false>(x,s);
            return true;
        }
        void trunk(int pos,int n,const std::string& taps){
            gather_emb<<<dim3(H/256,n),256,0,s>>>(g.table,g.token_ids,g.d_emb_in,H);
            nc_embed_to_wide_streams(g.d_emb_in,g.d_streams,n,H,3,s);
            bool ready=false;
            size_t next=0;
            for(auto& b:a.blocks){
                ++next;
                bool moe=b.spec.ffn==FfnKind::MOE;
                if(moe){
                    if(!ready)nc_wide_read_rmsnorm(g.d_streams,b.moe.d_shortcut_read_logit,b.moe.shortcut_pre_norm,
                        g.d_shortcut,n,H,3,c.norm_eps,s,g.slot(Slot::Shortcut,n));
                    route(b.moe,g.d_shortcut,n);
                }
                if(!ready)nc_wide_read_rmsnorm(g.d_streams,b.attn_conn.d_read_logit,b.attn_norm,g.d_normed,n,H,3,c.norm_eps,s,g.slot(Slot::Attn,n));
                if(b.spec.mixer==MixerKind::GDP)
                    a.run_gdp_mixer(g,b.gdp,a.gdp_states[b.spec.gdp_idx],c,g.d_normed,nullptr,n);
                else a.run_dsa_mixer(g,b.dsa,a.dsa_caches[b.spec.dsa_idx],c,g.d_normed,nullptr,pos,n);
                // A fused reader would cache stale BF16 activations and Q8 packs.
                // Keep the collective write, then project before any reader, also
                // when capturing the one-row decode or multi-row verify graph.
                const bool fuse_read = !b.cvec_rank;
                ready=mixer_read(n,moe,b.attn_conn,next,b.spec.ffn!=FfnKind::NONE,fuse_read);
                b.project_streams(g.d_streams,n,H,3,s);
                if(b.spec.ffn!=FfnKind::NONE){
                    if(!ready)nc_wide_read_rmsnorm(g.d_streams,b.ffn_conn.d_read_logit,b.ffn_norm,g.d_ffn_in,n,H,3,c.norm_eps,s,g.slot(Slot::Ffn,n));
                    if(moe)ready=shared(b.moe,&b.ffn_conn,n,next,fuse_read);
                    else{
                        activated(g.d_ffn_in,b.dense.w1,g.d_dense_inter,n);
                        project(g.d_dense_inter,g.prepared(b.dense.w2,Slot::Relu,n),a.partial,n);
                        ready=mixer_read(n,false,b.ffn_conn,next,false,fuse_read);
                    }
                    b.project_streams(g.d_streams,n,H,3,s);
                }
                if(!taps.empty()){
                    char fn[64];std::snprintf(fn,sizeof(fn),"/rank%d_block_%02d_streams.bin",a.rank,b.spec.block_idx);
                    a.dump_f32_device(0,g.d_streams,n*3*H,taps+fn);
                }
            }
            if(!ready)nc_wide_read_rmsnorm(g.d_streams,g.d_readout_logit,g.d_final_norm_w,g.d_final_h,n,H,3,c.norm_eps,s,g.slot(Slot::Head,n));
        }
        void head(B* x,int n,int draft){
            // Last-only prefill points inside the original activation; its
            // row count and scale offset differ from the packed tensor.
            auto head=x==g.d_final_h?g.prepared(g.output_w,Slot::Head,n):g.output_w;
            project(x,head,g.d_logits,n);
            for(int i=0;i<n;i++)nc_argmax_f32(g.d_logits+i*V,V,
                g.d_argmax_id+i*33,g.d_argmax_val+i*33,s);
            tp::candidate<<<1,32,0,s>>>(a.partial,g.d_argmax_id,g.d_argmax_val,a.rank,n);
            tp::butterfly<float,true><<<1,32,0,s>>>(w.l,a.partial,w.sum,12,{});
            tp::decision<<<1,1,0,s>>>(w.sum,g.token_ids+(draft?draft:0),n-1,draft?nullptr:w.result,w.l.state,a.capturing_step?w.device_input:w.input);
        }
        void draft(int pos,int d,int n,B* prev,bool predict){
            auto& m=a.mtp;
            if(a.capturing_step)tp::begin<<<1,1,0,s>>>(w.device_input,g.live_pos,d-1);
            gather_emb<<<dim3(H/256,n),256,0,s>>>(g.table,g.token_ids+d,g.d_emb_in,H);
            nc_rmsnorm_bf16(g.d_emb_in,m.norm_e,g.d_normed,n,H,c.norm_eps,s);
            nc_rmsnorm_bf16(prev,m.norm_h,g.d_ffn_in,n,H,c.norm_eps,s);
            nc_concat_bf16(g.d_normed,g.d_ffn_in,g.d_mtp_concat,n,H,s);
            linear(g.d_mtp_concat,m.linear,g.d_mtp_x,n);
            nc_rmsnorm_bf16(g.d_mtp_x,m.attn_norm,g.d_normed,n,H,c.norm_eps,s,g.slot(Slot::Attn,n));
            if(predict){
                nc_rmsnorm_bf16(g.d_mtp_x,m.moe.shortcut_pre_norm,g.d_shortcut,n,H,c.norm_eps,s,g.slot(Slot::Shortcut,n));
                route(m.moe,g.d_shortcut,n);
            }
            a.run_dsa_mixer(g,m.dsa,m.cache,c,g.d_normed,nullptr,pos+d-1,n,!predict);
            if(!predict)return;
            reduce(n,true,nullptr,g.d_mixer_out);
            nc_add_bf16(g.d_mtp_x,g.d_mixer_out,g.d_mtp_res,n*H,s);
            nc_rmsnorm_bf16(g.d_mtp_res,m.ffn_norm,g.d_ffn_in,n,H,c.norm_eps,s,g.slot(Slot::Ffn,n));
            shared(m.moe,nullptr,n);
            nc_add_bf16(g.d_routed_out,g.d_shared_out,g.d_ffn_out,n*H,s);
            nc_add_bf16(g.d_mtp_res,g.d_ffn_out,g.d_mtp_res,n*H,s);
            nc_rmsnorm_bf16(g.d_mtp_res,m.final_norm,g.d_final_h,n,H,c.norm_eps,s,g.slot(Slot::Head,n));
            head(g.d_final_h,1,d+1);
        }
        void enqueue(int pos,int n,int depth,bool last,const std::string& taps,bool proposed=false){
            if(a.mtp.loaded && pos>0 && !depth)draft(pos,0,1,g.d_saved_last_h,false);
            if(!proposed)for(int i=0;i<depth;i++)draft(pos,i,1,i?g.d_final_h:g.d_saved_last_h,true);
            if(a.capturing_step)tp::begin<<<1,1,0,s>>>(w.device_input,g.live_pos,0);
            a.record_gdp_hist=depth>0;
            trunk(pos,n,taps);
            a.record_gdp_hist=false;
            if(a.mtp.loaded && n>1){
                if(depth)draft(pos,depth,1,g.d_final_h+(depth-1)*H,false);
                else draft(pos,1,n-1,g.d_final_h,false);
            }
            if(last)head(g.d_final_h+(depth?0:(n-1)*H),depth?n:1,0);
            tp::commit<<<dim3(depth?192:12,depth?32:1),256,0,s>>>(depth?w.result:nullptr,w.gdp,
                g.d_final_h,g.d_saved_last_h,n);
        }
    };
    // Optional TP4 gating. A fixed-depth graph still needs only one launch.
    // The gated path stops between draft graphs. Each rank contributes its
    // own partition sum against the same global maximum, never a local softmax.
    bool propose(int pos,int& depth,float floor,std::string& err){
        for(int d=0;d<depth;++d){
            int at=pos+d-1;
            int slot=30+3*d+(at>=2048?2:at>=127?1:0);
            if(!work[0].exec[slot] && !parallel([&](int r,std::string& err){
                auto& w=work[r];auto& e=ranks[r];auto& a=*e.impl_;
                auto& g=a.gpus[0];auto s=g.stream;
                NC_CUDA_CHECK(cudaSetDevice(w.dev));
                Pass pass{a,g,e.cfg_,w,wire16,s};
                NC_CUDA_CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
                a.capturing_step=true;
                if(!d)tp::stage<<<1,1,0,s>>>(w.input,w.device_input,g.token_ids);
                pass.draft(pos,d,1,d?g.d_final_h:g.d_saved_last_h,true);
                a.capturing_step=false;
                // head() left the global argmax in w.sum[0:2]. Its token
                // is already staged. Reuse the remaining exchange scratch.
                draft_sum<<<32,256,0,s>>>(g.d_logits,V,w.sum);
                tp::butterfly<float><<<1,32,0,s>>>(w.l,w.sum+1,a.partial,32,{});
                tp::confidence<<<1,32,0,s>>>(a.partial,w.result,w.l.state);
                cudaGraph_t cg=nullptr;
                NC_CUDA_CHECK(cudaStreamEndCapture(s,&cg));
                auto status=cudaGraphInstantiate(&w.exec[slot],cg,nullptr,nullptr,0);
                cudaGraphDestroy(cg);
                NC_CUDA_CHECK(status);
                return true;
            },err))return false;
            if(!run(slot,err))return false;
            if(host->fault || !(host->probability>=0 && host->probability<=1)){
                err="TP4 draft probability exchange failed";return false;
            }
            if(!draft_allowed(host->probability,floor)){depth=d;break;}
        }
        return true;
    }
    bool forward(NcEngine& root,const int* tokens,int count,int depth,std::vector<int>* output,
                 std::vector<float>* logits,int* greedy,std::string& err){
        auto& o=root.opts_;
        if(depth && !root.cur_pos_){err="MTP needs a prefilled context";return false;}
        int pos=root.cur_pos_;
        // Keep a verify window in one attention regime, including the last
        // dense position. Never replay a graph captured at a different split.
        for(int cut:{127,2048})if(pos<cut)depth=std::min(depth,cut-pos-1);
        bool dump=!o.dump_taps_dir.empty()&&!root.impl_->taps_dumped;
        if(dump)std::filesystem::create_directories(o.dump_taps_dir);
        bool graph=o.graphs&&count==1&&pos>0&&!dump;
        bool gated=depth && o.mtp_floor>0;
        for(int r=0;r<4;r++)*work[r].input={pos,tokens[0]>=0&&tokens[0]<4*V?tokens[0]:0,int(depth&&logits)};
        if(gated && !propose(pos,depth,o.mtp_floor,err))return false;
        // The first draft reads the previous position. At each cut it
        // can be in a different attention regime from the verify window.
        int regime=pos>=2048?2:pos>=127?1:0;
        if(depth && (pos==127 || pos==2048))regime=pos==127?3:4;
        int slot=depth*5+regime;
        bool cached=graph&&work[0].exec[slot];
        if(logits)logits->resize(4*V);
        auto schedule=[&](int r,std::string& err){
            auto& w=work[r];auto& e=ranks[r];auto& a=*e.impl_;
            auto& g=a.gpus[0];auto s=g.stream;
            NC_CUDA_CHECK(cudaSetDevice(w.dev));
            Pass pass{a,g,e.cfg_,w,wire16,s};
            if(graph){
                NC_CUDA_CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
                a.capturing_step=true;
                tp::stage<<<1,1,0,s>>>(w.input,w.device_input,g.token_ids);
                pass.enqueue(pos,depth+1,depth,true,{},gated);
                a.capturing_step=false;
                cudaGraph_t cg=nullptr;
                NC_CUDA_CHECK(cudaStreamEndCapture(s,&cg));
                auto status=cudaGraphInstantiate(&w.exec[slot],cg,nullptr,nullptr,0);
                cudaGraphDestroy(cg);
                NC_CUDA_CHECK(status);
            }else{
                pass.prefill_rows=std::min(count,o.max_chunk);
                for(int done=0;done<count;){
                    int n=std::min(count-done,o.max_chunk);
                    auto* staging=reinterpret_cast<int*>(a.h_emb_stage);
                    for(int i=0;i<n;i++){
                        int x=tokens[done+i];staging[i]=x>=0&&x<4*V?x:0;
                    }
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.token_ids,staging,n*sizeof(int),cudaMemcpyHostToDevice,s));
                    pass.enqueue(pos+done,n+depth,depth,n+done==count,dump&&!done?o.dump_taps_dir:"");
                    NC_CUDA_CHECK(cudaGetLastError());
                    done+=n;
                    if(done<count)NC_CUDA_CHECK(cudaStreamSynchronize(s));
                }
            }
            return true;
        };
        if(!cached&&!parallel(schedule,err))return false;
        if(dump)root.impl_->taps_dumped=true;
        bool dispatched=graph&&lanes[0].thread.joinable();
        if(dispatched){
            if(!run(slot,err))return false;
        }else{
            if(graph)for(int r=0;r<4;r++){
                auto& w=work[r];auto& g=ranks[r].impl_->gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(w.dev));
                if(measure)lanes[r].time=std::chrono::steady_clock::now();
                NC_CUDA_CHECK(cudaGraphLaunch(w.exec[slot],g.stream));
            }
            auto& g=ranks[0].impl_->gpus[0];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaMemcpyAsync(host,work[0].result,sizeof(*host),cudaMemcpyDeviceToHost,g.stream));
        }
        if(measure&&graph)record();
        if(!dispatched||logits)for(int r=0;r<4;r++){
            auto& g=ranks[r].impl_->gpus[0];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if(!dispatched)NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            if(logits)NC_CUDA_CHECK(cudaMemcpy(logits->data()+r*V,g.d_logits,V*sizeof(float),cudaMemcpyDeviceToHost));
        }
        if(host->fault || host->count<1 || host->count>depth+1){
            err="TP4 failed to exchange data, reload required";return false;
        }
        if(greedy)*greedy=host->ids[0];
        if(output)output->assign(host->ids,host->ids+host->count);
        root.cur_pos_+=depth?host->count:count;
        auto& st=root.stats_;
        st.total_expert_lookups+=((count+depth)*28+depth)*10;
        st.vram_expert_hits=st.total_expert_lookups;
        if(depth || gated){st.mtp_drafted+=depth;st.mtp_accepted+=host->count-1;st.mtp_steps++;}
        return true;
    }
};

bool NcEngine::score_mtp(int token,int depth,std::vector<float>& logits,int& best,std::string& err){
    if(!tp_ && opts_.split_fast && placement_.mtp_loaded && depth>=1 && depth<=3 &&
       cur_pos_>0 && cur_pos_+depth<opts_.max_ctx){
        std::vector<int> result;
        if(!step_split(token,depth,result,err,&logits))return false;
        best=result.front();
        return true;
    }
    if(!tp_ || !placement_.mtp_loaded || depth<1 || depth>5 || !cur_pos_ || cur_pos_>=opts_.max_ctx){
        err="score_mtp requires TP4 (1..5) or split-fast (1..3) with MTP and a prefilled prompt";
        return false;
    }
    depth=std::min({depth,opts_.max_chunk-1,opts_.max_ctx-cur_pos_-1});
    return tp_->forward(*this,&token,1,depth,nullptr,&logits,&best,err);
}

bool NcEngine::load(const NcEngineOpts& opts,std::string& err){
    unload();
    if(opts.load_mtp && (opts.mtp_depth<1||opts.mtp_depth>5)){err="MTP depth must be 1..5";return false;}
    if(opts.placement!="auto"&&opts.placement!="tp4"&&opts.placement!="split"){
        err="unknown placement";return false;
    }
    if(opts.tp_wire!="bf16"&&opts.tp_wire!="fp32"){err="unknown TP wire type";return false;}
    if(opts.tp_mx_q8 < -1 || opts.tp_mx_q8 > 1){
        err="invalid TP routed activation mode";return false;
    }
    if(opts.tp_stripes!=16&&opts.tp_stripes!=32&&opts.tp_stripes!=64){
        err="TP prefill needs 16, 32 or 64 stripes";return false;
    }
    if((opts.stage_min && opts.stage_min<5) || opts.stage_warm<0 ||
       (opts.stage_warm && !opts.stage_min)){
        err="--stage-min needs at least 5 rows for warmup";return false;
    }
    if ((opts.stage_min || opts.split_fast || opts.split_pipe || opts.cpu_q8 || !opts.expert_profile.empty() ||
         !opts.route_trace.empty()) && (opts.placement!="split" || !opts.split_fast)) {
        err="split options require --placement split --split-fast";return false;
    }
    bool possible=opts.gpu_ids.size()==4&&opts.peer_device<0&&opts.split_block<0&&
        opts.fixed_slots<0&&opts.vram_experts_cap_gib<0&&opts.max_chunk>=4&&opts.max_chunk<=4096&&
        !GgufDir::is_gguf_path(opts.model_dir);
    if(possible&&opts.placement!="split"){
        auto ids=opts.gpu_ids;
        std::sort(ids.begin(),ids.end());
        if(ids[0]<0||std::adjacent_find(ids.begin(),ids.end())!=ids.end()){
            err="need four distinct GPU ids";return false;
        }
        if(!parse_nc_config(opts.model_dir+"/params.json",cfg_,err))return false;
        const auto& c=cfg_;
        possible=c.dim==3072&&c.num_blocks()==40&&c.vocab_size==262144&&c.num_experts==512&&
            c.n_heads==16&&c.head_dim==256&&c.n_kv_heads==1&&c.gdp_n_qk_heads==24&&c.gdp_n_v_heads==24&&
            c.gdp_qk_head_dim==128&&c.gdp_v_head_dim==64&&c.gdp_num_householder==3&&c.num_gdp_layers==32&&
            c.expert_hidden_dim==4096&&c.expert_latent_dim==768&&c.dsa_topk==2048&&
            c.hidden_dim==12288&&c.num_experts_per_tok==10&&(!opts.load_mtp||c.mtp_shortcut_moe);
        if(possible){
            if(!(opts.mtp_floor>=0 && opts.mtp_floor<=1) ||
               (opts.mtp_floor>0 && (!opts.load_mtp || !opts.graphs || !opts.tp_parallel ||
                                     !opts.dump_taps_dir.empty()))){
                err="TP4 probability gating needs MTP, graphs, parallel launch and no taps";return false;
            }
            impl_->taps_dumped=false;opts_=opts;
            auto tp=std::make_unique<Tp>();
            if(tp->init(*this,err)){tp_=std::move(tp);return true;}
            if(opts.placement=="tp4" || (err.find("insufficient free memory")==std::string::npos &&
                err!="TP4 requires sm_80 or newer"))return false;
            std::fprintf(stderr,"[tp4] %s, using split\n",err.c_str());err.clear();
        }
    }
    if(opts.placement=="tp4"){err="TP4 needs official Nano and four resident GPUs";return false;}
    if(opts.load_mtp && opts.mtp_depth>3){err="MTP depths 4 and 5 need TP4";return false;}
    return load_local(opts,-1,err);
}
