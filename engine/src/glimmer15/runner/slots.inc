// The model and scratch arrays belong to the TP group. Only request state,
// retained taps and captured graphs are private to each conversation.
struct SlotRank {
    t::Workspace w{};
    t::Config cfg{};
    d::Scratch* buf=nullptr;
    d::Cache* cache=nullptr;
    d::State* state=nullptr;
    int* prompt=nullptr;
    std::unique_ptr<t::Engine> engine;
    std::unique_ptr<Graph> pre,early,tail,decode;

    void exchange(Rank& r) {
        using std::swap;
        swap(w,r.w); swap(cfg,r.cfg);
        swap(buf,r.buf); swap(cache,r.cache); swap(state,r.state);
        swap(prompt,r.prompt); swap(engine,r.engine);
        swap(pre,r.pre); swap(early,r.early); swap(tail,r.tail); swap(decode,r.decode);
    }

    void allocate(Rank& r,int kv_limit) {
        cfg=r.cfg;
        w=r.w;
        for(int j=0;j<52;++j){
            size_t bytes=j%4==3?size_t(kv_limit)*80:t::ring*256;
            w.keys[j]=r.mem.alloc<char>(bytes);
            w.values[j]=r.mem.alloc<char>(bytes);
        }
        w.state=r.mem.alloc<t::State>(1);
        w.taps=r.mem.alloc<B>(size_t(r.batch)*5*H);
        prompt=r.mem.alloc<int>(r.allocation);
        state=r.mem.alloc<d::State>(1);
        cache=r.mem.alloc<d::Cache>(5);
        buf=r.mem.alloc<d::Scratch>(1);
    }
};

// Global KV is append-only below a checkpoint. Windowed target layers
// and the draft cache wrap during generation, so save those separately.
struct PrefixImage {
    char* rolling=nullptr;
    d::Cache* draft=nullptr;
    static constexpr size_t bytes=t::ring*256;
    void ensure(Rank& r){
        if(!rolling){

            rolling=r.mem.alloc<char>(78*bytes);
            draft=r.mem.alloc<d::Cache>(5);
        }
    }
    void transfer(Rank& r,bool restore){
        require(!restore||rolling,"missing cache image");
        ensure(r);
        auto copy=[&](void* snapshot,void* live,size_t n){
            CU(cudaMemcpyAsync(restore?live:snapshot,restore?snapshot:live,n,
                               cudaMemcpyDeviceToDevice,r.stream));
        };
        int k=0;
        for(int j=0;j<52;++j)if(j%4!=3){
            copy(rolling+(k++)*bytes,r.w.keys[j],bytes);
            copy(rolling+(k++)*bytes,r.w.values[j],bytes);
        }
        copy(draft,r.cache,5*sizeof(d::Cache));
    }
};

struct ActiveSlot {
    PrefixImage image[2];
    vector<int> saved;
    int reused=0,cut=0,save_step=0;
    bool valid=false;

    SlotRank device[2];
    int length=0,limit=0,batch=0,chunks=0,early=0,last=0,tail=0,step=0,generated=0;
    bool started=false,done=false;
    void open(Session& session,const vector<int>& input,int max_new) {
        length=int(input.size());limit=max_new;
        started=done=false;
        step=generated=0;
        // Leave at least 32 tokens for chat-template changes. One extra
        // input token is always evaluated to produce the next anchor.
        reused=valid&&length>=int(saved.size())+33&&
               std::equal(saved.begin(),saved.end(),input.begin())?int(saved.size()):0;
        int fresh=length-reused;
        batch=session.ranks[0]->batch;
        while(batch>128&&fresh<batch)batch/=2;
        if(session.ranks[0]->allocation>262144 && length+limit+16>524288 && batch==128)batch=64;
        chunks=std::max(0,fresh-33)/batch;
        last=fresh-chunks*batch;
        tail=(last-1)/16;
        last-=16*tail;
        save_step=chunks+std::max(0,tail-2);
        cut=reused+chunks*batch+std::max(0,tail-2)*16;
        if(cut<128)cut=0;
        early=std::max(0,(cut-reused-d::W)/batch);
        valid=reused>0&&cut==reused;
        saved.assign(input.begin(),input.begin()+cut);
        session.each([&](Rank& r){
            r.reset(input,limit,"mix","bf16");
            if(reused){
                image[r.id].transfer(r,true);
                t::State target{reused,0,0,0};
                d::State draft{0,reused,0,limit-1,0,0};
                CU(cudaMemcpyAsync(r.w.state,&target,sizeof(target),cudaMemcpyHostToDevice,r.stream));
                CU(cudaMemcpyAsync(r.state,&draft,sizeof(draft),cudaMemcpyHostToDevice,r.stream));
                r.sync();
            }
            if(early)r.capture(r.early,[&]{r.prefill(batch,false,false);});
            if(chunks>early)r.capture(r.pre,[&]{r.prefill(batch,false,true);});
            if(tail)r.capture(r.tail,[&]{r.prefill(16,false,true);});
            r.capture(r.decode,[&]{r.round(false);});
        });
    }

    vector<int> advance(Session& session) {
        vector<int> tokens;
        if(step<chunks+tail){
            int stop=std::min(step+std::max(1,512/batch),chunks+tail);
            for(;step<stop;++step){
                session.each([&](Rank& r){
                    auto& g=step<early?r.early:step<chunks?r.pre:r.tail;
                    CU(g->replay(r.stream));
                    if(cut>reused&&step+1==save_step)image[r.id].transfer(r,false);
                });
            }
            session.sync();
            session.mesh.verify();
            if(cut&&step>=save_step)valid=true;
            if(step<chunks+tail)return tokens;
        }
        if(!started){
            session.each([&](Rank& r){r.prefill(last,true,true);});
            session.sync();
            int first=session.ranks[0]->anchor();
            require(first==session.ranks[1]->anchor(),"slot anchor mismatch");
            tokens.push_back(first);
            started=true;
        }else{
            session.each([](Rank& r){CU(r.decode->replay(r.stream));});
            session.sync();
            auto& a=*session.ranks[0]->host;
            auto& b=*session.ranks[1]->host;
            require(a.count>=1&&a.count<=16&&a.pos==b.pos&&a.count==b.count&&
                    std::equal(a.emitted_ids,a.emitted_ids+a.count,b.emitted_ids),"slot TP mismatch");
            tokens.assign(a.emitted_ids,a.emitted_ids+a.count);
            done=a.stop_flag;
        }
        generated+=int(tokens.size());
        done=done||generated>=limit||tokens.back()==200001||tokens.back()==200008;
        session.mesh.verify();
        if(done)session.each([&](Rank& r){r.validate(length+generated-1);});
        return tokens;
    }
};

// Each lane retains its own draft history and causal address space. The
// verifier consumes one packed matrix of 16 rows per participating lane.
struct VerifyBatch {
    std::unique_ptr<Graph> graphs[2][64];
    d::RoundOutput* outputs[2]{};
    unsigned long long rounds[5]{};
    void init(Session& s){
        s.each([&](Rank& r){
            require(r.batch>=64 && r.cfg.fused,"batch needs fused projections and 64 scratch rows");
            CU(cudaHostAlloc(&outputs[r.id],4*sizeof(d::RoundOutput),cudaHostAllocDefault));
        });
    }
    void invalidate(Session& s,int id){
        s.each([&](Rank& r){
            for(int mask=0;mask<64;mask++)if(mask&(1<<id))graphs[r.id][mask].reset();
        });
    }
    void run(Session& s,ActiveSlot* slots,int mask,int first){
        int ids[6],count=0;
        for(int i=0;i<6;i++)if(mask&(1<<i)){
            require(slots[i].started&&!slots[i].done,"batch lane inactive");
            ids[count++]=i;
        }
        require((count==2||count==4)&&ids[0]==first,"invalid batch");
        s.each([&](Rank& r){
            auto& g=graphs[r.id][mask];
            // Bound the number of resident graph executables per GPU.
            if(!g){
                int count_live=0;
                for(auto& cached:graphs[r.id])if(cached)++count_live;
                if(count_live>=8)for(auto& cached:graphs[r.id])if(cached){cached.reset();break;}
            }
            auto select=[&](int j){
                if(j==0)return;
                auto& a=slots[first].device[r.id];
                auto& b=slots[ids[j]].device[r.id];
                a.exchange(r); b.exchange(r);
            };
            auto restore=[&](int j){
                if(j==0)return;
                slots[ids[j]].device[r.id].exchange(r);
                slots[first].device[r.id].exchange(r);
            };
            if(!g)r.capture(g,[&]{
                t::Engine* engines[4];
                for(int j=0;j<count;j++){
                    select(j);
                    engines[j]=r.engine.get();
                    r.propose_slot();
                    restore(j);
                }
                for(int j=0;j<count;j++){
                    auto b=j?slots[ids[j]].device[r.id].buf:r.buf;
                    lookup<<<16,512,0,r.stream>>>(r.embedding,b->ids,r.w.res+j*16*H,nullptr);
                }
                r.engine->shadow(16*count,r.stream,engines);
                for(int j=0;j<count;j++){
                    select(j);
                    auto view=r.w;
                    int row=j*16;
                    view.x+=row*H;view.z.a+=row*H;view.z.scale+=row;view.z.sum+=row*(H/256);
                    r.project(t::Op::head,52,16,H,view,r.stream);
                    d::commit(r.state,r.buf->ids,r.buf->target,r.out,r.stream);
                    CU(Rank::publish(&r,r.state,r.stream));
                    CU(cudaMemcpyAsync(outputs[r.id]+j,r.out,sizeof(*r.out),cudaMemcpyDeviceToHost,r.stream));
                    restore(j);
                }
            });
            CU(g->replay(r.stream));
        });
        s.sync();s.mesh.verify();
        if(++rounds[count]==1||rounds[count]%32==0)
            cerr<<"verify batch="<<count<<" rows="<<16*count<<" rounds="<<rounds[count]<<"\n";
        for(int j=0;j<count;j++){
            auto& a=outputs[0][j];auto& b=outputs[1][j];
            require(a.count>0&&a.count<=16&&a.pos==b.pos&&a.count==b.count&&a.stop_flag==b.stop_flag&&
                    std::equal(a.emitted_ids,a.emitted_ids+a.count,b.emitted_ids),"batch rank mismatch");
            auto& slot=slots[ids[j]];
            slot.generated+=a.count;
            int last=a.emitted_ids[a.count-1];
            slot.done=a.stop_flag||slot.generated>=slot.limit||last==200001||last==200008;
            if(slot.done)s.each([&](Rank& r){
                if(j)slots[ids[j]].device[r.id].exchange(r);
                r.validate(slot.length+slot.generated-1);
                if(j)slots[ids[j]].device[r.id].exchange(r);
            });
            cout<<"STEP "<<slot.length<<" "<<int(slot.done);
            for(int k=0;k<a.count;k++)cout<<" "<<a.emitted_ids[k];
            cout<<"\n";
        }
        cout.flush();
    }
    ~VerifyBatch(){
        for(int i=0;i<2;i++){
            cudaSetDevice(i);
            for(auto& g:graphs[i])g.reset();
            if(outputs[i])cudaFreeHost(outputs[i]);
        }
    }
};

// Host tier owns only completed checkpoints. Both ranks are transferred
// together while the stdio dispatcher owns the inactive destination slot.
struct HostCheckpoint {
    vector<int> ids;
    std::unique_ptr<unsigned char[]> data;
    size_t stride() const {
        return 26*ids.size()*80 + 78*PrefixImage::bytes + 5*sizeof(d::Cache);
    }
    size_t bytes() const {return 2*stride()+ids.capacity()*sizeof(int)+sizeof(*this);}
    void transfer(Session& session,ActiveSlot& slot,bool restore){
        session.each([&](Rank& r){
            auto& img=slot.image[r.id];
            img.ensure(r);
            auto ptr=data.get()+r.id*stride();
            auto copy=[&](void* dev,size_t n){
                if(restore){CU(cudaMemcpy(dev,ptr,n,cudaMemcpyHostToDevice));}
                else {CU(cudaMemcpy(ptr,dev,n,cudaMemcpyDeviceToHost));}
                ptr+=n;
            };
            for(int i=3;i<52;i+=4){
                copy(r.w.keys[i],ids.size()*80);
                copy(r.w.values[i],ids.size()*80);
            }
            copy(img.rolling,78*PrefixImage::bytes);
            copy(img.draft,5*sizeof(d::Cache));
        });
    }
};
struct HostTier {
    static constexpr size_t GiB=1ULL<<30;
    size_t limit=size_t(std::clamp(env("GLIMMER_RAM_GIB",128),0,128))*GiB;
    size_t used=0,hits=0,spills=0,dropped=0,skipped=0;
    vector<HostCheckpoint> entries;
    static size_t available(){
        std::ifstream in("/proc/meminfo");
        string key,unit;size_t kb;
        while(in>>key>>kb>>unit)if(key=="MemAvailable:")return kb*1024;
        return 0;
    }
    static bool matches(const vector<int>& prefix,const vector<int>& input){
        return !prefix.empty() && input.size()>=prefix.size()+33 &&
               std::equal(prefix.begin(),prefix.end(),input.begin());
    }
    void store(Session& s,ActiveSlot& slot){
        if(!limit||!slot.valid||!slot.done||slot.saved.empty())return;
        HostCheckpoint item;
        try {
            item.ids=slot.saved;
            const size_t need=item.bytes();
            if(need>limit){++skipped;return;}
            for(size_t i=0;i<entries.size();i++)if(entries[i].ids==item.ids){
                used-=entries[i].bytes();
                entries.erase(entries.begin()+i);
                break;
            }
            while(!entries.empty()&&used+need>limit){
                used-=entries.front().bytes();
                entries.erase(entries.begin());++dropped;
            }
            if(used+need>limit||available()<16*GiB+need){++skipped;return;}
            item.data.reset(new unsigned char[2*item.stride()]);
            item.transfer(s,slot,false);
            entries.push_back(std::move(item));
            used+=need;++spills;
        }catch(const std::bad_alloc&){++skipped;}
    }
    bool select(Session& s,ActiveSlot& slot,const vector<int>& input){
        size_t best=slot.valid&&matches(slot.saved,input)?slot.saved.size():0;
        size_t index=entries.size();
        for(size_t i=0;i<entries.size();i++){
            const auto& p=entries[i].ids;
            if(p.size()>best&&matches(p,input)){best=p.size();index=i;}
        }
        if(index==entries.size()){
            if(!best)store(s,slot);
            return false;
        }
        // Reserve the hit's bytes until both transfers finish. Neither the
        // displaced checkpoint nor the restored one can exceed the budget.
        HostCheckpoint found=std::move(entries[index]);
        entries.erase(entries.begin()+index);
        if(slot.saved!=found.ids)store(s,slot);
        found.transfer(s,slot,true);
        used-=found.bytes();
        slot.saved=std::move(found.ids);
        slot.valid=true;
        ++hits;return true;
    }
};

int serve_slots(Session& session,int capacity) {
    HostTier ram;
    require(session.mesh.nr==2&&session.mesh.na==2,"four slots require TP2");
    int lanes=env("GLIMMER_SLOTS",4);
    ActiveSlot slots[6];
    session.each([&](Rank& r){
        for(int i=1;i<lanes;++i)slots[i].device[r.id].allocate(r, i<4?capacity:std::min(capacity,262144));
    });
    VerifyBatch batch;batch.init(session);
    int current=0;
    cout<<"READY "<<lanes<<" "<<capacity<<std::endl;
    string line;
    while(std::getline(std::cin,line)){
        if(line=="QUIT")break;
        std::istringstream in(line);
        int id;string op;
        require(bool(in>>op>>id)&&id>=0&&id<lanes,"invalid slot");
        if(id!=current){
            session.each([&](Rank& r){
                slots[current].device[r.id].exchange(r);
                slots[id].device[r.id].exchange(r);
            });
            current=id;
        }
        auto& slot=slots[id];
        if(op=="BATCH"){
            int mask=0;require(bool(in>>mask)&&mask>0&&mask<(1<<lanes),"invalid mask");
            batch.run(session,slots,mask,id);
        }else if(op=="OPEN"){
            batch.invalidate(session,id);
            string body;std::getline(in,body);
            vector<int> ids;int limit;
            if(!parse_request(body,id<4?capacity:std::min(capacity,262144),V,ids,limit)){
                cout<<"ERR invalid token budget"<<std::endl;
                continue;
            }
            double start=now();
            bool restored=ram.select(session,slot,ids);
            int transfer_ms=int(1000*(now()-start));
            slot.open(session,ids,limit);
            cout<<"OK "<<slot.reused<<" "<<slot.cut<<" "<<restored<<" "<<ram.used<<" "<<ram.limit
                <<" "<<ram.entries.size()<<" "<<ram.hits<<" "<<ram.spills<<" "<<ram.dropped
                <<" "<<ram.skipped<<" "<<transfer_ms<<std::endl;
        }else if(op=="STEP"){
            require(slot.length&&!slot.done,"inactive slot");
            auto tokens=slot.advance(session);
            int read=slot.started?slot.length:slot.reused+std::min(slot.step,slot.chunks)*slot.batch+
                     std::max(0,slot.step-slot.chunks)*16;
            cout<<"STEP "<<read<<" "<<int(slot.done);
            for(int token:tokens)cout<<" "<<token;
            cout<<std::endl;
        }else throw std::runtime_error("unknown command");
    }
    return 0;
}
