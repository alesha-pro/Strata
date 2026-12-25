#include "strata/hy4flash_gguf/smart_policy.hpp"
#include <cstdio>
#include <set>

using namespace strata::hy4_flash::smart;
static void check(bool ok) { if (!ok) throw std::runtime_error("cache invariant"); }

int main() try {
    std::istringstream text("# code, then a separate answer\n1 0 12\n1 1 9\n1 1 1\n1 2 4\n1 3 5\n");
    const auto profile=read_profile(text,2);
    check(profile[1][1]==10 && profile[0][0]==0);
    for (auto bad:{"2 0 1","1 512 1","1 -1 1","1 0 -1","1 0","1 0 1 2","P 1 2 3"}) {
        bool failed=false;
        try { std::istringstream row(bad); (void)read_profile(row,2); }
        catch (const std::runtime_error&) { failed=true; }
        check(failed);
    }
    int32_t ids[16];
    std::iota(ids,ids+16,4);
    Hints hints;
    const int32_t predicted[]={512,-1,4,511,19};
    const float scores[]={1,1,0.1f,1,0.9f};
    hints.publish(predicted,scores,5,6,0.15f);
    const auto word=hints.take();
    check(!hints.take() && Hints::contains(word,511) && !Hints::contains(word,4));
    Policy guided(5,50,profile[1]);
    check(!guided.observe(ids,16,true,2,word).encode()); // no speculative count
    check(guided.observe(ids,16,true,2,word).incoming==19); // 511 never routed
    Policy p(5,50,profile[1]);
    check(p.size()==4 && p.capacity()==4 && p.pinned()==2);
    check(!p.observe(ids,16,true,2).encode());
    auto a=p.observe(ids,16,true,2);
    check(a.incoming==4 && a.victim>=2 && a.slot==4 && p.slots()[4]<0);
    const auto old=p.slots();
    for (int n=0;n<5;++n) check(!p.observe(ids,16,true,2).encode());
    check(p.slots()==old);  // delayed DMA
    p.acknowledge(a.encode());
    check(p.slots()[4]==4 && p.slots()[a.victim]<0);
    bool failed=false;
    try { p.acknowledge(a.encode()); } catch (const std::runtime_error&) { failed=true; }
    check(failed);
    for (int n=0;n<1500;++n) {
        for (int i=0;i<16;++i) ids[i]=20+((i+n/100)%200);
        auto next=p.observe(ids,16,true,2);
        if (next.encode()) {
            check(std::find(p.slots().begin(),p.slots().end(),next.slot)==p.slots().end());
            p.acknowledge(next.encode());
        }
        std::set<int> slots;
        for (auto slot:p.slots()) if (slot>=0) check(slots.insert(slot).second);
        check(slots.size()==4 && p.slots()[0]==0 && p.slots()[1]==1);
    }
    check(p.slots()[4]<0);  // a past topic decayed
    Policy ring(3,50,{});
    check(!ring.observe(ids,16,false,1).encode()); // freeze
    auto new_id=ring.observe(ids,16,true,1);
    check(ring.size()==0 && new_id.victim<0 && new_id.slot==0);
    ring.acknowledge(new_id.encode());
    check(ring.size()==1 && ring.slots()[ids[0]]==0);
    Policy full(512,0,{});
    check(full.size()==512 && !full.observe(ids,16,true,1).encode());
    Policy none(1,0,{});
    check(!none.observe(ids,16,true,1).encode());
    std::puts("smart policy: delayed commit, pinned slots, decay, full/empty and bad profiles OK");
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
