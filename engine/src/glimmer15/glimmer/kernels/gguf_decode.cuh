#pragma once
// GGML block layouts and grids from Strata. Each lane decodes eight
// consecutive weights, also the unit of reuse for the two BF16 MMAs.
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

namespace glimmer::gguf {
template<int T>
__device__ __forceinline__ void decode8(const uint8_t *data,int i,float (&v)[8]){
    int b=i/256, t=(i%256)/8, g=t/4, l=t%4;
    if constexpr(T==30){
        const auto *p=reinterpret_cast<const bf*>(data)+i;
        for(int j=0;j<8;j++)v[j]=float(p[j]);
    }else if constexpr(T==8){
        const auto& x=reinterpret_cast<const block_q8_0*>(data)[i/32];
        for(int j=0;j<8;j++)v[j]=float(x.d)*x.qs[8*l+j];
    }else if constexpr(T==42){
        const auto& x=reinterpret_cast<const block_q2_0*>(data)[i/64];
        int r=(t%8)*2, q=x.qs[r]+256*x.qs[r+1];
        for(int j=0;j<8;j++)v[j]=float(x.d)*(((q>>(2*j))&3)-1);
    }else if constexpr(T==19||T==29){
        unsigned index;
        float d,delta;
        if constexpr(T==19){
            const auto& x=reinterpret_cast<const block_iq1_s*>(data)[b];
            int h=x.qh[g];
            index=x.qs[t]|(((h>>(3*l))&7)<<8);
            d=float(x.d)*(2*((h>>12)&7)+1);
            delta=(h&0x8000?-IQ1S_DELTA:IQ1S_DELTA)-1.f;
        }else{
            const auto& x=reinterpret_cast<const block_iq1_m*>(data)[b];
            const auto *s=reinterpret_cast<const uint16_t*>(x.scales);
            int bits=(s[0]>>12)|((s[1]>>8)&240)|((s[2]>>4)&3840)|(s[3]&61440);
            int h=x.qh[t/2]>>(4*(t%2));
            index=x.qs[t]|((h&7)<<8);
            d=float(__ushort_as_half(bits))*(2*((s[t/8]>>(3*((t/2)%4)))&7)+1);
            delta=(h&8?-IQ1M_DELTA:IQ1M_DELTA)-1.f;
        }
        unsigned grid=iq1s_grid_gpu[index];
        for(int j=0;j<8;j++)v[j]=d*(float((grid>>(8*(j%4)+4*(j/4)))&15)+delta);
    }else if constexpr(T==16||T==17||T==22||T==18||T==21){
        uint64_t grid;
        int signs;
        float d;
        if constexpr(T==16){
            const auto& x=reinterpret_cast<const block_iq2_xxs*>(data)[b];
            const auto *p=x.qs+4*g;
            unsigned a=p[2]|(unsigned(p[3])<<16);
            grid=iq2xxs_grid[reinterpret_cast<const uint8_t*>(p)[l]];
            signs=ksigns_iq2xs[(a>>(7*l))&127];
            d=float(x.d)*(.5f+(a>>28))*.25f;
        }else if constexpr(T==17){
            const auto& x=reinterpret_cast<const block_iq2_xs*>(data)[b];
            int q=x.qs[t];
            grid=iq2xs_grid[q&511];
            signs=ksigns_iq2xs[q>>9];
            d=float(x.d)*(.5f+((x.scales[g]>>(4*(l/2)))&15))*.25f;
        }else if constexpr(T==22){
            const auto& x=reinterpret_cast<const block_iq2_s*>(data)[b];
            grid=iq2s_grid[x.qs[t]|(((x.qh[g]>>(2*l))&3)<<8)];
            signs=x.qs[32+t];
            d=float(x.d)*(.5f+((x.scales[g]>>(4*(l/2)))&15))*.25f;
        }else if constexpr(T==18){
            const auto& x=reinterpret_cast<const block_iq3_xxs*>(data)[b];
            const auto *p=reinterpret_cast<const uint16_t*>(x.qs+64+4*g);
            unsigned a=p[0]|(unsigned(p[1])<<16);
            grid=iq3xxs_grid[x.qs[2*t]]|(uint64_t(iq3xxs_grid[x.qs[2*t+1]])<<32);
            signs=ksigns_iq2xs[(a>>(7*l))&127];
            d=float(x.d)*(.5f+(a>>28))*.5f;
        }else{
            const auto& x=reinterpret_cast<const block_iq3_s*>(data)[b];
            int h=x.qh[g]>>(2*l);
            grid=iq3s_grid[x.qs[2*t]|((h&1)<<8)]|(uint64_t(iq3s_grid[x.qs[2*t+1]|((h&2)<<7)])<<32);
            signs=x.signs[t];
            d=float(x.d)*(1+2*((x.scales[g/2]>>(4*(g%2)))&15));
        }
        for(int j=0;j<8;j++)v[j]=d*float(int((grid>>(8*j))&255)*(signs&(1<<j)?-1:1));
    }else if constexpr(T==23){
        const auto& x=reinterpret_cast<const block_iq4_xs*>(data)[b];
        int sc=((x.scales_l[g/2]>>(4*(g%2)))&15)|(((x.scales_h>>(2*g))&3)<<4);
        float d=float(x.d)*(sc-32);
        for(int j=0;j<8;j++)v[j]=d*kvalues_iq4nl[(x.qs[16*g+8*(l%2)+j]>>(4*(l/2)))&15];
    }else if constexpr(T==10){
        const auto& x=reinterpret_cast<const block_q2_K*>(data)[b];
        int s=x.scales[t/2];
        float d=__low2float(x.dm)*(s&15),m=__high2float(x.dm)*(s>>4);
        for(int j=0;j<8;j++)v[j]=d*((x.qs[32*(g/4)+8*l+j]>>(2*(g%4)))&3)-m;
    }else if constexpr(T==11){
        const auto& x=reinterpret_cast<const block_q3_K*>(data)[b];
        int r=t/2;
        int s=((x.scales[r%8]>>(4*(r/8)))&15)|(((x.scales[8+r%4]>>(2*(r/4)))&3)<<4);
        float d=float(x.d)*(s-32);
        for(int j=0;j<8;j++){
            int q=(x.qs[32*(g/4)+8*l+j]>>(2*(g%4)))&3;
            v[j]=d*(q-((x.hmask[8*l+j]&(1<<g))?0:4));
        }
    }else if constexpr(T==12||T==13){
        using Block=std::conditional_t<T==12,block_q4_K,block_q5_K>;
        const auto& x=reinterpret_cast<const Block*>(data)[b];
        const auto *s=x.scales;
        int sc=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
        int mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
        float d=__low2float(x.dm)*sc,m=__high2float(x.dm)*mn;
        for(int j=0;j<8;j++){
            int q=(x.qs[32*(g/2)+8*l+j]>>(4*(g%2)))&15;
            if constexpr(T==13)q|=((x.qh[8*l+j]>>g)&1)<<4;
            v[j]=d*q-m;
        }
    }else if constexpr(T==14){
        const auto& x=reinterpret_cast<const block_q6_K*>(data)[b];
        float d=float(x.d)*x.scales[t/2];
        for(int j=0;j<8;j++){
            int q=(x.ql[64*(g/4)+32*(g%2)+8*l+j]>>(4*((g/2)%2)))&15;
            q|=((x.qh[32*(g/4)+8*l+j]>>(2*(g%4)))&3)<<4;
            v[j]=d*(q-32);
        }
    }
}
} // namespace glimmer::gguf
