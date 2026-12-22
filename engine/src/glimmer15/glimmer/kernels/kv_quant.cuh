#pragma once
#include "attn_prep.cuh"

namespace glimmer::target {
// Eight consecutive columns of global KV group idx as BF16. Retain FP32
// offset + scale arithmetic before the conversion (fractional offsets).
__device__ __forceinline__ uint4 dequant(const void* base,int idx,int part,bool wide){
    uint2 code;
    float off,scale;
    if(wide){
        auto& a=static_cast<const KV32x8*>(base)[idx];
        code={reinterpret_cast<const unsigned*>(a.bits)[2*part],reinterpret_cast<const unsigned*>(a.bits)[2*part+1]};
        off=float(a.offset);scale=float(a.scale);
    }else{
        auto& a=static_cast<const KV32*>(base)[idx];
        unsigned v=reinterpret_cast<const unsigned*>(a.bits)[part];
        // Spread the nibbles over bytes.
        auto spread=[](unsigned x){x=(x|(x<<8))&0x00ff00ff;return (x|(x<<4))&0x0f0f0f0f;};
        code={spread(v&0xffff),spread(v>>16)};
        off=float(a.offset);scale=float(a.scale);
    }
    uint4 out;
    #pragma unroll
    for(int i=0;i<4;i++){
        unsigned v=(i<2?code.x:code.y)>>(16*(i%2));
        float x=(float(v&255)+off)*scale,y=(float((v>>8)&255)+off)*scale;
        asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(reinterpret_cast<unsigned*>(&out)[i]):"f"(y),"f"(x));
    }
    return out;
}
}
