#pragma once
// Decode the tile order from weights/gguf_tile.hpp to integer columns.
//
// Within one 256-column block every GGML format but Q8_0 and Q2_0 is one or
// two FP16 factors times small integers. The kernels keep these sums in
// int32, so their order does not matter. Integer logic runs at half the FP32
// rate on SM86, hence the effort to expand eight columns per few LOP3/PRMT.
#include "glimmer/weights/gguf_tile.hpp"
#include "gguf_decode.cuh"

namespace glimmer::gguf {
using U=unsigned;
#define D __device__ __forceinline__
enum Kind {
    single,       // step scale and code fit one signed byte together
    digits,       // their product takes two bytes, 128*high+low
    pair,         // code times scale, and a separate minimum
    stepped,      // one integer scale per 32 columns, applied to each IMMA
    stepped_pair, // the same with a minimum
    halves,       // one integer scale per 16 columns, two masked IMMAs
    floats        // one FP16 scale per 32 or 64 columns
};
constexpr Kind kind(int t){
    return t==11?single:t==17||t==22||t==29?digits:t==10?pair:t==12||t==13?stepped_pair:
           t==14?halves:t==8||t==42?floats:stepped;
}
// IMMA operands per 32 columns. The minimum of a format adds two per block.
constexpr int planes(int t){return kind(t)==digits||kind(t)==halves?2:1;}
// FP32 additions per output and block.
constexpr int terms(int t){return t==8?8:t==42?4:kind(t)==pair||kind(t)==stepped_pair?2:1;}
// Entries per row pair and step of the table that the IMMA lanes share.
constexpr int step_width(int t){return kind(t)==halves?4:2;}
constexpr bool has_steps(int t){return kind(t)==stepped||kind(t)==stepped_pair||kind(t)==halves||kind(t)==floats;}

// Shared lookup tables, derived once per device from the GGML codebooks.
// The codebook comes first, then the byte values of each scale index.
constexpr int grid_bytes(int t){
    return t==16?1024:t==17?2560:t==18?1024:t==19||t==29?8192:t==21?2048:t==22?4096:0;
}
constexpr int table_bytes(int t){
    return grid_bytes(t)+(t==17||t==22?256:t==29?128:t==11?512:0);
}
constexpr int table_slot(int t){return t==16?0:t==17?1:t==18?2:t==19||t==29?3:t==21?4:t==22?5:6;}
static __device__ uint4 tables[7][520];
D void copy16(uint4* dst,const void* src){
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
        ::"r"(U(__cvta_generic_to_shared(dst))),"l"(src):"memory");
}
// Arrives with the next group of copies.
template<int T> D void fill(char* lut){
    for(int i=threadIdx.x;i<table_bytes(T)/16;i+=blockDim.x)
        copy16(reinterpret_cast<uint4*>(lut)+i,&tables[table_slot(T)][i]);
}
D uint4 stream(const uint8_t* p){return *reinterpret_cast<const uint4*>(p);}
D uint2 stream2(const uint8_t* p){return *reinterpret_cast<const uint2*>(p);}
D U stream1(const uint8_t* p){return *reinterpret_cast<const U*>(p);}
D U stream16(const uint8_t* p){return *reinterpret_cast<const unsigned short*>(p);}
D U stream8(const uint8_t* p){return *p;}
// Where Codes and Header take the bytes of a tile from.
struct Direct {
    D uint4 four(const uint8_t* p){return stream(p);}
    D uint2 two(const uint8_t* p){return stream2(p);}
    D U one(const uint8_t* p){return stream1(p);}
    D U half(const uint8_t* p){return stream16(p);}
    D U byte(const uint8_t* p){return stream8(p);}
};
// The first pass only starts the loads. The second one, a block later,
// repeats the calls and finds the words in registers.
template<int N> struct Ahead {
    U w[N];
    int n;
    bool ready;
    D U put(U x){return ready?w[n++]:w[n++]=x;}
    D uint4 four(const uint8_t* p){uint4 v={};if(!ready)v=stream(p);return {put(v.x),put(v.y),put(v.z),put(v.w)};}
    D uint2 two(const uint8_t* p){uint2 v={};if(!ready)v=stream2(p);return {put(v.x),put(v.y)};}
    D U one(const uint8_t* p){return put(ready?0:stream1(p));}
    D U half(const uint8_t* p){return put(ready?0:stream16(p));}
    D U byte(const uint8_t* p){return put(ready?0:stream8(p));}
};
D float half_bits(U x){return __half2float(__ushort_as_half(x));}
D U bfe(U x,int bit,int width){return (x>>bit)&((1u<<width)-1);}
D U move(U x,int from,int to){return from>to?x>>(from-to):x<<(to-from);}
D U prmt(U a,U b,U sel){
    U y;
    asm("prmt.b32 %0,%1,%2,%3;":"=r"(y):"r"(a),"r"(b),"r"(sel));
    return y;
}
D uint2 expand8(U low,U high,U sel){return {prmt(low,high,sel),prmt(low,high,sel>>16)};}
// Grid magnitudes are positive, so adding one after the inversion never
// carries into the neighboring byte.
D U negate(U x,U mask){return (x^mask)+(mask&0x01010101);}
D U word(const uint4& v,int i){return i==0?v.x:i==1?v.y:i==2?v.z:v.w;}
D U word(const uint2& v,int i){return i?v.y:v.x;}
D U lookup(const char* lut,U i){return reinterpret_cast<const U*>(lut)[i];}

// The eighth sign makes the number of negatives even.
D U even(U m){return m|(__popc(m)&1)<<7;}
// Bit i to bit 4*i+2.
D U spread(U m){
    m=(m<<2|m<<14)&0x003c003c;
    m=(m|m<<6)&0x0c0c0c0c;
    return (m|m<<3)&0x44444444;
}

template<int T> struct Codes {
    static constexpr int wide=T==8?4:T==12||T==13||T==14||T==23?2:T==16||T==19||T==22||T==29?0:1;
    uint4 a[wide+(wide==0)],c;
    uint2 b,e;
    U high;
    D void load(const uint8_t* p,int lane){Direct f;load(f,p,lane);}
    template<class F> D void load(F& f,const uint8_t* p,int lane){
        #pragma unroll
        for(int i=0;i<wide;i++)a[i]=f.four(p+lane*16*wide+16*i);
        if constexpr(T==11||T==21)b=f.two(p+512+8*lane);
        if constexpr(T==13)b=f.two(p+1024+8*lane);
        if constexpr(T==14)c=f.four(p+1024+16*lane);
        if constexpr(T==16||T==19||T==22||T==29)b=f.two(p+8*lane);
        if constexpr(T==22)e=f.two(p+256+8*lane);
        if constexpr(T==16)e=seven(f,p+256,lane);
        if constexpr(T==18)b=seven(f,p+512,lane);
        if constexpr(T==29)high=f.one(p+256+4*lane);
        if constexpr(T==19)high=f.half(p+256+2*lane)|(U(f.byte(p+320+lane))<<16);
        if constexpr(T==21){
            high=f.half(p+768+2*lane);
            high=(high|(high<<8))&0x00ff00ff;
        }
        if constexpr(T==22)high=f.half(p+512+2*lane);
    }
    template<class F> static D uint2 seven(F& f,const uint8_t* p,int lane){
        return {f.one(p+4*lane),f.half(p+128+2*lane)|(U(f.byte(p+192+lane))<<16)};
    }
    static D U seventh(const uint2& v,int s){
        return s<7?bfe(word(v,s/4),7*(s%4),7):(v.x>>28)|((v.y>>17)&0x70);
    }
    // PRMT selectors, one nibble per column, for formats with few levels.
    D U selector(int s,const char* lut)const{
        if constexpr(T==16||T==17){
            // Two random lookups of 32 lanes wait for each other. Computing
            // the signs is faster where their bits are quick to extract.
            U i,j;
            if constexpr(T==16){
                i=bfe(word(b,s/4),8*(s%4),8);
                j=spread(even(seventh(e,s)));
            }else{
                U x=word(a[0],s/2);
                i=bfe(x,16*(s%2),9);
                j=lookup(lut+2048,s%2?x>>25:bfe(x,9,7));
            }
            return lookup(lut,i)^j;
        }else if constexpr(T==22){
            U i=bfe(word(b,s/4),8*(s%4),8)|(move(high,2*s,8)&0x300);
            return lookup(lut,i)^(move(word(e,s/4),s%4,2)&0x44444444);
        }else if constexpr(T==19)return lookup(lut,bfe(word(b,s/4),8*(s%4),8)|(move(high,3*s,8)&0x700));
        else if constexpr(T==29)return lookup(lut,bfe(word(b,s/4),8*(s%4),8)|(move(high,4*s,8)&0x700));
        else{
            U x=word(a[0],s/2),y=(s%2?x>>2:x)&0x33333333;
            if constexpr(T==11)y|=move(word(b,s/4),s%4,2)&0x44444444;
            return y;
        }
    }
    // Signed columns without any scale. sign is the delta sign of IQ1_S,
    // other formats ignore it.
    D uint2 step(int s,const char* lut,U sign)const{
        uint2 q;
        if constexpr(T==29)sign=high&(8u<<(4*s));
        // 8, 25, 43 and their negatives. Selector bit two is the sign.
        if constexpr(T==16||T==17||T==22)q=expand8(0x002b1908,0x00d5e7f8,selector(s,lut));
        // Eight times the shifted ternary value: -8, 0, 8 plus or minus 1.
        else if constexpr(T==19||T==29)q=expand8(sign?0x0007fff7:0x000901f9,0,selector(s,lut));
        else if constexpr(T==42)q=expand8(0x020100ff,0,selector(s,lut));
        else if constexpr(T==11)q=expand8(0xfffefdfc,0x03020100,selector(s,lut));
        else if constexpr(T==18){
            U x=word(a[0],s/2);
            U m=even(seventh(b,s));
            auto fill=[](U m){return prmt(m*0x10204080,0,0xba98);};
            q.x=negate(lookup(lut,bfe(x,16*(s%2),8)),fill(m&15));
            q.y=negate(lookup(lut,s%2?x>>24:bfe(x,8,8)),fill(m>>4));
        }else if constexpr(T==21){
            U x=word(a[0],s/2);
            U y=((s%2?x>>8:x)&0x00ff00ff)|((high<<(8-s))&0x01000100);
            U m=word(b,s/4);
            // All magnitudes are odd. Negation flips every bit but bit zero.
            q.x=lookup(lut,y&0x1ff)^(prmt(m<<(7-2*(s%4)),0,0xba98)&0xfefefefe);
            q.y=lookup(lut,y>>16)^(prmt(m<<(6-2*(s%4)),0,0xba98)&0xfefefefe);
        }else if constexpr(T==10){
            U x=word(a[0],s/2);
            q.x=(s%2?x>>4:x)&0x03030303;q.y=(s%2?x>>6:x>>2)&0x03030303;
        }else if constexpr(T==23){
            // Each PRMT handles half of the codebook. A set selector bit
            // returns the sign fill, which the biased addition cancels.
            U x=word(a[s/4],s%4),y=x^0x88888888;
            constexpr U n0=0xbfad9881,n1=0xf6eaddcf,p0=0x271a0e02,p1=0x725a4636;
            auto value=[&](U u,U v){return ((prmt(n0,n1,u)^0x80808080)+prmt(p0,p1,v))^0x80808080;};
            q.x=value(x,y);q.y=value(x>>16,y>>16);
        }else if constexpr(T==12||T==13||T==14){
            U x=word(a[s/4],s%4);
            q.x=x&0x0f0f0f0f;q.y=(x>>4)&0x0f0f0f0f;
            if constexpr(T==13){
                U h=word(b,s/4);
                int i=2*(s%4);
                q.x|=move(h,i,4)&0x10101010;q.y|=move(h,i+1,4)&0x10101010;
            }
            if constexpr(T==14){
                U h=word(c,s/2);
                int i=4*(s%2);
                q.x=((q.x|(move(h,i,4)&0x30303030))+0x60606060)^0x80808080;
                q.y=((q.y|(move(h,i+2,4)&0x30303030))+0x60606060)^0x80808080;
            }
        }else{
            const uint4& x=a[s/2];
            q=s%2?make_uint2(x.z,x.w):make_uint2(x.x,x.y);
        }
        return q;
    }
};
// Integer step scales of row r. Formats with 16-column scales load the half
// h of each step that belongs to the lane, except Q6_K, which loads both.
template<int T> struct Header {
    uint4 w;
    D void load(const uint8_t* p,int r,int h){Direct f;load(f,p,r,h);}
    template<class F> D void load(F& f,const uint8_t* p,int r,int h){
        auto two=[&](const uint8_t* q){uint2 z=f.two(q);w.x=z.x;w.y=z.y;};
        if constexpr(T==16)w.x=f.one(p+480+4*r);
        if constexpr(T==18)w.x=f.one(p+736+4*r);
        if constexpr(T==19)w.x=f.one(p+352+4*r);
        if constexpr(T==21)w.x=f.one(p+832+4*r);
        if constexpr(T==17||T==22){two(p+(T==17?512:576)+8*r);w.x>>=4*h;w.y>>=4*h;}
        if constexpr(T==29)w.x=f.one(p+384+8*r+4*h);
        if constexpr(T==42)two(p+512+8*r);
        if constexpr(T==10)two(p+512+16*r+8*h);
        if constexpr(T==11){w.x=f.one(p+768+8*r+4*h);w.y=f.half(p+832+4*r+2*h);}
        if constexpr(T==23)two(p+1024+8*r);
        if constexpr(T==12||T==13)w=f.four(p+(T==12?1024:1280)+16*r);
        if constexpr(T==14)w=f.four(p+1536+16*r);
        if constexpr(T==8)w=f.four(p+2048+16*r);
    }
    D int six(int i)const{
        return i<15?bfe(word(w,i/5),6*(i%5),6):(w.x>>30)|((w.y>>30)<<2)|((w.z>>30)<<4);
    }
    D U delta(int s)const{return T==19?w.x&(8u<<(4*s)):0;}
    D int weight(int s,int h=0)const{
        if constexpr(T==16||T==18||T==21)return (move(w.x,4*s,1)&30)|1;
        else if constexpr(T==19)return (move(w.x,4*s,1)&14)|1;
        else if constexpr(T==17||T==22)return (move(word(w,s/4),8*(s%4),1)&30)|1;
        else if constexpr(T==29)return (move(w.x,3*s,1)&14)|1;
        else if constexpr(T==10)return bfe(word(w,s/4),8*(s%4),4);
        else if constexpr(T==11)
            return int(s<5?bfe(w.x,6*s,6):s<7?bfe(w.y,6*(s-5),6):(w.x>>30)|((w.y>>10)&60))-32;
        else if constexpr(T==23)
            return int(s<7?bfe(word(w,s/5),6*(s%5),6):(w.x>>30)|((w.y>>10)&60))-32;
        else if constexpr(T==12||T==13)return six(s);
        else if constexpr(T==14){int i=2*s+h;return int(word(w,i/4)<<(24-8*(i%4)))>>24;}
        else return 0;
    }
    D int offset(int s)const{
        if constexpr(T==10)return bfe(word(w,s/4),8*(s%4)+4,4);
        else return six(s+8);
    }
    // Four minimums as bytes, for steps 4*i to 4*i+3.
    D U offsets(int i)const{
        if constexpr(T==10)return (word(w,i)>>4)&0x0f0f0f0f;
        else{
            U a=offset(4*i),b=offset(4*i+1),c=offset(4*i+2),d=offset(4*i+3);
            return a|b<<8|c<<16|d<<24;
        }
    }
    D float factor(int s)const{
        if constexpr(T==42)return half_bits(bfe(word(w,s/4),16*((s/2)%2),16));
        else return half_bits(bfe(word(w,s/2),16*(s%2),16));
    }
    // Byte offset in the table of scaled levels.
    D U entry(int s)const{
        if constexpr(T==17||T==22)return move(word(w,s/4),8*(s%4),4)&0xf0;
        else if constexpr(T==29)return move(w.x,3*s,3)&0x38;
        else return 8*(weight(s)+32);
    }
    // Block factors of row n, with the constants that weight() leaves out.
    static D float2 factors(const uint8_t* p,int n){Direct a;return factors(a,p,n);}
    template<class F> static D float2 factors(F& a,const uint8_t* p,int n){
        float2 f={};
        auto both=[&](U z){f.x=half_bits(z&0xffff);f.y=-half_bits(z>>16);};
        if constexpr(T==16)f.x=half_bits(a.half(p+512+2*n))*.125f;
        if constexpr(T==18)f.x=half_bits(a.half(p+768+2*n))*.25f;
        if constexpr(T==19)f.x=half_bits(a.half(p+384+2*n))*.125f;
        if constexpr(T==17)f.x=half_bits(a.half(p+576+2*n))*.125f;
        if constexpr(T==22)f.x=half_bits(a.half(p+640+2*n))*.125f;
        if constexpr(T==21)f.x=half_bits(a.half(p+864+2*n));
        if constexpr(T==29)f.x=half_bits(U(a.byte(p+387+8*n))|(U(a.byte(p+391+8*n))<<8))*.125f;
        if constexpr(T==11)f.x=half_bits(a.half(p+864+2*n));
        if constexpr(T==23)f.x=half_bits(a.half(p+1030+8*n));
        if constexpr(T==14)f.x=half_bits(a.half(p+1664+2*n));
        if constexpr(T==10)both(a.one(p+640+4*n));
        if constexpr(T==12||T==13)both(a.one(p+(T==12?1036:1292)+16*n));
        return f;
    }
};
// IMMA columns of step s for one lane. left is the mask of columns 0-15.
template<int T> D void operands(const Codes<T>& c,const Header<T>& h,int s,const char* lut,U left,
                                uint2 (&q)[planes(T)]){
    const char* levels=lut+grid_bytes(T);
    if constexpr(T==17||T==22){
        U sel=c.selector(s,lut);
        uint4 e=*reinterpret_cast<const uint4*>(levels+h.entry(s));
        q[0]=expand8(e.x,e.y,sel);q[1]=expand8(e.z,e.w,sel);
    }else if constexpr(T==29){
        U sel=c.selector(s,lut);
        uint2 e=*reinterpret_cast<const uint2*>(levels+(h.entry(s)|(move(c.high,4*s,3)&0x40)));
        q[0]=expand8(e.x,0,sel);q[1]=expand8(e.y,0,sel);
    }else if constexpr(T==11){
        uint2 e=*reinterpret_cast<const uint2*>(levels+h.entry(s));
        q[0]=expand8(e.x,e.y,c.selector(s,lut));
    }else{
        q[0]=c.step(s,lut,h.delta(s));
        if constexpr(kind(T)==pair){int w=h.weight(s);q[0].x*=w;q[0].y*=w;}
        if constexpr(kind(T)==halves)q[1]={q[0].x&left,q[0].y&left};
    }
}
D int dot4(U x,U y,int z){
    asm("dp4a.s32.s32 %0,%1,%2,%0;":"+r"(z):"r"(x),"r"(y));
    return z;
}
#undef D
}
