#include "gguf_tile.hpp"
#include <cstring>
#include <stdexcept>

namespace glimmer::gguf {
namespace {
unsigned u16(const uint8_t* p){return p[0]|(p[1]<<8);}
unsigned u32(const uint8_t* p){return u16(p)|(u16(p+2)<<16);}
struct Tile {
    uint8_t* p;
    // Little-endian bit fields at a byte offset. Fields never overlap.
    void bits(int offset,int bit,unsigned value){
        for(int i=bit/8;value<<(bit%8);i++){
            unsigned x=value<<(bit%8);
            p[offset+i]|=x&255;
            value=x>>8;
            bit=0;
        }
    }
    // Four columns share a word, one per byte, for SIMD masks.
    void plane(int offset,int width,int lane,int s,int j,unsigned value){
        int group=2*s+j/4,per=8/width;
        bits(offset+lane*8*width+4*(group/per),8*(j%4)+width*(group%per),value);
    }
    // Eight columns share a word, one per nibble, for PRMT selectors.
    void nibble(int offset,int width,int lane,int s,int j,unsigned value){
        int per=4/width;
        bits(offset+lane*8*width+4*(s/per),4*j+width*(s%per),value);
    }
    // Sixteen six-bit fields in three words. The last one uses the gaps.
    void six(int offset,int i,unsigned value){
        if(i<15)bits(offset+4*(i/5),6*(i%5),value);
        else for(int k=0;k<3;k++)bits(offset+4*k,30,(value>>(2*k))&3);
    }
};
void block(int type,int r,const uint8_t* x,Tile z){
    auto row=[&](int offset,int stride,const uint8_t* src,int bytes){
        std::memcpy(z.p+offset+r*stride,src,bytes);
    };
    // Eight 7-bit fields per lane in planes of 4, 2 and 1 bytes. Fields 0-3
    // fill the word, 4-6 the rest, and the last one uses the 4+3 spare bits.
    auto seven=[&](int offset,int lane,int s,unsigned value){
        auto low=[&](int bit,unsigned v){
            for(int k=0;v>>k;k++)if((v>>k)&1){
                int at=bit+k;
                if(at<32)z.bits(offset+4*lane,at,1);
                else if(at<48)z.bits(offset+128+2*lane,at-32,1);
                else z.bits(offset+192+lane,at-48,1);
            }
        };
        if(s<4)low(7*s,value);
        else if(s<7)low(32+7*(s-4),value);
        else{low(28,value&15);low(53,value>>4);}
    };
    for(int s=0;s<8;s++)for(int t=0;t<4;t++){
        int lane=4*r+t,i=4*s+t;
        auto each=[&](auto f){for(int j=0;j<8;j++)f(j);};
        switch(type){
        case 18:{
            auto q=x+2;
            unsigned a=u32(q+64+4*s);
            for(int j=0;j<2;j++)z.bits(lane*16,16*s+8*j,q[2*i+j]);
            seven(512,lane,s,(a>>(7*t))&127);
            if(!t)z.bits(736+4*r,4*s,a>>28);
            break;
        }
        case 16:{
            auto q=x+2+8*s;
            unsigned a=u32(q+4);
            z.bits(lane*8,8*s,q[t]);
            seven(256,lane,s,(a>>(7*t))&127);
            if(!t)z.bits(480+4*r,4*s,a>>28);
            break;
        }
        case 17:z.bits(lane*16,16*s,u16(x+2+2*i));break;
        case 22:
            z.bits(lane*8,8*s,x[2+i]);
            each([&](int j){z.nibble(256,1,lane,s,j,(x[34+i]>>j)&1);});
            z.bits(512+lane*2,2*s,(x[66+s]>>(2*t))&3);
            break;
        case 21:
            // Two nine-bit indices sit 16 bits apart after one mask and merge.
            for(int j=0;j<2;j++){
                z.bits(lane*16+4*(s/2),8*(s%2)+16*j,x[2+2*i+j]);
                z.bits(768+lane*2,s+8*j,(x[66+s]>>(2*t+j))&1);
            }
            each([&](int j){z.plane(512,1,lane,s,j,(x[74+i]>>j)&1);});
            break;
        case 19:{
            unsigned h=u16(x+34+2*s);
            z.bits(lane*8,8*s,x[2+i]);
            // Bits 0-15 and 16-23 of each lane are separate planes.
            unsigned v=(h>>(3*t))&7;
            for(int j=0;j<3;j++){
                int k=3*s+j;
                if(k<16)z.bits(256+lane*2,k,(v>>j)&1);
                else z.bits(320+lane,k-16,(v>>j)&1);
            }
            if(!t)z.bits(352+4*r,4*s,h>>12);
            break;
        }
        case 29:
            z.bits(lane*8,8*s,x[i]);
            z.bits(256+lane*4,4*s,(x[32+i/2]>>(4*(i%2)))&15);
            if(t%2==0)z.bits(384+8*r+2*t,3*s,(u16(x+48+2*(i/8))>>(3*((i/2)%4)))&7);
            break;
        case 42:{
            auto q=x+18*(i/8)+2;
            each([&](int j){z.nibble(0,2,lane,s,j,(u16(q+2*(i%8))>>(2*j))&3);});
            if(i%8==0)row(512+2*(i/8),8,q-2,2);
            break;
        }
        case 10:
            each([&](int j){z.plane(0,2,lane,s,j,(x[16+32*(s/4)+8*t+j]>>(2*(s%4)))&3);});
            break;
        case 11:
            each([&](int j){
                z.nibble(0,2,lane,s,j,(x[32+32*(s/4)+8*t+j]>>(2*(s%4)))&3);
                z.nibble(512,1,lane,s,j,(x[8*t+j]>>s)&1);
            });
            break;
        case 23:
            // PRMT selectors: four consecutive nibbles in each half word.
            each([&](int j){z.bits(lane*32+4*s,4*j,(x[8+16*s+8*(t%2)+j]>>(4*(t/2)))&15);});
            break;
        case 12:case 13:
            each([&](int j){
                int base=type==12?16:48;
                z.plane(0,4,lane,s,j,(x[base+32*(s/2)+8*t+j]>>(4*(s%2)))&15);
                if(type==13)z.plane(1024,1,lane,s,j,(x[16+8*t+j]>>s)&1);
            });
            break;
        case 14:
            each([&](int j){
                z.plane(0,4,lane,s,j,(x[64*(s/4)+32*(s%2)+8*t+j]>>(4*((s/2)%2)))&15);
                z.plane(1024,2,lane,s,j,(x[128+32*(s/4)+8*t+j]>>(2*(s%4)))&3);
            });
            break;
        case 8:std::memcpy(z.p+lane*64+8*s,x+34*s+2+8*t,8);break;
        default:throw std::invalid_argument("GGUF tile type");
        }
    }
    auto k_scale=[&](const uint8_t* q,int s,bool min){
        if(s<4)return q[s+4*min]&63;
        return min?(q[s+4]>>4)|((q[s]>>6)<<4):(q[s+4]&15)|((q[s-4]>>6)<<4);
    };
    switch(type){
        case 18:row(768,2,x,2);break;
        case 16:row(512,2,x,2);break;
        case 17:row(512,8,x+66,8);row(576,2,x,2);break;
        case 22:row(576,8,x+74,8);row(640,2,x,2);break;
        case 21:row(832,4,x+106,4);row(864,2,x,2);break;
        case 19:row(384,2,x,2);break;
        case 29:{
            // The FP16 scale is spread over the high nibbles of four words.
            unsigned d=0;
            for(int i=0;i<4;i++)d|=(u16(x+48+2*i)>>12)<<(4*i);
            z.bits(384+8*r,24,d&255);
            z.bits(388+8*r,24,d>>8);
            break;
        }
        case 10:
            // Scales of columns 0-15 and 16-31 of each step are separate words.
            for(int i=0;i<16;i++)z.p[512+16*r+8*(i%2)+i/2]=x[i];
            row(640,4,x+80,4);
            break;
        case 11:
            for(int i=0;i<16;i++){
                auto q=x+96;
                unsigned v=(q[i%8]>>(4*(i/8)))&15;
                v|=((q[8+i%4]>>(2*(i/4)))&3)<<4;
                int s=i/2,word=768+8*r+4*(i%2),rest=832+4*r+2*(i%2);
                if(s<5)z.bits(word,6*s,v);
                else if(s<7)z.bits(rest,6*(s-5),v);
                else{z.bits(word,30,v&3);z.bits(rest,12,v>>2);}
            }
            row(864,2,x+108,2);
            break;
        case 23:
            for(int s=0;s<8;s++){
                unsigned v=((x[4+s/2]>>(4*(s%2)))&15)|(((u16(x+2)>>(2*s))&3)<<4);
                if(s<7)z.bits(1024+8*r+4*(s/5),6*(s%5),v);
                else{z.bits(1024+8*r,30,v&3);z.bits(1028+8*r,12,v>>2);}
            }
            row(1030,8,x,2);
            break;
        case 12:case 13:{
            int base=type==12?1024:1280;
            for(int s=0;s<8;s++){
                z.six(base+16*r,s,k_scale(x+4,s,false));
                z.six(base+16*r,s+8,k_scale(x+4,s,true));
            }
            row(base+12,16,x,4);
            break;
        }
        case 14:row(1536,16,x+192,16);row(1664,2,x+208,2);break;
        case 8:for(int s=0;s<8;s++)row(2048+2*s,16,x+34*s,2);break;
    }
}
}
void pack_tiles(int type,const uint8_t* src,size_t pitch,int rows,int blocks,
                const int* order,uint8_t* dst){
    size_t bytes=tile_bytes(type);
    if(!bytes||rows%16)throw std::invalid_argument("GGUF tile geometry");
    #pragma omp parallel for schedule(static)
    for(int n=0;n<rows/8;n++)for(int b=0;b<blocks;b++){
        Tile z{dst+(size_t(n/2)*blocks*2+2*b+n%2)*bytes};
        std::memset(z.p,0,bytes);
        for(int r=0;r<8;r++){
            size_t row=order?order[8*n+r]:8*n+r;
            block(type,r,src+row*pitch+b*bytes/8,z);
        }
    }
}
}
