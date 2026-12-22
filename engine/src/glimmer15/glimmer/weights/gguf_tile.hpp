#pragma once
// GPU order for GGML blocks. A tile covers eight rows and one 256-column
// superblock. It contains exactly the bits of the eight source blocks.
//
// Lane 4*r+t owns columns 32*s+8*t+[0..7] of row r for steps s=0..7. Code
// planes come first, one naturally aligned record per lane, followed by
// row scales and the FP16 superblock factors.
#include <cstddef>
#include <cstdint>

namespace glimmer::gguf {
constexpr int tile_bytes(int type){
    switch(type){
        case 8:return 2176;
        case 10:return 672;
        case 11:return 880;
        case 12:return 1152;
        case 13:return 1408;
        case 14:return 1680;
        case 16:return 528;
        case 17:return 592;
        case 18:return 784;
        case 19:return 400;
        case 21:return 880;
        case 22:return 656;
        case 23:return 1088;
        case 29:return 448;
        case 42:return 576;
        default:return 0;
    }
}
// Rows are contiguous with a pitch in bytes. rows is a multiple of sixteen.
// Tiles of two row groups alternate along the columns.
void pack_tiles(int type,const uint8_t* src,size_t pitch,int rows,int blocks,
                const int* order,uint8_t* dst);
}
