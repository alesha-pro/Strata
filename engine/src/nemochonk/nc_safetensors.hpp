// engine/src/nemochonk/nc_safetensors.hpp - Fast multi-shard safetensors reader reusing Strata safetensors_lite.hpp.
#pragma once

#include "../image/vae/safetensors_lite.hpp"

#include <algorithm>
#include <memory>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

struct TensorLoc {
    int shard_idx = -1;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t abs_offset = 0;  // byte offset from start of shard file
    uint64_t nbytes = 0;
    int col_rank = -1;  // read one quarter of each physical row
};

struct SafetensorsDir {
    std::string dir;
    std::vector<std::string> shard_paths;
    std::vector<int> shard_fds;  // persistent read-only fds for fast thread-safe pread()
    std::unordered_map<std::string, TensorLoc> tensors;

    SafetensorsDir() = default;
    ~SafetensorsDir() { close(); }
    SafetensorsDir(const SafetensorsDir&) = delete;
    SafetensorsDir& operator=(const SafetensorsDir&) = delete;

    void close() {
#if !defined(_WIN32)
        for (int fd : shard_fds) {
            if (fd >= 0) ::close(fd);
        }
#endif
        shard_fds.clear();
        shard_paths.clear();
        tensors.clear();
    }

    bool open(const std::string& model_dir, std::string& err) {
        close();
        dir = model_dir;
        namespace fs = std::filesystem;
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) {
            err = "model path is not a directory: " + dir;
            return false;
        }
        std::vector<std::string> files;
        for (auto& ent : fs::directory_iterator(dir, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            std::string fn = ent.path().filename().string();
            if (fn.size() > 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
                files.push_back(ent.path().string());
            }
        }
        if (files.empty()) {
            err = "no .safetensors files in " + dir;
            return false;
        }
        std::sort(files.begin(), files.end());
        shard_paths = std::move(files);
        shard_fds.assign(shard_paths.size(), -1);
        tensors.reserve(65536);

        for (size_t s = 0; s < shard_paths.size(); ++s) {
            strata::image::StFile st;
            std::string serr = strata::image::st_read_header(shard_paths[s], st);
            if (!serr.empty()) {
                err = "safetensors header error (" + shard_paths[s] + "): " + serr;
                close();
                return false;
            }
#if !defined(_WIN32)
            int fd = ::open(shard_paths[s].c_str(), O_RDONLY);
            if (fd < 0) {
                err = "cannot open shard: " + shard_paths[s];
                close();
                return false;
            }
            shard_fds[s] = fd;
#endif
            for (const auto& kv : st.tensors) {
                TensorLoc loc;
                loc.shard_idx = (int)s;
                loc.dtype = kv.second.dtype;
                loc.shape = kv.second.shape;
                loc.abs_offset = st.data_start + kv.second.begin;
                loc.nbytes = kv.second.end - kv.second.begin;
                tensors.emplace(kv.first, std::move(loc));
            }
        }
        return true;
    }

    const TensorLoc* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    // Apply exactly once, to a private Nano checkpoint index per rank. W1
    // and head slices are contiguous. W2 columns include the scale columns.
    bool select_rank(int rank,bool replicated,std::string& err){
        for(auto& item:tensors){
            auto& name=item.first;
            auto& loc=item.second;
            auto has=[&](const char* s){return name.find(s)!=std::string::npos;};
            int axis=-1;
            // Primitive NVFP4 uses one FP32 multiplier per matrix, shared by all ranks.
            if (has(".experts.") && has(".weight_scale_2")) continue;
            if(name=="output.weight")axis=0;
            if(has(".attention.") && !has(".indexer.")){
                if(has(".wo."))axis=1;
                else if((has(".wk.")||has(".wv.")) && loc.shape.at(0)==256)continue;
                else axis=0;
            }
            if(has(".experts.") || has(".ffn.ffn.") || (!replicated && has(".shared_experts."))){
                if(has(".w1."))axis=0;
                if(has(".w2."))axis=1;
            }
            if(axis<0)continue;
            if(loc.shape.size()<=size_t(axis)||loc.shape[axis]%4||loc.nbytes%4){
                err="invalid rank slice: "+name;return false;
            }
            loc.shape[axis]/=4;
            loc.nbytes/=4;
            if(axis==0)loc.abs_offset+=rank*loc.nbytes;
            else loc.col_rank=rank;
        }
        return true;
    }

    bool read_into(const TensorLoc& loc, void* dst, size_t expected_bytes, std::string& err) const {
        if(loc.col_rank>=0 && loc.nbytes==expected_bytes){
            TensorLoc all=loc;
            all.nbytes*=4;
            all.col_rank=-1;
            std::unique_ptr<uint8_t[]> tmp(new uint8_t[all.nbytes]);
            if(!read_into(all,tmp.get(),all.nbytes,err))return false;
            size_t pitch=loc.nbytes/loc.shape[0];
            for(size_t row=0;row<size_t(loc.shape[0]);row++)
                std::memcpy(static_cast<uint8_t*>(dst)+row*pitch,tmp.get()+(4*row+loc.col_rank)*pitch,pitch);
            return true;
        }
        if (loc.nbytes != expected_bytes) {
            err = "size mismatch: got " + std::to_string(loc.nbytes) + " expected " + std::to_string(expected_bytes);
            return false;
        }
#if !defined(_WIN32)
        int fd = shard_fds[(size_t)loc.shard_idx];
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t rem = expected_bytes;
        uint64_t off = loc.abs_offset;
        while (rem > 0) {
            ssize_t r = ::pread(fd, p, rem, (off_t)off);
            if (r <= 0) {
                err = "pread failed in " + shard_paths[(size_t)loc.shard_idx];
                return false;
            }
            p += r;
            off += (uint64_t)r;
            rem -= (size_t)r;
        }
        return true;
#else
        FILE* f = std::fopen(shard_paths[(size_t)loc.shard_idx].c_str(), "rb");
        if (!f) { err = "fopen failed"; return false; }
        if (_fseeki64(f, (long long)loc.abs_offset, SEEK_SET) != 0) { std::fclose(f); err = "seek failed"; return false; }
        size_t got = std::fread(dst, 1, expected_bytes, f);
        std::fclose(f);
        if (got != expected_bytes) { err = "short fread"; return false; }
        return true;
#endif
    }

    bool read_named_raw(const std::string& name, void* dst, size_t expected_bytes, std::string& err) const {
        const TensorLoc* loc = find(name);
        if (!loc) {
            err = "missing tensor: " + name;
            return false;
        }
        if (!read_into(*loc, dst, expected_bytes, err)) {
            err = name + ": " + err;
            return false;
        }
        return true;
    }

    // Nano's Primitive repack stores a repeated pair of E4M3 scales per 32 values.
    // Convert at load time only. Generic NVFP4 and rounding are not supported here.
    static bool unpack_nano_scales(const uint8_t* pairs, float gain, uint8_t* out, size_t count) {
        uint32_t bits;
        static_assert(sizeof(bits) == sizeof(gain));
        std::memcpy(&bits, &gain, sizeof(bits));
        const int bias = int(bits >> 23);
        if ((bits & 0x7fffff) || bias < 1 || bias > 254) return false;
        for (size_t i = 0; i < count; ++i) {
            const int code = pairs[2*i];
            if (code != pairs[2*i+1]) return false;
            // The Strata Nano paths interpret byte zero as a scale of zero.
            if (!code) { out[i] = 0; continue; }
            int shift;
            if (code == 1 || code == 2 || code == 4)
                shift = code == 1 ? -9 : (code == 2 ? -8 : -7);
            else if (code <= 120 && (code & 7) == 0)
                shift = (code >> 3) - 7;
            else return false;
            const int value = bias + shift;
            if (value < 1 || value > 254) return false;
            out[i] = static_cast<uint8_t>(value);
        }
        return true;
    }

    bool read_expert_scale(const std::string& name, void* dst, size_t bytes, std::string& err) const {
        const auto* scales = find(name);
        const auto* gain = find(name + "_2");
        if (!gain && (!scales || scales->dtype != "F8_E4M3"))
            return read_named_raw(name, dst, bytes, err);
        const auto* w = find(name.substr(0, name.size() - 6));  // drop "_scale"
        if (!gain || !scales || !w || !bytes || bytes > SIZE_MAX / 16 ||
            gain->dtype != "F32" || gain->nbytes != 4 || gain->shape != std::vector<int64_t>{1} ||
            scales->dtype != "F8_E4M3" || scales->nbytes != bytes*2 || scales->shape.size() != 2 ||
            w->dtype != "U8" || w->nbytes != bytes*16 || w->shape.size() != 2 ||
            w->shape[0] <= 0 || w->shape[1] <= 0 || (w->shape[1] % 16) ||
            w->shape[0] != scales->shape[0] || w->shape[1] / 8 != scales->shape[1] ||
            uint64_t(w->shape[0]) > bytes || bytes % w->shape[0] ||
            bytes / w->shape[0] != uint64_t(w->shape[1] / 16)) {
            err = "invalid Nano NVFP4 scale layout: " + name;
            return false;
        }
        float factor;
        std::vector<uint8_t> pairs(2*bytes);
        if (!read_into(*gain, &factor, sizeof(factor), err) ||
            !read_into(*scales, pairs.data(), pairs.size(), err)) return false;
        if (!unpack_nano_scales(pairs.data(), factor, static_cast<uint8_t*>(dst), bytes)) {
            err = "non-representable Nano NVFP4 scale: " + name;
            return false;
        }
        return true;
    }

    bool read_as_f32(const std::string& name, std::vector<float>& out, size_t expected_elems, std::string& err) const {
        const TensorLoc* loc = find(name);
        if (!loc) { err = "missing tensor: " + name; return false; }
        out.resize(expected_elems);
        if (loc->dtype == "F32") {
            return read_into(*loc, out.data(), expected_elems * sizeof(float), err);
        } else if (loc->dtype == "BF16") {
            std::vector<uint16_t> raw(expected_elems);
            if (!read_into(*loc, raw.data(), expected_elems * sizeof(uint16_t), err)) return false;
            for (size_t i = 0; i < expected_elems; ++i) {
                uint32_t u = (uint32_t)raw[i] << 16;
                std::memcpy(&out[i], &u, sizeof(float));
            }
            return true;
        } else {
            err = name + ": unsupported dtype for f32 load: " + loc->dtype;
            return false;
        }
    }

    bool read_bf16(const std::string& name, void* dst, size_t expected_elems, std::string& err) const {
        const TensorLoc* loc = find(name);
        if (!loc) { err = "missing tensor: " + name; return false; }
        if (loc->dtype == "BF16") {
            return read_into(*loc, dst, expected_elems * 2, err);
        }
        if (loc->dtype == "F32") {
            std::vector<float> f32(expected_elems);
            if (!read_into(*loc, f32.data(), expected_elems * 4, err)) return false;
            auto* out = static_cast<uint16_t*>(dst);
            for (size_t i = 0; i < expected_elems; ++i) {
                uint32_t u;
                std::memcpy(&u, &f32[i], 4);
                uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
                out[i] = static_cast<uint16_t>((u + round_bias) >> 16);
            }
            return true;
        }
        err = name + ": expected BF16/F32, got " + loc->dtype;
        return false;
    }
};

}  // namespace strata::nemochonk
