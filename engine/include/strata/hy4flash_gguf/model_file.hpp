#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include <cstring>
#include <cstdlib>
#include <limits>
#include <map>

namespace strata::hy4_flash {

// Stable mapped tensor bytes across GGUF shards. Virtual offsets retain the
// single-file callers' offset arithmetic; they are never passed to file I/O.
// GgufModel owns the mappings and validates shard membership and duplicate names.
inline std::vector<std::string> hy4_shards(const std::string& path) {
    // Maya publishes a shared second shard in Engram/ with a different
    // filename. Keep the same split counters and tensor membership checks.
    const char* second = std::getenv("STRATA_HY41_ENGRAM_SHARD");
    if (second && *second) return {path, second};
    return gguf_split_paths(path);
}

class ModelFile {
public:
    explicit ModelFile(const std::string& path) : model_(hy4_shards(path)) {
        uint64_t base = 0;
        for (std::size_t i = 0; i < model_.size(); ++i) {
            const auto& file = model_.shard(i);
            if (file.file_size() > std::numeric_limits<uint64_t>::max() - base)
                throw std::runtime_error("hy4-flash GGUF shard offsets overflow");
            segments_.push_back({base + file.data_start(), base + file.file_size(), i});
            for (const auto& tensor : file.tensors()) {
                if (!model_.in_bounds(tensor, i))
                    throw std::runtime_error("hy4-flash GGUF unsupported or truncated tensor: " + tensor.name);
                auto view = tensor;
                view.offset += base + file.data_start() - data_start();
                const std::string name=view.name;
                tensors_.emplace(name, std::move(view));
            }
            base += file.file_size();
        }
    }

    const TensorInfo* info(const std::string& name) const {
        const auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    uint64_t data_start() const { return model_.meta().data_start(); }

    // The Engram table stays mapped. Trunk expert planes are counted separately
    // by the peer planner. Reserve the draft block and other non-routed weights
    // on device 0 and the output-projection shards on their additional ranks.
    size_t peer_weights(int trunk, int rank, int ranks) const {
        size_t total = 0;
        const std::string draft = "blk." + std::to_string(trunk) + ".";
        for (const auto& entry : tensors_) {
            const auto& name = entry.first;
            if (name == "per_layer_token_embd.weight") continue;
            if (name.find("_exps.weight") != std::string::npos && name.compare(0,draft.size(),draft) != 0)
                continue;
            if (rank && name.find(".attn_output.weight") == std::string::npos &&
                        name.find(".ffn_down_shexp.weight") == std::string::npos) continue;
            size_t bytes = tensor_payload_bytes(entry.second);
            if (bytes > std::numeric_limits<size_t>::max() - total)
                throw std::overflow_error("EP dense reservation overflow");
            total += bytes;
        }
        return rank ? total / ranks : total;
    }

    const void* at(uint64_t offset, std::size_t bytes) const {
        const auto* segment = locate(offset, bytes);
        if (!segment) return nullptr;
        TensorInfo slice;
        slice.offset = offset - segment->begin;
        return model_.shard(segment->shard).tensor_data(slice);
    }
    bool read_at(uint64_t offset, void* dst, std::size_t bytes) const {
        const void* src = at(offset, bytes);
        if (!src) return false;
        std::memcpy(dst, src, bytes);
        return true;
    }
    bool pread_at(uint64_t offset, void* dst, std::size_t bytes) const {
        const auto* segment = locate(offset, bytes);
        if (!segment) return false;
        const auto& file = model_.shard(segment->shard);
        return file.pread_at(file.data_start() + (offset - segment->begin), dst, bytes);
    }
    // Translate a virtual offset when a shared reader needs a physical file.
    bool physical(uint64_t offset, std::size_t bytes, std::string& path, uint64_t& file_offset) const {
        const auto* segment = locate(offset, bytes);
        if (!segment) return false;
        const auto& file = model_.shard(segment->shard);
        path = file.path();
        file_offset = file.data_start() + offset - segment->begin;
        return true;
    }

private:
    struct Segment { uint64_t begin, end; std::size_t shard; };
    const Segment* locate(uint64_t offset, std::size_t bytes) const {
        for (const auto& segment : segments_)
            if (offset >= segment.begin && offset <= segment.end && bytes <= segment.end - offset)
                return &segment;
        return nullptr;
    }
    GgufModel model_;
    std::vector<Segment> segments_;
    std::map<std::string, TensorInfo> tensors_;
};

} // namespace strata::hy4_flash
