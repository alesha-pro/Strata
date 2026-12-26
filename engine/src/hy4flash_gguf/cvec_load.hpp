#pragma once
#include "strata/artifact/gguf_reader.hpp"
#include "strata/hy4flash_gguf/cvec.hpp"
#include <array>
#include <charconv>
#include <cstdlib>

namespace strata::hy4_flash {
struct CvecFile {
    static constexpr int layers = 42, width = 3072;
    std::array<std::vector<float>, layers> rows;
    float scale = 1;

    static int layer(const std::string& s) {
        int n = -1;
        const char* end = s.data() + s.size();
        auto result = std::from_chars(s.data(), end, n);
        if (result.ec != std::errc{} || result.ptr != end || n < 0 || n >= layers)
            throw std::invalid_argument("cvec: layer must be 0..41");
        return n;
    }

    // Twice-modified Gram-Schmidt in double precision, once per file.
    static void normalize(std::vector<float>& dst) {
        std::vector<double> x(dst.begin(), dst.end());
        for (size_t i = 0; i < x.size(); i += width) {
            double original = 0;
            for (int j = 0; j < width; ++j) original += x[i+j] * x[i+j];
            for (int pass = 0; pass < 2; ++pass)
                for (size_t k = 0; k < i; k += width) {
                    double dot = 0;
                    for (int j = 0; j < width; ++j) dot += x[i+j] * x[k+j];
                    for (int j = 0; j < width; ++j) x[i+j] -= dot * x[k+j];
                }
            double norm = 0;
            for (int j = 0; j < width; ++j) norm += x[i+j] * x[i+j];
            if (!std::isfinite(norm) || !(norm > original * 1e-12))
                throw std::invalid_argument("cvec: nonfinite, zero or dependent basis");
            norm = std::sqrt(norm);
            for (int j = 0; j < width; ++j) dst[i+j] = float(x[i+j] /= norm);
        }
    }

    CvecFile(const char* path, const char* gain, const char* range) {
        if (!path || !*path) {
            if (gain || range) throw std::invalid_argument("cvec: specify a vector file");
            return;
        }
        if (gain) {
            char* end = nullptr;
            scale = std::strtof(gain, &end);
            if (end == gain || *end || !std::isfinite(scale))
                throw std::invalid_argument("cvec: expected a finite scale");
        }
        GgufFile f(path);
        auto* arch = f.get("general.architecture");
        if (f.version() != 3 || !arch || arch->s != "controlvector")
            throw std::invalid_argument("cvec: expected a GGUF v3 controlvector");
        auto* defaults = f.get("controlvector.layers");
        std::string span = range ? range : (defaults ? defaults->s : "1:41");
        auto sep = span.find(':');
        if (sep == std::string::npos) throw std::invalid_argument("cvec: expected first:last");
        const int lo = layer(span.substr(0, sep)), hi = layer(span.substr(sep+1));
        for (const auto& t : f.tensors()) {
            if (t.name.compare(0, 10, "direction.") != 0) throw std::invalid_argument("cvec: unexpected tensor");
            auto& row = rows[layer(t.name.substr(10))];
            if (!row.empty() || t.type != 0 || t.shape.empty() || t.shape.size() > 2 ||
                t.shape[0] != width || (t.shape.size() == 2 && (!t.shape[1] || t.shape[1] > width)))
                throw std::invalid_argument("cvec: expected unique F32 rows of width 3072");
            const uint64_t bytes = t.elements() * sizeof(float);
            if (f.data_start() > f.file_size() || t.offset > f.file_size() - f.data_start() ||
                bytes > f.file_size() - f.data_start() - t.offset)
                throw std::invalid_argument("cvec: truncated tensor");
            row.resize(t.elements());
            std::memcpy(row.data(), f.tensor_data(t), bytes);
            normalize(row);
        }
        // PeasantSmith stores one global direction. fit_layer is provenance,
        // not the layer range. A normal sparse GGUF remains sparse.
        if (f.get("maya.ablate.fit_layer")) {
            if (f.tensors().size() != 1 || rows[1].size() != width)
                throw std::invalid_argument("cvec: invalid Maya direction");
            for (auto& row : rows) row = rows[1];
        }
        bool found = false;
        for (int i = 0; i < layers; ++i) {
            if (i < lo || i > hi) rows[i].clear();
            if (!rows[i].empty()) found = true;
        }
        if (!found) throw std::invalid_argument("cvec: no directions in selected layers");
    }
};
}  // namespace strata::hy4_flash
