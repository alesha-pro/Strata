// SPDX-License-Identifier: MIT
// Diagnostic build only. Include in DflyDrafter::propose in place of the
// single m.run call. Requires SM86, schema 2, fast head, no graph or audit.
// Run each autoregressive correction chain independently against the same
// committed cache. Each run overwrites only the uncommitted drafter KV tail.
const char* path = std::getenv("DFLY_CAPTURE");
if (!path || !m.v21 || !m.head.q || m.head.shadow || std::getenv("STRATA_HY4_FLASH_DFLY_PROPOSAL_GRAPH"))
    throw std::runtime_error("invalid DFly diagnostic configuration");
static FILE* trace = std::fopen(path, "wb");
if (!trace) throw std::runtime_error("cannot open DFLY_CAPTURE");
auto save = [&](const void* data, size_t bytes) {
    if (std::fwrite(data, 1, bytes, trace) != bytes) throw std::runtime_error("short trace write");
};
auto download = [&](float* data, const void* device, size_t count) {
    if (cudaMemcpy(data, device, count * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        throw std::runtime_error("trace copy failed");
};
const int hdr[] = {a, ctx.source_pos, anchor, k, m.n_embd};
save(hdr, sizeof hdr);
std::vector<float> buf(k * m.vocab);
download(buf.data(), ctx.hidden, m.n_embd);
save(buf.data(), m.n_embd * sizeof(float));
DflyResult r = DflyResult::ok;
for (int arm = 0; arm < 2; ++arm) {
    auto* screen = m.head.q;
    if (!arm) m.head.q = nullptr;
    try {
        r = m.run(anchor, a, ctx, k, draft, confidence, err);
    } catch (...) {
        m.head.q = screen;
        throw;
    }
    m.head.q = screen;
    if (r != DflyResult::ok) return r;
    download(buf.data(), m.logits, buf.size());
    for (int col = 0; col < k; ++col) {
        auto* row = buf.data() + col * m.vocab;
        save(&confidence[col], sizeof(float));
        int top[] = {-1,-1,-1};
        float best[] = {-FLT_MAX,-FLT_MAX,-FLT_MAX};
        for (int id = 0; id < m.vocab; ++id) {
            float x = row[id];
            if (x <= best[2]) continue;
            int z = 2;
            while (z && x > best[z-1]) {
                best[z] = best[z-1];
                top[z] = top[z-1];
                --z;
            }
            best[z] = x;
            top[z] = id;
        }
        for (int z = 0; z < 3; ++z) {
            int id = top[z];
            if (id < 0) throw std::runtime_error("not enough candidates");
            if ((!z && id != draft[col]) || !std::isfinite(row[id]) || row[id] == -FLT_MAX)
                throw std::runtime_error("invalid top-3 or device argmax mismatch");
            save(&id, sizeof id);
            save(row + id, sizeof(float));
        }
    }
}
