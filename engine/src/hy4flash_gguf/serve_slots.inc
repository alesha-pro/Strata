// SLOT <request_id> GEN ... . A single thread owns the model. At each token
// boundary new requests may fill vacated slots and finished rows disappear.
struct DecodeSlot {
    std::unique_ptr<KvCache> owned;
    KvCache* kv = nullptr;
    std::unique_ptr<IndexerCache> index;
    std::vector<int32_t> ids;
    std::string id;
    SamplerConfig config;
    int draft_max = 0;
    DflyWindow draft_window = DflyWindow::fixed;
    std::unique_ptr<Sampler> sampler;
    std::chrono::steady_clock::time_point start;
    int prompt = 0, count = 0, limit = 0;
    double prompt_ms = 0;
    bool ignore_eos = false;
    bool native = false, admitting = false;
    long accepted = 0, offered = 0;

    void admission(const char* reason, bool more) {
        // The terminal reads the first token on its control pipe. Only the
        // following tokens go to the slot queue, after DONE and BADM.
        std::printf("DONE %d %d %.1f 0 %s 0 0 0\nBADM %s %d\n",
                    count, prompt, prompt_ms, reason, id.c_str(), int(more));
        std::fflush(stdout);
        admitting = false;
    }

    void finish(const char* reason) {
        if (profile::active) profile::flush();
        if (admitting) admission(reason, false);
        else if (native)
            std::printf("BDONE %s %d %s %.1f drafts=%ld:%ld\n", id.c_str(), count, reason,
                        ms_since(start) - prompt_ms, offered, accepted);
        else
            std::printf("SLOT %s DONE %d %d %.1f %.1f %s %ld %ld 0\n", id.c_str(), count, prompt,
                        prompt_ms, ms_since(start) - prompt_ms, reason, accepted, offered);
        std::fflush(stdout);
        id.clear();
    }

    void emit(int token) {
        if (!count++) prompt_ms = ms_since(start);
        ids.push_back(token);
        if (admitting) std::printf("T %d\n", token);
        else if (native) std::printf("BT %s %d\n", id.c_str(), token);
        else std::printf("SLOT %s T %d\n", id.c_str(), token);
        std::fflush(stdout);
    }

    void sample(const ServeState& s, const float* row) {
        const auto token = sampler->pick(row, s.vocab, ids);
        if (token < 0) { finish("nonfinite"); return; }
        emit(int(token));
        if (!ignore_eos && std::find(s.stop_tokens.begin(), s.stop_tokens.end(), token) != s.stop_tokens.end())
            finish("stop");
        else if (count == limit) finish("length");
    }
};

// The regular prompt path owns a unique indexer in dense work. Keep it there
// only for the duration of one pass. Other slots retain their independent pools.
struct IndexBinding {
    DenseResidency& dense;
    DecodeSlot& slot;
    IndexBinding(DenseResidency& d, DecodeSlot& a) : dense(d), slot(a) {
        forward_exchange_indexer(dense, slot.index);
    }
    ~IndexBinding() { forward_exchange_indexer(dense, slot.index); }
};

// Older peer teams dispatch M > 8 as a prompt, changing reduction order.
// RaggedPass keeps the expert packets within their decode capacity.
template<class T, class = void> struct HasRaggedPass : std::false_type {};
template<class T> struct HasRaggedPass<T, std::void_t<typename T::RaggedPass>> : std::true_type {};

// The forward stream is a blocking CUDA stream. Legacy-stream events
// bracket the complete pass, including waits for peer and host dispatch.
// No extra fences in ordinary operation.
struct SlotTimer {
    cudaEvent_t begin = nullptr, end = nullptr;
    // Keep independent timings for a single pass and a split batch
    // using the same row width, e.g. B=16 and B=32 with M=16.
    struct Stats {
        size_t passes = 0;
        double ms = 0;
    };
    Stats groups[33][17]{};

    static void check(cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    }
    void enable() {
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
    }
    void start() {
        if (begin) check(cudaEventRecord(begin, cudaStreamLegacy));
    }
    void finish(size_t batch, size_t width) {
        if (!end) return;
        check(cudaEventRecord(end, cudaStreamLegacy));
        check(cudaEventSynchronize(end));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, begin, end));
        auto& stats = groups[batch][width];
        ++stats.passes;
        stats.ms += ms;
    }
    ~SlotTimer() {
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
    }
};

// Return true to process the pending ordinary GEN after all slots drain.
bool serve_slots(const ServeState& s, Lines& in, int capacity, std::string& first_line) {
    const bool native = first_line.rfind("BGEN ", 0) == 0;
    std::vector<std::unique_ptr<DecodeSlot>> pool;
    std::vector<DecodeSlot*> active;
    auto& dense = *s.fo->dense;
    std::string err;
    const std::vector<int32_t> no_stops;
    const int chunk = prefill_chunk_max();
    auto admit = [&](const std::string& line) {
        const auto split = line.find(' ', 5);
        std::string key = line.substr(0, 5) == (native ? "BGEN " : "SLOT ") && split != std::string::npos
                        ? line.substr(5, split - 5) : "";
        if (key.empty() || key.size() > 20 || key.find_first_not_of("0123456789") != std::string::npos)
            key.clear();
        auto reject = [&](const char* reason) {
            if (native) std::printf("ERR BGEN: %s\n", reason);
            else if (key.empty()) std::printf("ERR expected SLOT <number> GEN ...\n");
            else std::printf("SLOT %s ERR %s\n", key.c_str(), reason);
            std::fflush(stdout);
        };
        if (native && (key.empty() || key.size() > 2 || (key.size() > 1 && key[0] == '0') ||
                       std::atoi(key.c_str()) >= capacity)) return reject("invalid slot");
        if (key.empty() || (!native && line.compare(split + 1, 4, "GEN ") != 0)) return reject("expected GEN");
        if (int(active.size()) >= capacity) return reject("all slots busy");
        DecodeSlot* slot = nullptr;
        for (const auto& item : pool) {
            if (item->id == key) return reject("duplicate slot");
            if (!slot && item->id.empty()) slot = item.get();
        }
        SamplerConfig sc = s.sampler;
        int limit = 0, k = s.dfly_k_max;
        DflyWindow window = s.dfly_window;
        bool keep = false, reuse = false, ignore = false;
        std::vector<int32_t> ids;
        const auto command = (native ? "GEN " : "") + line.substr(split + 1);
        if (!parse_gen(command, limit, sc, keep, reuse, ignore, ids, k, window, err))
            return reject(err.c_str());
        if (k > s.dfly_k_max || (!s.dfly && window != s.dfly_window))
            return reject("requested DFly window exceeds the configured drafter");
        if (ids.size() + size_t(limit) > size_t(s.max_context) ||
            std::any_of(ids.begin(), ids.end(), [&](int t){ return t < 0 || t >= s.vocab; }))
            return reject("token or context out of range");
        if (!slot) {
            auto fresh = std::make_unique<DecodeSlot>();
            if (pool.empty()) {
                fresh->kv = s.cache;
                forward_exchange_indexer(dense, fresh->index);
            } else {
                fresh->owned = std::make_unique<KvCache>();
                fresh->kv = fresh->owned.get();
                if (!kv_cache_init(*fresh->kv, *s.g, s.cache->max_tokens, chunk, err)) return reject(err.c_str());
            }
            slot = fresh.get();
            pool.push_back(std::move(fresh));
        }
        auto& a = *slot;
        a.id = key;
        a.native = a.admitting = native;
        a.kv->len = 0;
        a.count = a.accepted = a.offered = 0;
        a.limit = limit;
        a.ignore_eos = ignore;
        a.start = std::chrono::steady_clock::now();
        if (ignore) sc.excluded_token = s.g->eos_token_id;
        a.config = sc;
        a.draft_max = k;
        a.draft_window = window;
        a.sampler = std::make_unique<Sampler>(sc);
        a.ids = std::move(ids);
        a.prompt = int(a.ids.size());
        IndexBinding bind(dense, a);
        auto opt = *s.fo;
        opt.isolated_slot = true;
        opt.cache = a.kv;
        opt.history = &a.ids;
        opt.logits_last_only = true;
        std::vector<float> logits;
        // A canonical EP tail must have the same tile boundaries as GEN.
        for (int i = 0; i < a.prompt;) {
            const int tile = peer::prompt_batch(peer::canonical_prompt(), chunk, a.prompt - i);
            const int end = std::min(i + tile, a.prompt);
            opt.want_logits = end == a.prompt;
            const std::vector<int32_t> part(a.ids.begin() + i, a.ids.begin() + end);
            if (!forward_prefill(*s.gguf, *s.g, *s.pack, part, logits, err, opt)) throw std::runtime_error(err);
            i = end;
        }
        if (logits.size() != size_t(s.vocab)) throw std::runtime_error("slot prefill logits missing");
        a.sample(s, logits.data());
        if (a.admitting) a.admission("length", true);
        if (!a.id.empty()) active.push_back(&a);
    };

    auto single = [&](DecodeSlot& a) {
        // A drafter can resume on another row even after compaction. Rebuild
        // only the last partial pool to capture its five target activations.
        IndexBinding bind(dense, a);
        const int group = std::max(1, s.g->idx_kpool);
        a.kv->len -= a.kv->len % group;
        auto opt = *s.fo;
        opt.cache = a.kv;
        opt.isolated_slot = true;
        s.dfly->drafter.unbind();
        forward_session_changed(dense);
        s.dfly->trusted = true;
        const auto prompt = a.ids;
        DflyRequest r;
        r.prompt = &prompt;
        r.max_new = a.limit - a.count;
        r.k_max = a.draft_max;
        r.window = a.draft_window;
        r.stop_tokens = a.ignore_eos ? &no_stops : &s.stop_tokens;
        r.sampler = a.config;
        r.draft_path = *s.dfly_model;
        r.tail_last_row_only = true;
        r.pick = [&](const float* row, const std::vector<int32_t>& history) {
            return a.sampler->pick(row, s.vocab, history);
        };
        r.emit = [&](int32_t id, const float*) { a.emit(id); return true; };
        const int initial = a.count;
        r.should_stop = [&] { return a.count > initial && in.pending(); };
        DflyStats stats;
        std::vector<int32_t> out;
        auto result = dfly_generate(*s.gguf, *s.g, *s.pack, opt, dense, *a.kv, *s.dfly, r, out, stats, err);
        a.accepted += stats.accepted;
        a.offered += stats.offered;
        if (result == DflyFinish::error || result == DflyFinish::restart_worker) throw std::runtime_error(err);
        if (result != DflyFinish::cancel) a.finish(dfly_finish_name(result));
    };

    std::vector<float> logits;
    std::vector<DecodeRow> rows;
    std::vector<int32_t> tokens;
    // Full peer residency only. Above eight rows the output projection
    // already falls back to the local head, outside the TP scratch window.
    const char* wide = std::getenv("STRATA_HY41_BATCH_WIDE");
    const char* tp = std::getenv("STRATA_HY4_FLASH_TP");
    const bool requested = wide && std::atoi(wide);
    const size_t width = requested && dense.peer_full && HasRaggedPass<peer::Team>::value &&
                         tp && std::atoi(tp) == 0 ? 16 : 8;
    if (requested && width == 8)
        std::fprintf(stderr, "HY41_BATCH using M<=8 (wide slots require resident ragged EP and TP=0)\n");
    SlotTimer timer;
    const char* timing = std::getenv("STRATA_HY41_SLOT_TIMING");
    if (timing && std::atoi(timing)) timer.enable();
    size_t widths[17]{};
    double pass_ms[17]{};
    admit(first_line);
    for (;;) {
        while (active.empty() || in.pending()) {
            std::string line;
            const bool received = in.next(line);
            const bool solo = native && active.empty() && line.rfind("GEN ", 0) == 0;
            if (!received || line == "QUIT" || solo) {
                for (int i = 1; i <= 16; ++i) if (widths[i])
                    std::fprintf(stderr, "HY41_BATCH rows=%d passes=%zu forward_ms=%.3f\n",
                                 i, widths[i], pass_ms[i]);
                if (timer.begin) for (int b = 1; b <= capacity; ++b) {
                    for (int i = 1; i <= 16; ++i) {
                        const auto& stats = timer.groups[b][i];
                        if (stats.passes)
                            std::fprintf(stderr, "HY41_SLOT_CUDA rows=%d passes=%zu elapsed_ms=%.3f batch=%d\n",
                                         i, stats.passes, stats.ms, b);
                    }
                }
                if (s.dfly) s.dfly->drafter.unbind();
                forward_session_changed(dense);
                if (solo) first_line = std::move(line);
                return solo;
            }
            if (native && line.rfind("BSTOP ", 0) == 0) {
                auto found = std::find_if(active.begin(), active.end(),
                                          [&](auto* t) { return t->id == line.substr(6); });
                if (found != active.end()) {
                    (*found)->finish("cancel");
                    active.erase(found);
                }
            } else if (native && (line == "STOP" || line.rfind("BYIELD ", 0) == 0)) {
                // STOP targets the control channel. Already admitted slots
                // are independent and are cancelled by BSTOP only.
                continue;
            } else if (line == "STOP") {
                for (auto* item : active) item->finish("cancel");
                active.clear();
            } else admit(line);
        }
        if (active.size() == 1 && s.dfly) single(*active.front());
        else for (size_t first = 0; first < active.size(); first += width) {
            const size_t end = std::min(active.size(), first + width);
            auto& a = *active[first];
            rows.clear();
            tokens.clear();
            for (size_t j = first; j < end; ++j) {
                auto& t = *active[j];
                rows.push_back({t.kv, t.index.get(), &t.ids});
                tokens.push_back(t.ids.back());
            }
            auto opt = *s.fo;
            opt.isolated_slot = true;
            opt.answer_decode = opt.decode_equivalent = opt.want_logits = true;
            opt.logits_last_only = false;
            opt.cache = a.kv;
            opt.history = &a.ids;
            opt.ragged = &rows;
            IndexBinding bind(dense, a);
            timer.start();
            const auto started = std::chrono::steady_clock::now();
            if (!forward_prefill(*s.gguf, *s.g, *s.pack, tokens, logits, err, opt)) throw std::runtime_error(err);
            if (logits.size() != size_t(s.vocab) * rows.size()) throw std::runtime_error("short batch logits");
            ++widths[rows.size()];
            pass_ms[rows.size()] += ms_since(started);
            timer.finish(active.size(), rows.size());
            for (size_t j = first; j < end; ++j)
                active[j]->sample(s, logits.data() + (j - first) * s.vocab);
        }
        active.erase(std::remove_if(active.begin(), active.end(),
                     [](DecodeSlot* t) { return t->id.empty(); }), active.end());
    }
}
