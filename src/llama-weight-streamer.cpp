#include "llama-weight-streamer.h"

#include "llama-direct-reader.h"
#include "llama-impl.h"
#include "llama-model-loader.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#    include <malloc.h>
#endif

namespace {

const size_t WS_MIB = 1024 * 1024;

size_t ws_align_down(size_t x, size_t a) { return x & ~(a - 1); }
size_t ws_align_up(size_t x, size_t a)   { return (x + a - 1) & ~(a - 1); }
double ws_mib(size_t bytes)              { return bytes / (double) WS_MIB; }

void * ws_alloc_aligned(size_t size, size_t align) {
#if defined(_WIN32)
    return _aligned_malloc(size, align);
#else
    void * p = nullptr;
    return posix_memalign(&p, align, size) == 0 ? p : nullptr;
#endif
}

void ws_free_aligned(void * p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

double ws_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// value of an environment variable given in MiB, as bytes
size_t ws_env_mib(const char * name, size_t def_mib) {
    const char * v = getenv(name);
    if (v == nullptr || *v == '\0') {
        return def_mib * WS_MIB;
    }
    const long long n = atoll(v);
    return n > 0 ? (size_t) n * WS_MIB : 0;
}

// the log, plus the file named by LLAMA_MEM_STATS_FILE
void ws_report(const char * fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    LLAMA_LOG_INFO("%s\n", buf);
    const char * path = getenv("LLAMA_MEM_STATS_FILE");
    if (path != nullptr && *path != '\0') {
        if (FILE * f = fopen(path, "a")) {
            fprintf(f, "%s\n", buf);
            fclose(f);
        }
    }
}

struct ws_tensor {
    ggml_tensor * t    = nullptr;
    uint16_t      file = 0;
    size_t        off  = 0; // offset in the file while planning, then the offset inside a slot
    size_t        size = 0;
};

// tensors of one layer that are stored next to each other in a file
struct ws_run {
    uint16_t file     = 0;
    size_t   file_off = 0; // aligned
    size_t   file_len = 0; // aligned, except at the end of the file
    size_t   slot_off = 0; // aligned position inside a slot
};

struct ws_layer {
    int    il    = -1;
    size_t bytes = 0; // sum of the tensor sizes: the memory used when the layer is resident
    size_t size  = 0; // slot space, and bytes read per pass, when the layer is streamed
    std::vector<ws_run>    runs;
    std::vector<ws_tensor> tensors;
};

// group the tensors of a layer into runs that are stored together, and lay the runs out one after another in a slot
void ws_plan_layer(ws_layer & l, const std::vector<std::unique_ptr<llama_direct_reader>> & readers, size_t align) {
    const size_t max_gap = 64 * 1024; // read through gaps up to this size
    std::sort(l.tensors.begin(), l.tensors.end(), [](const ws_tensor & a, const ws_tensor & b) {
        return a.file != b.file ? a.file < b.file : a.off < b.off;
    });
    size_t i = 0;
    while (i < l.tensors.size()) {
        const uint16_t file = l.tensors[i].file;
        const size_t   lo   = l.tensors[i].off;
        size_t hi = lo + l.tensors[i].size;
        size_t j  = i + 1;
        while (j < l.tensors.size() && l.tensors[j].file == file && l.tensors[j].off <= hi + max_gap) {
            hi = std::max(hi, l.tensors[j].off + l.tensors[j].size);
            j++;
        }
        ws_run run;
        run.file     = file;
        run.file_off = ws_align_down(lo, align);
        run.file_len = std::min(ws_align_up(hi, align), readers[file]->size()) - run.file_off;
        run.slot_off = l.size;
        for (size_t k = i; k < j; ++k) {
            l.tensors[k].off = run.slot_off + (l.tensors[k].off - run.file_off);
        }
        l.size += ws_align_up(run.file_len, align);
        l.runs.push_back(run);
        i = j;
    }
}

enum ws_state { WS_FREE, WS_LOADING, WS_READY };

struct ws_slot {
    int      holds = -1; // index into impl::stream
    ws_state state = WS_FREE;
};

struct ws_job {
    int k    = -1;
    int slot = -1;
};

std::mutex g_mutex; // protects the two registries below
std::map<const void *, llama_weight_streamer *> g_streamers;
std::unordered_set<const ggml_tensor *>          g_streamed;

} // namespace

struct llama_weight_streamer::impl {
    const void * model_key = nullptr;

    std::vector<ws_layer> stream;     // the streamed layers, in layer order
    std::vector<int>      k_of_layer; // layer index -> index into stream, -1 for resident layers
    std::vector<std::unique_ptr<llama_direct_reader>> readers; // one per model file

    uint8_t *             base      = nullptr; // slots.size() * slot_size bytes
    size_t                slot_size = 0;
    ggml_backend_buffer_t buf       = nullptr; // wraps base; the streamed tensors point into it

    // compute thread only
    int mapped       = -1; // index into stream of the layer whose tensors point at loaded data
    int next_q       = 0;  // next layer of the cycle to queue
    int done_in_pass = 0;

    // shared with the reader thread
    std::mutex              mutex;
    std::condition_variable cv;
    std::vector<ws_slot>    slots;
    std::deque<ws_job>      jobs;
    bool                    stop = false;
    std::string             error;
    std::thread             worker;

    uint64_t n_passes = 0, n_reads = 0, n_resync = 0, bytes_read = 0;
    double   t_read = 0.0, t_wait = 0.0;

    int       n_stream() const      { return (int) stream.size(); }
    uint8_t * slot_ptr(int s) const { return base + (size_t) s * slot_size; }

    // reader thread
    void run() {
        for (;;) {
            ws_job job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [&] { return stop || !jobs.empty(); });
                if (stop) {
                    return;
                }
                job = jobs.front();
                jobs.pop_front();
            }
            const ws_layer & l   = stream[job.k];
            uint8_t *        dst = slot_ptr(job.slot);
            std::string err;
            const double t0 = ws_now();
            try {
                // one read call per file; the runs are sorted by file
                std::vector<llama_dio_request> reqs;
                for (size_t i = 0; i < l.runs.size(); ) {
                    const uint16_t file = l.runs[i].file;
                    reqs.clear();
                    for (; i < l.runs.size() && l.runs[i].file == file; ++i) {
                        reqs.push_back({ l.runs[i].file_off, l.runs[i].file_len, dst + l.runs[i].slot_off });
                    }
                    readers[file]->read(reqs.data(), reqs.size());
                }
            } catch (const std::exception & e) {
                err = e.what();
            }
            const double dt = ws_now() - t0;
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (!err.empty() && error.empty()) {
                    error = err;
                }
                slots[job.slot].state = WS_READY;
                n_reads++;
                bytes_read += l.size;
                t_read     += dt;
            }
            cv.notify_all();
        }
    }

    // start reading layer k into slot s
    void queue(int k, int s) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            slots[s].holds = k;
            slots[s].state = WS_LOADING;
            jobs.push_back({ k, s });
        }
        cv.notify_all();
    }

    // wait for layer k and point its tensors at the data; false if no slot holds it
    bool map_layer(int k) {
        int s = -1;
        {
            std::unique_lock<std::mutex> lock(mutex);
            for (int i = 0; i < (int) slots.size(); ++i) {
                if (slots[i].holds == k) {
                    s = i;
                }
            }
            if (s < 0) {
                return false;
            }
            const double t0 = ws_now();
            cv.wait(lock, [&] { return slots[s].state == WS_READY; });
            t_wait += ws_now() - t0;
            if (!error.empty()) {
                GGML_ABORT("weight streamer: failed to read layer %d: %s", stream[k].il, error.c_str());
            }
        }
        uint8_t * p = slot_ptr(s);
        for (const auto & wt : stream[k].tensors) {
            wt.t->data = p + wt.off;
        }
        mapped = k;
        return true;
    }

    // drop whatever the slots hold and restart the cycle at layer k
    void resync(int k) {
        {
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock, [&] {
                if (!jobs.empty()) {
                    return false;
                }
                for (const auto & s : slots) {
                    if (s.state == WS_LOADING) {
                        return false;
                    }
                }
                return true;
            });
            for (auto & s : slots) {
                s.holds = -1;
                s.state = WS_FREE;
            }
        }
        const int m = n_stream();
        for (int i = 0; i < (int) slots.size(); ++i) {
            queue((k + i) % m, i);
        }
        next_q       = (k + (int) slots.size()) % m;
        mapped       = -1;
        done_in_pass = 0;
        n_resync++;
        map_layer(k);
    }

    void begin_pass() {
        n_passes++;
        if (done_in_pass != 0 || (mapped != 0 && !map_layer(0))) {
            // the previous pass did not finish, or the first streamed layer is not in a slot: start over
            resync(0);
        }
        done_in_pass = 0;
    }

    // layer il has been computed
    void layer_done(int il) {
        const int k = k_of_layer[il];
        if (k != mapped) {
            GGML_ABORT("weight streamer: layer %d was computed while its weights were not loaded (mapped: %d)", il, mapped);
        }
        done_in_pass++;

        int s = -1;
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (int i = 0; i < (int) slots.size(); ++i) {
                if (slots[i].holds == k) {
                    s = i;
                }
            }
        }
        // the slot of the finished layer is free: read the next layer of the cycle into it
        const int m = n_stream();
        queue(next_q, s);
        next_q = (next_q + 1) % m;

        if (k + 1 < m) {
            if (!map_layer(k + 1)) {
                GGML_ABORT("weight streamer: layer %d is not in a slot", stream[k + 1].il);
            }
        } else {
            mapped       = -1; // end of the pass: the first layers of the next pass are loading
            done_in_pass = 0;
        }
    }
};

llama_weight_streamer::llama_weight_streamer() : pimpl(std::make_unique<impl>()) {}

llama_weight_streamer::~llama_weight_streamer() {
    impl & p = *pimpl;
    if (p.worker.joinable()) {
        {
            std::lock_guard<std::mutex> lock(p.mutex);
            p.stop = true;
        }
        p.cv.notify_all();
        p.worker.join();
    }
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        const auto it = g_streamers.find(p.model_key);
        if (it != g_streamers.end() && it->second == this) {
            g_streamers.erase(it);
        }
        for (const auto & l : p.stream) {
            for (const auto & wt : l.tensors) {
                g_streamed.erase(wt.t);
            }
        }
    }
    if (p.n_passes > 0) {
        ws_report("weight streamer: %llu passes, %llu layer reads, %.0f MiB read at %.0f MiB/s, %.1f ms per pass waiting for reads, %llu resyncs",
                  (unsigned long long) p.n_passes, (unsigned long long) p.n_reads, ws_mib(p.bytes_read),
                  p.t_read > 0.0 ? ws_mib(p.bytes_read) / p.t_read : 0.0,
                  1000.0 * p.t_wait / (double) p.n_passes, (unsigned long long) p.n_resync);
    }
    if (p.buf != nullptr) {
        ggml_backend_buffer_free(p.buf);
    }
    ws_free_aligned(p.base);
}

size_t llama_weight_streamer::budget_bytes(uint32_t mem_budget_mb) {
    if (mem_budget_mb > 0) {
        return (size_t) mem_budget_mb * WS_MIB;
    }
    return ws_env_mib("LLAMA_MEM_BUDGET_MB", 0);
}

llama_weight_streamer * llama_weight_streamer::find(const void * model_key) {
    std::lock_guard<std::mutex> lock(g_mutex);
    const auto it = g_streamers.find(model_key);
    return it == g_streamers.end() ? nullptr : it->second;
}

bool llama_weight_streamer::is_streamed(const ggml_tensor * t) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_streamed.count(t) > 0;
}

void llama_weight_streamer::begin_pass() {
    pimpl->begin_pass();
}

bool llama_weight_streamer::eval_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    impl * ws = static_cast<llama_weight_streamer *>(user_data)->pimpl.get();

    // the last node of layer il is named "l_out-<il>"
    const char * name = t->name;
    if (strncmp(name, "l_out-", 6) != 0) {
        return !ask;
    }
    char * end = nullptr;
    const long il = strtol(name + 6, &end, 10);
    if (end == name + 6 || *end != '\0' || il < 0 || il >= (long) ws->k_of_layer.size() || ws->k_of_layer[il] < 0) {
        return !ask;
    }
    if (ask) {
        return true; // stop after this node
    }
    ws->layer_done((int) il);
    return true;
}

std::unique_ptr<llama_weight_streamer> llama_weight_streamer::create(llama_model_loader & ml, const void * model_key, ggml_backend_dev_t cpu_dev, size_t budget) {
    if (budget == 0 || ml.files.empty() || cpu_dev == nullptr) {
        return nullptr;
    }
    const size_t reserve        = ws_env_mib("LLAMA_MEM_RESERVE_MB", 160);
    const size_t weights_budget = budget > reserve ? budget - reserve : 0;
    const int    n_slots        = 2;

    // one uncached reader per model file
    std::vector<std::unique_ptr<llama_direct_reader>> readers;
    size_t align = 4096;
    try {
        llama_direct_reader::params prm;
        prm.chunk_size   = 1 * WS_MIB;
        prm.queue_depth  = 4;
        prm.direct_chunk = 4 * WS_MIB;
        for (const auto & file : ml.files) {
            readers.emplace_back(new llama_direct_reader(file->path(), prm));
            align = std::max(align, readers.back()->alignment());
        }
    } catch (const std::exception & e) {
        ws_report("weight streamer: disabled, the model file cannot be opened for direct reads: %s", e.what());
        return nullptr;
    }

    // collect the per-layer tensors that live in the default CPU buffer type
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);
    std::map<int, ws_layer> by_layer;
    size_t total = 0, layer_bytes = 0;
    for (auto & it : ml.ctx_map) {
        if (it.first.lazy || it.first.buft != cpu_buft || !it.second) {
            continue;
        }
        ggml_context * ctx = it.second.get();
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            const size_t n = ggml_nbytes(t);
            total += n;
            int il = -1;
            if (sscanf(ggml_get_name(t), "blk.%d.", &il) != 1 || il < 0) {
                continue;
            }
            const auto * w = ml.get_weight(ggml_get_name(t));
            if (w == nullptr || w->idx >= readers.size() || t->data != nullptr || t->view_src != nullptr) {
                continue;
            }
            ws_layer & l = by_layer[il];
            l.il     = il;
            l.bytes += n;
            l.tensors.push_back({ t, w->idx, w->offs, n });
            layer_bytes += n;
        }
    }

    // lay out every layer as it would sit in a slot
    std::vector<ws_layer> cand; // ordered by layer index
    size_t max_size = 0;
    for (auto & it : by_layer) {
        ws_plan_layer(it.second, readers, align);
        max_size = std::max(max_size, it.second.size);
        cand.push_back(std::move(it.second));
    }
    const size_t fixed = total - layer_bytes; // never streamed: embeddings, norms and other tensors outside the layers

    if (fixed + layer_bytes <= weights_budget) {
        ws_report("weight streamer: not needed, %.0f MiB of weights fit in the budget (%.0f MiB - %.0f MiB reserve)",
                  ws_mib(total), ws_mib(budget), ws_mib(reserve));
        return nullptr;
    }
    if (cand.size() < (size_t) n_slots + 1) {
        ws_report("weight streamer: disabled, only %zu layers can be streamed", cand.size());
        return nullptr;
    }

    // keep the first layers resident while they fit, stream the rest
    const size_t slots_bytes = (size_t) n_slots * max_size;
    if (fixed + slots_bytes > weights_budget) {
        // the tensors outside the layers and the slots are the minimum: do not run over the budget
        const size_t need_mib = (fixed + slots_bytes + reserve + WS_MIB - 1) / WS_MIB;
        const std::string msg = format("weight streamer: the memory budget of %.0f MiB is too small for this model, at least %zu MiB is needed "
                                       "(%.0f MiB embeddings and other tensors + %d slots x %.0f MiB + %.0f MiB reserve)",
                                       ws_mib(budget), need_mib, ws_mib(fixed), n_slots, ws_mib(max_size), ws_mib(reserve));
        ws_report("%s", msg.c_str());
        throw std::runtime_error(msg);
    }
    size_t avail = weights_budget > fixed + slots_bytes ? weights_budget - fixed - slots_bytes : 0;
    size_t n_pin = 0, pinned_bytes = 0;
    while (n_pin + n_slots + 1 <= cand.size() && cand[n_pin].bytes <= avail) {
        avail        -= cand[n_pin].bytes;
        pinned_bytes += cand[n_pin].bytes;
        n_pin++;
    }
    const std::string resident_layers = n_pin == 0 ? std::string("no layers") : format("layers %d-%d", cand[0].il, cand[n_pin - 1].il);

    std::unique_ptr<llama_weight_streamer> res(new llama_weight_streamer());
    impl & p = *res->pimpl;
    p.model_key = model_key;
    p.readers   = std::move(readers);
    p.stream.assign(std::make_move_iterator(cand.begin() + n_pin), std::make_move_iterator(cand.end()));

    size_t max_tensor = 0, stream_bytes = 0, n_scattered = 0;
    int    max_il     = 0;
    for (const auto & l : p.stream) {
        p.slot_size   = std::max(p.slot_size, l.size);
        max_il        = std::max(max_il, l.il);
        stream_bytes += l.size;
        if (l.runs.size() > 1) {
            n_scattered++;
        }
        for (const auto & wt : l.tensors) {
            max_tensor = std::max(max_tensor, wt.size);
        }
    }
    const size_t slots_size = (size_t) n_slots * p.slot_size;

    p.base = (uint8_t *) ws_alloc_aligned(slots_size, align);
    if (p.base == nullptr) {
        throw std::runtime_error(format("weight streamer: failed to allocate %.0f MiB for the layer slots", ws_mib(slots_size)));
    }
    p.buf = ggml_backend_dev_buffer_from_host_ptr(cpu_dev, p.base, slots_size, max_tensor);
    if (p.buf == nullptr) {
        throw std::runtime_error("weight streamer: failed to create the buffer for the layer slots");
    }
    ggml_backend_buffer_set_usage(p.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // place the streamed tensors in the first slot for now; map_layer() points them at the slot that holds their data
    p.k_of_layer.assign((size_t) max_il + 1, -1);
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        for (int k = 0; k < p.n_stream(); ++k) {
            ws_layer & l = p.stream[k];
            p.k_of_layer[l.il] = k;
            for (auto & wt : l.tensors) {
                if (ggml_backend_tensor_alloc(p.buf, wt.t, p.base + wt.off) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error(format("weight streamer: failed to place tensor %s", ggml_get_name(wt.t)));
                }
                g_streamed.insert(wt.t);
            }
        }
        g_streamers[model_key] = res.get();
    }

    // start reading the first layers
    p.slots.assign((size_t) n_slots, ws_slot());
    p.worker = std::thread([ptr = res->pimpl.get()] { ptr->run(); });
    for (int i = 0; i < n_slots; ++i) {
        p.queue(i, i);
    }
    p.next_q = n_slots % p.n_stream();

    ws_report("weight streamer: budget %.0f MiB, %.0f MiB of it reserved for the context and runtime", ws_mib(budget), ws_mib(reserve));
    ws_report("weight streamer: resident %.0f MiB = %.0f MiB embeddings and other tensors + %.0f MiB for %s + %d slots x %.0f MiB",
              ws_mib(fixed + pinned_bytes + slots_size), ws_mib(fixed), ws_mib(pinned_bytes), resident_layers.c_str(), n_slots, ws_mib(p.slot_size));
    ws_report("weight streamer: streaming layers %d-%d from disk, %.0f MiB per pass", p.stream.front().il, p.stream.back().il, ws_mib(stream_bytes));
    if (n_scattered > 0) {
        ws_report("weight streamer: %zu of the streamed layers are stored in several ranges of the model files", n_scattered);
    }

    return res;
}