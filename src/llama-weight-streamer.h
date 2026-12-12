#pragma once

// llama_weight_streamer: runs a model whose weights do not fit in a memory budget.
// The tensors that fit stay resident. The remaining layers are streamed from disk on every pass: two fixed
// "slots" hold one layer each, and while a layer computes from one slot a reader thread fills the other slot
// with the next layer, using uncached zero-copy reads (llama_direct_reader).
//
// Controls (in MiB):
//   llama_model_params::mem_budget_mb / --mem-budget-mb   total memory budget, 0 disables streaming
//   LLAMA_MEM_BUDGET_MB   the same budget from the environment, used when the parameter is 0
//   LLAMA_MEM_RESERVE_MB  part of the budget kept for the runtime, on top of the memory of the context (default 96)
//   LLAMA_MEM_STATS_FILE  optional file that receives the plan and the statistics

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>

struct llama_model_loader;

class llama_weight_streamer {
public:
    // total budget in bytes: mem_budget_mb if it is set, otherwise LLAMA_MEM_BUDGET_MB; 0 = disabled
    static size_t budget_bytes(uint32_t mem_budget_mb);

    // Called by load_tensors() after the tensors are created and before their buffers are allocated.
    // Places the tensors of all layers in the slots, so that the loader skips them. Nothing is read yet.
    // Returns nullptr when the budget is 0 or the model cannot be streamed.
    // Throws std::runtime_error when the budget is below the minimum the model needs.
    // model_key identifies the model for find(): the address of its hparams.
    static std::unique_ptr<llama_weight_streamer> create(llama_model_loader & ml, const void * model_key, ggml_backend_dev_t cpu_dev, size_t budget);

    static llama_weight_streamer * find(const void * model_key);

    // true for tensors whose data is streamed during inference (the loader must not load them)
    static bool is_streamed(const ggml_tensor * t);

    // ggml_backend_sched_eval_callback, user_data = llama_weight_streamer *
    static bool eval_callback(struct ggml_tensor * t, bool ask, void * user_data);

    // call before computing a graph that runs the layers from the start
    void begin_pass();

    // call when a context of the model has allocated its memory (sizes in bytes): the first call decides which
    // layers stay resident, loads them and starts streaming the others. Throws when the budget cannot hold the context.
    void attach_context(size_t kv_bytes, size_t compute_bytes);

    ~llama_weight_streamer();

    llama_weight_streamer(const llama_weight_streamer &) = delete;
    llama_weight_streamer & operator=(const llama_weight_streamer &) = delete;

private:
    llama_weight_streamer();

    struct impl;
    std::unique_ptr<impl> pimpl;
};