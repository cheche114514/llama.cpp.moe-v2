#pragma once

#include "llama.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstddef>
#include <cstdint>
#include <vector>

struct llm_graph_moe_router;

class llama_moe_activation_telemetry {
public:
    struct phase_snapshot {
        std::vector<uint64_t> counts;
        std::vector<uint64_t> tokens_per_layer;
        uint64_t n_router_observations = 0;
        uint64_t n_invalid_expert_ids = 0;
    };

    llama_moe_activation_telemetry(
            uint32_t n_layer,
            uint32_t n_expert,
            uint32_t n_expert_used,
            uint32_t n_ubatch);

    void set_phase(llama_moe_activation_phase phase);
    llama_moe_activation_phase resolve_phase(uint32_t n_tokens) const;

    bool enqueue(
            llama_moe_activation_phase phase,
            const std::vector<llm_graph_moe_router> & routers,
            ggml_backend_sched_t sched);

    void finish_pending();
    bool has_pending() const;

    void reset();

    const phase_snapshot & snapshot(llama_moe_activation_phase phase) const;

    uint32_t n_layer() const;
    uint32_t n_expert() const;
    uint32_t n_expert_used() const;

    void observe_ids(
            llama_moe_activation_phase phase,
            int32_t layer,
            int32_t n_expert,
            const int32_t * ids,
            size_t n_selected,
            size_t n_tokens,
            size_t selected_stride,
            size_t token_stride);

private:
    struct pending_record {
        ggml_tensor * tensor;
        int32_t layer;
        int32_t n_expert;
        size_t n_selected;
        size_t n_tokens;
        size_t offset;
    };

    struct pending_group {
        llama_moe_activation_phase phase;
        ggml_backend_t backend;
        ggml_backend_buffer_ptr buffer;
        std::vector<uint8_t> fallback;
        std::vector<pending_record> records;
        size_t size = 0;
    };

    phase_snapshot & mutable_snapshot(llama_moe_activation_phase phase);

    uint32_t n_layer_;
    uint32_t n_expert_;
    uint32_t n_expert_used_;
    size_t max_pending_bytes_;
    size_t pending_bytes_ = 0;

    llama_moe_activation_phase phase_ = LLAMA_MOE_ACTIVATION_PHASE_AUTO;

    phase_snapshot prefill_;
    phase_snapshot decode_;
    std::vector<pending_group> pending_;
};
