#pragma once

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama-moe-static.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

enum class llama_moe_slot_state : uint8_t {
    empty,
    resident,
    h2d_pending,
    pinned,
};

struct llama_moe_slot_record {
    int32_t logical_expert = -1;
    uint64_t generation = 0;
    uint64_t last_used = 0;
    uint32_t references = 0;
    llama_moe_slot_state state = llama_moe_slot_state::empty;
};

struct llama_moe_slot_load {
    uint32_t logical_expert = 0;
    uint32_t slot = 0;
    uint64_t generation = 0;
    int32_t evicted_expert = -1;
};

struct llama_moe_slot_plan {
    uint64_t base_version = 0;
    uint64_t clock_after = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    std::vector<uint32_t> required;
    std::vector<llama_moe_slot_load> loads;
    std::vector<llama_moe_slot_record> slots_after;
    std::vector<int32_t> page_table_after;
};

struct llama_moe_slot_ticket_ref {
    uint32_t slot = 0;
    uint64_t generation = 0;
};

struct llama_moe_slot_ticket {
    uint64_t id = 0;
    std::vector<llama_moe_slot_ticket_ref> refs;
};

class llama_moe_lru_slot_cache {
public:
    llama_moe_lru_slot_cache(uint32_t n_expert, uint32_t n_slots);

    llama_moe_slot_plan plan(const std::vector<int32_t> & logical_ids) const;
    llama_moe_slot_ticket commit(const llama_moe_slot_plan & plan, uint64_t ticket_id);

    bool complete(const llama_moe_slot_ticket & ticket);
    bool release(const llama_moe_slot_ticket & ticket);

    uint32_t n_expert() const;
    uint32_t n_slots() const;
    uint64_t version() const;
    const std::vector<llama_moe_slot_record> & slots() const;
    const std::vector<int32_t> & page_table() const;

private:
    uint32_t n_expert_ = 0;
    uint64_t version_ = 0;
    uint64_t clock_ = 0;
    std::vector<llama_moe_slot_record> slots_;
    std::vector<int32_t> page_table_;
};

struct llama_moe_demand_metrics {
    uint64_t router_boundaries = 0;
    uint64_t logical_ids = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t evictions = 0;
    uint64_t h2d_bytes = 0;
    uint64_t router_event_wait_us = 0;
    uint64_t transfer_tickets = 0;
    uint64_t capacity_failures = 0;
    uint64_t stale_ticket_rejections = 0;
};

class llama_moe_demand_runtime {
public:
    llama_moe_demand_runtime(
            const std::string & store_path,
            const llama_moe_sha256 & source_model_sha256,
            const std::string & architecture,
            uint32_t n_layer,
            uint32_t n_expert,
            uint32_t n_expert_used,
            uint32_t n_slots,
            ggml_backend_dev_t device,
            ggml_backend_buffer_type_t buft,
            const std::vector<llama_moe_static_source_layer> & sources);

    ~llama_moe_demand_runtime();

    const llama_moe_static_slot_layer & layer(uint32_t layer) const;

    bool prepare(
            ggml_backend_t ids_backend,
            ggml_backend_t compute_backend,
            ggml_tensor * page_table,
            const ggml_tensor * logical_ids,
            std::string & error);

    llama_moe_demand_metrics metrics() const;

    uint32_t n_layer() const;
    uint32_t n_expert() const;
    uint32_t n_slots() const;
    size_t host_bytes() const;
    size_t gpu_bytes() const;

private:
    struct layer_state {
        llama_moe_lru_slot_cache cache;
        std::optional<llama_moe_slot_ticket> pending_ticket;

        layer_state(uint32_t n_expert, uint32_t n_slots) : cache(n_expert, n_slots) {}
    };

    const llama_moe_store_entry & find_entry(
            uint32_t layer,
            uint32_t expert,
            llama_moe_expert_kind kind) const;

    void validate_tensor_group(
            const llama_moe_static_source_layer & source,
            uint32_t layer) const;

    size_t upload_slice(
            ggml_backend_t backend,
            ggml_tensor * dst,
            uint32_t layer,
            uint32_t expert,
            uint32_t slot,
            llama_moe_expert_kind kind);

    uint32_t find_layer(const ggml_tensor * page_table) const;
    void ensure_router_staging(size_t size);

    llama_moe_host_ram_store store_;
    ggml_context_ptr ctx_ = nullptr;
    ggml_backend_buffer_ptr buffer_ = nullptr;
    ggml_backend_buffer_ptr router_staging_ = nullptr;
    ggml_backend_buffer_ptr page_table_staging_ = nullptr;
    ggml_backend_event_ptr router_event_ = nullptr;
    ggml_backend_event_ptr transfer_event_ = nullptr;
    std::vector<llama_moe_static_slot_layer> layers_;
    std::vector<layer_state> states_;
    ggml_backend_dev_t device_ = nullptr;
    ggml_backend_buffer_type_t host_buft_ = nullptr;
    size_t router_staging_size_ = 0;
    uint32_t n_expert_ = 0;
    uint32_t n_slots_ = 0;
    uint64_t next_ticket_id_ = 1;
    mutable std::mutex mutex_;
    llama_moe_demand_metrics metrics_;
};
