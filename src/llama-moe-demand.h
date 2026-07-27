#pragma once

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama-moe-eamc.h"
#include "llama-moe-static.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <array>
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

struct llama_moe_prefetch_slot_ticket {
    uint32_t logical_expert = 0;
    uint32_t slot = 0;
    uint64_t generation = 0;
};

struct llama_moe_wave_plan {
    uint32_t max_waves = 0;
    std::vector<uint32_t> active_experts;
    std::vector<std::vector<uint32_t>> waves;
    std::vector<std::vector<uint32_t>> route_indices;
    std::vector<uint64_t> route_counts;
};

struct llama_moe_packed_routes {
    std::vector<int32_t> route_indices;
    std::vector<int32_t> token_indices;
    std::vector<int32_t> physical_slots;
    std::vector<float> presence;
};

enum class llama_moe_bank_phase : uint8_t {
    idle,
    transfer_pending,
    transfer_ready,
    compute_queued,
};

struct llama_moe_bank_ticket {
    uint64_t generation = 0;
    uint32_t layer = 0;
    uint32_t bank = 0;
    int32_t wave = 0;
};

class llama_moe_bank_pipeline {
public:
    llama_moe_bank_ticket begin(uint32_t layer, uint32_t bank, int32_t wave);
    bool mark_transfer_ready(const llama_moe_bank_ticket & ticket);
    bool mark_compute_queued(const llama_moe_bank_ticket & ticket);
    bool retire(const llama_moe_bank_ticket & ticket);
    bool cancel(const llama_moe_bank_ticket & ticket);

    bool has_compute_ticket(uint32_t bank) const;
    llama_moe_bank_ticket current(uint32_t bank) const;
    llama_moe_bank_phase phase(uint32_t bank) const;

private:
    struct bank_state {
        llama_moe_bank_ticket ticket;
        llama_moe_bank_phase phase = llama_moe_bank_phase::idle;
    };

    bool matches(const llama_moe_bank_ticket & ticket, llama_moe_bank_phase expected) const;

    std::array<bank_state, 2> banks_;
};

llama_moe_wave_plan llama_moe_plan_waves(
        const std::vector<int32_t> & logical_ids,
        uint32_t n_expert,
        uint32_t n_slots,
        uint32_t max_waves);

llama_moe_packed_routes llama_moe_pack_wave_routes(
        const std::vector<int32_t> & logical_ids,
        const llama_moe_wave_plan & plan,
        const std::vector<int32_t> & page_table,
        uint32_t n_expert_used,
        uint32_t n_physical_slots,
        uint32_t wave_index);

class llama_moe_lru_slot_cache {
public:
    llama_moe_lru_slot_cache(uint32_t n_expert, uint32_t n_slots);

    llama_moe_slot_plan plan(
            const std::vector<int32_t> & logical_ids,
            const std::vector<float> * victim_priorities = nullptr) const;
    llama_moe_slot_plan plan_prefetch(uint32_t logical_expert) const;
    llama_moe_slot_ticket commit(const llama_moe_slot_plan & plan, uint64_t ticket_id);
    llama_moe_prefetch_slot_ticket commit_prefetch(const llama_moe_slot_plan & plan);

    bool complete(const llama_moe_slot_ticket & ticket);
    bool release(const llama_moe_slot_ticket & ticket);
    bool abort(const llama_moe_slot_ticket & ticket);
    bool complete_prefetch(const llama_moe_prefetch_slot_ticket & ticket);
    bool cancel_prefetch(const llama_moe_prefetch_slot_ticket & ticket);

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
    uint64_t required_experts = 0;
    uint64_t evictions = 0;
    uint64_t h2d_bytes = 0;
    uint64_t miss_h2d_bytes = 0;
    uint64_t router_event_wait_us = 0;
    uint64_t transfer_tickets = 0;
    uint64_t capacity_failures = 0;
    uint64_t stale_ticket_rejections = 0;
    uint64_t wave_boundaries = 0;
    uint64_t expert_waves = 0;
    uint64_t empty_waves = 0;
    uint64_t wave_routes = 0;
    uint64_t wave_active_experts = 0;
    uint64_t mapping_h2d_bytes = 0;
    uint64_t transfer_ready_waits = 0;
    uint64_t compute_done_waits = 0;
    uint64_t compute_tickets = 0;
    uint64_t bank_reuses = 0;
    uint64_t staging_wait_us = 0;
    uint64_t demand_stall_us = 0;
    uint64_t pinned_staging_bytes = 0;
    uint64_t transfer_failures = 0;
    uint64_t compute_aborts = 0;
    uint64_t lookahead_waves = 0;
    uint64_t lookahead_h2d_bytes = 0;
    uint32_t max_waves_per_layer = 0;
};

bool llama_moe_demand_metrics_conserved(const llama_moe_demand_metrics & metrics);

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
            bool prefetch_enabled,
            uint32_t prefetch_queue_capacity,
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
            ggml_tensor * route_indices,
            ggml_tensor * token_indices,
            ggml_tensor * route_presence,
            ggml_tensor * physical_slots,
            int32_t wave_index,
            int32_t wave_count,
            llama_moe_eamc_request * eamc_request,
            llama_moe_activation_phase eamc_phase,
            std::string & error);

    bool finish(
            ggml_backend_t compute_backend,
            ggml_tensor * page_table,
            int32_t wave_index,
            bool compute_succeeded,
            std::string & error);

    llama_moe_demand_metrics metrics() const;
    void cancel_prefetch(llama_moe_eamc_request & request);

    uint32_t n_layer() const;
    uint32_t n_expert() const;
    uint32_t n_slots() const;
    uint32_t n_cache_slots() const;
    size_t host_bytes() const;
    size_t gpu_bytes() const;

private:
    struct layer_state {
        struct staged_wave {
            int32_t wave = -1;
            llama_moe_slot_plan plan;
        };

        struct pending_wave {
            llama_moe_slot_ticket slot_ticket;
            uint64_t pipeline_generation = 0;
            int32_t wave = -1;
        };

        llama_moe_lru_slot_cache cache;
        std::array<std::optional<pending_wave>, 2> pending_waves;
        std::array<std::optional<staged_wave>, 2> staged_waves;
        std::optional<llama_moe_wave_plan> wave_plan;
        std::vector<int32_t> logical_ids;
        std::vector<float> eamc_victim_priorities;

        layer_state(uint32_t n_expert, uint32_t n_cache_slots) :
            cache(n_expert, n_cache_slots) {}
    };

    struct layer_bank {
        uint32_t layer = 0;
        uint32_t bank = 0;
    };

    struct prefetch_in_flight {
        llama_moe_prefetch_task task;
        llama_moe_prefetch_slot_ticket slot_ticket;
        size_t bytes = 0;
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
            llama_moe_expert_kind kind,
            uint8_t * staging,
            size_t staging_size,
            size_t & staging_offset);

    layer_bank find_layer_bank(const ggml_tensor * page_table) const;
    void ensure_router_staging(size_t size);
    void ensure_route_staging(uint32_t bank, size_t route_capacity);
    void ensure_transfer_staging(uint32_t bank, size_t size);
    void ensure_prefetch_staging(size_t size);
    void release_pending(const llama_moe_bank_ticket & pipeline_ticket);
    void abort_pending(const llama_moe_bank_ticket & pipeline_ticket);
    void retire_pipeline_bank(uint32_t bank);
    void reconcile_prefetch(
            uint32_t current_layer,
            const std::vector<int32_t> & logical_ids,
            llama_moe_eamc_request & request);
    void enqueue_prefetch(
            const llama_moe_eamc_decision & decision,
            llama_moe_eamc_request & request,
            uint32_t current_layer);
    void submit_prefetch(llama_moe_eamc_request & request, uint32_t current_layer);
    size_t expert_bytes(uint32_t layer, uint32_t expert) const;

    llama_moe_host_ram_store store_;
    ggml_context_ptr ctx_ = nullptr;
    ggml_backend_buffer_ptr buffer_ = nullptr;
    ggml_backend_ptr transfer_backend_ = nullptr;
    ggml_backend_buffer_ptr router_staging_ = nullptr;
    std::array<ggml_backend_buffer_ptr, 2> page_table_staging_;
    std::array<ggml_backend_buffer_ptr, 2> presence_staging_;
    std::array<ggml_backend_buffer_ptr, 2> route_staging_;
    std::array<ggml_backend_buffer_ptr, 2> transfer_staging_;
    ggml_backend_buffer_ptr prefetch_staging_ = nullptr;
    ggml_backend_event_ptr router_event_ = nullptr;
    std::array<ggml_backend_event_ptr, 2> transfer_ready_events_;
    std::array<ggml_backend_event_ptr, 2> compute_done_events_;
    ggml_backend_event_ptr prefetch_ready_event_ = nullptr;
    std::vector<llama_moe_static_slot_layer> layers_;
    std::vector<layer_state> states_;
    ggml_backend_dev_t device_ = nullptr;
    ggml_backend_buffer_type_t host_buft_ = nullptr;
    size_t router_staging_size_ = 0;
    std::array<size_t, 2> route_staging_capacity_ = {};
    std::array<size_t, 2> transfer_staging_size_ = {};
    size_t max_transfer_staging_size_ = 0;
    size_t prefetch_staging_size_ = 0;
    uint32_t n_expert_ = 0;
    uint32_t n_expert_used_ = 0;
    uint32_t n_slots_ = 0;
    uint32_t n_cache_slots_ = 0;
    bool prefetch_enabled_ = false;
    uint64_t next_ticket_id_ = 1;
    std::unique_ptr<llama_moe_prefetch_queue> prefetch_queue_;
    std::optional<prefetch_in_flight> prefetch_in_flight_;
    uint64_t prediction_epoch_ = 0;
    std::vector<uint8_t> predicted_experts_;
    llama_moe_bank_pipeline bank_pipeline_;
    mutable std::mutex mutex_;
    llama_moe_demand_metrics metrics_;
};
