#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

struct llama_moe_eamc_prediction {
    std::vector<float> probabilities;
    std::vector<uint64_t> neighbor_ids;
    std::vector<double> neighbor_similarities;
};

enum class llama_moe_prefetch_class : uint8_t {
    speculative,
    demand,
};

struct llama_moe_prefetch_task {
    llama_moe_prefetch_class task_class = llama_moe_prefetch_class::speculative;
    uint64_t request_epoch = 0;
    uint64_t prediction_generation = 0;
    uint64_t sequence = 0;
    uint32_t source_layer = 0;
    uint32_t target_layer = 0;
    uint32_t logical_expert = 0;
    float probability = 0.0f;
    float priority = 0.0f;
};

enum class llama_moe_prefetch_submit_result : uint8_t {
    inserted,
    replaced,
    coalesced,
    rejected,
};

struct llama_moe_prefetch_queue_metrics {
    uint64_t inserted = 0;
    uint64_t coalesced = 0;
    uint64_t rejected = 0;
    uint64_t canceled = 0;
    uint64_t popped = 0;
    uint32_t peak_size = 0;
};

class llama_moe_prefetch_queue {
public:
    explicit llama_moe_prefetch_queue(size_t capacity);

    llama_moe_prefetch_submit_result submit(llama_moe_prefetch_task task);
    std::optional<llama_moe_prefetch_task> pop(uint64_t request_epoch, uint32_t current_layer);
    uint64_t cancel_stale(uint64_t request_epoch, uint32_t current_layer);
    uint64_t cancel_superseded(
            uint64_t request_epoch,
            uint32_t target_layer,
            uint64_t prediction_generation,
            const std::vector<uint32_t> & retained_experts);
    uint64_t cancel_epoch(uint64_t request_epoch);

    size_t size() const;
    size_t capacity() const;
    bool contains(uint64_t request_epoch, uint32_t target_layer, uint32_t logical_expert) const;
    llama_moe_prefetch_queue_metrics metrics() const;

private:
    bool higher_priority(const llama_moe_prefetch_task & lhs, const llama_moe_prefetch_task & rhs) const;
    bool same_key(const llama_moe_prefetch_task & lhs, const llama_moe_prefetch_task & rhs) const;

    size_t capacity_ = 0;
    uint64_t next_sequence_ = 1;
    std::vector<llama_moe_prefetch_task> tasks_;
    llama_moe_prefetch_queue_metrics metrics_;
};

struct llama_moe_eamc_decision {
    bool has_neighbors = false;
    std::vector<float> victim_priorities;
    std::vector<llama_moe_prefetch_task> prefetch_tasks;
};

struct llama_moe_prefetch_runtime_delta {
    uint64_t enqueued = 0;
    uint64_t coalesced = 0;
    uint64_t canceled = 0;
    uint64_t submitted = 0;
    uint64_t completed = 0;
    uint64_t hits = 0;
    uint64_t late = 0;
    uint64_t prediction_candidates = 0;
    uint64_t prediction_true_positives = 0;
    uint64_t demand_experts = 0;
    uint64_t h2d_bytes = 0;
    uint64_t useful_bytes = 0;
    uint64_t wasted_bytes = 0;
    uint32_t queue_peak = 0;
    uint32_t in_flight_peak = 0;
};

class llama_moe_eamc_corpus {
public:
    llama_moe_eamc_corpus(
            uint32_t n_layer,
            uint32_t n_expert,
            uint32_t capacity,
            uint32_t n_neighbors,
            uint32_t prefetch_layers = 0,
            uint32_t prefetch_experts = 0);

    llama_moe_eamc_prediction predict(
            const std::vector<uint64_t> & partial_counts,
            const std::vector<uint64_t> & tokens_per_layer);

    std::vector<float> apply_layer_proximity(
            const llama_moe_eamc_prediction & prediction,
            uint32_t current_layer);

    uint64_t insert(const std::vector<uint64_t> & complete_counts);
    void record_decode_observation();
    void record_victim_selections(uint64_t count);
    void record_batch_rejection();
    void record_prefetch_tasks(uint64_t count);
    void record_prefetch_runtime(const llama_moe_prefetch_runtime_delta & delta);
    uint64_t acquire_request();
    void release_request();

    uint32_t n_layer() const;
    uint32_t n_expert() const;
    uint32_t capacity() const;
    uint32_t prefetch_layers() const;
    uint32_t prefetch_experts() const;
    size_t size() const;
    std::vector<uint64_t> request_ids() const;
    std::vector<uint64_t> entry_counts(uint64_t request_id) const;
    llama_moe_eamc_metrics metrics() const;

    static double cosine_similarity(
            const std::vector<uint64_t> & lhs,
            const std::vector<uint64_t> & rhs,
            const std::vector<uint64_t> * tokens_per_layer,
            uint32_t n_expert);

private:
    struct entry {
        uint64_t request_id = 0;
        std::vector<uint64_t> counts;
        double norm = 0.0;
    };

    uint32_t n_layer_ = 0;
    uint32_t n_expert_ = 0;
    uint32_t capacity_ = 0;
    uint32_t n_neighbors_ = 0;
    uint32_t prefetch_layers_ = 0;
    uint32_t prefetch_experts_ = 0;
    uint64_t next_request_id_ = 1;
    uint64_t next_request_epoch_ = 1;
    std::vector<entry> entries_;
    bool request_active_ = false;
    mutable std::mutex mutex_;
    llama_moe_eamc_metrics metrics_ = {};
};

class llama_moe_eamc_request {
public:
    explicit llama_moe_eamc_request(llama_moe_eamc_corpus & corpus);
    ~llama_moe_eamc_request();

    void begin();
    bool end();
    void cancel();
    bool active() const;

    void set_phase(llama_moe_activation_phase phase);
    llama_moe_activation_phase resolve_phase(uint32_t n_tokens) const;

    std::vector<float> observe_and_score(
            llama_moe_activation_phase phase,
            uint32_t layer,
            const std::vector<int32_t> & logical_ids,
            uint32_t n_expert_used,
            uint32_t n_tokens);

    llama_moe_eamc_decision observe_and_predict(
            llama_moe_activation_phase phase,
            uint32_t layer,
            const std::vector<int32_t> & logical_ids,
            uint32_t n_expert_used,
            uint32_t n_tokens);

    void record_victim_selections(uint64_t count);
    void record_prefetch_runtime(const llama_moe_prefetch_runtime_delta & delta);

    const std::vector<uint64_t> & counts() const;
    const std::vector<uint64_t> & tokens_per_layer() const;
    uint64_t decode_tokens() const;
    uint64_t epoch() const;

private:
    llama_moe_eamc_corpus & corpus_;
    llama_moe_activation_phase phase_ = LLAMA_MOE_ACTIVATION_PHASE_AUTO;
    bool active_ = false;
    uint64_t decode_tokens_ = 0;
    uint64_t epoch_ = 0;
    uint64_t prediction_generation_ = 0;
    std::vector<uint64_t> counts_;
    std::vector<uint64_t> tokens_per_layer_;
};
