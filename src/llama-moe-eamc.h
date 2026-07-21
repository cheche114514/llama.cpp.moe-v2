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

class llama_moe_eamc_corpus {
public:
    llama_moe_eamc_corpus(
            uint32_t n_layer,
            uint32_t n_expert,
            uint32_t capacity,
            uint32_t n_neighbors);

    llama_moe_eamc_prediction predict(
            const std::vector<uint64_t> & partial_counts,
            const std::vector<uint64_t> & tokens_per_layer);

    std::vector<float> apply_layer_proximity(
            const llama_moe_eamc_prediction & prediction,
            uint32_t current_layer,
            uint32_t target_layer);

    uint64_t insert(const std::vector<uint64_t> & complete_counts);
    void record_decode_observation();
    void record_victim_selections(uint64_t count);
    void record_batch_rejection();
    void acquire_request();
    void release_request();

    uint32_t n_layer() const;
    uint32_t n_expert() const;
    uint32_t capacity() const;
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
    uint64_t next_request_id_ = 1;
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

    void record_victim_selections(uint64_t count);

    const std::vector<uint64_t> & counts() const;
    const std::vector<uint64_t> & tokens_per_layer() const;
    uint64_t decode_tokens() const;

private:
    llama_moe_eamc_corpus & corpus_;
    llama_moe_activation_phase phase_ = LLAMA_MOE_ACTIVATION_PHASE_AUTO;
    bool active_ = false;
    uint64_t decode_tokens_ = 0;
    std::vector<uint64_t> counts_;
    std::vector<uint64_t> tokens_per_layer_;
};
