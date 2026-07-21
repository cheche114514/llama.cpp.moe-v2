#include "llama-moe-eamc.h"
#include "llama-moe-demand.h"

#include <cmath>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition) {
    if (!condition) {
        std::abort();
    }
}

void require_near(double actual, double expected, double tolerance = 1e-6) {
    require(std::abs(actual - expected) <= tolerance);
}

void require_throws(const std::function<void()> & function) {
    bool threw = false;
    try {
        function();
    } catch (const std::exception &) {
        threw = true;
    }
    require(threw);
}

void test_dimensions_and_cosine() {
    require_throws([] { llama_moe_eamc_corpus(0, 4, 2, 2); });
    require_throws([] { llama_moe_eamc_corpus(2, 0, 2, 2); });
    require_throws([] { llama_moe_eamc_corpus(2, 4, 1, 1); });
    require_throws([] { llama_moe_eamc_corpus(2, 4, 2, 3); });

    const std::vector<uint64_t> lhs = {1, 0, 0, 0, 0, 1, 0, 0};
    const std::vector<uint64_t> rhs = {1, 0, 0, 0, 1, 0, 0, 0};
    require_near(llama_moe_eamc_corpus::cosine_similarity(lhs, rhs, nullptr, 4), 0.5);
    const std::vector<uint64_t> first_row_only = {1, 0};
    require_near(llama_moe_eamc_corpus::cosine_similarity(lhs, rhs, &first_row_only, 4), 1.0);
}

void test_request_lifecycle_and_phase_isolation() {
    llama_moe_eamc_corpus corpus(2, 4, 4, 2);
    llama_moe_eamc_request request(corpus);
    require_throws([&] { request.end(); });
    request.begin();
    require_throws([&] { request.begin(); });
    llama_moe_eamc_request competing(corpus);
    require_throws([&] { competing.begin(); });

    const auto before = corpus.metrics();
    require(request.observe_and_score(
        LLAMA_MOE_ACTIVATION_PHASE_PREFILL, 0, {0, 1, 2, 3}, 2, 2).empty());
    require(request.counts() == std::vector<uint64_t>(8));
    require(request.tokens_per_layer() == std::vector<uint64_t>(2));
    require(corpus.metrics().corpus_queries == before.corpus_queries);
    require(corpus.metrics().corpus_appends == before.corpus_appends);

    require(request.observe_and_score(
        LLAMA_MOE_ACTIVATION_PHASE_DECODE, 0, {1, 1}, 2, 1).empty());
    require(request.observe_and_score(
        LLAMA_MOE_ACTIVATION_PHASE_DECODE, 1, {2, 3}, 2, 1).empty());
    require(request.observe_and_score(
        LLAMA_MOE_ACTIVATION_PHASE_DECODE, 0, {0, 1}, 2, 1).empty());
    require(request.observe_and_score(
        LLAMA_MOE_ACTIVATION_PHASE_DECODE, 1, {2, 2}, 2, 1).empty());
    require(request.decode_tokens() == 2);
    require(request.counts() == std::vector<uint64_t>({1, 3, 0, 0, 0, 0, 3, 1}));
    require(request.tokens_per_layer() == std::vector<uint64_t>({2, 2}));
    require(request.end());
    require(corpus.size() == 1);
    require(corpus.entry_counts(1) == request.counts());

    request.begin();
    request.cancel();
    require(corpus.size() == 1);
}

void test_batch_rejection() {
    llama_moe_eamc_corpus corpus(2, 4, 4, 2);
    llama_moe_eamc_request request(corpus);
    request.begin();
    require_throws([&] {
        request.observe_and_score(
            LLAMA_MOE_ACTIVATION_PHASE_DECODE, 0, {0, 1, 2, 3}, 2, 2);
    });
    require(corpus.metrics().batch_rejections == 1);
    require(request.counts() == std::vector<uint64_t>(8));
    request.cancel();
}

void test_neighbor_aggregation_normalization_and_proximity() {
    llama_moe_eamc_corpus corpus(2, 4, 4, 2);
    corpus.insert({4, 0, 0, 0, 0, 1, 3, 0});
    corpus.insert({3, 1, 0, 0, 0, 3, 1, 0});
    corpus.insert({0, 0, 4, 0, 0, 0, 0, 4});

    const std::vector<uint64_t> partial = {1, 0, 0, 0, 0, 0, 0, 0};
    const std::vector<uint64_t> observed = {1, 0};
    const auto prediction = corpus.predict(partial, observed);
    require(prediction.neighbor_ids == std::vector<uint64_t>({1, 2}));
    for (uint32_t layer = 0; layer < 2; ++layer) {
        double row_sum = 0.0;
        for (uint32_t expert = 0; expert < 4; ++expert) {
            row_sum += prediction.probabilities[layer * 4 + expert];
        }
        require_near(row_sum, 1.0);
    }
    const auto near = corpus.apply_layer_proximity(prediction, 0, 0);
    const auto far = corpus.apply_layer_proximity(prediction, 0, 1);
    require_near(near[0], prediction.probabilities[0]);
    require_near(far[0], prediction.probabilities[4] * 0.5);

    const auto metrics = corpus.metrics();
    require(metrics.corpus_queries == 1);
    require(metrics.neighbor_aggregations == 1);
    require(metrics.row_normalizations == 2);
    require(metrics.layer_proximity_applications == 2);
    require(metrics.prefetch_tasks == 0);
    require(metrics.sidecar_writes == 0);
}

void test_zero_similarity_is_not_a_neighbor() {
    llama_moe_eamc_corpus corpus(1, 4, 2, 2);
    corpus.insert({0, 0, 4, 0});
    corpus.insert({0, 0, 0, 4});
    const auto prediction = corpus.predict({1, 0, 0, 0}, {1});
    require(prediction.neighbor_ids.empty());
    require(prediction.probabilities == std::vector<float>(4));
    require(corpus.metrics().neighbor_aggregations == 0);
    require(corpus.metrics().row_normalizations == 0);
}

void test_most_similar_replacement() {
    llama_moe_eamc_corpus corpus(1, 4, 2, 2);
    corpus.insert({5, 0, 0, 0});
    corpus.insert({0, 0, 5, 0});
    require(corpus.request_ids() == std::vector<uint64_t>({1, 2}));

    const uint64_t replaced = corpus.insert({4, 1, 0, 0});
    require(replaced == 1);
    require(corpus.request_ids() == std::vector<uint64_t>({3, 2}));
    require_throws([&] { corpus.entry_counts(1); });
    require(corpus.entry_counts(2) == std::vector<uint64_t>({0, 0, 5, 0}));
    require(corpus.entry_counts(3) == std::vector<uint64_t>({4, 1, 0, 0}));
    require(corpus.metrics().similar_replacements == 1);
}

void test_request_prediction_drives_only_lru_victim() {
    llama_moe_eamc_corpus corpus(1, 4, 4, 2);
    corpus.insert({1, 9, 0, 0});
    corpus.insert({2, 8, 0, 0});

    llama_moe_eamc_request request(corpus);
    request.begin();
    const auto priorities = request.observe_and_score(
        LLAMA_MOE_ACTIVATION_PHASE_DECODE, 0, {1, 0}, 2, 1);
    require(priorities.size() == 4 && priorities[1] > priorities[0]);

    llama_moe_lru_slot_cache cache(4, 2);
    auto first = cache.commit(cache.plan({0, 1}), 1);
    require(cache.complete(first) && cache.release(first));
    auto touch = cache.commit(cache.plan({0}), 2);
    require(cache.complete(touch) && cache.release(touch));

    const auto lru = cache.plan({2});
    const auto eamc = cache.plan({2}, &priorities);
    require(lru.loads[0].evicted_expert == 1);
    require(eamc.loads[0].evicted_expert == 0);
    require(eamc.required == lru.required && eamc.misses == lru.misses && eamc.evictions == lru.evictions);
    request.record_victim_selections(eamc.evictions);
    require(corpus.metrics().victim_selections == 1);
    require(corpus.metrics().layer_proximity_applications == 1);
    require(corpus.metrics().prefetch_tasks == 0);
    request.cancel();
}

} // namespace

int main() {
    test_dimensions_and_cosine();
    test_request_lifecycle_and_phase_isolation();
    test_batch_rejection();
    test_neighbor_aggregation_normalization_and_proximity();
    test_zero_similarity_is_not_a_neighbor();
    test_most_similar_replacement();
    test_request_prediction_drives_only_lru_victim();
    return 0;
}
