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
    const auto priorities = corpus.apply_layer_proximity(prediction, 0);
    require_near(priorities[0], prediction.probabilities[0]);
    require_near(priorities[4], prediction.probabilities[4] * 0.5);

    const auto metrics = corpus.metrics();
    require(metrics.corpus_queries == 1);
    require(metrics.neighbor_aggregations == 1);
    require(metrics.row_normalizations == 2);
    require(metrics.layer_proximity_applications == 1);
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

llama_moe_prefetch_task task(
        uint64_t epoch,
        uint32_t source,
        uint32_t target,
        uint32_t expert,
        float priority,
        llama_moe_prefetch_class task_class = llama_moe_prefetch_class::speculative) {
    return {task_class, epoch, 1, 0, source, target, expert, priority, priority};
}

void test_prefetch_queue_priority_coalescing_and_cancellation() {
    require_throws([] { llama_moe_prefetch_queue(0); });
    llama_moe_prefetch_queue queue(3);
    require(queue.submit(task(1, 0, 3, 2, 0.25f)) == llama_moe_prefetch_submit_result::inserted);
    require(queue.submit(task(1, 0, 1, 1, 0.5f)) == llama_moe_prefetch_submit_result::inserted);
    require(queue.submit(task(1, 0, 2, 3, 0.01f, llama_moe_prefetch_class::demand)) ==
        llama_moe_prefetch_submit_result::inserted);
    require(queue.submit(task(1, 0, 1, 1, 0.75f)) == llama_moe_prefetch_submit_result::coalesced);
    require(queue.size() == 3 && queue.contains(1, 1, 1));

    const auto demand = queue.pop(1, 0);
    require(demand && demand->task_class == llama_moe_prefetch_class::demand && demand->logical_expert == 3);
    const auto near = queue.pop(1, 0);
    require(near && near->target_layer == 1 && near->logical_expert == 1);

    require(queue.submit(task(2, 0, 2, 0, 0.9f)) == llama_moe_prefetch_submit_result::inserted);
    require(queue.cancel_stale(1, 3) == 2);
    require(queue.size() == 0);
    const auto metrics = queue.metrics();
    require(metrics.inserted == 4 && metrics.coalesced == 1 && metrics.popped == 2);
    require(metrics.canceled == 2 && metrics.peak_size == 3);
    require_throws([&] { queue.submit(task(0, 0, 1, 0, 1.0f)); });
    require_throws([&] { queue.submit(task(1, 1, 1, 0, 1.0f)); });

    llama_moe_prefetch_queue bounded(2);
    require(bounded.submit(task(3, 0, 3, 0, 0.1f)) == llama_moe_prefetch_submit_result::inserted);
    require(bounded.submit(task(3, 0, 2, 1, 0.2f)) == llama_moe_prefetch_submit_result::inserted);
    require(bounded.submit(task(3, 0, 1, 2, 0.9f)) == llama_moe_prefetch_submit_result::replaced);
    require(!bounded.contains(3, 3, 0) && bounded.contains(3, 1, 2));
    require(bounded.submit(task(3, 0, 4, 3, 0.01f)) == llama_moe_prefetch_submit_result::rejected);
    require(bounded.cancel_epoch(3) == 2 && bounded.size() == 0);

    llama_moe_prefetch_queue generations(4);
    require(generations.submit(task(4, 0, 3, 0, 0.4f)) == llama_moe_prefetch_submit_result::inserted);
    require(generations.submit(task(4, 0, 3, 1, 0.3f)) == llama_moe_prefetch_submit_result::inserted);
    require(generations.cancel_superseded(4, 3, 2, {1}) == 1);
    require(!generations.contains(4, 3, 0) && generations.contains(4, 3, 1));
    require_throws([&] { generations.cancel_superseded(0, 3, 2, {}); });
}

void test_prediction_creates_future_multilayer_tasks_once() {
    llama_moe_eamc_corpus corpus(3, 4, 4, 2, 2, 2);
    corpus.insert({4, 0, 0, 0, 0, 3, 1, 0, 0, 0, 1, 3});
    corpus.insert({3, 1, 0, 0, 0, 2, 2, 0, 0, 1, 0, 3});

    llama_moe_eamc_request request(corpus);
    request.begin();
    const auto decision = request.observe_and_predict(
        LLAMA_MOE_ACTIVATION_PHASE_DECODE, 0, {0, 1}, 2, 1);
    require(decision.has_neighbors);
    require(decision.victim_priorities.size() == 4);
    require(decision.prefetch_tasks.size() == 4);
    require(decision.prefetch_tasks[0].target_layer == 1);
    require(decision.prefetch_tasks[2].target_layer == 2);
    require(decision.prefetch_tasks[0].priority > decision.prefetch_tasks[2].priority);
    for (const auto & predicted : decision.prefetch_tasks) {
        require(predicted.request_epoch == request.epoch());
        require(predicted.target_layer > predicted.source_layer);
    }

    const auto before_prefill = corpus.metrics();
    const auto prefill = request.observe_and_predict(
        LLAMA_MOE_ACTIVATION_PHASE_PREFILL, 0, {0, 1, 2, 3}, 2, 2);
    require(!prefill.has_neighbors && prefill.prefetch_tasks.empty());
    const auto metrics = corpus.metrics();
    require(metrics.corpus_queries == 1);
    require(metrics.neighbor_aggregations == 1);
    require(metrics.row_normalizations == 3);
    require(metrics.layer_proximity_applications == 1);
    require(metrics.prefetch_tasks == 4);
    require(metrics.prefetch_tasks == before_prefill.prefetch_tasks);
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
    test_prefetch_queue_priority_coalescing_and_cancellation();
    test_prediction_creates_future_multilayer_tasks_once();
    return 0;
}
