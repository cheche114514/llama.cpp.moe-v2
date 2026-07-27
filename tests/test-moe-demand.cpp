#include "llama-moe-demand.h"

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

void require_throws(const std::function<void()> & function) {
    bool threw = false;
    try {
        function();
    } catch (const std::exception &) {
        threw = true;
    }
    require(threw);
}

llama_moe_slot_ticket load_and_release(
        llama_moe_lru_slot_cache & cache,
        const std::vector<int32_t> & ids,
        uint64_t ticket_id) {
    const auto ticket = cache.commit(cache.plan(ids), ticket_id);
    require(cache.complete(ticket));
    require(cache.release(ticket));
    return ticket;
}

void test_dimensions_and_capacity() {
    require_throws([] { llama_moe_lru_slot_cache(0, 1); });
    require_throws([] { llama_moe_lru_slot_cache(4, 0); });
    require_throws([] { llama_moe_lru_slot_cache(4, 5); });

    llama_moe_lru_slot_cache cache(4, 2);
    require_throws([&] { cache.plan({}); });
    require_throws([&] { cache.plan({-1}); });
    require_throws([&] { cache.plan({4}); });
    require_throws([&] { cache.plan({0, 1, 2}); });
    require(cache.version() == 0);
    for (int32_t slot : cache.page_table()) {
        require(slot == -1);
    }
}

void test_dedup_hits_and_lru() {
    llama_moe_lru_slot_cache cache(5, 2);

    auto first_plan = cache.plan({2, 2, 0});
    require(first_plan.required == std::vector<uint32_t>({2, 0}));
    require(first_plan.hits == 0 && first_plan.misses == 2 && first_plan.evictions == 0);
    require(first_plan.loads[0].slot == 0 && first_plan.loads[0].logical_expert == 2);
    require(first_plan.loads[1].slot == 1 && first_plan.loads[1].logical_expert == 0);
    load_and_release(cache, {2, 2, 0}, 1);

    const auto hit_plan = cache.plan({2});
    require(hit_plan.hits == 1 && hit_plan.misses == 0);
    load_and_release(cache, {2}, 2);

    const auto replace_plan = cache.plan({1});
    require(replace_plan.hits == 0 && replace_plan.misses == 1 && replace_plan.evictions == 1);
    require(replace_plan.loads[0].evicted_expert == 0);
    require(replace_plan.loads[0].slot == 1);
    load_and_release(cache, {1}, 3);

    require(cache.page_table()[0] == -1);
    require(cache.page_table()[1] == 1);
    require(cache.page_table()[2] == 0);
}

void test_ticket_generation_and_refcount() {
    llama_moe_lru_slot_cache cache(3, 1);
    const auto first = cache.commit(cache.plan({0}), 1);
    require(cache.complete(first));

    require_throws([&] { cache.plan({1}); });
    require(cache.release(first));

    const auto second = cache.commit(cache.plan({1}), 2);
    require(!cache.complete(first));
    require(!cache.release(first));
    require(cache.complete(second));
    require(cache.release(second));
    require(cache.page_table()[0] == -1);
    require(cache.page_table()[1] == 0);
}

void test_failed_plan_is_not_published() {
    llama_moe_lru_slot_cache cache(4, 2);
    const auto abandoned = cache.plan({0, 1});
    require(abandoned.page_table_after[0] == 0);
    require(cache.version() == 0);
    require(cache.page_table()[0] == -1);

    const auto committed = cache.commit(cache.plan({2}), 1);
    require(cache.version() == 1);
    require_throws([&] { cache.commit(abandoned, 2); });
    require(cache.complete(committed));
    require(cache.release(committed));
    require(cache.page_table()[2] == 0);
}

void test_full_capacity_uses_identity_slots() {
    llama_moe_lru_slot_cache cache(4, 4);
    const auto plan = cache.plan({3, 1});
    require(plan.loads.size() == 2);
    require(plan.loads[0].logical_expert == 3 && plan.loads[0].slot == 3);
    require(plan.loads[1].logical_expert == 1 && plan.loads[1].slot == 1);
}

void test_shared_cache_uses_both_physical_halves() {
    llama_moe_lru_slot_cache cache(256, 96);
    std::vector<int32_t> first_half;
    std::vector<int32_t> second_half;
    for (int32_t expert = 0; expert < 48; ++expert) {
        first_half.push_back(expert);
        second_half.push_back(expert + 48);
    }
    load_and_release(cache, first_half, 1);
    load_and_release(cache, second_half, 2);

    const auto hits = cache.plan({0, 95});
    require(hits.hits == 2 && hits.misses == 0 && hits.loads.empty());
    require(hits.page_table_after[0] >= 0 && hits.page_table_after[0] < 48);
    require(hits.page_table_after[95] >= 48 && hits.page_table_after[95] < 96);
}

void test_concurrent_wave_tickets_protect_shared_slots() {
    llama_moe_lru_slot_cache cache(6, 4);
    const auto first = cache.commit(cache.plan({0, 1}), 1);
    require(cache.complete(first));
    const auto second = cache.commit(cache.plan({2, 3}), 2);
    require(cache.complete(second));

    require_throws([&] { cache.plan({4}); });
    require(cache.release(first));
    const auto replacement = cache.plan({4});
    require(replacement.loads.size() == 1);
    require(replacement.loads[0].slot < 2);
    require(replacement.loads[0].evicted_expert == 0);
    const auto third = cache.commit(replacement, 3);
    require(cache.complete(third));
    require(cache.release(third));
    require(cache.release(second));
}

void test_aborted_transfer_invalidates_only_pending_loads() {
    llama_moe_lru_slot_cache cache(4, 2);
    load_and_release(cache, {0}, 1);
    const auto ticket = cache.commit(cache.plan({0, 1}), 2);
    require(cache.slots()[(size_t) cache.page_table()[0]].state == llama_moe_slot_state::pinned);
    const int32_t pending_slot = cache.page_table()[1];
    require(pending_slot >= 0);
    require(cache.abort(ticket));
    require(cache.page_table()[0] >= 0);
    require(cache.slots()[(size_t) cache.page_table()[0]].state == llama_moe_slot_state::resident);
    require(cache.page_table()[1] == -1);
    require(cache.slots()[(size_t) pending_slot].state == llama_moe_slot_state::empty);
    require(!cache.complete(ticket));
}

void test_eamc_priority_changes_only_victim_choice() {
    llama_moe_lru_slot_cache cache(4, 2);
    load_and_release(cache, {0, 1}, 1);
    load_and_release(cache, {0}, 2);

    const auto lru = cache.plan({2});
    require(lru.loads.size() == 1 && lru.loads[0].evicted_expert == 1);

    const std::vector<float> priorities = {0.0f, 0.9f, 0.0f, 0.0f};
    const auto eamc = cache.plan({2}, &priorities);
    require(eamc.required == lru.required);
    require(eamc.hits == lru.hits && eamc.misses == lru.misses && eamc.evictions == lru.evictions);
    require(eamc.loads.size() == 1 && eamc.loads[0].evicted_expert == 0);
    require(cache.version() == 2);

    const std::vector<float> too_short = {0.0f};
    require_throws([&] { cache.plan({2}, &too_short); });
    const std::vector<float> invalid = {0.0f, -1.0f, 0.0f, 0.0f};
    require_throws([&] { cache.plan({2}, &invalid); });
}

void test_speculative_admission_is_unpinned_and_generation_safe() {
    llama_moe_lru_slot_cache cache(4, 1);
    const auto plan = cache.plan_prefetch(2);
    require(plan.required == std::vector<uint32_t>({2}));
    require(plan.misses == 1 && plan.loads.size() == 1);
    const auto first = cache.commit_prefetch(plan);
    require(cache.slots()[0].logical_expert == 2);
    require(cache.slots()[0].references == 0);
    require(cache.slots()[0].state == llama_moe_slot_state::h2d_pending);
    require(cache.complete_prefetch(first));
    require(cache.slots()[0].state == llama_moe_slot_state::resident);

    const auto demand = cache.plan({2});
    require(demand.hits == 1 && demand.misses == 0);
    const auto demand_ticket = cache.commit(demand, 1);
    require(cache.complete(demand_ticket));
    require(cache.release(demand_ticket));

    const auto second = cache.commit_prefetch(cache.plan_prefetch(1));
    require(cache.cancel_prefetch(second));
    const auto third = cache.commit_prefetch(cache.plan_prefetch(3));
    require(!cache.complete_prefetch(second));
    require(cache.complete_prefetch(third));
    require(cache.page_table()[1] == -1 && cache.page_table()[3] == 0);
}

void test_wave_planner_preserves_routes() {
    const std::vector<int32_t> ids = {3, 1, 3, 4, 2, 1, 5};
    const auto plan = llama_moe_plan_waves(ids, 6, 2, 3);
    require(plan.active_experts == std::vector<uint32_t>({3, 1, 4, 2, 5}));
    require(plan.waves == std::vector<std::vector<uint32_t>>({{3, 1}, {4, 2}, {5}}));
    require(plan.route_indices == std::vector<std::vector<uint32_t>>({{0, 1, 2, 5}, {3, 4}, {6}}));
    require(plan.route_counts == std::vector<uint64_t>({4, 2, 1}));

    uint64_t total_routes = 0;
    for (uint64_t routes : plan.route_counts) {
        total_routes += routes;
    }
    require(total_routes == ids.size());
    require_throws([&] { llama_moe_plan_waves(ids, 6, 2, 2); });
    require_throws([] { llama_moe_plan_waves({}, 6, 2, 3); });
    require_throws([] { llama_moe_plan_waves({6}, 6, 2, 3); });
}

void test_wave_route_packing() {
    constexpr uint32_t n_expert_used = 2;
    constexpr uint32_t n_wave_slots = 2;
    constexpr uint32_t n_physical_slots = 4;
    const std::vector<int32_t> ids = {3, 1, 3, 4, 2, 1, 5, 4};
    const auto plan = llama_moe_plan_waves(ids, 6, n_wave_slots, 3);
    std::vector<uint32_t> reconstructed(ids.size());

    for (uint32_t wave = 0; wave < plan.max_waves; ++wave) {
        std::vector<int32_t> page_table(6, -1);
        if (wave < plan.waves.size()) {
            for (size_t slot = 0; slot < plan.waves[wave].size(); ++slot) {
                page_table[plan.waves[wave][slot]] = (int32_t) ((wave + 2 * slot) % n_physical_slots);
            }
        }
        const auto packed = llama_moe_pack_wave_routes(
            ids, plan, page_table, n_expert_used, n_physical_slots, wave);
        require(packed.route_indices.size() == ids.size());
        require(packed.token_indices.size() == ids.size() / n_expert_used);
        require(packed.physical_slots.size() == ids.size());
        require(packed.presence.size() == ids.size());

        for (size_t token = 0; token < packed.token_indices.size(); ++token) {
            require(packed.token_indices[token] >= 0 &&
                (size_t) packed.token_indices[token] < ids.size() / n_expert_used);
            std::vector<uint8_t> used(n_physical_slots);
            for (size_t route = 0; route < n_expert_used; ++route) {
                const size_t packed_index = token * n_expert_used + route;
                const int32_t physical = packed.physical_slots[packed_index];
                require(physical >= 0 && (uint32_t) physical < n_physical_slots && !used[(size_t) physical]);
                used[(size_t) physical] = 1;
                if (packed.presence[packed_index] == 1.0f) {
                    const int32_t original = packed.route_indices[packed_index];
                    require(original >= 0 && (size_t) original < ids.size());
                    reconstructed[(size_t) original]++;
                } else {
                    require(packed.presence[packed_index] == 0.0f);
                }
            }
        }
    }
    require(reconstructed == std::vector<uint32_t>(ids.size(), 1));

    require_throws([&] {
        llama_moe_pack_wave_routes(ids, plan, std::vector<int32_t>(6, -1),
            n_expert_used, 1, 0);
    });
}

void test_bank_pipeline_ordering_and_faults() {
    llama_moe_bank_pipeline pipeline;
    const auto first = pipeline.begin(3, 0, 0);
    require(first.generation == 1 && pipeline.phase(0) == llama_moe_bank_phase::transfer_pending);
    require_throws([&] { pipeline.begin(4, 0, 1); });
    require(!pipeline.mark_compute_queued(first));
    require(pipeline.mark_transfer_ready(first));
    require_throws([&] { pipeline.begin(4, 0, 1); });
    require(!pipeline.mark_transfer_ready(first));
    require(pipeline.mark_compute_queued(first));
    require(pipeline.has_compute_ticket(0));
    require_throws([&] { pipeline.begin(4, 0, 2); });
    require(pipeline.retire(first));
    require(!pipeline.retire(first));
    require(pipeline.phase(0) == llama_moe_bank_phase::idle);

    const auto second = pipeline.begin(4, 0, 2);
    require(second.generation == 2 && second.layer == 4 && second.wave == 2);
    require(!pipeline.mark_transfer_ready(first));
    require(pipeline.cancel(second));
    require(pipeline.phase(0) == llama_moe_bank_phase::idle);

    const auto failed = pipeline.begin(5, 1, 0);
    require(!pipeline.cancel(first));
    require(pipeline.cancel(failed));
    require(pipeline.phase(1) == llama_moe_bank_phase::idle);
    require_throws([&] { pipeline.begin(6, 2, 0); });
}

void test_metric_conservation() {
    llama_moe_demand_metrics metrics;
    metrics.required_experts = 10;
    metrics.cache_hits = 6;
    metrics.cache_misses = 4;
    metrics.wave_active_experts = 10;
    metrics.evictions = 3;
    metrics.h2d_bytes = 4096;
    metrics.miss_h2d_bytes = 4096;
    metrics.lookahead_h2d_bytes = 1024;
    metrics.wave_boundaries = 7;
    metrics.transfer_ready_waits = 7;
    metrics.compute_tickets = 7;
    metrics.compute_done_waits = 5;
    metrics.bank_reuses = 5;
    metrics.staging_wait_us = 19;
    metrics.demand_stall_us = 19;
    require(llama_moe_demand_metrics_conserved(metrics));

    auto broken = metrics;
    broken.cache_misses++;
    require(!llama_moe_demand_metrics_conserved(broken));
    broken = metrics;
    broken.miss_h2d_bytes--;
    require(!llama_moe_demand_metrics_conserved(broken));
    broken = metrics;
    broken.bank_reuses--;
    require(!llama_moe_demand_metrics_conserved(broken));
    broken = metrics;
    broken.demand_stall_us++;
    require(!llama_moe_demand_metrics_conserved(broken));
}

} // namespace

int main() {
    test_dimensions_and_capacity();
    test_dedup_hits_and_lru();
    test_ticket_generation_and_refcount();
    test_failed_plan_is_not_published();
    test_full_capacity_uses_identity_slots();
    test_shared_cache_uses_both_physical_halves();
    test_concurrent_wave_tickets_protect_shared_slots();
    test_aborted_transfer_invalidates_only_pending_loads();
    test_eamc_priority_changes_only_victim_choice();
    test_speculative_admission_is_unpinned_and_generation_safe();
    test_wave_planner_preserves_routes();
    test_wave_route_packing();
    test_bank_pipeline_ordering_and_faults();
    test_metric_conservation();
    return 0;
}
