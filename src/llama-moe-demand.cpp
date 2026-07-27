#include "llama-moe-demand.h"

#include "llama-moe-eamc.h"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {

ggml_tensor * create_slot_tensor(
        ggml_context * ctx,
        const ggml_tensor * source,
        uint32_t n_expert,
        uint32_t n_slots,
        const std::string & name) {
    if (source == nullptr || source->ne[2] != n_expert || source->ne[3] != 1) {
        throw std::runtime_error("invalid demand MoE source tensor shape");
    }
    ggml_tensor * result = ggml_new_tensor_3d(ctx, source->type, source->ne[0], source->ne[1], n_slots);
    ggml_set_name(result, name.c_str());
    return result;
}

void validate_source_tensor(const ggml_tensor * source, const llama_moe_store_entry & entry) {
    if (source == nullptr || source->type != entry.type || entry.n_dims != 3 ||
            entry.tensor_name != ggml_get_name(source)) {
        throw std::runtime_error("demand MoE source tensor identity does not match manifest");
    }
    for (size_t dim = 0; dim < GGML_MAX_DIMS; ++dim) {
        if ((uint64_t) source->ne[dim] != entry.ne[dim] || (uint64_t) source->nb[dim] != entry.nb[dim]) {
            throw std::runtime_error("demand MoE source tensor layout does not match manifest");
        }
    }
}

bool records_match(
        const std::vector<llama_moe_slot_record> & slots,
        const llama_moe_slot_ticket & ticket) {
    for (const auto & ref : ticket.refs) {
        if (ref.slot >= slots.size() || slots[ref.slot].generation != ref.generation ||
                slots[ref.slot].logical_expert < 0 || slots[ref.slot].references == 0) {
            return false;
        }
    }
    return true;
}

} // namespace

bool llama_moe_demand_metrics_conserved(const llama_moe_demand_metrics & metrics) {
    return metrics.required_experts == metrics.cache_hits + metrics.cache_misses &&
        metrics.required_experts == metrics.wave_active_experts &&
        metrics.miss_h2d_bytes == metrics.h2d_bytes &&
        metrics.lookahead_h2d_bytes <= metrics.h2d_bytes &&
        metrics.evictions <= metrics.cache_misses &&
        metrics.transfer_ready_waits == metrics.wave_boundaries &&
        metrics.compute_tickets == metrics.wave_boundaries &&
        metrics.compute_done_waits == metrics.bank_reuses &&
        metrics.demand_stall_us == metrics.staging_wait_us;
}

llama_moe_bank_ticket llama_moe_bank_pipeline::begin(uint32_t layer, uint32_t bank, int32_t wave) {
    if (bank >= banks_.size() || wave < 0) {
        throw std::invalid_argument("invalid MoE bank transfer ticket");
    }
    auto & state = banks_[bank];
    if (state.phase != llama_moe_bank_phase::idle) {
        throw std::runtime_error("MoE bank reused before its compute ticket was retired");
    }
    state.ticket = {state.ticket.generation + 1, layer, bank, wave};
    state.phase = llama_moe_bank_phase::transfer_pending;
    return state.ticket;
}

bool llama_moe_bank_pipeline::mark_transfer_ready(const llama_moe_bank_ticket & ticket) {
    if (!matches(ticket, llama_moe_bank_phase::transfer_pending)) {
        return false;
    }
    banks_[ticket.bank].phase = llama_moe_bank_phase::transfer_ready;
    return true;
}

bool llama_moe_bank_pipeline::mark_compute_queued(const llama_moe_bank_ticket & ticket) {
    if (!matches(ticket, llama_moe_bank_phase::transfer_ready)) {
        return false;
    }
    banks_[ticket.bank].phase = llama_moe_bank_phase::compute_queued;
    return true;
}

bool llama_moe_bank_pipeline::retire(const llama_moe_bank_ticket & ticket) {
    if (!matches(ticket, llama_moe_bank_phase::compute_queued)) {
        return false;
    }
    banks_[ticket.bank].phase = llama_moe_bank_phase::idle;
    return true;
}

bool llama_moe_bank_pipeline::cancel(const llama_moe_bank_ticket & ticket) {
    if (ticket.bank >= banks_.size()) {
        return false;
    }
    auto & state = banks_[ticket.bank];
    if (state.ticket.generation != ticket.generation || state.ticket.layer != ticket.layer ||
            state.ticket.wave != ticket.wave || state.phase == llama_moe_bank_phase::compute_queued) {
        return false;
    }
    state.phase = llama_moe_bank_phase::idle;
    return true;
}

bool llama_moe_bank_pipeline::has_compute_ticket(uint32_t bank) const {
    return bank < banks_.size() && banks_[bank].phase == llama_moe_bank_phase::compute_queued;
}

llama_moe_bank_ticket llama_moe_bank_pipeline::current(uint32_t bank) const {
    if (bank >= banks_.size()) {
        throw std::out_of_range("MoE bank is out of range");
    }
    return banks_[bank].ticket;
}

llama_moe_bank_phase llama_moe_bank_pipeline::phase(uint32_t bank) const {
    if (bank >= banks_.size()) {
        throw std::out_of_range("MoE bank is out of range");
    }
    return banks_[bank].phase;
}

bool llama_moe_bank_pipeline::matches(
        const llama_moe_bank_ticket & ticket,
        llama_moe_bank_phase expected) const {
    if (ticket.bank >= banks_.size()) {
        return false;
    }
    const auto & state = banks_[ticket.bank];
    return state.phase == expected && state.ticket.generation == ticket.generation &&
        state.ticket.layer == ticket.layer && state.ticket.bank == ticket.bank && state.ticket.wave == ticket.wave;
}

llama_moe_wave_plan llama_moe_plan_waves(
        const std::vector<int32_t> & logical_ids,
        uint32_t n_expert,
        uint32_t n_slots,
        uint32_t max_waves) {
    if (n_expert == 0 || n_slots == 0 || n_slots > n_expert || max_waves == 0) {
        throw std::invalid_argument("invalid MoE wave dimensions");
    }

    llama_moe_wave_plan result;
    result.max_waves = max_waves;
    std::vector<uint8_t> seen(n_expert);
    for (int32_t logical : logical_ids) {
        if (logical < 0 || (uint32_t) logical >= n_expert) {
            throw std::out_of_range("MoE wave logical expert is out of range");
        }
        if (!seen[(uint32_t) logical]) {
            seen[(uint32_t) logical] = 1;
            result.active_experts.push_back((uint32_t) logical);
        }
    }
    if (result.active_experts.empty()) {
        throw std::invalid_argument("MoE wave planner received no experts");
    }

    const uint32_t actual_waves =
        (uint32_t) ((result.active_experts.size() + n_slots - 1) / n_slots);
    if (actual_waves > max_waves) {
        throw std::length_error("active MoE experts exceed the graph wave capacity");
    }

    result.waves.resize(actual_waves);
    std::vector<uint32_t> expert_wave(n_expert);
    for (size_t i = 0; i < result.active_experts.size(); ++i) {
        const uint32_t wave = (uint32_t) (i / n_slots);
        result.waves[wave].push_back(result.active_experts[i]);
        expert_wave[result.active_experts[i]] = wave;
    }

    result.route_counts.resize(actual_waves);
    result.route_indices.resize(actual_waves);
    for (size_t route = 0; route < logical_ids.size(); ++route) {
        const uint32_t wave = expert_wave[(uint32_t) logical_ids[route]];
        result.route_indices[wave].push_back((uint32_t) route);
        result.route_counts[wave]++;
    }
    return result;
}

llama_moe_packed_routes llama_moe_pack_wave_routes(
        const std::vector<int32_t> & logical_ids,
        const llama_moe_wave_plan & plan,
        const std::vector<int32_t> & page_table,
        uint32_t n_expert_used,
        uint32_t n_physical_slots,
        uint32_t wave_index) {
    if (logical_ids.empty() || n_expert_used == 0 || logical_ids.size() % n_expert_used != 0 ||
            n_physical_slots < n_expert_used || wave_index >= plan.max_waves ||
            page_table.empty()) {
        throw std::invalid_argument("invalid MoE packed-route dimensions");
    }

    const size_t n_tokens = logical_ids.size() / n_expert_used;
    llama_moe_packed_routes result;
    result.route_indices.resize(logical_ids.size());
    result.token_indices.resize(n_tokens);
    result.physical_slots.resize(logical_ids.size());
    result.presence.resize(logical_ids.size());
    for (size_t token = 0; token < n_tokens; ++token) {
        result.token_indices[token] = (int32_t) token;
        for (size_t route = 0; route < n_expert_used; ++route) {
            const size_t index = token * n_expert_used + route;
            result.route_indices[index] = (int32_t) index;
            result.physical_slots[index] = (int32_t) route;
        }
    }
    if (wave_index >= plan.waves.size()) {
        return result;
    }

    std::vector<uint8_t> in_wave(page_table.size());
    for (uint32_t logical : plan.waves[wave_index]) {
        if (logical >= page_table.size()) {
            throw std::out_of_range("MoE packed-route expert is out of range");
        }
        in_wave[logical] = 1;
    }
    std::vector<size_t> active_tokens;
    active_tokens.reserve(n_tokens);
    for (size_t token = 0; token < n_tokens; ++token) {
        for (size_t route = 0; route < n_expert_used; ++route) {
            const int32_t logical = logical_ids[token * n_expert_used + route];
            if (logical < 0 || (size_t) logical >= page_table.size()) {
                throw std::out_of_range("MoE packed-route logical expert is out of range");
            }
            if (in_wave[(size_t) logical]) {
                active_tokens.push_back(token);
                break;
            }
        }
    }

    for (size_t packed_token = 0; packed_token < n_tokens; ++packed_token) {
        const bool active_token = packed_token < active_tokens.size();
        const size_t source_token = active_token ? active_tokens[packed_token] : 0;
        result.token_indices[packed_token] = (int32_t) source_token;
        std::vector<uint8_t> used_slots(n_physical_slots);

        for (size_t route = 0; route < n_expert_used; ++route) {
            const size_t packed = packed_token * n_expert_used + route;
            const size_t source = source_token * n_expert_used + route;
            result.route_indices[packed] = (int32_t) source;
            if (!active_token) {
                continue;
            }
            const uint32_t logical = (uint32_t) logical_ids[source];
            if (!in_wave[logical]) {
                continue;
            }
            const int32_t slot = page_table[logical];
            if (slot < 0 || (uint32_t) slot >= n_physical_slots || used_slots[(size_t) slot]) {
                throw std::runtime_error("MoE packed route has an invalid or duplicate active slot");
            }
            result.physical_slots[packed] = slot;
            result.presence[packed] = 1.0f;
            used_slots[(size_t) slot] = 1;
        }

        size_t dummy_slot = 0;
        for (size_t route = 0; route < n_expert_used; ++route) {
            const size_t packed = packed_token * n_expert_used + route;
            if (result.presence[packed] != 0.0f) {
                continue;
            }
            while (dummy_slot < used_slots.size() && used_slots[dummy_slot]) {
                ++dummy_slot;
            }
            if (dummy_slot == used_slots.size()) {
                throw std::runtime_error("MoE packed route has no distinct padding slot");
            }
            result.physical_slots[packed] = (int32_t) dummy_slot;
            used_slots[dummy_slot++] = 1;
        }
    }

    const uint64_t packed_count = (uint64_t) std::count(result.presence.begin(), result.presence.end(), 1.0f);
    if (wave_index >= plan.route_counts.size() || packed_count != plan.route_counts[wave_index]) {
        throw std::runtime_error("MoE packed-route mask lost selected routes");
    }
    return result;
}

llama_moe_lru_slot_cache::llama_moe_lru_slot_cache(uint32_t n_expert, uint32_t n_slots) :
    n_expert_(n_expert),
    slots_(n_slots),
    page_table_(n_expert, -1) {
    if (n_expert == 0 || n_slots == 0 || n_slots > n_expert) {
        throw std::invalid_argument("invalid demand MoE cache dimensions");
    }
}

llama_moe_slot_plan llama_moe_lru_slot_cache::plan(
        const std::vector<int32_t> & logical_ids,
        const std::vector<float> * victim_priorities) const {
    if (victim_priorities != nullptr) {
        if (victim_priorities->size() != n_expert_) {
            throw std::invalid_argument("invalid EAMC victim-priority dimensions");
        }
        for (float priority : *victim_priorities) {
            if (!std::isfinite(priority) || priority < 0.0f) {
                throw std::invalid_argument("invalid EAMC victim priority");
            }
        }
    }
    llama_moe_slot_plan result;
    result.base_version = version_;
    result.clock_after = clock_;
    result.slots_after = slots_;
    result.page_table_after = page_table_;

    std::vector<uint8_t> seen(n_expert_);
    result.required.reserve(logical_ids.size());
    for (int32_t logical : logical_ids) {
        if (logical < 0 || (uint32_t) logical >= n_expert_) {
            throw std::out_of_range("demand MoE logical expert is out of range");
        }
        if (!seen[(uint32_t) logical]) {
            seen[(uint32_t) logical] = 1;
            result.required.push_back((uint32_t) logical);
        }
    }
    if (result.required.empty()) {
        throw std::invalid_argument("demand MoE router produced no experts");
    }
    if (result.required.size() > slots_.size()) {
        throw std::length_error("active MoE experts exceed Phase 4 slot capacity; Phase 5 waves are required");
    }

    std::vector<uint8_t> protected_slots(slots_.size());
    for (uint32_t logical : result.required) {
        const int32_t slot = result.page_table_after[logical];
        if (slot < 0) {
            continue;
        }
        if ((size_t) slot >= result.slots_after.size() ||
                result.slots_after[(size_t) slot].logical_expert != (int32_t) logical ||
                result.slots_after[(size_t) slot].state == llama_moe_slot_state::empty) {
            throw std::runtime_error("demand MoE page table and slot state disagree");
        }
        protected_slots[(size_t) slot] = 1;
    }

    for (uint32_t logical : result.required) {
        int32_t slot = result.page_table_after[logical];
        if (slot >= 0) {
            auto & record = result.slots_after[(size_t) slot];
            record.references++;
            if (record.state == llama_moe_slot_state::resident) {
                record.state = llama_moe_slot_state::pinned;
            }
            record.last_used = ++result.clock_after;
            result.hits++;
            continue;
        }

        size_t victim = result.slots_after.size();
        if (result.slots_after.size() == n_expert_ &&
                result.slots_after[logical].state == llama_moe_slot_state::empty) {
            victim = logical;
        }
        for (size_t i = 0; i < result.slots_after.size(); ++i) {
            if (victim != result.slots_after.size()) {
                break;
            }
            if (!protected_slots[i] && result.slots_after[i].state == llama_moe_slot_state::empty) {
                victim = i;
                break;
            }
        }
        if (victim == result.slots_after.size()) {
            uint64_t oldest = std::numeric_limits<uint64_t>::max();
            float lowest_priority = std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < result.slots_after.size(); ++i) {
                const auto & candidate = result.slots_after[i];
                if (protected_slots[i] || candidate.references != 0 ||
                        candidate.state != llama_moe_slot_state::resident) {
                    continue;
                }
                const float priority = victim_priorities ?
                    (*victim_priorities)[(size_t) candidate.logical_expert] : 0.0f;
                if (priority < lowest_priority ||
                        (priority == lowest_priority && candidate.last_used < oldest)) {
                    lowest_priority = priority;
                    oldest = candidate.last_used;
                    victim = i;
                }
            }
        }
        if (victim == result.slots_after.size()) {
            throw std::runtime_error("no evictable demand MoE slot is available");
        }

        auto & record = result.slots_after[victim];
        const int32_t evicted = record.logical_expert;
        if (evicted >= 0) {
            result.page_table_after[(uint32_t) evicted] = -1;
            result.evictions++;
        }
        record.logical_expert = (int32_t) logical;
        record.generation++;
        record.last_used = ++result.clock_after;
        record.references = 1;
        record.state = llama_moe_slot_state::h2d_pending;
        result.page_table_after[logical] = (int32_t) victim;
        protected_slots[victim] = 1;
        result.loads.push_back({logical, (uint32_t) victim, record.generation, evicted});
        result.misses++;
    }

    return result;
}

llama_moe_slot_plan llama_moe_lru_slot_cache::plan_prefetch(uint32_t logical_expert) const {
    if (logical_expert >= n_expert_) {
        throw std::out_of_range("prefetch MoE logical expert is out of range");
    }
    llama_moe_slot_plan result;
    result.base_version = version_;
    result.clock_after = clock_;
    result.slots_after = slots_;
    result.page_table_after = page_table_;
    result.required.push_back(logical_expert);

    const int32_t existing = result.page_table_after[logical_expert];
    if (existing >= 0) {
        if ((size_t) existing >= result.slots_after.size() ||
                result.slots_after[(size_t) existing].logical_expert != (int32_t) logical_expert ||
                result.slots_after[(size_t) existing].state == llama_moe_slot_state::empty) {
            throw std::runtime_error("prefetch MoE page table and slot state disagree");
        }
        result.hits = 1;
        return result;
    }

    size_t victim = result.slots_after.size();
    if (result.slots_after.size() == n_expert_ &&
            result.slots_after[logical_expert].state == llama_moe_slot_state::empty) {
        victim = logical_expert;
    }
    if (victim == result.slots_after.size()) {
        victim = std::find_if(result.slots_after.begin(), result.slots_after.end(), [](const auto & record) {
            return record.state == llama_moe_slot_state::empty;
        }) - result.slots_after.begin();
    }
    if (victim == result.slots_after.size()) {
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < result.slots_after.size(); ++i) {
            const auto & candidate = result.slots_after[i];
            if (candidate.references == 0 && candidate.state == llama_moe_slot_state::resident &&
                    candidate.last_used < oldest) {
                oldest = candidate.last_used;
                victim = i;
            }
        }
    }
    if (victim == result.slots_after.size()) {
        throw std::runtime_error("no evictable prefetch MoE slot is available");
    }

    auto & record = result.slots_after[victim];
    const int32_t evicted = record.logical_expert;
    if (evicted >= 0) {
        result.page_table_after[(uint32_t) evicted] = -1;
        result.evictions = 1;
    }
    record.logical_expert = (int32_t) logical_expert;
    record.generation++;
    record.last_used = ++result.clock_after;
    record.references = 0;
    record.state = llama_moe_slot_state::h2d_pending;
    result.page_table_after[logical_expert] = (int32_t) victim;
    result.loads.push_back({logical_expert, (uint32_t) victim, record.generation, evicted});
    result.misses = 1;
    return result;
}

llama_moe_slot_ticket llama_moe_lru_slot_cache::commit(
        const llama_moe_slot_plan & plan,
        uint64_t ticket_id) {
    if (ticket_id == 0 || plan.base_version != version_ || plan.slots_after.size() != slots_.size() ||
            plan.page_table_after.size() != page_table_.size()) {
        throw std::runtime_error("stale or invalid demand MoE slot plan");
    }

    slots_ = plan.slots_after;
    page_table_ = plan.page_table_after;
    clock_ = plan.clock_after;
    version_++;

    llama_moe_slot_ticket ticket;
    ticket.id = ticket_id;
    ticket.refs.reserve(plan.required.size());
    for (uint32_t logical : plan.required) {
        const int32_t slot = page_table_[logical];
        if (slot < 0 || (size_t) slot >= slots_.size()) {
            throw std::runtime_error("committed demand MoE plan lost a required expert");
        }
        ticket.refs.push_back({(uint32_t) slot, slots_[(size_t) slot].generation});
    }
    return ticket;
}

llama_moe_prefetch_slot_ticket llama_moe_lru_slot_cache::commit_prefetch(
        const llama_moe_slot_plan & plan) {
    if (plan.base_version != version_ || plan.required.size() != 1 || plan.loads.size() != 1 ||
            plan.slots_after.size() != slots_.size() || plan.page_table_after.size() != page_table_.size()) {
        throw std::runtime_error("stale or invalid prefetch MoE slot plan");
    }
    const auto & load = plan.loads.front();
    if (load.logical_expert != plan.required.front() || load.slot >= slots_.size() ||
            plan.slots_after[load.slot].references != 0 ||
            plan.slots_after[load.slot].state != llama_moe_slot_state::h2d_pending) {
        throw std::runtime_error("invalid prefetch MoE slot admission");
    }
    slots_ = plan.slots_after;
    page_table_ = plan.page_table_after;
    clock_ = plan.clock_after;
    version_++;
    return {load.logical_expert, load.slot, load.generation};
}

bool llama_moe_lru_slot_cache::complete(const llama_moe_slot_ticket & ticket) {
    if (ticket.id == 0 || !records_match(slots_, ticket)) {
        return false;
    }
    for (const auto & ref : ticket.refs) {
        auto & record = slots_[ref.slot];
        if (record.state == llama_moe_slot_state::h2d_pending) {
            record.state = llama_moe_slot_state::pinned;
        }
    }
    return true;
}

bool llama_moe_lru_slot_cache::release(const llama_moe_slot_ticket & ticket) {
    if (ticket.id == 0 || !records_match(slots_, ticket)) {
        return false;
    }
    for (const auto & ref : ticket.refs) {
        const auto & record = slots_[ref.slot];
        if (record.state == llama_moe_slot_state::h2d_pending) {
            return false;
        }
    }
    for (const auto & ref : ticket.refs) {
        auto & record = slots_[ref.slot];
        record.references--;
        if (record.references == 0) {
            record.state = llama_moe_slot_state::resident;
        }
    }
    return true;
}

bool llama_moe_lru_slot_cache::abort(const llama_moe_slot_ticket & ticket) {
    if (ticket.id == 0 || !records_match(slots_, ticket)) {
        return false;
    }
    for (const auto & ref : ticket.refs) {
        auto & record = slots_[ref.slot];
        if (record.state == llama_moe_slot_state::h2d_pending) {
            page_table_[(size_t) record.logical_expert] = -1;
            record.logical_expert = -1;
            record.generation++;
            record.references = 0;
            record.state = llama_moe_slot_state::empty;
            continue;
        }
        record.references--;
        if (record.references == 0) {
            record.state = llama_moe_slot_state::resident;
        }
    }
    version_++;
    return true;
}

bool llama_moe_lru_slot_cache::complete_prefetch(const llama_moe_prefetch_slot_ticket & ticket) {
    if (ticket.slot >= slots_.size()) {
        return false;
    }
    auto & record = slots_[ticket.slot];
    if (record.logical_expert != (int32_t) ticket.logical_expert ||
            record.generation != ticket.generation || record.references != 0 ||
            record.state != llama_moe_slot_state::h2d_pending) {
        return false;
    }
    record.state = llama_moe_slot_state::resident;
    return true;
}

bool llama_moe_lru_slot_cache::cancel_prefetch(const llama_moe_prefetch_slot_ticket & ticket) {
    if (ticket.slot >= slots_.size()) {
        return false;
    }
    auto & record = slots_[ticket.slot];
    if (record.logical_expert != (int32_t) ticket.logical_expert ||
            record.generation != ticket.generation || record.references != 0 ||
            record.state != llama_moe_slot_state::h2d_pending) {
        return false;
    }
    page_table_[ticket.logical_expert] = -1;
    record.logical_expert = -1;
    record.state = llama_moe_slot_state::empty;
    version_++;
    return true;
}

uint32_t llama_moe_lru_slot_cache::n_expert() const {
    return n_expert_;
}

uint32_t llama_moe_lru_slot_cache::n_slots() const {
    return (uint32_t) slots_.size();
}

uint64_t llama_moe_lru_slot_cache::version() const {
    return version_;
}

const std::vector<llama_moe_slot_record> & llama_moe_lru_slot_cache::slots() const {
    return slots_;
}

const std::vector<int32_t> & llama_moe_lru_slot_cache::page_table() const {
    return page_table_;
}

llama_moe_demand_runtime::llama_moe_demand_runtime(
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
        const std::vector<llama_moe_static_source_layer> & sources) :
    store_(store_path, &source_model_sha256),
    device_(device),
    n_expert_(n_expert),
    n_expert_used_(n_expert_used),
    n_slots_(n_slots),
    n_cache_slots_(std::min<uint32_t>(n_expert, n_slots > n_expert / 2 ? n_expert : 2 * n_slots)),
    prefetch_enabled_(prefetch_enabled),
    predicted_experts_(prefetch_enabled ? (size_t) n_layer * n_expert : 0) {
    const auto & manifest = store_.manifest();
    if (architecture != manifest.architecture || n_layer != manifest.n_layer ||
            n_expert != manifest.n_expert || sources.size() != n_layer) {
        throw std::runtime_error("demand MoE store dimensions do not match model");
    }
    if (n_slots < n_expert_used || n_slots > n_expert) {
        throw std::runtime_error("Phase 4 slots per layer must cover decode top-k and not exceed expert count");
    }
    if (n_cache_slots_ < n_slots_) {
        throw std::runtime_error("shared demand MoE cache must cover one Prefill wave");
    }
    if (prefetch_enabled && prefetch_queue_capacity == 0) {
        throw std::runtime_error("Phase 9 prefetch requires a bounded non-zero queue");
    }
    if (prefetch_enabled) {
        prefetch_queue_ = std::make_unique<llama_moe_prefetch_queue>(prefetch_queue_capacity);
    }
    if (device == nullptr || buft == nullptr || ggml_backend_buft_get_device(buft) != device ||
            ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        throw std::runtime_error("Phase 4 demand MoE slots require one GPU buffer type");
    }

    host_buft_ = ggml_backend_dev_host_buffer_type(device);
    if (host_buft_ == nullptr) {
        throw std::runtime_error("Phase 4 demand MoE slots require pinned host staging support");
    }
    transfer_backend_.reset(ggml_backend_dev_init(device, nullptr));
    if (!transfer_backend_ || ggml_backend_get_device(transfer_backend_.get()) != device) {
        throw std::runtime_error("Phase 6 demand MoE slots require a separate transfer backend");
    }
    router_event_.reset(ggml_backend_event_new(device));
    if (prefetch_enabled_) {
        prefetch_ready_event_.reset(ggml_backend_event_new(device));
    }
    for (uint32_t bank = 0; bank < 2; ++bank) {
        transfer_ready_events_[bank].reset(ggml_backend_event_new(device));
        compute_done_events_[bank].reset(ggml_backend_event_new(device));
    }
    if (!router_event_ || !transfer_ready_events_[0] || !transfer_ready_events_[1] ||
            !compute_done_events_[0] || !compute_done_events_[1] ||
            (prefetch_enabled_ && !prefetch_ready_event_)) {
        throw std::runtime_error("Phase 6 demand MoE slots require per-bank backend events");
    }

    const size_t n_tensors = sources.size() * 8 + 1;
    ggml_init_params ctx_params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * n_tensors,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_.reset(ggml_init(ctx_params));
    if (!ctx_) {
        throw std::runtime_error("failed to create demand MoE slot context");
    }

    layers_.reserve(n_layer);
    states_.reserve(n_layer);
    for (uint32_t il = 0; il < n_layer; ++il) {
        const auto & source = sources[il];
        if (source.layer != il || source.down == nullptr ||
                ((source.gate_up == nullptr) == (source.gate == nullptr || source.up == nullptr))) {
            throw std::runtime_error("invalid demand MoE expert group");
        }
        validate_tensor_group(source, il);

        size_t layer_staging_size = 0;
        for (uint32_t expert = 0; expert < n_expert; ++expert) {
            size_t expert_size = 0;
            auto add_expert_size = [&](llama_moe_expert_kind kind) {
                const uint64_t length = find_entry(il, expert, kind).length;
                if (length > std::numeric_limits<size_t>::max() - expert_size) {
                    throw std::runtime_error("demand MoE expert staging size overflow");
                }
                expert_size += (size_t) length;
            };
            add_expert_size(llama_moe_expert_kind::down);
            if (source.gate_up != nullptr) {
                add_expert_size(llama_moe_expert_kind::gate_up);
            } else {
                add_expert_size(llama_moe_expert_kind::gate);
                add_expert_size(llama_moe_expert_kind::up);
            }
            layer_staging_size = std::max(layer_staging_size, expert_size);
        }
        if (layer_staging_size > std::numeric_limits<size_t>::max() / n_slots) {
            throw std::runtime_error("demand MoE pinned staging size overflow");
        }
        max_transfer_staging_size_ = std::max(max_transfer_staging_size_, layer_staging_size * n_slots);

        llama_moe_static_slot_layer slots;
        slots.layer = il;
        slots.page_table = ggml_new_tensor_2d(ctx_.get(), GGML_TYPE_I32, 1, n_expert);
        ggml_set_name(slots.page_table, ("blk." + std::to_string(il) + ".moe_page_table").c_str());
        slots.presence_table = ggml_new_tensor_2d(ctx_.get(), GGML_TYPE_F32, 1, n_expert);
        ggml_set_name(slots.presence_table, ("blk." + std::to_string(il) + ".moe_presence_table").c_str());
        slots.page_table_alt = ggml_new_tensor_2d(ctx_.get(), GGML_TYPE_I32, 1, n_expert);
        ggml_set_name(slots.page_table_alt, ("blk." + std::to_string(il) + ".moe_page_table_alt").c_str());
        slots.presence_table_alt = ggml_new_tensor_2d(ctx_.get(), GGML_TYPE_F32, 1, n_expert);
        ggml_set_name(slots.presence_table_alt, ("blk." + std::to_string(il) + ".moe_presence_table_alt").c_str());
        slots.down = create_slot_tensor(
            ctx_.get(), source.down, n_expert, 2 * n_slots, "blk." + std::to_string(il) + ".ffn_down_demand_slots.weight");
        if (source.gate_up != nullptr) {
            slots.gate_up = create_slot_tensor(
                ctx_.get(), source.gate_up, n_expert, 2 * n_slots, "blk." + std::to_string(il) + ".ffn_gate_up_demand_slots.weight");
        } else {
            slots.gate = create_slot_tensor(
                ctx_.get(), source.gate, n_expert, 2 * n_slots, "blk." + std::to_string(il) + ".ffn_gate_demand_slots.weight");
            slots.up = create_slot_tensor(
                ctx_.get(), source.up, n_expert, 2 * n_slots, "blk." + std::to_string(il) + ".ffn_up_demand_slots.weight");
        }
        layers_.push_back(slots);
        states_.emplace_back(n_expert, n_cache_slots_);
    }

    buffer_.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_.get(), buft));
    if (!buffer_) {
        throw std::runtime_error("failed to allocate bounded demand MoE GPU slots");
    }
    ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(buffer_.get(), 0);

    for (uint32_t bank = 0; bank < 2; ++bank) {
        page_table_staging_[bank].reset(
            ggml_backend_buft_alloc_buffer(host_buft_, n_expert * sizeof(int32_t)));
        presence_staging_[bank].reset(
            ggml_backend_buft_alloc_buffer(host_buft_, n_expert * sizeof(float)));
        if (!page_table_staging_[bank] || !presence_staging_[bank]) {
            throw std::runtime_error("failed to allocate per-bank demand MoE mapping staging");
        }
    }
    std::vector<int32_t> safe_page(n_expert, 0);
    std::vector<float> absent(n_expert, 0.0f);
    for (const auto & slots : layers_) {
        ggml_backend_tensor_set(slots.page_table, safe_page.data(), 0, safe_page.size() * sizeof(safe_page[0]));
        ggml_backend_tensor_set(slots.page_table_alt, safe_page.data(), 0, safe_page.size() * sizeof(safe_page[0]));
        ggml_backend_tensor_set(slots.presence_table, absent.data(), 0, absent.size() * sizeof(absent[0]));
        ggml_backend_tensor_set(slots.presence_table_alt, absent.data(), 0, absent.size() * sizeof(absent[0]));
    }
}

llama_moe_demand_runtime::~llama_moe_demand_runtime() {
    if (prefetch_in_flight_ && prefetch_ready_event_) {
        ggml_backend_event_synchronize(prefetch_ready_event_.get());
        states_[prefetch_in_flight_->task.target_layer].cache.complete_prefetch(
            prefetch_in_flight_->slot_ticket);
        prefetch_in_flight_.reset();
    }
    for (uint32_t bank = 0; bank < 2; ++bank) {
        if (bank_pipeline_.phase(bank) != llama_moe_bank_phase::idle && transfer_ready_events_[bank]) {
            ggml_backend_event_synchronize(transfer_ready_events_[bank].get());
        }
    }
}

const llama_moe_static_slot_layer & llama_moe_demand_runtime::layer(uint32_t layer) const {
    if (layer >= layers_.size()) {
        throw std::out_of_range("demand MoE layer is out of range");
    }
    return layers_[layer];
}

bool llama_moe_demand_runtime::prepare(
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
        std::string & error) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<llama_moe_bank_ticket> active_pipeline_tickets;
    try {
        if (ids_backend == nullptr || compute_backend == nullptr || ids_backend != compute_backend ||
                ggml_backend_get_device(ids_backend) != device_ ||
                ggml_backend_get_device(compute_backend) != device_ ||
                compute_backend == transfer_backend_.get()) {
            throw std::runtime_error("demand MoE router and compute must use the same runtime backend");
        }
        if (logical_ids == nullptr || logical_ids->type != GGML_TYPE_I32 || logical_ids->nb[0] != sizeof(int32_t) ||
                logical_ids->ne[1] != 1 || logical_ids->ne[2] != 1 || logical_ids->ne[3] != 1) {
            throw std::runtime_error("invalid demand MoE logical-ID tensor layout");
        }
        const bool packed_routes = route_indices != nullptr;
        const bool all_route_tensors = packed_routes && token_indices != nullptr &&
            route_presence != nullptr && physical_slots != nullptr;
        const bool no_route_tensors = route_indices == nullptr && token_indices == nullptr &&
            route_presence == nullptr && physical_slots == nullptr;
        if ((!all_route_tensors && !no_route_tensors) || (!packed_routes && wave_count != 1) ||
                (packed_routes && (route_indices->type != GGML_TYPE_I32 || !ggml_is_contiguous(route_indices) ||
                    token_indices->type != GGML_TYPE_I32 || !ggml_is_contiguous(token_indices) ||
                    route_presence->type != GGML_TYPE_F32 || !ggml_is_contiguous(route_presence) ||
                    physical_slots->type != GGML_TYPE_I32 || !ggml_is_contiguous(physical_slots) ||
                    ggml_nelements(route_indices) != ggml_nelements(route_presence) ||
                    ggml_nelements(route_indices) != ggml_nelements(physical_slots) ||
                    ggml_nelements(token_indices) * n_expert_used_ != ggml_nelements(route_indices)))) {
            throw std::runtime_error("invalid demand MoE route-gather tensor layout");
        }
        if (wave_index < 0 || wave_count <= 0 || wave_index >= wave_count) {
            throw std::runtime_error("invalid demand MoE wave metadata");
        }

        const layer_bank location = find_layer_bank(page_table);
        const uint32_t il = location.layer;
        const uint32_t bank = location.bank;
        if (bank != (uint32_t) wave_index % 2) {
            throw std::runtime_error("demand MoE wave does not match its slot bank");
        }
        const size_t bytes = ggml_nbytes(logical_ids);
        if (bytes == 0 || bytes % sizeof(int32_t) != 0 ||
                bytes / sizeof(int32_t) % n_expert_used_ != 0) {
            throw std::runtime_error("invalid demand MoE router byte count");
        }

        auto & state = states_[il];
        if (wave_index == 0 && wave_count == 1) {
            for (uint32_t pipeline_bank = 0; pipeline_bank < 2; ++pipeline_bank) {
                retire_pipeline_bank(pipeline_bank);
            }
            if (state.pending_waves[0] || state.pending_waves[1]) {
                throw std::runtime_error("one-wave decode found an orphaned Prefill cache ticket");
            }
        }
        const bool staged_current = state.staged_waves[bank] &&
            state.staged_waves[bank]->wave == wave_index;
        if (state.staged_waves[bank] && !staged_current) {
            throw std::runtime_error("stale demand MoE staged wave");
        }
        if (staged_current) {
            const auto wait_start = std::chrono::steady_clock::now();
            ggml_backend_event_synchronize(transfer_ready_events_[bank].get());
            const auto wait_end = std::chrono::steady_clock::now();
            metrics_.staging_wait_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                wait_end - wait_start).count();
            metrics_.demand_stall_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                wait_end - wait_start).count();
        } else if (bank_pipeline_.has_compute_ticket(bank)) {
            retire_pipeline_bank(bank);
        }

        void * router_data = nullptr;
        if (wave_index == 0) {
            const auto wait_start = std::chrono::steady_clock::now();
            ensure_router_staging(bytes);
            router_data = ggml_backend_buffer_get_base(router_staging_.get());
            ggml_backend_tensor_get_async(ids_backend, logical_ids, router_data, 0, bytes);
            ggml_backend_event_record(router_event_.get(), ids_backend);
            ggml_backend_event_synchronize(router_event_.get());
            const auto wait_end = std::chrono::steady_clock::now();
            metrics_.router_event_wait_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                wait_end - wait_start).count();
        }

        if (wave_index == 0) {
            std::vector<int32_t> ids(bytes / sizeof(int32_t));
            std::memcpy(ids.data(), router_data, bytes);
            llama_moe_eamc_decision eamc_decision;
            if (eamc_request != nullptr) {
                if (ids.size() % n_expert_used_ != 0) {
                    throw std::runtime_error("decode EAMC router shape is not divisible by top-k");
                }
                eamc_decision = eamc_request->observe_and_predict(
                    eamc_phase, il, ids, n_expert_used_, (uint32_t) (ids.size() / n_expert_used_));
                reconcile_prefetch(il, ids, *eamc_request);
            }
            try {
                state.wave_plan = llama_moe_plan_waves(ids, n_expert_, n_slots_, (uint32_t) wave_count);
                state.logical_ids = ids;
            } catch (const std::length_error &) {
                metrics_.capacity_failures++;
                throw;
            }
            metrics_.router_boundaries++;
            metrics_.logical_ids += ids.size();
            metrics_.max_waves_per_layer = std::max(
                metrics_.max_waves_per_layer, (uint32_t) state.wave_plan->waves.size());
            state.eamc_victim_priorities = std::move(eamc_decision.victim_priorities);
            if (eamc_request != nullptr) {
                enqueue_prefetch(
                    eamc_decision, *eamc_request, il);
            }
        }

        if (!state.wave_plan || state.wave_plan->max_waves != (uint32_t) wave_count) {
            throw std::runtime_error("missing or stale demand MoE wave plan");
        }

        size_t h2d_bytes = 0;
        const auto & slots = layers_[il];
        llama_moe_slot_plan cache_plan;
        const bool nonempty = (size_t) wave_index < state.wave_plan->waves.size();
        const size_t route_capacity = packed_routes ? (size_t) ggml_nelements(route_indices) : 0;
        const size_t token_capacity = packed_routes ? (size_t) ggml_nelements(token_indices) : 0;
        if (packed_routes) {
            ensure_route_staging(bank, route_capacity);
        }
        if (nonempty) {
            if (staged_current) {
                cache_plan = std::move(state.staged_waves[bank]->plan);
                state.staged_waves[bank].reset();
            } else {
                std::vector<int32_t> wave_ids;
                wave_ids.reserve(state.wave_plan->waves[(size_t) wave_index].size());
                for (uint32_t logical : state.wave_plan->waves[(size_t) wave_index]) {
                    wave_ids.push_back((int32_t) logical);
                }
                cache_plan = state.cache.plan(
                    wave_ids, state.eamc_victim_priorities.empty() ? nullptr : &state.eamc_victim_priorities);
            }
        } else if (staged_current) {
            throw std::runtime_error("empty demand MoE wave has staged expert data");
        }

        std::vector<int32_t> safe_page(n_expert_, 0);
        std::vector<float> presence(n_expert_, 0.0f);
        if (nonempty) {
            for (uint32_t logical : state.wave_plan->waves[(size_t) wave_index]) {
                const int32_t slot = cache_plan.page_table_after[logical];
                if (slot < 0 || (uint32_t) slot >= n_cache_slots_) {
                    throw std::runtime_error("demand MoE wave lost a required expert mapping");
                }
                safe_page[logical] = slot;
                presence[logical] = 1.0f;
            }
        }

        llama_moe_packed_routes packed;
        if (packed_routes) {
            const size_t n_routes = bytes / sizeof(int32_t);
            const size_t n_tokens = n_routes / n_expert_used_;
            if (n_routes != route_capacity || n_tokens != token_capacity) {
                throw std::runtime_error("demand MoE packed-route capacity does not match router output");
            }
            const std::vector<int32_t> empty_page(n_expert_, -1);
            packed = llama_moe_pack_wave_routes(
                state.logical_ids, *state.wave_plan,
                nonempty ? cache_plan.page_table_after : empty_page,
                n_expert_used_, n_cache_slots_, (uint32_t) wave_index);
        }

        auto stage_experts = [&](const llama_moe_slot_plan & plan, uint32_t stage_bank) {
            size_t transfer_size = 0;
            auto add_transfer_size = [&](uint64_t length) {
                if (length > max_transfer_staging_size_ ||
                        transfer_size > max_transfer_staging_size_ - (size_t) length) {
                    throw std::runtime_error("demand MoE transfer staging size overflow");
                }
                transfer_size += (size_t) length;
            };
            for (const auto & load : plan.loads) {
                add_transfer_size(find_entry(il, load.logical_expert, llama_moe_expert_kind::down).length);
                if (slots.gate_up != nullptr) {
                    add_transfer_size(find_entry(
                        il, load.logical_expert, llama_moe_expert_kind::gate_up).length);
                } else {
                    add_transfer_size(find_entry(
                        il, load.logical_expert, llama_moe_expert_kind::gate).length);
                    add_transfer_size(find_entry(
                        il, load.logical_expert, llama_moe_expert_kind::up).length);
                }
            }
            if (transfer_size > 0) {
                ensure_transfer_staging(stage_bank, transfer_size);
            }
            size_t staging_offset = 0;
            uint8_t * transfer_data = transfer_size > 0 ? static_cast<uint8_t *>(
                ggml_backend_buffer_get_base(transfer_staging_[stage_bank].get())) : nullptr;
            size_t result = 0;
            for (const auto & load : plan.loads) {
                result += upload_slice(
                    transfer_backend_.get(), slots.down, il, load.logical_expert, load.slot,
                    llama_moe_expert_kind::down, transfer_data, transfer_size, staging_offset);
                if (slots.gate_up != nullptr) {
                    result += upload_slice(
                        transfer_backend_.get(), slots.gate_up, il, load.logical_expert, load.slot,
                        llama_moe_expert_kind::gate_up, transfer_data, transfer_size, staging_offset);
                } else {
                    result += upload_slice(
                        transfer_backend_.get(), slots.gate, il, load.logical_expert, load.slot,
                        llama_moe_expert_kind::gate, transfer_data, transfer_size, staging_offset);
                    result += upload_slice(
                        transfer_backend_.get(), slots.up, il, load.logical_expert, load.slot,
                        llama_moe_expert_kind::up, transfer_data, transfer_size, staging_offset);
                }
            }
            if (staging_offset != transfer_size || result != transfer_size) {
                throw std::runtime_error("demand MoE pinned staging byte count mismatch");
            }
            return result;
        };

        llama_moe_bank_ticket current_pipeline_ticket;
        if (staged_current) {
            current_pipeline_ticket = bank_pipeline_.current(bank);
            if (bank_pipeline_.phase(bank) != llama_moe_bank_phase::transfer_ready ||
                    current_pipeline_ticket.layer != il || current_pipeline_ticket.wave != wave_index) {
                throw std::runtime_error("stale demand MoE lookahead ticket");
            }
        } else {
            current_pipeline_ticket = bank_pipeline_.begin(il, bank, wave_index);
        }
        active_pipeline_tickets.push_back(current_pipeline_ticket);
        if (!staged_current) {
            h2d_bytes += stage_experts(cache_plan, bank);
        }

        void * table_data = ggml_backend_buffer_get_base(page_table_staging_[bank].get());
        void * presence_data = ggml_backend_buffer_get_base(presence_staging_[bank].get());
        std::memcpy(table_data, safe_page.data(), n_expert_ * sizeof(int32_t));
        std::memcpy(presence_data, presence.data(), n_expert_ * sizeof(float));
        ggml_backend_tensor_set_async(
            transfer_backend_.get(), page_table, table_data, 0, n_expert_ * sizeof(int32_t));
        ggml_tensor * presence_table = bank == 0 ? slots.presence_table : slots.presence_table_alt;
        ggml_backend_tensor_set_async(
            transfer_backend_.get(), presence_table, presence_data, 0, n_expert_ * sizeof(float));
        if (packed_routes) {
            auto * route_data = static_cast<uint8_t *>(ggml_backend_buffer_get_base(route_staging_[bank].get()));
            auto * route_map_data = reinterpret_cast<int32_t *>(route_data);
            auto * token_map_data = reinterpret_cast<int32_t *>(
                route_data + route_capacity * sizeof(int32_t));
            auto * physical_map_data = reinterpret_cast<int32_t *>(
                route_data + 2 * route_capacity * sizeof(int32_t));
            auto * route_mask_data = reinterpret_cast<float *>(
                route_data + 3 * route_capacity * sizeof(int32_t));
            std::memcpy(route_map_data, packed.route_indices.data(), route_capacity * sizeof(int32_t));
            std::memcpy(token_map_data, packed.token_indices.data(), token_capacity * sizeof(int32_t));
            std::memcpy(physical_map_data, packed.physical_slots.data(), route_capacity * sizeof(int32_t));
            std::memcpy(route_mask_data, packed.presence.data(), route_capacity * sizeof(float));
            ggml_backend_tensor_set_async(
                transfer_backend_.get(), route_indices, route_map_data, 0, route_capacity * sizeof(route_map_data[0]));
            ggml_backend_tensor_set_async(
                transfer_backend_.get(), token_indices, token_map_data, 0, token_capacity * sizeof(token_map_data[0]));
            ggml_backend_tensor_set_async(
                transfer_backend_.get(), route_presence, route_mask_data, 0, route_capacity * sizeof(route_mask_data[0]));
            ggml_backend_tensor_set_async(
                transfer_backend_.get(), physical_slots, physical_map_data, 0, route_capacity * sizeof(physical_map_data[0]));
        }
        ggml_backend_event_record(transfer_ready_events_[bank].get(), transfer_backend_.get());
        if (!staged_current && !bank_pipeline_.mark_transfer_ready(current_pipeline_ticket)) {
            throw std::runtime_error("stale demand MoE transfer-ready ticket");
        }
        ggml_backend_event_wait(compute_backend, transfer_ready_events_[bank].get());
        metrics_.transfer_ready_waits++;

        if (nonempty) {
            if (!staged_current) {
                if (state.pending_waves[bank]) {
                    throw std::runtime_error("demand MoE bank already owns a cache ticket");
                }
                state.pending_waves[bank] = layer_state::pending_wave{
                    state.cache.commit(cache_plan, next_ticket_id_++),
                    current_pipeline_ticket.generation,
                    wave_index};
                metrics_.cache_hits += cache_plan.hits;
                metrics_.cache_misses += cache_plan.misses;
                metrics_.evictions += cache_plan.evictions;
                metrics_.required_experts += cache_plan.required.size();
                if (eamc_request != nullptr && !state.eamc_victim_priorities.empty()) {
                    eamc_request->record_victim_selections(cache_plan.evictions);
                }
            }
            metrics_.expert_waves++;
            metrics_.wave_routes += state.wave_plan->route_counts[(size_t) wave_index];
            metrics_.wave_active_experts += state.wave_plan->waves[(size_t) wave_index].size();
        } else {
            metrics_.empty_waves++;
        }
        metrics_.wave_boundaries++;
        metrics_.transfer_tickets++;
        metrics_.h2d_bytes += h2d_bytes;
        metrics_.miss_h2d_bytes += h2d_bytes;
        metrics_.mapping_h2d_bytes += n_expert_ * (sizeof(int32_t) + sizeof(float)) +
            route_capacity * (2 * sizeof(int32_t) + sizeof(float)) + token_capacity * sizeof(int32_t);

        const int32_t next_wave = wave_index + 1;
        if ((size_t) next_wave < state.wave_plan->waves.size()) {
            const uint32_t next_bank = (uint32_t) next_wave % 2;
            if (state.staged_waves[next_bank]) {
                throw std::runtime_error("duplicate demand MoE staged wave");
            }
            if (bank_pipeline_.has_compute_ticket(next_bank)) {
                retire_pipeline_bank(next_bank);
            } else if (bank_pipeline_.phase(next_bank) != llama_moe_bank_phase::idle) {
                throw std::runtime_error("next demand MoE bank has no compute completion ticket");
            }

            std::vector<int32_t> next_ids;
            next_ids.reserve(state.wave_plan->waves[(size_t) next_wave].size());
            for (uint32_t logical : state.wave_plan->waves[(size_t) next_wave]) {
                next_ids.push_back((int32_t) logical);
            }
            auto next_plan = state.cache.plan(
                next_ids, state.eamc_victim_priorities.empty() ? nullptr : &state.eamc_victim_priorities);
            const auto next_pipeline_ticket = bank_pipeline_.begin(il, next_bank, next_wave);
            active_pipeline_tickets.push_back(next_pipeline_ticket);
            const size_t lookahead_bytes = stage_experts(next_plan, next_bank);
            ggml_backend_event_record(transfer_ready_events_[next_bank].get(), transfer_backend_.get());
            if (!bank_pipeline_.mark_transfer_ready(next_pipeline_ticket)) {
                throw std::runtime_error("stale demand MoE lookahead transfer ticket");
            }
            if (state.pending_waves[next_bank]) {
                throw std::runtime_error("lookahead demand MoE bank already owns a cache ticket");
            }
            state.pending_waves[next_bank] = layer_state::pending_wave{
                state.cache.commit(next_plan, next_ticket_id_++),
                next_pipeline_ticket.generation,
                next_wave};
            metrics_.cache_hits += next_plan.hits;
            metrics_.cache_misses += next_plan.misses;
            metrics_.evictions += next_plan.evictions;
            metrics_.required_experts += next_plan.required.size();
            if (eamc_request != nullptr && !state.eamc_victim_priorities.empty()) {
                eamc_request->record_victim_selections(next_plan.evictions);
            }
            metrics_.h2d_bytes += lookahead_bytes;
            metrics_.miss_h2d_bytes += lookahead_bytes;
            metrics_.lookahead_h2d_bytes += lookahead_bytes;
            metrics_.lookahead_waves++;
            state.staged_waves[next_bank] = layer_state::staged_wave{
                next_wave, std::move(next_plan)};
        }
        if (eamc_request != nullptr && wave_index + 1 == wave_count) {
            submit_prefetch(*eamc_request, il);
        }
        return true;
    } catch (const std::exception & e) {
        for (auto it = active_pipeline_tickets.rbegin(); it != active_pipeline_tickets.rend(); ++it) {
            ggml_backend_event_record(transfer_ready_events_[it->bank].get(), transfer_backend_.get());
            ggml_backend_event_synchronize(transfer_ready_events_[it->bank].get());
            if (bank_pipeline_.cancel(*it)) {
                abort_pending(*it);
            } else {
                metrics_.stale_ticket_rejections++;
            }
        }
        metrics_.transfer_failures += !active_pipeline_tickets.empty();
        error = e.what();
        return false;
    }
}

bool llama_moe_demand_runtime::finish(
        ggml_backend_t compute_backend,
        ggml_tensor * page_table,
        int32_t wave_index,
        bool compute_succeeded,
        std::string & error) {
    std::lock_guard<std::mutex> lock(mutex_);
    try {
        if (compute_backend == nullptr || compute_backend == transfer_backend_.get() ||
                ggml_backend_get_device(compute_backend) != device_) {
            throw std::runtime_error("invalid demand MoE compute completion backend");
        }
        const layer_bank location = find_layer_bank(page_table);
        if (wave_index < 0 || location.bank != (uint32_t) wave_index % 2) {
            throw std::runtime_error("invalid demand MoE compute completion wave");
        }
        const auto ticket = bank_pipeline_.current(location.bank);
        if (bank_pipeline_.phase(location.bank) != llama_moe_bank_phase::transfer_ready ||
                ticket.layer != location.layer || ticket.wave != wave_index) {
            metrics_.stale_ticket_rejections++;
            throw std::runtime_error("stale or out-of-order demand MoE compute ticket");
        }

        ggml_backend_event_record(compute_done_events_[location.bank].get(), compute_backend);
        if (!bank_pipeline_.mark_compute_queued(ticket)) {
            metrics_.stale_ticket_rejections++;
            throw std::runtime_error("failed to publish demand MoE compute ticket");
        }
        metrics_.compute_tickets++;
        if (!compute_succeeded) {
            metrics_.compute_aborts++;
        }
        return true;
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
}

llama_moe_demand_metrics llama_moe_demand_runtime::metrics() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return metrics_;
}

uint32_t llama_moe_demand_runtime::n_layer() const {
    return (uint32_t) layers_.size();
}

uint32_t llama_moe_demand_runtime::n_expert() const {
    return n_expert_;
}

uint32_t llama_moe_demand_runtime::n_slots() const {
    return n_slots_;
}

uint32_t llama_moe_demand_runtime::n_cache_slots() const {
    return n_cache_slots_;
}

size_t llama_moe_demand_runtime::host_bytes() const {
    return store_.size();
}

size_t llama_moe_demand_runtime::gpu_bytes() const {
    return buffer_ ? ggml_backend_buffer_get_size(buffer_.get()) : 0;
}

void llama_moe_demand_runtime::cancel_prefetch(llama_moe_eamc_request & request) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!prefetch_enabled_ || !prefetch_queue_ || request.epoch() == 0) {
        return;
    }
    llama_moe_prefetch_runtime_delta delta;
    delta.canceled = prefetch_queue_->cancel_epoch(request.epoch());
    if (prefetch_in_flight_ && prefetch_in_flight_->task.request_epoch == request.epoch()) {
        ggml_backend_event_synchronize(prefetch_ready_event_.get());
        auto & cache = states_[prefetch_in_flight_->task.target_layer].cache;
        if (!cache.complete_prefetch(prefetch_in_flight_->slot_ticket)) {
            metrics_.stale_ticket_rejections++;
        }
        delta.completed++;
        delta.wasted_bytes += prefetch_in_flight_->bytes;
        prefetch_in_flight_.reset();
    }
    if (prediction_epoch_ == request.epoch()) {
        std::fill(predicted_experts_.begin(), predicted_experts_.end(), 0);
        prediction_epoch_ = 0;
    }
    request.record_prefetch_runtime(delta);
}

size_t llama_moe_demand_runtime::expert_bytes(uint32_t layer, uint32_t expert) const {
    size_t result = (size_t) find_entry(layer, expert, llama_moe_expert_kind::down).length;
    if (layers_[layer].gate_up != nullptr) {
        const uint64_t length = find_entry(layer, expert, llama_moe_expert_kind::gate_up).length;
        if (length > std::numeric_limits<size_t>::max() - result) {
            throw std::runtime_error("prefetch MoE expert size overflow");
        }
        result += (size_t) length;
    } else {
        for (const auto kind : {llama_moe_expert_kind::gate, llama_moe_expert_kind::up}) {
            const uint64_t length = find_entry(layer, expert, kind).length;
            if (length > std::numeric_limits<size_t>::max() - result) {
                throw std::runtime_error("prefetch MoE expert size overflow");
            }
            result += (size_t) length;
        }
    }
    return result;
}

void llama_moe_demand_runtime::reconcile_prefetch(
        uint32_t current_layer,
        const std::vector<int32_t> & logical_ids,
        llama_moe_eamc_request & request) {
    if (!prefetch_enabled_) {
        return;
    }
    llama_moe_prefetch_runtime_delta delta;
    if (prediction_epoch_ == request.epoch()) {
        const size_t row = (size_t) current_layer * n_expert_;
        std::vector<uint8_t> actual(n_expert_);
        for (int32_t logical : logical_ids) {
            if (logical >= 0 && (uint32_t) logical < n_expert_) {
                actual[(uint32_t) logical] = 1;
            }
        }
        for (uint32_t expert = 0; expert < n_expert_; ++expert) {
            if (predicted_experts_[row + expert]) {
                delta.prediction_candidates++;
                delta.prediction_true_positives += actual[expert];
                predicted_experts_[row + expert] = 0;
            }
            delta.demand_experts += actual[expert];
        }
        if (delta.prediction_candidates == 0) {
            delta.demand_experts = 0;
        }
    }
    if (!prefetch_in_flight_ || (prefetch_in_flight_->task.request_epoch == request.epoch() &&
            prefetch_in_flight_->task.target_layer > current_layer)) {
        request.record_prefetch_runtime(delta);
        return;
    }

    auto & in_flight = *prefetch_in_flight_;
    ggml_backend_event_synchronize(prefetch_ready_event_.get());
    auto & cache = states_[in_flight.task.target_layer].cache;
    delta.completed = 1;
    const bool valid = cache.complete_prefetch(in_flight.slot_ticket);
    const bool useful = valid && in_flight.task.request_epoch == request.epoch() &&
        in_flight.task.target_layer == current_layer &&
        std::find(logical_ids.begin(), logical_ids.end(), (int32_t) in_flight.task.logical_expert) != logical_ids.end();
    if (!valid) {
        metrics_.stale_ticket_rejections++;
    }
    if (useful) {
        delta.hits = 1;
        delta.useful_bytes = in_flight.bytes;
    } else {
        delta.wasted_bytes = in_flight.bytes;
    }
    prefetch_in_flight_.reset();
    request.record_prefetch_runtime(delta);
}

void llama_moe_demand_runtime::enqueue_prefetch(
        const llama_moe_eamc_decision & decision,
        llama_moe_eamc_request & request,
        uint32_t current_layer) {
    if (!prefetch_enabled_ || !prefetch_queue_) {
        return;
    }
    llama_moe_prefetch_runtime_delta delta;
    const uint64_t canceled = prefetch_queue_->cancel_stale(request.epoch(), current_layer);
    delta.canceled = canceled;
    delta.late = canceled;
    if (prediction_epoch_ != request.epoch()) {
        std::fill(predicted_experts_.begin(), predicted_experts_.end(), 0);
        prediction_epoch_ = request.epoch();
    }
    for (uint32_t target = current_layer + 1; target < layers_.size(); ++target) {
        std::vector<uint32_t> retained;
        uint64_t generation = 0;
        for (const auto & task : decision.prefetch_tasks) {
            if (task.target_layer == target) {
                retained.push_back(task.logical_expert);
                generation = task.prediction_generation;
            }
        }
        if (generation == 0) {
            continue;
        }
        delta.canceled += prefetch_queue_->cancel_superseded(
            request.epoch(), target, generation, retained);
        const size_t row = (size_t) target * n_expert_;
        std::fill(
            predicted_experts_.begin() + row,
            predicted_experts_.begin() + row + n_expert_, 0);
    }
    for (const auto & task : decision.prefetch_tasks) {
        predicted_experts_[(size_t) task.target_layer * n_expert_ + task.logical_expert] = 1;
        const auto submitted = prefetch_queue_->submit(task);
        if (submitted == llama_moe_prefetch_submit_result::inserted) {
            delta.enqueued++;
        } else if (submitted == llama_moe_prefetch_submit_result::replaced) {
            delta.enqueued++;
            delta.canceled++;
        } else if (submitted == llama_moe_prefetch_submit_result::coalesced) {
            delta.coalesced++;
        } else {
            delta.canceled++;
        }
    }
    delta.queue_peak = (uint32_t) prefetch_queue_->size();
    request.record_prefetch_runtime(delta);
}

void llama_moe_demand_runtime::submit_prefetch(
        llama_moe_eamc_request & request,
        uint32_t current_layer) {
    if (!prefetch_enabled_ || !prefetch_queue_ || prefetch_in_flight_) {
        return;
    }

    llama_moe_prefetch_runtime_delta delta;
    while (const auto next = prefetch_queue_->pop(request.epoch(), current_layer)) {
        const auto task = *next;
        auto & cache = states_[task.target_layer].cache;
        llama_moe_slot_plan plan;
        try {
            plan = cache.plan_prefetch(task.logical_expert);
        } catch (const std::runtime_error &) {
            delta.canceled++;
            continue;
        }
        if (plan.loads.empty()) {
            continue;
        }
        const auto slot_ticket = cache.commit_prefetch(plan);
        try {
            const size_t bytes = expert_bytes(task.target_layer, task.logical_expert);
            ensure_prefetch_staging(bytes);
            auto * data = static_cast<uint8_t *>(ggml_backend_buffer_get_base(prefetch_staging_.get()));
            size_t offset = 0;
            const auto & slots = layers_[task.target_layer];
            const auto & load = plan.loads.front();
            upload_slice(transfer_backend_.get(), slots.down, task.target_layer, task.logical_expert,
                load.slot, llama_moe_expert_kind::down, data, bytes, offset);
            if (slots.gate_up != nullptr) {
                upload_slice(transfer_backend_.get(), slots.gate_up, task.target_layer, task.logical_expert,
                    load.slot, llama_moe_expert_kind::gate_up, data, bytes, offset);
            } else {
                upload_slice(transfer_backend_.get(), slots.gate, task.target_layer, task.logical_expert,
                    load.slot, llama_moe_expert_kind::gate, data, bytes, offset);
                upload_slice(transfer_backend_.get(), slots.up, task.target_layer, task.logical_expert,
                    load.slot, llama_moe_expert_kind::up, data, bytes, offset);
            }
            if (offset != bytes) {
                throw std::runtime_error("prefetch MoE staging byte count mismatch");
            }
            ggml_backend_event_record(prefetch_ready_event_.get(), transfer_backend_.get());
            prefetch_in_flight_.emplace(prefetch_in_flight{task, slot_ticket, bytes});
            delta.submitted = 1;
            delta.h2d_bytes = bytes;
            delta.in_flight_peak = 1;
            break;
        } catch (...) {
            ggml_backend_event_record(prefetch_ready_event_.get(), transfer_backend_.get());
            ggml_backend_event_synchronize(prefetch_ready_event_.get());
            if (!cache.cancel_prefetch(slot_ticket)) {
                metrics_.stale_ticket_rejections++;
            }
            metrics_.transfer_failures++;
            delta.canceled++;
            break;
        }
    }
    request.record_prefetch_runtime(delta);
}

const llama_moe_store_entry & llama_moe_demand_runtime::find_entry(
        uint32_t layer,
        uint32_t expert,
        llama_moe_expert_kind kind) const {
    return store_.entry(layer, expert, kind);
}

void llama_moe_demand_runtime::validate_tensor_group(
        const llama_moe_static_source_layer & source,
        uint32_t layer) const {
    validate_source_tensor(source.down, find_entry(layer, 0, llama_moe_expert_kind::down));
    if (source.gate_up != nullptr) {
        validate_source_tensor(source.gate_up, find_entry(layer, 0, llama_moe_expert_kind::gate_up));
    } else {
        validate_source_tensor(source.gate, find_entry(layer, 0, llama_moe_expert_kind::gate));
        validate_source_tensor(source.up, find_entry(layer, 0, llama_moe_expert_kind::up));
    }
}

size_t llama_moe_demand_runtime::upload_slice(
        ggml_backend_t backend,
        ggml_tensor * dst,
        uint32_t layer,
        uint32_t expert,
        uint32_t slot,
        llama_moe_expert_kind kind,
        uint8_t * staging,
        size_t staging_size,
        size_t & staging_offset) {
    if (backend != transfer_backend_.get() || dst == nullptr || slot >= n_cache_slots_) {
        throw std::runtime_error("invalid demand MoE upload destination");
    }
    const auto & entry = find_entry(layer, expert, kind);
    const auto slice = store_.get(layer, expert, kind);
    if (slice.second != entry.length || slice.second != dst->nb[2]) {
        throw std::runtime_error("demand MoE slot size does not match manifest");
    }
    if (staging == nullptr || staging_offset > staging_size || slice.second > staging_size - staging_offset) {
        throw std::runtime_error("demand MoE pinned staging capacity exceeded");
    }
    std::memcpy(staging + staging_offset, slice.first, slice.second);
    ggml_backend_tensor_set_async(
        backend, dst, staging + staging_offset, (size_t) slot * dst->nb[2], slice.second);
    staging_offset += slice.second;
    return slice.second;
}

llama_moe_demand_runtime::layer_bank llama_moe_demand_runtime::find_layer_bank(
        const ggml_tensor * page_table) const {
    for (uint32_t il = 0; il < layers_.size(); ++il) {
        if (layers_[il].page_table == page_table) {
            return {il, 0};
        }
        if (layers_[il].page_table_alt == page_table) {
            return {il, 1};
        }
    }
    throw std::runtime_error("demand MoE boundary has an unknown page table");
}

void llama_moe_demand_runtime::release_pending(const llama_moe_bank_ticket & pipeline_ticket) {
    if (pipeline_ticket.layer >= states_.size() || pipeline_ticket.bank >= 2) {
        metrics_.stale_ticket_rejections++;
        throw std::runtime_error("demand MoE pipeline ticket is out of range");
    }
    auto & state = states_[pipeline_ticket.layer];
    auto & pending = state.pending_waves[pipeline_ticket.bank];
    if (!pending) {
        return;
    }
    if (pending->pipeline_generation != pipeline_ticket.generation ||
            pending->wave != pipeline_ticket.wave) {
        metrics_.stale_ticket_rejections++;
        throw std::runtime_error("demand MoE pipeline and cache tickets disagree");
    }
    if (!state.cache.complete(pending->slot_ticket) || !state.cache.release(pending->slot_ticket)) {
        metrics_.stale_ticket_rejections++;
        throw std::runtime_error("stale demand MoE completion ticket");
    }
    pending.reset();
}

void llama_moe_demand_runtime::abort_pending(const llama_moe_bank_ticket & pipeline_ticket) {
    if (pipeline_ticket.layer >= states_.size() || pipeline_ticket.bank >= 2) {
        metrics_.stale_ticket_rejections++;
        throw std::runtime_error("demand MoE pipeline ticket is out of range");
    }
    auto & pending = states_[pipeline_ticket.layer].pending_waves[pipeline_ticket.bank];
    if (!pending) {
        return;
    }
    if (pending->pipeline_generation != pipeline_ticket.generation ||
            pending->wave != pipeline_ticket.wave) {
        metrics_.stale_ticket_rejections++;
        throw std::runtime_error("demand MoE pipeline and cache tickets disagree");
    }
    if (!states_[pipeline_ticket.layer].cache.abort(pending->slot_ticket)) {
        metrics_.stale_ticket_rejections++;
        throw std::runtime_error("stale demand MoE abort ticket");
    }
    pending.reset();
}

void llama_moe_demand_runtime::retire_pipeline_bank(uint32_t bank) {
    if (bank >= 2 || !bank_pipeline_.has_compute_ticket(bank)) {
        return;
    }
    const auto pipeline_ticket = bank_pipeline_.current(bank);
    const auto reuse_start = std::chrono::steady_clock::now();
    ggml_backend_event_synchronize(transfer_ready_events_[bank].get());
    const auto reuse_end = std::chrono::steady_clock::now();
    metrics_.staging_wait_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
        reuse_end - reuse_start).count();
    metrics_.demand_stall_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
        reuse_end - reuse_start).count();
    ggml_backend_event_wait(transfer_backend_.get(), compute_done_events_[bank].get());
    metrics_.compute_done_waits++;
    metrics_.bank_reuses++;
    release_pending(pipeline_ticket);
    if (!bank_pipeline_.retire(pipeline_ticket)) {
        metrics_.stale_ticket_rejections++;
        throw std::runtime_error("failed to retire demand MoE pipeline ticket");
    }
}

void llama_moe_demand_runtime::ensure_router_staging(size_t size) {
    if (size == 0) {
        throw std::runtime_error("demand MoE router staging size is zero");
    }
    if (router_staging_ && router_staging_size_ >= size) {
        return;
    }
    router_staging_.reset(ggml_backend_buft_alloc_buffer(host_buft_, size));
    if (!router_staging_) {
        throw std::runtime_error("failed to allocate demand MoE router staging");
    }
    router_staging_size_ = size;
}

void llama_moe_demand_runtime::ensure_route_staging(uint32_t bank, size_t route_capacity) {
    if (bank >= 2 || route_capacity == 0) {
        throw std::runtime_error("demand MoE route staging capacity is zero");
    }
    if (route_staging_[bank] && route_staging_capacity_[bank] >= route_capacity) {
        return;
    }
    if (route_capacity > std::numeric_limits<size_t>::max() / (3 * sizeof(int32_t) + sizeof(float))) {
        throw std::runtime_error("demand MoE route staging size overflow");
    }
    const size_t bytes = route_capacity * (3 * sizeof(int32_t) + sizeof(float));
    route_staging_[bank].reset(ggml_backend_buft_alloc_buffer(host_buft_, bytes));
    if (!route_staging_[bank]) {
        throw std::runtime_error("failed to allocate demand MoE route staging");
    }
    route_staging_capacity_[bank] = route_capacity;
}

void llama_moe_demand_runtime::ensure_transfer_staging(uint32_t bank, size_t size) {
    if (bank >= 2 || size == 0 || size > max_transfer_staging_size_) {
        throw std::runtime_error("invalid demand MoE transfer staging size");
    }
    if (transfer_staging_[bank] && transfer_staging_size_[bank] >= size) {
        return;
    }
    const size_t previous = transfer_staging_size_[bank];
    transfer_staging_[bank].reset(ggml_backend_buft_alloc_buffer(host_buft_, size));
    if (!transfer_staging_[bank]) {
        throw std::runtime_error("failed to allocate bounded demand MoE transfer staging");
    }
    transfer_staging_size_[bank] = size;
    metrics_.pinned_staging_bytes += size - previous;
}

void llama_moe_demand_runtime::ensure_prefetch_staging(size_t size) {
    if (!prefetch_enabled_ || size == 0 || size > max_transfer_staging_size_) {
        throw std::runtime_error("invalid prefetch MoE staging size");
    }
    if (prefetch_staging_ && prefetch_staging_size_ >= size) {
        return;
    }
    const size_t previous = prefetch_staging_size_;
    prefetch_staging_.reset(ggml_backend_buft_alloc_buffer(host_buft_, size));
    if (!prefetch_staging_) {
        throw std::runtime_error("failed to allocate bounded prefetch MoE staging");
    }
    prefetch_staging_size_ = size;
    metrics_.pinned_staging_bytes += size - previous;
}
