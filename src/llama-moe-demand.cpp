#include "llama-moe-demand.h"

#include "ggml.h"

#include <algorithm>
#include <chrono>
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
        uint32_t n_slots,
        uint32_t bank,
        uint32_t wave_index) {
    if (logical_ids.empty() || n_expert_used == 0 || logical_ids.size() % n_expert_used != 0 ||
            n_slots < n_expert_used || bank >= 2 || wave_index >= plan.max_waves ||
            page_table.empty()) {
        throw std::invalid_argument("invalid MoE packed-route dimensions");
    }

    const size_t n_tokens = logical_ids.size() / n_expert_used;
    llama_moe_packed_routes result;
    result.route_indices.resize(logical_ids.size());
    result.token_indices.resize(n_tokens);
    result.physical_slots.resize(logical_ids.size());
    result.presence.resize(logical_ids.size());
    const int32_t bank_offset = (int32_t) (bank * n_slots);

    for (size_t token = 0; token < n_tokens; ++token) {
        result.token_indices[token] = (int32_t) token;
        for (size_t route = 0; route < n_expert_used; ++route) {
            const size_t index = token * n_expert_used + route;
            result.route_indices[index] = (int32_t) index;
            result.physical_slots[index] = bank_offset + (int32_t) route;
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
        std::vector<uint8_t> used_slots(n_slots);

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
            if (slot < 0 || (uint32_t) slot >= n_slots || used_slots[(size_t) slot]) {
                throw std::runtime_error("MoE packed route has an invalid or duplicate active slot");
            }
            result.physical_slots[packed] = bank_offset + slot;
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
            result.physical_slots[packed] = bank_offset + (int32_t) dummy_slot;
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

llama_moe_slot_plan llama_moe_lru_slot_cache::plan(const std::vector<int32_t> & logical_ids) const {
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
            for (size_t i = 0; i < result.slots_after.size(); ++i) {
                const auto & candidate = result.slots_after[i];
                if (protected_slots[i] || candidate.references != 0 ||
                        candidate.state != llama_moe_slot_state::resident) {
                    continue;
                }
                if (candidate.last_used < oldest) {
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
        ggml_backend_dev_t device,
        ggml_backend_buffer_type_t buft,
        const std::vector<llama_moe_static_source_layer> & sources) :
    store_(store_path, &source_model_sha256),
    device_(device),
    n_expert_(n_expert),
    n_expert_used_(n_expert_used),
    n_slots_(n_slots) {
    const auto & manifest = store_.manifest();
    if (architecture != manifest.architecture || n_layer != manifest.n_layer ||
            n_expert != manifest.n_expert || sources.size() != n_layer) {
        throw std::runtime_error("demand MoE store dimensions do not match model");
    }
    if (n_slots < n_expert_used || n_slots > n_expert) {
        throw std::runtime_error("Phase 4 slots per layer must cover decode top-k and not exceed expert count");
    }
    if (device == nullptr || buft == nullptr || ggml_backend_buft_get_device(buft) != device ||
            ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        throw std::runtime_error("Phase 4 demand MoE slots require one GPU buffer type");
    }

    host_buft_ = ggml_backend_dev_host_buffer_type(device);
    if (host_buft_ == nullptr) {
        throw std::runtime_error("Phase 4 demand MoE slots require pinned host staging support");
    }
    router_event_.reset(ggml_backend_event_new(device));
    transfer_event_.reset(ggml_backend_event_new(device));
    if (!router_event_ || !transfer_event_) {
        throw std::runtime_error("Phase 4 demand MoE slots require backend event support");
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
        states_.emplace_back(n_expert, n_slots);
    }

    buffer_.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_.get(), buft));
    if (!buffer_) {
        throw std::runtime_error("failed to allocate bounded demand MoE GPU slots");
    }
    ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(buffer_.get(), 0);

    page_table_staging_.reset(ggml_backend_buft_alloc_buffer(host_buft_, n_expert * sizeof(int32_t)));
    presence_staging_.reset(ggml_backend_buft_alloc_buffer(host_buft_, n_expert * sizeof(float)));
    if (!page_table_staging_ || !presence_staging_) {
        throw std::runtime_error("failed to allocate demand MoE mapping staging");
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

llama_moe_demand_runtime::~llama_moe_demand_runtime() = default;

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
        std::string & error) {
    std::lock_guard<std::mutex> lock(mutex_);
    try {
        if (ids_backend == nullptr || compute_backend == nullptr || ids_backend != compute_backend ||
                ggml_backend_get_device(ids_backend) != device_ ||
                ggml_backend_get_device(compute_backend) != device_) {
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

        const auto wait_start = std::chrono::steady_clock::now();
        void * router_data = nullptr;
        if (wave_index == 0) {
            ensure_router_staging(bytes);
            router_data = ggml_backend_buffer_get_base(router_staging_.get());
            ggml_backend_tensor_get_async(ids_backend, logical_ids, router_data, 0, bytes);
        }
        ggml_backend_event_record(router_event_.get(), ids_backend);
        ggml_backend_event_synchronize(router_event_.get());
        const auto wait_end = std::chrono::steady_clock::now();
        metrics_.router_event_wait_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
            wait_end - wait_start).count();

        auto & state = states_[il];
        if (wave_index == 0) {
            release_pending(state, 0);
            release_pending(state, 1);

            std::vector<int32_t> ids(bytes / sizeof(int32_t));
            std::memcpy(ids.data(), router_data, bytes);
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
        } else {
            release_pending(state, bank);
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
            ensure_route_staging(route_capacity);
        }
        if (nonempty) {
            std::vector<int32_t> wave_ids;
            wave_ids.reserve(state.wave_plan->waves[(size_t) wave_index].size());
            for (uint32_t logical : state.wave_plan->waves[(size_t) wave_index]) {
                wave_ids.push_back((int32_t) logical);
            }
            cache_plan = state.caches[bank].plan(wave_ids);

            for (const auto & load : cache_plan.loads) {
                h2d_bytes += upload_slice(compute_backend, slots.down, il, load.logical_expert, load.slot,
                    bank, llama_moe_expert_kind::down);
                if (slots.gate_up != nullptr) {
                    h2d_bytes += upload_slice(compute_backend, slots.gate_up, il, load.logical_expert, load.slot,
                        bank, llama_moe_expert_kind::gate_up);
                } else {
                    h2d_bytes += upload_slice(compute_backend, slots.gate, il, load.logical_expert, load.slot,
                        bank, llama_moe_expert_kind::gate);
                    h2d_bytes += upload_slice(compute_backend, slots.up, il, load.logical_expert, load.slot,
                        bank, llama_moe_expert_kind::up);
                }
            }
        }

        std::vector<int32_t> safe_page(n_expert_, 0);
        std::vector<float> presence(n_expert_, 0.0f);
        if (nonempty) {
            for (uint32_t logical : state.wave_plan->waves[(size_t) wave_index]) {
                const int32_t slot = cache_plan.page_table_after[logical];
                if (slot < 0 || (uint32_t) slot >= n_slots_) {
                    throw std::runtime_error("demand MoE wave lost a required expert mapping");
                }
                safe_page[logical] = slot + (int32_t) (bank * n_slots_);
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
                n_expert_used_, n_slots_, bank, (uint32_t) wave_index);
        }

        void * table_data = ggml_backend_buffer_get_base(page_table_staging_.get());
        void * presence_data = ggml_backend_buffer_get_base(presence_staging_.get());
        std::memcpy(table_data, safe_page.data(), n_expert_ * sizeof(int32_t));
        std::memcpy(presence_data, presence.data(), n_expert_ * sizeof(float));
        ggml_backend_tensor_set_async(
            compute_backend, page_table, table_data, 0, n_expert_ * sizeof(int32_t));
        ggml_tensor * presence_table = bank == 0 ? slots.presence_table : slots.presence_table_alt;
        ggml_backend_tensor_set_async(
            compute_backend, presence_table, presence_data, 0, n_expert_ * sizeof(float));
        if (packed_routes) {
            auto * route_data = static_cast<uint8_t *>(ggml_backend_buffer_get_base(route_staging_.get()));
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
            ggml_backend_tensor_set(
                route_indices, route_map_data, 0, route_capacity * sizeof(route_map_data[0]));
            ggml_backend_tensor_set(
                token_indices, token_map_data, 0, token_capacity * sizeof(token_map_data[0]));
            ggml_backend_tensor_set(
                route_presence, route_mask_data, 0, route_capacity * sizeof(route_mask_data[0]));
            ggml_backend_tensor_set(
                physical_slots, physical_map_data, 0, route_capacity * sizeof(physical_map_data[0]));
        }
        ggml_backend_event_record(transfer_event_.get(), compute_backend);

        if (nonempty) {
            state.pending_tickets[bank] = state.caches[bank].commit(cache_plan, next_ticket_id_++);
            metrics_.cache_hits += cache_plan.hits;
            metrics_.cache_misses += cache_plan.misses;
            metrics_.evictions += cache_plan.evictions;
            metrics_.expert_waves++;
            metrics_.wave_routes += state.wave_plan->route_counts[(size_t) wave_index];
            metrics_.wave_active_experts += state.wave_plan->waves[(size_t) wave_index].size();
        } else {
            metrics_.empty_waves++;
        }
        metrics_.wave_boundaries++;
        metrics_.transfer_tickets++;
        metrics_.h2d_bytes += h2d_bytes;
        metrics_.mapping_h2d_bytes += n_expert_ * (sizeof(int32_t) + sizeof(float)) +
            route_capacity * (2 * sizeof(int32_t) + sizeof(float)) + token_capacity * sizeof(int32_t);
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

size_t llama_moe_demand_runtime::host_bytes() const {
    return store_.size();
}

size_t llama_moe_demand_runtime::gpu_bytes() const {
    return buffer_ ? ggml_backend_buffer_get_size(buffer_.get()) : 0;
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
        uint32_t bank,
        llama_moe_expert_kind kind) {
    if (dst == nullptr || slot >= n_slots_ || bank >= 2) {
        throw std::runtime_error("invalid demand MoE upload destination");
    }
    const auto & entry = find_entry(layer, expert, kind);
    const auto slice = store_.get(layer, expert, kind);
    if (slice.second != entry.length || slice.second != dst->nb[2]) {
        throw std::runtime_error("demand MoE slot size does not match manifest");
    }
    const size_t physical_slot = (size_t) bank * n_slots_ + slot;
    ggml_backend_tensor_set_async(backend, dst, slice.first, physical_slot * dst->nb[2], slice.second);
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

void llama_moe_demand_runtime::release_pending(layer_state & state, uint32_t bank) {
    if (bank >= state.pending_tickets.size() || !state.pending_tickets[bank]) {
        return;
    }
    const auto & ticket = *state.pending_tickets[bank];
    if (!state.caches[bank].complete(ticket) || !state.caches[bank].release(ticket)) {
        metrics_.stale_ticket_rejections++;
        throw std::runtime_error("stale demand MoE completion ticket");
    }
    state.pending_tickets[bank].reset();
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

void llama_moe_demand_runtime::ensure_route_staging(size_t route_capacity) {
    if (route_capacity == 0) {
        throw std::runtime_error("demand MoE route staging capacity is zero");
    }
    if (route_staging_ && route_staging_capacity_ >= route_capacity) {
        return;
    }
    const size_t bytes = route_capacity * (3 * sizeof(int32_t) + sizeof(float));
    route_staging_.reset(ggml_backend_buft_alloc_buffer(host_buft_, bytes));
    if (!route_staging_) {
        throw std::runtime_error("failed to allocate demand MoE route staging");
    }
    route_staging_capacity_ = route_capacity;
}
