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

    const size_t n_tensors = sources.size() * 5 + 1;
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
        slots.down = create_slot_tensor(
            ctx_.get(), source.down, n_expert, n_slots, "blk." + std::to_string(il) + ".ffn_down_demand_slots.weight");
        if (source.gate_up != nullptr) {
            slots.gate_up = create_slot_tensor(
                ctx_.get(), source.gate_up, n_expert, n_slots, "blk." + std::to_string(il) + ".ffn_gate_up_demand_slots.weight");
        } else {
            slots.gate = create_slot_tensor(
                ctx_.get(), source.gate, n_expert, n_slots, "blk." + std::to_string(il) + ".ffn_gate_demand_slots.weight");
            slots.up = create_slot_tensor(
                ctx_.get(), source.up, n_expert, n_slots, "blk." + std::to_string(il) + ".ffn_up_demand_slots.weight");
        }
        layers_.push_back(slots);
        states_.emplace_back(n_expert, n_slots);
    }

    buffer_.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_.get(), buft));
    if (!buffer_) {
        throw std::runtime_error("failed to allocate bounded demand MoE GPU slots");
    }
    ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    page_table_staging_.reset(ggml_backend_buft_alloc_buffer(host_buft_, n_expert * sizeof(int32_t)));
    if (!page_table_staging_) {
        throw std::runtime_error("failed to allocate demand MoE page-table staging");
    }
    std::vector<int32_t> absent(n_expert, -1);
    for (const auto & slots : layers_) {
        ggml_backend_tensor_set(slots.page_table, absent.data(), 0, absent.size() * sizeof(absent[0]));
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

        const uint32_t il = find_layer(page_table);
        const size_t bytes = ggml_nbytes(logical_ids);
        ensure_router_staging(bytes);
        void * router_data = ggml_backend_buffer_get_base(router_staging_.get());

        const auto wait_start = std::chrono::steady_clock::now();
        ggml_backend_tensor_get_async(ids_backend, logical_ids, router_data, 0, bytes);
        ggml_backend_event_record(router_event_.get(), ids_backend);
        ggml_backend_event_synchronize(router_event_.get());
        const auto wait_end = std::chrono::steady_clock::now();
        metrics_.router_event_wait_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
            wait_end - wait_start).count();

        auto & state = states_[il];
        if (state.pending_ticket) {
            if (!state.cache.complete(*state.pending_ticket) || !state.cache.release(*state.pending_ticket)) {
                metrics_.stale_ticket_rejections++;
                throw std::runtime_error("stale demand MoE completion ticket");
            }
            state.pending_ticket.reset();
        }

        std::vector<int32_t> ids(bytes / sizeof(int32_t));
        std::memcpy(ids.data(), router_data, bytes);

        llama_moe_slot_plan plan;
        try {
            plan = state.cache.plan(ids);
        } catch (const std::length_error &) {
            metrics_.capacity_failures++;
            throw;
        }

        size_t h2d_bytes = 0;
        const auto & slots = layers_[il];
        for (const auto & load : plan.loads) {
            h2d_bytes += upload_slice(compute_backend, slots.down, il, load.logical_expert, load.slot,
                llama_moe_expert_kind::down);
            if (slots.gate_up != nullptr) {
                h2d_bytes += upload_slice(compute_backend, slots.gate_up, il, load.logical_expert, load.slot,
                    llama_moe_expert_kind::gate_up);
            } else {
                h2d_bytes += upload_slice(compute_backend, slots.gate, il, load.logical_expert, load.slot,
                    llama_moe_expert_kind::gate);
                h2d_bytes += upload_slice(compute_backend, slots.up, il, load.logical_expert, load.slot,
                    llama_moe_expert_kind::up);
            }
        }

        if (!plan.loads.empty()) {
            void * table_data = ggml_backend_buffer_get_base(page_table_staging_.get());
            std::memcpy(table_data, plan.page_table_after.data(), n_expert_ * sizeof(int32_t));
            ggml_backend_tensor_set_async(
                compute_backend, page_table, table_data, 0, n_expert_ * sizeof(int32_t));
            ggml_backend_event_record(transfer_event_.get(), compute_backend);
            metrics_.transfer_tickets++;

        }

        state.pending_ticket = state.cache.commit(plan, next_ticket_id_++);
        metrics_.router_boundaries++;
        metrics_.logical_ids += ids.size();
        metrics_.cache_hits += plan.hits;
        metrics_.cache_misses += plan.misses;
        metrics_.evictions += plan.evictions;
        metrics_.h2d_bytes += h2d_bytes;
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
        llama_moe_expert_kind kind) {
    if (dst == nullptr || slot >= n_slots_) {
        throw std::runtime_error("invalid demand MoE upload destination");
    }
    const auto & entry = find_entry(layer, expert, kind);
    const auto slice = store_.get(layer, expert, kind);
    if (slice.second != entry.length || slice.second != dst->nb[2]) {
        throw std::runtime_error("demand MoE slot size does not match manifest");
    }
    ggml_backend_tensor_set_async(backend, dst, slice.first, (size_t) slot * dst->nb[2], slice.second);
    return slice.second;
}

uint32_t llama_moe_demand_runtime::find_layer(const ggml_tensor * page_table) const {
    for (uint32_t il = 0; il < layers_.size(); ++il) {
        if (layers_[il].page_table == page_table) {
            return il;
        }
    }
    throw std::runtime_error("demand MoE boundary has an unknown page table");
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
