#include "llama-moe-static.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

llama_moe_static_page_table::llama_moe_static_page_table(
        uint32_t n_expert,
        const std::vector<uint32_t> & slot_to_logical,
        bool require_complete) :
    logical_to_slot_(n_expert, -1),
    slot_to_logical_(slot_to_logical) {
    if (n_expert == 0 || slot_to_logical.empty() || slot_to_logical.size() > n_expert) {
        throw std::invalid_argument("invalid static MoE page table dimensions");
    }

    for (size_t slot = 0; slot < slot_to_logical.size(); ++slot) {
        const uint32_t logical = slot_to_logical[slot];
        if (logical >= n_expert) {
            throw std::invalid_argument("static MoE page table expert is out of range");
        }
        if (logical_to_slot_[logical] != -1) {
            throw std::invalid_argument("static MoE page table contains a duplicate expert");
        }
        if (slot > (size_t) std::numeric_limits<int32_t>::max()) {
            throw std::invalid_argument("static MoE slot index exceeds int32 range");
        }
        logical_to_slot_[logical] = (int32_t) slot;
    }

    if (require_complete && std::any_of(
            logical_to_slot_.begin(), logical_to_slot_.end(), [](int32_t slot) { return slot < 0; })) {
        throw std::invalid_argument("Phase 3 static MoE page table must be full resident");
    }
}

llama_moe_static_page_table llama_moe_static_page_table::identity(uint32_t n_expert) {
    std::vector<uint32_t> slots(n_expert);
    std::iota(slots.begin(), slots.end(), 0);
    return llama_moe_static_page_table(n_expert, slots, true);
}

int32_t llama_moe_static_page_table::slot(uint32_t logical_expert) const {
    if (logical_expert >= logical_to_slot_.size()) {
        throw std::out_of_range("static MoE logical expert is out of range");
    }
    const int32_t result = logical_to_slot_[logical_expert];
    if (result < 0) {
        throw std::out_of_range("static MoE logical expert is absent");
    }
    return result;
}

uint32_t llama_moe_static_page_table::n_expert() const {
    return (uint32_t) logical_to_slot_.size();
}

uint32_t llama_moe_static_page_table::n_slots() const {
    return (uint32_t) slot_to_logical_.size();
}

const std::vector<int32_t> & llama_moe_static_page_table::logical_to_slot() const {
    return logical_to_slot_;
}

const std::vector<uint32_t> & llama_moe_static_page_table::slot_to_logical() const {
    return slot_to_logical_;
}

namespace {

ggml_tensor * create_slot_tensor(
        ggml_context * ctx,
        const ggml_tensor * source,
        uint32_t n_expert,
        const std::string & name) {
    if (source == nullptr || source->ne[2] != n_expert || source->ne[3] != 1) {
        throw std::runtime_error("invalid static MoE source tensor shape");
    }
    ggml_tensor * result = ggml_new_tensor_3d(ctx, source->type, source->ne[0], source->ne[1], n_expert);
    ggml_set_name(result, name.c_str());
    return result;
}

void validate_source_tensor(const ggml_tensor * source, const llama_moe_store_entry & entry) {
    if (source == nullptr || source->type != entry.type || entry.n_dims != 3 ||
            entry.tensor_name != ggml_get_name(source)) {
        throw std::runtime_error("static MoE source tensor identity does not match manifest");
    }
    for (size_t dim = 0; dim < GGML_MAX_DIMS; ++dim) {
        if ((uint64_t) source->ne[dim] != entry.ne[dim] || (uint64_t) source->nb[dim] != entry.nb[dim]) {
            throw std::runtime_error("static MoE source tensor layout does not match manifest");
        }
    }
}

} // namespace

llama_moe_static_runtime::llama_moe_static_runtime(
        const std::string & store_path,
        const llama_moe_sha256 & source_model_sha256,
        const std::string & architecture,
        uint32_t n_layer,
        uint32_t n_expert,
        ggml_backend_dev_t device,
        ggml_backend_buffer_type_t buft,
        const std::vector<llama_moe_static_source_layer> & sources) :
    store_(store_path, &source_model_sha256),
    n_expert_(n_expert) {
    const auto & manifest = store_.manifest();
    if (architecture != manifest.architecture || n_layer != manifest.n_layer ||
            n_expert != manifest.n_expert || sources.size() != n_layer) {
        throw std::runtime_error("static MoE store dimensions do not match model");
    }
    if (device == nullptr || buft == nullptr || ggml_backend_buft_get_device(buft) != device ||
            ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        throw std::runtime_error("Phase 3 static MoE slots require one GPU buffer type");
    }

    const size_t n_tensors = sources.size() * 5 + 1;
    ggml_init_params ctx_params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * n_tensors,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_.reset(ggml_init(ctx_params));
    if (!ctx_) {
        throw std::runtime_error("failed to create static MoE slot context");
    }

    page_tables_.reserve(n_layer);
    layers_.reserve(n_layer);
    for (uint32_t il = 0; il < n_layer; ++il) {
        const auto & source = sources[il];
        if (source.layer != il || source.down == nullptr ||
                ((source.gate_up == nullptr) == (source.gate == nullptr || source.up == nullptr))) {
            throw std::runtime_error("invalid static MoE expert group");
        }

        page_tables_.push_back(llama_moe_static_page_table::identity(n_expert));

        llama_moe_static_slot_layer slots;
        slots.layer = il;
        slots.page_table = ggml_new_tensor_2d(ctx_.get(), GGML_TYPE_I32, 1, n_expert);
        ggml_set_name(slots.page_table, ("blk." + std::to_string(il) + ".moe_page_table").c_str());
        slots.down = create_slot_tensor(
            ctx_.get(), source.down, n_expert, "blk." + std::to_string(il) + ".ffn_down_slots.weight");
        if (source.gate_up != nullptr) {
            slots.gate_up = create_slot_tensor(
                ctx_.get(), source.gate_up, n_expert, "blk." + std::to_string(il) + ".ffn_gate_up_slots.weight");
        } else {
            slots.gate = create_slot_tensor(
                ctx_.get(), source.gate, n_expert, "blk." + std::to_string(il) + ".ffn_gate_slots.weight");
            slots.up = create_slot_tensor(
                ctx_.get(), source.up, n_expert, "blk." + std::to_string(il) + ".ffn_up_slots.weight");
        }
        layers_.push_back(slots);
    }

    buffer_.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_.get(), buft));
    if (!buffer_) {
        throw std::runtime_error("failed to allocate static MoE GPU slots");
    }
    ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    for (uint32_t il = 0; il < n_layer; ++il) {
        const auto & source = sources[il];
        const auto & slots = layers_[il];
        const auto & table = page_tables_[il].logical_to_slot();
        ggml_backend_tensor_set(slots.page_table, table.data(), 0, table.size() * sizeof(table[0]));
        upload_tensor(slots.down, source.down, il, llama_moe_expert_kind::down);
        if (source.gate_up != nullptr) {
            upload_tensor(slots.gate_up, source.gate_up, il, llama_moe_expert_kind::gate_up);
        } else {
            upload_tensor(slots.gate, source.gate, il, llama_moe_expert_kind::gate);
            upload_tensor(slots.up, source.up, il, llama_moe_expert_kind::up);
        }
    }
}

const llama_moe_store_entry & llama_moe_static_runtime::find_entry(
        uint32_t layer,
        uint32_t expert,
        llama_moe_expert_kind kind) const {
    return store_.entry(layer, expert, kind);
}

void llama_moe_static_runtime::upload_tensor(
        ggml_tensor * dst,
        const ggml_tensor * source,
        uint32_t layer,
        llama_moe_expert_kind kind) {
    const auto & first_entry = find_entry(layer, 0, kind);
    validate_source_tensor(source, first_entry);
    const auto first = store_.get(layer, 0, kind);
    if (first.second != dst->nb[2] || first.second != first_entry.length) {
        throw std::runtime_error("static MoE slot size does not match manifest");
    }

    size_t source_stride = first.second;
    if (n_expert_ > 1) {
        const auto second = store_.get(layer, 1, kind);
        source_stride = (size_t) (second.first - first.first);
        if (source_stride < first.second) {
            throw std::runtime_error("static MoE store slices overlap");
        }
    }

    for (uint32_t expert = 0; expert < n_expert_; ++expert) {
        const auto & entry = find_entry(layer, expert, kind);
        const auto slice = store_.get(layer, expert, kind);
        if (slice.first != first.first + (size_t) expert * source_stride ||
                slice.second != first.second || entry.length != first.second) {
            throw std::runtime_error("static MoE store slices are not uniformly strided");
        }
    }

    ggml_backend_tensor_set_2d(
        dst, first.first, 0, first.second, n_expert_, dst->nb[2], source_stride);
}

const llama_moe_static_slot_layer & llama_moe_static_runtime::layer(uint32_t layer) const {
    if (layer >= layers_.size()) {
        throw std::out_of_range("static MoE layer is out of range");
    }
    return layers_[layer];
}

const llama_moe_static_page_table & llama_moe_static_runtime::page_table(uint32_t layer) const {
    if (layer >= page_tables_.size()) {
        throw std::out_of_range("static MoE page-table layer is out of range");
    }
    return page_tables_[layer];
}

uint32_t llama_moe_static_runtime::n_layer() const {
    return (uint32_t) layers_.size();
}

uint32_t llama_moe_static_runtime::n_expert() const {
    return n_expert_;
}

size_t llama_moe_static_runtime::host_bytes() const {
    return store_.size();
}

size_t llama_moe_static_runtime::gpu_bytes() const {
    return buffer_ ? ggml_backend_buffer_get_size(buffer_.get()) : 0;
}
