#include "llama-moe-telemetry.h"

#include "llama-graph.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <stdexcept>

namespace {

constexpr size_t MIN_PENDING_BYTES = 16u * 1024u * 1024u;

bool is_data_phase(llama_moe_activation_phase phase) {
    return phase == LLAMA_MOE_ACTIVATION_PHASE_PREFILL ||
           phase == LLAMA_MOE_ACTIVATION_PHASE_DECODE;
}

} // namespace

llama_moe_activation_telemetry::llama_moe_activation_telemetry(
        uint32_t n_layer,
        uint32_t n_expert,
        uint32_t n_expert_used,
        uint32_t n_ubatch) :
    n_layer_(n_layer),
    n_expert_(n_expert),
    n_expert_used_(n_expert_used) {
    if (n_layer == 0 || n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert) {
        throw std::invalid_argument("invalid MoE activation telemetry dimensions");
    }

    const size_t matrix_size = (size_t) n_layer * n_expert;
    prefill_.counts.resize(matrix_size);
    prefill_.tokens_per_layer.resize(n_layer);
    decode_.counts.resize(matrix_size);
    decode_.tokens_per_layer.resize(n_layer);

    const size_t bytes_per_graph = (size_t) n_layer * n_expert_used * n_ubatch * sizeof(int32_t);
    max_pending_bytes_ = std::max(MIN_PENDING_BYTES, 2 * bytes_per_graph);
}

void llama_moe_activation_telemetry::set_phase(llama_moe_activation_phase phase) {
    if (phase != LLAMA_MOE_ACTIVATION_PHASE_AUTO && !is_data_phase(phase)) {
        throw std::invalid_argument("invalid MoE activation phase");
    }
    phase_ = phase;
}

llama_moe_activation_phase llama_moe_activation_telemetry::resolve_phase(uint32_t n_tokens) const {
    if (phase_ != LLAMA_MOE_ACTIVATION_PHASE_AUTO) {
        return phase_;
    }
    return n_tokens > 1 ? LLAMA_MOE_ACTIVATION_PHASE_PREFILL : LLAMA_MOE_ACTIVATION_PHASE_DECODE;
}

bool llama_moe_activation_telemetry::enqueue(
        llama_moe_activation_phase phase,
        const std::vector<llm_graph_moe_router> & routers,
        ggml_backend_sched_t sched) {
    if (!is_data_phase(phase) || routers.empty()) {
        return true;
    }

    size_t bytes = 0;
    for (const auto & router : routers) {
        const ggml_tensor * tensor = router.tensor;
        if (tensor == nullptr || tensor->type != GGML_TYPE_I32 || tensor->ne[2] != 1 || tensor->ne[3] != 1 ||
                tensor->nb[0] != sizeof(int32_t)) {
            throw std::runtime_error("invalid MoE router trace tensor layout");
        }
        bytes += (size_t) tensor->ne[0] * tensor->ne[1] * sizeof(int32_t);
    }

    if (!pending_.empty() && pending_bytes_ + bytes > max_pending_bytes_) {
        return false;
    }

    std::vector<pending_group> groups;
    groups.reserve(2);

    for (const auto & router : routers) {
        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, router.tensor);
        if (backend == nullptr) {
            throw std::runtime_error("MoE router trace tensor has no backend");
        }

        auto it = std::find_if(groups.begin(), groups.end(), [&](const pending_group & group) {
            return group.backend == backend;
        });
        if (it == groups.end()) {
            groups.push_back({});
            it = std::prev(groups.end());
            it->phase = phase;
            it->backend = backend;
        }

        const size_t size = (size_t) router.tensor->ne[0] * router.tensor->ne[1] * sizeof(int32_t);
        it->records.push_back({
            router.tensor,
            router.layer,
            router.n_expert,
            (size_t) router.tensor->ne[0],
            (size_t) router.tensor->ne[1],
            it->size,
        });
        it->size += size;
    }

    for (auto & group : groups) {
        ggml_backend_dev_t dev = ggml_backend_get_device(group.backend);
        ggml_backend_buffer_type_t host_buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;

        bool use_async = false;
        if (dev && host_buft && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev, &props);
            use_async = props.caps.async;
        }

        if (use_async) {
            group.buffer.reset(ggml_backend_buft_alloc_buffer(host_buft, group.size));
            use_async = group.buffer != nullptr;
        }

        uint8_t * dst = nullptr;
        if (use_async) {
            dst = static_cast<uint8_t *>(ggml_backend_buffer_get_base(group.buffer.get()));
        } else {
            group.fallback.resize(group.size);
            dst = group.fallback.data();
            ggml_backend_synchronize(group.backend);
        }

        for (const auto & record : group.records) {
            const size_t row_size = record.n_selected * sizeof(int32_t);
            if (use_async) {
                ggml_backend_tensor_get_2d_async(
                    group.backend,
                    record.tensor,
                    dst + record.offset,
                    0,
                    row_size,
                    record.n_tokens,
                    record.tensor->nb[1],
                    row_size);
            } else {
                for (size_t token = 0; token < record.n_tokens; ++token) {
                    ggml_backend_tensor_get(
                        record.tensor,
                        dst + record.offset + token * row_size,
                        token * record.tensor->nb[1],
                        row_size);
                }
            }
        }
    }

    pending_bytes_ += bytes;
    for (auto & group : groups) {
        pending_.push_back(std::move(group));
    }
    return true;
}

void llama_moe_activation_telemetry::finish_pending() {
    for (const auto & group : pending_) {
        const uint8_t * src = group.buffer ?
            static_cast<const uint8_t *>(ggml_backend_buffer_get_base(group.buffer.get())) :
            group.fallback.data();

        for (const auto & record : group.records) {
            observe_ids(
                group.phase,
                record.layer,
                record.n_expert,
                reinterpret_cast<const int32_t *>(src + record.offset),
                record.n_selected,
                record.n_tokens,
                sizeof(int32_t),
                record.n_selected * sizeof(int32_t));
        }
    }

    pending_.clear();
    pending_bytes_ = 0;
}

bool llama_moe_activation_telemetry::has_pending() const {
    return !pending_.empty();
}

void llama_moe_activation_telemetry::reset() {
    if (has_pending()) {
        throw std::runtime_error("cannot reset MoE activation telemetry with pending copies");
    }

    prefill_ = {};
    decode_ = {};

    const size_t matrix_size = (size_t) n_layer_ * n_expert_;
    prefill_.counts.resize(matrix_size);
    prefill_.tokens_per_layer.resize(n_layer_);
    decode_.counts.resize(matrix_size);
    decode_.tokens_per_layer.resize(n_layer_);
}

const llama_moe_activation_telemetry::phase_snapshot & llama_moe_activation_telemetry::snapshot(
        llama_moe_activation_phase phase) const {
    if (phase == LLAMA_MOE_ACTIVATION_PHASE_PREFILL) {
        return prefill_;
    }
    if (phase == LLAMA_MOE_ACTIVATION_PHASE_DECODE) {
        return decode_;
    }
    throw std::invalid_argument("snapshot requires a concrete MoE activation phase");
}

uint32_t llama_moe_activation_telemetry::n_layer() const {
    return n_layer_;
}

uint32_t llama_moe_activation_telemetry::n_expert() const {
    return n_expert_;
}

uint32_t llama_moe_activation_telemetry::n_expert_used() const {
    return n_expert_used_;
}

void llama_moe_activation_telemetry::observe_ids(
        llama_moe_activation_phase phase,
        int32_t layer,
        int32_t n_expert,
        const int32_t * ids,
        size_t n_selected,
        size_t n_tokens,
        size_t selected_stride,
        size_t token_stride) {
    phase_snapshot & data = mutable_snapshot(phase);
    data.n_router_observations++;

    if (layer < 0 || (uint32_t) layer >= n_layer_ || n_expert <= 0 || (uint32_t) n_expert > n_expert_) {
        data.n_invalid_expert_ids += n_selected * n_tokens;
        return;
    }

    data.tokens_per_layer[layer] += n_tokens;
    const uint8_t * base = reinterpret_cast<const uint8_t *>(ids);

    for (size_t token = 0; token < n_tokens; ++token) {
        for (size_t selected = 0; selected < n_selected; ++selected) {
            int32_t id;
            std::memcpy(&id, base + token * token_stride + selected * selected_stride, sizeof(id));
            if (id < 0 || id >= n_expert) {
                data.n_invalid_expert_ids++;
                continue;
            }
            data.counts[(size_t) layer * n_expert_ + id]++;
        }
    }
}

llama_moe_activation_telemetry::phase_snapshot & llama_moe_activation_telemetry::mutable_snapshot(
        llama_moe_activation_phase phase) {
    if (phase == LLAMA_MOE_ACTIVATION_PHASE_PREFILL) {
        return prefill_;
    }
    if (phase == LLAMA_MOE_ACTIVATION_PHASE_DECODE) {
        return decode_;
    }
    throw std::invalid_argument("observation requires a concrete MoE activation phase");
}
