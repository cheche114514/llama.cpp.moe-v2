#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void require(bool condition) {
    if (!condition) {
        std::abort();
    }
}

void run_case(ggml_backend_t backend, ggml_backend_dev_t device, ggml_type weight_type) {
    constexpr int64_t n_in = 256;
    constexpr int64_t n_out = 16;
    constexpr int64_t n_expert = 4;
    constexpr int64_t n_expert_used = 2;
    constexpr int64_t n_tokens = 3;

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(64, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    require(ctx != nullptr);

    ggml_tensor * logical_weights = ggml_new_tensor_3d(ctx.get(), weight_type, n_in, n_out, n_expert);
    ggml_tensor * slot_weights = ggml_new_tensor_3d(ctx.get(), weight_type, n_in, n_out, n_expert);
    ggml_tensor * input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_in, n_expert_used, n_tokens);
    ggml_tensor * logical_ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, n_tokens);
    ggml_tensor * page_table = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, n_expert);

    ggml_tensor * ids_flat = ggml_reshape_1d(ctx.get(), logical_ids, n_expert_used * n_tokens);
    ggml_tensor * slot_ids = ggml_get_rows(ctx.get(), page_table, ids_flat);
    slot_ids = ggml_reshape_2d(ctx.get(), slot_ids, n_expert_used, n_tokens);

    ggml_tensor * reference = ggml_mul_mat_id(ctx.get(), logical_weights, input, logical_ids);
    ggml_tensor * slotted = ggml_mul_mat_id(ctx.get(), slot_weights, input, slot_ids);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx.get(), 64, false);
    ggml_build_forward_expand(graph, reference);
    ggml_build_forward_expand(graph, slotted);

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    require(buffer != nullptr);

    std::vector<float> logical_data((size_t) n_in * n_out * n_expert);
    for (int64_t expert = 0; expert < n_expert; ++expert) {
        for (int64_t output = 0; output < n_out; ++output) {
            for (int64_t input_index = 0; input_index < n_in; ++input_index) {
                const size_t index = (size_t) expert * n_in * n_out + output * n_in + input_index;
                logical_data[index] = 0.002f * (float) ((input_index % 29) - 14 + 3 * output + 11 * expert);
            }
        }
    }

    std::vector<uint8_t> logical_bytes(ggml_nbytes(logical_weights));
    if (weight_type == GGML_TYPE_F32) {
        std::memcpy(logical_bytes.data(), logical_data.data(), logical_bytes.size());
    } else {
        const size_t quantized = ggml_quantize_chunk(
            weight_type, logical_data.data(), logical_bytes.data(), 0, n_out * n_expert, n_in, nullptr);
        require(quantized == logical_bytes.size());
    }

    std::vector<uint8_t> slot_bytes(logical_bytes.size());
    const size_t expert_bytes = logical_bytes.size() / n_expert;
    for (int64_t physical = 0; physical < n_expert; ++physical) {
        const int64_t logical = n_expert - 1 - physical;
        std::copy_n(
            logical_bytes.data() + logical * expert_bytes,
            expert_bytes,
            slot_bytes.data() + physical * expert_bytes);
    }

    std::vector<float> input_data((size_t) n_in * n_expert_used * n_tokens);
    for (size_t i = 0; i < input_data.size(); ++i) {
        input_data[i] = 0.02f * (float) ((int) (i % 13) - 6);
    }
    const std::vector<int32_t> logical_id_data = {0, 3, 2, 1, 1, 0};
    const std::vector<int32_t> page_data = {3, 2, 1, 0};
    const std::vector<int32_t> expected_slot_ids = {3, 0, 1, 2, 2, 3};

    ggml_backend_tensor_set(logical_weights, logical_bytes.data(), 0, logical_bytes.size());
    ggml_backend_tensor_set(slot_weights, slot_bytes.data(), 0, slot_bytes.size());
    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    ggml_backend_tensor_set(logical_ids, logical_id_data.data(), 0, logical_id_data.size() * sizeof(int32_t));
    ggml_backend_tensor_set(page_table, page_data.data(), 0, page_data.size() * sizeof(int32_t));

    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);

    std::vector<int32_t> actual_slot_ids(expected_slot_ids.size());
    ggml_backend_tensor_get(slot_ids, actual_slot_ids.data(), 0, actual_slot_ids.size() * sizeof(int32_t));
    require(actual_slot_ids == expected_slot_ids);

    std::vector<float> reference_data(ggml_nelements(reference));
    std::vector<float> slotted_data(ggml_nelements(slotted));
    ggml_backend_tensor_get(reference, reference_data.data(), 0, reference_data.size() * sizeof(float));
    ggml_backend_tensor_get(slotted, slotted_data.data(), 0, slotted_data.size() * sizeof(float));

    float max_abs_error = 0.0f;
    for (size_t i = 0; i < reference_data.size(); ++i) {
        max_abs_error = std::max(max_abs_error, std::abs(reference_data[i] - slotted_data[i]));
    }
    require(max_abs_error <= 1e-6f);
    std::printf("device=%s type=%s mapped_ids=%zu max_abs_error=%.9g\n",
        ggml_backend_dev_name(device), ggml_type_name(weight_type), actual_slot_ids.size(), max_abs_error);
}

} // namespace

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (device == nullptr) {
        std::printf("SKIP: no GPU backend\n");
        return 0;
    }

    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    require(backend != nullptr);

    run_case(backend.get(), device, GGML_TYPE_F32);
    run_case(backend.get(), device, GGML_TYPE_Q4_K);
    run_case(backend.get(), device, GGML_TYPE_Q5_K);
    run_case(backend.get(), device, GGML_TYPE_Q6_K);
    return 0;
}
