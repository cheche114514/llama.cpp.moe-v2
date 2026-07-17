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
    constexpr int64_t n_expert = 48;
    constexpr int64_t n_expert_used = 8;
    constexpr int64_t n_tokens = 21;

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(256, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    require(ctx != nullptr);

    ggml_tensor * logical_weights = ggml_new_tensor_3d(ctx.get(), weight_type, n_in, n_out, n_expert);
    ggml_tensor * slot_storage = ggml_new_tensor_3d(ctx.get(), weight_type, n_in, n_out, 2 * n_expert);
    ggml_tensor * slot_weights[2] = {
        ggml_view_3d(ctx.get(), slot_storage, n_in, n_out, n_expert,
            slot_storage->nb[1], slot_storage->nb[2], 0),
        ggml_view_3d(ctx.get(), slot_storage, n_in, n_out, n_expert,
            slot_storage->nb[1], slot_storage->nb[2], n_expert * slot_storage->nb[2]),
    };
    ggml_tensor * input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_in, 1, n_tokens);
    ggml_tensor * logical_ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, n_tokens);
    ggml_tensor * router_weights = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, n_expert_used, n_tokens);
    ggml_tensor * page_table = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, n_expert);
    ggml_tensor * route_indices[2] = {
        ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_expert_used * n_tokens),
        ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_expert_used * n_tokens),
    };
    ggml_tensor * route_presence[2] = {
        ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_expert_used * n_tokens),
        ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_expert_used * n_tokens),
    };
    ggml_tensor * token_indices[2] = {
        ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_expert_used * n_tokens),
        ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_expert_used * n_tokens),
    };

    ggml_tensor * ids_flat = ggml_reshape_1d(ctx.get(), logical_ids, n_expert_used * n_tokens);
    ggml_tensor * slot_ids = ggml_get_rows(ctx.get(), page_table, ids_flat);
    slot_ids = ggml_reshape_2d(ctx.get(), slot_ids, n_expert_used, n_tokens);

    ggml_tensor * reference = ggml_mul_mat_id(ctx.get(), logical_weights, input, logical_ids);
    ggml_tensor * weighted_reference = ggml_mul(ctx.get(), reference, router_weights);
    ggml_tensor * slotted[2] = {
        ggml_mul_mat_id(ctx.get(), slot_weights[0], input, slot_ids),
        ggml_mul_mat_id(ctx.get(), slot_weights[1], input, slot_ids),
    };

    const int64_t route_count = n_expert_used * n_tokens;
    ggml_tensor * logical_table = ggml_reshape_2d(ctx.get(), logical_ids, 1, route_count);
    ggml_tensor * input_rows = ggml_reshape_2d(ctx.get(), input, n_in, n_tokens);
    ggml_tensor * weights_flat = ggml_reshape_2d(ctx.get(), router_weights, 1, route_count);
    ggml_tensor * scatter_shape = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_out, route_count);
    ggml_tensor * wave_sum = nullptr;
    for (int wave = 0; wave < 2; ++wave) {
        ggml_tensor * wave_logical = ggml_get_rows(ctx.get(), logical_table, route_indices[wave]);
        wave_logical = ggml_reshape_1d(ctx.get(), wave_logical, route_count);
        ggml_tensor * wave_ids = ggml_get_rows(ctx.get(), page_table, wave_logical);
        ggml_tensor * wave_input = ggml_get_rows(ctx.get(), input_rows, token_indices[wave]);
        wave_input = ggml_reshape_3d(ctx.get(), wave_input, n_in, 1, route_count);
        ggml_tensor * wave_output = ggml_mul_mat_id(ctx.get(), slot_weights[wave], wave_input, wave_ids);
        ggml_tensor * wave_weights = ggml_get_rows(ctx.get(), weights_flat, route_indices[wave]);
        wave_weights = ggml_mul(ctx.get(), wave_weights,
            ggml_reshape_2d(ctx.get(), route_presence[wave], 1, route_count));
        wave_weights = ggml_reshape_3d(ctx.get(), wave_weights, 1, 1, route_count);
        wave_output = ggml_mul(ctx.get(), wave_output, wave_weights);
        wave_output = ggml_reshape_2d(ctx.get(), wave_output, n_out, route_count);
        wave_output = ggml_get_rows_back(ctx.get(), wave_output, route_indices[wave], scatter_shape);
        wave_sum = wave_sum == nullptr ? wave_output : ggml_add(ctx.get(), wave_sum, wave_output);
    }
    ggml_tensor * waved = ggml_reshape_3d(ctx.get(), wave_sum, n_out, n_expert_used, n_tokens);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx.get(), 256, false);
    ggml_build_forward_expand(graph, reference);
    ggml_build_forward_expand(graph, weighted_reference);
    ggml_build_forward_expand(graph, slotted[0]);
    ggml_build_forward_expand(graph, slotted[1]);
    ggml_build_forward_expand(graph, waved);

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

    std::vector<uint8_t> slot_bank_bytes(logical_bytes.size());
    const size_t expert_bytes = logical_bytes.size() / n_expert;
    for (int64_t physical = 0; physical < n_expert; ++physical) {
        const int64_t logical = n_expert - 1 - physical;
        std::copy_n(
            logical_bytes.data() + logical * expert_bytes,
            expert_bytes,
            slot_bank_bytes.data() + physical * expert_bytes);
    }
    std::vector<uint8_t> slot_bytes(2 * slot_bank_bytes.size());
    std::copy(slot_bank_bytes.begin(), slot_bank_bytes.end(), slot_bytes.begin());
    std::copy(slot_bank_bytes.begin(), slot_bank_bytes.end(), slot_bytes.begin() + slot_bank_bytes.size());

    std::vector<float> input_data((size_t) n_in * n_tokens);
    for (size_t i = 0; i < input_data.size(); ++i) {
        input_data[i] = 0.02f * (float) ((int) (i % 13) - 6);
    }
    std::vector<int32_t> logical_id_data((size_t) n_expert_used * n_tokens);
    for (int64_t token = 0; token < n_tokens; ++token) {
        for (int64_t route = 0; route < n_expert_used; ++route) {
            logical_id_data[(size_t) token * n_expert_used + route] =
                (int32_t) ((11 * token + 5 * route) % n_expert);
        }
    }
    std::vector<float> router_weight_data((size_t) route_count);
    for (size_t route = 0; route < router_weight_data.size(); ++route) {
        router_weight_data[route] = 0.01f * (float) (1 + route % n_expert_used);
    }
    std::vector<int32_t> page_data(n_expert);
    for (int64_t logical = 0; logical < n_expert; ++logical) {
        page_data[(size_t) logical] = (int32_t) (n_expert - 1 - logical);
    }
    std::vector<int32_t> expected_slot_ids(logical_id_data.size());
    for (size_t i = 0; i < logical_id_data.size(); ++i) {
        expected_slot_ids[i] = page_data[(size_t) logical_id_data[i]];
    }
    std::vector<std::vector<int32_t>> route_maps(2, std::vector<int32_t>((size_t) route_count));
    std::vector<std::vector<int32_t>> token_maps(2, std::vector<int32_t>((size_t) route_count));
    std::vector<std::vector<float>> route_masks(2, std::vector<float>((size_t) route_count));
    size_t route_sizes[2] = {0, 0};
    for (size_t route = 0; route < logical_id_data.size(); ++route) {
        const int wave = logical_id_data[route] < n_expert / 2 ? 0 : 1;
        const size_t compact = route_sizes[wave]++;
        route_maps[wave][compact] = (int32_t) route;
        token_maps[wave][compact] = (int32_t) (route / n_expert_used);
        route_masks[wave][compact] = 1.0f;
    }

    ggml_backend_tensor_set(logical_weights, logical_bytes.data(), 0, logical_bytes.size());
    ggml_backend_tensor_set(slot_storage, slot_bytes.data(), 0, slot_bytes.size());
    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    ggml_backend_tensor_set(logical_ids, logical_id_data.data(), 0, logical_id_data.size() * sizeof(int32_t));
    ggml_backend_tensor_set(router_weights, router_weight_data.data(), 0, router_weight_data.size() * sizeof(float));
    ggml_backend_tensor_set(page_table, page_data.data(), 0, page_data.size() * sizeof(int32_t));
    for (int wave = 0; wave < 2; ++wave) {
        ggml_backend_tensor_set(route_indices[wave], route_maps[wave].data(), 0, route_maps[wave].size() * sizeof(int32_t));
        ggml_backend_tensor_set(token_indices[wave], token_maps[wave].data(), 0, token_maps[wave].size() * sizeof(int32_t));
        ggml_backend_tensor_set(route_presence[wave], route_masks[wave].data(), 0, route_masks[wave].size() * sizeof(float));
    }

    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);

    std::vector<int32_t> actual_slot_ids(expected_slot_ids.size());
    ggml_backend_tensor_get(slot_ids, actual_slot_ids.data(), 0, actual_slot_ids.size() * sizeof(int32_t));
    require(actual_slot_ids == expected_slot_ids);

    std::vector<float> reference_data(ggml_nelements(reference));
    ggml_backend_tensor_get(reference, reference_data.data(), 0, reference_data.size() * sizeof(float));

    float max_abs_error = 0.0f;
    for (ggml_tensor * bank_result : slotted) {
        std::vector<float> slotted_data(ggml_nelements(bank_result));
        ggml_backend_tensor_get(bank_result, slotted_data.data(), 0, slotted_data.size() * sizeof(float));
        for (size_t i = 0; i < reference_data.size(); ++i) {
            max_abs_error = std::max(max_abs_error, std::abs(reference_data[i] - slotted_data[i]));
        }
    }
    std::vector<float> weighted_reference_data(ggml_nelements(weighted_reference));
    ggml_backend_tensor_get(weighted_reference, weighted_reference_data.data(), 0,
        weighted_reference_data.size() * sizeof(float));
    std::vector<float> waved_data(ggml_nelements(waved));
    ggml_backend_tensor_get(waved, waved_data.data(), 0, waved_data.size() * sizeof(float));
    float wave_max_abs_error = 0.0f;
    for (size_t i = 0; i < reference_data.size(); ++i) {
        wave_max_abs_error = std::max(
            wave_max_abs_error, std::abs(weighted_reference_data[i] - waved_data[i]));
    }
    require(max_abs_error <= 1e-6f);
    require(wave_max_abs_error <= 1e-6f);
    std::printf("device=%s type=%s mapped_ids=%zu bank_views=2 max_abs_error=%.9g wave_error=%.9g\n",
        ggml_backend_dev_name(device), ggml_type_name(weight_type), actual_slot_ids.size(),
        max_abs_error, wave_max_abs_error);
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
