#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdlib>
#include <cstdint>
#include <vector>

namespace {

void require(bool condition) {
    if (!condition) {
        std::abort();
    }
}

struct callback_state {
    int calls = 0;
    int finishes = 0;
    int aborts = 0;
    int pending_wave = -1;
    int fail_wave = -1;
    int expected_wave_count = 0;
    bool use_routes = false;
    std::vector<std::vector<int32_t>> mappings;
};

enum ggml_status boundary_callback(
        enum ggml_backend_sched_moe_stage stage,
        ggml_backend_t ids_backend,
        ggml_backend_t compute_backend,
        ggml_tensor * physical_ids,
        ggml_tensor * page_table,
        ggml_tensor * logical_ids,
        ggml_tensor * route_indices,
        ggml_tensor * token_indices,
        ggml_tensor * route_presence,
        ggml_tensor * physical_slots,
        int32_t wave_index,
        int32_t wave_count,
        void * user_data) {
    auto * state = static_cast<callback_state *>(user_data);
    if (stage != GGML_BACKEND_SCHED_MOE_STAGE_PREPARE) {
        require(state->pending_wave == wave_index);
        state->pending_wave = -1;
        if (stage == GGML_BACKEND_SCHED_MOE_STAGE_COMPUTE_QUEUED) {
            state->finishes++;
        } else {
            require(stage == GGML_BACKEND_SCHED_MOE_STAGE_COMPUTE_ABORTED);
            state->aborts++;
        }
        return GGML_STATUS_SUCCESS;
    }
    require(ids_backend == compute_backend);
    require(physical_ids != nullptr);
    require((route_indices != nullptr) == state->use_routes);
    require((token_indices != nullptr) == state->use_routes);
    require((route_presence != nullptr) == state->use_routes);
    require((physical_slots != nullptr) == state->use_routes);
    require(wave_index == state->calls);
    require(wave_count == state->expected_wave_count);
    require(wave_index >= 0 && (size_t) wave_index < state->mappings.size());

    if (wave_index == state->fail_wave) {
        state->calls++;
        return GGML_STATUS_FAILED;
    }

    std::vector<int32_t> ids((size_t) logical_ids->ne[0]);
    ggml_backend_tensor_get(logical_ids, ids.data(), 0, ids.size() * sizeof(ids[0]));
    require(ids == std::vector<int32_t>({3, 1}));

    const auto & mapping = state->mappings[(size_t) wave_index];
    require(mapping.size() == (size_t) page_table->ne[1]);
    ggml_backend_tensor_set(page_table, mapping.data(), 0, mapping.size() * sizeof(mapping[0]));
    if (state->use_routes) {
        const std::vector<int32_t> routes = {1, 0};
        const std::vector<int32_t> tokens = {0, 1};
        const std::vector<float> presence = {1.0f, 0.0f};
        const std::vector<int32_t> slots = {2, 3};
        ggml_backend_tensor_set_async(
            compute_backend, route_indices, routes.data(), 0, routes.size() * sizeof(routes[0]));
        ggml_backend_tensor_set_async(
            compute_backend, token_indices, tokens.data(), 0, tokens.size() * sizeof(tokens[0]));
        ggml_backend_tensor_set_async(
            compute_backend, route_presence, presence.data(), 0, presence.size() * sizeof(presence[0]));
        ggml_backend_tensor_set_async(
            compute_backend, physical_slots, slots.data(), 0, slots.size() * sizeof(slots[0]));
    }
    state->pending_wave = wave_index;
    state->calls++;
    return GGML_STATUS_SUCCESS;
}

void run_case(
        ggml_backend_ptr backend,
        const std::vector<std::vector<int32_t>> & mappings,
        const std::vector<std::vector<int32_t>> & expected,
        bool use_routes,
        ggml_backend_ptr fallback = nullptr) {
    require(backend != nullptr);
    require(!mappings.empty() && mappings.size() == expected.size());

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    require(ctx != nullptr);

    ggml_tensor * ids_input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 2);
    ggml_set_input(ids_input);
    ggml_tensor * logical_ids = ggml_dup(ctx.get(), ids_input);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx.get(), 64, false);
    std::vector<ggml_tensor *> page_tables;
    std::vector<ggml_tensor *> mapped;
    std::vector<ggml_tensor *> routed;
    std::vector<ggml_tensor *> slotted;
    std::vector<ggml_tensor *> present;
    ggml_tensor * logical_table = ggml_reshape_2d(ctx.get(), logical_ids, 1, 2);
    for (size_t wave = 0; wave < mappings.size(); ++wave) {
        ggml_tensor * page_table = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, 4);
        ggml_set_input(page_table);
        ggml_tensor * physical_ids = ggml_get_rows(ctx.get(), page_table, logical_ids);
        ggml_tensor * route_indices = use_routes ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 2) : nullptr;
        ggml_tensor * token_indices = use_routes ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 2) : nullptr;
        ggml_tensor * route_presence = use_routes ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 2) : nullptr;
        ggml_tensor * physical_slots = use_routes ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 2) : nullptr;
        if (use_routes) {
            ggml_set_input(route_indices);
            ggml_set_input(token_indices);
            ggml_set_input(route_presence);
            ggml_set_input(physical_slots);
        }
        ggml_set_moe_boundary(
            physical_ids, (int32_t) wave, (int32_t) mappings.size(),
            route_indices, token_indices, route_presence, physical_slots);
        ggml_set_output(physical_ids);
        ggml_build_forward_expand(graph, physical_ids);
        if (use_routes) {
            ggml_tensor * route_output = ggml_get_rows(ctx.get(), logical_table, route_indices);
            ggml_set_output(route_output);
            ggml_build_forward_expand(graph, route_output);
            routed.push_back(route_output);
            ggml_tensor * slot_output = ggml_dup(ctx.get(), physical_slots);
            ggml_set_output(slot_output);
            ggml_build_forward_expand(graph, slot_output);
            slotted.push_back(slot_output);
            ggml_tensor * presence_output = ggml_dup(ctx.get(), route_presence);
            ggml_set_output(presence_output);
            ggml_build_forward_expand(graph, presence_output);
            present.push_back(presence_output);
        }
        page_tables.push_back(page_table);
        mapped.push_back(physical_ids);
    }

    ggml_backend_t backends[] = {backend.get(), fallback.get()};
    ggml_backend_buffer_type_t bufts[] = {
        ggml_backend_get_default_buffer_type(backend.get()),
        fallback ? ggml_backend_get_default_buffer_type(fallback.get()) : nullptr,
    };
    const int n_backends = fallback ? 2 : 1;
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, n_backends, 128, false, false));
    require(sched != nullptr);

    callback_state state = {
        /*.calls =*/ 0,
        /*.finishes =*/ 0,
        /*.aborts =*/ 0,
        /*.pending_wave =*/ -1,
        /*.fail_wave =*/ -1,
        /*.expected_wave_count =*/ (int) mappings.size(),
        /*.use_routes =*/ use_routes,
        /*.mappings =*/ mappings,
    };
    ggml_backend_sched_set_moe_callback(sched.get(), boundary_callback, &state);
    require(ggml_backend_sched_reserve(sched.get(), graph));
    require(ggml_backend_sched_alloc_graph(sched.get(), graph));
    require(ggml_backend_sched_get_n_splits(sched.get()) == (int) mappings.size() + 1);

    const std::vector<int32_t> ids = {3, 1};
    const std::vector<int32_t> absent(4, -1);
    ggml_backend_tensor_set(ids_input, ids.data(), 0, ids.size() * sizeof(ids[0]));
    for (ggml_tensor * page_table : page_tables) {
        ggml_backend_tensor_set(page_table, absent.data(), 0, absent.size() * sizeof(absent[0]));
    }

    require(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
    require(state.calls == (int) mappings.size());
    require(state.finishes == (int) mappings.size());
    require(state.aborts == 0 && state.pending_wave == -1);

    for (size_t wave = 0; wave < mapped.size(); ++wave) {
        std::vector<int32_t> result(2);
        ggml_backend_tensor_get(mapped[wave], result.data(), 0, result.size() * sizeof(result[0]));
        require(result == expected[wave]);
    }
    for (ggml_tensor * route_output : routed) {
        std::vector<int32_t> result(2);
        ggml_backend_tensor_get(route_output, result.data(), 0, result.size() * sizeof(result[0]));
        require(result == std::vector<int32_t>({1, 3}));
    }
    for (ggml_tensor * slot_output : slotted) {
        std::vector<int32_t> result(2);
        ggml_backend_tensor_get(slot_output, result.data(), 0, result.size() * sizeof(result[0]));
        require(result == std::vector<int32_t>({2, 3}));
    }
    for (ggml_tensor * presence_output : present) {
        std::vector<float> result(2);
        ggml_backend_tensor_get(presence_output, result.data(), 0, result.size() * sizeof(result[0]));
        require(result == std::vector<float>({1.0f, 0.0f}));
    }

    state.calls = 0;
    state.finishes = 0;
    state.aborts = 0;
    state.pending_wave = -1;
    state.fail_wave = mappings.size() == 1 ? 0 : 1;
    ggml_backend_tensor_set(ids_input, ids.data(), 0, ids.size() * sizeof(ids[0]));
    require(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_FAILED);
    require(state.calls == state.fail_wave + 1);
    require(state.finishes == state.fail_wave);
    require(state.aborts == 0 && state.pending_wave == -1);
}

void run_backend_cases(ggml_backend_ptr backend, ggml_backend_ptr fallback = nullptr) {
    run_case(
        std::move(backend),
        {{2, 3, 0, 1}},
        {{1, 3}},
        false,
        std::move(fallback));
}

void run_backend_multi_wave(ggml_backend_ptr backend, ggml_backend_ptr fallback = nullptr) {
    run_case(
        std::move(backend),
        {
            {2, 3, 0, 1},
            {0, 2, 3, 1},
            {0, 0, 0, 0},
        },
        {
            {1, 3},
            {1, 2},
            {0, 0},
        },
        true,
        std::move(fallback));
}

} // namespace

int main() {
    ggml_backend_load_all();

    run_backend_cases(ggml_backend_ptr(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)));
    run_backend_multi_wave(ggml_backend_ptr(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)));

    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gpu != nullptr) {
        run_backend_cases(
            ggml_backend_ptr(ggml_backend_dev_init(gpu, nullptr)),
            ggml_backend_ptr(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)));
        run_backend_multi_wave(
            ggml_backend_ptr(ggml_backend_dev_init(gpu, nullptr)),
            ggml_backend_ptr(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)));
    }
    return 0;
}
