#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdlib>
#include <vector>

namespace {

void require(bool condition) {
    if (!condition) {
        std::abort();
    }
}

struct callback_state {
    int calls = 0;
    bool fail = false;
};

enum ggml_status boundary_callback(
        ggml_backend_t ids_backend,
        ggml_backend_t compute_backend,
        ggml_tensor * physical_ids,
        ggml_tensor * page_table,
        ggml_tensor * logical_ids,
        void * user_data) {
    auto * state = static_cast<callback_state *>(user_data);
    require(ids_backend == compute_backend);
    require(physical_ids != nullptr);

    if (state->fail) {
        state->calls++;
        return GGML_STATUS_FAILED;
    }

    std::vector<int32_t> ids((size_t) logical_ids->ne[0]);
    ggml_backend_tensor_get(logical_ids, ids.data(), 0, ids.size() * sizeof(ids[0]));
    require(ids == std::vector<int32_t>({3, 1}));

    const std::vector<int32_t> mapping = {2, 3, 0, 1};
    ggml_backend_tensor_set(page_table, mapping.data(), 0, mapping.size() * sizeof(mapping[0]));
    state->calls++;
    return GGML_STATUS_SUCCESS;
}

void run_case(ggml_backend_ptr backend, ggml_backend_ptr fallback = nullptr) {
    require(backend != nullptr);

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    require(ctx != nullptr);

    ggml_tensor * ids_input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 2);
    ggml_set_input(ids_input);
    ggml_tensor * logical_ids = ggml_dup(ctx.get(), ids_input);
    ggml_tensor * page_table = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, 4);
    ggml_set_input(page_table);
    ggml_tensor * mapped = ggml_get_rows(ctx.get(), page_table, logical_ids);
    mapped->flags |= GGML_TENSOR_FLAG_MOE_BOUNDARY;
    ggml_set_output(mapped);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, mapped);

    ggml_backend_t backends[] = {backend.get(), fallback.get()};
    ggml_backend_buffer_type_t bufts[] = {
        ggml_backend_get_default_buffer_type(backend.get()),
        fallback ? ggml_backend_get_default_buffer_type(fallback.get()) : nullptr,
    };
    const int n_backends = fallback ? 2 : 1;
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, n_backends, 16, false, false));
    require(sched != nullptr);

    callback_state state;
    ggml_backend_sched_set_moe_callback(sched.get(), boundary_callback, &state);
    require(ggml_backend_sched_reserve(sched.get(), graph));
    require(ggml_backend_sched_alloc_graph(sched.get(), graph));
    require(ggml_backend_sched_get_n_splits(sched.get()) == 2);

    const std::vector<int32_t> ids = {3, 1};
    const std::vector<int32_t> absent(4, -1);
    ggml_backend_tensor_set(ids_input, ids.data(), 0, ids.size() * sizeof(ids[0]));
    ggml_backend_tensor_set(page_table, absent.data(), 0, absent.size() * sizeof(absent[0]));

    require(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
    require(state.calls == 1);

    std::vector<int32_t> result(2);
    ggml_backend_tensor_get(mapped, result.data(), 0, result.size() * sizeof(result[0]));
    require(result == std::vector<int32_t>({1, 3}));

    state.fail = true;
    require(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_FAILED);
    require(state.calls == 2);
}

} // namespace

int main() {
    ggml_backend_load_all();

    run_case(ggml_backend_ptr(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)));

    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gpu != nullptr) {
        run_case(
            ggml_backend_ptr(ggml_backend_dev_init(gpu, nullptr)),
            ggml_backend_ptr(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)));
    }
    return 0;
}
