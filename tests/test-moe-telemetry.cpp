#include "llama-moe-telemetry.h"

#include <cstdlib>
#include <cstdint>

static void require(bool condition) {
    if (!condition) {
        std::abort();
    }
}

static void test_exact_counts_and_phase_isolation() {
    llama_moe_activation_telemetry telemetry(3, 4, 2, 8);

    const int32_t prefill_ids[] = {
        0, 1,
        1, 3,
        1, 2,
    };
    telemetry.observe_ids(
        LLAMA_MOE_ACTIVATION_PHASE_PREFILL,
        0,
        4,
        prefill_ids,
        2,
        3,
        sizeof(int32_t),
        2 * sizeof(int32_t));

    const auto & prefill = telemetry.snapshot(LLAMA_MOE_ACTIVATION_PHASE_PREFILL);
    require(prefill.counts[0] == 1);
    require(prefill.counts[1] == 3);
    require(prefill.counts[2] == 1);
    require(prefill.counts[3] == 1);
    require(prefill.tokens_per_layer[0] == 3);
    require(prefill.n_router_observations == 1);
    require(prefill.n_invalid_expert_ids == 0);

    const int32_t decode_ids[] = { 3, 3 };
    telemetry.observe_ids(
        LLAMA_MOE_ACTIVATION_PHASE_DECODE,
        0,
        4,
        decode_ids,
        2,
        1,
        sizeof(int32_t),
        2 * sizeof(int32_t));

    const auto & decode = telemetry.snapshot(LLAMA_MOE_ACTIVATION_PHASE_DECODE);
    require(decode.counts[3] == 2);
    require(decode.counts[0] == 0);
    require(decode.tokens_per_layer[0] == 1);
    require(prefill.counts[3] == 1);
}

static void test_strides_and_invalid_ids() {
    llama_moe_activation_telemetry telemetry(3, 4, 2, 8);

    struct strided_id {
        int32_t id;
        int32_t padding;
    };
    struct strided_token {
        strided_id selected[2];
        int32_t padding[2];
    };

    const strided_token ids[] = {
        {{{-1, 11}, {4, 12}}, {13, 14}},
        {{{ 2, 21}, {2, 22}}, {23, 24}},
    };

    telemetry.observe_ids(
        LLAMA_MOE_ACTIVATION_PHASE_PREFILL,
        2,
        4,
        &ids[0].selected[0].id,
        2,
        2,
        sizeof(strided_id),
        sizeof(strided_token));

    const auto & snapshot = telemetry.snapshot(LLAMA_MOE_ACTIVATION_PHASE_PREFILL);
    require(snapshot.counts[2 * 4 + 2] == 2);
    require(snapshot.tokens_per_layer[2] == 2);
    require(snapshot.n_invalid_expert_ids == 2);

    const int32_t invalid_layer_ids[] = { 0, 1 };
    telemetry.observe_ids(
        LLAMA_MOE_ACTIVATION_PHASE_PREFILL,
        5,
        4,
        invalid_layer_ids,
        2,
        1,
        sizeof(int32_t),
        2 * sizeof(int32_t));
    require(snapshot.n_invalid_expert_ids == 4);
}

static void test_reset_lifetime_and_mode() {
    llama_moe_activation_telemetry first(2, 4, 2, 4);
    llama_moe_activation_telemetry second(2, 4, 2, 4);

    require(first.resolve_phase(8) == LLAMA_MOE_ACTIVATION_PHASE_PREFILL);
    require(first.resolve_phase(1) == LLAMA_MOE_ACTIVATION_PHASE_DECODE);
    first.set_phase(LLAMA_MOE_ACTIVATION_PHASE_PREFILL);
    require(first.resolve_phase(1) == LLAMA_MOE_ACTIVATION_PHASE_PREFILL);

    const int32_t ids[] = { 1, 1 };
    first.observe_ids(
        LLAMA_MOE_ACTIVATION_PHASE_PREFILL,
        0,
        4,
        ids,
        2,
        1,
        sizeof(int32_t),
        2 * sizeof(int32_t));

    require(first.snapshot(LLAMA_MOE_ACTIVATION_PHASE_PREFILL).counts[1] == 2);
    require(second.snapshot(LLAMA_MOE_ACTIVATION_PHASE_PREFILL).counts[1] == 0);

    first.reset();
    const auto & reset = first.snapshot(LLAMA_MOE_ACTIVATION_PHASE_PREFILL);
    require(reset.counts[1] == 0);
    require(reset.tokens_per_layer[0] == 0);
    require(reset.n_router_observations == 0);
    require(reset.n_invalid_expert_ids == 0);
}

static void test_public_default_is_disabled() {
    const llama_context_params params = llama_context_default_params();
    require(!params.moe_activation_trace);
}

int main() {
    test_exact_counts_and_phase_isolation();
    test_strides_and_invalid_ids();
    test_reset_lifetime_and_mode();
    test_public_default_is_disabled();
    return 0;
}
