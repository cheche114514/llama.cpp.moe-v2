#include "ggml-backend.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct request_timings {
    int64_t ttft_us = 0;
    std::vector<int64_t> tpot_us;
};

bool decode_request(
        llama_context * ctx,
        llama_sampler * sampler,
        std::vector<llama_token> & prompt,
        int n_decode,
        std::vector<llama_token> & generated,
        request_timings & timings) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_synchronize(ctx);
    llama_sampler_reset(sampler);
    const int64_t request_start = ggml_time_us();
    if (llama_moe_eamc_request_begin(ctx) != 0 ||
            llama_moe_eamc_set_phase(ctx, LLAMA_MOE_ACTIVATION_PHASE_PREFILL) != 0 ||
            llama_decode(ctx, llama_batch_get_one(prompt.data(), prompt.size())) != 0 ||
            llama_moe_eamc_set_phase(ctx, LLAMA_MOE_ACTIVATION_PHASE_DECODE) != 0) {
        return false;
    }

    generated.clear();
    timings = {};
    int64_t previous_sample = 0;
    for (int i = 0; i < n_decode; ++i) {
        const llama_token token = llama_sampler_sample(sampler, ctx, -1);
        const int64_t sample_time = ggml_time_us();
        if (i == 0) {
            timings.ttft_us = sample_time - request_start;
        } else {
            timings.tpot_us.push_back(sample_time - previous_sample);
        }
        previous_sample = sample_time;
        generated.push_back(token);
        if (llama_decode(ctx, llama_batch_get_one(&generated.back(), 1)) != 0) {
            llama_moe_eamc_request_cancel(ctx);
            return false;
        }
    }
    llama_synchronize(ctx);
    return llama_moe_eamc_request_end(ctx) == 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 5 && argc != 6) {
        std::fprintf(stderr, "usage: %s MODEL STORE MODE OUTPUT [SLOTS_PER_PREFILL_WAVE]\n", argv[0]);
        return 2;
    }
    const bool prefetch = std::string(argv[3]) == "prefetch";
    if (!prefetch && std::string(argv[3]) != "eamc-only") {
        std::fprintf(stderr, "MODE must be eamc-only or prefetch\n");
        return 2;
    }
    const uint32_t slots = argc == 6 ? (uint32_t) std::stoul(argv[5]) : 48;
    if (slots < 8 || slots > 128) {
        std::fprintf(stderr, "SLOTS_PER_PREFILL_WAVE must be in [8, 128]\n");
        return 2;
    }

    ggml_backend_load_all();
    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 999;
    model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
    model_params.main_gpu = 0;
    model_params.moe_demand_slots_path = argv[2];
    model_params.moe_slots_per_layer = slots;
    model_params.moe_eamc_eviction = true;
    model_params.moe_eamc_prefetch = prefetch;
    model_params.moe_eamc_capacity = 8;
    model_params.moe_eamc_neighbors = 2;
    model_params.moe_eamc_prefetch_layers = 4;
    model_params.moe_eamc_prefetch_queue_capacity = 64;

    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) {
        return 3;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::string prompt_text = "Phase nine populated corpus validation.";
    const int n_prompt = -llama_tokenize(
        vocab, prompt_text.c_str(), prompt_text.size(), nullptr, 0, true, true);
    if (n_prompt <= 0) {
        llama_model_free(model);
        return 4;
    }
    std::vector<llama_token> prompt((size_t) n_prompt);
    if (llama_tokenize(vocab, prompt_text.c_str(), prompt_text.size(),
            prompt.data(), prompt.size(), true, true) != n_prompt) {
        llama_model_free(model);
        return 4;
    }

    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = 512;
    context_params.n_batch = 512;
    context_params.n_ubatch = 512;
    context_params.n_threads = 16;
    context_params.n_threads_batch = 16;
    context_params.no_perf = false;
    llama_context * ctx = llama_init_from_model(model, context_params);
    if (!ctx) {
        llama_model_free(model);
        return 5;
    }
    llama_sampler_chain_params chain_params = llama_sampler_chain_default_params();
    llama_sampler * sampler = llama_sampler_chain_init(chain_params);
    llama_sampler_chain_add(sampler, llama_sampler_init_greedy());

    std::vector<llama_token> first;
    std::vector<llama_token> second;
    request_timings first_timings;
    request_timings second_timings;
    if (!decode_request(ctx, sampler, prompt, 16, first, first_timings) ||
            !decode_request(ctx, sampler, prompt, 16, second, second_timings)) {
        llama_sampler_free(sampler);
        llama_free(ctx);
        llama_model_free(model);
        return 6;
    }

    const float * logits = llama_get_logits_ith(ctx, -1);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    std::ofstream output(argv[4], std::ios::binary | std::ios::trunc);
    output.write(reinterpret_cast<const char *>(logits), (size_t) n_vocab * sizeof(float));
    output.close();
    if (!output) {
        llama_sampler_free(sampler);
        llama_free(ctx);
        llama_model_free(model);
        return 7;
    }

    llama_moe_eamc_metrics metrics = {};
    if (llama_moe_eamc_get_metrics(ctx, &metrics) != 0) {
        llama_sampler_free(sampler);
        llama_free(ctx);
        llama_model_free(model);
        return 8;
    }
    std::printf("mode=%s first_tokens=", argv[3]);
    for (llama_token token : first) {
        std::printf("%d,", token);
    }
    std::printf(" second_tokens=");
    for (llama_token token : second) {
        std::printf("%d,", token);
    }
    std::printf(" second_ttft_us=%lld second_tpot_us=",
        (long long) second_timings.ttft_us);
    for (int64_t tpot : second_timings.tpot_us) {
        std::printf("%lld,", (long long) tpot);
    }
    std::printf(" observations=%llu queries=%llu appends=%llu prefetch_tasks=%llu prefetch_enqueued=%llu"
        " prefetch_coalesced=%llu prefetch_canceled=%llu prefetch_submitted=%llu"
        " prefetch_completed=%llu prefetch_hits=%llu prefetch_late=%llu"
        " prefetch_prediction_candidates=%llu prefetch_prediction_true_positives=%llu"
        " prefetch_demand_experts=%llu prefetch_h2d_bytes=%llu"
        " prefetch_useful_bytes=%llu prefetch_wasted_bytes=%llu"
        " prefetch_queue_peak=%u prefetch_in_flight_peak=%u sidecar_writes=%llu\n",
        (unsigned long long) metrics.decode_observations,
        (unsigned long long) metrics.corpus_queries,
        (unsigned long long) metrics.corpus_appends,
        (unsigned long long) metrics.prefetch_tasks,
        (unsigned long long) metrics.prefetch_enqueued,
        (unsigned long long) metrics.prefetch_coalesced,
        (unsigned long long) metrics.prefetch_canceled,
        (unsigned long long) metrics.prefetch_submitted,
        (unsigned long long) metrics.prefetch_completed,
        (unsigned long long) metrics.prefetch_hits,
        (unsigned long long) metrics.prefetch_late,
        (unsigned long long) metrics.prefetch_prediction_candidates,
        (unsigned long long) metrics.prefetch_prediction_true_positives,
        (unsigned long long) metrics.prefetch_demand_experts,
        (unsigned long long) metrics.prefetch_h2d_bytes,
        (unsigned long long) metrics.prefetch_useful_bytes,
        (unsigned long long) metrics.prefetch_wasted_bytes,
        metrics.prefetch_queue_peak,
        metrics.prefetch_in_flight_peak,
        (unsigned long long) metrics.sidecar_writes);

    llama_sampler_free(sampler);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
