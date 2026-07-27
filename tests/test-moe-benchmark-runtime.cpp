#include "ggml-backend.h"
#include "llama.h"
#include "llama-model.h"
#include "llama-moe-demand.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/resource.h>
#endif

using json = nlohmann::ordered_json;

namespace {

struct options {
    std::string model;
    std::string store;
    std::string corpus;
    std::string mode;
    std::string output;
    uint32_t slots = 32;
    uint32_t eamc_capacity = 64;
    uint32_t neighbors = 4;
    uint32_t prefetch_layers = 4;
    uint32_t prefetch_queue = 64;
    int32_t prompt_tokens = 1024;
    int32_t decode_tokens = 256;
    int32_t n_ctx = 2048;
    int32_t n_batch = 2048;
    int32_t n_ubatch = 512;
    int32_t threads = 16;
    int32_t seed = 42;
    int32_t history_per_category = 8;
    int32_t measure_per_category = 4;
    int32_t request_limit = 96;
};

struct corpus_item {
    std::string id;
    std::string category;
    std::string split;
    std::string question;
};

struct request_timings {
    int64_t prefill_us = 0;
    int64_t decode_us = 0;
    int64_t ttft_us = 0;
    int64_t total_us = 0;
    std::vector<int64_t> tpot_us;
    std::vector<llama_token> generated;
    llama_moe_demand_metrics demand_prefill = {};
    llama_moe_demand_metrics demand_decode = {};
    bool saw_eog = false;
};

void benchmark_log_callback(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_DEBUG) {
        return;
    }
    std::fputs(text, stderr);
}

uint64_t process_peak_dram_bytes() {
#if defined(_WIN32)
    return 0;
#else
    struct rusage usage = {};
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        return 0;
    }
    return (uint64_t) usage.ru_maxrss * 1024ull;
#endif
}

uint64_t delta(uint64_t after, uint64_t before, const char * name) {
    if (after < before) {
        throw std::runtime_error(std::string("counter regressed: ") + name);
    }
    return after - before;
}

options parse_options(int argc, char ** argv) {
    if (argc < 6) {
        throw std::runtime_error(
            "usage: test-moe-benchmark-runtime MODEL STORE CORPUS MODE OUTPUT [options]");
    }
    options result;
    result.model = argv[1];
    result.store = argv[2];
    result.corpus = argv[3];
    result.mode = argv[4];
    result.output = argv[5];
    if (result.mode != "lru-demand" && result.mode != "eamc-only" && result.mode != "eamc-prefetch") {
        throw std::runtime_error("MODE must be lru-demand, eamc-only, or eamc-prefetch");
    }

    auto value = [&](int & index) -> std::string {
        if (++index >= argc) {
            throw std::runtime_error(std::string("missing value for ") + argv[index - 1]);
        }
        return argv[index];
    };
    for (int i = 6; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--slots") {
            result.slots = (uint32_t) std::stoul(value(i));
        } else if (arg == "--eamc-capacity") {
            result.eamc_capacity = (uint32_t) std::stoul(value(i));
        } else if (arg == "--neighbors") {
            result.neighbors = (uint32_t) std::stoul(value(i));
        } else if (arg == "--prefetch-layers") {
            result.prefetch_layers = (uint32_t) std::stoul(value(i));
        } else if (arg == "--prefetch-queue") {
            result.prefetch_queue = (uint32_t) std::stoul(value(i));
        } else if (arg == "--prompt-tokens") {
            result.prompt_tokens = std::stoi(value(i));
        } else if (arg == "--decode-tokens") {
            result.decode_tokens = std::stoi(value(i));
        } else if (arg == "--ctx") {
            result.n_ctx = std::stoi(value(i));
        } else if (arg == "--batch") {
            result.n_batch = std::stoi(value(i));
        } else if (arg == "--ubatch") {
            result.n_ubatch = std::stoi(value(i));
        } else if (arg == "--threads") {
            result.threads = std::stoi(value(i));
        } else if (arg == "--seed") {
            result.seed = std::stoi(value(i));
        } else if (arg == "--history-per-category") {
            result.history_per_category = std::stoi(value(i));
        } else if (arg == "--measure-per-category") {
            result.measure_per_category = std::stoi(value(i));
        } else if (arg == "--request-limit") {
            result.request_limit = std::stoi(value(i));
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }
    if (result.slots == 0 || result.prompt_tokens <= 0 || result.decode_tokens <= 0 ||
            result.n_ctx < result.prompt_tokens + result.decode_tokens || result.n_batch < result.prompt_tokens ||
            result.n_ubatch <= 0 || result.n_ubatch > result.n_batch ||
            result.history_per_category <= 0 || result.history_per_category > 8 ||
            result.measure_per_category <= 0 || result.measure_per_category > 4 ||
            result.request_limit <= 0 || result.request_limit > 96) {
        throw std::runtime_error("invalid slots, token, context, batch, or ubatch configuration");
    }
    return result;
}

std::vector<corpus_item> select_corpus(
        const std::vector<corpus_item> & corpus,
        int32_t history_per_category,
        int32_t measure_per_category) {
    std::vector<corpus_item> result;
    for (const auto & split_limit : {
            std::pair<std::string, int32_t>{"history", history_per_category},
            std::pair<std::string, int32_t>{"measure", measure_per_category}}) {
        std::map<std::string, int32_t> selected;
        for (const auto & item : corpus) {
            if (item.split == split_limit.first && selected[item.category] < split_limit.second) {
                result.push_back(item);
                selected[item.category]++;
            }
        }
        if (selected.size() != 8 || std::any_of(selected.begin(), selected.end(), [&](const auto & entry) {
                return entry.second != split_limit.second;
            })) {
            throw std::runtime_error("failed to select a balanced benchmark corpus");
        }
    }
    return result;
}

std::vector<corpus_item> load_corpus(const std::string & path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open corpus: " + path);
    }
    std::vector<corpus_item> result;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty()) {
            continue;
        }
        const json item = json::parse(line);
        result.push_back({item.at("id"), item.at("category"), item.at("split"), item.at("question")});
    }

    std::map<std::string, std::pair<int, int>> counts;
    bool measured_started = false;
    for (const auto & item : result) {
        if (item.split == "history") {
            if (measured_started) {
                throw std::runtime_error("history request occurs after measured requests");
            }
            ++counts[item.category].first;
        } else if (item.split == "measure") {
            measured_started = true;
            ++counts[item.category].second;
        } else {
            throw std::runtime_error("invalid corpus split for " + item.id);
        }
    }
    if (result.size() != 96 || counts.size() != 8) {
        throw std::runtime_error("corpus must contain 96 requests in eight categories");
    }
    for (const auto & entry : counts) {
        if (entry.second.first != 8 || entry.second.second != 4) {
            throw std::runtime_error("category must contain eight history and four measured requests: " + entry.first);
        }
    }
    return result;
}

const std::string & category_context(const std::string & category) {
    static const std::map<std::string, std::string> contexts = {
        {"software", "A production software system must make ownership, failure behavior, observability, compatibility, and rollback explicit. Engineers compare alternatives using correctness, latency, throughput, memory, operational complexity, and testability. Changes are introduced behind measured interfaces, validated with deterministic tests, and promoted only after representative workloads pass."},
        {"mathematics", "Mathematical reasoning begins with definitions and assumptions, derives each transformation, checks boundary cases, and distinguishes exact results from approximations. A complete solution states the relevant theorem, shows intermediate algebra, verifies units or domains, and explains why alternative interpretations do not change the conclusion."},
        {"medicine", "Clinical analysis separates symptoms, risk factors, differential diagnosis, testing, treatment, contraindications, and follow-up. It communicates uncertainty, avoids replacing professional care, distinguishes population evidence from an individual decision, and identifies warning signs that require urgent evaluation."},
        {"law-policy", "Policy and legal analysis identifies jurisdiction, stakeholders, authority, obligations, enforcement, evidence, procedural safeguards, and unintended effects. It distinguishes descriptive analysis from legal advice and compares options using proportionality, transparency, administrability, equity, and opportunities for review."},
        {"finance", "Financial analysis separates cash flow, accounting earnings, liquidity, leverage, duration, risk concentration, scenario assumptions, and valuation. It reports nominal and real quantities consistently, tests sensitivity to uncertain inputs, and avoids presenting forecasts as guarantees or individualized financial advice."},
        {"history", "Historical analysis places primary and secondary evidence in chronological and geographic context. It distinguishes contemporary testimony from later interpretation, considers institutions and material constraints, compares competing explanations, and avoids treating outcomes as inevitable."},
        {"science", "Scientific explanation connects observation, mechanism, model, prediction, and falsifiable evidence. It reports scale and units, separates correlation from causation, discusses measurement uncertainty, and states where a simplified model ceases to apply."},
        {"writing", "Close reading examines structure, voice, diction, imagery, argument, audience, and context. A strong analysis supports claims with specific textual features, considers plausible alternative readings, and revises for coherence without erasing the writer's intended tone."},
    };
    const auto found = contexts.find(category);
    if (found == contexts.end()) {
        throw std::runtime_error("unknown category: " + category);
    }
    return found->second;
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool add_special) {
    const int32_t count = -llama_tokenize(vocab, text.c_str(), text.size(), nullptr, 0, add_special, true);
    if (count <= 0) {
        throw std::runtime_error("tokenization failed");
    }
    std::vector<llama_token> result((size_t) count);
    if (llama_tokenize(vocab, text.c_str(), text.size(), result.data(), result.size(), add_special, true) != count) {
        throw std::runtime_error("tokenization size changed");
    }
    return result;
}

std::vector<llama_token> make_prompt(
        const llama_vocab * vocab, const corpus_item & item, int32_t target_tokens) {
    const std::string intro_text =
        "<|im_start|>user\nReference dossier for the " + item.category + " task:\n";
    const std::string body_text = category_context(item.category) + "\n";
    const std::string task_text = "\nTask: " + item.question +
        " Write a rigorous, self-contained response of at least 700 words. Develop the analysis fully and do not "
        "conclude before covering assumptions, reasoning, counterarguments, and practical implications.\n"
        "<|im_end|>\n<|im_start|>assistant\n";
    std::vector<llama_token> intro = tokenize(vocab, intro_text, true);
    const std::vector<llama_token> body = tokenize(vocab, body_text, false);
    const std::vector<llama_token> task = tokenize(vocab, task_text, false);
    if ((int64_t) intro.size() + (int64_t) task.size() > target_tokens || body.empty()) {
        throw std::runtime_error("prompt components exceed requested token count for " + item.id);
    }
    std::vector<llama_token> result = std::move(intro);
    const size_t body_target = (size_t) target_tokens - result.size() - task.size();
    result.reserve((size_t) target_tokens);
    for (size_t i = 0; i < body_target; ++i) {
        result.push_back(body[i % body.size()]);
    }
    result.insert(result.end(), task.begin(), task.end());
    if ((int32_t) result.size() != target_tokens) {
        throw std::runtime_error("failed to construct exact prompt length for " + item.id);
    }
    return result;
}

json demand_json(const llama_moe_demand_metrics & m) {
    return {
        {"router_boundaries", m.router_boundaries}, {"logical_ids", m.logical_ids},
        {"required_experts", m.required_experts}, {"cache_hits", m.cache_hits},
        {"cache_misses", m.cache_misses}, {"evictions", m.evictions},
        {"h2d_bytes", m.h2d_bytes}, {"miss_h2d_bytes", m.miss_h2d_bytes},
        {"router_event_wait_us", m.router_event_wait_us}, {"transfer_tickets", m.transfer_tickets},
        {"capacity_failures", m.capacity_failures}, {"stale_ticket_rejections", m.stale_ticket_rejections},
        {"wave_boundaries", m.wave_boundaries}, {"expert_waves", m.expert_waves},
        {"empty_waves", m.empty_waves}, {"wave_routes", m.wave_routes},
        {"wave_active_experts", m.wave_active_experts}, {"mapping_h2d_bytes", m.mapping_h2d_bytes},
        {"transfer_ready_waits", m.transfer_ready_waits}, {"compute_done_waits", m.compute_done_waits},
        {"compute_tickets", m.compute_tickets}, {"bank_reuses", m.bank_reuses},
        {"staging_wait_us", m.staging_wait_us}, {"demand_stall_us", m.demand_stall_us},
        {"pinned_staging_bytes", m.pinned_staging_bytes}, {"transfer_failures", m.transfer_failures},
        {"compute_aborts", m.compute_aborts}, {"lookahead_waves", m.lookahead_waves},
        {"lookahead_h2d_bytes", m.lookahead_h2d_bytes}, {"max_waves_per_layer", m.max_waves_per_layer},
    };
}

llama_moe_demand_metrics demand_delta(
        const llama_moe_demand_metrics & after, const llama_moe_demand_metrics & before) {
    llama_moe_demand_metrics m;
#define DELTA_FIELD(field) m.field = delta(after.field, before.field, #field)
    DELTA_FIELD(router_boundaries); DELTA_FIELD(logical_ids); DELTA_FIELD(cache_hits);
    DELTA_FIELD(cache_misses); DELTA_FIELD(required_experts); DELTA_FIELD(evictions);
    DELTA_FIELD(h2d_bytes); DELTA_FIELD(miss_h2d_bytes); DELTA_FIELD(router_event_wait_us);
    DELTA_FIELD(transfer_tickets); DELTA_FIELD(capacity_failures); DELTA_FIELD(stale_ticket_rejections);
    DELTA_FIELD(wave_boundaries); DELTA_FIELD(expert_waves); DELTA_FIELD(empty_waves);
    DELTA_FIELD(wave_routes); DELTA_FIELD(wave_active_experts); DELTA_FIELD(mapping_h2d_bytes);
    DELTA_FIELD(transfer_ready_waits); DELTA_FIELD(compute_done_waits); DELTA_FIELD(compute_tickets);
    DELTA_FIELD(bank_reuses); DELTA_FIELD(staging_wait_us); DELTA_FIELD(demand_stall_us);
    DELTA_FIELD(transfer_failures); DELTA_FIELD(compute_aborts); DELTA_FIELD(lookahead_waves);
    DELTA_FIELD(lookahead_h2d_bytes);
#undef DELTA_FIELD
    m.pinned_staging_bytes = after.pinned_staging_bytes;
    m.max_waves_per_layer = after.max_waves_per_layer;
    return m;
}

json eamc_json(const llama_moe_eamc_metrics & m) {
    return {
        {"decode_observations", m.decode_observations}, {"corpus_queries", m.corpus_queries},
        {"neighbor_aggregations", m.neighbor_aggregations}, {"row_normalizations", m.row_normalizations},
        {"layer_proximity_applications", m.layer_proximity_applications}, {"corpus_appends", m.corpus_appends},
        {"similar_replacements", m.similar_replacements}, {"victim_selections", m.victim_selections},
        {"batch_rejections", m.batch_rejections}, {"prefetch_tasks", m.prefetch_tasks},
        {"prefetch_enqueued", m.prefetch_enqueued}, {"prefetch_coalesced", m.prefetch_coalesced},
        {"prefetch_canceled", m.prefetch_canceled}, {"prefetch_submitted", m.prefetch_submitted},
        {"prefetch_completed", m.prefetch_completed}, {"prefetch_hits", m.prefetch_hits},
        {"prefetch_late", m.prefetch_late}, {"prefetch_prediction_candidates", m.prefetch_prediction_candidates},
        {"prefetch_prediction_true_positives", m.prefetch_prediction_true_positives},
        {"prefetch_demand_experts", m.prefetch_demand_experts}, {"prefetch_h2d_bytes", m.prefetch_h2d_bytes},
        {"prefetch_useful_bytes", m.prefetch_useful_bytes}, {"prefetch_wasted_bytes", m.prefetch_wasted_bytes},
        {"sidecar_writes", m.sidecar_writes}, {"prefetch_queue_peak", m.prefetch_queue_peak},
        {"prefetch_in_flight_peak", m.prefetch_in_flight_peak}, {"corpus_size", m.corpus_size},
        {"corpus_capacity", m.corpus_capacity},
    };
}

llama_moe_eamc_metrics eamc_delta(
        const llama_moe_eamc_metrics & after, const llama_moe_eamc_metrics & before) {
    llama_moe_eamc_metrics m = {};
#define DELTA_FIELD(field) m.field = delta(after.field, before.field, #field)
    DELTA_FIELD(decode_observations); DELTA_FIELD(corpus_queries); DELTA_FIELD(neighbor_aggregations);
    DELTA_FIELD(row_normalizations); DELTA_FIELD(layer_proximity_applications); DELTA_FIELD(corpus_appends);
    DELTA_FIELD(similar_replacements); DELTA_FIELD(victim_selections); DELTA_FIELD(batch_rejections);
    DELTA_FIELD(prefetch_tasks); DELTA_FIELD(prefetch_enqueued); DELTA_FIELD(prefetch_coalesced);
    DELTA_FIELD(prefetch_canceled); DELTA_FIELD(prefetch_submitted); DELTA_FIELD(prefetch_completed);
    DELTA_FIELD(prefetch_hits); DELTA_FIELD(prefetch_late); DELTA_FIELD(prefetch_prediction_candidates);
    DELTA_FIELD(prefetch_prediction_true_positives); DELTA_FIELD(prefetch_demand_experts);
    DELTA_FIELD(prefetch_h2d_bytes); DELTA_FIELD(prefetch_useful_bytes); DELTA_FIELD(prefetch_wasted_bytes);
    DELTA_FIELD(sidecar_writes);
#undef DELTA_FIELD
    m.prefetch_queue_peak = after.prefetch_queue_peak;
    m.prefetch_in_flight_peak = after.prefetch_in_flight_peak;
    m.corpus_size = after.corpus_size;
    m.corpus_capacity = after.corpus_capacity;
    return m;
}

bool run_request(
        llama_model * model, llama_context * ctx, llama_sampler * sampler, const llama_vocab * vocab,
        std::vector<llama_token> & prompt, int32_t n_decode, bool eamc,
        request_timings & timings) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_synchronize(ctx);
    llama_sampler_reset(sampler);
    if (eamc && (llama_moe_eamc_request_begin(ctx) != 0 ||
            llama_moe_eamc_set_phase(ctx, LLAMA_MOE_ACTIVATION_PHASE_PREFILL) != 0)) {
        return false;
    }

    const int64_t start = ggml_time_us();
    const llama_moe_demand_metrics demand_before = model->moe_demand_metrics();
    if (llama_decode(ctx, llama_batch_get_one(prompt.data(), (int32_t) prompt.size())) != 0) {
        if (eamc) {
            llama_moe_eamc_request_cancel(ctx);
        }
        return false;
    }
    timings.prefill_us = ggml_time_us() - start;
    const llama_moe_demand_metrics demand_after_prefill = model->moe_demand_metrics();
    timings.demand_prefill = demand_delta(demand_after_prefill, demand_before);
    if (eamc && llama_moe_eamc_set_phase(ctx, LLAMA_MOE_ACTIVATION_PHASE_DECODE) != 0) {
        llama_moe_eamc_request_cancel(ctx);
        return false;
    }

    int64_t previous_sample = 0;
    for (int32_t i = 0; i < n_decode; ++i) {
        const llama_token token = llama_sampler_sample(sampler, ctx, -1);
        const int64_t sample_time = ggml_time_us();
        if (i == 0) {
            timings.ttft_us = sample_time - start;
        } else {
            timings.tpot_us.push_back(sample_time - previous_sample);
        }
        previous_sample = sample_time;
        timings.generated.push_back(token);
        timings.saw_eog = timings.saw_eog || llama_vocab_is_eog(vocab, token);
        if (timings.saw_eog) {
            break;
        }
        if (llama_decode(ctx, llama_batch_get_one(&timings.generated.back(), 1)) != 0) {
            if (eamc) {
                llama_moe_eamc_request_cancel(ctx);
            }
            return false;
        }
    }
    llama_synchronize(ctx);
    if (eamc && llama_moe_eamc_request_end(ctx) != 0) {
        return false;
    }
    timings.total_us = ggml_time_us() - start;
    timings.decode_us = timings.total_us - timings.prefill_us;
    const llama_moe_demand_metrics demand_after_decode = model->moe_demand_metrics();
    timings.demand_decode = demand_delta(demand_after_decode, demand_after_prefill);
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_sampler * sampler = nullptr;
    try {
        const options opts = parse_options(argc, argv);
        // The raw API logger prints DEBUG messages by default.  CUDA graph
        // reuse is a hot-path message in this build, so retain diagnostics
        // above DEBUG without letting logging distort benchmark timings.
        llama_log_set(benchmark_log_callback, nullptr);
        const std::vector<corpus_item> corpus = select_corpus(
            load_corpus(opts.corpus), opts.history_per_category, opts.measure_per_category);
        if ((size_t) opts.request_limit != corpus.size()) {
            throw std::runtime_error("request limit must match the balanced corpus selection");
        }
        const int32_t history_target = 8 * opts.history_per_category;
        const bool eamc = opts.mode != "lru-demand";
        const bool prefetch = opts.mode == "eamc-prefetch";

        ggml_backend_load_all();
        llama_backend_init();
        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = 999;
        model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
        model_params.main_gpu = 0;
        model_params.moe_demand_slots_path = opts.store.c_str();
        model_params.moe_slots_per_layer = opts.slots;
        model_params.moe_eamc_eviction = eamc;
        model_params.moe_eamc_prefetch = prefetch;
        model_params.moe_eamc_capacity = opts.eamc_capacity;
        model_params.moe_eamc_neighbors = opts.neighbors;
        model_params.moe_eamc_prefetch_layers = opts.prefetch_layers;
        model_params.moe_eamc_prefetch_queue_capacity = opts.prefetch_queue;
        model = llama_model_load_from_file(opts.model.c_str(), model_params);
        if (!model) {
            throw std::runtime_error("model load failed");
        }

        llama_context_params context_params = llama_context_default_params();
        context_params.n_ctx = opts.n_ctx;
        context_params.n_batch = opts.n_batch;
        context_params.n_ubatch = opts.n_ubatch;
        context_params.n_threads = opts.threads;
        context_params.n_threads_batch = opts.threads;
        context_params.no_perf = false;
        ctx = llama_init_from_model(model, context_params);
        if (!ctx) {
            throw std::runtime_error("context creation failed");
        }
        llama_sampler_chain_params chain_params = llama_sampler_chain_default_params();
        sampler = llama_sampler_chain_init(chain_params);
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy());

        std::ofstream request_output(opts.output + ".requests.jsonl", std::ios::trunc);
        if (!request_output) {
            throw std::runtime_error("cannot open request output");
        }
        const llama_vocab * vocab = llama_model_get_vocab(model);
        llama_moe_demand_metrics demand_history = {};
        llama_moe_eamc_metrics eamc_history = {};
        int history_count = 0;
        int measured_count = 0;
        int early_eog_count = 0;
        std::vector<int64_t> measured_prefill;
        std::vector<int64_t> measured_tpot;

        for (size_t i = 0; i < (size_t) opts.request_limit; ++i) {
            const corpus_item & item = corpus[i];
            std::vector<llama_token> prompt = make_prompt(vocab, item, opts.prompt_tokens);
            request_timings timings;
            if (!run_request(model, ctx, sampler, vocab, prompt, opts.decode_tokens, eamc, timings)) {
                throw std::runtime_error("request failed: " + item.id);
            }
            early_eog_count += timings.saw_eog ? 1 : 0;
            if (timings.saw_eog) {
                throw std::runtime_error("request generated EOG before fixed decode length: " + item.id);
            }
            json row = {
                {"index", i}, {"id", item.id}, {"category", item.category}, {"split", item.split},
                {"prompt_tokens", prompt.size()}, {"decode_tokens", timings.generated.size()},
                {"prefill_us", timings.prefill_us}, {"decode_us", timings.decode_us},
                {"ttft_us", timings.ttft_us}, {"tpot_us", timings.tpot_us},
                {"demand_prefill", demand_json(timings.demand_prefill)},
                {"demand_decode", demand_json(timings.demand_decode)},
                {"total_us", timings.total_us}, {"saw_eog", timings.saw_eog},
                {"generated_tokens", timings.generated},
            };
            request_output << row.dump() << '\n';
            request_output.flush();

            if (item.split == "history") {
                ++history_count;
            } else {
                ++measured_count;
                measured_prefill.push_back(timings.prefill_us);
                measured_tpot.insert(measured_tpot.end(), timings.tpot_us.begin(), timings.tpot_us.end());
            }
            if (history_count == history_target && measured_count == 0) {
                demand_history = model->moe_demand_metrics();
                if (eamc && llama_moe_eamc_get_metrics(ctx, &eamc_history) != 0) {
                    throw std::runtime_error("failed to snapshot EAMC history metrics");
                }
            }
            std::fprintf(stderr, "benchmark request %zu/%zu id=%s split=%s ttft_ms=%.3f\n",
                i + 1, (size_t) opts.request_limit, item.id.c_str(), item.split.c_str(), timings.ttft_us / 1000.0);
        }

        const llama_moe_demand_metrics demand_total = model->moe_demand_metrics();
        llama_moe_eamc_metrics eamc_total = {};
        if (eamc && llama_moe_eamc_get_metrics(ctx, &eamc_total) != 0) {
            throw std::runtime_error("failed to read final EAMC metrics");
        }
        const double prefill_sum_us = std::accumulate(measured_prefill.begin(), measured_prefill.end(), 0.0);
        const double tpot_sum_us = std::accumulate(measured_tpot.begin(), measured_tpot.end(), 0.0);
        json output = {
            {"schema", "moe-v2-benchmark-v1"},
            {"config", {
                {"model", opts.model}, {"store", opts.store}, {"corpus", opts.corpus}, {"mode", opts.mode},
                {"slots_per_prefill_wave", opts.slots},
                {"shared_cache_slots_per_layer", std::min<uint32_t>(256, 2 * opts.slots)},
                {"transfer_pipelines", 2},
                {"eamc_capacity", opts.eamc_capacity}, {"neighbors", opts.neighbors},
                {"prefetch_layers", opts.prefetch_layers}, {"prefetch_queue", opts.prefetch_queue},
                {"prompt_tokens", opts.prompt_tokens}, {"decode_tokens", opts.decode_tokens},
                {"n_ctx", opts.n_ctx}, {"n_batch", opts.n_batch}, {"n_ubatch", opts.n_ubatch},
                {"decode_batch", 1}, {"threads", opts.threads}, {"seed", opts.seed},
                {"history_per_category", opts.history_per_category},
                {"measure_per_category", opts.measure_per_category},
                {"request_limit", opts.request_limit},
                {"prompt_format", "chatml"}, {"sampler", "greedy"}, {"temperature", 0},
            }},
            {"counts", {
                {"history_requests", history_count}, {"measured_requests", measured_count},
                {"early_eog_requests", early_eog_count}, {"measured_tpot_samples", measured_tpot.size()},
            }},
            {"performance", {
                {"aggregate_prefill_tokens_per_second",
                    measured_count ? json(measured_count * opts.prompt_tokens * 1000000.0 / prefill_sum_us) : json(nullptr)},
                {"aggregate_decode_tokens_per_second",
                    measured_tpot.empty() ? json(nullptr) : json(measured_tpot.size() * 1000000.0 / tpot_sum_us)},
            }},
            {"demand", {
                {"history", demand_json(demand_history)},
                {"measured", demand_json(demand_delta(demand_total, demand_history))},
                {"total", demand_json(demand_total)},
            }},
            {"eamc", eamc ? json({
                {"history", eamc_json(eamc_history)},
                {"measured", eamc_json(eamc_delta(eamc_total, eamc_history))},
                {"total", eamc_json(eamc_total)},
            }) : json(nullptr)},
            {"resources", {
                {"process_peak_dram_bytes", process_peak_dram_bytes()},
            }},
        };
        std::ofstream result_output(opts.output, std::ios::trunc);
        result_output << output.dump(2) << '\n';
        if (!result_output) {
            throw std::runtime_error("failed to write result output");
        }

        llama_sampler_free(sampler);
        sampler = nullptr;
        llama_free(ctx);
        ctx = nullptr;
        llama_model_free(model);
        model = nullptr;
        llama_backend_free();
        return early_eog_count == 0 ? 0 : 9;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "benchmark error: %s\n", error.what());
        if (sampler) llama_sampler_free(sampler);
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        llama_backend_free();
        return 1;
    }
}
