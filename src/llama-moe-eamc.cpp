#include "llama-moe-eamc.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {

double matrix_norm(const std::vector<uint64_t> & counts) {
    long double sum = 0.0;
    for (uint64_t value : counts) {
        const long double x = (long double) value;
        sum += x * x;
    }
    return std::sqrt((double) sum);
}

bool concrete_phase(llama_moe_activation_phase phase) {
    return phase == LLAMA_MOE_ACTIVATION_PHASE_PREFILL ||
           phase == LLAMA_MOE_ACTIVATION_PHASE_DECODE;
}

} // namespace

llama_moe_prefetch_queue::llama_moe_prefetch_queue(size_t capacity) : capacity_(capacity) {
    if (capacity == 0) {
        throw std::invalid_argument("decode EAMC prefetch queue capacity must be positive");
    }
    tasks_.reserve(capacity);
}

bool llama_moe_prefetch_queue::higher_priority(
        const llama_moe_prefetch_task & lhs,
        const llama_moe_prefetch_task & rhs) const {
    if (lhs.task_class != rhs.task_class) {
        return lhs.task_class == llama_moe_prefetch_class::demand;
    }
    if (lhs.priority != rhs.priority) {
        return lhs.priority > rhs.priority;
    }
    if (lhs.target_layer != rhs.target_layer) {
        return lhs.target_layer < rhs.target_layer;
    }
    if (lhs.logical_expert != rhs.logical_expert) {
        return lhs.logical_expert < rhs.logical_expert;
    }
    return lhs.sequence < rhs.sequence;
}

bool llama_moe_prefetch_queue::same_key(
        const llama_moe_prefetch_task & lhs,
        const llama_moe_prefetch_task & rhs) const {
    return lhs.task_class == rhs.task_class && lhs.request_epoch == rhs.request_epoch &&
        lhs.target_layer == rhs.target_layer && lhs.logical_expert == rhs.logical_expert;
}

llama_moe_prefetch_submit_result llama_moe_prefetch_queue::submit(llama_moe_prefetch_task task) {
    if (task.request_epoch == 0 || task.target_layer <= task.source_layer ||
            !std::isfinite(task.probability) || !std::isfinite(task.priority) ||
            task.probability <= 0.0f || task.priority <= 0.0f) {
        throw std::invalid_argument("invalid decode EAMC prefetch task");
    }
    auto duplicate = std::find_if(tasks_.begin(), tasks_.end(), [&](const auto & queued) {
        return same_key(queued, task);
    });
    if (duplicate != tasks_.end()) {
        task.sequence = duplicate->sequence;
        *duplicate = task;
        metrics_.coalesced++;
        return llama_moe_prefetch_submit_result::coalesced;
    }

    task.sequence = next_sequence_++;
    if (tasks_.size() == capacity_) {
        auto worst = std::max_element(tasks_.begin(), tasks_.end(), [&](const auto & lhs, const auto & rhs) {
            return higher_priority(lhs, rhs);
        });
        if (worst == tasks_.end() || !higher_priority(task, *worst)) {
            metrics_.rejected++;
            return llama_moe_prefetch_submit_result::rejected;
        }
        *worst = task;
        metrics_.rejected++;
        metrics_.inserted++;
        return llama_moe_prefetch_submit_result::replaced;
    } else {
        tasks_.push_back(task);
    }
    metrics_.inserted++;
    metrics_.peak_size = std::max(metrics_.peak_size, (uint32_t) tasks_.size());
    return llama_moe_prefetch_submit_result::inserted;
}

uint64_t llama_moe_prefetch_queue::cancel_stale(uint64_t request_epoch, uint32_t current_layer) {
    const size_t before = tasks_.size();
    tasks_.erase(std::remove_if(tasks_.begin(), tasks_.end(), [&](const auto & task) {
        return task.request_epoch != request_epoch || task.target_layer <= current_layer;
    }), tasks_.end());
    const uint64_t canceled = before - tasks_.size();
    metrics_.canceled += canceled;
    return canceled;
}

uint64_t llama_moe_prefetch_queue::cancel_superseded(
        uint64_t request_epoch,
        uint32_t target_layer,
        uint64_t prediction_generation,
        const std::vector<uint32_t> & retained_experts) {
    if (request_epoch == 0 || prediction_generation == 0) {
        throw std::invalid_argument("invalid superseded prefetch generation");
    }
    const size_t before = tasks_.size();
    tasks_.erase(std::remove_if(tasks_.begin(), tasks_.end(), [&](const auto & task) {
        return task.request_epoch == request_epoch && task.target_layer == target_layer &&
            task.prediction_generation < prediction_generation &&
            std::find(retained_experts.begin(), retained_experts.end(), task.logical_expert) ==
                retained_experts.end();
    }), tasks_.end());
    const uint64_t canceled = before - tasks_.size();
    metrics_.canceled += canceled;
    return canceled;
}

uint64_t llama_moe_prefetch_queue::cancel_epoch(uint64_t request_epoch) {
    const size_t before = tasks_.size();
    tasks_.erase(std::remove_if(tasks_.begin(), tasks_.end(), [&](const auto & task) {
        return task.request_epoch == request_epoch;
    }), tasks_.end());
    const uint64_t canceled = before - tasks_.size();
    metrics_.canceled += canceled;
    return canceled;
}

std::optional<llama_moe_prefetch_task> llama_moe_prefetch_queue::pop(
        uint64_t request_epoch,
        uint32_t current_layer) {
    cancel_stale(request_epoch, current_layer);
    if (tasks_.empty()) {
        return std::nullopt;
    }
    const auto best = std::min_element(tasks_.begin(), tasks_.end(), [&](const auto & lhs, const auto & rhs) {
        return higher_priority(lhs, rhs);
    });
    llama_moe_prefetch_task result = *best;
    tasks_.erase(best);
    metrics_.popped++;
    return result;
}

size_t llama_moe_prefetch_queue::size() const {
    return tasks_.size();
}

size_t llama_moe_prefetch_queue::capacity() const {
    return capacity_;
}

bool llama_moe_prefetch_queue::contains(
        uint64_t request_epoch,
        uint32_t target_layer,
        uint32_t logical_expert) const {
    return std::any_of(tasks_.begin(), tasks_.end(), [&](const auto & task) {
        return task.request_epoch == request_epoch && task.target_layer == target_layer &&
            task.logical_expert == logical_expert;
    });
}

llama_moe_prefetch_queue_metrics llama_moe_prefetch_queue::metrics() const {
    return metrics_;
}

llama_moe_eamc_corpus::llama_moe_eamc_corpus(
        uint32_t n_layer,
        uint32_t n_expert,
        uint32_t capacity,
        uint32_t n_neighbors,
        uint32_t prefetch_layers,
        uint32_t prefetch_experts) :
    n_layer_(n_layer),
    n_expert_(n_expert),
    capacity_(capacity),
    n_neighbors_(n_neighbors),
    prefetch_layers_(prefetch_layers),
    prefetch_experts_(prefetch_experts) {
    if (n_layer == 0 || n_expert == 0 || capacity < 2 ||
            n_neighbors < 2 || n_neighbors > capacity || prefetch_layers >= n_layer ||
            prefetch_experts > n_expert || ((prefetch_layers == 0) != (prefetch_experts == 0))) {
        throw std::invalid_argument("invalid decode EAMC dimensions or capacity");
    }
    entries_.reserve(capacity);
}

double llama_moe_eamc_corpus::cosine_similarity(
        const std::vector<uint64_t> & lhs,
        const std::vector<uint64_t> & rhs,
        const std::vector<uint64_t> * tokens_per_layer,
        uint32_t n_expert) {
    if (lhs.size() != rhs.size() || lhs.empty() || n_expert == 0 || lhs.size() % n_expert != 0) {
        throw std::invalid_argument("invalid EAMC cosine dimensions");
    }
    const size_t n_layer = lhs.size() / n_expert;
    if (tokens_per_layer && tokens_per_layer->size() != n_layer) {
        throw std::invalid_argument("invalid EAMC cosine row mask");
    }

    long double dot = 0.0;
    long double lhs_sq = 0.0;
    long double rhs_sq = 0.0;
    for (size_t layer = 0; layer < n_layer; ++layer) {
        if (tokens_per_layer && (*tokens_per_layer)[layer] == 0) {
            continue;
        }
        for (size_t expert = 0; expert < n_expert; ++expert) {
            const size_t index = layer * n_expert + expert;
            const long double a = (long double) lhs[index];
            const long double b = (long double) rhs[index];
            dot += a * b;
            lhs_sq += a * a;
            rhs_sq += b * b;
        }
    }
    if (lhs_sq == 0.0 || rhs_sq == 0.0) {
        return 0.0;
    }
    return std::clamp((double) (dot / std::sqrt(lhs_sq * rhs_sq)), 0.0, 1.0);
}

llama_moe_eamc_prediction llama_moe_eamc_corpus::predict(
        const std::vector<uint64_t> & partial_counts,
        const std::vector<uint64_t> & tokens_per_layer) {
    const size_t matrix_size = (size_t) n_layer_ * n_expert_;
    if (partial_counts.size() != matrix_size || tokens_per_layer.size() != n_layer_) {
        throw std::invalid_argument("invalid partial decode EAM dimensions");
    }

    std::lock_guard<std::mutex> lock(mutex_);
    metrics_.corpus_queries++;
    llama_moe_eamc_prediction result;
    result.probabilities.resize(matrix_size);
    if (entries_.empty()) {
        return result;
    }

    struct match {
        size_t index;
        double similarity;
    };
    std::vector<match> matches;
    matches.reserve(entries_.size());
    for (size_t i = 0; i < entries_.size(); ++i) {
        matches.push_back({i, cosine_similarity(
            partial_counts, entries_[i].counts, &tokens_per_layer, n_expert_)});
    }
    std::stable_sort(matches.begin(), matches.end(), [&](const match & lhs, const match & rhs) {
        if (lhs.similarity != rhs.similarity) {
            return lhs.similarity > rhs.similarity;
        }
        return entries_[lhs.index].request_id < entries_[rhs.index].request_id;
    });
    matches.resize(std::min<size_t>(matches.size(), n_neighbors_));

    std::vector<long double> aggregate(matrix_size);
    long double total_weight = 0.0;
    for (const auto & match : matches) {
        if (match.similarity <= 0.0) {
            continue;
        }
        const entry & selected = entries_[match.index];
        const long double weight = (long double) match.similarity;
        total_weight += weight;
        result.neighbor_ids.push_back(selected.request_id);
        result.neighbor_similarities.push_back(match.similarity);
        for (size_t i = 0; i < matrix_size; ++i) {
            aggregate[i] += weight * (long double) selected.counts[i];
        }
    }
    if (result.neighbor_ids.empty() || total_weight == 0.0) {
        return result;
    }
    metrics_.neighbor_aggregations++;

    for (uint32_t layer = 0; layer < n_layer_; ++layer) {
        long double row_sum = 0.0;
        const size_t row = (size_t) layer * n_expert_;
        for (uint32_t expert = 0; expert < n_expert_; ++expert) {
            row_sum += aggregate[row + expert];
        }
        if (row_sum > 0.0) {
            for (uint32_t expert = 0; expert < n_expert_; ++expert) {
                result.probabilities[row + expert] = (float) (aggregate[row + expert] / row_sum);
            }
        }
        metrics_.row_normalizations++;
    }
    return result;
}

std::vector<float> llama_moe_eamc_corpus::apply_layer_proximity(
        const llama_moe_eamc_prediction & prediction,
        uint32_t current_layer) {
    if (prediction.probabilities.size() != (size_t) n_layer_ * n_expert_ ||
            current_layer >= n_layer_) {
        throw std::invalid_argument("invalid EAMC layer-proximity input");
    }
    std::vector<float> result(prediction.probabilities);
    for (uint32_t layer = 0; layer < n_layer_; ++layer) {
        const uint32_t distance = current_layer > layer ? current_layer - layer : layer - current_layer;
        const float proximity = 1.0f / (1.0f + (float) distance);
        const size_t row = (size_t) layer * n_expert_;
        for (uint32_t expert = 0; expert < n_expert_; ++expert) {
            result[row + expert] *= proximity;
        }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    metrics_.layer_proximity_applications++;
    return result;
}

uint64_t llama_moe_eamc_corpus::insert(const std::vector<uint64_t> & complete_counts) {
    if (complete_counts.size() != (size_t) n_layer_ * n_expert_ || matrix_norm(complete_counts) == 0.0) {
        throw std::invalid_argument("invalid complete decode EAM");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    entry incoming;
    incoming.request_id = next_request_id_++;
    incoming.counts = complete_counts;
    incoming.norm = matrix_norm(complete_counts);

    if (entries_.size() < capacity_) {
        entries_.push_back(std::move(incoming));
        metrics_.corpus_appends++;
        return 0;
    }

    size_t replacement = 0;
    double best_similarity = -1.0;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const double similarity = cosine_similarity(
            complete_counts, entries_[i].counts, nullptr, n_expert_);
        if (similarity > best_similarity ||
                (similarity == best_similarity && entries_[i].request_id < entries_[replacement].request_id)) {
            best_similarity = similarity;
            replacement = i;
        }
    }
    const uint64_t replaced_id = entries_[replacement].request_id;
    entries_[replacement] = std::move(incoming);
    metrics_.corpus_appends++;
    metrics_.similar_replacements++;
    return replaced_id;
}

void llama_moe_eamc_corpus::record_decode_observation() {
    std::lock_guard<std::mutex> lock(mutex_);
    metrics_.decode_observations++;
}

void llama_moe_eamc_corpus::record_victim_selections(uint64_t count) {
    std::lock_guard<std::mutex> lock(mutex_);
    metrics_.victim_selections += count;
}

void llama_moe_eamc_corpus::record_batch_rejection() {
    std::lock_guard<std::mutex> lock(mutex_);
    metrics_.batch_rejections++;
}

void llama_moe_eamc_corpus::record_prefetch_tasks(uint64_t count) {
    std::lock_guard<std::mutex> lock(mutex_);
    metrics_.prefetch_tasks += count;
}

void llama_moe_eamc_corpus::record_prefetch_runtime(const llama_moe_prefetch_runtime_delta & delta) {
    std::lock_guard<std::mutex> lock(mutex_);
    metrics_.prefetch_enqueued += delta.enqueued;
    metrics_.prefetch_coalesced += delta.coalesced;
    metrics_.prefetch_canceled += delta.canceled;
    metrics_.prefetch_submitted += delta.submitted;
    metrics_.prefetch_completed += delta.completed;
    metrics_.prefetch_hits += delta.hits;
    metrics_.prefetch_late += delta.late;
    metrics_.prefetch_prediction_candidates += delta.prediction_candidates;
    metrics_.prefetch_prediction_true_positives += delta.prediction_true_positives;
    metrics_.prefetch_demand_experts += delta.demand_experts;
    metrics_.prefetch_h2d_bytes += delta.h2d_bytes;
    metrics_.prefetch_useful_bytes += delta.useful_bytes;
    metrics_.prefetch_wasted_bytes += delta.wasted_bytes;
    metrics_.prefetch_queue_peak = std::max(metrics_.prefetch_queue_peak, delta.queue_peak);
    metrics_.prefetch_in_flight_peak = std::max(metrics_.prefetch_in_flight_peak, delta.in_flight_peak);
}

uint64_t llama_moe_eamc_corpus::acquire_request() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (request_active_) {
        throw std::runtime_error("decode EAMC already has an active request for this model");
    }
    request_active_ = true;
    return next_request_epoch_++;
}

void llama_moe_eamc_corpus::release_request() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!request_active_) {
        throw std::runtime_error("decode EAMC has no active request to release");
    }
    request_active_ = false;
}

uint32_t llama_moe_eamc_corpus::n_layer() const {
    return n_layer_;
}

uint32_t llama_moe_eamc_corpus::n_expert() const {
    return n_expert_;
}

uint32_t llama_moe_eamc_corpus::capacity() const {
    return capacity_;
}

uint32_t llama_moe_eamc_corpus::prefetch_layers() const {
    return prefetch_layers_;
}

uint32_t llama_moe_eamc_corpus::prefetch_experts() const {
    return prefetch_experts_;
}

size_t llama_moe_eamc_corpus::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.size();
}

std::vector<uint64_t> llama_moe_eamc_corpus::request_ids() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<uint64_t> result;
    result.reserve(entries_.size());
    for (const auto & item : entries_) {
        result.push_back(item.request_id);
    }
    return result;
}

std::vector<uint64_t> llama_moe_eamc_corpus::entry_counts(uint64_t request_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = std::find_if(entries_.begin(), entries_.end(), [&](const entry & item) {
        return item.request_id == request_id;
    });
    if (it == entries_.end()) {
        throw std::out_of_range("decode EAMC request id is not present");
    }
    return it->counts;
}

llama_moe_eamc_metrics llama_moe_eamc_corpus::metrics() const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto result = metrics_;
    result.corpus_size = (uint32_t) entries_.size();
    result.corpus_capacity = capacity_;
    return result;
}

llama_moe_eamc_request::llama_moe_eamc_request(llama_moe_eamc_corpus & corpus) :
    corpus_(corpus),
    counts_((size_t) corpus.n_layer() * corpus.n_expert()),
    tokens_per_layer_(corpus.n_layer()) {
}

llama_moe_eamc_request::~llama_moe_eamc_request() {
    if (active_) {
        try {
            corpus_.release_request();
        } catch (...) {
        }
    }
}

void llama_moe_eamc_request::begin() {
    if (active_) {
        throw std::runtime_error("decode EAMC request is already active");
    }
    epoch_ = corpus_.acquire_request();
    std::fill(counts_.begin(), counts_.end(), 0);
    std::fill(tokens_per_layer_.begin(), tokens_per_layer_.end(), 0);
    decode_tokens_ = 0;
    prediction_generation_ = 0;
    active_ = true;
}

bool llama_moe_eamc_request::end() {
    if (!active_) {
        throw std::runtime_error("decode EAMC request is not active");
    }
    bool inserted = false;
    try {
        if (decode_tokens_ != 0) {
            corpus_.insert(counts_);
            inserted = true;
        }
    } catch (...) {
        active_ = false;
        corpus_.release_request();
        throw;
    }
    active_ = false;
    corpus_.release_request();
    epoch_ = 0;
    return inserted;
}

void llama_moe_eamc_request::cancel() {
    if (!active_) {
        throw std::runtime_error("decode EAMC request is not active");
    }
    active_ = false;
    corpus_.release_request();
    std::fill(counts_.begin(), counts_.end(), 0);
    std::fill(tokens_per_layer_.begin(), tokens_per_layer_.end(), 0);
    decode_tokens_ = 0;
    epoch_ = 0;
    prediction_generation_ = 0;
}

bool llama_moe_eamc_request::active() const {
    return active_;
}

void llama_moe_eamc_request::set_phase(llama_moe_activation_phase phase) {
    if (phase != LLAMA_MOE_ACTIVATION_PHASE_AUTO && !concrete_phase(phase)) {
        throw std::invalid_argument("invalid decode EAMC phase");
    }
    phase_ = phase;
}

llama_moe_activation_phase llama_moe_eamc_request::resolve_phase(uint32_t n_tokens) const {
    if (phase_ != LLAMA_MOE_ACTIVATION_PHASE_AUTO) {
        return phase_;
    }
    return n_tokens > 1 ? LLAMA_MOE_ACTIVATION_PHASE_PREFILL : LLAMA_MOE_ACTIVATION_PHASE_DECODE;
}

std::vector<float> llama_moe_eamc_request::observe_and_score(
        llama_moe_activation_phase phase,
        uint32_t layer,
        const std::vector<int32_t> & logical_ids,
        uint32_t n_expert_used,
        uint32_t n_tokens) {
    return observe_and_predict(phase, layer, logical_ids, n_expert_used, n_tokens).victim_priorities;
}

llama_moe_eamc_decision llama_moe_eamc_request::observe_and_predict(
        llama_moe_activation_phase phase,
        uint32_t layer,
        const std::vector<int32_t> & logical_ids,
        uint32_t n_expert_used,
        uint32_t n_tokens) {
    llama_moe_eamc_decision result;
    if (!active_ || phase == LLAMA_MOE_ACTIVATION_PHASE_PREFILL) {
        return result;
    }
    if (phase != LLAMA_MOE_ACTIVATION_PHASE_DECODE) {
        throw std::invalid_argument("decode EAMC observation requires an explicit data phase");
    }
    if (n_tokens != 1 || logical_ids.size() != n_expert_used) {
        corpus_.record_batch_rejection();
        throw std::length_error("decode EAMC supports batch=1 only");
    }
    if (layer >= corpus_.n_layer() || n_expert_used == 0 || n_expert_used > corpus_.n_expert()) {
        throw std::out_of_range("decode EAMC observation dimensions are invalid");
    }
    const size_t row = (size_t) layer * corpus_.n_expert();
    for (int32_t expert : logical_ids) {
        if (expert < 0 || (uint32_t) expert >= corpus_.n_expert()) {
            throw std::out_of_range("decode EAMC expert id is out of range");
        }
        counts_[row + (uint32_t) expert]++;
    }
    tokens_per_layer_[layer]++;
    decode_tokens_ = std::max(decode_tokens_, tokens_per_layer_[layer]);
    corpus_.record_decode_observation();
    const auto prediction = corpus_.predict(counts_, tokens_per_layer_);
    if (prediction.neighbor_ids.empty()) {
        return result;
    }

    result.has_neighbors = true;
    const auto priorities = corpus_.apply_layer_proximity(prediction, layer);
    result.victim_priorities.assign(
        priorities.begin() + row, priorities.begin() + row + corpus_.n_expert());

    const uint32_t last_layer = std::min(
        corpus_.n_layer() - 1, layer + corpus_.prefetch_layers());
    for (uint32_t target = layer + 1; target <= last_layer; ++target) {
        std::vector<uint32_t> experts(corpus_.n_expert());
        for (uint32_t expert = 0; expert < corpus_.n_expert(); ++expert) {
            experts[expert] = expert;
        }
        const size_t target_row = (size_t) target * corpus_.n_expert();
        std::stable_sort(experts.begin(), experts.end(), [&](uint32_t lhs, uint32_t rhs) {
            if (prediction.probabilities[target_row + lhs] != prediction.probabilities[target_row + rhs]) {
                return prediction.probabilities[target_row + lhs] > prediction.probabilities[target_row + rhs];
            }
            return lhs < rhs;
        });
        experts.resize(corpus_.prefetch_experts());
        for (uint32_t expert : experts) {
            const float probability = prediction.probabilities[target_row + expert];
            const float priority = priorities[target_row + expert];
            if (probability <= 0.0f || priority <= 0.0f) {
                continue;
            }
            result.prefetch_tasks.push_back({
                llama_moe_prefetch_class::speculative,
                epoch_,
                prediction_generation_ + 1,
                0,
                layer,
                target,
                expert,
                probability,
                priority,
            });
        }
    }
    prediction_generation_++;
    corpus_.record_prefetch_tasks(result.prefetch_tasks.size());
    return result;
}

void llama_moe_eamc_request::record_victim_selections(uint64_t count) {
    corpus_.record_victim_selections(count);
}

void llama_moe_eamc_request::record_prefetch_runtime(const llama_moe_prefetch_runtime_delta & delta) {
    corpus_.record_prefetch_runtime(delta);
}

const std::vector<uint64_t> & llama_moe_eamc_request::counts() const {
    return counts_;
}

const std::vector<uint64_t> & llama_moe_eamc_request::tokens_per_layer() const {
    return tokens_per_layer_;
}

uint64_t llama_moe_eamc_request::decode_tokens() const {
    return decode_tokens_;
}

uint64_t llama_moe_eamc_request::epoch() const {
    return epoch_;
}
