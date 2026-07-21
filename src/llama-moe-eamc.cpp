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

llama_moe_eamc_corpus::llama_moe_eamc_corpus(
        uint32_t n_layer,
        uint32_t n_expert,
        uint32_t capacity,
        uint32_t n_neighbors) :
    n_layer_(n_layer),
    n_expert_(n_expert),
    capacity_(capacity),
    n_neighbors_(n_neighbors) {
    if (n_layer == 0 || n_expert == 0 || capacity < 2 ||
            n_neighbors < 2 || n_neighbors > capacity) {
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
        uint32_t current_layer,
        uint32_t target_layer) {
    if (prediction.probabilities.size() != (size_t) n_layer_ * n_expert_ ||
            current_layer >= n_layer_ || target_layer >= n_layer_) {
        throw std::invalid_argument("invalid EAMC layer-proximity input");
    }
    const uint32_t distance = current_layer > target_layer ?
        current_layer - target_layer : target_layer - current_layer;
    const float proximity = 1.0f / (1.0f + (float) distance);
    std::vector<float> result(n_expert_);
    const size_t row = (size_t) target_layer * n_expert_;
    for (uint32_t expert = 0; expert < n_expert_; ++expert) {
        result[expert] = prediction.probabilities[row + expert] * proximity;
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

void llama_moe_eamc_corpus::acquire_request() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (request_active_) {
        throw std::runtime_error("decode EAMC already has an active request for this model");
    }
    request_active_ = true;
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
    corpus_.acquire_request();
    std::fill(counts_.begin(), counts_.end(), 0);
    std::fill(tokens_per_layer_.begin(), tokens_per_layer_.end(), 0);
    decode_tokens_ = 0;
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
    if (!active_ || phase == LLAMA_MOE_ACTIVATION_PHASE_PREFILL) {
        return {};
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
        return {};
    }
    return corpus_.apply_layer_proximity(prediction, layer, layer);
}

void llama_moe_eamc_request::record_victim_selections(uint64_t count) {
    corpus_.record_victim_selections(count);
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
