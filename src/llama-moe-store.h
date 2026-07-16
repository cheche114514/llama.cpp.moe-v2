#pragma once

#include "ggml.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using llama_moe_sha256 = std::array<uint8_t, 32>;

enum class llama_moe_expert_kind : uint32_t {
    gate = 0,
    up = 1,
    down = 2,
    gate_up = 3,
};

struct llama_moe_store_entry {
    uint32_t layer = 0;
    uint32_t expert = 0;
    llama_moe_expert_kind kind = llama_moe_expert_kind::gate;
    ggml_type type = GGML_TYPE_COUNT;

    uint64_t source_tensor_index = 0;
    uint64_t source_offset = 0;
    uint64_t store_offset = 0;
    uint64_t length = 0;
    uint32_t alignment = 0;
    uint32_t n_dims = 0;

    std::array<uint64_t, GGML_MAX_DIMS> ne = {};
    std::array<uint64_t, GGML_MAX_DIMS> nb = {};
    llama_moe_sha256 checksum = {};
    std::string tensor_name;
};

struct llama_moe_store_manifest {
    uint32_t version = 0;
    uint32_t alignment = 0;
    uint32_t n_layer = 0;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;

    uint64_t data_offset = 0;
    uint64_t file_size = 0;
    uint64_t source_file_size = 0;

    std::string architecture;
    llama_moe_sha256 source_sha256 = {};
    llama_moe_sha256 entries_sha256 = {};
    std::vector<llama_moe_store_entry> entries;
};

struct llama_moe_repack_params {
    std::string model_path;
    std::string store_path;
    uint32_t alignment = 4096;
};

class llama_moe_host_ram_store {
public:
    llama_moe_host_ram_store(
            const std::string & path,
            const llama_moe_sha256 * expected_model_sha256 = nullptr,
            bool use_direct_io = false);

    const llama_moe_store_manifest & manifest() const;

    std::pair<const uint8_t *, size_t> get(
            uint32_t layer,
            uint32_t expert,
            llama_moe_expert_kind kind) const;

    const llama_moe_store_entry & entry(
            uint32_t layer,
            uint32_t expert,
            llama_moe_expert_kind kind) const;

    size_t size() const;

private:
    static uint64_t make_key(uint32_t layer, uint32_t expert, llama_moe_expert_kind kind);

    llama_moe_store_manifest manifest_;
    std::vector<uint8_t> data_;
    std::unordered_map<uint64_t, size_t> entry_index_;
};

llama_moe_sha256 llama_moe_sha256_bytes(const void * data, size_t size);
llama_moe_sha256 llama_moe_sha256_file(const std::string & path);
std::string llama_moe_sha256_hex(const llama_moe_sha256 & digest);

const char * llama_moe_expert_kind_name(llama_moe_expert_kind kind);

llama_moe_store_manifest llama_moe_repack_gguf(const llama_moe_repack_params & params);

size_t llama_moe_verify_store_against_gguf(
        const llama_moe_host_ram_store & store,
        const std::string & model_path,
        size_t sample_count);
