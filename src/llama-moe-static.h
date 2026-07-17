#pragma once

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama-moe-store.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

class llama_moe_static_page_table {
public:
    llama_moe_static_page_table(
            uint32_t n_expert,
            const std::vector<uint32_t> & slot_to_logical,
            bool require_complete);

    static llama_moe_static_page_table identity(uint32_t n_expert);

    int32_t slot(uint32_t logical_expert) const;

    uint32_t n_expert() const;
    uint32_t n_slots() const;
    const std::vector<int32_t> & logical_to_slot() const;
    const std::vector<uint32_t> & slot_to_logical() const;

private:
    std::vector<int32_t> logical_to_slot_;
    std::vector<uint32_t> slot_to_logical_;
};

struct llama_moe_static_source_layer {
    uint32_t layer = 0;
    ggml_tensor * gate = nullptr;
    ggml_tensor * up = nullptr;
    ggml_tensor * down = nullptr;
    ggml_tensor * gate_up = nullptr;
};

struct llama_moe_static_slot_layer {
    uint32_t layer = 0;
    ggml_tensor * page_table = nullptr;
    ggml_tensor * presence_table = nullptr;
    ggml_tensor * page_table_alt = nullptr;
    ggml_tensor * presence_table_alt = nullptr;
    ggml_tensor * gate = nullptr;
    ggml_tensor * up = nullptr;
    ggml_tensor * down = nullptr;
    ggml_tensor * gate_up = nullptr;
};

class llama_moe_static_runtime {
public:
    llama_moe_static_runtime(
            const std::string & store_path,
            const llama_moe_sha256 & source_model_sha256,
            const std::string & architecture,
            uint32_t n_layer,
            uint32_t n_expert,
            ggml_backend_dev_t device,
            ggml_backend_buffer_type_t buft,
            const std::vector<llama_moe_static_source_layer> & sources);

    const llama_moe_static_slot_layer & layer(uint32_t layer) const;
    const llama_moe_static_page_table & page_table(uint32_t layer) const;

    uint32_t n_layer() const;
    uint32_t n_expert() const;
    size_t host_bytes() const;
    size_t gpu_bytes() const;

private:
    const llama_moe_store_entry & find_entry(
            uint32_t layer,
            uint32_t expert,
            llama_moe_expert_kind kind) const;

    void upload_tensor(
            ggml_tensor * dst,
            const ggml_tensor * source,
            uint32_t layer,
            llama_moe_expert_kind kind);

    llama_moe_host_ram_store store_;
    ggml_context_ptr ctx_ = nullptr;
    ggml_backend_buffer_ptr buffer_ = nullptr;
    std::vector<llama_moe_static_page_table> page_tables_;
    std::vector<llama_moe_static_slot_layer> layers_;
    uint32_t n_expert_ = 0;
};
