#include "llama-moe-store.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr size_t HEADER_ENTRY_COUNT_OFFSET = 32;
constexpr size_t HEADER_FILE_SIZE_OFFSET = 48;
constexpr size_t HEADER_ENTRIES_SHA_OFFSET = 112;
constexpr size_t HEADER_SIZE = 256;
constexpr size_t ENTRY_SIZE = 320;
constexpr size_t ENTRY_STORE_OFFSET = 32;
constexpr size_t ENTRY_ALIGNMENT_OFFSET = 48;

void require(bool condition) {
    if (!condition) {
        std::abort();
    }
}

void require_throws(const std::function<void()> & function) {
    bool threw = false;
    try {
        function();
    } catch (const std::exception &) {
        threw = true;
    }
    require(threw);
}

std::filesystem::path make_temp_dir() {
    const auto stamp = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() /
        ("llama-moe-store-test-" + std::to_string(stamp));
    std::filesystem::create_directories(path);
    return path;
}

void fill_tensor(ggml_tensor * tensor, uint8_t seed) {
    auto * data = static_cast<uint8_t *>(tensor->data);
    for (size_t i = 0; i < ggml_nbytes(tensor); ++i) {
        data[i] = (uint8_t) (seed + 17 * i + i / 7);
    }
}

ggml_tensor * add_tensor(
        ggml_context * tensor_ctx,
        gguf_context * gguf_ctx,
        const std::string & name,
        ggml_type type,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2,
        uint8_t seed) {
    ggml_tensor * tensor = ggml_new_tensor_3d(tensor_ctx, type, ne0, ne1, ne2);
    ggml_set_name(tensor, name.c_str());
    fill_tensor(tensor, seed);
    gguf_add_tensor(gguf_ctx, tensor);
    gguf_set_tensor_data(gguf_ctx, name.c_str(), tensor->data);
    return tensor;
}

struct synthetic_options {
    bool fused = false;
    bool missing_up = false;
    bool inconsistent_experts = false;
    bool unsupported_type = false;
    uint8_t seed = 1;
    uint32_t layers = 2;
};

void write_synthetic_gguf(const std::filesystem::path & path, const synthetic_options & options = {}) {
    ggml_init_params tensor_params = {
        /*.mem_size   =*/ 2 * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context_ptr tensor_ctx(ggml_init(tensor_params));
    require(tensor_ctx != nullptr);
    gguf_context_ptr gguf_ctx(gguf_init_empty());
    require(gguf_ctx != nullptr);

    gguf_set_val_str(gguf_ctx.get(), "general.architecture", "testmoe");
    gguf_set_val_u32(gguf_ctx.get(), "testmoe.block_count", options.layers);
    gguf_set_val_u32(gguf_ctx.get(), "testmoe.expert_count", 3);
    gguf_set_val_u32(gguf_ctx.get(), "testmoe.expert_used_count", 2);

    uint8_t seed = options.seed;
    for (uint32_t layer = 0; layer < options.layers; ++layer) {
        const int64_t experts = options.inconsistent_experts && layer == 1 ? 4 : 3;
        const ggml_type gate_type = options.unsupported_type ? GGML_TYPE_Q4_0 : GGML_TYPE_Q4_K;
        if (options.fused) {
            add_tensor(tensor_ctx.get(), gguf_ctx.get(),
                "blk." + std::to_string(layer) + ".ffn_gate_up_exps.weight",
                gate_type, 256, 4, experts, seed++);
        } else {
            add_tensor(tensor_ctx.get(), gguf_ctx.get(),
                "blk." + std::to_string(layer) + ".ffn_gate_exps.weight",
                gate_type, 256, 2, experts, seed++);
            if (!options.missing_up || layer != 1) {
                add_tensor(tensor_ctx.get(), gguf_ctx.get(),
                    "blk." + std::to_string(layer) + ".ffn_up_exps.weight",
                    GGML_TYPE_Q4_K, 256, 2, experts, seed++);
            }
        }
        add_tensor(tensor_ctx.get(), gguf_ctx.get(),
            "blk." + std::to_string(layer) + ".ffn_down_exps.weight",
            layer == 0 ? GGML_TYPE_Q5_K : GGML_TYPE_Q6_K,
            256, 2, experts, seed++);
    }

    require(gguf_write_to_file(gguf_ctx.get(), path.string().c_str(), false));
}

std::vector<uint8_t> read_file(const std::filesystem::path & path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    require((bool) input);
    const std::streamsize size = input.tellg();
    require(size >= 0);
    input.seekg(0);
    std::vector<uint8_t> data((size_t) size);
    input.read(reinterpret_cast<char *>(data.data()), size);
    require((bool) input);
    return data;
}

void write_file(const std::filesystem::path & path, const std::vector<uint8_t> & data) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    require((bool) output);
    output.write(reinterpret_cast<const char *>(data.data()), data.size());
    require((bool) output);
}

uint64_t read_u64(const std::vector<uint8_t> & data, size_t offset) {
    require(offset + 8 <= data.size());
    uint64_t value = 0;
    for (size_t i = 0; i < 8; ++i) {
        value |= (uint64_t) data[offset + i] << (8 * i);
    }
    return value;
}

void write_u32(std::vector<uint8_t> & data, size_t offset, uint32_t value) {
    require(offset + 4 <= data.size());
    for (size_t i = 0; i < 4; ++i) {
        data[offset + i] = (uint8_t) (value >> (8 * i));
    }
}

void write_u64(std::vector<uint8_t> & data, size_t offset, uint64_t value) {
    require(offset + 8 <= data.size());
    for (size_t i = 0; i < 8; ++i) {
        data[offset + i] = (uint8_t) (value >> (8 * i));
    }
}

void refresh_entry_table_checksum(std::vector<uint8_t> & data) {
    const uint64_t count = read_u64(data, HEADER_ENTRY_COUNT_OFFSET);
    const uint64_t table_size = count * ENTRY_SIZE;
    require(HEADER_SIZE + table_size <= data.size());
    const auto digest = llama_moe_sha256_bytes(data.data() + HEADER_SIZE, (size_t) table_size);
    std::copy(digest.begin(), digest.end(), data.begin() + HEADER_ENTRIES_SHA_OFFSET);
}

void expect_corrupt_store_rejected(
        const std::filesystem::path & original,
        const std::filesystem::path & corrupt,
        const std::function<void(std::vector<uint8_t> &)> & mutate) {
    auto data = read_file(original);
    mutate(data);
    write_file(corrupt, data);
    require_throws([&] { llama_moe_host_ram_store store(corrupt.string()); });
    std::filesystem::remove(corrupt);
}

void test_sha256() {
    const char input[] = "abc";
    require(llama_moe_sha256_hex(llama_moe_sha256_bytes(input, 3)) ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

void test_round_trip_and_lifetime(const std::filesystem::path & dir) {
    const auto model = dir / "separate.gguf";
    const auto store_path = dir / "separate.moev2";
    write_synthetic_gguf(model);

    const auto manifest = llama_moe_repack_gguf({model.string(), store_path.string(), 4096});
    require(manifest.architecture == "testmoe");
    require(manifest.n_layer == 2);
    require(manifest.n_expert == 3);
    require(manifest.n_expert_used == 2);
    require(manifest.entries.size() == 18);
    require(manifest.source_sha256 == llama_moe_sha256_file(model.string()));

    {
        llama_moe_host_ram_store first(store_path.string(), &manifest.source_sha256);
        require(first.manifest().entries.size() == 18);
        require(llama_moe_verify_store_against_gguf(first, model.string(), 0) == 18);
        require(first.get(0, 0, llama_moe_expert_kind::gate).second > 0);
        require(first.get(1, 2, llama_moe_expert_kind::down).second > 0);
        require(first.entry(1, 2, llama_moe_expert_kind::down).expert == 2);
        require_throws([&] { first.get(0, 0, llama_moe_expert_kind::gate_up); });
        require_throws([&] { first.entry(0, 0, llama_moe_expert_kind::gate_up); });

        llama_moe_host_ram_store second(store_path.string(), &manifest.source_sha256);
        require(second.size() == first.size());

        llama_moe_host_ram_store direct(store_path.string(), &manifest.source_sha256, true);
        require(direct.size() == first.size());
    }

    require_throws([&] { llama_moe_repack_gguf({model.string(), store_path.string(), 4096}); });
}

void test_fused_layout(const std::filesystem::path & dir) {
    const auto model = dir / "fused.gguf";
    const auto store_path = dir / "fused.moev2";
    synthetic_options options;
    options.fused = true;
    options.seed = 31;
    write_synthetic_gguf(model, options);

    const auto manifest = llama_moe_repack_gguf({model.string(), store_path.string(), 4096});
    require(manifest.entries.size() == 12);
    llama_moe_host_ram_store store(store_path.string(), &manifest.source_sha256);
    require(llama_moe_verify_store_against_gguf(store, model.string(), 0) == 12);
    require(store.get(0, 1, llama_moe_expert_kind::gate_up).second > 0);
    require_throws([&] { store.get(0, 1, llama_moe_expert_kind::gate); });
}

void test_invalid_gguf_layouts(const std::filesystem::path & dir) {
    const std::array<std::pair<const char *, synthetic_options>, 4> cases = {{
        {"missing", synthetic_options{false, true, false, false, 41, 2}},
        {"experts", synthetic_options{false, false, true, false, 51, 2}},
        {"type", synthetic_options{false, false, false, true, 61, 2}},
        {"zero-layers", synthetic_options{false, false, false, false, 71, 0}},
    }};

    for (const auto & test_case : cases) {
        const auto model = dir / (std::string(test_case.first) + ".gguf");
        const auto store = dir / (std::string(test_case.first) + ".moev2");
        write_synthetic_gguf(model, test_case.second);
        require_throws([&] { llama_moe_repack_gguf({model.string(), store.string(), 4096}); });
        require(!std::filesystem::exists(store));
    }
}

void test_corruption(const std::filesystem::path & dir) {
    const auto model = dir / "corrupt-source.gguf";
    const auto store = dir / "corrupt-source.moev2";
    const auto corrupt = dir / "corrupt.moev2";
    synthetic_options options;
    options.seed = 71;
    write_synthetic_gguf(model, options);
    const auto manifest = llama_moe_repack_gguf({model.string(), store.string(), 4096});

    llama_moe_sha256 wrong_fingerprint = {};
    require_throws([&] { llama_moe_host_ram_store loaded(store.string(), &wrong_fingerprint); });

    expect_corrupt_store_rejected(store, corrupt, [](auto & data) { data[0] ^= 0xff; });
    expect_corrupt_store_rejected(store, corrupt, [](auto & data) { write_u32(data, 8, 2); });
    expect_corrupt_store_rejected(store, corrupt, [](auto & data) { write_u32(data, 12, 0x04030201u); });
    expect_corrupt_store_rejected(store, corrupt, [](auto & data) { write_u32(data, 24, 3000); });
    expect_corrupt_store_rejected(store, corrupt, [](auto & data) { data[208] = 1; });
    expect_corrupt_store_rejected(store, corrupt, [](auto & data) { data[HEADER_SIZE + 10] ^= 1; });
    expect_corrupt_store_rejected(store, corrupt, [](auto & data) {
        write_u32(data, HEADER_SIZE + ENTRY_ALIGNMENT_OFFSET, 2048);
        refresh_entry_table_checksum(data);
    });
    expect_corrupt_store_rejected(store, corrupt, [](auto & data) {
        const uint64_t first_offset = read_u64(data, HEADER_SIZE + ENTRY_STORE_OFFSET);
        write_u64(data, HEADER_SIZE + ENTRY_SIZE + ENTRY_STORE_OFFSET, first_offset);
        refresh_entry_table_checksum(data);
    });
    expect_corrupt_store_rejected(store, corrupt, [](auto & data) {
        const uint64_t file_size = read_u64(data, HEADER_FILE_SIZE_OFFSET);
        write_u64(data, HEADER_SIZE + ENTRY_STORE_OFFSET, file_size);
        refresh_entry_table_checksum(data);
    });
    expect_corrupt_store_rejected(store, corrupt, [](auto & data) {
        const uint64_t payload = read_u64(data, HEADER_SIZE + ENTRY_STORE_OFFSET);
        require(payload < data.size());
        data[(size_t) payload] ^= 1;
    });
    expect_corrupt_store_rejected(store, corrupt, [](auto & data) { data.pop_back(); });

    synthetic_options other_options;
    other_options.seed = 99;
    const auto other_model = dir / "other.gguf";
    write_synthetic_gguf(other_model, other_options);
    llama_moe_host_ram_store loaded(store.string(), &manifest.source_sha256);
    require_throws([&] { llama_moe_verify_store_against_gguf(loaded, other_model.string(), 1); });
}

} // namespace

int main() {
    const auto dir = make_temp_dir();
    try {
        test_sha256();
        test_round_trip_and_lifetime(dir);
        test_fused_layout(dir);
        test_invalid_gguf_layouts(dir);
        test_corruption(dir);
        std::filesystem::remove_all(dir);
        return 0;
    } catch (...) {
        std::filesystem::remove_all(dir);
        throw;
    }
}
