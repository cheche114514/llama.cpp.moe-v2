#include "llama-moe-store.h"

#include <cstdlib>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>

static void print_usage(const char * executable) {
    std::fprintf(stderr,
        "usage: %s --model MODEL.gguf (--output NEW.moev2 | --verify-store STORE.moev2) [options]\n",
        executable);
    std::fprintf(stderr, "  --model MODEL.gguf       read-only source GGUF\n");
    std::fprintf(stderr, "  --output STORE.moev2     new embedded-manifest HostRamStore file\n");
    std::fprintf(stderr, "  --verify-store STORE     validate an existing store without repacking\n");
    std::fprintf(stderr, "  --alignment BYTES        power-of-two slice alignment (default: 4096)\n");
    std::fprintf(stderr, "  --verify-samples N       source round-trip samples (default: 128, 0 = all)\n");
    std::fprintf(stderr, "  --direct-io              use loader-aligned direct I/O for HostRamStore load\n");
}

static uint64_t parse_u64(const char * value, const char * name, bool allow_zero = false) {
    char * end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (end == value || *end != '\0' || (!allow_zero && parsed == 0)) {
        throw std::invalid_argument(std::string("invalid ") + name);
    }
    return parsed;
}

int main(int argc, char ** argv) {
    try {
        std::string model;
        std::string output;
        std::string verify_store;
        uint32_t alignment = 4096;
        size_t verify_samples = 128;
        bool direct_io = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                print_usage(argv[0]);
                return 0;
            }
            if (arg == "--direct-io") {
                direct_io = true;
                continue;
            }
            if (arg == "--model" || arg == "--output" || arg == "--verify-store" ||
                    arg == "--alignment" || arg == "--verify-samples") {
                if (++i >= argc) {
                    std::fprintf(stderr, "missing value for %s\n", arg.c_str());
                    return 2;
                }
                if (arg == "--model") {
                    model = argv[i];
                } else if (arg == "--output") {
                    output = argv[i];
                } else if (arg == "--verify-store") {
                    verify_store = argv[i];
                } else if (arg == "--alignment") {
                    const uint64_t value = parse_u64(argv[i], "alignment");
                    if (value > UINT32_MAX) {
                        throw std::invalid_argument("alignment is too large");
                    }
                    alignment = (uint32_t) value;
                } else {
                    const uint64_t value = parse_u64(argv[i], "verify-samples", true);
                    if (value > SIZE_MAX) {
                        throw std::invalid_argument("verify-samples is too large");
                    }
                    verify_samples = (size_t) value;
                }
                continue;
            }
            std::fprintf(stderr, "unknown option: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }

        if (model.empty() || (output.empty() == verify_store.empty())) {
            print_usage(argv[0]);
            return 2;
        }

        llama_moe_store_manifest manifest;
        const std::string store_path = verify_store.empty() ? output : verify_store;
        if (verify_store.empty()) {
            manifest = llama_moe_repack_gguf({model, output, alignment});
        } else {
            manifest.source_sha256 = llama_moe_sha256_file(model);
        }

        llama_moe_host_ram_store store(store_path, &manifest.source_sha256, direct_io);
        manifest = store.manifest();
        const size_t checked = llama_moe_verify_store_against_gguf(store, model, verify_samples);

        std::printf("mode=%s\n", verify_store.empty() ? "repack" : "verify");
        std::printf("store=%s\n", store_path.c_str());
        std::printf("architecture=%s layers=%u experts=%u top_k=%u entries=%zu\n",
            manifest.architecture.c_str(), manifest.n_layer, manifest.n_expert,
            manifest.n_expert_used, manifest.entries.size());
        std::printf("alignment=%u data_offset=%llu file_size=%llu host_bytes=%zu\n",
            manifest.alignment, (unsigned long long) manifest.data_offset,
            (unsigned long long) manifest.file_size, store.size());
        std::printf("source_sha256=%s\n", llama_moe_sha256_hex(manifest.source_sha256).c_str());
        std::printf("entries_sha256=%s\n", llama_moe_sha256_hex(manifest.entries_sha256).c_str());

        std::map<ggml_type, size_t> type_counts;
        std::map<llama_moe_expert_kind, size_t> kind_counts;
        for (const auto & entry : manifest.entries) {
            type_counts[entry.type]++;
            kind_counts[entry.kind]++;
        }
        std::printf("entry_types=");
        for (const auto & item : type_counts) {
            std::printf("%s%s:%zu", item == *type_counts.begin() ? "" : ",",
                ggml_type_name(item.first), item.second);
        }
        std::printf("\nentry_kinds=");
        for (const auto & item : kind_counts) {
            std::printf("%s%s:%zu", item == *kind_counts.begin() ? "" : ",",
                llama_moe_expert_kind_name(item.first), item.second);
        }
        std::printf("\n");
        std::printf("source_round_trip_samples=%zu\n", checked);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "llama-moe-repack: %s\n", error.what());
        return 1;
    }
}
