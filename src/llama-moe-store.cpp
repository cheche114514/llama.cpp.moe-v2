#include "llama-moe-store.h"

#include "gguf.h"
#include "llama-mmap.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace {

constexpr std::array<uint8_t, 8> STORE_MAGIC = {'L', 'L', 'M', 'O', 'E', 'V', '2', 0};
constexpr uint32_t STORE_VERSION = 1;
constexpr uint32_t STORE_ENDIAN = 0x01020304u;
constexpr uint32_t STORE_HEADER_SIZE = 256;
constexpr uint32_t STORE_ENTRY_SIZE = 320;
constexpr uint32_t STORE_NAME_SIZE = 128;
constexpr uint32_t STORE_ARCH_SIZE = 64;
constexpr uint32_t STORE_MIN_ALIGNMENT = 32;
constexpr uint32_t STORE_MAX_ALIGNMENT = 1024 * 1024;
constexpr size_t FILE_CHUNK_SIZE = 64u * 1024u * 1024u;

constexpr std::array<uint32_t, 64> SHA256_K = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

uint32_t rotr(uint32_t value, uint32_t count) {
    return (value >> count) | (value << (32 - count));
}

class sha256_context {
public:
    sha256_context() : state_({
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    }) {}

    void update(const void * data, size_t size) {
        const auto * bytes = static_cast<const uint8_t *>(data);
        total_size_ += size;

        while (size > 0) {
            const size_t take = std::min(size, buffer_.size() - buffer_size_);
            std::memcpy(buffer_.data() + buffer_size_, bytes, take);
            buffer_size_ += take;
            bytes += take;
            size -= take;

            if (buffer_size_ == buffer_.size()) {
                transform(buffer_.data());
                buffer_size_ = 0;
            }
        }
    }

    llama_moe_sha256 finish() {
        const uint64_t bit_size = total_size_ * 8;
        buffer_[buffer_size_++] = 0x80;

        if (buffer_size_ > 56) {
            std::fill(buffer_.begin() + buffer_size_, buffer_.end(), 0);
            transform(buffer_.data());
            buffer_size_ = 0;
        }

        std::fill(buffer_.begin() + buffer_size_, buffer_.begin() + 56, 0);
        for (size_t i = 0; i < 8; ++i) {
            buffer_[63 - i] = (uint8_t) (bit_size >> (8 * i));
        }
        transform(buffer_.data());

        llama_moe_sha256 digest = {};
        for (size_t i = 0; i < state_.size(); ++i) {
            digest[4 * i + 0] = (uint8_t) (state_[i] >> 24);
            digest[4 * i + 1] = (uint8_t) (state_[i] >> 16);
            digest[4 * i + 2] = (uint8_t) (state_[i] >> 8);
            digest[4 * i + 3] = (uint8_t) state_[i];
        }
        return digest;
    }

private:
    void transform(const uint8_t * block) {
        std::array<uint32_t, 64> words = {};
        for (size_t i = 0; i < 16; ++i) {
            words[i] = ((uint32_t) block[4 * i + 0] << 24) |
                       ((uint32_t) block[4 * i + 1] << 16) |
                       ((uint32_t) block[4 * i + 2] << 8) |
                       ((uint32_t) block[4 * i + 3]);
        }
        for (size_t i = 16; i < words.size(); ++i) {
            const uint32_t s0 = rotr(words[i - 15], 7) ^ rotr(words[i - 15], 18) ^ (words[i - 15] >> 3);
            const uint32_t s1 = rotr(words[i - 2], 17) ^ rotr(words[i - 2], 19) ^ (words[i - 2] >> 10);
            words[i] = words[i - 16] + s0 + words[i - 7] + s1;
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];

        for (size_t i = 0; i < words.size(); ++i) {
            const uint32_t sum1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t choice = (e & f) ^ (~e & g);
            const uint32_t temp1 = h + sum1 + choice + SHA256_K[i] + words[i];
            const uint32_t sum0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = sum0 + majority;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<uint32_t, 8> state_;
    std::array<uint8_t, 64> buffer_ = {};
    size_t buffer_size_ = 0;
    uint64_t total_size_ = 0;
};

bool is_power_of_two(uint64_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

uint64_t checked_add(uint64_t a, uint64_t b, const char * what) {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        throw std::runtime_error(std::string("MoE store overflow: ") + what);
    }
    return a + b;
}

uint64_t checked_mul(uint64_t a, uint64_t b, const char * what) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        throw std::runtime_error(std::string("MoE store overflow: ") + what);
    }
    return a * b;
}

uint64_t align_up(uint64_t value, uint64_t alignment) {
    return checked_add(value, alignment - 1, "alignment") & ~(alignment - 1);
}

void append_u32(std::vector<uint8_t> & out, uint32_t value) {
    for (size_t i = 0; i < 4; ++i) {
        out.push_back((uint8_t) (value >> (8 * i)));
    }
}

void append_u64(std::vector<uint8_t> & out, uint64_t value) {
    for (size_t i = 0; i < 8; ++i) {
        out.push_back((uint8_t) (value >> (8 * i)));
    }
}

class byte_reader {
public:
    byte_reader(const uint8_t * data, size_t size) : data_(data), size_(size) {}

    uint32_t read_u32() {
        require(4);
        uint32_t value = 0;
        for (size_t i = 0; i < 4; ++i) {
            value |= (uint32_t) data_[offset_ + i] << (8 * i);
        }
        offset_ += 4;
        return value;
    }

    uint64_t read_u64() {
        require(8);
        uint64_t value = 0;
        for (size_t i = 0; i < 8; ++i) {
            value |= (uint64_t) data_[offset_ + i] << (8 * i);
        }
        offset_ += 8;
        return value;
    }

    void read_bytes(void * dst, size_t size) {
        require(size);
        std::memcpy(dst, data_ + offset_, size);
        offset_ += size;
    }

    void require_zero(size_t size, const char * what) {
        require(size);
        if (std::any_of(data_ + offset_, data_ + offset_ + size, [](uint8_t value) { return value != 0; })) {
            throw std::runtime_error(std::string("MoE store reserved bytes are nonzero: ") + what);
        }
        offset_ += size;
    }

    size_t offset() const {
        return offset_;
    }

private:
    void require(size_t size) const {
        if (size > size_ - offset_) {
            throw std::runtime_error("truncated MoE store metadata");
        }
    }

    const uint8_t * data_;
    size_t size_;
    size_t offset_ = 0;
};

bool supported_expert_type(ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
}

struct parsed_tensor_name {
    uint32_t layer;
    llama_moe_expert_kind kind;
};

bool parse_tensor_name(const std::string & name, parsed_tensor_name & parsed) {
    constexpr const char * prefix = "blk.";
    if (name.compare(0, std::strlen(prefix), prefix) != 0) {
        return false;
    }

    size_t pos = std::strlen(prefix);
    const size_t first_digit = pos;
    uint64_t layer = 0;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
        layer = checked_add(checked_mul(layer, 10, "layer index"), (uint64_t) (name[pos] - '0'), "layer index");
        ++pos;
    }
    if (pos == first_digit || layer > std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    const std::string suffix = name.substr(pos);
    llama_moe_expert_kind kind;
    if (suffix == ".ffn_gate_exps.weight") {
        kind = llama_moe_expert_kind::gate;
    } else if (suffix == ".ffn_up_exps.weight") {
        kind = llama_moe_expert_kind::up;
    } else if (suffix == ".ffn_down_exps.weight") {
        kind = llama_moe_expert_kind::down;
    } else if (suffix == ".ffn_gate_up_exps.weight") {
        kind = llama_moe_expert_kind::gate_up;
    } else {
        return false;
    }

    parsed = {(uint32_t) layer, kind};
    return true;
}

std::vector<uint8_t> serialize_entry(const llama_moe_store_entry & entry) {
    if (entry.tensor_name.empty() || entry.tensor_name.size() >= STORE_NAME_SIZE) {
        throw std::runtime_error("MoE store tensor name is empty or too long");
    }

    std::vector<uint8_t> out;
    out.reserve(STORE_ENTRY_SIZE);
    append_u32(out, entry.layer);
    append_u32(out, entry.expert);
    append_u32(out, (uint32_t) entry.kind);
    append_u32(out, (uint32_t) entry.type);
    append_u64(out, entry.source_tensor_index);
    append_u64(out, entry.source_offset);
    append_u64(out, entry.store_offset);
    append_u64(out, entry.length);
    append_u32(out, entry.alignment);
    append_u32(out, entry.n_dims);
    for (uint64_t value : entry.ne) {
        append_u64(out, value);
    }
    for (uint64_t value : entry.nb) {
        append_u64(out, value);
    }
    out.insert(out.end(), entry.checksum.begin(), entry.checksum.end());
    append_u32(out, (uint32_t) entry.tensor_name.size());
    out.insert(out.end(), entry.tensor_name.begin(), entry.tensor_name.end());
    out.resize(out.size() + STORE_NAME_SIZE - entry.tensor_name.size(), 0);
    out.resize(STORE_ENTRY_SIZE, 0);
    if (out.size() != STORE_ENTRY_SIZE) {
        throw std::runtime_error("internal MoE store entry size mismatch");
    }
    return out;
}

llama_moe_store_entry parse_entry(const uint8_t * data, size_t size) {
    if (size != STORE_ENTRY_SIZE) {
        throw std::runtime_error("invalid MoE store entry size");
    }

    byte_reader reader(data, size);
    llama_moe_store_entry entry;
    entry.layer = reader.read_u32();
    entry.expert = reader.read_u32();
    entry.kind = (llama_moe_expert_kind) reader.read_u32();
    entry.type = (ggml_type) reader.read_u32();
    entry.source_tensor_index = reader.read_u64();
    entry.source_offset = reader.read_u64();
    entry.store_offset = reader.read_u64();
    entry.length = reader.read_u64();
    entry.alignment = reader.read_u32();
    entry.n_dims = reader.read_u32();
    for (uint64_t & value : entry.ne) {
        value = reader.read_u64();
    }
    for (uint64_t & value : entry.nb) {
        value = reader.read_u64();
    }
    reader.read_bytes(entry.checksum.data(), entry.checksum.size());
    const uint32_t name_size = reader.read_u32();
    if (name_size == 0 || name_size >= STORE_NAME_SIZE) {
        throw std::runtime_error("invalid MoE store tensor name size");
    }
    std::array<char, STORE_NAME_SIZE> name = {};
    reader.read_bytes(name.data(), name.size());
    if (std::any_of(name.begin() + name_size, name.end(), [](char value) { return value != 0; })) {
        throw std::runtime_error("MoE store tensor name padding is nonzero");
    }
    entry.tensor_name.assign(name.data(), name_size);
    reader.require_zero(STORE_ENTRY_SIZE - reader.offset(), "entry");
    return entry;
}

std::vector<uint8_t> serialize_entries(const std::vector<llama_moe_store_entry> & entries) {
    const uint64_t size = checked_mul(entries.size(), STORE_ENTRY_SIZE, "entry table size");
    if (size > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("MoE store entry table exceeds address space");
    }
    std::vector<uint8_t> out;
    out.reserve((size_t) size);
    for (const auto & entry : entries) {
        const auto bytes = serialize_entry(entry);
        out.insert(out.end(), bytes.begin(), bytes.end());
    }
    return out;
}

std::vector<uint8_t> serialize_header(const llama_moe_store_manifest & manifest) {
    if (manifest.architecture.empty() || manifest.architecture.size() >= STORE_ARCH_SIZE) {
        throw std::runtime_error("MoE store architecture is empty or too long");
    }

    std::vector<uint8_t> out;
    out.reserve(STORE_HEADER_SIZE);
    out.insert(out.end(), STORE_MAGIC.begin(), STORE_MAGIC.end());
    append_u32(out, STORE_VERSION);
    append_u32(out, STORE_ENDIAN);
    append_u32(out, STORE_HEADER_SIZE);
    append_u32(out, STORE_ENTRY_SIZE);
    append_u32(out, manifest.alignment);
    append_u32(out, 0);
    append_u64(out, manifest.entries.size());
    append_u64(out, manifest.data_offset);
    append_u64(out, manifest.file_size);
    append_u64(out, manifest.source_file_size);
    append_u32(out, manifest.n_layer);
    append_u32(out, manifest.n_expert);
    append_u32(out, manifest.n_expert_used);
    append_u32(out, (uint32_t) manifest.architecture.size());
    out.insert(out.end(), manifest.source_sha256.begin(), manifest.source_sha256.end());
    out.insert(out.end(), manifest.entries_sha256.begin(), manifest.entries_sha256.end());
    out.insert(out.end(), manifest.architecture.begin(), manifest.architecture.end());
    out.resize(out.size() + STORE_ARCH_SIZE - manifest.architecture.size(), 0);
    out.resize(STORE_HEADER_SIZE, 0);
    if (out.size() != STORE_HEADER_SIZE) {
        throw std::runtime_error("internal MoE store header size mismatch");
    }
    return out;
}

llama_moe_store_manifest parse_manifest(const std::vector<uint8_t> & data) {
    if (data.size() < STORE_HEADER_SIZE) {
        throw std::runtime_error("truncated MoE store header");
    }

    byte_reader reader(data.data(), STORE_HEADER_SIZE);
    std::array<uint8_t, STORE_MAGIC.size()> magic = {};
    reader.read_bytes(magic.data(), magic.size());
    if (magic != STORE_MAGIC) {
        throw std::runtime_error("invalid MoE store magic");
    }

    llama_moe_store_manifest manifest;
    manifest.version = reader.read_u32();
    const uint32_t endian = reader.read_u32();
    const uint32_t header_size = reader.read_u32();
    const uint32_t entry_size = reader.read_u32();
    manifest.alignment = reader.read_u32();
    const uint32_t flags = reader.read_u32();
    const uint64_t entry_count = reader.read_u64();
    manifest.data_offset = reader.read_u64();
    manifest.file_size = reader.read_u64();
    manifest.source_file_size = reader.read_u64();
    manifest.n_layer = reader.read_u32();
    manifest.n_expert = reader.read_u32();
    manifest.n_expert_used = reader.read_u32();
    const uint32_t architecture_size = reader.read_u32();
    reader.read_bytes(manifest.source_sha256.data(), manifest.source_sha256.size());
    reader.read_bytes(manifest.entries_sha256.data(), manifest.entries_sha256.size());

    std::array<char, STORE_ARCH_SIZE> architecture = {};
    reader.read_bytes(architecture.data(), architecture.size());
    if (architecture_size == 0 || architecture_size >= STORE_ARCH_SIZE) {
        throw std::runtime_error("invalid MoE store architecture size");
    }
    if (std::any_of(architecture.begin() + architecture_size, architecture.end(), [](char value) { return value != 0; })) {
        throw std::runtime_error("MoE store architecture padding is nonzero");
    }
    manifest.architecture.assign(architecture.data(), architecture_size);
    reader.require_zero(STORE_HEADER_SIZE - reader.offset(), "header");

    if (manifest.version != STORE_VERSION) {
        throw std::runtime_error("unsupported MoE store version");
    }
    if (endian != STORE_ENDIAN) {
        throw std::runtime_error("invalid MoE store endian marker");
    }
    if (header_size != STORE_HEADER_SIZE || entry_size != STORE_ENTRY_SIZE || flags != 0) {
        throw std::runtime_error("invalid MoE store schema sizes or flags");
    }
    if (!is_power_of_two(manifest.alignment) || manifest.alignment < STORE_MIN_ALIGNMENT ||
            manifest.alignment > STORE_MAX_ALIGNMENT) {
        throw std::runtime_error("invalid MoE store alignment");
    }
    if (entry_count == 0 || manifest.n_layer == 0 || manifest.n_expert == 0 ||
            manifest.n_expert_used == 0 || manifest.n_expert_used > manifest.n_expert) {
        throw std::runtime_error("invalid MoE store dimensions");
    }
    if (manifest.file_size != data.size() || manifest.source_file_size == 0) {
        throw std::runtime_error("MoE store file size mismatch");
    }

    const uint64_t table_size = checked_mul(entry_count, STORE_ENTRY_SIZE, "entry table size");
    const uint64_t table_end = checked_add(STORE_HEADER_SIZE, table_size, "entry table end");
    if (table_end > data.size() || manifest.data_offset < table_end ||
            manifest.data_offset % manifest.alignment != 0 || manifest.data_offset >= data.size()) {
        throw std::runtime_error("invalid MoE store data offset");
    }

    const auto actual_entries_sha = llama_moe_sha256_bytes(data.data() + STORE_HEADER_SIZE, (size_t) table_size);
    if (actual_entries_sha != manifest.entries_sha256) {
        throw std::runtime_error("MoE store manifest checksum mismatch");
    }

    manifest.entries.reserve((size_t) entry_count);
    for (uint64_t i = 0; i < entry_count; ++i) {
        manifest.entries.push_back(parse_entry(
            data.data() + STORE_HEADER_SIZE + i * STORE_ENTRY_SIZE,
            STORE_ENTRY_SIZE));
    }
    return manifest;
}

uint32_t kind_bit(llama_moe_expert_kind kind) {
    const uint32_t value = (uint32_t) kind;
    if (value > (uint32_t) llama_moe_expert_kind::gate_up) {
        throw std::runtime_error("invalid MoE expert kind");
    }
    return 1u << value;
}

uint64_t entry_key(uint32_t layer, uint32_t expert, llama_moe_expert_kind kind) {
    return ((uint64_t) layer << 32) | ((uint64_t) expert << 8) | (uint32_t) kind;
}

void validate_manifest_and_payload(const llama_moe_store_manifest & manifest, const std::vector<uint8_t> & data) {
    std::unordered_set<uint64_t> keys;
    keys.reserve(manifest.entries.size());
    std::vector<std::pair<uint64_t, uint64_t>> store_ranges;
    std::vector<std::pair<uint64_t, uint64_t>> source_ranges;
    store_ranges.reserve(manifest.entries.size());
    source_ranges.reserve(manifest.entries.size());

    std::vector<std::vector<uint32_t>> masks(
        manifest.n_layer, std::vector<uint32_t>(manifest.n_expert, 0));

    for (const auto & entry : manifest.entries) {
        if (entry.layer >= manifest.n_layer || entry.expert >= manifest.n_expert) {
            throw std::runtime_error("MoE store entry index is out of range");
        }
        if (!supported_expert_type(entry.type)) {
            throw std::runtime_error("unsupported MoE store expert type");
        }
        if (entry.alignment != manifest.alignment || entry.store_offset % entry.alignment != 0) {
            throw std::runtime_error("misaligned MoE store entry");
        }
        if (entry.n_dims != 3 || entry.ne[0] == 0 || entry.ne[1] == 0 ||
                entry.ne[2] != manifest.n_expert || entry.ne[3] != 1) {
            throw std::runtime_error("invalid MoE store tensor shape");
        }

        const uint64_t block_size = (uint64_t) ggml_blck_size(entry.type);
        if (entry.ne[0] % block_size != 0) {
            throw std::runtime_error("MoE store tensor row violates quantization block size");
        }
        const uint64_t nb0 = ggml_type_size(entry.type);
        const uint64_t nb1 = ggml_row_size(entry.type, (int64_t) entry.ne[0]);
        const uint64_t nb2 = checked_mul(nb1, entry.ne[1], "expert slice bytes");
        const uint64_t nb3 = checked_mul(nb2, entry.ne[2], "expert tensor bytes");
        const std::array<uint64_t, GGML_MAX_DIMS> expected_nb = {nb0, nb1, nb2, nb3};
        if (entry.nb != expected_nb || entry.length != nb2) {
            throw std::runtime_error("invalid MoE store tensor stride or slice length");
        }

        const uint64_t store_end = checked_add(entry.store_offset, entry.length, "store range");
        const uint64_t source_end = checked_add(entry.source_offset, entry.length, "source range");
        if (entry.store_offset < manifest.data_offset || store_end > manifest.file_size ||
                source_end > manifest.source_file_size) {
            throw std::runtime_error("MoE store entry range is out of bounds");
        }

        parsed_tensor_name parsed = {};
        if (!parse_tensor_name(entry.tensor_name, parsed) || parsed.layer != entry.layer || parsed.kind != entry.kind) {
            throw std::runtime_error("MoE store tensor identity mismatch");
        }

        const uint64_t key = entry_key(entry.layer, entry.expert, entry.kind);
        if (!keys.insert(key).second) {
            throw std::runtime_error("duplicate MoE store entry");
        }
        masks[entry.layer][entry.expert] |= kind_bit(entry.kind);
        store_ranges.emplace_back(entry.store_offset, store_end);
        source_ranges.emplace_back(entry.source_offset, source_end);

        const auto actual_checksum = llama_moe_sha256_bytes(data.data() + entry.store_offset, (size_t) entry.length);
        if (actual_checksum != entry.checksum) {
            throw std::runtime_error("MoE store expert slice checksum mismatch");
        }
    }

    auto check_no_overlap = [](std::vector<std::pair<uint64_t, uint64_t>> & ranges, const char * what) {
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i) {
            if (ranges[i].first < ranges[i - 1].second) {
                throw std::runtime_error(std::string("overlapping MoE store ") + what + " ranges");
            }
        }
    };
    check_no_overlap(store_ranges, "payload");
    check_no_overlap(source_ranges, "source");

    constexpr uint32_t separate_mask =
        (1u << (uint32_t) llama_moe_expert_kind::gate) |
        (1u << (uint32_t) llama_moe_expert_kind::up) |
        (1u << (uint32_t) llama_moe_expert_kind::down);
    constexpr uint32_t fused_mask =
        (1u << (uint32_t) llama_moe_expert_kind::gate_up) |
        (1u << (uint32_t) llama_moe_expert_kind::down);

    for (uint32_t layer = 0; layer < manifest.n_layer; ++layer) {
        const uint32_t layer_mask = masks[layer][0];
        if (layer_mask != separate_mask && layer_mask != fused_mask) {
            throw std::runtime_error("incomplete or mixed MoE store layer layout");
        }
        for (uint32_t expert = 0; expert < manifest.n_expert; ++expert) {
            if (masks[layer][expert] != layer_mask) {
                throw std::runtime_error("incomplete MoE store expert group");
            }
        }
    }
}

void read_file_chunks(llama_file & file, std::vector<uint8_t> & data) {
    size_t offset = 0;
    while (offset < data.size()) {
        const size_t size = std::min(FILE_CHUNK_SIZE, data.size() - offset);
        file.seek(offset, SEEK_SET);
        file.read_raw(data.data() + offset, size);
        offset += size;
    }
}

bool path_exists(const std::string & path) {
    std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "rb"), &std::fclose);
    return file != nullptr;
}

uint32_t require_u32(const gguf_context * ctx, const std::string & key) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_UINT32) {
        throw std::runtime_error("missing or invalid GGUF uint32 key: " + key);
    }
    return gguf_get_val_u32(ctx, id);
}

std::string require_string(const gguf_context * ctx, const std::string & key) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) {
        throw std::runtime_error("missing or invalid GGUF string key: " + key);
    }
    return gguf_get_val_str(ctx, id);
}

struct source_tensor {
    uint32_t layer;
    llama_moe_expert_kind kind;
    ggml_type type;
    uint64_t index;
    uint64_t offset;
    uint64_t size;
    uint32_t n_dims;
    std::array<uint64_t, GGML_MAX_DIMS> ne;
    std::array<uint64_t, GGML_MAX_DIMS> nb;
    std::string name;
};

std::vector<source_tensor> discover_source_tensors(
        const gguf_context * ctx,
        uint64_t source_file_size,
        llama_moe_store_manifest & manifest) {
    manifest.architecture = require_string(ctx, "general.architecture");
    if (manifest.architecture.size() >= STORE_ARCH_SIZE) {
        throw std::runtime_error("GGUF architecture name is too long for MoE store");
    }
    manifest.n_layer = require_u32(ctx, manifest.architecture + ".block_count");
    manifest.n_expert = require_u32(ctx, manifest.architecture + ".expert_count");
    manifest.n_expert_used = require_u32(ctx, manifest.architecture + ".expert_used_count");
    if (manifest.n_layer == 0 || manifest.n_expert == 0 || manifest.n_expert_used == 0 ||
            manifest.n_expert_used > manifest.n_expert) {
        throw std::runtime_error("invalid GGUF MoE dimensions");
    }

    const uint64_t data_offset = gguf_get_data_offset(ctx);
    std::vector<source_tensor> tensors;
    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    for (int64_t index = 0; index < n_tensors; ++index) {
        const std::string name = gguf_get_tensor_name(ctx, index);
        parsed_tensor_name parsed = {};
        if (!parse_tensor_name(name, parsed)) {
            continue;
        }
        if (parsed.layer >= manifest.n_layer) {
            throw std::runtime_error("expert tensor layer exceeds GGUF block count: " + name);
        }

        const ggml_type type = gguf_get_tensor_type(ctx, index);
        if (!supported_expert_type(type)) {
            throw std::runtime_error("unsupported target expert type in tensor: " + name);
        }
        const int64_t * tensor_ne = gguf_get_tensor_ne(ctx, index);
        std::array<uint64_t, GGML_MAX_DIMS> ne = {};
        for (size_t dim = 0; dim < GGML_MAX_DIMS; ++dim) {
            if (tensor_ne[dim] <= 0) {
                throw std::runtime_error("invalid expert tensor dimension: " + name);
            }
            ne[dim] = (uint64_t) tensor_ne[dim];
        }
        if (ne[2] != manifest.n_expert || ne[3] != 1) {
            throw std::runtime_error("expert tensor count or rank mismatch: " + name);
        }

        const uint64_t block_size = (uint64_t) ggml_blck_size(type);
        if (ne[0] % block_size != 0) {
            throw std::runtime_error("expert tensor row violates quantization block size: " + name);
        }
        const uint64_t nb0 = ggml_type_size(type);
        const uint64_t nb1 = ggml_row_size(type, (int64_t) ne[0]);
        const uint64_t nb2 = checked_mul(nb1, ne[1], "source expert slice bytes");
        const uint64_t nb3 = checked_mul(nb2, ne[2], "source expert tensor bytes");
        const std::array<uint64_t, GGML_MAX_DIMS> nb = {nb0, nb1, nb2, nb3};
        const uint64_t tensor_size = gguf_get_tensor_size(ctx, index);
        if (tensor_size != nb3) {
            throw std::runtime_error("expert tensor is not contiguous: " + name);
        }

        const uint64_t offset = checked_add(data_offset, gguf_get_tensor_offset(ctx, index), "source tensor offset");
        if (checked_add(offset, tensor_size, "source tensor range") > source_file_size) {
            throw std::runtime_error("expert tensor exceeds source GGUF: " + name);
        }
        tensors.push_back({
            parsed.layer,
            parsed.kind,
            type,
            (uint64_t) index,
            offset,
            tensor_size,
            3,
            ne,
            nb,
            name,
        });
    }

    if (tensors.empty()) {
        throw std::runtime_error("GGUF contains no supported routed expert tensors");
    }

    std::vector<uint32_t> layer_masks(manifest.n_layer, 0);
    std::set<std::pair<uint32_t, llama_moe_expert_kind>> tensor_keys;
    for (const auto & tensor : tensors) {
        if (!tensor_keys.insert({tensor.layer, tensor.kind}).second) {
            throw std::runtime_error("duplicate routed expert tensor: " + tensor.name);
        }
        layer_masks[tensor.layer] |= kind_bit(tensor.kind);
    }

    constexpr uint32_t separate_mask =
        (1u << (uint32_t) llama_moe_expert_kind::gate) |
        (1u << (uint32_t) llama_moe_expert_kind::up) |
        (1u << (uint32_t) llama_moe_expert_kind::down);
    constexpr uint32_t fused_mask =
        (1u << (uint32_t) llama_moe_expert_kind::gate_up) |
        (1u << (uint32_t) llama_moe_expert_kind::down);
    for (uint32_t layer = 0; layer < manifest.n_layer; ++layer) {
        if (layer_masks[layer] != separate_mask && layer_masks[layer] != fused_mask) {
            throw std::runtime_error("GGUF has incomplete or mixed routed expert layout at layer " + std::to_string(layer));
        }
    }

    std::sort(tensors.begin(), tensors.end(), [](const source_tensor & a, const source_tensor & b) {
        return std::tie(a.layer, a.kind) < std::tie(b.layer, b.kind);
    });
    return tensors;
}

void write_zeros(llama_file & file, uint64_t size) {
    std::array<uint8_t, 64 * 1024> zeros = {};
    while (size > 0) {
        const size_t chunk = (size_t) std::min<uint64_t>(size, zeros.size());
        file.write_raw(zeros.data(), chunk);
        size -= chunk;
    }
}

struct temporary_file_guard {
    explicit temporary_file_guard(std::string path) : path(std::move(path)) {
        std::remove(this->path.c_str());
    }

    ~temporary_file_guard() {
        if (!keep) {
            std::remove(path.c_str());
        }
    }

    std::string path;
    bool keep = false;
};

} // namespace

llama_moe_sha256 llama_moe_sha256_bytes(const void * data, size_t size) {
    sha256_context context;
    context.update(data, size);
    return context.finish();
}

llama_moe_sha256 llama_moe_sha256_file(const std::string & path) {
    llama_file file(path.c_str(), "rb");
    std::vector<uint8_t> buffer(std::min(FILE_CHUNK_SIZE, file.size()));
    sha256_context context;
    size_t offset = 0;
    while (offset < file.size()) {
        const size_t size = std::min(buffer.size(), file.size() - offset);
        file.seek(offset, SEEK_SET);
        file.read_raw(buffer.data(), size);
        context.update(buffer.data(), size);
        offset += size;
    }
    return context.finish();
}

std::string llama_moe_sha256_hex(const llama_moe_sha256 & digest) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string result;
    result.resize(2 * digest.size());
    for (size_t i = 0; i < digest.size(); ++i) {
        result[2 * i] = hex[digest[i] >> 4];
        result[2 * i + 1] = hex[digest[i] & 0x0f];
    }
    return result;
}

const char * llama_moe_expert_kind_name(llama_moe_expert_kind kind) {
    switch (kind) {
        case llama_moe_expert_kind::gate:    return "gate";
        case llama_moe_expert_kind::up:      return "up";
        case llama_moe_expert_kind::down:    return "down";
        case llama_moe_expert_kind::gate_up: return "gate_up";
    }
    return "unknown";
}

llama_moe_host_ram_store::llama_moe_host_ram_store(
        const std::string & path,
        const llama_moe_sha256 * expected_model_sha256,
        bool use_direct_io) {
    llama_file file(path.c_str(), "rb", use_direct_io);
    if (file.size() > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("MoE store exceeds host address space");
    }
    data_.resize(file.size());
    read_file_chunks(file, data_);

    manifest_ = parse_manifest(data_);
    if (expected_model_sha256 != nullptr && manifest_.source_sha256 != *expected_model_sha256) {
        throw std::runtime_error("MoE store source model fingerprint mismatch");
    }
    validate_manifest_and_payload(manifest_, data_);

    entry_index_.reserve(manifest_.entries.size());
    for (size_t i = 0; i < manifest_.entries.size(); ++i) {
        const auto & entry = manifest_.entries[i];
        entry_index_.emplace(make_key(entry.layer, entry.expert, entry.kind), i);
    }
}

const llama_moe_store_manifest & llama_moe_host_ram_store::manifest() const {
    return manifest_;
}

std::pair<const uint8_t *, size_t> llama_moe_host_ram_store::get(
        uint32_t layer,
        uint32_t expert,
        llama_moe_expert_kind kind) const {
    const auto it = entry_index_.find(make_key(layer, expert, kind));
    if (it == entry_index_.end()) {
        throw std::out_of_range("MoE expert slice is absent from HostRamStore");
    }
    const auto & entry = manifest_.entries[it->second];
    return {data_.data() + entry.store_offset, (size_t) entry.length};
}

const llama_moe_store_entry & llama_moe_host_ram_store::entry(
        uint32_t layer,
        uint32_t expert,
        llama_moe_expert_kind kind) const {
    const auto it = entry_index_.find(make_key(layer, expert, kind));
    if (it == entry_index_.end()) {
        throw std::out_of_range("MoE expert slice is absent from HostRamStore");
    }
    return manifest_.entries[it->second];
}

size_t llama_moe_host_ram_store::size() const {
    return data_.size();
}

uint64_t llama_moe_host_ram_store::make_key(
        uint32_t layer,
        uint32_t expert,
        llama_moe_expert_kind kind) {
    return entry_key(layer, expert, kind);
}

llama_moe_store_manifest llama_moe_repack_gguf(const llama_moe_repack_params & params) {
    if (params.model_path.empty() || params.store_path.empty() || params.model_path == params.store_path) {
        throw std::invalid_argument("repack requires distinct non-empty model and store paths");
    }
    if (!is_power_of_two(params.alignment) || params.alignment < STORE_MIN_ALIGNMENT ||
            params.alignment > STORE_MAX_ALIGNMENT) {
        throw std::invalid_argument("repack alignment must be a power of two between 32 and 1048576");
    }
    if (path_exists(params.store_path)) {
        throw std::runtime_error("refusing to overwrite existing MoE store: " + params.store_path);
    }

    gguf_init_params gguf_params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
        gguf_init_from_file(params.model_path.c_str(), gguf_params), &gguf_free);
    if (!gguf) {
        throw std::runtime_error("failed to parse source GGUF: " + params.model_path);
    }

    llama_file source(params.model_path.c_str(), "rb");
    llama_moe_store_manifest manifest;
    manifest.version = STORE_VERSION;
    manifest.alignment = params.alignment;
    manifest.source_file_size = source.size();
    const auto tensors = discover_source_tensors(gguf.get(), source.size(), manifest);
    manifest.source_sha256 = llama_moe_sha256_file(params.model_path);

    for (const auto & tensor : tensors) {
        for (uint32_t expert = 0; expert < manifest.n_expert; ++expert) {
            llama_moe_store_entry entry;
            entry.layer = tensor.layer;
            entry.expert = expert;
            entry.kind = tensor.kind;
            entry.type = tensor.type;
            entry.source_tensor_index = tensor.index;
            entry.source_offset = checked_add(tensor.offset, checked_mul(expert, tensor.nb[2], "expert source offset"), "expert source offset");
            entry.length = tensor.nb[2];
            entry.alignment = params.alignment;
            entry.n_dims = tensor.n_dims;
            entry.ne = tensor.ne;
            entry.nb = tensor.nb;
            entry.tensor_name = tensor.name;
            manifest.entries.push_back(std::move(entry));
        }
    }
    std::sort(manifest.entries.begin(), manifest.entries.end(), [](const auto & a, const auto & b) {
        return std::tie(a.layer, a.expert, a.kind) < std::tie(b.layer, b.expert, b.kind);
    });

    const uint64_t table_size = checked_mul(manifest.entries.size(), STORE_ENTRY_SIZE, "entry table size");
    manifest.data_offset = align_up(checked_add(STORE_HEADER_SIZE, table_size, "entry table end"), params.alignment);

    std::vector<size_t> copy_order(manifest.entries.size());
    for (size_t i = 0; i < copy_order.size(); ++i) {
        copy_order[i] = i;
    }
    std::sort(copy_order.begin(), copy_order.end(), [&](size_t a, size_t b) {
        return manifest.entries[a].source_offset < manifest.entries[b].source_offset;
    });

    uint64_t output_offset = manifest.data_offset;
    for (size_t index : copy_order) {
        auto & entry = manifest.entries[index];
        output_offset = align_up(output_offset, params.alignment);
        entry.store_offset = output_offset;
        output_offset = checked_add(output_offset, entry.length, "store file size");
    }
    manifest.file_size = output_offset;

    temporary_file_guard temporary(params.store_path + ".tmp");
    {
        llama_file output(temporary.path.c_str(), "wb+");
        write_zeros(output, manifest.data_offset);

        uint64_t current_offset = manifest.data_offset;
        std::vector<uint8_t> slice;
        for (size_t index : copy_order) {
            auto & entry = manifest.entries[index];
            if (entry.store_offset < current_offset) {
                throw std::runtime_error("internal MoE store write order error");
            }
            write_zeros(output, entry.store_offset - current_offset);
            if (entry.length > std::numeric_limits<size_t>::max()) {
                throw std::runtime_error("expert slice exceeds host address space");
            }
            slice.resize((size_t) entry.length);
            source.seek(entry.source_offset, SEEK_SET);
            source.read_raw(slice.data(), slice.size());
            entry.checksum = llama_moe_sha256_bytes(slice.data(), slice.size());
            output.write_raw(slice.data(), slice.size());
            current_offset = checked_add(entry.store_offset, entry.length, "store write offset");
        }

        const auto entry_table = serialize_entries(manifest.entries);
        manifest.entries_sha256 = llama_moe_sha256_bytes(entry_table.data(), entry_table.size());
        const auto header = serialize_header(manifest);
        output.seek(0, SEEK_SET);
        output.write_raw(header.data(), header.size());
        output.write_raw(entry_table.data(), entry_table.size());
    }

    if (std::rename(temporary.path.c_str(), params.store_path.c_str()) != 0) {
        throw std::runtime_error("failed to publish MoE store: " + std::string(std::strerror(errno)));
    }
    temporary.keep = true;

    llama_moe_host_ram_store verified(params.store_path, &manifest.source_sha256);
    return verified.manifest();
}

size_t llama_moe_verify_store_against_gguf(
        const llama_moe_host_ram_store & store,
        const std::string & model_path,
        size_t sample_count) {
    const auto & manifest = store.manifest();
    llama_file source(model_path.c_str(), "rb");
    if (source.size() != manifest.source_file_size || llama_moe_sha256_file(model_path) != manifest.source_sha256) {
        throw std::runtime_error("source GGUF does not match MoE store fingerprint");
    }

    const size_t n_entries = manifest.entries.size();
    if (sample_count == 0 || sample_count > n_entries) {
        sample_count = n_entries;
    }

    std::set<size_t> selected;
    std::set<std::pair<llama_moe_expert_kind, ggml_type>> combinations;
    for (size_t i = 0; i < n_entries && selected.size() < sample_count; ++i) {
        const auto combination = std::make_pair(manifest.entries[i].kind, manifest.entries[i].type);
        if (combinations.insert(combination).second) {
            selected.insert(i);
        }
    }
    uint64_t state = 0x9e3779b97f4a7c15ull;
    while (selected.size() < sample_count) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        selected.insert((size_t) (state % n_entries));
    }

    std::vector<uint8_t> source_data;
    for (size_t index : selected) {
        const auto & entry = manifest.entries[index];
        source_data.resize((size_t) entry.length);
        source.seek(entry.source_offset, SEEK_SET);
        source.read_raw(source_data.data(), source_data.size());
        const auto stored = store.get(entry.layer, entry.expert, entry.kind);
        if (stored.second != source_data.size() || std::memcmp(stored.first, source_data.data(), source_data.size()) != 0) {
            throw std::runtime_error("MoE store source round-trip mismatch at layer " +
                std::to_string(entry.layer) + ", expert " + std::to_string(entry.expert) + ", kind " +
                llama_moe_expert_kind_name(entry.kind));
        }
    }
    return selected.size();
}
