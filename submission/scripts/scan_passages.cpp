// Scan contiguous 16-token passages in the logged training prefixes.
// The rolling hash is only a lookup key; matches compare all 16 actual tokens.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

constexpr unsigned width = 16;
constexpr uint16_t bos = 32759;
constexpr uint64_t base = 1000000007;
constexpr unsigned mask = (1u << 24) - 1;

struct Pattern {
    unsigned id;
    std::array<uint16_t, width> tokens;
    uint64_t last_document = std::numeric_limits<uint64_t>::max();
};

unsigned index_of(uint64_t hash) {
    return static_cast<unsigned>(hash ^ (hash >> 32)) & mask;
}

int main(int argc, char **argv) {
    try {
        if (argc != 4) throw std::runtime_error("Usage: scan_passages PATTERNS SHARD TARGETS");
        std::ifstream ids(argv[1]);
        std::ifstream shard(argv[2], std::ios::binary);
        if (!ids || !shard) throw std::runtime_error("Cannot open audit inputs");
        std::unordered_multimap<uint64_t, Pattern> patterns;
        std::vector<uint8_t> filter(mask + 1);
        unsigned id;
        while (ids >> id) {
            Pattern pattern;
            pattern.id = id;
            uint64_t hash = 0;
            for (auto &token : pattern.tokens) {
                if (!(ids >> token)) throw std::runtime_error("Incomplete pattern");
                hash = hash * base + token;
            }
            filter[index_of(hash)] = 1;
            patterns.emplace(hash, pattern);
        }

        // Target i uses packed token i, and the logged interval starts at token 1.
        const uint64_t total = std::stoull(argv[3]) + 1;
        uint64_t power = 1;
        for (unsigned i = 0; i < width; ++i) power *= base;

        std::vector<uint16_t> chunk(1u << 19);
        std::array<uint16_t, width> ring{};
        unsigned head = 0;
        unsigned length = 0;
        uint64_t hash = 0;
        uint64_t document = 0;
        uint64_t emitted = 0;
        for (uint64_t cursor = 0; cursor < total;) {
            const size_t count = std::min<uint64_t>(chunk.size(), total - cursor);
            const auto bytes = static_cast<std::streamsize>(count * sizeof(uint16_t));
            if (!shard.read(reinterpret_cast<char *>(chunk.data()), bytes)) {
                throw std::runtime_error("Consumed prefix extends beyond the shard");
            }
            for (size_t i = 0; i < count; ++i) {
                const uint16_t token = chunk[i];
                if (token == bos) {
                    document = cursor + i;
                    length = head = 0;
                    hash = 0;
                    continue;
                }
                hash = hash * base + token;
                if (length == width) hash -= power * ring[head];
                else ++length;
                ring[head] = token;
                head = (head + 1) % width;
                if (length != width || !filter[index_of(hash)]) continue;
                auto [it, end] = patterns.equal_range(hash);
                for (; it != end; ++it) {
                    auto &pattern = it->second;
                    if (pattern.last_document == document) continue;
                    bool equal = true;
                    for (unsigned j = 0; j < width; ++j) {
                        if (ring[(head + j) % width] != pattern.tokens[j]) {
                            equal = false;
                            break;
                        }
                    }
                    if (equal) {
                        if (++emitted > 3000000) throw std::runtime_error("Passage result exceeds the audit bound");
                        std::cout << document << '\t' << pattern.id << '\n';
                        pattern.last_document = document;
                    }
                }
            }
            cursor += count;
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
