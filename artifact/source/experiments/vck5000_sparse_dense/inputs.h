#pragma once
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

inline uint32_t daie_next(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

inline uint64_t daie_fingerprint(const uint8_t* image, int size) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (int i = 0; i < size; ++i) {
        hash ^= image[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

inline void daie_inputs(int size, int padding, uint8_t*& ref, uint8_t*& image) {
    const char* mode_env = std::getenv("INPUT_MODE");
    std::string mode = mode_env ? mode_env : "dense";
    if (mode != "sparse" && mode != "dense")
        throw std::runtime_error("INPUT_MODE must be sparse or dense");
    uint32_t seed = 42;
    if (const char* value = std::getenv("SEED"))
        seed = static_cast<uint32_t>(std::stoul(value));
    if (!seed) throw std::runtime_error("SEED must be nonzero");
    uint32_t state = seed;
    ref = new uint8_t[size + padding]();
    image = new uint8_t[size + padding]();
    for (int i = 0; i < size; ++i) ref[i] = uint8_t(daie_next(state) & 255);
    for (int i = 0; i < size; ++i)
        image[i] = mode == "sparse" ? ref[i] : uint8_t(daie_next(state) & 255);
    std::vector<uint32_t> joint(65536, 0);
    for (int i = 0; i < size; ++i) ++joint[(uint32_t(image[i]) << 8) | ref[i]];
    unsigned occupied = 0, groups = 0;
    for (unsigned i = 0; i < 65536; i += 8) {
        bool active = false;
        for (unsigned j = 0; j < 8; ++j) {
            occupied += joint[i+j] != 0;
            active |= joint[i+j] != 0;
        }
        groups += active;
    }
    std::cout << "INPUT_METADATA mode=" << mode << " seed=" << seed
              << " generator=xorshift32-low8-v1 pixels=" << size
              << " ref_fnv1a64=" << std::hex << daie_fingerprint(ref, size)
              << " image_fnv1a64=" << daie_fingerprint(image, size) << std::dec
              << " occupied_joint_bins=" << occupied
              << " active_joint_groups8=" << groups << std::endl;
}
