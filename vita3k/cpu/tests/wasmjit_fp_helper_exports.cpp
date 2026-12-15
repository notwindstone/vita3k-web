// Vita3K emulator project
// SPDX-License-Identifier: GPL-2.0-or-later
// Standalone Wasm exports for the emitter execution suite.
#include "../src/wasmjit/fp64.h"

static uint32_t last_flags;
extern "C" uint64_t scalar_fp(uint32_t operation, uint64_t a, uint64_t b, uint64_t c, uint32_t fpscr) {
    using namespace vita3k::wasmjit;
    const auto result = operation & extended_fp_marker
        ? fp_extended_arithmetic(operation, a, b, c, fpscr)
        : fp64_arithmetic(operation, a, b, fpscr);
    last_flags = result.flags;
    return result.bits;
}

extern "C" const uint32_t *vector_estimate(uint32_t operation,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    static uint32_t lanes[4];
    lanes[0] = a0;
    lanes[1] = a1;
    lanes[2] = a2;
    lanes[3] = a3;
    const uint32_t b[] = {b0, b1, b2, b3};
    last_flags = vita3k::wasmjit::fp_vector_estimate(operation, lanes, b);
    return lanes;
}

extern "C" uint32_t fp_flags() { return last_flags; }
