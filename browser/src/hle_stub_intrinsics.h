// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#ifdef VITA3K_USE_WASM_JIT
#include <cpu/impl/wasm_jit_cpu.h>
#endif

#include <array>
#include <cstdint>

struct KernelState;
struct MemState;

namespace browser {
struct GxmContextIntrinsicLayout {
    uint32_t depth, depth_dirty, textures, fragment_dirty;
    bool fragment_mask_supported;
};
GxmContextIntrinsicLayout gxm_context_intrinsic_layout();

struct HleTrampolines {
    static constexpr uint32_t size = 4096;
    uint32_t base = 0;
    std::array<uint32_t, 6> entries{};
};

HleTrampolines install_hle_stub_intrinsics(KernelState &kernel, MemState *mem = nullptr);

#ifdef VITA3K_USE_WASM_JIT
inline void add_hle_trampolines(WasmJitCPU::AotBuildSpec &spec, const HleTrampolines &page) {
    if (!page.base) return;
    spec.code.push_back({page.base, page.size});
    for (auto pc : page.entries)
        if (pc) spec.function_roots.push_back(WasmJitCPU::aot_location(pc));
}
#endif
}
