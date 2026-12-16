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
enum GxmDirtyState : uint8_t {
    DIRTY_FRONT_DEPTH_WRITE = 1u << 0,
    DIRTY_CULL_MODE = 1u << 1,
    DIRTY_FRONT_DEPTH_FUNC = 1u << 2,
    DIRTY_FRONT_POLY_MODE = 1u << 3,
    DIRTY_VIEWPORT = 1u << 4,
    DIRTY_RESTORE_VP = 1u << 5,
    DIRTY_RESTORE_FP = 1u << 6,
    DIRTY_SCALARS = DIRTY_FRONT_DEPTH_WRITE | DIRTY_CULL_MODE | DIRTY_FRONT_DEPTH_FUNC | DIRTY_FRONT_POLY_MODE | DIRTY_VIEWPORT,
    DIRTY_PROGRAMS = DIRTY_RESTORE_VP | DIRTY_RESTORE_FP,
};

struct GxmUniformLayout {
    uint32_t buffers, program, gxp, ring, size, used, reserved;
};
struct GxmContextIntrinsicLayout {
    uint32_t depth, dirty_state_mask, textures, fragment_dirty;
    uint32_t type, active, streams, cull, depth_func, polygon, viewport;
    GxmUniformLayout vertex, fragment;
    uint32_t uniform_count, size_t_bytes;
    bool fragment_mask_supported;
};
GxmContextIntrinsicLayout gxm_context_intrinsic_layout();

struct HleTrampolines {
    static constexpr uint32_t size = 4096;
    uint32_t base = 0;
    std::array<uint32_t, 23> entries{};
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
