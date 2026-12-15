// SPDX-License-Identifier: GPL-2.0-or-later
// Small getters fit in the import stub itself. Setters branch to a shared
// guest page with local HLE exits for invalid arguments.
#include "hle_stub_intrinsics.h"

#include <gxm/types.h>
#include <kernel/state.h>
#include <mem/functions.h>
#include <util/arm.h>
#include <renderer/gxm_types.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {
// A32, condition AL.
constexpr uint32_t ldr_r0_r0(uint32_t offset) { return 0xe5900000u | offset; } // ldr r0, [r0, #offset]
constexpr uint32_t ldrb_r0_r0(uint32_t offset) { return 0xe5d00000u | offset; } // ldrb r0, [r0, #offset]
constexpr uint32_t and_r0_15 = 0xe200000fu; // and r0, r0, #15
constexpr uint32_t lsr_r0_4 = 0xe1a00220u; // mov r0, r0, lsr #4
constexpr uint32_t bx_lr = 0xe12fff1eu;

constexpr uint32_t kTextureGetType = 0xf65d4917;
constexpr uint32_t kGetArraySize = 0xdba8d061; // sceGxmProgramParameterGetArraySize
constexpr uint32_t kGetComponentCount = 0xbd2998d1; // sceGxmProgramParameterGetComponentCount
constexpr uint32_t kVertexDefaultUniformBuffer = 0xbe5a68ef; // sceGxmPrecomputedVertexStateGetDefaultUniformBuffer
constexpr uint32_t kFragmentDefaultUniformBuffer = 0xcecb584a; // sceGxmPrecomputedFragmentStateGetDefaultUniformBuffer

static_assert(sizeof(UniformBuffer) == 4 && SCE_GXM_DEFAULT_UNIFORM_BUFFER_CONTAINER_INDEX == 0);
static_assert(offsetof(SceGxmPrecomputedVertexState, uniform_buffers) < 4096);
static_assert(offsetof(SceGxmPrecomputedFragmentState, uniform_buffers) < 4096);
static_assert(offsetof(SceGxmProgramParameter, array_size) < 4096 && sizeof(SceGxmProgramParameter::array_size) == 4);

// component_count is a bitfield: find its byte and nibble from the compiler's
// own layout instead of assuming one.
bool component_count_location(uint32_t &byte, bool &high) {
    SceGxmProgramParameter parameter;
    std::memset(&parameter, 0, sizeof(parameter));
    parameter.component_count = 0xf;
    const auto *bytes = reinterpret_cast<const uint8_t *>(&parameter);
    for (uint32_t i = 0; i < sizeof(parameter); ++i) {
        if (!bytes[i])
            continue;
        if (bytes[i] != 0x0f && bytes[i] != 0xf0)
            return false;
        byte = i;
        high = bytes[i] == 0xf0;
        return true;
    }
    return false;
}
constexpr uint32_t mag = 0xfa695fd7, min_filter = 0x416764e3, mip = 0x1ca9fe0b, bias = 0xb65ee6f7;
constexpr uint32_t fragment = 0x29c34df5, depth = 0xf32cbf34;
constexpr std::array setters{mag, min_filter, mip, bias, fragment, depth};

bool texture_field(uint32_t nid, uint32_t mask) {
    SceGxmTexture t{};
    switch (nid) {
    case mag: t.mag_filter = 3; break;
    case min_filter: t.min_filter = 3; break;
    case mip: t.mip_filter = 1; break;
    case bias: t.lod_bias = 63; break;
    }
    uint32_t word;
    std::memcpy(&word, &t, sizeof(word));
    return word == mask;
}

browser::HleTrampolines make_trampolines(MemState &mem, bool type_known) {
    browser::HleTrampolines page;
    const auto layout = browser::gxm_context_intrinsic_layout();
    const bool strided_known = type_known && SCE_GXM_TEXTURE_LINEAR_STRIDED == 0xc0000000;
    const bool supported[] = {texture_field(mag, 0x3000), strided_known && texture_field(min_filter, 0xc00),
        strided_known && texture_field(mip, 0x200), strided_known && texture_field(bias, 0x07e00000),
        layout.fragment_mask_supported, true};
    page.base = alloc(mem, page.size, "hle_intrinsics");
    if (!page.base) return {};
    std::array<uint32_t, page.size / 4> code{};
    size_t pos = 0;
    const auto emit = [&](uint32_t instruction) { code[pos++] = instruction; };
    for (size_t i = 0; i < setters.size(); ++i) {
        if (!supported[i]) continue;
        const auto nid = setters[i];
        page.entries[i] = page.base + pos * 4;
        // Branch displacements are relative to PC + 8. Until the last
        // guard succeeds r0-r2 and lr still belong to the HLE bridge.
        std::array<size_t, 3> guards{};
        size_t count = 0;
        const auto slow = [&](uint32_t branch) {
            guards[count++] = pos;
            emit(branch);
        };
        constexpr uint32_t beq = 0x0a000000, bhi = 0x8a000000;
        emit(0xe3500000); // cmp r0, #0
        slow(beq);
        if (nid == depth) {
            emit(0xe5903000 | layout.depth); // ldr r3, [r0, #depth]
            emit(0xe1530001); // cmp r3, r1
            emit(0x012fff1e); // bxeq lr
            emit(0xe5801000 | layout.depth);
            emit(0xe3a03001); // mov r3, #1
            emit(0xe5c03000 | layout.depth_dirty); // strb r3, [r0, #dirty]
        } else if (nid == fragment) {
            emit(0xe3520000); // cmp r2, #0
            slow(beq);
            emit(0xe351000f); // cmp r1, #15
            slow(bhi);
            emit(0xe080c201); // add ip, r0, r1, lsl #4
            for (unsigned offset = 0; offset < 16; offset += 4) {
                emit(0xe5923000 | offset);
                emit(0xe58c3000 | (layout.textures + offset));
            }
            // Only the low 16 bits can change, even on a 64-bit bitset.
            emit(0xe590c000 | layout.fragment_dirty);
            emit(0xe3a03001);
            emit(0xe18cc113); // orr ip, ip, r3, lsl r1
            emit(0xe580c000 | layout.fragment_dirty);
        } else {
            if (nid != mag) {
                emit(0xe5903004); // ldr r3, [r0, #4]
                emit(0xe203320e); // and r3, r3, #0xe0000000
                emit(0xe3530103); // cmp r3, #0xc0000000
                slow(beq);
            }
            if (nid == bias) {
                emit(0xe351003f); // cmp r1, #63
                slow(bhi);
            }
            emit(0xe5902000); // ldr r2, [r0]
            if (nid == mip) {
                emit(0xe3510000); // cmp r1, #0
                emit(0xe3c22c02); // bic r2, r2, #0x200
                emit(0x13822c02); // orrne r2, r2, #0x200
            } else {
                if (nid == bias)
                    emit(0xe3c2267e); // bic r2, r2, #0x07e00000
                else {
                    emit(nid == mag ? 0xe3c22a03 : 0xe3c22b03); // bic #0x3000 or #0xc00
                    emit(0xe2011003); // and r1, r1, #3
                }
                const auto shift = nid == mag ? 12 : nid == min_filter ? 10 : 21;
                emit(0xe1822001 | (shift << 7)); // orr r2, r2, r1, lsl #shift
            }
            emit(0xe5802000);
        }
        if (nid != depth) emit(0xe3a00000); // mov r0, #0
        emit(bx_lr);
        for (size_t n = 0; n < count; ++n)
            code[guards[n]] |= pos - guards[n] - 2;
        emit(0xef000000);
        emit(0xe1a0f00e);
        emit(nid);
    }
    if (!mem_write(mem, page.base, code.data(), page.size)
        || !mem_set_permissions(mem, page.base, page.size, MemPerm::ReadExecute)) {
        free(mem, page.base);
        return {};
    }
    return page;
}
} // namespace

namespace browser {
HleTrampolines install_hle_stub_intrinsics(KernelState &kernel, MemState *mem) {
    kernel.patch_hle_stub = {};
    if (const char *option = std::getenv("VITA3K_HLE_INTRINSICS"); option && std::strcmp(option, "0") == 0)
        return {};
    uint32_t count_byte = 0;
    bool count_high = false;
    const bool count_known = component_count_location(count_byte, count_high);
    SceGxmTexture texture{};
    texture.type = 7;
    uint32_t word;
    std::memcpy(&word, reinterpret_cast<const uint8_t *>(&texture) + 4, sizeof(word));
    const bool type_known = word == 0xe0000000;
    const auto page = mem ? make_trampolines(*mem, type_known) : HleTrampolines{};
    kernel.patch_hle_stub = [page, type_known, count_known, count_byte, count_high](uint32_t nid, uint32_t *stub) {
        switch (nid) {
        case kTextureGetType:
            if (!type_known)
                return;
            stub[0] = ldr_r0_r0(4);
            stub[1] = 0xe200020e; // and r0, r0, #0xe0000000 (0x0e ROR 4)
            stub[2] = bx_lr;
            break;
        case kGetArraySize:
            stub[0] = ldr_r0_r0(offsetof(SceGxmProgramParameter, array_size));
            stub[1] = bx_lr;
            break;
        case kGetComponentCount:
            if (!count_known)
                return;
            stub[0] = ldrb_r0_r0(count_byte);
            stub[1] = count_high ? lsr_r0_4 : and_r0_15;
            stub[2] = bx_lr;
            break;
        case kVertexDefaultUniformBuffer:
            stub[0] = ldr_r0_r0(offsetof(SceGxmPrecomputedVertexState, uniform_buffers));
            stub[1] = ldr_r0_r0(0);
            stub[2] = bx_lr;
            break;
        case kFragmentDefaultUniformBuffer:
            stub[0] = ldr_r0_r0(offsetof(SceGxmPrecomputedFragmentState, uniform_buffers));
            stub[1] = ldr_r0_r0(0);
            stub[2] = bx_lr;
            break;
        default:
            for (size_t i = 0; i < setters.size(); ++i) {
                const auto pc = page.entries[i];
                if (nid != setters[i] || !pc) continue;
                stub[0] = encode_arm_inst(INSTRUCTION_MOVW, uint16_t(pc), 12);
                stub[1] = encode_arm_inst(INSTRUCTION_MOVT, pc >> 16, 12);
                stub[2] = encode_arm_inst(INSTRUCTION_BRANCH, 0, 12);
                break;
            }
        }
    };
    return page;
}
} // namespace browser
