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
#include <type_traits>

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
static_assert(SCE_GXM_MAX_VERTEX_STREAMS == 16 && SCE_GXM_MAX_UNIFORM_BUFFERS == 14 && SCE_GXM_UNIFORM_BUFFER_OFFSET == 1);
static_assert(SCE_GXM_TEXTURE_SWIZZLED == 0 && SCE_GXM_TEXTURE_CUBE == 0x40000000
    && SCE_GXM_TEXTURE_LINEAR_STRIDED == 0xc0000000 && SCE_GXM_TEXTURE_CUBE_ARBITRARY == 0xe0000000);
static_assert(SCE_GXM_TEXTURE_ADDR_MIRROR == 1 && SCE_GXM_TEXTURE_ADDR_CLAMP == 2
    && SCE_GXM_TEXTURE_ADDR_REPEAT_IGNORE_BORDER == 4 && SCE_GXM_TEXTURE_ADDR_CLAMP_HALF_BORDER == 7);

bool texture_field(unsigned index, uint32_t mask, auto set) {
    SceGxmTexture t{};
    set(t);
    std::array<uint32_t, 4> words{}, expected{};
    static_assert(sizeof(t) == sizeof(words));
    std::memcpy(words.data(), &t, sizeof(t));
    expected[index] = mask;
    return words == expected;
}

enum class Op { Mag, Min, Mip, Bias, Fragment, Scalar, Indexed, Default, UAddr, VAddr, Lod, Data, ReserveVertex, ReserveFragment };
struct Setter {
    uint32_t nid;
    Op op;
    bool supported = true;
    uint32_t field = 0;
    uint32_t arg = 0;
};
const auto &setters() {
    static const auto table = [] {
        using enum browser::GxmDirtyState;
        const auto l = browser::gxm_context_intrinsic_layout();
        const bool type = texture_field(1, 0xe0000000, [](auto &t) { t.type = 7; });
        const bool u = type && texture_field(0, 0x1c0, [](auto &t) { t.uaddr_mode = 7; });
        const bool v = type && texture_field(0, 0x38, [](auto &t) { t.vaddr_mode = 7; });
        const bool lod = texture_field(2, 3, [](auto &t) { t.lod_min0 = 3; });
        return std::to_array<Setter>({
            {0xfa695fd7, Op::Mag, texture_field(0, 0x3000, [](auto &t) { t.mag_filter = 3; })},
            {0x416764e3, Op::Min, type && texture_field(0, 0xc00, [](auto &t) { t.min_filter = 3; })},
            {0x1ca9fe0b, Op::Mip, type && texture_field(0, 0x200, [](auto &t) { t.mip_filter = 1; })},
            {0xb65ee6f7, Op::Bias, type && texture_field(0, 0x07e00000, [](auto &t) { t.lod_bias = 63; })},
            {0x29c34df5, Op::Fragment, l.fragment_mask_supported},
            {0xf32cbf34, Op::Scalar, true, l.depth, DIRTY_FRONT_DEPTH_WRITE},
            {0x895df2e9, Op::Indexed, true, l.streams, 15},
            {0xc697cae5, Op::Default, true, l.vertex.buffers},
            {0xa824eb24, Op::Default, true, l.fragment.buffers},
            {0xc68015e4, Op::Indexed, true, l.vertex.buffers + 4, 13},
            {0xea0fc310, Op::Indexed, true, l.fragment.buffers + 4, 13},
            {0x4281763e, Op::UAddr, u}, {0x126cdaa3, Op::VAddr, v},
            {0x8699ecf4, Op::UAddr, u}, {0xfa22f6cc, Op::VAddr, v},
            {0xb79e43dd, Op::Lod, type && lod && texture_field(3, 0x0c000000, [](auto &t) { t.lod_min1 = 3; })},
            {0x855814c4, Op::Data, lod && texture_field(2, 0xfffffffc, [](auto &t) { t.data_addr = 0x3fffffff; })},
            {0xe1ca72ae, Op::Scalar, true, l.cull, DIRTY_CULL_MODE},
            {0x14bd831f, Op::Scalar, true, l.depth_func, DIRTY_FRONT_DEPTH_FUNC},
            {0xfd93209d, Op::Scalar, true, l.polygon, DIRTY_FRONT_POLY_MODE},
            {0x814f61eb, Op::Scalar, true, l.viewport, DIRTY_VIEWPORT},
            {0x97118913, Op::ReserveVertex}, {0x7b1fabb6, Op::ReserveFragment},
        });
    }();
    return table;
}

browser::HleTrampolines make_trampolines(MemState &mem) {
    browser::HleTrampolines page;
    const auto layout = browser::gxm_context_intrinsic_layout();
    const auto &descriptors = setters();
    static_assert(std::tuple_size_v<std::remove_cvref_t<decltype(descriptors)>> == page.entries.size());
    std::array<uint32_t, page.size / 4> code{};
    size_t pos = 0;
    bool overflow = false;
    const auto emit = [&](uint32_t instruction) {
        if (pos == code.size()) overflow = true;
        else code[pos++] = instruction;
    };
    for (size_t i = 0; i < descriptors.size(); ++i) {
        const auto [nid, op, supported, field, arg] = descriptors[i];
        if (!supported) continue;
        page.entries[i] = pos * 4;
        std::array<size_t, 16> guards{};
        size_t count = 0;
        const auto slow = [&](uint32_t branch) {
            if (count == guards.size()) {
                overflow = true;
                return;
            }
            guards[count++] = pos;
            emit(branch);
        };
        constexpr uint32_t beq = 0x0a000000, bne = 0x1a000000, bcs = 0x2a000000, bhi = 0x8a000000, bls = 0x9a000000;
        const auto immediate = [&] {
            emit(0xe5903000 | layout.type);
            emit(0xe3530000); // cmp r3, #0
            slow(bne);
        };
        const auto reject_strided = [&] {
            emit(0xe5903004);
            emit(0xe203320e); // and r3, r3, #0xe0000000
            emit(0xe3530103); // cmp r3, #0xc0000000
            slow(beq);
        };
        // Until the last guard succeeds r0-r2 and lr belong to the HLE bridge.
        emit(0xe3500000); // cmp r0, #0
        slow(beq);
        switch (op) {
        case Op::Scalar:
            if (arg != browser::DIRTY_FRONT_DEPTH_WRITE) immediate();
            if (arg == browser::DIRTY_VIEWPORT) {
                emit(0xe5d03000 | layout.active);
                emit(0xe3530000);
                slow(beq);
            }
            emit(0xe5903000 | field);
            emit(0xe1530001); // cmp r3, r1
            emit(0x012fff1e); // bxeq lr
            emit(0xe5801000 | field);
            emit(0xe5d03000 | layout.dirty_state_mask);
            emit(0xe3833000 | arg);
            emit(0xe5c03000 | layout.dirty_state_mask);
            break;
        case Op::Default:
            emit(0xe3510000);
            slow(beq);
            emit(0xe5801000 | field);
            break;
        case Op::Indexed:
        case Op::Fragment:
            emit(0xe3520000);
            slow(beq);
            emit(0xe3510000 | (op == Op::Fragment ? 15 : arg));
            slow(bhi);
            if (op == Op::Indexed) {
                emit(0xe080c101); // add ip, r0, r1, lsl #2
                emit(0xe58c2000 | field);
                break;
            }
            emit(0xe080c201); // add ip, r0, r1, lsl #4
            for (unsigned offset = 0; offset < 16; offset += 4) {
                emit(0xe5923000 | offset);
                emit(0xe58c3000 | (layout.textures + offset));
            }
            emit(0xe590c000 | layout.fragment_dirty);
            emit(0xe3a03001);
            emit(0xe18cc113); // orr ip, ip, r3, lsl r1
            emit(0xe580c000 | layout.fragment_dirty);
            break;
        case Op::ReserveVertex:
        case Op::ReserveFragment: {
            const auto &u = op == Op::ReserveVertex ? layout.vertex : layout.fragment;
            emit(0xe3510000);
            slow(beq);
            immediate();
            emit(0xe5903000 | u.program);
            emit(0xe3530000);
            slow(beq);
            emit(0xe5933000 | u.gxp);
            emit(0xe3530000);
            slow(beq);
            emit(0xe5933000 | layout.uniform_count);
            emit(0xe3530000);
            slow(beq);
            emit(0xe3130103); // tst r3, #0xc0000000
            slow(bne);
            if (layout.size_t_bytes == 8) {
                emit(0xe590c000 | (u.used + 4));
                emit(0xe35c0000);
                slow(bne);
            }
            emit(0xe590c000 | u.used);
            emit(0xe31c0003); // tst ip, #3
            slow(bne);
            emit(0xe09cc103); // adds ip, ip, r3, lsl #2
            slow(bcs);
            emit(0xe5903000 | u.size);
            emit(0xe15c0003); // cmp ip, r3
            slow(bhi);
            emit(0xe5903000 | u.ring);
            emit(0xe3530000);
            slow(beq);
            emit(0xe590c000 | u.used);
            emit(0xe083300c); // add r3, r3, ip
            emit(0xe5813000);
            emit(0xe5803000 | u.buffers);
            emit(0xe3a03001);
            emit(0xe5c03000 | u.reserved);
            break;
        }
        case Op::UAddr:
        case Op::VAddr: {
            emit(0xe5903004);
            emit(0xe1b03ea3); // movs r3, r3, lsr #29
            const auto swizzled = pos;
            emit(beq);
            emit(0xe3510002);
            const auto clamp = pos;
            emit(beq);
            emit(0xe3530002);
            slow(beq);
            emit(0xe3530007);
            slow(beq);
            emit(0xe3510001);
            slow(beq);
            emit(0xe241c004); // sub ip, r1, #4
            emit(0xe35c0003); // unsigned (mode - 4) <= 3
            slow(bls);
            if (overflow) return {};
            code[swizzled] |= pos - swizzled - 2;
            code[clamp] |= pos - clamp - 2;
            emit(0xe5902000);
            emit(op == Op::UAddr ? 0xe3c22d07 : 0xe3c22038); // bic #0x1c0 or #0x38
            emit(0xe2011007);
            emit(0xe1822001 | ((op == Op::UAddr ? 6 : 3) << 7));
            emit(0xe5802000);
            break;
        }
        case Op::Lod:
            reject_strided();
            emit(0xe5902008);
            emit(0xe3c22003);
            emit(0xe2013003);
            emit(0xe1822003);
            emit(0xe5802008);
            emit(0xe590200c);
            emit(0xe3c2240c); // bic r2, r2, #0x0c000000
            emit(0xe201300c);
            emit(0xe1822c03); // orr r2, r2, r3, lsl #24
            emit(0xe580200c);
            break;
        case Op::Data:
            emit(0xe5902008);
            emit(0xe2022003);
            emit(0xe3c11003);
            emit(0xe1822001);
            emit(0xe5802008);
            break;
        case Op::Mag:
        case Op::Min:
        case Op::Mip:
        case Op::Bias:
            if (op != Op::Mag) reject_strided();
            if (op == Op::Bias) {
                emit(0xe351003f);
                slow(bhi);
            }
            emit(0xe5902000);
            if (op == Op::Mip) {
                emit(0xe3510000);
                emit(0xe3c22c02);
                emit(0x13822c02);
            } else {
                if (op == Op::Bias)
                    emit(0xe3c2267e);
                else {
                    emit(op == Op::Mag ? 0xe3c22a03 : 0xe3c22b03);
                    emit(0xe2011003);
                }
                const auto shift = op == Op::Mag ? 12 : op == Op::Min ? 10 : 21;
                emit(0xe1822001 | (shift << 7));
            }
            emit(0xe5802000);
            break;
        }
        if (op != Op::Scalar) emit(0xe3a00000);
        emit(bx_lr);
        if (overflow) return {};
        for (size_t n = 0; n < count; ++n)
            code[guards[n]] |= pos - guards[n] - 2;
        emit(0xef000000);
        emit(0xe1a0f00e);
        emit(nid);
        if (overflow) return {};
    }
    page.base = alloc(mem, page.size, "hle_intrinsics");
    if (!page.base) return {};
    for (size_t i = 0; i < descriptors.size(); ++i)
        if (descriptors[i].supported) page.entries[i] += page.base;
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
    const bool type_known = texture_field(1, 0xe0000000, [](auto &t) { t.type = 7; });
    const auto page = mem ? make_trampolines(*mem) : HleTrampolines{};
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
            for (size_t i = 0; i < setters().size(); ++i) {
                const auto pc = page.entries[i];
                if (nid != setters()[i].nid || !pc) continue;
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
