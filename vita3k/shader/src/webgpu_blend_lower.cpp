// SPDX-License-Identifier: GPL-2.0-or-later
#include "webgpu_blend_lower.h"

#include <gxm/types.h>
#include <shader/usse_decoder_helpers.h>
#include <shader/usse_program_analyzer.h>

namespace shader::usse {
namespace {
struct InstructionView {
    uint64_t word;
    std::string_view name = decoded_usse_name(word);

    unsigned bits(unsigned shift, unsigned width = 1) const {
        return (word >> shift) & ((1u << width) - 1);
    }

    bool sop() const {
        return name == "SOP2 ()" || name == "SOP2M ()" || name == "SOP3 ()";
    }

    // These instructions share the bank fields, even when their register
    // numbers are doubled. Reject indexed operands before any such scaling.
    InstructionOperands operands() const {
        InstructionOperands op;
        const bool dual = name == "VDUAL ()";
        decode_dest(op.dest, bits(21, 7), bits(32, 2), !dual && name != "VMAD2 ()" && bits(51), false, 7, false);
        decode_src12(op.src1, bits(7, 7), bits(30, 2), !dual && bits(49), false, 7, false);
        decode_src12(op.src2, bits(0, 7), bits(28, 2), bits(48), false, 7, false);
        decode_src0(op.src0, bits(14, 7), bits(34), !sop() && bits(50), false, 7, false);
        return op;
    }
};

bool indexed(const Operand &op) {
    return op.bank == RegisterBank::INDEXED1 || op.bank == RegisterBank::INDEXED2;
}

bool output(const Operand &op) {
    return op.bank == RegisterBank::OUTPUT;
}

struct Access {
    bool unknown = false;
    bool read = false;
    bool write = false;
    unsigned overwritten_words = 0;
};

Access access(const InstructionView &i) {
    const auto name = i.name;
    if (name == "NOP ()" || name == "PHAS ()" || name == "KILL ()" || name == "BR ()")
        return {};
    // Repeat 0 can itself have a nonzero offset after SMBO or swizzled SMLSI.
    if (name == "SMLSI ()" && !i.bits(32, 4))
        return {};
    const auto op = i.operands();
    if (name == "LIMM ()")
        return { indexed(op.dest), false, output(op.dest), output(op.dest) && op.dest.num < 4 ? 1u << op.dest.num : 0 };

    const bool sample = name == "SMP ()";
    const bool move = name == "VMOV ()";
    const bool single = name == "VMAD ()" || name == "VDP ()" || name == "VCOMP ()" || name == "VDUAL ()"
        || (move && !i.bits(46, 2));
    if (!(single || sample || move || i.sop() || name == "VPCK ()" || name == "VMAD2 ()"
            || name == "V32NMAD ()" || name == "V16NMAD ()" || name == "VTST ()" || name == "VTSTMSK ()" || name == "VBW ()"))
        return { true };

    const bool uses_dest_bank = !sample && name != "VTST ()";
    const bool uses_src2 = !single && (!sample || i.bits(40, 2)); // SMP LOD mode 0 ignores src2.
    const bool write = uses_dest_bank && output(op.dest);
    if ((uses_dest_bank && indexed(op.dest)) || indexed(op.src1) || (uses_src2 && indexed(op.src2)))
        return { true };
    const bool read = output(op.src1) || (uses_src2 && output(op.src2)) || ((sample || (move && !single)) && output(op.src0));
    // Only count instructions known to replace the entire packed output word.
    unsigned overwrite = 0;
    if (write && move && single) {
        const auto type = static_cast<DataType>(i.bits(40, 3));
        const auto reg = i.bits(18, 6);
        if (type == DataType::INT32 && reg < 4)
            overwrite = 1u << reg;
        if ((type == DataType::F16 || type == DataType::F32) && reg < 2) {
            const auto mask = i.bits(24, 4);
            const auto words = type == DataType::F16 ? (mask & 1) | ((mask & 4) >> 1) : mask & 3;
            overwrite = words << (2 * reg);
        }
    }
    if (write && op.dest.num < 4 && name == "VPCK ()" && i.bits(34, 4) == 15) {
        const auto src_fmt = i.bits(41, 3);
        const auto fmt = i.bits(38, 3);
        if (src_fmt != 2 && src_fmt != 7 && fmt != 2 && fmt != 7)
            overwrite = (fmt == 6 ? 15u : fmt >= 3 ? 3u : 1u) << op.dest.num;
    }
    if (write && op.dest.num == 0 && i.sop()) {
        if (name == "SOP2 ()")
            overwrite = i.bits(38, 3) <= 4 && i.bits(35, 3) <= 4 && i.bits(52, 2) != 3 && i.bits(41, 2) != 3;
        else if (name == "SOP2M ()") {
            const auto valid = [](unsigned sel) { return sel == 0 || sel == 2 || sel == 3 || sel >= 6; };
            overwrite = i.bits(43, 4) == 15 && valid(i.bits(38, 3)) && valid(i.bits(35, 3));
        } else
            overwrite = !i.bits(43) && i.bits(52, 2) < 2 && i.bits(41, 2) < 2 && i.bits(38, 3) != 1 && i.bits(35, 3) != 1;
    }
    return { false, read, write, overwrite };
}

WebGPUBlend lower_sop(const InstructionView &i) {
    auto op = i.operands();
    if (!output(op.dest) || op.dest.num || output(op.src1) == output(op.src2))
        return {};
    const bool reverse = output(op.src1);
    auto source = reverse ? op.src2 : op.src1;
    if ((reverse ? op.src1 : op.src2).num || (source.bank != RegisterBank::TEMP
            && source.bank != RegisterBank::PRIMATTR && source.bank != RegisterBank::SECATTR))
        return {};
    source.type = DataType::UINT8;
    const bool sop2 = i.name == "SOP2 ()";
    const bool masked = i.name == "SOP2M ()";
    const bool complement = sop2 && i.bits(20);
    if (sop2 && (i.bits(44, 3) || i.bits(14, 2) || (reverse && complement)))
        return {};

    unsigned mask = 15;
    if (masked) {
        const auto wm = i.bits(43, 4);
        mask = (wm >> 1) | ((wm & 1) << 3);
        // utils::store consumes consecutive result lanes for set mask bits.
        // Holes would therefore route a different component to the attachment.
        if (!mask || (mask & (mask + 1)))
            return {};
    }

    const unsigned c1 = reverse ? SCE_GXM_BLEND_FACTOR_DST_COLOR : SCE_GXM_BLEND_FACTOR_SRC_COLOR;
    const unsigned c2 = reverse ? SCE_GXM_BLEND_FACTOR_SRC_COLOR : SCE_GXM_BLEND_FACTOR_DST_COLOR;
    const unsigned a1 = c1 + 2, a2 = c2 + 2;
    constexpr unsigned invalid = 16;
    const unsigned sel1 = i.bits(38, 3), sel2 = i.bits(35, 3);
    Operand separate_alpha;
    unsigned src0 = invalid;
    if (!masked && !sop2) {
        if (i.bits(43) || i.bits(52, 2) >= 2 || i.bits(41, 2) >= 2)
            return {};
        if (op.src0.bank == source.bank && op.src0.num == source.num) {
            src0 = SCE_GXM_BLEND_FACTOR_SRC_COLOR;
        } else if (sel1 == 5 || sel2 == 5) {
            // A distinct src0.a can occupy the hardware alpha lane only
            // when the original src1.a contributes to neither equation.
            if (reverse || i.bits(44, 3) || sel1 == 3 || sel2 == 3 || sel1 == 4 || sel2 == 4
                || sel2 == 2 || op.src0.bank == RegisterBank::FPINTERNAL)
                return {};
            separate_alpha = op.src0;
            separate_alpha.type = DataType::UINT8;
            src0 = SCE_GXM_BLEND_FACTOR_SRC_COLOR;
        }
    }
    const unsigned sop2_color[] = { 0, c1, c2, a1, a2, invalid, invalid, invalid };
    const unsigned sop2_alpha[] = { 0, a1, a2, invalid };
    const unsigned color[] = { 0, invalid, c1, a1, src0, src0 + 2, c2, a2 };
    const unsigned alpha[] = { 0, src0 + 2, a1, a2 };
    const auto as_alpha = [](unsigned factor) { return factor == 2 || factor == 6 ? factor + 2 : factor; };
    unsigned cs = (sop2 ? sop2_color[sel1] : color[sel1]) + i.bits(56);
    unsigned cd = (sop2 ? sop2_color[sel2] : color[sel2]) + i.bits(47);
    unsigned as = sop2 ? sop2_alpha[i.bits(52, 2)] + i.bits(43)
                       : masked ? as_alpha(color[sel1]) + i.bits(56) : alpha[i.bits(44, 2)] + i.bits(46);
    unsigned ad = sop2 ? sop2_alpha[i.bits(41, 2)] + i.bits(34) : as_alpha(color[sel2]) + i.bits(47);
    if (cs >= invalid || cd >= invalid || as >= invalid || ad >= invalid)
        return {};
    if (reverse) {
        std::swap(cs, cd);
        std::swap(as, ad);
    }
    if (cd >= SCE_GXM_BLEND_FACTOR_DST_COLOR || ad >= SCE_GXM_BLEND_FACTOR_DST_COLOR)
        return {};
    const unsigned ops[] = { SCE_GXM_BLEND_FUNC_ADD, reverse ? SCE_GXM_BLEND_FUNC_REVERSE_SUBTRACT : SCE_GXM_BLEND_FUNC_SUBTRACT,
        SCE_GXM_BLEND_FUNC_MIN, SCE_GXM_BLEND_FUNC_MAX };
    const auto cop = ops[i.bits(sop2 ? 18 : 52, 2)], aop = ops[i.bits(sop2 ? 16 : 41, 2)];
    if ((cop >= SCE_GXM_BLEND_FUNC_MIN && (cs != 1 || cd != 1)) || (aop >= SCE_GXM_BLEND_FUNC_MIN && (as != 1 || ad != 1)))
        return {};
    constexpr uint32_t unorm_only = 1u << 28;
    return { unorm_only | 2 | (mask << 2) | (cop << 6) | (aop << 9) | (cs << 12) | (cd << 16) | (as << 20) | (ad << 24),
        source, complement, separate_alpha };
}
// Track whole 32-bit words. A conditional can kill a preload only if
// both arms overwrite it. Loop exits need a separate fixed-point proof.
bool audit_block(const USSEBlockNode &block, const std::vector<Access> &accesses, unsigned &live) {
    for (size_t n = 0; live && n < block.children_count(); ++n) {
        const auto node = block.children_at(n);
        if (node->node_type() == USSE_CONDITIONAL_NODE) {
            const auto &branch = static_cast<const USSEConditionalNode &>(*node);
            unsigned other = live;
            if (!audit_block(*branch.if_block(), accesses, live)
                || (branch.else_block() && !audit_block(*branch.else_block(), accesses, other)))
                return false;
            live |= other;
        } else if (node->node_type() == USSE_CODE_NODE) {
            const auto &range = static_cast<const USSECodeNode &>(*node);
            for (auto pc = range.offset; live && pc < range.offset + range.size; ++pc) {
                if (accesses[pc].read)
                    return false;
                if (!range.condition)
                    live &= ~accesses[pc].overwritten_words;
            }
        } else {
            return false;
        }
    }
    return true;
}
} // namespace

WebGPUBlend analyze_webgpu_blend(const SceGxmProgram &program) {
    for (auto p = program.secondary_program_start(); p < program.secondary_program_end(); ++p) {
        const auto a = access({ *p });
        if (a.unknown || a.read || a.write)
            return {};
    }
    const auto count = program.primary_program_instr_count;
    const auto code = program.primary_program_start();
    if (!count)
        return {};
    std::vector<Access> accesses;
    accesses.reserve(count);
    bool prefix_touches_output = false;
    for (uint32_t pc = 0; pc < count; ++pc) {
        const auto a = access({ code[pc] });
        if (a.unknown)
            return {};
        accesses.push_back(a);
        if (pc + 1 < count && (a.read || a.write))
            prefix_touches_output = true;
    }
    USSEBlockNode root(nullptr, 0);
    analyze(root, count - 1, [&](USSEOffset pc) { return code[pc]; });
    const auto format = program.get_fragment_output_type();
    if (!prefix_touches_output && accesses.back().read && program.is_native_color()
        && format == SCE_GXM_PARAMETER_TYPE_U8 && root.children_count()) {
        const auto last = root.children_at(root.children_count() - 1);
        const InstructionView tail{ code[count - 1] };
        if (last->node_type() != USSE_CODE_NODE || !tail.sop() || tail.bits(57, 2))
            return {};
        const auto &range = static_cast<const USSECodeNode &>(*last);
        if (!range.condition && range.offset + range.size == count)
            return lower_sop(tail);
        return {};
    }
    unsigned live = format == SCE_GXM_PARAMETER_TYPE_U8 || format == SCE_GXM_PARAMETER_TYPE_S8 ? 1
        : format == SCE_GXM_PARAMETER_TYPE_F16 || format == SCE_GXM_PARAMETER_TYPE_U16 || format == SCE_GXM_PARAMETER_TYPE_S16 ? 3
        : 15;
    if (!audit_block(root, accesses, live) || (live && program.is_native_color()))
        return {};
    return { 1, {}, false };
}
} // namespace shader::usse
