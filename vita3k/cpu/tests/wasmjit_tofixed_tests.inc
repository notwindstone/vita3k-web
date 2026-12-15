// Vita3K emulator project
// SPDX-License-Identifier: GPL-2.0-or-later
// Included by wasmjit_backend_test.cpp after its shared CHECK/put helpers.
// Vector float-to-int VCVT (FPVectorToSignedFixed32/FPVectorToUnsignedFixed32)
// fixtures. The expectation is the ARM ARM FPToFixed (arm_fp_to_fixed.h,
// which quotes the pseudocode) under the standard FPSCR; the native helper
// implements it independently. Dynarmic's FPToFixed stays a second oracle
// that must agree except in the two divergences that header names (for
// binary32 lanes only UnsignedRoundsToZero can occur). Independent
// hand-pinned cases check zero-with-IOC for NaNs and inputs that round
// negative for unsigned results, zero-with-IXC for negative inputs that round
// to 0, saturation with IOC for overflow, and IXC for discarded fractions.
// FZ input flushing happens first: either sign of subnormal becomes zero
// with IDC only, even unsigned.
//
// The standard helper executes the A32 VCVT shapes (fpcr_controlled=false;
// TowardsZero for VCVT with 0..32 fraction bits, the other four modes for v8
// VCVT{A,N,P,M}) under ASIMDStandardValue() (FZ=1, DN=1; explicit rounding
// overrides RN). Controlled IR uses the extended helper.
// Mode fixtures vary live RMode/FZ/DN and match region keys to prove these
// bits cannot perturb the standard-FPSCR conversion.
#include <dynarmic/common/fp/op/FPToFixed.h>
#include <dynarmic/common/fp/rounding_mode.h>
namespace tofixed_tests {
namespace A32 = Dynarmic::A32;
namespace IR = Dynarmic::IR;
using Op = IR::Opcode;
using Value = IR::Value;
using Reason = vita3k::wasmjit::ExitReason;

IR::Block blank(uint32_t pc = code, uint32_t fpscr = 0) {
    const A32::LocationDescriptor here{pc, A32::PSR{0x10}, A32::FPSCR{fpscr}};
    const A32::LocationDescriptor next{pc + 4, A32::PSR{0x10}, A32::FPSCR{fpscr}};
    IR::Block block{here};
    block.SetEndLocation(next);
    block.SetTerminal(IR::Term::LinkBlock{next});
    block.CycleCount() = 1;
    return block;
}
Value append(IR::Block &block, Op op, std::initializer_list<Value> args = {}) {
    block.AppendNewInst(op, args);
    return Value{&block.back()};
}
Value read_q(IR::Block &block, unsigned q = 0) {
    return append(block, Op::A32GetVector, {Value{A32::ExtReg::Q0 + q}});
}
void write_q(IR::Block &block, Value value, unsigned q = 0) {
    append(block, Op::A32SetVector, {Value{A32::ExtReg::Q0 + q}, value});
}

JitState base_state() {
    JitState state{};
    // Stale helper scratch, as an earlier binary64 op leaves it: only the
    // words an operation's contract names may matter.
    std::fill_n(state.memory_value, 4, 0xdeadbeefu);
    for (unsigned r = 0; r < 15; ++r) state.regs[r] = 0xabc00000 + r;
    state.regs[15] = code;
    state.cpsr = 0x10;
    return state;
}

void run(const IR::Block &block, const JitState &initial, const JitState *expected) {
    const A32::LocationDescriptor at{block.Location()};
    for (bool region : {false, true}) {
        const auto bytes = region
            ? vita3k::wasmjit::emit_region({&block}, {{at.PC(), PSR_DISPATCH_MASK,
                at.CPSR().Value() & PSR_DISPATCH_MASK, 1}})
            : vita3k::wasmjit::emit_block(block);
        CHECK(!bytes.empty());
        const int slot = region
            ? vita3k_jit_install_region(bytes.data(), bytes.size(), checked_memory_read, checked_memory_write)
            : vita3k_jit_install(bytes.data(), bytes.size(), checked_memory_read, checked_memory_write);
        CHECK(slot >= 0);
        auto state = initial;
        const auto reason = static_cast<Reason>(region
            ? vita3k_jit_run(slot, reinterpret_cast<uintptr_t>(&state), 1)
            : vita3k_jit_call(slot, reinterpret_cast<uintptr_t>(&state)));
        CHECK(reason == (region ? Reason::Miss : Reason::Continue));
        if (expected) {
            for (unsigned i = 0; i < 64; ++i) {
                if (state.fpu[i] != expected->fpu[i])
                    std::fprintf(stderr, "tofixed region=%d word=%u got=%08x expected=%08x q0=%08x\n",
                        region, i, state.fpu[i], expected->fpu[i], initial.fpu[0]);
                CHECK(state.fpu[i] == expected->fpu[i]);
            }
            for (unsigned i = 0; i < 15; ++i) CHECK(state.regs[i] == expected->regs[i]);
            CHECK(state.fpscr == expected->fpscr);
        }
        if (region) vita3k_jit_release_region(slot);
        else vita3k_jit_release(slot);
    }
}

uint32_t oracle_tofixed(uint32_t lane, bool unsigned_, uint32_t &flags,
    Dynarmic::FP::RoundingMode rounding = Dynarmic::FP::RoundingMode::TowardsZero, unsigned fbits = 0) {
    const auto arm = arm_reference::fp_to_fixed(lane, false, fbits, unsigned_, static_cast<unsigned>(rounding), true);
    // Dynarmic, under the same standard FPSCR, may only differ where the
    // pseudocode rounds a negative lane to an unsigned 0.
    const auto fpcr = Dynarmic::FP::FPCR{0}.ASIMDStandardValue();
    Dynarmic::FP::FPSR fpsr{0};
    const uint64_t dynarmic = Dynarmic::FP::FPToFixed<uint32_t>(32, lane, fbits, unsigned_, fpcr, rounding, fpsr);
    const auto divergence = arm_reference::fp_to_fixed_divergence(arm, uint32_t(dynarmic), fpsr.Value() & 0x9f, unsigned_);
    CHECK(divergence == arm_reference::Divergence::None || divergence == arm_reference::Divergence::UnsignedRoundsToZero);
    flags = arm.flags;
    return arm.bits;
}

// These expectations call no oracle. In particular, FZ must replace the
// denormal IXC outcomes with IDC only.
void hand_cases() {
    struct Case { uint32_t lane, signed_result, signed_flags, unsigned_result, unsigned_flags; };
    const Case cases[] = {
        {0x00000000u, 0, 0x00u, 0, 0x00u}, // signed zeros convert exactly
        {0x80000000u, 0, 0x00u, 0, 0x00u},
        {0x00000001u, 0, 0x80u, 0, 0x80u}, // min subnormal: IDC, no IXC/UFC
        {0x80000001u, 0, 0x80u, 0, 0x80u}, // negative subnormal: no unsigned IOC
        {0x007fffffu, 0, 0x80u, 0, 0x80u}, // max subnormal still flushes
        {0x807fffffu, 0, 0x80u, 0, 0x80u},
        {0x00800000u, 0, 0x10u, 0, 0x10u}, // min normal does NOT flush: IXC
        {0x80800000u, 0, 0x10u, 0, 0x10u}, // negative min normal truncates to 0: IXC, not IOC
        {0x7fc12345u, 0, 0x01u, 0, 0x01u}, // qNaN -> integer zero + IOC
        {0xffc12345u, 0, 0x01u, 0, 0x01u}, // NaN sign/payload cannot survive conversion
        {0x7f812345u, 0, 0x01u, 0, 0x01u}, // sNaN -> integer zero + IOC
        {0xff812345u, 0, 0x01u, 0, 0x01u},
        {0x7f800000u, 0x7fffffffu, 0x01u, 0xffffffffu, 0x01u}, // +inf saturates
        {0xff800000u, 0x80000000u, 0x01u, 0, 0x01u}, // -inf saturates
        {0x3f800000u, 1, 0x00u, 1, 0x00u}, // +1 exact
        {0xbf800000u, 0xffffffffu, 0x00u, 0, 0x01u}, // -1 exact signed, unsigned IOC
        {0x3f7fffffu, 0, 0x10u, 0, 0x10u}, // truncate, never round to 1
        {0xbf7fffffu, 0, 0x10u, 0, 0x10u}, // -(1 - 2^-24) truncates to 0 unsigned too
        {0x3fc00000u, 1, 0x10u, 1, 0x10u}, // 1.5 -> 1 + IXC, regardless of RMode
        {0xbfc00000u, 0xffffffffu, 0x10u, 0, 0x01u}, // -1.5 -> -1, unsigned IOC only
        {0x4effffffu, 0x7fffff80u, 0x00u, 0x7fffff80u, 0x00u}, // last f32 below 2^31
        {0x4f000000u, 0x7fffffffu, 0x01u, 0x80000000u, 0x00u}, // +2^31 fits unsigned
        {0xcf000000u, 0x80000000u, 0x00u, 0, 0x01u}, // INT_MIN fits signed
        {0xcf000001u, 0x80000000u, 0x01u, 0, 0x01u}, // below INT_MIN saturates
        {0x4f7fffffu, 0x7fffffffu, 0x01u, 0xffffff00u, 0x00u}, // last f32 below 2^32
        {0x4f800000u, 0x7fffffffu, 0x01u, 0xffffffffu, 0x01u}, // 2^32 overflows both
        {0x7f7fffffu, 0x7fffffffu, 0x01u, 0xffffffffu, 0x01u}, // no OFC/IXC on saturation
        {0xff7fffffu, 0x80000000u, 0x01u, 0, 0x01u},
    };
    for (const auto &item : cases) {
        for (uint32_t operation : {6u, 7u}) {
            const bool unsigned_ = operation == 7;
            const uint32_t bits = unsigned_ ? item.unsigned_result : item.signed_result;
            const uint32_t flags = unsigned_ ? item.unsigned_flags : item.signed_flags;
            for (uint32_t mode = 0; mode < 16; ++mode) {
                const auto result = vita3k::wasmjit::fp64_arithmetic(
                    operation, item.lane, 0, (mode << 22) | 0xa8000004u);
                if (result.bits != bits || result.flags != flags)
                    std::fprintf(stderr, "tofixed hand op=%u mode=%x lane=%08x got=%08x/%02x want=%08x/%02x\n",
                        operation, mode, item.lane, uint32_t(result.bits), result.flags, bits, flags);
                CHECK(result.bits == bits);
                CHECK(result.flags == flags); // return only newly raised flags
            }
            for (uint32_t scr : {0u, 0x03c00000u}) {
                auto block = blank(code, scr);
                write_q(block, append(block, unsigned_ ? Op::FPVectorToUnsignedFixed32 : Op::FPVectorToSignedFixed32,
                    {read_q(block), Value{uint8_t(0)}, Value{uint8_t(3)}, Value{false}}), 1);
                auto state = base_state();
                state.fpscr = scr | 0xa8000004u; // retain NZCV/QC and preexisting OFC
                for (unsigned lane = 0; lane < 4; ++lane) state.fpu[lane] = item.lane;
                auto expected = state;
                for (unsigned lane = 0; lane < 4; ++lane) expected.fpu[4 + lane] = bits;
                expected.fpscr |= flags;
                run(block, state, &expected); // both matching-key modes must execute
            }
        }
    }
    std::puts("tofixed hand cases: FZ/IDC, NaNs, saturation, truncation and mode independence passed");
}

// Direct helper differential: sampled bit patterns, one lane at a time,
// against the same Dynarmic entry point the helper calls. Seed the sweep
// with NaN payloads, infinities, signed zeros, overflow boundaries at
// 2^31/2^32, INT_MIN and fractions alongside the independent cases above.
void helper_differential() {
    using vita3k::wasmjit::fp64_arithmetic;
    const uint32_t edges[] = {
        0x00000000u, 0x80000000u, // zeros
        0x7f800000u, 0xff800000u, // infinities
        0x7fc00000u, 0xffc00001u, 0x7f800001u, 0xff800001u, 0x7fffffffu, // NaN classes
        0x3f800000u, 0xbf800000u, // +/-1
        0x3f7fffffu, 0xbf7fffffu, // just below 1 (IXC, truncate to 0)
        0x3fc00000u, 0xbfc00000u, // +/-1.5 (IXC)
        0x4f000000u, 0xcf000000u, // +/-2^31 (signed boundary; +2^31 fits unsigned)
        0x4f000001u, 0xcf000001u,
        0x4f800000u, // 2^32 (both overflow)
        0xcf800000u, // -2^32
        0x7f7fffffu, // FLT_MAX
        0xff7fffffu, // -FLT_MAX
        0x00800000u, 0x80800000u, // smallest normals
        0x007fffffu, 0x807fffffu, // largest denormals
        0x00000001u, 0x80000001u, // smallest denormals
        0x3b800000u, // 1/16384 (Wwise-style gain fraction)
        0x42c80000u, 0xc2c80000u, // +/-100
        0x447a0000u, // 1000
    };
    uint32_t rng = 0x51ab3c7d;
    for (uint64_t iteration = 0; iteration < 1000000; ++iteration) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        const uint32_t lane = iteration < sizeof(edges) / sizeof(edges[0]) ? edges[iteration] : rng;
        for (uint32_t operation : {6u, 7u}) {
            const auto result = fp64_arithmetic(operation, lane, 0, 0);
            uint32_t oracle_flags = 0;
            const uint32_t oracle = oracle_tofixed(lane, operation == 7, oracle_flags);
            if (result.bits != oracle || result.flags != oracle_flags) {
                std::fprintf(stderr, "tofixed differential op=%u lane=%08x bits=%08x/%08x flags=%02x/%02x\n",
                    operation, lane, uint32_t(result.bits), oracle, result.flags, oracle_flags);
            }
            CHECK(result.bits == oracle);
            CHECK(result.flags == oracle_flags);
        }
    }
    // Operations 11/12 take the rounding mode in bits 0-7 and the fraction
    // bits in bits 8-15 of the low word of b (the high word is stale
    // scratch); ToOdd (5), more than 32 fraction bits and the first selector
    // past them must still reject.
    for (const auto &[operation, b] : {std::pair{11u, 5ull}, std::pair{12u, 0xffffffffull}, std::pair{11u, 3ull | 33 << 8},
             std::pair{12u, 3ull | 1 << 16}, std::pair{13u, 0ull}}) {
        const auto invalid = fp64_arithmetic(operation, 0x3fc00000u, b, 0);
        CHECK(invalid.bits == 0x7ff8000000000000ull && invalid.flags == 1);
    }
    rng = 0x51ab3c7d;
    for (uint64_t iteration = 0; iteration < 200000; ++iteration) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        const uint32_t lane = iteration < sizeof(edges) / sizeof(edges[0]) ? edges[iteration] : rng;
        const uint32_t fbits = iteration % 2 ? 0 : (rng >> 8) % 33;
        for (uint32_t operation : {11u, 12u}) for (uint32_t rounding = 0; rounding <= 4; ++rounding) {
            const auto result = fp64_arithmetic(operation, lane, rounding | fbits << 8 | uint64_t(rng) << 32, 0);
            uint32_t oracle_flags = 0;
            const uint32_t oracle = oracle_tofixed(lane, operation == 12, oracle_flags,
                static_cast<Dynarmic::FP::RoundingMode>(rounding), fbits);
            if (result.bits != oracle || result.flags != oracle_flags)
                std::fprintf(stderr, "tofixed differential op=%u lane=%08x rounding=%u fbits=%u bits=%08x/%08x flags=%02x/%02x\n",
                    operation, lane, rounding, fbits, uint32_t(result.bits), oracle, result.flags, oracle_flags);
            CHECK(result.bits == oracle && result.flags == oracle_flags);
        }
    }
    std::puts("tofixed helper differential: 1000000 patterns x 2 operations (+200000 x 2 x 5 rounding modes, "
              "fbits 0..32) passed");
    // Every sign and exponent with edge and random fractions: the lane
    // conversion is independent of the vendored FPToFixed.
    uint64_t swept = 0;
    for (uint32_t high = 0; high < 512; ++high)
        for (uint32_t fraction : {0u, 1u, 0x400000u, 0x7fffffu, 0x3fffffu, 0x000fffu}) {
            for (uint32_t operation : {6u, 7u}) {
                const uint32_t lane = high << 23 | fraction;
                const auto result = fp64_arithmetic(operation, lane, 0, 0);
                uint32_t oracle_flags = 0;
                const uint32_t oracle = oracle_tofixed(lane, operation == 7, oracle_flags);
                if (result.bits != oracle || result.flags != oracle_flags)
                    std::fprintf(stderr, "tofixed sweep op=%u lane=%08x bits=%08x/%08x flags=%02x/%02x\n",
                        operation, lane, uint32_t(result.bits), oracle, result.flags, oracle_flags);
                CHECK(result.bits == oracle && result.flags == oracle_flags);
                ++swept;
            }
        }
    std::printf("tofixed exponent sweep: %llu cases passed\n", static_cast<unsigned long long>(swept));
}

// Exhaustive input-class coverage through the emitted IR, both operations
// and both execution modes. Lanes carry distinct values per word to prove
// per-lane packing (a lane-0-only publish would fail lanes 1-3).
void ir_lanes() {
    struct Case { uint32_t lanes[4]; };
    std::vector<Case> cases;
    for (uint32_t exponent : {0u, 1u, 0x7du, 0x7eu, 0x7fu, 0x80u, 0x81u, 0xcdu, 0xceu, 0xcfu, 0xfdu, 0xfeu, 0xffu}) {
        for (uint32_t fraction : {0u, 1u, 0x3fffffu, 0x400000u, 0x400001u, 0x7fffffu}) {
            Case c;
            for (unsigned lane = 0; lane < 4; ++lane)
                c.lanes[lane] = (exponent << 23 | ((fraction ^ (lane * 0x101001u)) & 0x7fffffu)) | (lane & 1 ? 0x80000000u : 0u);
            cases.push_back(c);
        }
    }
    uint32_t rng = 0x1b873593;
    for (unsigned i = 0; i < 1000; ++i) {
        Case c;
        for (unsigned lane = 0; lane < 4; ++lane) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            c.lanes[lane] = rng;
        }
        cases.push_back(c);
    }
    for (size_t index = 0; index < cases.size(); ++index) {
        const auto &item = cases[index];
        // Fraction bits: none, and one more count per case (0..32).
        for (uint8_t fbits : {uint8_t(0), uint8_t(index % 33)})
        for (bool unsigned_ : {false, true}) for (uint8_t rounding = 0; rounding <= 4; ++rounding) {
            auto block = blank();
            const auto q0 = read_q(block);
            write_q(block, append(block, unsigned_ ? Op::FPVectorToUnsignedFixed32 : Op::FPVectorToSignedFixed32,
                {q0, Value{fbits}, Value{rounding}, Value{false}}), 1);
            JitState state = base_state();
            for (unsigned word = 0; word < 4; ++word)
                state.fpu[word] = item.lanes[word];
            JitState expected = state;
            uint32_t fpscr = 0;
            for (unsigned lane = 0; lane < 4; ++lane) {
                uint32_t flags = 0;
                expected.fpu[4 + lane] = oracle_tofixed(state.fpu[lane], unsigned_, flags,
                    static_cast<Dynarmic::FP::RoundingMode>(rounding), fbits);
                fpscr |= flags;
            }
            expected.fpscr = fpscr;
            run(block, state, &expected);
        }
    }
    std::printf("tofixed ir lanes: %zu cases x 2 fbits x 2 ops x 5 rounding modes x (block+region) passed\n", cases.size());
}

// Both control modes require fbits at most 32 and one of the five
// FPToFixed rounding modes (excluding ToOdd).
// Every other immediate combination rejects the block in both modes.
void immediate_guards() {
    const uint8_t fbits_values[] = {0, 1, 31, 32, 33};
    const uint8_t rounding_values[] = {0, 1, 2, 3, 4, 5};
    for (bool unsigned_ : {false, true}) {
        for (uint8_t fbits : fbits_values) {
            for (uint8_t rounding : rounding_values) {
                for (bool controlled : {false, true}) {
                    const bool accepted = fbits <= 32 && rounding <= 4;
                    auto block = blank();
                    const auto q0 = read_q(block);
                    write_q(block, append(block, unsigned_ ? Op::FPVectorToUnsignedFixed32 : Op::FPVectorToSignedFixed32,
                        {q0, Value{fbits}, Value{rounding}, Value{controlled}}), 1);
                    const A32::LocationDescriptor at{block.Location()};
                    for (bool region : {false, true}) {
                        const auto bytes = region
                            ? vita3k::wasmjit::emit_region({&block}, {{at.PC(), PSR_DISPATCH_MASK,
                                at.CPSR().Value() & PSR_DISPATCH_MASK, 1}})
                            : vita3k::wasmjit::emit_block(block);
                        if (!accepted) {
                            // Static-shape rejection happens at translation:
                            // the emitter returns no bytes at all.
                            CHECK(bytes.empty());
                            continue;
                        }
                        CHECK(!bytes.empty());
                        const int slot = region
                            ? vita3k_jit_install_region(bytes.data(), bytes.size(), checked_memory_read, checked_memory_write)
                            : vita3k_jit_install(bytes.data(), bytes.size(), checked_memory_read, checked_memory_write);
                        CHECK(slot >= 0);
                        JitState state = base_state();
                        for (unsigned word = 0; word < 4; ++word)
                            state.fpu[word] = 0x40400040u + word;
                        const auto reason = static_cast<Reason>(region
                            ? vita3k_jit_run(slot, reinterpret_cast<uintptr_t>(&state), 1)
                            : vita3k_jit_call(slot, reinterpret_cast<uintptr_t>(&state)));
                        CHECK(reason == (region ? Reason::Miss : Reason::Continue));
                        if (region) vita3k_jit_release_region(slot);
                        else vita3k_jit_release(slot);
                    }
                }
            }
        }
    }
    std::puts("tofixed immediate guards: fbits<=32/non-ToOdd in both control modes");
}

// The conversion runs under the standard FPSCR value regardless of the live
// FPSCR: RMode, FZ and DN cannot perturb it when fpcr_controlled=false, so
// block mode still executes with identical results. Only live exception
// enables must be clear (the shared helper convention).
void scr_guards() {
    // 0x200 (bit 9) is an exception enable, not a mode bit: it belongs with
    // the trap group below, which must bail in both modes.
    for (uint32_t scr : {0x00400000u, 0x00800000u, 0x00c00000u, 0x01000000u, 0x02000000u}) {
        auto block = blank();
        write_q(block, append(block, Op::FPVectorToUnsignedFixed32,
            {read_q(block), Value{uint8_t(0)}, Value{uint8_t(3)}, Value{false}}), 1);
        JitState state = base_state();
        state.fpscr = scr;
        // Exact small integers: the conversion raises no cumulative flags.
        for (unsigned word = 0; word < 4; ++word)
            state.fpu[word] = 0x40400000u + 0x00400000u * word; // 3.0, 4.0, 6.0, 8.0
        // Oracle: the standard-FPSCR conversion, identical for every live FPSCR.
        JitState expected = state;
        for (unsigned lane = 0; lane < 4; ++lane) {
            uint32_t flags = 0;
            expected.fpu[4 + lane] = oracle_tofixed(state.fpu[lane], true, flags);
            CHECK(flags == 0); // exact small integers raise no cumulative flags
        }
        // Block mode executes: RMode/FZ/DN cannot perturb the conversion.
        {
            const auto bytes = vita3k::wasmjit::emit_block(block);
            CHECK(!bytes.empty());
            const int slot = vita3k_jit_install(bytes.data(), bytes.size(), checked_memory_read, checked_memory_write);
            CHECK(slot >= 0);
            auto actual = state;
            CHECK(static_cast<Reason>(vita3k_jit_call(slot, reinterpret_cast<uintptr_t>(&actual))) == Reason::Continue);
            for (unsigned i = 0; i < 64; ++i) CHECK(actual.fpu[i] == expected.fpu[i]);
            CHECK(actual.fpscr == expected.fpscr);
            vita3k_jit_release(slot);
        }
        // Region mode Misses cleanly: FPSCR mode bits are part of the
        // block's translation key, so the dispatch leaf refuses entry with
        // zero architectural writes and the host re-dispatches. The
        // block-mode half above proves the emitter itself ignores the mode
        // bits per fpcr_controlled=false.
        {
            const A32::LocationDescriptor at{block.Location()};
            const auto bytes = vita3k::wasmjit::emit_region({&block}, {{at.PC(), PSR_DISPATCH_MASK,
                at.CPSR().Value() & PSR_DISPATCH_MASK, 1}});
            CHECK(!bytes.empty());
            const int slot = vita3k_jit_install_region(bytes.data(), bytes.size(), checked_memory_read, checked_memory_write);
            CHECK(slot >= 0);
            auto actual = state;
            CHECK(static_cast<Reason>(vita3k_jit_run(slot, reinterpret_cast<uintptr_t>(&actual), 1)) == Reason::Miss);
            CHECK(actual.fpscr == state.fpscr);
            CHECK(actual.cpsr == state.cpsr);
            for (unsigned i = 0; i < 64; ++i) CHECK(actual.fpu[i] == state.fpu[i]);
            for (unsigned i = 0; i < 15; ++i) CHECK(actual.regs[i] == state.regs[i]);
            vita3k_jit_release_region(slot);
        }
    }
    std::puts("tofixed SCR guards: RMode/FZ/DN do not perturb standard-FPSCR conversions (block runs, region clean-Misses)");

    // Trap enables are live state: every enable must reject before any write.
    auto block = blank();
    write_q(block, append(block, Op::FPVectorToSignedFixed32,
        {read_q(block), Value{uint8_t(0)}, Value{uint8_t(3)}, Value{false}}), 1);
    const A32::LocationDescriptor at{block.Location()};
    for (bool region : {false, true}) {
        const auto bytes = region
            ? vita3k::wasmjit::emit_region({&block}, {{at.PC(), PSR_DISPATCH_MASK,
                at.CPSR().Value() & PSR_DISPATCH_MASK, 1}})
            : vita3k::wasmjit::emit_block(block);
        CHECK(!bytes.empty());
        const int slot = region
            ? vita3k_jit_install_region(bytes.data(), bytes.size(), checked_memory_read, checked_memory_write)
            : vita3k_jit_install(bytes.data(), bytes.size(), checked_memory_read, checked_memory_write);
        CHECK(slot >= 0);
        for (uint32_t trap : {0x100u, 0x200u, 0x400u, 0x800u, 0x1000u, 0x8000u}) {
            JitState state = base_state();
            state.fpscr = trap;
            const auto initial = state;
            const auto reason = static_cast<Reason>(region
                ? vita3k_jit_run(slot, reinterpret_cast<uintptr_t>(&state), 1)
                : vita3k_jit_call(slot, reinterpret_cast<uintptr_t>(&state)));
            CHECK(reason == Reason::Unsupported);
            CHECK(state.fpscr == initial.fpscr);
            CHECK(state.cpsr == initial.cpsr);
            for (unsigned i = 0; i < 64; ++i) CHECK(state.fpu[i] == initial.fpu[i]);
            for (unsigned i = 0; i < 15; ++i) CHECK(state.regs[i] == initial.regs[i]);
        }
        if (region) vita3k_jit_release_region(slot);
        else vita3k_jit_release(slot);
    }
    std::puts("tofixed SCR guards: rejected exception-enable blocks");
}

// The exact shape Limbo executes at PC=811b001e (Thumb-2 VCVT.f32.u32 in the
// Wwise bank loader), to prove the rejected block now compiles and runs.
void limbo_shape() {
    auto block = blank();
    const auto q0 = read_q(block);
    write_q(block, append(block, Op::FPVectorToUnsignedFixed32,
        {q0, Value{uint8_t(0)}, Value{uint8_t(3)}, Value{false}}), 1);
    JitState state = base_state();
    state.fpu[0] = 0x3b800000u; // 1/16384: Wwise-style fractional gain
    state.fpu[1] = 0x447a0000u; // 1000.0
    state.fpu[2] = 0x4f000000u; // 2^31: exactly representable unsigned, no IOC
    state.fpu[3] = 0xbf800000u; // -1.0: unsigned invalid, zero with IOC
    JitState expected = state;
    uint32_t fpscr = 0;
    for (unsigned lane = 0; lane < 4; ++lane) {
        uint32_t flags = 0;
        expected.fpu[4 + lane] = oracle_tofixed(state.fpu[lane], true, flags);
        fpscr |= flags;
    }
    expected.fpscr = fpscr;
    run(block, state, &expected);
    std::puts("tofixed limbo shape: PC=811b001e VCVT pattern passed");
}

// VCVT{A,N,P,M}.S32/U32.F32 (v8, vector): hand-derived per-mode results,
// through the ARM/Thumb translator and the production JIT.
void guest_rounding(MemState &mem) {
    CPUState parent{};
    parent.mem = &mem;
    WasmJitCPU jit(&parent, 0);
    jit.set_instruction_budget(16);
    const uint32_t lanes[4] = {0x3fc00000u, 0xc0200000u, 0x3f000000u, 0xbe800000u}; // 1.5, -2.5, 0.5, -0.25
    const uint32_t by_mode[4][4] = {
        {2, 0xfffffffdu, 1, 0}, // A: nearest, ties away
        {2, 0xfffffffeu, 0, 0}, // N: nearest, ties even
        {2, 0xfffffffeu, 1, 0}, // P: towards +inf
        {1, 0xfffffffdu, 0, 0xffffffffu}, // M: towards -inf
    };
    unsigned count = 0;
    for (bool region : {false, true}) for (bool thumb : {false, true}) for (unsigned rm = 0; rm < 4; ++rm)
        for (bool is_unsigned : {false, true}) {
            jit.set_region_mode(region);
            // VCVT<rm>.<S|U>32.F32 q1, q2
            const uint32_t opcode = 0xf3bb2044u | (rm << 8) | (is_unsigned ? 0x80u : 0);
            if (thumb) put_thumb(mem, jit, {vector_tests::thumb_word(opcode), 0xbf00df00u});
            else put(mem, jit, {opcode, 0xef000000u});
            auto before = jit.save_context();
            for (unsigned lane = 0; lane < 4; ++lane) {
                before.fpu_registers[8 + lane] = std::bit_cast<float>(lanes[lane]);
                before.fpu_registers[4 + lane] = std::bit_cast<float>(0x5a5a5a5au);
            }
            before.fpscr = 0x90000080u;
            before.cpsr = 0x10 | (thumb ? 0x20 : 0);
            jit.load_context(before);
            if (jit.run() != 0) {
                std::fprintf(stderr, "vector vcvt rounding guest failed: %08x: %s\n", opcode, jit.get_last_error().c_str());
                CHECK(false);
            }
            const auto after = jit.save_context();
            uint32_t flags = 0x10;
            for (unsigned lane = 0; lane < 4; ++lane) {
                // Rounded first: only a negative rounded value is invalid
                // unsigned (-0.25 is 0 with IXC except towards -inf).
                const bool invalid = is_unsigned && int32_t(by_mode[rm][lane]) < 0;
                if (invalid) flags |= 1;
                const uint32_t want = invalid ? 0 : by_mode[rm][lane];
                CHECK(std::bit_cast<uint32_t>(after.fpu_registers[4 + lane]) == want);
                CHECK(std::bit_cast<uint32_t>(after.fpu_registers[8 + lane]) == lanes[lane]);
            }
            CHECK(after.fpscr == (before.fpscr | flags));
            ++count;
        }
    std::printf("tofixed vector VCVT{A,N,P,M}: %u guest cases passed\n", count);
}

// Fixed-point VCVT.S32/U32.F32 q1, q2, #16 (Advanced SIMD, towards zero),
// through the ARM/Thumb translator. Hand-derived results.
void guest_fixed_point(MemState &mem) {
    CPUState parent{};
    parent.mem = &mem;
    WasmJitCPU jit(&parent, 0);
    jit.set_instruction_budget(16);
    // 1.5, -2.5, -2^-20 (-1/16 of a unit: 0 with IXC even unsigned), 2^15
    // (2^31 units: signed saturates, unsigned fits).
    const uint32_t lanes[4] = {0x3fc00000u, 0xc0200000u, 0xb5800000u, 0x47000000u};
    const uint32_t results[2][4] = {{0x00018000u, 0xfffd8000u, 0, 0x7fffffffu}, {0x00018000u, 0, 0, 0x80000000u}};
    unsigned count = 0;
    for (bool region : {false, true}) for (bool thumb : {false, true}) for (bool is_unsigned : {false, true}) {
        jit.set_region_mode(region);
        const uint32_t opcode = is_unsigned ? 0xf3b02f54u : 0xf2b02f54u;
        if (thumb) put_thumb(mem, jit, {vector_tests::thumb_word(opcode), 0xbf00df00u});
        else put(mem, jit, {opcode, 0xef000000u});
        auto before = jit.save_context();
        for (unsigned lane = 0; lane < 4; ++lane) {
            before.fpu_registers[8 + lane] = std::bit_cast<float>(lanes[lane]);
            before.fpu_registers[4 + lane] = std::bit_cast<float>(0x5a5a5a5au);
        }
        before.fpscr = 0x90000080u;
        before.cpsr = 0x10 | (thumb ? 0x20 : 0);
        jit.load_context(before);
        if (jit.run() != 0) {
            std::fprintf(stderr, "vector vcvt fixed guest failed: %08x: %s\n", opcode, jit.get_last_error().c_str());
            CHECK(false);
        }
        const auto after = jit.save_context();
        for (unsigned lane = 0; lane < 4; ++lane)
            CHECK(std::bit_cast<uint32_t>(after.fpu_registers[4 + lane]) == results[is_unsigned][lane]);
        CHECK(after.fpscr == (before.fpscr | 0x11));
        ++count;
    }
    std::printf("tofixed vector VCVT #16: %u guest cases passed\n", count);
}

inline void run() {
    hand_cases();
    helper_differential();
    ir_lanes();
    immediate_guards();
    scr_guards();
    limbo_shape();
}

} // namespace tofixed_tests
