// AOT module equivalence (vita3k/cpu/src/wasmjit/AOT.md).
//
// A small Thumb-2 program (calls, returns through BX LR and POP {PC}, a loop,
// an IT block, a tail jump, loads and stores) runs on the interpreter oracle,
// on the lazy region JIT and on an AOT module built from the same guest
// memory. Final registers, the full CPSR and FPSCR, memory and instruction
// counts must agree, including when the AOT run is cut into tiny scheduler
// slices so every re-entry goes through the lookup table into the middle of a
// function.
#include "../src/wasm_jit_cpu.cpp"
#include <cpu/impl/interpreter_cpu.h>
#include <kernel/relocation.h>
#include <dynarmic/common/fp/op.h>
#include <dynarmic/common/fp/fpcr.h>
#include <dynarmic/common/fp/fpsr.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <vector>

namespace {
unsigned checks = 0;
#define CHECK(expr) do { ++checks; if (!(expr)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); std::abort(); } } while (false)

constexpr uint32_t kCode = 0x81000000, kData = 0x81010000, kStack = 0x81020000;
constexpr uint32_t kStackTop = kStack + 0x1000;
// arm-vita-eabi-as -mcpu=cortex-a9 of:
//   main:     push {r4,r5,lr}; movs r4,#0; movs r5,#0
//   loop:     mov r0,r4; bl square
//             cmp r4,#50; itt gt; addgt r0,r0,#1; addgt r5,r5,#3
//             ldr r1,=0x81010000; lsls r2,r4,#2; str r0,[r1,r2]
//             adds r4,#1; cmp r4,#100; blt loop
//             bl sum; mov r4,r0; movs r0,#7; bl classify
//             add r0,r0,r5; add r0,r0,r4; pop {r4,r5,lr}; b done
//   square:   muls r0,r0; bx lr
//   sum:      push {r4,lr}; ldr r1,=0x81010000; movs r0,#0; movs r2,#0
//   1:        ldr.w r3,[r1,r2,lsl #2]; adds r0,r0,r3; adds r2,#1; cmp r2,#100; bne 1b
//             pop {r4,pc}
//   classify: cmp r0,#5; ite gt; movgt r1,#1; movle r1,#2
//             add.w r0,r0,r1,lsl #4; b tail
//   tail:     adds r0,#3; bx lr
//   done:     svc #0
//             .ltorg (0x81010000)
// The ITT block inside the loop is a conditional block entered with IT != 0
// whose end mode differs from its entry mode: exits right after it must
// publish IT = 0 (see Emitter::location_member).
constexpr uint8_t kProgram[] = {
    0x30, 0xb5, 0x00, 0x24, 0x00, 0x25, 0x20, 0x46, 0x00, 0xf0, 0x15, 0xf8,
    0x32, 0x2c, 0xc4, 0xbf, 0x01, 0x30, 0x03, 0x35, 0x13, 0x49, 0xa2, 0x00,
    0x88, 0x50, 0x01, 0x34, 0x64, 0x2c, 0xf2, 0xdb, 0x00, 0xf0, 0x0b, 0xf8,
    0x04, 0x46, 0x07, 0x20, 0x00, 0xf0, 0x12, 0xf8, 0x28, 0x44, 0x20, 0x44,
    0xbd, 0xe8, 0x30, 0x40, 0x15, 0xe0, 0x40, 0x43, 0x70, 0x47, 0x10, 0xb5,
    0x09, 0x49, 0x00, 0x20, 0x00, 0x22, 0x51, 0xf8, 0x22, 0x30, 0xc0, 0x18,
    0x01, 0x32, 0x64, 0x2a, 0xf9, 0xd1, 0x10, 0xbd, 0x05, 0x28, 0xcc, 0xbf,
    0x01, 0x21, 0x02, 0x21, 0x00, 0xeb, 0x01, 0x10, 0xff, 0xe7, 0x03, 0x30,
    0x70, 0x47, 0x00, 0xdf, 0x00, 0x00, 0x01, 0x81,
};
constexpr uint32_t kDone = kCode + 0x62;
// A second AOT range (Thumb): movs r0,#7; itttt ne; movne r1,#1;
// movne r2,#2; udfne #0; nopne. The UDF block translates
// (A32ExceptionRaised) and must fail at run time exactly like the lazy JIT,
// with the UDF's own ITSTATE (0x1c) published.
constexpr uint32_t kTrap = 0x81050000;
constexpr uint8_t kTrapProgram[] = {0x07, 0x20, 0x1f, 0xbf, 0x01, 0x21, 0x02, 0x22, 0x00, 0xde, 0x00, 0xbf};
constexpr uint32_t kTrapUdf = kTrap + 8, kTrapCpsr = 0x30 | (0x1cu << 8);
// classify(7) + 3 * 49 + sum(i*i + (i > 50)) for i < 100
constexpr uint32_t kResult = 26 + 147 + 328350 + 49;

// Non-default entry state the program never writes: the Q flag, GE bits and
// user mode in the CPSR, and FPSCR NZCV plus every cumulative exception flag.
// None of these is part of the location key (IT, T, E and the FPSCR mode are),
// so the AOT lookup still matches, and every run must hand them back as-is.
constexpr uint32_t kEntryCpsr = (1u << 27) | (0x5u << 16) | 0x20 | 0x10;
constexpr uint32_t kEntryFpscr = 0xa0000000u | 0x9f;

constexpr uint32_t kVector = 0x81060000;
constexpr uint32_t kVectorProgram[] = {
    0xf3bb4740, 0xf3bb67c0, // vcvt.s32.f32 q2,q0; vcvt.u32.f32 q3,q0
    0xf3bb8540, 0xf200af52, // vrecpe.f32 q4,q0; vrecps.f32 q5,q0,q1
    0xf3bbc5c0, 0xf220ef52, // vrsqrte.f32 q6,q0; vrsqrts.f32 q7,q0,q1
    0xef000000, // svc #0
};
constexpr uint32_t kUnsigned = kVector + sizeof(kVectorProgram);
constexpr uint32_t kUnsignedProgram[] = {kVectorProgram[1], 0xef000000}; // vcvt.u32.f32 q3,q0; svc #0
constexpr uint32_t kStore = kUnsigned + sizeof(kUnsignedProgram);
constexpr uint32_t kStoreProgram[] = {0xe5832000, 0xef000000}; // str r2,[r3]; svc #0

constexpr uint32_t kMulti = kStore + sizeof(kStoreProgram);
constexpr uint32_t kMultiProgram[] = {
    0xe8830007, 0xef000000, // stmia r3,{r0-r2}
    0xe1c300f0, 0xef000000, // strd r0,r1,[r3]
    0xe5830000, 0xe1a03004, 0xe5831004, 0xef000000, // str; mov r3,r4; str
    0xe9030007, 0xef000000, // stmdb r3,{r0-r2}
    0xe5030008, 0xe5832000, 0xe5831ffc, 0xef000000, // str at r3-8, r3, r3+4092
};
constexpr uint32_t kSwitch = 0x81080000;

constexpr uint32_t kStubs = kVector + 0x100;
constexpr uint32_t kPartialStubs = kStubs + 32;
constexpr uint32_t kStub[] = {0xef000000, 0xe1a0f00e, vita3k::wasmjit::kGetTlsAddrNid};

constexpr uint32_t kEdges = kVector + 0x200;
constexpr uint32_t kEdgeProgram[] = {
    0xeb000006, 0xe12fff1e, 0xeb000000, 0xe12fff1e, // BL veneer / BL plain
    0xe3a0304d, 0xe12fff15, 0xeee10a10, 0xe12fff1e, // MOV r3,#77 / VMSR FPSCR,r0
    0xe300c241, 0xe348c106, 0xe12fff1c, 0, // MOVW/MOVT r12,0x81060241 / BX r12
    0, 0, 0, 0,
    0xdf04, 0, 0, 0, // Thumb destination
    0xe806f000, 0xdf05, 0, 0, // Thumb BLX TLS / SVC 5
    0xef000000, 0xe1a0f00e, vita3k::wasmjit::kGetTlsAddrNid, 0,
    0xeb000002, 0xef000006, 0, 0, // ARM BL lock / SVC 6
    0xef000000, 0xe1a0f00e, vita3k::wasmjit::kInlineMutexLockNid, 0,
    0xef000007, 0xef000008, 0, 0, 0xef000007, 0, 0, 0, 0xef000007, 0, 0, 0,
    0x1affffd2, 0xeaffffd5, // BNE plain / B veneer
    0xe802f000, 0xdf09, // Thumb BLX veneer / SVC 9
    0xe300c2e0, 0xe348c106, 0xe12fff1c, 0, // MOVW/MOVT r12,0x810602e0 / BX r12
    0xef00000a, 0, 0, 0, // ARM destination
    0xeb000002, 0xef00000b, 0, 0, // ARM BL unlock / SVC 11
    0xef000000, 0xe1a0f00e, vita3k::wasmjit::kInlineMutexUnlockNid, 0,
    0xefbef7ff, 0xdf0c, // Thumb BLX memcpy / SVC 12
};

struct Fixture {
    MemState mem{};
    Fixture() {
        CHECK(init(mem, true));
        CHECK(alloc_at(mem, kCode, 0x1000, "aot-code") == kCode);
        CHECK(alloc_at(mem, kData, 0x3000, "aot-data") == kData);
        CHECK(alloc_at(mem, kStack, 0x1000, "aot-stack") == kStack);
        CHECK(mem_write(mem, kCode, kProgram, sizeof(kProgram)));
        CHECK(mem_set_permissions(mem, kCode, 0x1000, MemPerm::ReadExecute));
        CHECK(alloc_at(mem, kTrap, 0x1000, "aot-trap") == kTrap);
        CHECK(mem_write(mem, kTrap, kTrapProgram, sizeof(kTrapProgram)));
        CHECK(mem_set_permissions(mem, kTrap, 0x1000, MemPerm::ReadExecute));
        CHECK(alloc_at(mem, kVector, 0x1000, "aot-vector") == kVector);
        CHECK(mem_write(mem, kVector, kVectorProgram, sizeof(kVectorProgram)));
        CHECK(mem_write(mem, kEdges, kEdgeProgram, sizeof(kEdgeProgram)));
        CHECK(mem_write(mem, kUnsigned, kUnsignedProgram, sizeof(kUnsignedProgram)));
        CHECK(mem_write(mem, kStore, kStoreProgram, sizeof(kStoreProgram)));
        CHECK(mem_write(mem, kMulti, kMultiProgram, sizeof(kMultiProgram)));
        for (auto pc : {kStubs, kStubs + 16, kPartialStubs, kPartialStubs + 16})
            CHECK(mem_write(mem, pc, kStub, sizeof(kStub)));
        CHECK(mem_set_permissions(mem, kVector, 0x1000, MemPerm::ReadExecute));
    }
    ~Fixture() { deinit_mem(mem); }
};

struct Final {
    std::array<uint32_t, 16> regs{};
    uint32_t cpsr = 0, fpscr = 0; // full architectural words
    std::array<uint32_t, 100> table{};
    uint64_t executed = 0;
};

template <typename Cpu>
void reset(Cpu &cpu, MemState &mem) {
    for (unsigned r = 0; r < 16; ++r)
        cpu.set_reg(r, 0x1000 + r);
    cpu.set_sp(kStackTop);
    cpu.set_lr(0xdeadbeef);
    cpu.set_pc(kCode);
    cpu.set_cpsr(kEntryCpsr);
    cpu.set_fpscr(kEntryFpscr);
    std::array<uint32_t, 100> zero{};
    CHECK(mem_write(mem, kData, zero.data(), sizeof(zero)));
}

template <typename Cpu>
Final capture(Cpu &cpu, MemState &mem, uint64_t executed) {
    Final out;
    for (unsigned r = 0; r < 16; ++r)
        out.regs[r] = cpu.get_reg(r);
    out.cpsr = cpu.get_cpsr();
    out.fpscr = cpu.get_fpscr();
    CHECK(mem_read(mem, kData, out.table.data(), sizeof(out.table)));
    out.executed = executed;
    return out;
}

void check_same(const Final &a, const Final &b) {
    for (unsigned r = 0; r < 16; ++r) {
        if (a.regs[r] != b.regs[r])
            std::fprintf(stderr, "r%u: %08x vs %08x\n", r, a.regs[r], b.regs[r]);
        CHECK(a.regs[r] == b.regs[r]);
    }
    if (a.cpsr != b.cpsr || a.fpscr != b.fpscr)
        std::fprintf(stderr, "cpsr %08x vs %08x, fpscr %08x vs %08x\n", a.cpsr, b.cpsr, a.fpscr, b.fpscr);
    CHECK(a.cpsr == b.cpsr);
    CHECK(a.fpscr == b.fpscr);
    CHECK(a.table == b.table);
    CHECK(a.executed == b.executed);
}

Final run_interpreter() {
    Fixture fixture;
    CPUState parent{};
    parent.mem = &fixture.mem;
    InterpreterCPU cpu(&parent, 0);
    reset(cpu, fixture.mem);
    parent.svc_called = false;
    CHECK(cpu.run() == 0 && parent.svc_called);
    CHECK(cpu.get_pc() == kDone + 2);
    const Final out = capture(cpu, fixture.mem, cpu.instructions_executed());
    CHECK(out.regs[0] == kResult && out.regs[5] == 0x1005); // main restores r4/r5
    CHECK((out.cpsr & 0x0fffffffu) == kEntryCpsr && out.fpscr == kEntryFpscr);
    for (uint32_t i = 0; i < 100; ++i)
        CHECK(out.table[i] == i * i + (i > 50));
    return out;
}

// Drives run() or scheduler slices until the terminating SVC.
void run_to_svc(WasmJitCPU &cpu, CPUState &parent, uint64_t slice) {
    parent.svc_called = false;
    if (!slice) {
        CHECK(cpu.run() == 0 && parent.svc_called);
        return;
    }
    for (unsigned slices = 0;; ++slices) {
        const int rc = cpu.run_slice(slice);
        if (rc == 0 && parent.svc_called)
            return;
        CHECK(rc == WasmJitCPU::slice_yield);
        CHECK(slices < 1000000);
    }
}

// Lazy region JIT; small slices exit at every chained edge, which is where a
// stale IT state would be published.
Final run_lazy(uint64_t slice) {
    Fixture fixture;
    CPUState parent{};
    parent.mem = &fixture.mem;
    WasmJitCPU cpu(&parent, 0);
    cpu.set_region_mode(true);
    reset(cpu, fixture.mem);
    run_to_svc(cpu, parent, slice);
    return capture(cpu, fixture.mem, cpu.instructions_executed());
}

EM_JS(void, aot_test_supply, (const uint8_t *bytes, size_t length), {
    Module['vita3kAotModule'] = bytes
        ? new WebAssembly.Module(Module["vita3kHostBytes"](bytes, Number(length)).slice()) : undefined;
});

bool expect_bulk_libc(const MemState &mem) {
    const auto *exact = std::getenv("VITA3K_AOT_EXACT_LIBC");
    return mem.direct_host_memory && !std::getenv("VITA3K_AOT_CHECKED_MEMORY")
        && !(exact && std::strcmp(exact, "1") == 0) && !aot_diff_every();
}

// Builds the module once from a fixture's memory; the loaded module is
// process-wide, so later fixtures must map identical code at the same place.
void build_and_load() {
    Fixture fixture;
    WasmJitCPU::AotBuildSpec spec;
    constexpr uint32_t switch_bytes = 8192;
    CHECK(alloc_at(fixture.mem, kSwitch, switch_bytes, "switches") == kSwitch);
    const auto table = [&](uint32_t pc, bool half, const std::vector<uint8_t> &bytes,
                           std::initializer_list<uint16_t> prefix = {0xbf00, 0xbf00}, bool sweep = false) {
        std::array<uint16_t, 200> program;
        program.fill(0x4770); // bx lr keeps each case independent of its neighbours
        auto next = std::copy(prefix.begin(), prefix.end(), program.data());
        *next++ = 0xe8df;
        *next++ = half ? 0xf010 : 0xf000;
        std::memcpy(next, bytes.data(), bytes.size());
        CHECK(mem_write(fixture.mem, pc, program.data(), sizeof(program)));
        spec.code.push_back({pc, sizeof(program)});
        if (!sweep)
            spec.function_roots.push_back(WasmJitCPU::aot_location(pc | 1));
        return pc + uint32_t(next - program.data()) * 2;
    };
    std::vector<uint8_t> odd(25, 13);
    odd.back() = 14;
    odd.push_back(0);
    table(kSwitch, false, odd);
    table(kSwitch + 512, false, {4, 5, 4, 4, 4, 0, 0, 0}, {0xbf00, 0x2809}); // unrelated CMP r0,#9
    table(kSwitch + 1024, true, {4, 0, 5, 0, 4, 0, 0, 0});
    // BX LR followed by PUSH {r4,lr} looks like a sweep root inside the table.
    std::vector<uint8_t> mimic(32, 16);
    mimic[0] = 0x70;
    mimic[1] = 0x47;
    mimic[3] = 0xb5;
    table(kSwitch + 1536, false, mimic);
    table(kSwitch + 2048, false, {4, 5, 0, 4, 4, 4, 4, 4}, {0xbf00, 0x2807});
    table(kSwitch + 2560, false, {4, 5, 4, 4, 4, 0, 0, 1});
    table(kSwitch + 3072, false, mimic, {0xbf00, 0x2801}); // unrelated CMP r0,#1
    table(kSwitch + 3584 - 4, false, mimic, {0xbf00, 0x4770, 0xb510, 0xbf00}, true);
    // MOV r0,r1 after CMP r0,#1 and BHI overwrites the guarded index.
    const std::initializer_list<uint16_t> clobber{0x2801, 0xd814, 0x4608, 0xbf00};
    const auto tbb = table(kSwitch + 4096, false, mimic, clobber);
    // TBH reads the same BX LR and PUSH bytes as two distant case offsets.
    auto half_mimic = mimic;
    for (size_t i = 5; i < half_mimic.size(); i += 2)
        half_mimic[i] = 0;
    const auto tbh = table(kSwitch + 4608, true, half_mimic, clobber);
    for (auto offset : {0x4770u, 0xb510u}) {
        const auto target = tbh + 2 * offset;
        const auto page = target & ~4095u;
        const uint16_t ret = 0x4770;
        CHECK(alloc_at(fixture.mem, page, 4096, "tbh-case") == page);
        CHECK(mem_write(fixture.mem, target, &ret, sizeof(ret)));
        CHECK(mem_set_permissions(fixture.mem, page, 4096, MemPerm::ReadExecute));
        spec.code.push_back({target, sizeof(ret)});
    }
    // NOP; BX LR; PUSH {r4,lr}; BL leaf; POP {r4,pc}; leaf: TBB [pc,r0].
    const auto leaf = table(kSwitch + 5120, false, mimic,
        {0xbf00, 0x4770, 0xb510, 0xf000, 0xf801, 0xbd10}, true);
    // A real bound permits a gap before the first case. Test both narrow
    // and wide guards, and an odd count followed by a nonzero fourth entry.
    const auto guarded = [&](uint32_t pc, uint16_t first, uint16_t second, uint16_t branch, uint16_t entries, uint16_t tail) {
        const uint16_t code[]{0xbf00, first, second, branch, 0xe8df, 0xf000, entries, tail,
            0x4770, 0x4770, 0x4770, 0x4770, 0x4770};
        CHECK(mem_write(fixture.mem, pc, code, sizeof(code)));
        spec.code.push_back({pc, sizeof(code)});
        spec.function_roots.push_back(WasmJitCPU::aot_location(pc | 1));
    };
    guarded(kSwitch + 400, 0xbf00, 0x2802, 0xd207, 0x0504, 0); // BCS
    guarded(kSwitch + 432, 0x2801, 0xf200, 0x8008, 0x0504, 0); // BHI.W
    guarded(kSwitch + 464, 0xbf00, 0x2802, 0xdc07, 0x0303, 0x0203); // BGT
    guarded(kSwitch + 5520, 0xf1b0, 0x0f01, 0xd807, 0x0504, 0); // CMP.W; BHI
    constexpr uint32_t partial = kSwitch + 4000, adjacent = partial + 16;
    constexpr uint32_t moves[] = {0xe3a00001, 0xe3a01002, 0xef000000};
    CHECK(mem_write(fixture.mem, partial, moves, sizeof(moves)));
    // MOV and SVC form one block across the two verified words.
    CHECK(mem_write(fixture.mem, adjacent, moves + 1, 2 * sizeof(uint32_t)));
    spec.code.push_back({partial, 4});
    spec.code.push_back({adjacent, 4});
    spec.code.push_back({adjacent + 4, 4});
    spec.function_roots.push_back(WasmJitCPU::aot_location(partial));
    spec.function_roots.push_back(WasmJitCPU::aot_location(adjacent));
    CHECK(mem_set_permissions(fixture.mem, kSwitch, switch_bytes, MemPerm::ReadExecute));
    spec.code.push_back({kCode, sizeof(kProgram) & ~1u});
    spec.function_roots.push_back(WasmJitCPU::aot_location(kCode | 1));
    spec.code.push_back({kTrap, sizeof(kTrapProgram)});
    spec.function_roots.push_back(WasmJitCPU::aot_location(kTrap | 1));
    spec.code.push_back({kVector, kMulti - kVector + sizeof(kMultiProgram)});
    spec.function_roots.push_back(WasmJitCPU::aot_location(kVector));
    spec.function_roots.push_back(WasmJitCPU::aot_location(kUnsigned));
    spec.function_roots.push_back(WasmJitCPU::aot_location(kStore));
    for (auto pc : {kMulti, kMulti + 8, kMulti + 16, kMulti + 32, kMulti + 40})
        spec.function_roots.push_back(WasmJitCPU::aot_location(pc));
    for (auto offset : {0u, 8u, 16u, 24u, 32u, 0x41u, 0x51u, 0x60u, 0x70u, 0x80u, 0x90u, 0xa0u, 0xb0u, 0xc0u,
             0xc9u, 0xd0u, 0xe0u, 0xf0u, 0x100u, 0x111u}) {
        const auto size = offset == 0xa0 || offset == 0xb0 || offset == 0xe0 ? 4u
            : offset == 0x80 || offset == 0xd0 || offset == 0x100 ? 12u : 8u;
        if (offset == 0x20 || offset == 0x60) {
            // The final veneer instruction and stub NID are in a second range.
            spec.code.push_back({kEdges + offset, 8});
            spec.code.push_back({kEdges + offset + 8, 4});
        } else {
            spec.code.push_back({kEdges + (offset & ~1u), size});
        }
        spec.function_roots.push_back(WasmJitCPU::aot_location(kEdges + offset));
    }
    spec.memcpy_pc = kEdges + 0x90;
    spec.memmove_pc = kEdges + 0xa0;
    spec.memset_pc = kEdges + 0xb0;
    // The first complete stub straddles two adjacent verified ranges.
    spec.code.push_back({kStubs, 8});
    spec.code.push_back({kStubs + 8, 8 + sizeof(kStub)});
    spec.code.push_back({kPartialStubs, 8});
    spec.code.push_back({kPartialStubs + 16, 4});
    for (auto pc : {kStubs, kStubs + 16, kPartialStubs, kPartialStubs + 16})
        spec.function_roots.push_back(WasmJitCPU::aot_location(pc));
    std::vector<uint8_t> image;
    std::string report;
    // The C ablation (alone, or in F/G) drops the backward-edge budget checks
    // that bound AOT loops (the program's loops never call out): refused.
    for (const uint32_t flags : {2u, 7u, 30u}) {
        vita3k::wasmjit::set_ablate_flags(flags);
        CHECK(!WasmJitCPU::build_aot(fixture.mem, spec, image, report));
        CHECK(image.empty() && report.find("VITA3K_ABLATE") != std::string::npos);
    }
    vita3k::wasmjit::set_ablate_flags(0);
    CHECK(WasmJitCPU::build_aot(fixture.mem, spec, image, report));
    std::printf("AOT module: %s\n", report.c_str());
    CHECK(report.find("forwarded=3 ") != std::string::npos);
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    // Threaded images select the fast path at run time via the table pointer.
    CHECK(report.find("fused=3 tls=1") != std::string::npos);
#else
    CHECK(report.find(inline_mutex_enabled() ? "fused=3 tls=1" : "fused=1 tls=1") != std::string::npos);
#endif
    // An image for the other memory width is refused by name before the
    // runtime would fail to link it (memory64 cannot import as memory32).
    std::vector<uint8_t> other = image;
    const uint8_t magic[] = { 'V', 'A', 'O', 'T' };
    const auto header = std::search(other.begin(), other.end(), std::begin(magic), std::end(magic));
    CHECK(other.end() - header >= 12 && header[4] == 11 && header[8] == aot_memory_bits);
    header[8] = aot_memory_bits == 64 ? 32 : 64;
    aot_test_supply(other.data(), other.size());
    CHECK(WasmJitCPU::load_aot(fixture.mem, report) == -1);
    CHECK(report.find("this runtime uses wasm") != std::string::npos);
    header[8] = aot_memory_bits;
    header[4] = 10;
    aot_test_supply(other.data(), other.size());
    CHECK(WasmJitCPU::load_aot(fixture.mem, report) == -1);
    CHECK(report == "AOT metadata has the wrong magic/version");
    header[4] = WasmJitCPU::aot_version;
    // Keep the Wasm and code hashes intact. Only the low 20 bits select a function.
    const auto word = [&](size_t index) {
        uint32_t value;
        CHECK(size_t(other.end() - header) >= (index + 1) * sizeof(value));
        std::memcpy(&value, &header[index * sizeof(value)], sizeof(value));
        return value;
    };
    const size_t pair_count_index = 4 + 3 * word(3);
    const uint32_t pairs = word(pair_count_index);
    CHECK(pairs > 0);
    const uint32_t functions = word(pair_count_index + 1 + 2 * pairs);
    const size_t flags_index = pair_count_index + 2 + 2 * pairs + 2 * functions;
    const bool bulk = expect_bulk_libc(fixture.mem);
    const auto image_flags = word(flags_index);
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    constexpr uint32_t memory_flag = vita3k::wasmjit::kAotFlagSharedMemory;
#else
    constexpr uint32_t memory_flag = 0;
#endif
    CHECK(image_flags == (memory_flag | (bulk ? vita3k::wasmjit::kAotFlagBulkLibc : 0)));
    for (uint32_t bit : {vita3k::wasmjit::kAotFlagSharedMemory, 1u << 2}) {
        header[flags_index * 4] ^= bit;
        aot_test_supply(other.data(), other.size());
        CHECK(WasmJitCPU::load_aot(fixture.mem, report) == -1);
        CHECK(report == "invalid AOT metadata flags");
        header[flags_index * 4] ^= bit;
    }
    if (bulk || aot_diff_every()) {
        header[flags_index * 4] |= vita3k::wasmjit::kAotFlagBulkLibc;
        aot_test_supply(other.data(), other.size());
        const auto *old = std::getenv("VITA3K_AOT_EXACT_LIBC");
        const auto saved = old ? std::optional<std::string>(old) : std::nullopt;
        if (bulk)
            CHECK(setenv("VITA3K_AOT_EXACT_LIBC", "1", 1) == 0);
        CHECK(WasmJitCPU::load_aot(fixture.mem, report) == -1);
        CHECK(report.find("bulk libc") != std::string::npos);
        if (bulk)
            CHECK((saved ? setenv("VITA3K_AOT_EXACT_LIBC", saved->c_str(), 1) : unsetenv("VITA3K_AOT_EXACT_LIBC")) == 0);
        header[flags_index * 4] = image_flags;
    }
    const size_t first_entry = pair_count_index + 2;
    const uint32_t flags = word(first_entry) & ~vita3k::wasmjit::kAotMaxFunctions;
    for (uint32_t slot : {functions + 1, 0u}) {
        const uint32_t entry = flags | slot;
        std::memcpy(&header[first_entry * sizeof(entry)], &entry, sizeof(entry));
        aot_test_supply(other.data(), other.size());
        CHECK(WasmJitCPU::load_aot(fixture.mem, report) == -1);
        CHECK(report == "AOT entry references out-of-range function");
    }
    // An unverified NID or return word can change before load without
    // invalidating the image. Neither stub may use the old TLS intrinsic.
    CHECK(mem_set_permissions(fixture.mem, kVector, 4096, MemPerm::ReadWriteExecute));
    const uint32_t nop = 0xe1a00000;
    CHECK(mem_write(fixture.mem, kPartialStubs + 8, &nop, sizeof(nop)));
    CHECK(mem_write(fixture.mem, kPartialStubs + 16 + 4, &nop, sizeof(nop)));
    CHECK(mem_set_permissions(fixture.mem, kVector, 4096, MemPerm::ReadExecute));
    CHECK(mem_set_permissions(fixture.mem, kSwitch, switch_bytes, MemPerm::ReadWriteExecute));
    const uint32_t changed = 0xe3a01003; // mov r1,#3 outside the verified range
    CHECK(mem_write(fixture.mem, partial + 4, &changed, sizeof(changed)));
    CHECK(mem_set_permissions(fixture.mem, kSwitch, switch_bytes, MemPerm::ReadExecute));
    aot_test_supply(image.data(), image.size());
    CHECK(WasmJitCPU::load_aot(fixture.mem, report) == 1);
    // Simulate a Worker still holding a module with a different entry table.
    EM_ASM({
        const extract = WebAssembly.Module.customSections;
        Module.originalCustomSections = extract;
        Module.sectionReads = 0;
        WebAssembly.Module.customSections = (module, name) => {
            if (name === 'vita3k.aot') ++Module.sectionReads;
            return extract(module, name);
        };
    });
    const auto slot = instantiate_aot();
    CHECK(slot > 0 && uintptr_t(slot) == reinterpret_cast<uintptr_t>(g_aot_entry));
    CHECK(EM_ASM_INT({ return Module.sectionReads; }) == 0);
    aot_test_supply(nullptr, 0);
    CHECK(instantiate_aot() == 0);
    aot_test_supply(other.data(), other.size());
    CHECK(instantiate_aot() == 0);
    CHECK(instantiate_aot() == 0);
    CHECK(EM_ASM_INT({ return Module.sectionReads; }) == 1);
    aot_test_supply(image.data(), image.size());
    const auto replacement = instantiate_aot();
    CHECK(replacement > 0 && replacement != slot && instantiate_aot() == replacement);
    CHECK(EM_ASM_INT({
        WebAssembly.Module.customSections = Module.originalCustomSections;
        return Module.sectionReads;
    }) == 2);
    for (auto pc : {partial, adjacent}) {
        CPUState parent{};
        parent.mem = &fixture.mem;
        WasmJitCPU cpu(&parent, 0);
        cpu.set_cpsr(0x10);
        cpu.set_pc(pc);
        run_to_svc(cpu, parent, 0);
        CHECK(cpu.get_reg(1) == (pc == partial ? 3 : 2));
        CHECK(g_aot.slot(pc) && !g_aot.slot(pc + 4));
        CHECK((cpu.regions_formed() == 0) == (pc == adjacent));
    }
    CHECK(g_aot.slot(leaf - 4));
    for (auto base : {tbb, tbh, leaf}) {
        CHECK(g_aot.slot(base + 32));
        CHECK(!g_aot.slot(base + 2));
        if (base == tbh) {
            CHECK(g_aot.slot(base + 2 * 0x4770));
            CHECK(g_aot.slot(base + 2 * 0xb510));
        } else {
            for (auto offset : {0x70u, 0x47u, 0xb5u})
                CHECK(g_aot.slot(base + 2 * offset));
        }
    }
    for (auto offset : {400u + 20, 400u + 22, 432u + 20, 432u + 22, 464u + 16, 464u + 18, 5520u + 20, 5520u + 22})
        CHECK(g_aot.slot(kSwitch + offset));
    for (auto offset : {34u, 36u, 512u + 16, 512u + 18, 1024u + 16, 1024u + 18, 1536u + 40,
             3072u + 40, 3584u, 3584u + 40, 3584u + 150, 3584u + 232, 3584u + 370})
        CHECK(g_aot.slot(kSwitch + offset));
    for (auto offset : {1536u + 10, 2048u + 16, 2048u + 18, 2560u + 16, 3072u + 10, 3584u + 10})
        CHECK(!g_aot.slot(kSwitch + offset));
    for (auto pc : {kPartialStubs, kPartialStubs + 16}) {
        CPUState parent{};
        parent.mem = &fixture.mem;
        WasmJitCPU cpu(&parent, 0);
        cpu.set_cpsr(0x10);
        cpu.set_pc(pc);
        cpu.set_tpidruro(0x81123800);
        cpu.set_reg(0, 5);
        run_to_svc(cpu, parent, 0);
        CHECK(parent.svc == 0 && cpu.get_pc() == pc + 4 && cpu.get_reg(0) == 5);
        CHECK(cpu.regions_formed() == 0 && cpu.instructions_executed() == 1);
    }
    std::printf("%s\n", report.c_str());
}

// Budgeted AOT run: `slice` > 0 cuts execution into scheduler slices.
Final run_aot(uint64_t slice) {
    Fixture fixture;
    CPUState parent{};
    parent.mem = &fixture.mem;
    WasmJitCPU cpu(&parent, 0);
    cpu.set_region_mode(true);
    reset(cpu, fixture.mem);
    run_to_svc(cpu, parent, slice);
    // Everything ran as AOT: the lazy path formed no region.
    CHECK(cpu.regions_formed() == 0);
    return capture(cpu, fixture.mem, cpu.instructions_executed());
}

void aot_return_sentinel() {
    Fixture fixture;
    CPUState parent{};
    parent.mem = &fixture.mem;
    WasmJitCPU cpu(&parent, 0);
    cpu.set_region_mode(true);
    constexpr uint16_t sentinel[]{0xbf00, 0xbf30};
    CHECK(mem_write(fixture.mem, kData, sentinel, sizeof(sentinel)));
    CHECK(mem_set_permissions(fixture.mem, kData, 4096, MemPerm::ReadExecute));
    for (unsigned budget : {2u, 3u}) {
        cpu.set_pc((kCode + 0x36) | 1); // muls r0,r0 then bx lr
        cpu.set_lr(kData | 1);
        CHECK(cpu.run_slice(budget) == 1);
        CHECK(cpu.get_pc() == kData);
        CHECK(cpu.run_slice(0) == 1);
        CHECK(cpu.regions_formed() == 0);
    }
    CHECK(cpu.instructions_executed() == 4);
}

// VMIN/VMAX.F32 under the standard FPSCR on the lazy (exact FP) path:
// signaling NaN -> default NaN + IOC, denormal input flushed + IDC.
//   vldr d1, lit1; vldr d2, lit2; vmin.f32 d0,d1,d2; vmax.f32 d3,d1,d2
//   vstr d0,[r0]; vstr d3,[r0,#8]; vmrs r1,fpscr; svc #0
//   lit1: 0x7f800001, 1.0f   lit2: 2.0f, 0x00000001
void vector_min_max_flags() {
    constexpr uint32_t kNeon = 0x81030000;
    constexpr uint8_t kNeonProgram[] = {
        0x06, 0x1b, 0x9f, 0xed, 0x07, 0x2b, 0x9f, 0xed, 0x02, 0x0f, 0x21, 0xf2,
        0x02, 0x3f, 0x01, 0xf2, 0x00, 0x0b, 0x80, 0xed, 0x02, 0x3b, 0x80, 0xed,
        0x10, 0x1a, 0xf1, 0xee, 0x00, 0x00, 0x00, 0xef, 0x01, 0x00, 0x80, 0x7f,
        0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00,
    };
    Fixture fixture;
    CHECK(alloc_at(fixture.mem, kNeon, 0x1000, "aot-neon") == kNeon);
    CHECK(mem_write(fixture.mem, kNeon, kNeonProgram, sizeof(kNeonProgram)));
    CHECK(mem_set_permissions(fixture.mem, kNeon, 0x1000, MemPerm::ReadExecute));
    CPUState parent{};
    parent.mem = &fixture.mem;
    WasmJitCPU cpu(&parent, 0);
    cpu.set_region_mode(true);
    cpu.set_reg(0, kData);
    cpu.set_pc(kNeon);
    cpu.set_cpsr(0x10);
    cpu.set_fpscr(0);
    run_to_svc(cpu, parent, 0);
    std::array<uint32_t, 4> lanes{};
    CHECK(mem_read(fixture.mem, kData, lanes.data(), sizeof(lanes)));
    CHECK(lanes[0] == 0x7fc00000u && lanes[1] == 0x00000000u); // vmin
    CHECK(lanes[2] == 0x7fc00000u && lanes[3] == 0x3f800000u); // vmax
    CHECK((cpu.get_reg(1) & 0x81u) == 0x81u);                   // IDC | IOC
}

// Guest code that changes after the AOT module loaded must not keep running
// from the module: invalidate_jit_cache retires the overlapping functions.
// square's MULS r0,r0 (+0x36) becomes ADDS r0,r0,r0.
// Rewrites guest code at `at` and checks that the AOT function covering it
// retires: the run must match the interpreter on the rewritten program. A rewrite
// before CPU creation retires through the static entry point; a runtime one through a CPU's cache invalidation.
void rewrite_retires_aot(uint32_t at, const std::array<uint8_t, 2> &code, bool before_cpu) {
    Final oracle;
    {
        Fixture fixture;
        CHECK(mem_set_permissions(fixture.mem, kCode, 0x1000, MemPerm::ReadWrite));
        CHECK(mem_write(fixture.mem, at, code.data(), code.size()));
        CHECK(mem_set_permissions(fixture.mem, kCode, 0x1000, MemPerm::ReadExecute));
        CPUState parent{};
        parent.mem = &fixture.mem;
        InterpreterCPU cpu(&parent, 0);
        reset(cpu, fixture.mem);
        parent.svc_called = false;
        CHECK(cpu.run() == 0 && parent.svc_called);
        oracle = capture(cpu, fixture.mem, cpu.instructions_executed());
    }
    CHECK(oracle.regs[0] != run_interpreter().regs[0]); // the rewrite is observable
    const uint64_t retired = g_aot_invalidated;
    Fixture fixture;
    CHECK(mem_set_permissions(fixture.mem, kCode, 0x1000, MemPerm::ReadWrite));
    CHECK(mem_write(fixture.mem, at, code.data(), code.size()));
    CHECK(mem_set_permissions(fixture.mem, kCode, 0x1000, MemPerm::ReadExecute));
    if (before_cpu)
        WasmJitCPU::retire_aot(at, code.size());
    CPUState parent{};
    parent.mem = &fixture.mem;
    WasmJitCPU cpu(&parent, 0);
    cpu.set_region_mode(true);
    if (!before_cpu)
        cpu.invalidate_jit_cache(at, code.size());
    CHECK(g_aot_invalidated > retired);
    reset(cpu, fixture.mem);
    run_to_svc(cpu, parent, 0);
    check_same(oracle, capture(cpu, fixture.mem, cpu.instructions_executed()));
    CHECK(cpu.regions_formed() > 0); // the retired function ran lazily
}
void aot_edges() {
    using namespace vita3k::wasmjit;
    Fixture fixture;
    auto &mem = fixture.mem;
    auto start = [&](uint32_t offset) {
        JitState s{};
        s.regs[15] = kEdges + (offset & ~1u);
        s.cpsr = 0xa8050010 | ((offset & 1) << 5);
        s.exclusive_size = 4;
        s.tpidruro = 0x81123800;
        s.memory_cookie = reinterpret_cast<uintptr_t>(&mem);
        s.page_table_base = reinterpret_cast<uintptr_t>(mem.page_table.get());
        s.page_perms_base = reinterpret_cast<uintptr_t>(mem.page_permissions.get());
        s.code_pages_base = reinterpret_cast<uintptr_t>(g_code_pages.data());
        s.dirty_pages_base = reinterpret_cast<uintptr_t>(mem.dirty_pages.get());
        return s;
    };
    const auto run = [](JitState &s, uint32_t budget = 32) {
        return static_cast<ExitReason>(g_aot_entry(&s, budget));
    };
    auto s = start(0xc9);
    CHECK(run(s) == ExitReason::Svc && s.svc == 10 && s.executed == 5);
    CHECK(s.regs[12] == kEdges + 0xe0 && s.regs[14] == kEdges + 0xcd && s.cpsr == 0xa8050010);
    s = start(0xc0);
    CHECK(run(s) == ExitReason::Miss && s.regs[3] == 77 && s.executed == 3);
    s = start(0xc0);
    s.cpsr |= 1u << 30;
    CHECK(run(s) == ExitReason::Svc && s.svc == 4 && s.executed == 6);

    s = start(8);
    CHECK(run(s) == ExitReason::Miss && !s.next_pc && s.regs[3] == 77 && s.executed == 3);
    CHECK(s.cpsr == 0xa8050010);
    WasmJitCPU::retire_aot(kEdges + 16, 4);
    s = start(8);
    CHECK(run(s) == ExitReason::Miss && s.next_pc == kEdges + 16 && s.executed == 1);

    s = start(0);
    CHECK(run(s, 1) == ExitReason::Budget && s.next_pc == kEdges + 0x20 && s.regs[12] == 0);
    for (uint32_t budget : {4u, 5u}) {
        s = start(0);
        CHECK(run(s, budget) == (budget == 4 ? ExitReason::Budget : ExitReason::Svc));
        CHECK(s.executed == budget && s.regs[12] == kEdges + 0x41 && s.regs[14] == kEdges + 4);
        CHECK(s.cpsr == 0xa8050030 && s.regs[15] == kEdges + (budget == 4 ? 0x40 : 0x42));
    }
    WasmJitCPU::retire_aot(kEdges + 0x40, 2);
    s = start(0);
    CHECK(run(s) == ExitReason::Miss && s.next_pc == kEdges + 0x40 && s.executed == 4);
    CHECK(s.regs[12] == kEdges + 0x41 && s.cpsr == 0xa8050030);
    WasmJitCPU::retire_aot(kEdges + 0x28, 4);
    s = start(0);
    CHECK(run(s) == ExitReason::Miss && s.next_pc == kEdges + 0x20 && s.executed == 1 && !s.regs[12]);

    s = start(0x18);
    s.regs[0] = 1u << 22;
    CHECK(run(s) == ExitReason::EntryMiss && s.executed == 1 && s.next_pc == kEdges + 0x1c);
    CHECK(s.fpscr == s.regs[0] && run(s) == ExitReason::EntryMiss && s.executed == 1);
    s = start(0x18);
    s.regs[0] = 1u << 22;
    CHECK(run(s, 1) == ExitReason::Budget && s.executed == 1 && s.next_pc == kEdges + 0x1c);
    CHECK(s.fpscr == s.regs[0] && run(s, 0) == ExitReason::Budget && s.executed == 1);
    CHECK(s.exit_reason == uint32_t(ExitReason::Budget) && s.next_pc == kEdges + 0x1c);

    for (uint32_t budget : {1u, 2u, 3u, 4u}) {
        s = start(0x51);
        s.regs[0] = 5;
        CHECK(run(s, budget) == (budget == 4 ? ExitReason::Svc : ExitReason::Budget));
        // At budget 2 the ordinary stub executes its forward MOV PC,LR
        // before the next transfer checks the exhausted budget.
        CHECK(s.executed == (budget == 2 ? 3 : budget) && s.regs[14] == kEdges + 0x55);
        CHECK(s.regs[0] == (budget == 1 ? 5 : 0x81123014));
        CHECK(s.exclusive_size == (budget == 1 ? 4 : 0));
        CHECK(s.cpsr == (budget == 1 ? 0xa8050010 : 0xa8050030));
    }
    s = start(0x51);
    s.regs[0] = 257;
    CHECK(run(s) == ExitReason::Svc && !s.svc && s.executed == 2 && s.regs[0] == 257 && s.exclusive_size == 4);
    CHECK(s.next_pc == kEdges + 0x64 && s.regs[15] == s.next_pc && s.cpsr == 0xa8050010);
    WasmJitCPU::retire_aot(kEdges + 0x68, 4);
    s = start(0x51);
    CHECK(run(s) == ExitReason::Miss && s.next_pc == kEdges + 0x60 && s.executed == 1 && s.exclusive_size == 4);

    s = start(0x70);
    s.regs[0] = kData;
    s.regs[1] = 1;
    CHECK(run(s) == ExitReason::Svc && !s.svc && s.regs[0] == kData && s.exclusive_size == 4);
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    CHECK(s.mutex_fast_fallback == 1);
#else
    CHECK(s.mutex_fast_fallback == uint32_t(inline_mutex_enabled()));
#endif
    if (inline_mutex_enabled()) {
        const uint32_t work[] = {kInlineMutexNoOwner, 0, 0, 0, 17};
        CHECK(mem_write(mem, kData, work, sizeof(work)));
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
        auto table = std::make_unique<MtLwMutexTable>();
        auto &slot = table->entries[mt_lwmutex_index(kData)];
        slot.uid = 17;
        slot.workarea = kData;
        slot.state = 0;
#else
        auto table = std::make_unique<InlineMutexTable>();
        auto &slot = table->entries[inline_mutex_index(kData)];
        slot.uid = 17;
        slot.workarea = kData;
        slot.enabled = 1;
#endif
        const auto mutex_call = [&](uint32_t offset, uint32_t tid) {
            auto state = start(offset);
            state.mutex_table = reinterpret_cast<uintptr_t>(table.get());
            state.guest_thread_id = tid;
            state.regs[0] = kData;
            state.regs[1] = 1;
            state.svc = 99;
            return state;
        };
        s = mutex_call(0x70, 42);
        CHECK(run(s) == ExitReason::Svc && s.svc == 6 && s.executed == 4);
        CHECK(!s.regs[0] && s.regs[14] == kEdges + 0x74 && !s.exclusive_size && s.mutex_fast_take == 1);
        for (auto offset : {0x70u, 0xf0u}) {
            s = mutex_call(offset, 43);
            CHECK(run(s) == ExitReason::Svc && !s.svc && s.executed == 2 && s.mutex_fast_fallback == 1);
            CHECK(s.next_pc == kEdges + offset + 0x14 && s.regs[15] == s.next_pc);
            CHECK(s.regs[0] == kData && s.regs[1] == 1 && s.exclusive_size == 4 && s.cpsr == 0xa8050010);
        }
        s = mutex_call(0xf0, 42);
        CHECK(run(s) == ExitReason::Svc && s.svc == 11 && s.executed == 4);
        CHECK(!s.regs[0] && !s.exclusive_size && s.mutex_fast_release == 1 && !s.mutex_fast_fallback);
    }
    for (auto offset : {0x70u, 0xf0u}) {
        WasmJitCPU::retire_aot(kEdges + offset + 0x10, 4);
        s = start(offset);
        CHECK(run(s) == ExitReason::Miss && s.next_pc == kEdges + offset + 0x10);
        CHECK(s.executed == 1 && !s.mutex_fast_fallback);
    }

    // The real ARM bodies deliberately trap to SVC 7 so a declined probe is observable.
    const bool bulk = expect_bulk_libc(mem);
    const auto operation = [&](uint32_t offset, uint32_t dst, uint32_t src, uint32_t len, uint32_t lr) {
        auto state = start(offset);
        state.regs[0] = dst;
        state.regs[1] = src;
        state.regs[2] = len;
        state.regs[14] = lr;
        return state;
    };
    if (bulk) {
        s = operation(0x111, kData + 64, kData, 64, 0);
        CHECK(run(s) == ExitReason::Svc && s.svc == 12 && s.executed == 8);
        CHECK(s.regs[14] == kEdges + 0x115 && (s.cpsr & 0x20));
    }
    s = operation(0x94, 0, 0, 0, 0);
    CHECK(run(s) == ExitReason::Svc && s.svc == 8 && s.executed == 1);
    for (auto args : {std::array<uint32_t, 3>{kData, kData + 1, 8}, {kData + 1, kData, 8}, {0xfffffff0, kData, 32},
             {kData, 0xfffffff0, 32}, {0, kData, 1}, {kData, 0, 1}, {kData, kData + (64u << 20), (32u << 20) + 1}}) {
        s = operation(0x90, args[0], args[1], args[2], 0);
        CHECK(run(s) == ExitReason::Svc && s.svc == 7 && s.executed == 1);
    }
    for (auto offset : {0x90u, 0xa0u, 0xb0u}) {
        for (auto len : {0u, 64u, 32u << 20}) {
            const auto epoch = mem_next_write_epoch(mem);
            s = operation(offset, kData, kData + (64u << 20), len, 0);
            CHECK(run(s, 1) == ExitReason::Svc && s.svc == 7 && s.executed == 1);
            CHECK(s.next_pc == kEdges + offset + 4 && s.regs[0] == kData && s.regs[2] == len);
            CHECK(!mem_written_since(mem, kData, 64, epoch));
        }
        s = operation(offset, kData, kData + 64, 64, 0);
        CHECK(run(s, 5) == ExitReason::Svc && s.svc == 7 && s.executed == 1);
        s = operation(offset, 0xfffffff0, kData, 32, 0);
        CHECK(run(s) == ExitReason::Svc && s.svc == 7 && s.executed == 1);
        s = operation(offset, 0, 0, 0, 0x1003);
        if (!bulk) {
            CHECK(run(s) == ExitReason::Svc && s.svc == 7);
            continue;
        }
        CHECK(run(s, 4) == ExitReason::Budget && s.executed == 4 && s.next_pc == 0x1002 && !s.regs[0]);
        for (auto dst : {kData + 4090, kData + 4098, kData + 4096}) {
            std::array<uint8_t, 8192> expected{}, actual{};
            for (size_t i = 0; i < expected.size(); ++i)
                expected[i] = uint8_t(i);
            CHECK(mem_write(mem, kData, expected.data(), expected.size()));
            const auto epoch = mem_next_write_epoch(mem);
            const auto src = offset == 0x90 ? (dst == kData + 4096 ? dst - 64 : kData)
                : offset == 0xa0 ? kData + 4094 : 0x1234;
            if (offset == 0xb0)
                std::memset(expected.data() + (dst - kData), src, 64);
            else
                std::memmove(expected.data() + (dst - kData), expected.data() + (src - kData), 64);
            s = operation(offset, dst, src, 64, 0x1002);
            CHECK(run(s) == ExitReason::Miss && s.executed == 6 && s.next_pc == 0x1000 && s.regs[15] == 0x1000);
            CHECK(s.cpsr == 0xa8050010 && s.regs[0] == dst);
            CHECK(mem_read(mem, kData, actual.data(), actual.size()) && actual == expected);
            for (uint32_t page = 0; page < 3; ++page)
                CHECK(mem_written_since(mem, kData + page * 4096, 4096, epoch)
                    == (page == 1 || (page == 0 && dst < kData + 4096)));
        }
        WasmJitCPU::retire_aot(kEdges + offset, 4);
        s = operation(offset, 0, 0, 0, 0);
        CHECK(run(s) == ExitReason::Miss && !s.executed);
    }
}

void stub_invalidation_retires_aot() {
    Fixture fixture;
    CHECK(mem_set_permissions(fixture.mem, kVector, 4096, MemPerm::ReadWriteExecute));
    for (uint32_t offset : {4u, 8u}) {
        const auto pc = offset == 4 ? kStubs : kStubs + 16;
        const uint32_t nop = 0xe1a00000;
        const uint64_t retired = g_aot_invalidated;
        CHECK(mem_write(fixture.mem, pc + offset, &nop, sizeof(nop)));
        WasmJitCPU::retire_aot(pc + offset, sizeof(nop));
        CHECK(g_aot_invalidated > retired);
        CPUState parent{};
        parent.mem = &fixture.mem;
        WasmJitCPU cpu(&parent, 0);
        cpu.set_cpsr(0x10);
        cpu.set_pc(pc);
        cpu.set_reg(0, 5);
        CHECK(cpu.run() == 0 && parent.svc_called && cpu.get_reg(0) == 5);
        CHECK(cpu.regions_formed() > 0);
    }
}
void invalidation_retires_aot() {
    stub_invalidation_retires_aot();
    // square: muls r0,r0 -> adds r0,r0,r0 (doubled, not squared)
    rewrite_retires_aot(kCode + 0x36, {0x00, 0x18}, false);
    // tail: adds r0,#3 -> adds r0,#4
    rewrite_retires_aot(kCode + 0x5e, {0x04, 0x30}, true);
}
// sceKernelGetTLSAddr intrinsic: an in-range key is answered in Wasm
// (TPIDRURO - 0x800 + 4*key, no SVC); an out-of-range key takes the SVC.
//   mov r0,#5; bl stub; mov r4,r0; mov r0,#0x200; bl stub; svc #1
//   stub: svc #0; mov pc,lr; .word 0xB295EB61
void tls_addr_intrinsic() {
    constexpr uint32_t kTls = 0x81040000, kTpidruro = 0x81123800;
    constexpr uint8_t kTlsProgram[] = {
        0x05, 0x00, 0xa0, 0xe3, 0x03, 0x00, 0x00, 0xeb, 0x00, 0x40, 0xa0, 0xe1,
        0x02, 0x0c, 0xa0, 0xe3, 0x00, 0x00, 0x00, 0xeb, 0x01, 0x00, 0x00, 0xef,
        0x00, 0x00, 0x00, 0xef, 0x0e, 0xf0, 0xa0, 0xe1, 0x61, 0xeb, 0x95, 0xb2,
    };
    Fixture fixture;
    CHECK(alloc_at(fixture.mem, kTls, 0x1000, "aot-tls") == kTls);
    CHECK(mem_write(fixture.mem, kTls, kTlsProgram, sizeof(kTlsProgram)));
    CHECK(mem_set_permissions(fixture.mem, kTls, 0x1000, MemPerm::ReadExecute));
    CPUState parent{};
    parent.mem = &fixture.mem;
    WasmJitCPU cpu(&parent, 0);
    cpu.set_region_mode(true);
    cpu.set_pc(kTls);
    cpu.set_cpsr(0x10);
    cpu.set_tpidruro(kTpidruro);
    parent.svc_called = false;
    CHECK(cpu.run() == 0 && parent.svc_called);
    // The in-range call completed in Wasm; the first SVC is the 0x200 one.
    CHECK(parent.svc == 0 && cpu.get_pc() == kTls + 0x1c);
    CHECK(cpu.get_reg(4) == kTpidruro - 0x800 + 4 * 5);
    CHECK(cpu.get_reg(0) == 0x200);
}

void store_boundaries(bool aot) {
    Fixture fixture;
    auto &mem = fixture.mem;
    CPUState parent{};
    parent.mem = &mem;
    WasmJitCPU cpu(&parent, 0);
    cpu.set_region_mode(true);
    for (unsigned offset : {4092u, 4094u}) {
        cpu.set_pc(kStore);
        cpu.set_cpsr(0x10);
        cpu.set_reg(2, 0x76543210);
        cpu.set_reg(3, kData + offset);
        const auto epoch = mem_next_write_epoch(mem);
        const auto adjacent = mem_written_epoch(mem, kData + 4096, 1);
        run_to_svc(cpu, parent, 0);
        uint32_t value;
        CHECK(mem_read(mem, kData + offset, &value, sizeof(value)) && value == 0x76543210);
        constexpr auto page = kData >> 12;
        CHECK(mem.dirty_pages[page] == 1);
        CHECK(mem.dirty_pages[page + 1] == (offset == 4094));
        CHECK(mem_written_epoch(mem, kData, 1) == epoch);
        CHECK(mem_written_since(mem, kData + 4096, 1, epoch) == (offset == 4094));
        CHECK(mem_next_write_epoch(mem) == epoch + 1);
        CHECK(!mem.dirty_pages[page] && !mem.dirty_pages[page + 1]);
        CHECK(mem.write_epochs[page] == epoch);
        CHECK(mem.write_epochs[page + 1] == (offset == 4094 ? epoch : adjacent));
    }
    const std::array<uint32_t, 3> words{0x12345678, 0x89abcdef, 0x76543210};
    for (unsigned r = 0; r < words.size(); ++r)
        cpu.set_reg(r, words[r]);
    for (auto pc : {kMulti, kMulti + 8, kMulti + 32}) {
        const unsigned bytes = pc == kMulti + 8 ? 8 : 12;
        for (unsigned offset : {0u, 4084u, 4092u, 4094u}) {
            if (pc != kMulti && offset % 4)
                continue;
            cpu.set_pc(pc);
            cpu.set_reg(3, kData + offset + (pc == kMulti + 32 ? bytes : 0));
            const auto epoch = mem_next_write_epoch(mem);
            run_to_svc(cpu, parent, 0);
            std::array<uint32_t, 3> actual{};
            CHECK(mem_read(mem, kData + offset, actual.data(), bytes));
            CHECK(std::memcmp(words.data(), actual.data(), bytes) == 0);
            CHECK(mem_written_since(mem, kData, 1, epoch));
            CHECK(mem_written_since(mem, kData + 4096, 1, epoch) == (offset + bytes > 4096));
        }
    }
    cpu.set_pc(kMulti + 40);
    cpu.set_reg(3, kData + 4100);
    const auto wide_epoch = mem_next_write_epoch(mem);
    run_to_svc(cpu, parent, 0);
    uint32_t value;
    CHECK(mem_read(mem, kData + 4092, &value, sizeof(value)) && value == words[0]);
    CHECK(mem_read(mem, kData + 4100, &value, sizeof(value)) && value == words[2]);
    CHECK(mem_read(mem, kData + 8192, &value, sizeof(value)) && value == words[1]);
    CHECK(mem_written_since(mem, kData, 1, wide_epoch));
    CHECK(mem_written_since(mem, kData + 4096, 1, wide_epoch));
    CHECK(mem_written_since(mem, kData + 8192, 1, wide_epoch));
    cpu.set_pc(kMulti + 16);
    cpu.set_reg(3, kData);
    cpu.set_reg(4, kStack);
    const auto epoch = mem_next_write_epoch(mem);
    run_to_svc(cpu, parent, 0);
    CHECK(mem_written_since(mem, kData, 1, epoch));
    CHECK(mem_written_since(mem, kStack + 4, 1, epoch));
    CHECK((cpu.regions_formed() == 0) == aot);
}

void vector_estimates_and_conversions(bool aot) {
    using namespace Dynarmic::FP;
    constexpr uint32_t inputs[][4] = {
        {0, 0x80000000, 1, 0x807fffff},
        {0x7fc12345, 0xff812345, 0x7f800000, 0xff800000},
        {0x4effffff, 0x4f000000, 0xcf000000, 0xcf000001},
        {0x4f7fffff, 0x4f800000, 0xbf7fffff, 0x3fc00000},
        {0x40400000, 0x3e999000, 0x00800000, 0x7f7fffff},
    };
    constexpr uint32_t factors[] = {0x3f2aaaab, 0x40000000, 0, 0x80000001};
    Fixture fixture;
    CPUState parent{};
    parent.mem = &fixture.mem;
    WasmJitCPU cpu(&parent, 0);
    cpu.set_region_mode(true);
    const auto fpcr = FPCR{0}.ASIMDStandardValue();
    for (const auto &lanes : inputs) {
        cpu.set_pc(kVector);
        cpu.set_cpsr(0x10);
        cpu.set_fpscr(0xa8000004);
        for (unsigned i = 0; i < 4; ++i) {
            cpu.set_float_reg(i, std::bit_cast<float>(lanes[i]));
            cpu.set_float_reg(4 + i, std::bit_cast<float>(factors[i]));
        }
        run_to_svc(cpu, parent, 0);
        FPSR flags{0}, conversion{0};
        for (unsigned i = 0; i < 4; ++i) {
            const auto a = lanes[i], b = factors[i];
            const auto lane = [&](unsigned q) { return std::bit_cast<uint32_t>(cpu.get_float_reg(q * 4 + i)); };
            for (bool uns : {false, true}) {
                CHECK(lane(uns ? 3 : 2) == uint32_t(FPToFixed<uint32_t>(32, a, 0, uns, fpcr, RoundingMode::TowardsZero, conversion)));
            }
            CHECK(lane(4) == FPRecipEstimate<uint32_t>(a, fpcr, flags));
            CHECK(lane(5) == FPRecipStepFused<uint32_t>(a, b, fpcr, flags));
            CHECK(lane(6) == FPRSqrtEstimate<uint32_t>(a, fpcr, flags));
            CHECK(lane(7) == FPRSqrtStepFused<uint32_t>(a, b, fpcr, flags));
        }
        const bool fast_fp = aot && !std::getenv("VITA3K_AOT_EXACT_FP");
        const auto raised = flags.Value() | (fast_fp ? 0 : conversion.Value());
        CHECK(cpu.get_fpscr() == (0xa8000004 | (raised & 0x9f)));
    }
    CHECK((cpu.regions_formed() == 0) == aot);
}

// Enter the installed AOT module directly so no lazy retry can obscure the
// exit reason. Each conversion must encounter the guard as its first operation.
void vector_conversion_exception_enables() {
    using vita3k::wasmjit::ExitReason;
    for (const auto pc : {kVector, kUnsigned}) {
        for (const auto enable : {0x100u, 0x200u, 0x400u, 0x800u, 0x1000u, 0x8000u}) {
            JitState state{};
            state.regs[15] = pc;
            state.cpsr = 0x10;
            state.fpscr = 0xa8000004 | enable;
            for (unsigned i = 0; i < 4; ++i) {
                state.fpu[i] = std::bit_cast<uint32_t>(float(i) + 1.5f);
                state.fpu[8 + i] = 0xdead1000 + i;
                state.fpu[12 + i] = 0xdead2000 + i;
            }
            const auto before = state;
            CHECK(static_cast<ExitReason>(g_aot_entry(&state, 64)) == ExitReason::Unsupported);
            CHECK(std::equal(std::begin(state.fpu), std::end(state.fpu), std::begin(before.fpu)));
            CHECK(state.fpscr == before.fpscr);
        }
    }
}

void host_write_epochs() {
    Fixture fixture;
    auto &mem = fixture.mem;
    const auto epoch = mem_next_write_epoch(mem);
    mem_mark_written(mem, kData + 4096, 1);
    CHECK(!mem_written_since(mem, kData, 4096, epoch));
    CHECK(mem_written_since(mem, kData, 4097, epoch));
    CHECK(!mem_written_since(mem, kData, 4097, epoch + 1));
    CHECK(!mem_written_since(mem, kData + 4096, 0, 0));
    CHECK(mem_written_epoch(mem, kData, 4097) == epoch);
    CHECK(mem_next_write_epoch(mem) == epoch + 1);
    CHECK(mem_written_since(mem, kData, 4097, epoch));
    CHECK(!mem_written_since(mem, kData, 4097, epoch + 1));

    // The old maximum must not pin a page after the counter wraps.
    mem.write_epoch = UINT32_MAX;
    mem_mark_written(mem, kData, 4);
    CHECK(mem_next_write_epoch(mem) == 1);
    CHECK(mem.write_epochs[kData >> 12] == UINT32_MAX);
    mem_mark_written(mem, kData, 4);
    CHECK(mem_next_write_epoch(mem) == 2);
    CHECK(mem.write_epochs[kData >> 12] == 1);
}

// Write tracking (mem_mark_written): guest stores through lazy regions and
// through the AOT module record the current write epoch on the pages they
// touch (the data table, the stack) and leave the code page alone.
void write_epochs_recorded(bool aot) {
    Fixture fixture;
    CPUState parent{};
    parent.mem = &fixture.mem;
    WasmJitCPU cpu(&parent, 0);
    cpu.set_region_mode(true);
    reset(cpu, fixture.mem);
    const auto epoch = mem_next_write_epoch(fixture.mem);
    run_to_svc(cpu, parent, 0);
    CHECK(mem_written_since(fixture.mem, kData, 1, epoch));
    CHECK(mem_written_since(fixture.mem, kStackTop - 4, 4, epoch));
    CHECK(!mem_written_since(fixture.mem, kCode, 1, epoch));
    CHECK(mem_next_write_epoch(fixture.mem) == epoch + 1);
    CHECK(fixture.mem.write_epochs[kData >> 12] == epoch);
    CHECK(fixture.mem.write_epochs[(kStackTop - 4) >> 12] == epoch);
    CHECK(fixture.mem.write_epochs[kCode >> 12] < epoch);
    CHECK((cpu.regions_formed() == 0) == aot);
}
// AOT pointer roots come from the absolute values a module's relocations
// write (vita_app.cpp build_aot_image): ABS32/TARGET1 words and MOVW/MOVT
// pairs, once per pair; relative and prel31 relocations are not pointers.
void relocation_pointers() {
    constexpr uint32_t kText = 0x81070000, kData = 0x81071000;
    MemState mem{};
    CHECK(init(mem, true));
    CHECK(alloc_at(mem, kText, 0x1000, "reloc-text") == kText);
    CHECK(alloc_at(mem, kData, 0x2000, "reloc-data") == kData);
    const SegmentInfosForReloc segments{{0, {kText, kText, 0x1000}}, {1, {kData, kData, 0x1000}}};
    // Format 0: format, symbol segment, code, patch segment (code2 = 0); addend; offset.
    const auto format0 = [](uint32_t code, uint32_t addend, uint32_t offset) {
        return std::array<uint32_t, 3>{0u | 0u << 4 | code << 8 | 1u << 16, addend, offset};
    };
    std::vector<uint32_t> entries;
    for (const auto &entry : {format0(2, 0x41, 0), format0(3, 0x81, 4), format0(38, 0x80, 8), format0(42, 0x101, 12)})
        entries.insert(entries.end(), entry.begin(), entry.end());
    // Format 3: Thumb MOVW at g_offset + 4 (16), MOVT 4 bytes later, symbol segment 0.
    entries.push_back(3u | 0u << 4 | 1u << 8 | 4u << 9 | 4u << 27);
    entries.push_back(0x1235);
    std::vector<Address> pointers;
    CHECK(relocate(entries.data(), static_cast<uint32_t>(entries.size() * 4), segments, mem, false, 0, &pointers));
    CHECK((pointers == std::vector<Address>{kText + 0x41, kText + 0x80, kText + 0x1235}));
    uint32_t word = 0;
    CHECK(mem_read(mem, kData, &word, sizeof(word)) && word == kText + 0x41);
    CHECK(mem_read(mem, kData + 4, &word, sizeof(word)) && word == kText + 0x81 - (kData + 4));
    // Without a sink the same relocations still apply.
    CHECK(relocate(entries.data(), static_cast<uint32_t>(entries.size() * 4), segments, mem));
    deinit_mem(mem);
    std::puts("AOT pointer roots: absolute relocation values recorded, relative ones not");
}
// Lazy (before the module loads) and AOT runs of the trap program must fail
// the same way: the emission-time rejection error, PC on the UDF, and the
// MOVS before it executed.
struct TrapOutcome {
    std::string error;
    uint32_t pc = 0, cpsr = 0, r0 = 0, r1 = 0, r2 = 0;
    uint64_t regions = 0;
    bool operator==(const TrapOutcome &) const = default;
};
TrapOutcome run_trap() {
    Fixture fixture;
    CPUState parent{};
    parent.mem = &fixture.mem;
    WasmJitCPU cpu(&parent, 0);
    cpu.set_region_mode(true);
    cpu.set_reg(0, 0);
    cpu.set_pc(kTrap | 1);
    cpu.set_cpsr(0x30);
    CHECK(cpu.run() < 0);
    const TrapOutcome first{cpu.get_last_error(), cpu.get_pc(), cpu.get_cpsr(), cpu.get_reg(0),
        cpu.get_reg(1), cpu.get_reg(2), cpu.regions_formed()};
    CHECK(cpu.run() < 0); // a retry raises again at the same state
    CHECK((TrapOutcome{cpu.get_last_error(), cpu.get_pc(), cpu.get_cpsr(), cpu.get_reg(0),
        cpu.get_reg(1), cpu.get_reg(2), first.regions}) == first);
    return first;
}
} // namespace

// A module's code ends at its .ARM.exidx end-of-code sentinel (a final
// EXIDX_CANTUNWIND entry); the rest of the text segment is data and must not
// become AOT code. Tables without that sentinel keep the whole segment.
void code_size_from_exidx() {
    constexpr uint32_t kText = 0x81060000, kSize = 0x1000, kTable = kText + 0x800;
    MemState mem{};
    CHECK(init(mem, true));
    CHECK(alloc_at(mem, kText, kSize, "aot-exidx") == kText);
    // prel31 word from an entry to a function start (negative: code below).
    const auto entry = [](uint32_t at, uint32_t function, uint32_t second) {
        return std::array<uint32_t, 2>{(function - at) & 0x7fffffffu, second};
    };
    const auto table = [&](std::initializer_list<std::array<uint32_t, 3>> rows) {
        uint32_t at = kTable;
        for (const auto &[function, second, unused] : rows) {
            (void)unused;
            const auto words = entry(at, function, second);
            CHECK(mem_write(mem, at, words.data(), sizeof(words)));
            at += 8;
        }
        return at;
    };
    // No module info in the segment (0 here) bounds nothing.
    const auto code_size = [&](uint32_t end, uint32_t module_info = 0) {
        return WasmJitCPU::aot_code_size(mem, kText, kSize, kTable, end, module_info);
    };
    // Thumb functions (one mid-table EXIDX_CANTUNWIND), 16-byte ARM import
    // stubs, then the sentinel at the first byte past the last stub.
    uint32_t end = table({{kText | 1, 0x80b0b0b0u, 0}, {kText + 0x101, 1, 0}, {kText + 0x200, 0x80b0b0b0u, 0},
        {kText + 0x210, 0x80b0b0b0u, 0}, {kText + 0x220, 1, 0}});
    CHECK(code_size(end) == 0x220);
    // The module info never extends the code past the sentinel.
    CHECK(code_size(end, kText + 0x300) == 0x220);
    // The same table without the sentinel: the last stub's end is unknown,
    // unless the module info follows it (SceLibft2, SceSysmodule).
    CHECK(code_size(end - 8) == kSize);
    CHECK(code_size(end - 8, kText + 0x220) == 0x220);
    // Module info below the last function start, at the segment end or
    // outside the segment is not an end of code.
    CHECK(code_size(end - 8, kText + 0x210) == kSize);
    CHECK(code_size(end - 8, kText + kSize) == kSize);
    CHECK(code_size(end - 8, kText - 0x100) == kSize);
    // A final Thumb or out-of-segment CANTUNWIND target is not a sentinel;
    // the table then ends with a function that the module info can bound
    // (SceLibPvf, SceLibSsl end with an unwound Thumb function).
    end = table({{kText | 1, 0x80b0b0b0u, 0}, {kText + 0x221, 1, 0}});
    CHECK(code_size(end) == kSize);
    CHECK(code_size(end, kText + 0x300) == 0x300);
    end = table({{kText | 1, 0x80b0b0b0u, 0}, {kText + kSize + 4, 1, 0}});
    CHECK(code_size(end) == kSize);
    CHECK(code_size(end, kText + 0x300) == kSize);
    // Empty, single-entry and misaligned tables keep the whole segment.
    CHECK(code_size(kTable, kText + 0x300) == kSize);
    CHECK(code_size(kTable + 8, kText + 0x300) == kSize);
    CHECK(code_size(kTable + 20, kText + 0x300) == kSize);
    // Function starts: the Thumb bit as recorded, and restored for an entry
    // that lacks it at a halfword-aligned start or at a conditional ARM
    // word (SceLibc 8035b520: push {r0,r4,lr}; subs r2,#32 reads as ARM
    // 0x3a20b511, "bcc"). AL and unconditional-space words stay ARM, and
    // an inline-unwind first word (bit 31) is not a function.
    const std::array<uint32_t, 4> starts{0xe92d4010u, 0x3a20b511u, 0xf5d1f000u, 0x0000bf00u};
    CHECK(mem_write(mem, kText + 0x400, starts.data(), sizeof(starts)));
    end = table({{kText | 1, 0x80b0b0b0u, 0}, {kText + 0x400, 1, 0}, {kText + 0x404, 1, 0}, {kText + 0x408, 1, 0},
        {kText + 0x40e, 1, 0}});
    const uint32_t skipped = 0x80000000u;
    CHECK(mem_write(mem, end, &skipped, sizeof(skipped)));
    CHECK((WasmJitCPU::aot_exidx_functions(mem, kTable, end + 8)
        == std::vector<uint32_t>{kText | 1, kText + 0x400, kText + 0x405, kText + 0x408, kText + 0x40f}));
    CHECK(WasmJitCPU::aot_exidx_functions(mem, kTable, kTable).empty());
    CHECK(WasmJitCPU::aot_exidx_functions(mem, kTable + 8, kTable).empty());
    deinit_mem(mem);
    std::puts("AOT code size: the exidx end-of-code sentinel and the module info bound the text segment; exidx Thumb bits restored");
}

int main() {
    code_size_from_exidx();
    relocation_pointers();
    const Final oracle = run_interpreter();
    // Lazy slices must fit the largest block (64 instructions); smaller
    // ones make no progress by contract.
    for (const uint64_t slice : {0u, 64u, 65u, 71u, 97u, 128u})
        check_same(oracle, run_lazy(slice));
    host_write_epochs();
    write_epochs_recorded(false);
    store_boundaries(false);
    vector_estimates_and_conversions(false);
    const TrapOutcome lazy_trap = run_trap();
    CHECK(lazy_trap.error == "unsupported Dynarmic IR or terminal (no fallback)");
    CHECK(lazy_trap.pc == kTrapUdf && lazy_trap.cpsr == kTrapCpsr && lazy_trap.regions != 0);
    CHECK(lazy_trap.r0 == 7 && lazy_trap.r1 == 1 && lazy_trap.r2 == 2);
    build_and_load();
    aot_return_sentinel();
    vector_conversion_exception_enables();
    TrapOutcome aot_trap = run_trap();
    CHECK(aot_trap.regions == 0); // the AOT function raised, not a lazy region
    aot_trap.regions = lazy_trap.regions;
    CHECK(aot_trap == lazy_trap);
    check_same(oracle, run_aot(0));
    for (const uint64_t slice : {1u, 2u, 3u, 7u, 50u, 1000u})
        check_same(oracle, run_aot(slice));
    write_epochs_recorded(true);
    store_boundaries(true);
    vector_estimates_and_conversions(true);
    vector_min_max_flags();
    tls_addr_intrinsic();
    aot_edges();
    invalidation_retires_aot();
    std::printf("AOT module: %u checks passed (interpreter oracle, lazy JIT, AOT with slices, write epochs, invalidation, VMIN/VMAX flags, TLS intrinsic, UDF trap)\n", checks);
    return 0;
}
