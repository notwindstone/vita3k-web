// Real host threads, real emitted ARM code, no staged game assets.
#include <cpu/functions.h>
#include <cpu/impl/interpreter_cpu.h>
#include <modules/module_parent.h>
#include <renderer/commands.h>
#include <cpu/disasm/functions.h>
#include <cpu/impl/wasm_jit_cpu.h>
#include <display/state.h>
#include <emuenv/state.h>
#include <kernel/state.h>
#include <kernel/thread/thread_state.h>
#include <mem/functions.h>
#include <mem/ptr.h>
#include "guest_thread_semaphore_fixture.h"
#include "gxm_webgpu_bridge.h"
#include "thread_bridge.h"
#include <emscripten/threading.h>
#include <emscripten/proxying.h>
#include "gxm_webgpu_program.h"
#include "hle_stub_intrinsics.h"
#include <gxm/state.h>
#include <gxm/types.h>
#include <module/module.h>
#include <renderer/functions.h>
#include <renderer/gxm_types.h>
#include <dlmalloc.h>
#include <emscripten.h>

#include <array>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <semaphore>
#include <thread>
#include <vector>

extern "C" struct mallinfo mallinfo(void);

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

static CPUStatePtr make_cpu(SceUID id, std::size_t core, MemState &mem) {
    CPUStatePtr cpu(new CPUState(), [](CPUState *p) { delete p; });
    cpu->mem = &mem;
    cpu->thread_id = id;
    REQUIRE(init(cpu->disasm));
    cpu->cpu = std::make_unique<WasmJitCPU>(cpu.get(), core);
    return cpu;
}

DECL_EXPORT(int, sceKernelLockLwMutex, Ptr<SceKernelLwMutexWork> workarea, int count, unsigned int *timeout);
DECL_EXPORT(SceInt32, _sceKernelGetLwMutexInfoById, SceUID id, Ptr<SceKernelLwMutexInfo> info, const SceSize *size);

static void getter_intrinsics(EmuEnvState &env, Address code, Address data) {
    browser::install_hle_stub_intrinsics(env.kernel);
    auto &mem = env.mem;
    auto *texture = Ptr<SceGxmTexture>(data).get(mem);
    std::memset(texture, 0xff, sizeof(*texture));
    auto *param = Ptr<SceGxmProgramParameter>(data + 32).get(mem);
    param->component_count = 3;
    param->container_index = 11;
    param->array_size = 0x12345678;
    Ptr<SceGxmPrecomputedVertexState>(data + 64).get(mem)->uniform_buffers = Ptr<UniformBuffer>(data + 128);
    Ptr<SceGxmPrecomputedFragmentState>(data + 96).get(mem)->uniform_buffers = Ptr<UniformBuffer>(data + 132);
    *Ptr<UniformBuffer>(data + 128).get(mem) = UniformBuffer(data + 256);
    *Ptr<UniformBuffer>(data + 132).get(mem) = UniformBuffer(data + 512);

    auto jit = make_cpu(1, 0, mem);
    auto interpreter = make_cpu(1, 0, mem);
    interpreter->cpu = std::make_unique<InterpreterCPU>(interpreter.get(), 0);
    const auto check = [&](uint32_t nid, Address arg, uint32_t expected) {
        uint32_t stub[]{0xef000000, 0xe1a0f00e, nid, 0xef000042};
        env.kernel.patch_hle_stub(nid, stub);
        REQUIRE(mem_write(mem, code, stub, sizeof(stub)));
        for (auto *cpu : {interpreter.get(), jit.get()}) {
            write_pc(*cpu, code);
            write_lr(*cpu, code + 12);
            write_reg(*cpu, 0, arg);
            REQUIRE(run(*cpu) == 0 && cpu->svc_called && cpu->svc == 0x42);
            REQUIRE(read_reg(*cpu, 0) == expected);
        }
        code += sizeof(stub);
    };
    for (uint32_t type = 0; type < 8; ++type) {
        texture->type = type;
        check(0xf65d4917, data, type << 29);
    }
    check(0xbd2998d1, data + 32, 3);
    check(0xdba8d061, data + 32, 0x12345678);
    check(0xbe5a68ef, data + 64, data + 256);
    check(0xcecb584a, data + 96, data + 512);
    std::puts("Five GXM getters: interpreter and JIT passed");
}

EM_JS(void, supply_aot, (const uint8_t *bytes, uint32_t length), {
    Module['vita3kAotModule'] = new WebAssembly.Module(Module['vita3kHostBytes'](bytes, length).slice());
});

struct SceGxmContext;
struct SceGxmCommandList;
DECL_EXPORT(int, sceGxmCreateDeferredContext, SceGxmDeferredContextParams *, Ptr<SceGxmContext> *);
DECL_EXPORT(int, sceGxmSetDeferredContextVdmBuffer, SceGxmContext *, Ptr<void>, uint32_t);
DECL_EXPORT(int, sceGxmSetDeferredContextVertexBuffer, SceGxmContext *, Ptr<void>, uint32_t);
DECL_EXPORT(int, sceGxmSetDeferredContextFragmentBuffer, SceGxmContext *, Ptr<void>, uint32_t);
DECL_EXPORT(int, sceGxmBeginCommandList, SceGxmContext *);
DECL_EXPORT(int, sceGxmEndCommandList, SceGxmContext *, SceGxmCommandList *);
DECL_EXPORT(int, sceGxmDestroyDeferredContext, SceGxmContext *);

// Only one AOT image can be installed per runtime. Include all fixtures
// and hand the same image to every Worker that executes the mutex loops.
static void setter_intrinsics(EmuEnvState &env, WasmJitCPU::AotBuildSpec &spec, std::vector<uint8_t> &image) {
    REQUIRE(browser::gxm_initialize(env) == 0);
    auto &mem = env.mem;
    const auto code = alloc(mem, 4096, "GXM setters");
    const auto data = alloc(mem, 4 * 4096, "GXM context and rings");
    REQUIRE(code && data);
    SceGxmDeferredContextParams params{};
    params.hostMem = Ptr<void>(data);
    params.hostMemSize = 2048;
    Ptr<SceGxmContext> ctx;
    REQUIRE(export_sceGxmCreateDeferredContext(env, 1, "test", &params, &ctx) == 0);
    auto *context = ctx.get(mem);
    REQUIRE(export_sceGxmSetDeferredContextVdmBuffer(env, 1, "test", context, Ptr<void>(data + 4096), 4096) == 0);
    REQUIRE(export_sceGxmSetDeferredContextVertexBuffer(env, 1, "test", context, Ptr<void>(data + 8192), 4096) == 0);
    REQUIRE(export_sceGxmSetDeferredContextFragmentBuffer(env, 1, "test", context, Ptr<void>(data + 12288), 4096) == 0);
    const auto layout = browser::gxm_context_intrinsic_layout();
    const Address texture = data + 2048;
    const auto dirty = Ptr<uint8_t>(data + layout.dirty_state_mask).get(mem);
    const auto mode = Ptr<uint32_t>(data + layout.depth).get(mem);
    const Address output = texture + 16, program = data + 2304, gxp = data + 2560;
    constexpr uint32_t nids[] = {
        0xfa695fd7, 0x416764e3, 0x1ca9fe0b, 0xb65ee6f7, 0x29c34df5, 0xf32cbf34,
        0x895df2e9, 0xc697cae5, 0xa824eb24, 0xc68015e4, 0xea0fc310,
        0x4281763e, 0x126cdaa3, 0x8699ecf4, 0xfa22f6cc, 0xb79e43dd, 0x855814c4,
        0xe1ca72ae, 0x14bd831f, 0xfd93209d, 0x814f61eb, 0x97118913, 0x7b1fabb6
    };
    struct Case {
        unsigned id;
        Address arg0;
        uint32_t arg1;
        bool slow = false, null_source = false;
        uint32_t type = 1;
        bool deferred = false, active = true;
        size_t used = 4;
        uint32_t count = 4;
    };
    std::vector<Case> cases = {
        {0, texture, 6}, {0, 0, 1, true}, {0, texture, 3, false, false, 6},
        {1, texture, 5}, {1, 0, 1, true}, {1, texture, 3, true, false, 6},
        {2, texture, 0}, {2, texture, 0x200}, {2, texture, 2}, {2, 0, 1, true}, {2, texture, 0, true, false, 6},
        {3, texture, 0}, {3, texture, 63}, {3, texture, 64, true}, {3, 0, 1, true}, {3, texture, 1, true, false, 6},
        {4, data, 0}, {4, data, 15}, {4, data, 16, true}, {4, 0, 1, true}, {4, data, 1, true, true},
        {5, data, SCE_GXM_DEPTH_WRITE_ENABLED}, {5, 0, SCE_GXM_DEPTH_WRITE_DISABLED, true},
        {5, data, SCE_GXM_DEPTH_WRITE_DISABLED},
    };
    for (unsigned id : {6, 9, 10}) {
        const unsigned limit = id == 6 ? 16 : 14;
        cases.insert(cases.end(), {{id, data, 0}, {id, data, limit - 1}, {id, data, limit, true},
            {id, 0, limit, true}, {id, data, limit, true, true}, {id, data, 0, true, true}});
    }
    for (unsigned id : {7, 8})
        cases.insert(cases.end(), {{id, data, texture}, {id, data, 0, true}, {id, 0, texture, true}});
    for (unsigned id : {11, 12, 13, 14}) {
        cases.push_back({id, 0, 0, true});
        for (unsigned type = 0; type < 8; ++type) {
            for (unsigned value : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, UINT32_MAX}) {
                const bool cube = type == 2 || type == 7;
                const bool slow = cube ? value != 2 : type && (value == 1 || (value >= 4 && value <= 7));
                cases.push_back({id, texture, value, slow, false, type});
            }
        }
    }
    cases.insert(cases.end(), {{15, 0, 2, true}, {15, texture, 3, true, false, 6},
        {16, 0, data, true}, {16, texture, 0}, {16, texture, 0x1234567b}});
    for (unsigned value = 0; value < 32; ++value)
        cases.push_back({15, texture, value});
    for (unsigned id : {17, 18, 19, 20}) {
        cases.insert(cases.end(), {{id, 0, 1, true}, {id, data, 1, true, false, 1, true},
            {id, data, 0}, {id, data, 1}});
    }
    cases.push_back({20, data, 1, true, false, 1, false, false});
    for (unsigned id : {21, 22}) {
        cases.insert(cases.end(), {{id, 0, output, true}, {id, data, 0, true}, {id, data, output},
            {id, data, output, true, false, 1, true}});
        const auto reserve = [&](size_t used, uint32_t count, bool slow) {
            cases.push_back({id, data, output, slow, false, 1, false, true, used, count});
        };
        reserve(4080, 4, false);
        reserve(4084, 4, true);
        reserve(1, 4, true);
        reserve(8, 0, true);
        reserve(4, 0x40000000, true);
        reserve(0xfffffffc, 4, true);
        if constexpr (sizeof(size_t) == 8) reserve(uint64_t{1} << 32, 4, true);
    }
    struct Result { std::array<uint8_t, 2068> bytes; uint32_t r0; };
    std::vector<Result> reference(cases.size());
    const auto set = [&](uint32_t off, uint32_t value) { *Ptr<uint32_t>(data + off).get(mem) = value; };
    const auto set_stage = [&](const browser::GxmUniformLayout &u, const Case &c) {
        set(u.program, c.id >= 21 ? program : 0);
        *Ptr<uint32_t>(program + u.gxp).get(mem) = gxp;
        *Ptr<uint32_t>(gxp + layout.uniform_count).get(mem) = c.count;
        *Ptr<size_t>(data + u.used).get(mem) = c.used;
        *Ptr<uint8_t>(data + u.reserved).get(mem) = 0;
        std::memset(Ptr<void>(data + u.buffers).get(mem), 0, sizeof(UniformBuffers));
    };
    browser::HleTrampolines page;
    enum Backend { Hle, Interpreter, Lazy, Aot };
    for (auto backend : {Hle, Interpreter, Lazy, Aot}) {
        if (backend == Hle || backend == Interpreter) {
            REQUIRE(setenv("VITA3K_HLE_INTRINSICS", backend == Hle ? "0" : "1", 1) == 0);
            page = browser::install_hle_stub_intrinsics(env.kernel, &mem);
            REQUIRE(bool(env.kernel.patch_hle_stub) == (backend != Hle));
            for (size_t i = 0; i < std::size(nids); ++i) {
                uint32_t stub[]{0xef000000, 0xe1a0f00e, nids[i], 0xef000042};
                if (backend != Hle) {
                    REQUIRE(page.entries[i] && mem.page_permissions[page.base >> 12] == MemPerm::ReadExecute);
                    env.kernel.patch_hle_stub(nids[i], stub);
                    REQUIRE(stub[3] == 0xef000042);
                }
                REQUIRE(mem_write(mem, code + i * 16, stub, sizeof(stub)));
            }
        }
        if (backend == Aot) {
            spec.code.push_back({code, std::size(nids) * 16});
            for (size_t i = 0; i < std::size(nids); ++i) {
                spec.function_roots.push_back(WasmJitCPU::aot_location(code + i * 16));
                spec.function_roots.push_back(WasmJitCPU::aot_location(code + i * 16 + 12));
            }
            browser::add_hle_trampolines(spec, page);
            std::string report;
            REQUIRE(WasmJitCPU::build_aot(mem, spec, image, report));
            supply_aot(image.data(), image.size());
            // Both the patched module and the generated ARM code must
            // participate in code verification, even for an otherwise valid image.
            for (const auto address : {code, page.base}) {
                uint32_t saved;
                constexpr uint32_t svc = 0xef000000;
                REQUIRE(mem_read(mem, address, &saved, sizeof(saved)) && saved != svc);
                REQUIRE(mem_set_permissions(mem, address, 4096, MemPerm::ReadWrite));
                REQUIRE(mem_write(mem, address, &svc, sizeof(svc)));
                REQUIRE(mem_set_permissions(mem, address, 4096, MemPerm::ReadExecute));
                REQUIRE(WasmJitCPU::load_aot(mem, report) == -1 && report.find("guest code") != std::string::npos);
                REQUIRE(mem_set_permissions(mem, address, 4096, MemPerm::ReadWrite));
                REQUIRE(mem_write(mem, address, &saved, sizeof(saved)));
                REQUIRE(mem_set_permissions(mem, address, 4096, MemPerm::ReadExecute));
            }
            REQUIRE(WasmJitCPU::load_aot(mem, report) == 1);
        }
        auto cpu = make_cpu(1, 0, mem);
        if (backend == Hle || backend == Interpreter)
            cpu->cpu = std::make_unique<InterpreterCPU>(cpu.get(), 0);
        for (size_t i = 0; i < std::size(cases); ++i) {
            const auto &c = cases[i];
            const auto pc = code + c.id * 16;
            auto *t = Ptr<SceGxmTexture>(texture).get(mem);
            std::memset(t, 0xa5, sizeof(*t));
            t->type = c.type;
            set(layout.type, c.deferred ? SCE_GXM_CONTEXT_TYPE_DEFERRED : SCE_GXM_CONTEXT_TYPE_IMMEDIATE);
            *Ptr<uint8_t>(data + layout.active).get(mem) = c.active;
            set(layout.cull, 0);
            set(layout.depth_func, 0);
            set(layout.polygon, 0);
            set(layout.viewport, 0);
            set_stage(layout.vertex, c);
            set_stage(layout.fragment, c);
            *Ptr<uint32_t>(output).get(mem) = 0xfeedface;
            std::memset(Ptr<void>(data + layout.streams).get(mem), 0, 16 * sizeof(StreamData));
            std::memset(Ptr<uint8_t>(data + layout.textures).get(mem), 0x33, 16 * 16);
            *Ptr<uint32_t>(data + layout.fragment_dirty).get(mem) = 0x42;
            *mode = SCE_GXM_DEPTH_WRITE_ENABLED;
            *dirty = browser::DIRTY_PROGRAMS | (c.id == 5 ? browser::DIRTY_CULL_MODE : browser::DIRTY_FRONT_DEPTH_WRITE);
            const auto r2 = c.null_source ? 0u : texture;
            write_pc(*cpu, pc);
            write_lr(*cpu, pc + 12);
            write_sp(*cpu, data + 4096);
            write_reg(*cpu, 0, c.arg0);
            write_reg(*cpu, 1, c.arg1);
            write_reg(*cpu, 2, r2);
            for (uint32_t r = 4; r <= 11; ++r) write_reg(*cpu, r, 100 + r);
            REQUIRE(run(*cpu) == 0 && cpu->svc_called);
            if (cpu->svc != (backend == Hle || c.slow ? 0 : 0x42))
                std::fprintf(stderr, "backend %d case %zu nid %08x arg %08x type %u svc %u\n", backend, i, nids[c.id], c.arg1, c.type, cpu->svc);
            REQUIRE(cpu->svc == (backend == Hle || c.slow ? 0 : 0x42));
            if (!cpu->svc) {
                REQUIRE(read_reg(*cpu, 0) == c.arg0 && read_reg(*cpu, 1) == c.arg1 && read_reg(*cpu, 2) == r2);
                REQUIRE(read_lr(*cpu) == pc + 12);
                uint32_t nid;
                REQUIRE(mem_read(mem, read_pc(*cpu) + 4, &nid, sizeof(nid)) && nid == nids[c.id]);
                REQUIRE(call_import(env, *cpu, nid, 1));
                REQUIRE(run(*cpu) == 0 && cpu->svc_called && cpu->svc == 0x42);
            }
            REQUIRE(read_sp(*cpu) == data + 4096 && read_lr(*cpu) == pc + 12);
            for (uint32_t r = 4; r <= 11; ++r) REQUIRE(read_reg(*cpu, r) == 100 + r);
            Result result;
            REQUIRE(mem_read(mem, data, result.bytes.data(), result.bytes.size()));
            result.r0 = read_reg(*cpu, 0);
            if (backend == Hle) reference[i] = result;
            else REQUIRE(reference[i].r0 == result.r0 && reference[i].bytes == result.bytes);
            if (c.id == 5 || (c.id >= 17 && c.id <= 20)) {
                const bool changed = c.arg0 && !c.deferred && c.active
                    && (c.id == 5 ? c.arg1 != SCE_GXM_DEPTH_WRITE_ENABLED : c.arg1 != 0);
                const auto bit = c.id == 5 ? 1u : 1u << (c.id - 16);
                REQUIRE(result.r0 == c.arg0);
                REQUIRE(*dirty == (browser::DIRTY_PROGRAMS | (c.id == 5 ? 2 : 1) | (changed ? bit : 0)));
            }
            if ((c.id == 6 || c.id == 9 || c.id == 10) && c.slow)
                REQUIRE(result.r0 == uint32_t(!c.arg0 || !r2 ? SCE_GXM_ERROR_INVALID_POINTER : SCE_GXM_ERROR_INVALID_VALUE));
            if (c.id >= 11 && c.id <= 14 && c.slow && c.arg0)
                REQUIRE(result.r0 == uint32_t(SCE_GXM_ERROR_UNSUPPORTED));
        }
        if (backend == Aot) REQUIRE(static_cast<WasmJitCPU &>(*cpu->cpu).regions_formed() == 0);
    }
    set(layout.type, SCE_GXM_CONTEXT_TYPE_DEFERRED);
    *Ptr<uint8_t>(data + layout.active).get(mem) = false;
    set(layout.vertex.program, 0);
    set(layout.fragment.program, 0);
    *mode = SCE_GXM_DEPTH_WRITE_DISABLED;
    REQUIRE(export_sceGxmBeginCommandList(env, 1, "test", context) == 0);
    REQUIRE(!*dirty);
    auto cpu = make_cpu(1, 0, mem);
    write_pc(*cpu, code + 5 * 16);
    write_lr(*cpu, code + 5 * 16 + 12);
    write_reg(*cpu, 0, data);
    write_reg(*cpu, 1, SCE_GXM_DEPTH_WRITE_ENABLED);
    REQUIRE(run(*cpu) == 0 && cpu->svc == 0x42 && *dirty);
    alignas(8) uint8_t list[32]{};
    REQUIRE(export_sceGxmEndCommandList(env, 1, "test", context, reinterpret_cast<SceGxmCommandList *>(list)) == 0);
    renderer::CommandList *commands;
    std::memcpy(&commands, list, sizeof(commands));
    renderer::CommandHelper last(commands->last);
    REQUIRE(!*dirty && last.pop<renderer::GXMState>() == renderer::GXMState::DepthWriteEnable);
    REQUIRE(last.pop<bool>() && last.pop<SceGxmDepthWriteMode>() == SCE_GXM_DEPTH_WRITE_ENABLED);
    REQUIRE(export_sceGxmDestroyDeferredContext(env, 1, "test", context) == 0);
    free(mem, data);
    free(mem, code);
    REQUIRE(browser::gxm_terminate(env) == 0);
    std::puts("23 GXM setters: HLE, interpreter, lazy JIT, AOT and deferred depth flush passed");
}

static void concurrent_write_epochs(MemState &mem, Address code, bool aot);

static void aot_worker_exits(MemState &mem, Address entry, Address target, Address spin, Address signal) {
    auto cpu = make_cpu(1, 0, mem);
    auto &jit = static_cast<WasmJitCPU &>(*cpu->cpu);
    jit.set_reg(4, target);
    jit.set_pc(entry);
    REQUIRE(jit.run() == 0 && cpu->svc_called && jit.get_reg(0) == 1);
    REQUIRE(jit.regions_formed() == 0);
    const auto hits = jit.cache_hits();
    std::thread rewrite([&] {
        constexpr uint32_t mov = 0xe3a00002;
        REQUIRE(mem_write(mem, target, &mov, sizeof(mov)));
        WasmJitCPU::retire_aot(target, sizeof(mov));
    });
    rewrite.join();
    jit.set_pc(entry);
    REQUIRE(jit.run() == 0 && cpu->svc_called && jit.get_reg(0) == 2);
    REQUIRE(jit.regions_formed() > 0);

    const auto ordinary = jit.pump_counters();
    REQUIRE(ordinary.host_entries == 2 && ordinary.version_syncs == 1);
    REQUIRE(jit.cache_hits() > hits);

    // A covered slice between the foreign write and the next AOT miss
    // must leave the lazy cache's observed code epoch alone.
    std::thread patch([&] {
        constexpr uint32_t mov = 0xe3a00003;
        REQUIRE(mem_write(mem, target, &mov, sizeof(mov)));
    });
    patch.join();
    jit.set_pc(spin);
    jit.set_reg(4, signal);
    REQUIRE(jit.run_slice(64) == WasmJitCPU::slice_yield);
    const auto covered = jit.pump_counters();
    REQUIRE(covered.version_syncs == 1 && covered.entry_evicted == 0);
    jit.set_pc(entry);
    jit.set_reg(4, target);
    REQUIRE(jit.run_slice(64) == 0 && cpu->svc_called && jit.get_reg(0) == 3);
    const auto resumed = jit.pump_counters();
    REQUIRE(resumed.entry_evicted == 1 && resumed.select_stale == 0);

    // A normal run yields even without an import. With a much larger
    // explicit budget, stop must be observed between generated calls.
    jit.set_pc(spin);
    jit.set_reg(4, signal);
    jit.set_reg(0, 1);
    REQUIRE(jit.run() == 0 && !cpu->svc_called);
    auto *flag = Ptr<uint32_t>(signal).get(mem);
    __atomic_store_n(flag, 0u, __ATOMIC_RELEASE);
    std::thread stopper([&] {
        while (!__atomic_load_n(flag, __ATOMIC_ACQUIRE))
            std::this_thread::yield();
        jit.stop();
    });
    jit.set_pc(spin);
    REQUIRE(jit.run_slice(1ull << 34) == 1);
    stopper.join();
    REQUIRE(!cpu->svc_called);
}

static void mutex_loops(EmuEnvState &env, Address code, Address data, Address stores) {
    auto &kernel = env.kernel;
    auto &mem = env.mem;
    kernel.mt_lwmutex_table = std::make_unique<vita3k::wasmjit::MtLwMutexTable>();
    constexpr auto light = SyncWeight::Light;
    const auto work = data + 64, take = code + 0x80, release = code + 0xa0;
    const uint32_t lock_stub[]{0xef000000, 0xe1a0f00e, 0x46e7be7b};
    const uint32_t unlock_stub[]{0xef000000, 0xe1a0f00e, 0x120afc8c};
    REQUIRE(mem_write(mem, take, lock_stub, sizeof(lock_stub)));
    REQUIRE(mem_write(mem, release, unlock_stub, sizeof(unlock_stub)));
    guest_thread_fixture::Arm p(code);
    p.emit(0xe1a00006); // mov r0,r6 (workarea)
    p.emit(0xe3a01001);
    p.call(take);
    p.load(3, 0);
    p.emit(0xe2833001);
    p.store(3, 0);
    p.emit(0xe1a00006);
    p.emit(0xe3a01001);
    p.call(release);
    p.emit(0xe2555001);
    p.emit(0x1a000000 | (((code - (p.pc() + 8)) >> 2) & 0xffffff));
    p.emit(0xef000042);
    p.finish(mem);
    std::array<SceUID, 4> ids;
    for (auto &id : ids) {
        id = kernel.get_next_uid();
        auto thread = std::make_shared<ThreadState>(id, kernel, mem);
        thread->status = ThreadStatus::run;
        thread->priority = 0x60;
        kernel.threads.emplace(id, thread);
    }
    SceUID uid;
    REQUIRE(mutex_create(&uid, kernel, mem, "test", "guest", ids[0], 0, 0,
        Ptr<SceKernelLwMutexWork>(work), light) == 0);
    std::vector<uint8_t> image;
    for (bool aot : {false, true}) {
        if (aot) {
            WasmJitCPU::AotBuildSpec spec;
            spec.code.push_back({code, release + 12 - code});
            for (auto pc : {code, take, release})
                spec.function_roots.push_back(WasmJitCPU::aot_location(pc));
            // Keep the spin loop outside the SVC's continuation so
            // retiring the target leaves the stop probe in AOT.
            const Address spin = code + 0xc0, entry = spin + 8, target = entry + 4;
            constexpr uint32_t exits[]{
                0xe5840000, 0xeafffffe, // str r0,[r4]; b .
                0xe12fff14, // bx r4
                0xe3a00001, 0xef000000, // mov r0,#1; svc
            };
            REQUIRE(mem_write(mem, spin, exits, sizeof(exits)));
            spec.code.push_back({spin, sizeof(exits)});
            spec.code.push_back({stores, 12});
            for (auto pc : {entry, target, spin, stores})
                spec.function_roots.push_back(WasmJitCPU::aot_location(pc));
            setter_intrinsics(env, spec, image);
            concurrent_write_epochs(mem, stores, true);
            aot_worker_exits(mem, entry, target, spin, data + 256);
        }
        const auto execute = [&](unsigned i, unsigned iterations, bool uncontended) {
            const auto tid = ids[i];
            auto cpu = make_cpu(tid, i, mem);
            auto &jit = static_cast<WasmJitCPU &>(*cpu->cpu);
            jit.set_inline_mutex_table(kernel.mt_lwmutex_table.get());
            jit.set_pc(code);
            jit.set_cpsr(0x10);
            jit.set_reg(4, data);
            jit.set_reg(5, iterations);
            jit.set_reg(6, work);
            unsigned yields = 0;
            for (;;) {
                const auto before = jit.instructions_executed();
                const auto reason = jit.run_slice(65536);
                // AOT polls on transfers and back edges. Its final forward
                // path here fits in one 15-instruction loop iteration.
                const auto ticks = jit.instructions_executed() - before;
                REQUIRE(ticks <= 65536 + (aot ? 14 : 0));
                if (reason == WasmJitCPU::slice_yield) {
                    REQUIRE(ticks >= 65536 - 14);
                    ++yields;
                    continue;
                }
                REQUIRE(reason == 0 && cpu->svc_called);
                if (cpu->svc == 0x42)
                    break;
                REQUIRE(!uncontended && cpu->svc == 0 && jit.get_reg(0) == work && jit.get_reg(1) == 1);
                const auto pc = jit.get_pc();
                REQUIRE(pc == take + 4 || pc == release + 4);
                const auto result = pc == take + 4
                    ? mutex_lock(kernel, mem, "test", tid, uid, 1, nullptr, light)
                    : mutex_unlock(kernel, "test", tid, uid, 1, light);
                REQUIRE(result == 0);
                jit.set_reg(0, 0);
            }
            REQUIRE(jit.instructions_executed() == 15ull * iterations + 1);
            REQUIRE((jit.regions_formed() == 0) == aot);
            if (uncontended) {
                REQUIRE(yields > 0);
                const auto profile = jit.get_profile();
                REQUIRE(profile.find("mutex_take=10000 mutex_release=10000 mutex_fallback=0 ") != std::string::npos);
                REQUIRE(profile.find("svc_exits=1 ") != std::string::npos);
            }
        };
        auto *counter = Ptr<uint32_t>(data).get(mem);
        *counter = 0;
        execute(0, 10000, true);
        REQUIRE(*counter == 10000);
        *counter = 0;
        std::barrier ready(4);
        std::array<std::thread, 4> workers;
        for (unsigned i = 0; i < workers.size(); ++i)
            workers[i] = std::thread([&, i] {
                if (aot)
                    supply_aot(image.data(), image.size());
                ready.arrive_and_wait();
                execute(i, 2000, false);
            });
        for (auto &worker : workers)
            worker.join();
        REQUIRE(*counter == 8000);
        std::printf("%s LwMutex: 10000 pairs without mutex SVCs, 8000 protected increments across 4 workers passed\n", aot ? "AOT" : "lazy");
    }
    auto &slot = kernel.mt_lwmutex_table->entries[vita3k::wasmjit::mt_lwmutex_index(work)];
    const Ptr<SceKernelLwMutexWork> unaligned(data + 257);
    REQUIRE(mem_write(mem, unaligned.address() + offsetof(SceKernelLwMutexWork, uid), &uid, sizeof(uid)));
    REQUIRE(export_sceKernelLockLwMutex(env, ids[0], "test", unaligned, 0, nullptr) == SCE_KERNEL_ERROR_ILLEGAL_COUNT);
    REQUIRE(slot.try_change(work, uid, ids[0], 1, false));
    kernel.threads.erase(ids[0]);
    const Ptr<SceKernelLwMutexInfo> info(data + 128);
    const SceSize size = sizeof(SceKernelLwMutexInfo);
    info.get(mem)->size = size;
    REQUIRE(export__sceKernelGetLwMutexInfoById(env, ids[1], "test", uid, info, &size) == 0);
    REQUIRE(info.get(mem)->currentCount == 1 && info.get(mem)->currentOwnerId == ids[0]);
    REQUIRE(mutex_close(kernel, "test", ids[1], uid, light, HandleClose::Delete) == 0);
    for (auto id : ids)
        kernel.threads.erase(id);
}

static void concurrent_write_epochs(MemState &mem, Address code, bool aot) {
    constexpr unsigned page_size = 4096, rounds = 128;
    constexpr unsigned chunk = MemState::pages_per_chunk * page_size;
    const auto storage = alloc(mem, 3 * chunk, "epoch stores");
    REQUIRE(storage);
    const Address data = (storage + chunk) & ~(chunk - 1);
    const auto compare = [&](uint32_t epoch) {
        for (auto start : {data - 9 * page_size, data - 1, data, data + 1, data + 2 * page_size})
            for (auto size : {page_size, 3 * page_size, 9 * page_size + 1, chunk + 1})
                for (auto check : {0u, epoch - 1, epoch, epoch + 1, UINT32_MAX})
                    REQUIRE(mem_written_since(mem, start, size, check)
                        == (mem_written_epoch(mem, start, size) >= check));
    };
    const auto page = data / page_size;
    auto cpu = make_cpu(1, 0, mem);
    const auto store = [&](Address addr) {
        write_pc(*cpu, code);
        write_reg(*cpu, 4, addr);
        REQUIRE(run(*cpu) == 0 && cpu->svc_called);
    };

    auto epoch = mem_next_write_epoch(mem);
    for (unsigned offset = 1; offset < 8; ++offset) {
        const auto start = data + offset * page_size;
        mem_mark_written(mem, start + 15 * page_size, 1);
        for (int drained = 0; drained < 2; ++drained) {
            REQUIRE(!mem_written_since(mem, start, 15 * page_size, epoch));
            REQUIRE(mem_written_since(mem, start, 15 * page_size + 1, epoch));
            if (!drained) mem_next_write_epoch(mem);
        }
        epoch = mem.write_epoch;
    }
    std::barrier boundary(5);
    const auto drain = [&] {
        for (unsigned i = 0; i < rounds; ++i) {
            boundary.arrive_and_wait();
            const auto next = mem_next_write_epoch(mem);
            REQUIRE(next == epoch + 1 || next == epoch + 2);
            REQUIRE(mem_written_since(mem, data, 4, epoch));
            boundary.arrive_and_wait();
        }
    };
    std::thread first(drain), second(drain);
    std::thread adjacent([&] {
        for (unsigned i = 0; i < rounds; ++i) {
            boundary.arrive_and_wait();
            mem_mark_written(mem, data + 3 * page_size, 1);
            boundary.arrive_and_wait();
        }
    });
    std::thread reader([&] {
        for (unsigned i = 0; i < rounds; ++i) {
            boundary.arrive_and_wait();
            for (unsigned n = 0; n < 16; ++n) {
                REQUIRE(mem_written_since(mem, data - 8 * page_size, 16 * page_size, epoch));
                REQUIRE(!mem_written_since(mem, data - 8 * page_size, 8 * page_size, epoch));
            }
            boundary.arrive_and_wait();
        }
    });
    for (unsigned i = 0; i < rounds; ++i) {
        store(data);
        const auto previous = mem.write_epochs[page + 1];
        boundary.arrive_and_wait();
        store(data + 2 * page_size - 4);
        boundary.arrive_and_wait();
        REQUIRE(mem.write_epoch == epoch + 2);
        REQUIRE(!mem.dirty_pages[page] && mem.write_epochs[page] == epoch);
        REQUIRE(mem.write_epochs[page + 1] >= previous);
        REQUIRE(mem_written_epoch(mem, data + page_size, 4) >= epoch);
        REQUIRE(mem_written_epoch(mem, data + 2 * page_size, 4) >= epoch);
        REQUIRE(mem_written_epoch(mem, data + 3 * page_size, 1) >= epoch);
        compare(epoch);
        epoch += 2;
        store(data);
        REQUIRE(mem.dirty_pages[page] == 1 && mem.write_epochs[page] == epoch - 2);
        REQUIRE(mem_written_epoch(mem, data, 4) == epoch);
        // Start each race with a clean page so a late mark from the
        // previous round cannot satisfy the next round's check.
        epoch = mem_next_write_epoch(mem);
        REQUIRE(mem.write_epochs[page] == epoch - 1);
        REQUIRE(!mem.dirty_pages[page + 1] && mem.write_epochs[page + 1] < epoch);
    }
    first.join();
    second.join();
    adjacent.join();
    reader.join();
    mem.write_epoch = UINT32_MAX;
    mem_mark_written(mem, data - 1, page_size + 2);
    compare(UINT32_MAX);
    browser::CachedTexture cached{.source = data + 4 * page_size, .footprint = 4};
    REQUIRE(!cached.unchanged(mem, UINT32_MAX));
    cached.checked_epoch = UINT32_MAX;
    REQUIRE(cached.unchanged(mem, UINT32_MAX));
    REQUIRE(mem_next_write_epoch(mem) == 1);
    REQUIRE(!cached.unchanged(mem, 1));
    mem_mark_written(mem, cached.source, 1);
    mem_mark_written(mem, data, 1);
    compare(1);
    REQUIRE(mem_next_write_epoch(mem) == 2);
    REQUIRE(!cached.unchanged(mem, 2));
    cached.checked_epoch = 2;
    REQUIRE(cached.unchanged(mem, 2));
    compare(2);
    REQUIRE(!mem_written_since(mem, data, 1, UINT32_MAX));
    REQUIRE(mem_written_since(mem, data, 3 * page_size, UINT32_MAX));
    REQUIRE((static_cast<WasmJitCPU &>(*cpu->cpu).regions_formed() == 0) == aot);
    free(mem, storage);
    std::puts("Guest stores before, during and after competing epoch drains passed");
}

// Force the proxy queue's allocation-failure path on just the cancelling pthread.
static thread_local bool reject_proxy;
extern "C" bool __real_emscripten_proxy_async(em_proxying_queue *, pthread_t, void (*)(void *), void *);
extern "C" bool __wrap_emscripten_proxy_async(em_proxying_queue *queue, pthread_t target, void (*fn)(void *), void *arg) {
    return !reject_proxy && __real_emscripten_proxy_async(queue, target, fn, arg);
}

static void busy_scene_release(EmuEnvState &env, Address storage) {
    REQUIRE(setenv("VITA3K_ASYNC_SCENES", "1", 1) == 0);
    MAIN_THREAD_EM_ASM({
        let header;
        let pendingPresent;
        Module['vita3kThreadCall'] = (operation, args) => {
            if (operation === 'gxm-ring') {
                const bytes = Module['vita3kHostBytes'](args[0], 32);
                header = new Int32Array(bytes.buffer, bytes.byteOffset, 8);
                Atomics.store(header, 7, 0);
            }
            if (operation === 'gxm-read') {
                Module['vita3kHostBytes'](args[1], args[2] * args[3] * args[4]).fill(0x55);
                Atomics.sub(header, 7, 1);
                return 0;
            }
            if (operation === 'gxm-present') {
                if (args[0] === 1)
                    return new Promise(resolve => { pendingPresent = { generation: args[7], resolve }; });
                if (pendingPresent.generation === args[7]) throw Error('session did not restart');
                pendingPresent.resolve(-2);
                pendingPresent = null;
                Atomics.sub(header, 7, 1);
                return 1;
            }
            if (operation === 'gxm-terminate') {
                Atomics.sub(header, 7, 1);
                if (Module['rejectTerminate']) {
                    Module['rejectTerminate'] = false;
                    return -1;
                }
            }
            if (!['gxm-init-v2', 'gxm-ring', 'gxm-terminate'].includes(operation)) throw Error(operation);
            return 0;
        };
    });
    REQUIRE(browser::gxm_initialize(env) == 0);
    std::unique_ptr<renderer::Context> ctx;
    REQUIRE(renderer::create_context(*env.renderer, ctx));
    ctx->alloc_func = renderer::generic_command_allocate;
    ctx->free_func = renderer::generic_command_free;

    const Ptr<SceGxmSyncObject> gate(storage);
    auto *sync = new (gate.get(env.mem)) SceGxmSyncObject{};
    sync->timestamp_ahead = 4;
    const Ptr<SceGxmVertexProgram> slot(storage + sizeof(*sync));
    auto *vp = new (slot.get(env.mem)) SceGxmVertexProgram{};
    auto a = std::make_unique<browser::WebGPUVertexProgram>();
    constexpr size_t payload = 1 << 20;
    a->data->gxp_bytes.resize(payload);
    vp->renderer_data = std::move(a);
    REQUIRE(renderer::add_command(ctx.get(), renderer::CommandOpcode::SignalSyncObject, nullptr, gate, 1u));
    REQUIRE(renderer::add_command(ctx.get(), renderer::CommandOpcode::WaitSyncObject, nullptr, gate, 2u));
    renderer::set_program(*env.renderer, ctx.get(), slot, false);
    auto first = std::move(vp->renderer_data);
    auto b = std::make_unique<browser::WebGPUVertexProgram>();
    const auto *bound = b->data;
    vp->renderer_data = std::move(b);
    renderer::set_program(*env.renderer, ctx.get(), slot, false);
    REQUIRE(renderer::add_command(ctx.get(), renderer::CommandOpcode::SignalSyncObject, nullptr, gate, 3u));
    renderer::submit_command_list(*env.renderer, ctx.get(), ctx->command_list);
    REQUIRE(renderer::add_command(ctx.get(), renderer::CommandOpcode::WaitSyncObject, nullptr, gate, 4u));
    renderer::submit_command_list(*env.renderer, ctx.get(), ctx->command_list);

    // The first list owns A until the rebind. The second cannot finish
    // until after we measure, so queue-idle reclamation would fail here.
    constexpr int timeout_us = 5'000'000;
    REQUIRE(renderer::wishlist(sync, 1, timeout_us) == renderer::SyncWaitResult::Ready);
    // The consumer is stuck at timestamp 2. A queued list must already
    // separate writes made on opposite sides of its submission.
    const uint32_t before = mem_next_write_epoch(env.mem);
    mem_mark_written(env.mem, storage, 1);
    REQUIRE(renderer::add_command(ctx.get(), renderer::CommandOpcode::Nop, nullptr, 0));
    REQUIRE(renderer::add_command(ctx.get(), renderer::CommandOpcode::Nop, nullptr, 0));
    renderer::submit_command_list(*env.renderer, ctx.get(), ctx->command_list);
    REQUIRE(!mem_written_since(env.mem, storage, 1, before + 1));
    mem_mark_written(env.mem, storage, 1);
    REQUIRE(mem_written_since(env.mem, storage, 1, before + 1));
    first.reset();
    const auto pending = mallinfo().uordblks;
    renderer::subject_done(sync, 2);
    REQUIRE(renderer::wishlist(sync, 3, timeout_us) == renderer::SyncWaitResult::Ready);
    REQUIRE(mallinfo().uordblks + payload <= pending);
    REQUIRE(bound->refs == 2);
    renderer::subject_done(sync, 4);
    renderer::destroy_context(*env.renderer, ctx);
    REQUIRE(bound->refs == 1);
    vp->~SceGxmVertexProgram();
    sync->~SceGxmSyncObject();
    REQUIRE(browser::gxm_terminate(env) == 0);
    std::puts("GXM program payload reclaimed with the next list blocked");
}

DECL_EXPORT(int, sceGxmInitialize, const SceGxmInitializeParams *);
DECL_EXPORT(int, sceGxmTerminate);
DECL_EXPORT(int, sceGxmDisplayQueueAddEntry, Ptr<SceGxmSyncObject>, Ptr<SceGxmSyncObject>, Ptr<const void>);
DECL_EXPORT(int, sceGxmDisplayQueueFinish);

struct DisplayProbe {
    std::binary_semaphore entered{0}, resume{0};
    bool hold = false;
    std::vector<uint32_t> payloads;
};

struct BlockedPush {
    std::binary_semaphore waiting{0}, woken{0}, resume{0};
};
static thread_local BlockedPush *blocked_push = nullptr;

extern "C" int __real_pthread_cond_wait(pthread_cond_t *, pthread_mutex_t *);
extern "C" int __wrap_pthread_cond_wait(pthread_cond_t *cond, pthread_mutex_t *mutex) {
    auto *probe = blocked_push;
    if (!probe) return __real_pthread_cond_wait(cond, mutex);
    blocked_push = nullptr;
    // abort() needs the queue mutex, so it cannot notify before this wait.
    probe->waiting.release();
    const int result = __real_pthread_cond_wait(cond, mutex);
    // Model a delayed wakeup before reacquiring the queue mutex. Only
    // display_submit_mutex should now keep teardown from freeing our slot.
    REQUIRE(pthread_mutex_unlock(mutex) == 0);
    probe->woken.release();
    probe->resume.acquire();
    REQUIRE(pthread_mutex_lock(mutex) == 0);
    return result;
}

static void display_callbacks(EmuEnvState &env, DisplayProbe &probe, Address stub, Address data) {
    const uint32_t callback[] = {0xef000000, 0xe1a0f00e, 0x12345679};
    REQUIRE(mem_write(env.mem, stub, callback, sizeof(callback)));
    const auto wait_deleted = [&] {
        std::unique_lock lock(env.kernel.mutex);
        REQUIRE(env.kernel.thread_deleted_cond.wait_for(lock, std::chrono::seconds(5), [&] {
            return env.kernel.threads.empty();
        }));
    };
    wait_deleted();
    const auto baseline = mem_available(env.mem);
    auto &gxm = env.gxm;
    enum Scenario { Slow, Empty, Large, AbortPush, AbortOld, AbortNew, AbortDisplay, FailedTerminate, Restart };
    for (auto scenario : {Slow, Empty, Large, AbortPush, AbortOld, AbortNew, AbortDisplay, FailedTerminate, Restart}) {
        env.display.abort = false;
        browser::scene_ring.failed = 0;
        probe.hold = scenario == Slow || scenario == AbortPush;
        probe.payloads.clear();
        const Ptr<SceGxmSyncObject> old(data), next(data + sizeof(SceGxmSyncObject));
        auto *first = new (old.get(env.mem)) SceGxmSyncObject{};
        auto *second = new (next.get(env.mem)) SceGxmSyncObject{};
        const uint32_t size = scenario == Empty ? 0 : scenario == Slow ? 512 : scenario == Large ? 513 : 5;
        SceGxmInitializeParams params{};
        params.displayQueueMaxPendingCount = scenario == Large ? 0 : 1;
        params.displayQueueCallback = Ptr<void>(stub);
        params.displayQueueCallbackDataSize = size;
        REQUIRE(export_sceGxmInitialize(env, 1, "test", &params) == 0);
        const auto available = mem_available(env.mem);
        const auto mask = size == 0 ? 0u : size == 512 ? 255u : size == 513 ? 127u : UINT32_MAX;
        REQUIRE(gxm.display_callback_free_mask == mask);
        REQUIRE(gxm.display_callback_slot_stride == ((size + 15) & ~15u));
        REQUIRE(bool(gxm.display_callback_pool) == bool(size));
        const auto submit = [&](uint32_t value) {
            REQUIRE(mem_write(env.mem, data + 1024, &value, sizeof(value)));
            REQUIRE(export_sceGxmDisplayQueueAddEntry(env, 1, "test", old, next, Ptr<const void>(size ? data + 1024 : 0)) == 0);
            if (scenario != AbortPush || value == 1) REQUIRE(mem_available(env.mem) == available);
        };
        if (scenario == Large) {
            REQUIRE(export_sceGxmDisplayQueueAddEntry(env, 1, "test", old, next, Ptr<const void>(UINT32_MAX - 3)) == SCE_GXM_ERROR_INVALID_POINTER);
            REQUIRE(gxm.display_callback_free_mask == mask);
        }
        if (scenario == AbortOld) first->timestamp_ahead = 1;
        if (scenario == AbortNew) second->timestamp_ahead = 1;
        if (scenario == AbortDisplay) env.display.abort = true;
        submit(1);
        if (scenario == Slow || scenario == AbortPush) {
            REQUIRE(probe.entered.try_acquire_for(std::chrono::seconds(5)));
            BlockedPush push;
            std::thread producer([&] {
                blocked_push = &push;
                submit(2);
            });
            REQUIRE(push.waiting.try_acquire_for(std::chrono::seconds(5)));
            REQUIRE(gxm.display_callback_free_mask == (mask & ~3u));
            if (scenario == AbortPush) {
                gxm.display_queue.abort();
                REQUIRE(push.woken.try_acquire_for(std::chrono::seconds(5)));
                probe.resume.release();
                gxm.display_host_thread.join();
                std::binary_semaphore stopping{0}, stopped{0};
                std::thread stop([&] {
                    stopping.release();
                    gxm.stop_display_queue(env.mem);
                    stopped.release();
                });
                stopping.acquire();
                REQUIRE(!stopped.try_acquire_for(std::chrono::milliseconds(100)));
                REQUIRE(gxm.display_callback_free_mask == (mask & ~2u));
                push.resume.release();
                producer.join();
                REQUIRE(stopped.try_acquire_for(std::chrono::seconds(5)));
                stop.join();
                REQUIRE(!gxm.display_callback_pool && !gxm.display_callback_free_mask);
            } else {
                probe.resume.release();
                push.resume.release();
                producer.join();
                for (uint32_t i = 3; i <= 40; ++i) submit(i);
            }
        } else if (scenario == AbortOld || scenario == AbortNew) {
            auto *gate = scenario == AbortOld ? first : second;
            {
                std::lock_guard lock(gate->lock);
                gate->being_deleted = true;
            }
            gate->cond.notify_all();
        }
        REQUIRE(export_sceGxmDisplayQueueFinish(env, 1, "test") == 0);
        if (scenario != AbortPush) REQUIRE(gxm.display_callback_free_mask == mask);
        if (scenario == FailedTerminate) MAIN_THREAD_EM_ASM({ Module['rejectTerminate'] = true; });
        REQUIRE(export_sceGxmTerminate(env, 1, "test") == (scenario == FailedTerminate ? SCE_GXM_ERROR_DRIVER : 0));
        REQUIRE(!gxm.initialized && !gxm.display_host_thread.joinable() && !gxm.display_callback_pool);
        REQUIRE(!gxm.display_callback_free_mask && !gxm.display_callback_slot_count && !gxm.display_callback_slot_stride);
        wait_deleted();
        REQUIRE(mem_available(env.mem) == baseline);
        const bool skipped = scenario == AbortOld || scenario == AbortNew || scenario == AbortDisplay;
        REQUIRE(probe.payloads.size() == (skipped ? 0 : scenario == Slow ? 40 : 1));
        for (size_t i = 0; i < probe.payloads.size(); ++i)
            REQUIRE(probe.payloads[i] == (size ? i + 1 : 0));
        first->~SceGxmSyncObject();
        second->~SceGxmSyncObject();
    }
    std::puts("Display callback payloads, slot reuse, cancellation, termination and reinit passed");
}

static void delayed_present(EmuEnvState &env) {
    auto &ring = browser::scene_ring;
    REQUIRE(browser::gxm_initialize(env) == 0);
    env.gxm.initialized = true;
    static std::atomic<bool> fatal{};
    browser::set_gxm_failure_callback([] { fatal = true; });
    std::thread display([&] { REQUIRE(!browser::gxm_present_gpu_target(env, 1)); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!ring.pending_barriers && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    REQUIRE(ring.pending_barriers == 1);
    REQUIRE(browser::gxm_terminate(env) == 0);
    REQUIRE(browser::gxm_initialize(env) == 0);
    REQUIRE(browser::gxm_present_gpu_target(env, 2));
    display.join();
    REQUIRE(!env.display.abort && !fatal && !ring.failed && !ring.pending_barriers);
    browser::set_gxm_failure_callback(nullptr);
    env.gxm.initialized = false;
    REQUIRE(browser::gxm_terminate(env) == 0);
    std::puts("Delayed GXM presentation retired without aborting the restarted session");
}

static void scene_uploads(EmuEnvState &env) {
    auto &ring = browser::scene_ring;
    ring.wakeup_pending = 1;
    REQUIRE(browser::gxm_initialize(env) == 0);
    // The fixture rejects unsupported operations before entering the JS chain.
    REQUIRE(browser::scene_barrier_call("gxm-capacity") == -1);
    REQUIRE(!ring.pending_barriers && !ring.wakeup_pending);
    ring.wakeup_pending = 1;
    constexpr uint32_t width = 1024, height = 768, bytes = width * height * 4;
    const auto data = alloc(env.mem, bytes, "oversized scene");
    REQUIRE(data);
    std::unique_ptr<renderer::Context> ctx;
    REQUIRE(renderer::create_context(*env.renderer, ctx));
    ctx->alloc_func = renderer::generic_command_allocate;
    ctx->free_func = renderer::generic_command_free;
    renderer::RenderTarget target{};
    const auto accept = [&](uint32_t count = 1) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (ring.head - ring.tail < count && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
        REQUIRE(ring.head - ring.tail == count);
        const auto size = browser::scene_descriptors[ring.tail % browser::kRingSlots][5];
        ring.tail = ring.head.load();
        browser::drain_gxm_scenes(env);
        return size;
    };
    const auto render = [&](Address base, unsigned w, unsigned h, unsigned stride) {
        auto *surface = new SceGxmColorSurface{};
        surface->data = Ptr<void>(base);
        surface->width = w;
        surface->height = h;
        surface->strideInPixels = stride;
        surface->colorFormat = SCE_GXM_COLOR_FORMAT_U8U8U8U8_ABGR;
        surface->surfaceType = SCE_GXM_COLOR_SURFACE_LINEAR;
        renderer::set_context(*env.renderer, ctx.get(), &target, surface, nullptr);
        renderer::submit_command_list(*env.renderer, ctx.get(), ctx->command_list);
        REQUIRE(accept() == 0);
    };
    render(data, width, height, width);
    const auto baseline = mallinfo().uordblks;
    for (unsigned i = 0; i < browser::kRingSlots; ++i) {
        auto *dest = new SceGxmTransferImage{};
        dest->address = Ptr<void>(data);
        dest->format = SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR;
        dest->width = width;
        dest->height = height;
        dest->stride = width * 4;
        renderer::transfer_fill(*env.renderer, i, dest);
        REQUIRE(accept() == bytes);
        REQUIRE(mallinfo().uordblks < baseline + bytes);
    }
    std::puts("Oversized scene uploads reclaimed at each acceptance");

    // The fill advances only the larger target's epoch. The smaller target
    // owns the guest-written texels, but its stride gaps still belong to the GPU.
    render(data, 4, 3, 4);
    render(data + 16, 2, 2, 4);
    auto *pixels = Ptr<uint32_t>(data).get(env.mem);
    pixels[4] = pixels[5] = pixels[8] = pixels[9] = 0xaaaaaaaa;
    mem_mark_written(env.mem, data + 16, 24);
    constexpr auto format = SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR;
    renderer::transfer_fill(*env.renderer, 0, new SceGxmTransferImage{format, Ptr<void>(data), 0, 0, 1, 1, 16});
    REQUIRE(accept() == 4);
    auto *images = new SceGxmTransferImage[2]{
        {format, Ptr<void>(data + 16), 0, 0, 4, 2, 16},
        {format, Ptr<void>(data + 48), 0, 0, 4, 2, 16}};
    renderer::transfer_copy(*env.renderer, 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE, images, SCE_GXM_TRANSFER_LINEAR, SCE_GXM_TRANSFER_LINEAR);
    REQUIRE(accept(2) == 16);
    for (unsigned i = 0; i < 8; ++i)
        REQUIRE(pixels[12 + i] == (i % 4 < 2 ? 0xaaaaaaaa : 0x55555555));
    renderer::destroy_context(*env.renderer, ctx);
    free(env.mem, data);
    REQUIRE(browser::gxm_terminate(env) == 0);
    REQUIRE(!ring.pending_barriers);
    std::puts("Fully guest-written surface leaves stride padding to the older target");
}

static void scene_acceptance(EmuEnvState &env, Address data, bool transfer, bool reject) {
    auto &ring = browser::scene_ring;
    ring.failed = 0;
    ring.tail = ring.head.load();
    ring.wakeup_pending = 1; // Hold coordinator capacity closed until we inspect the guest.
    env.display.abort = false;
    REQUIRE(browser::gxm_initialize(env) == 0);
    std::unique_ptr<renderer::Context> ctx;
    REQUIRE(renderer::create_context(*env.renderer, ctx));
    ctx->alloc_func = renderer::generic_command_allocate;
    ctx->free_func = renderer::generic_command_free;
    const Ptr<SceGxmSyncObject> gate(data);
    auto *sync = new (gate.get(env.mem)) SceGxmSyncObject{};
    sync->timestamp_ahead = 1;
    const SceGxmNotification notification{Ptr<uint32_t>(data + sizeof(*sync)), 7};
    auto *value = notification.address.get(env.mem);
    *value = 0;
    renderer::RenderTarget target{};
    auto *surface = new SceGxmColorSurface{};
    surface->data = Ptr<void>(data + 1024);
    surface->width = surface->height = surface->strideInPixels = 16;
    surface->colorFormat = SCE_GXM_COLOR_FORMAT_U8U8U8U8_ABGR;
    surface->surfaceType = SCE_GXM_COLOR_SURFACE_LINEAR;
    renderer::set_context(*env.renderer, ctx.get(), &target, surface, nullptr);
    if (!transfer) {
        renderer::sync_surface_data(*env.renderer, ctx.get(), {}, notification);
        REQUIRE(renderer::add_command(ctx.get(), renderer::CommandOpcode::SignalSyncObject, nullptr, gate, 1u));
    }
    renderer::submit_command_list(*env.renderer, ctx.get(), ctx->command_list);
    if (transfer) {
        auto *dest = new SceGxmTransferImage{};
        dest->address = Ptr<void>(data + 1024);
        dest->format = SCE_GXM_TRANSFER_FORMAT_U8U8U8U8_ABGR;
        dest->width = dest->height = 1;
        dest->stride = 64;
        renderer::transfer_fill(*env.renderer, 0xff00ff00, dest);
        renderer::send_single_command(*env.renderer, nullptr, renderer::CommandOpcode::SignalNotification, false, notification);
        renderer::send_single_command(*env.renderer, nullptr, renderer::CommandOpcode::SignalSyncObject, false, gate, 1u);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!ring.producer_waiting.load() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    REQUIRE(ring.producer_waiting && ring.head - ring.tail == (transfer ? 2 : 1));
    REQUIRE(!*value && !sync->timestamp_current);
    if (reject) {
        // Both the barrier enqueue and cancellation's drain re-arm fail.
        reject_proxy = true;
        REQUIRE(browser::scene_barrier_call("gxm-capacity") == -1);
        reject_proxy = false;
        REQUIRE(!ring.pending_barriers && !ring.wakeup_pending && ring.failed);
        REQUIRE(!ring.producer_waiting && env.display.abort);
    } else {
        ring.tail = ring.head.load();
        if (ring.producer_waiting.exchange(0)) emscripten_futex_wake(&ring.producer_waiting, 1);
    }
    browser::drain_gxm_scenes(env);
    REQUIRE(*value == (reject ? 0 : 7) && sync->timestamp_current == (reject ? 0 : 1));
    REQUIRE(env.display.abort.load() == reject);
    renderer::destroy_context(*env.renderer, ctx);
    sync->~SceGxmSyncObject();
    REQUIRE(browser::gxm_terminate(env) == 0);
}

int main() {
    auto env = std::make_unique<EmuEnvState>();
    REQUIRE(init(env->mem, true));
    const auto code = alloc(env->mem, 4096, "threaded JIT fixture");
    const auto data = alloc(env->mem, 4096, "shared counter");
    REQUIRE(code && data);
    constexpr unsigned count = 4, iterations = 100000;
    *Ptr<uint32_t>(data).get(env->mem) = 0;
    guest_thread_fixture::Arm p(code);
    p.constant(0, data);
    p.constant(3, iterations);
    const auto loop = p.pc();
    p.emit(0xe1901f9f); // ldrex r1,[r0]
    p.emit(0xe2811001); // add r1,r1,#1
    p.emit(0xe1802f91); // strex r2,r1,[r0]
    p.emit(0xe3520000); // cmp r2,#0
    p.emit(0x1a000000 | (((loop - (p.pc() + 8)) >> 2) & 0xffffff));
    p.emit(0xe2533001); // subs r3,r3,#1
    p.emit(0x1a000000 | (((loop - (p.pc() + 8)) >> 2) & 0xffffff));
    p.emit(0xf57ff05f); // dmb sy
    p.emit(0xef000000); // svc: test completion
    p.finish(env->mem);
    std::barrier ready(count);
    std::array<std::thread, count> workers;
    for (unsigned i = 0; i < count; ++i) {
        workers[i] = std::thread([&, i] {
            auto cpu = make_cpu(i + 1, i, env->mem);
            write_pc(*cpu, code);
            ready.arrive_and_wait();
            do {
                REQUIRE(run(*cpu) == 0);
            } while (!cpu->svc_called);
        });
    }
    for (auto &worker : workers) worker.join();
    REQUIRE(*Ptr<uint32_t>(data).get(env->mem) == count * iterations);
    std::puts("4 guest LDREX/STREX loops: exact 400000 increments");

    const Address stores = code + 0x100;
    guest_thread_fixture::Arm pair(stores);
    pair.store(0, 0);
    pair.store(1, 4);
    pair.emit(0xef000000);
    pair.finish(env->mem);
    concurrent_write_epochs(env->mem, stores, false);

    const auto entry = code + 0x200, callback = code + 0x300, stub = code + 0x400;
    guest_thread_fixture::Arm module(entry);
    module.emit(0xe92d4010); // push {r4,lr}
    module.call(stub);
    module.emit(0xe2800001); // callback result + 1
    module.emit(0xe8bd8010); // pop {r4,pc}
    module.finish(env->mem);
    guest_thread_fixture::Arm cb(callback);
    cb.constant(0, 42);
    cb.emit(0xe12fff1e); // bx lr
    cb.finish(env->mem);
    const uint32_t import[] = {0xef000000, 0xe1a0f00e, 0x12345678};
    REQUIRE(mem_write(env->mem, stub, import, sizeof(import)));
    const Address frames = code + 0x800, display_stub = frames + 32, exit_stub = frames + 48;
    constexpr uint32_t display_nid = 0x1234567a, exit_nid = 0x1234567b;
    const uint32_t display_import[]{0xef000000, 0xe1a0f00e, display_nid};
    const uint32_t exit_import[]{0xef000000, 0xe1a0f00e, exit_nid};
    REQUIRE(mem_write(env->mem, display_stub, display_import, sizeof(display_import)));
    REQUIRE(mem_write(env->mem, exit_stub, exit_import, sizeof(exit_import)));
    guest_thread_fixture::Arm present(frames);
    present.emit(0xe92d4010); // push {r4,lr}
    present.call(display_stub);
    present.call(display_stub);
    present.call(exit_stub);
    present.emit(0xe8bd8010); // pop {r4,pc}
    present.finish(env->mem);
    unsigned boundaries = 0;
    DisplayProbe probe;
    unsigned callbacks = 0;
    REQUIRE(env->kernel.init(env->mem, [&](CPUState &cpu, uint32_t nid, SceUID tid) {
        if (nid == display_nid || nid == exit_nid) {
            REQUIRE(nid == (boundaries < 2 ? display_nid : exit_nid));
            // PUSH, BL, SVC, then MOV PC,LR + BL + SVC per subsequent import.
            const uint64_t expected = 3 * ++boundaries;
            const auto &jit = static_cast<WasmJitCPU &>(*cpu.cpu);
            REQUIRE(jit.instructions_executed() == expected);
            std::thread observer([&] { REQUIRE(jit.instructions_executed() == expected); });
            observer.join();
            REQUIRE(jit.get_profile().find("svc_exits=" + std::to_string(boundaries) + " ") != std::string::npos);
            write_reg(cpu, 0, 0);
            return;
        }
        if (nid == 0x12345679) {
            if (probe.hold) {
                probe.hold = false;
                probe.entered.release();
                probe.resume.acquire();
            }
            const auto address = read_reg(cpu, 0);
            probe.payloads.push_back(address ? *Ptr<uint32_t>(address).get(env->mem) : 0);
            return;
        }
        REQUIRE(nid == 0x12345678);
        const auto thread = env->kernel.get_thread(tid);
        REQUIRE(thread);
        const auto pc = read_pc(cpu), lr = read_lr(cpu), sp = read_sp(cpu);
        REQUIRE(thread->run_callback(callback, {}) == 42);
        REQUIRE(read_pc(cpu) == pc && read_lr(cpu) == lr && read_sp(cpu) == sp);
        write_reg(cpu, 0, 42);
        ++callbacks;
    }, false));
    env->kernel.make_cpu = make_cpu;
    for (unsigned reuse = 0; reuse < 8; ++reuse) {
        auto thread = env->kernel.create_thread(env->mem, "module start", Ptr<const void>(entry));
        REQUIRE(thread);
        if (reuse == 0) {
            REQUIRE(thread->run_guest_function(frames) == 0);
            REQUIRE(boundaries == 3);
            REQUIRE(static_cast<WasmJitCPU &>(*thread->cpu->cpu).instructions_executed() == 11);
        }
        REQUIRE(thread->run_guest_function(entry) == 43);
        REQUIRE(thread->run_guest_function(entry) == 43);
        // Make the host wait for wait_for to release the lock before it can erase the thread.
        std::unique_lock<std::mutex> lock(env->kernel.mutex);
        thread->exit_delete(false);
        REQUIRE(env->kernel.thread_deleted_cond.wait_for(lock, std::chrono::seconds(5), [&] {
            return !env->kernel.threads.contains(thread->id);
        }));
        // The loader must be able to reclaim the guest stack synchronously.
        REQUIRE(thread.use_count() == 1);
    }
    REQUIRE(callbacks == 16);
    busy_scene_release(*env, data);
    display_callbacks(*env, probe, code + 0x480, data);
    getter_intrinsics(*env, code + 0x500, data);
    mutex_loops(*env, code + 0x600, data, stores);
    delayed_present(*env);
    scene_uploads(*env);
    for (bool reject : {false, true})
        for (bool transfer : {false, true})
            scene_acceptance(*env, data, transfer, reject);
    std::puts("Scene and standalone transfer completions wait for acceptance and fail closed");
    env->kernel.deinit(env->mem);
    deinit_mem(env->mem);
    std::puts("module return, nested callback, restart and Worker reuse passed");
}
