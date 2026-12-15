// Real host threads, real emitted ARM code, no staged game assets.
#include <cpu/functions.h>
#include <cpu/disasm/functions.h>
#include <cpu/impl/wasm_jit_cpu.h>
#include <emuenv/state.h>
#include <kernel/state.h>
#include <kernel/thread/thread_state.h>
#include <mem/functions.h>
#include <mem/ptr.h>
#include "guest_thread_semaphore_fixture.h"
#include "gxm_webgpu_bridge.h"
#include "gxm_webgpu_program.h"
#include <renderer/functions.h>
#include <renderer/gxm_types.h>
#include <dlmalloc.h>
#include <emscripten.h>

#include <array>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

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

static void concurrent_write_epochs(MemState &mem, Address code) {
    constexpr unsigned page_size = 4096, rounds = 128;
    const auto data = alloc(mem, 2 * page_size, "epoch stores");
    REQUIRE(data);
    const auto page = data / page_size;
    guest_thread_fixture::Arm p(code);
    p.store(0, 0); // str r0,[r4]
    p.emit(0xef000000);
    p.finish(mem);
    auto cpu = make_cpu(1, 0, mem);
    const auto store = [&](Address addr) {
        write_pc(*cpu, code);
        write_reg(*cpu, 4, addr);
        REQUIRE(run(*cpu) == 0 && cpu->svc_called);
    };

    auto epoch = mem_next_write_epoch(mem);
    std::barrier boundary(3);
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
    for (unsigned i = 0; i < rounds; ++i) {
        store(data);
        const auto previous = mem.write_epochs[page + 1];
        boundary.arrive_and_wait();
        store(data + page_size);
        boundary.arrive_and_wait();
        REQUIRE(mem.write_epoch == epoch + 2);
        REQUIRE(!mem.dirty_pages[page] && mem.write_epochs[page] == epoch);
        REQUIRE(mem.write_epochs[page + 1] >= previous);
        REQUIRE(mem_written_epoch(mem, data + page_size, 4) >= epoch);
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
    free(mem, data);
    std::puts("Guest stores before, during and after competing epoch drains passed");
}

static void busy_scene_release(EmuEnvState &env, Address storage) {
    REQUIRE(setenv("VITA3K_ASYNC_SCENES", "1", 1) == 0);
    EM_ASM({ Module['vita3kNullGpu'] = true; });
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

    concurrent_write_epochs(env->mem, code + 0x100);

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
    unsigned callbacks = 0;
    REQUIRE(env->kernel.init(env->mem, [&](CPUState &cpu, uint32_t nid, SceUID tid) {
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
    env->kernel.deinit(env->mem);
    deinit_mem(env->mem);
    std::puts("module return, nested callback, restart and Worker reuse passed");
}
