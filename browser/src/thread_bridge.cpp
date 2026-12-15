// SPDX-License-Identifier: GPL-2.0-or-later
#include "thread_bridge.h"

#include <emscripten.h>
#include <emscripten/proxying.h>
#include <emscripten/threading.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {
em_proxying_queue *coordinator_queue() {
    static em_proxying_queue *queue = em_proxying_queue_create();
    return queue;
}
// Blocked time per operation. Operations are string literals, so the
// pointer identifies one; a short fixed table needs no lock to update.
struct OperationStats {
    std::atomic<const char *> name{nullptr};
    std::atomic<uint64_t> calls{0}, wait_us{0};
};
std::array<OperationStats, 32> operation_stats;
OperationStats *stats_for(const char *operation) {
    for (auto &slot : operation_stats) {
        const char *current = slot.name.load(std::memory_order_acquire);
        if (current == operation) return &slot;
        if (!current) {
            const char *expected = nullptr;
            if (slot.name.compare_exchange_strong(expected, operation) || expected == operation) return &slot;
        }
    }
    return nullptr;
}
struct Call {
    const char *operation;
    std::array<uint64_t, 8> arguments;
    em_proxying_ctx *context = nullptr;
    std::atomic<int> done{0};
    int result = -1;
    bool dispatched = false;
};
}

extern "C" EMSCRIPTEN_KEEPALIVE void vita3k_web_proxy_finish(Call *call, int result, int dispatched) {
    call->dispatched = dispatched;
    call->result = result;
    if (call->context) {
        emscripten_proxy_finish(call->context);
    } else {
        call->done.store(1, std::memory_order_release);
        emscripten_futex_wake(&call->done, 1);
    }
}

EM_JS(void, vita3k_web_proxy_dispatch, (Call *call, const char *operation, const uint64_t *values), {
    const name = UTF8ToString(Module['vita3kHostOffset'](operation));
    const offset = Module['vita3kHostOffset'](values, 64);
    const args = Array.from(new BigUint64Array(wasmMemory.buffer, offset, 8), Number);
    const fail = (error, dispatched) => {
        err('[vita3k-web] ' + name + ': ' + (error?.stack || error));
        _vita3k_web_proxy_finish(call, -1, dispatched);
    };
    try {
        if (!Module['vita3kThreadCall']) throw new Error('coordinator bridge is unavailable: ' + name);
        const result = Module['vita3kThreadCall'](name, args);
        if (typeof result?.then === 'function')
            result.then(value => _vita3k_web_proxy_finish(call, value ?? 0, 1), error => fail(error, 1));
        else
            _vita3k_web_proxy_finish(call, result ?? 0, 1);
    } catch (error) { fail(error, 0); }
});

namespace browser {
bool skip_coordinator_call(const char *operation) {
    // Only the Node bench lacks browser consumers. The bridge itself is
    // installed on the coordinator and cannot be probed from a pthread.
    static const bool null_gpu = EM_ASM_INT({ return Module['vita3kNullGpu'] ? 1 : 0; });
    static const bool is_node = EM_ASM_INT({ return typeof ENVIRONMENT_IS_NODE !== 'undefined' && ENVIRONMENT_IS_NODE ? 1 : 0; });
    return null_gpu && (std::strncmp(operation, "gxm-", 4) == 0 || is_node);
}
static void record_wait(const char *operation, double started) {
    if (auto *stats = stats_for(operation)) {
        stats->calls.fetch_add(1, std::memory_order_relaxed);
        stats->wait_us.fetch_add(uint64_t((emscripten_get_now() - started) * 1000.0), std::memory_order_relaxed);
    }
}

static int proxy_call(Call &call) {
    const auto *operation = call.operation;
    // A dedicated queue permits asynchronous JS completions. The system
    // proxy queue is reserved for nonblocking runtime work.
    em_proxying_queue *queue = coordinator_queue();
    const double started = emscripten_get_now();
    const bool completed = emscripten_proxy_sync_with_ctx(queue, emscripten_main_runtime_thread_id(),
        [](em_proxying_ctx *context, void *opaque) {
            auto &call = *static_cast<Call *>(opaque);
            call.context = context;
            vita3k_web_proxy_dispatch(&call, call.operation, call.arguments.data());
        }, &call);
    record_wait(operation, started);
    return completed ? call.result : -1;
}

int coordinator_call(const char *operation, std::array<uint64_t, 8> arguments) {
    if (skip_coordinator_call(operation)) return 0;
    Call call{operation, arguments};
    return proxy_call(call);
}

int scene_barrier_call(const char *operation, std::initializer_list<uint64_t> arguments) {
    if (skip_coordinator_call(operation)) return 0;
    Call call{operation, {}};
    std::copy(arguments.begin(), arguments.end(), call.arguments.begin());
    const double started = emscripten_get_now();
    // The reservation and FIFO enqueue must have the same order across pthreads.
    SceneBarrier barrier;
    call.arguments[arguments.size()] = barrier.sequence;
    call.arguments.back() = barrier.generation;
    if (!emscripten_proxy_async(coordinator_queue(), emscripten_main_runtime_thread_id(), [](void *opaque) {
            auto &call = *static_cast<Call *>(opaque);
            vita3k_web_proxy_dispatch(&call, call.operation, call.arguments.data());
        }, &call)) {
        barrier.cancel();
        return -1;
    }
    barrier.lock.unlock();
    while (!call.done.load(std::memory_order_acquire))
        emscripten_futex_wait(&call.done, 0, INFINITY);
    record_wait(operation, started);
    if (!call.dispatched) {
        barrier.lock.lock();
        barrier.cancel();
    }
    return call.result;
}

// Reject a cached coordinator before it can treat GXS2 texture arguments as timing pointers.
int web_gxm_init(uint32_t protocol) {
    return coordinator_call("gxm-init-v2", {protocol});
}

SceneRingHeader scene_ring;
static_assert(sizeof(std::atomic<uint32_t>) == 4 && offsetof(SceneRingHeader, pending_barriers) == 28);
std::array<std::array<uint64_t, 6>, kRingSlots> scene_descriptors;

static void drain_trampoline(void *) {
    EM_ASM({ Module['vita3kGxmDrainRing'](); });
}

bool try_wake_scene_coordinator() {
    if (scene_ring.wakeup_pending.exchange(1, std::memory_order_seq_cst))
        return true;
    if (emscripten_proxy_async(coordinator_queue(), emscripten_main_runtime_thread_id(), drain_trampoline, nullptr))
        return true;
    scene_ring.wakeup_pending.store(0);
    return false;
}

bool wait_for_scene(uint32_t sequence) {
    auto &ring = scene_ring;
    while (int32_t(sequence - ring.tail.load(std::memory_order_acquire)) > 0) {
        ring.producer_waiting.store(1);
        // Failure doesn't move tail. Sleep on the flag the coordinator
        // clears for either outcome, including just before we enter wait.
        if (int32_t(sequence - ring.tail.load()) > 0 && !ring.failed.load())
            emscripten_futex_wait(&ring.producer_waiting, 1, INFINITY);
        ring.producer_waiting.store(0);
        if (ring.failed.load(std::memory_order_acquire))
            return false;
    }
    return !ring.failed.load(std::memory_order_acquire);
}

std::string coordinator_report() {
    std::string line;
    for (auto &slot : operation_stats) {
        const char *name = slot.name.load(std::memory_order_acquire);
        if (!name) break;
        const uint64_t calls = slot.calls.exchange(0), wait_us = slot.wait_us.exchange(0);
        if (!calls) continue;
        char item[96];
        std::snprintf(item, sizeof(item), " %s=%llux/%.0fms", name, static_cast<unsigned long long>(calls), wait_us / 1000.0);
        line += item;
    }
    return line;
}
}
