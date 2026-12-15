// SPDX-License-Identifier: GPL-2.0-or-later
#include "thread_bridge.h"

#include <emscripten.h>
#include <emscripten/proxying.h>
#include <emscripten/threading.h>

#include <atomic>
#include <cstdio>
#include <cstring>

namespace {
em_proxying_queue *coordinator_queue() {
    static em_proxying_queue *queue = em_proxying_queue_create();
    return queue;
}
bool skip_coordinator_call(const char *operation) {
    // Only the Node bench lacks browser consumers. The bridge itself is
    // installed on the coordinator and cannot be probed from a pthread.
    static const bool null_gpu = EM_ASM_INT({ return Module['vita3kNullGpu'] ? 1 : 0; });
    static const bool is_node = EM_ASM_INT({ return typeof ENVIRONMENT_IS_NODE !== 'undefined' && ENVIRONMENT_IS_NODE ? 1 : 0; });
    return null_gpu && (std::strncmp(operation, "gxm-", 4) == 0 || is_node);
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
    int result = -1;
};
}

extern "C" EMSCRIPTEN_KEEPALIVE void vita3k_web_proxy_finish(Call *call, int result) {
    call->result = result;
    emscripten_proxy_finish(call->context);
}

EM_JS(void, vita3k_web_proxy_dispatch, (Call *call, const char *operation, const uint64_t *values), {
    const name = UTF8ToString(Module['vita3kHostOffset'](operation));
    const offset = Module['vita3kHostOffset'](values, 64);
    const args = Array.from(new BigUint64Array(wasmMemory.buffer, offset, 8), Number);
    Promise.resolve().then(() => {
        if (Module['vita3kThreadCall']) return Module['vita3kThreadCall'](name, args);
        throw new Error('coordinator bridge is unavailable: ' + name);
    }).then(
        result => _vita3k_web_proxy_finish(call, result ?? 0),
        error => {
            err('[vita3k-web] ' + name + ': ' + (error.stack || error));
            _vita3k_web_proxy_finish(call, -1);
        });
});

namespace browser {
int coordinator_call(const char *operation, std::array<uint64_t, 8> arguments) {
    // A dedicated queue permits asynchronous JS completions. The system
    // proxy queue is reserved for nonblocking runtime work.
    if (skip_coordinator_call(operation))
        return 0;
    em_proxying_queue *queue = coordinator_queue();
    const double started = emscripten_get_now();
    Call call{operation, arguments};
    const bool completed = emscripten_proxy_sync_with_ctx(queue, emscripten_main_runtime_thread_id(),
        [](em_proxying_ctx *context, void *opaque) {
            auto &call = *static_cast<Call *>(opaque);
            call.context = context;
            vita3k_web_proxy_dispatch(&call, call.operation, call.arguments.data());
        }, &call);
    if (auto *stats = stats_for(operation)) {
        stats->calls.fetch_add(1, std::memory_order_relaxed);
        stats->wait_us.fetch_add(uint64_t((emscripten_get_now() - started) * 1000.0), std::memory_order_relaxed);
    }
    return completed ? call.result : -1;
}

// Reject a cached coordinator before it can treat GXS2 texture arguments as timing pointers.
int web_gxm_init(uint32_t protocol) {
    return coordinator_call("gxm-init-v2", {protocol});
}

int web_gxm_submit(const uint32_t *words, uint32_t count, const uint8_t *buf, uint32_t buf_size,
    const uint8_t *tex, uint32_t tex_size, uint32_t *wait_us, uint32_t *submit_us) {
    return coordinator_call("gxm-submit-v2", {reinterpret_cast<uintptr_t>(words), count, reinterpret_cast<uintptr_t>(buf), buf_size,
        reinterpret_cast<uintptr_t>(tex), tex_size, reinterpret_cast<uintptr_t>(wait_us), reinterpret_cast<uintptr_t>(submit_us)});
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
