// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <mutex>
#include <string>

namespace browser {
// Execute a browser operation on the coordinator. Only the calling pthread
// waits; a JS promise may finish the operation on a later event-loop turn.
int coordinator_call(const char *operation, std::array<uint64_t, 8> arguments = {});
int web_gxm_init(uint32_t protocol);
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
bool skip_coordinator_call(const char *operation);
constexpr uint32_t kRingSlots = 16;
struct alignas(64) SceneRingHeader {
    std::atomic<uint32_t> head{}, tail{}, wakeup_pending{}, producer_waiting{}, failed{}, wait_us{}, submit_us{};
    std::atomic<uint32_t> pending_barriers{};
};
extern SceneRingHeader scene_ring;
extern std::array<std::array<uint64_t, 6>, kRingSlots> scene_descriptors;
constexpr int kStaleBarrierResult = -2;
struct SceneBarrier {
    std::unique_lock<std::mutex> lock;
    uint32_t generation = 0, sequence = 0;
    SceneBarrier();
    void cancel();
};
int scene_barrier_call(const char *operation, std::initializer_list<uint64_t> arguments = {});
bool try_wake_scene_coordinator();
bool wait_for_scene(uint32_t sequence);
#endif
// One line of per-operation totals since the last call: calls and the time the
// calling threads spent blocked in them (threaded diagnostics).
std::string coordinator_report();
}
