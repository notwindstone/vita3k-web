// Copyright (C) 2026 Vita3K team
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace vita3k::wasmjit {

// ABI between the cooperative kernel host and generated Wasm. This is HOST
// linear memory, not a guest allocation. Only one guest fiber executes at a
// time, and generated code never yields inside a successful probe/commit.
// These plain words are NOT safe for a parallel/shared-memory CPU backend.
constexpr uint32_t kInlineMutexEntries = 1024;
constexpr uint32_t kInlineMutexNoOwner = UINT32_MAX;
constexpr uint32_t kInlineMutexRecursive = 2;

struct InlineMutexEntry {
    uint32_t workarea = 0; // exact guest address; collisions decline, never evict
    uint32_t uid = 0;      // lifetime tag, also checked against workarea.uid
    uint32_t owner = kInlineMutexNoOwner;
    uint32_t count = 0;
    uint32_t attr = 0;
    uint32_t enabled = 0; // no waiters and no suspended HLE operation on this mutex
    uint32_t dirty = 0;
    uint32_t next_dirty = 0; // intrusive list: slot index + 1, zero terminates
};

struct InlineMutexTable {
    uint32_t dirty_head = 0;
    std::array<InlineMutexEntry, kInlineMutexEntries> entries{};
};

constexpr uint32_t inline_mutex_index(uint32_t workarea) {
    return ((workarea >> 5) ^ (workarea >> 15)) & (kInlineMutexEntries - 1);
}

// Generated success updates the entry AND guest owner/count, and links the
// entry once per phase into dirty_head. The execution host MUST drain that
// list into the kernel's Mutex objects before HLE, scheduling, exceptions, or
// thread deletion can observe them. It costs O(distinct changed mutexes), not
// O(table size) or O(inlined calls). HLE disables an entry for its entire
// operation (including fiber suspension), then republishes authoritative
// owner/count/attributes when the final such operation returns. Deletion
// clears the lifetime tag before an address/slot can be registered again.
static_assert(std::is_standard_layout_v<InlineMutexEntry>);
static_assert(std::is_standard_layout_v<InlineMutexTable>);
static_assert(sizeof(InlineMutexEntry) == 32);
static_assert(offsetof(InlineMutexTable, entries) == 4);

constexpr uint32_t kMtLwMutexSlots = 2048;
constexpr uint32_t kMtOwnerMask = (1u << 20) - 1;
constexpr uint64_t kMtLwMutexSlowBit = 1ull << 36;
constexpr uint64_t kMtLwMutexRevokedBit = kMtLwMutexSlowBit << 1;
constexpr uint64_t kMtGenerationStep = kMtLwMutexRevokedBit << 1;
constexpr uint64_t kMtGenerationMask = ~(kMtGenerationStep - 1);

constexpr uint32_t mt_lwmutex_index(uint32_t workarea) {
    return ((workarea >> 5) ^ (workarea >> 15)) & (kMtLwMutexSlots - 1);
}

constexpr uint32_t mt_owner(uint64_t state) { return state & kMtOwnerMask; }
constexpr uint32_t mt_count(uint64_t state) { return (state >> 20) & UINT16_MAX; }
constexpr uint64_t mt_pack(uint64_t state, uint32_t owner, uint32_t count) {
    return (state & kMtGenerationMask) | (uint64_t(count) << 20) | owner;
}

// Only state grants ownership. Metadata is immutable until HLE has set the
// slow bit, and reuse changes the generation before another CAS can succeed.
struct alignas(64) MtLwMutexSlot {
    std::atomic<uint64_t> state{kMtLwMutexSlowBit};
    std::atomic<uint32_t> workarea{0}, uid{0}, attr{0};

    bool try_change(uint32_t address, uint32_t guest_uid, uint32_t tid, uint32_t request, bool unlock) noexcept {
        uint64_t old = state.load(std::memory_order_acquire);
        if ((old & (kMtLwMutexSlowBit | kMtLwMutexRevokedBit)) || uid.load(std::memory_order_relaxed) != guest_uid
            || workarea.load(std::memory_order_relaxed) != address)
            return false;
        const bool recursive = attr.load(std::memory_order_relaxed) & kInlineMutexRecursive;
        if (!recursive && request != 1)
            return false;
        const auto owner = mt_owner(old), count = mt_count(old);
        if (unlock) {
            if (owner != tid || request > count)
                return false;
        } else if (request > UINT16_MAX - count || (count ? !recursive || owner != tid : owner != 0)) {
            return false;
        }
        const auto next = unlock ? count - request : count + request;
        return state.compare_exchange_strong(old, mt_pack(old, next ? tid : 0, next),
            std::memory_order_acq_rel, std::memory_order_relaxed);
    }
};
static_assert(sizeof(MtLwMutexSlot) == 64);

struct MtLwMutexTable {
    std::array<MtLwMutexSlot, kMtLwMutexSlots> entries{};
};

} // namespace vita3k::wasmjit
