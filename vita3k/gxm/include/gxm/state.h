// Vita3K emulator project
// Copyright (C) 2026 Vita3K team
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License along
// with this program; if not, write to the Free Software Foundation, Inc.,
// 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

#pragma once

#include <gxm/types.h>
#include <mem/functions.h>
#include <mem/ptr.h>
#include <threads/queue.h>

#include <atomic>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

struct EmuEnvState;
struct SceGxmContext;
struct SceGxmRenderTarget;

struct SceGxmInitializeParams {
    uint32_t flags = 0;
    uint32_t displayQueueMaxPendingCount = 0;
    Ptr<void> displayQueueCallback;
    uint32_t displayQueueCallbackDataSize = 0;
    uint32_t parameterBufferSize = 0;
};

struct DisplayCallback {
    Address data;
    Ptr<SceGxmSyncObject> old_sync;
    Ptr<SceGxmSyncObject> new_sync;
    uint32_t old_sync_timestamp;
    uint32_t new_sync_timestamp;
    bool frame_predicted;
};

struct MemoryMapInfo {
    Address offset;
    std::uint32_t size;
    std::uint32_t perm;
};

struct GxmState {
    SceGxmInitializeParams params;
    // Between a successful sceGxmInitialize and sceGxmTerminate.
    std::atomic<bool> initialized{ false };

    Queue<DisplayCallback> display_queue;
    SceUID display_queue_thread;
    std::thread display_host_thread;
    std::mutex display_submit_mutex;
    uint64_t display_session_gen = 0;
    Address display_callback_pool = 0;
    uint32_t display_callback_slot_stride = 0;
    uint32_t display_callback_slot_count = 0;
    std::atomic<uint32_t> display_callback_free_mask{ 0 };

    // global timestamp used by sync objects
    std::atomic<uint32_t> global_timestamp{ 1 };
    // last display operation, as given by the global timestamp
    uint32_t last_display_global = 0;

    Ptr<uint32_t> notification_region;

    std::mutex sync_objects_mutex;
    std::unordered_set<SceGxmSyncObject *> sync_objects;

    std::map<Address, MemoryMapInfo> memory_mapped_regions;
    std::mutex callback_lock;
    Address immediate_context = 0;
    std::unordered_map<SceGxmContext *, Address> deferred_contexts;
    std::unordered_map<SceGxmRenderTarget *, Address> render_targets;

    void release_display_callback_data(MemState &mem, Address address) {
        if (!address) return;
        const auto offset = address - display_callback_pool;
        if (offset < display_callback_slot_stride * display_callback_slot_count) {
            display_callback_free_mask.fetch_or(1u << (offset / display_callback_slot_stride), std::memory_order_release);
        } else {
            free(mem, address);
        }
    }

    void stop_display_queue(MemState &mem) {
        display_queue.abort();
        if (display_host_thread.joinable())
            display_host_thread.join();
        // An aborted producer can still be returning its slot after push wakes.
        const std::lock_guard guard(display_submit_mutex);
        ++display_session_gen;
        auto pending = display_queue.take_pending();
        while (!pending.empty()) {
            release_display_callback_data(mem, pending.front().data);
            pending.pop();
        }
        if (display_callback_pool) free(mem, display_callback_pool);
        display_callback_pool = display_callback_slot_stride = display_callback_slot_count = 0;
        display_callback_free_mask = 0;
    }

    void deinit(MemState &mem) {
        stop_display_queue(mem);

        {
            const std::lock_guard<std::mutex> lock(sync_objects_mutex);
            sync_objects.clear();
        }

        memory_mapped_regions.clear();
        display_queue.reset();
        params = {};
        initialized = false;
        display_queue_thread = 0;
        global_timestamp = 1;
        last_display_global = 0;
        notification_region = Ptr<uint32_t>(0);
        immediate_context = 0;
        deferred_contexts.clear();
        render_targets.clear();
    }
};
