// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <kernel/state.h>
#include <kernel/sync_primitives.h>
#include <mem/state.h>

#include <barrier>
#include <future>
#include <thread>

namespace mt_lwmutex_tests {
inline void run(KernelState &kernel, MemState &mem) {
    using namespace vita3k::wasmjit;
    using namespace std::chrono_literals;
    constexpr auto light = SyncWeight::Light;
    const auto address = alloc(mem, 4096, "mt mutex");
    REQUIRE(address);
    const Ptr<SceKernelLwMutexWork> work(address);
    auto &slot = kernel.mt_lwmutex_table->entries[mt_lwmutex_index(address)];
    std::array<SceUID, 4> ids;
    for (auto &id : ids) {
        id = kernel.get_next_uid();
        auto thread = std::make_shared<ThreadState>(id, kernel, mem);
        thread->status = ThreadStatus::run;
        thread->priority = 0x60;
        kernel.threads.emplace(id, thread);
    }
    const auto owner = ids[0], waiter = ids[1];
    SceUID uid;
    const auto create = [&](uint32_t attr) {
        REQUIRE(mutex_create(&uid, kernel, mem, "test", "mt", owner, attr, 0, work, light) == 0);
        REQUIRE(slot.uid == uint32_t(uid) && work.get(mem)->uid == uid);
    };
    const auto close = [&] {
        REQUIRE(mutex_close(kernel, "test", owner, uid, light, HandleClose::Delete) == 0);
        REQUIRE(!slot.uid && (slot.state & kMtLwMutexSlowBit));
    };
    create(0);
    for (bool owned : {false, true}) {
        if (owned)
            REQUIRE(slot.try_change(address, uid, owner, 1, false));
        auto expected = slot.state.load();
        const auto desired = mt_pack(expected, owned ? 0 : owner, owned ? 0 : 1);
        const auto mutex = kernel.lwmutexes.at(uid);
        std::unique_lock lock(mutex->mutex);
        auto closing = std::async(std::launch::async, close);
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        for (;;) {
            {
                const std::lock_guard guard(kernel.mutex);
                if (!kernel.lwmutexes.contains(uid))
                    break;
            }
            REQUIRE(std::chrono::steady_clock::now() < deadline);
            std::this_thread::yield();
        }
        REQUIRE(!slot.try_change(address, uid, owner, 1, owned));
        REQUIRE(!slot.state.compare_exchange_strong(expected, desired));
        {
            // A caller that resolved the handle before close must still
            // import ownership, but cannot publish it again on return.
            const MtLwMutexHleGuard guard(*mutex);
            REQUIRE(mutex->owner_id == (owned ? owner : 0) && mutex->lock_count == int(owned));
        }
        REQUIRE(slot.state & kMtLwMutexRevokedBit);
        REQUIRE(!slot.try_change(address, uid, owner, 1, owned));
        lock.unlock();
        REQUIRE(closing.wait_for(5s) == std::future_status::ready);
        closing.get();
        REQUIRE(mutex->deleted && !mutex->mt_fast_slot);
        create(0);
        REQUIRE(slot.state == (expected & kMtGenerationMask) + kMtGenerationStep);
        REQUIRE(slot.try_change(address, uid, owner, 1, false));
        REQUIRE(slot.try_change(address, uid, owner, 1, true));
    }
    const auto lock = [&](SceUID id) {
        if (!slot.try_change(address, uid, id, 1, false))
            REQUIRE(mutex_lock(kernel, mem, "test", id, uid, 1, nullptr, light) == 0);
    };
    const auto unlock = [&](SceUID id) {
        if (!slot.try_change(address, uid, id, 1, true))
            REQUIRE(mutex_unlock(kernel, "test", id, uid, 1, light) == 0);
    };
    std::array<std::thread, 4> workers;
    std::barrier ready(4);
    int counter = 0;
    constexpr unsigned iterations = 5000;
    for (unsigned i = 0; i < workers.size(); ++i) {
        workers[i] = std::thread([&, id = ids[i]] {
            ready.arrive_and_wait();
            for (unsigned n = 0; n < iterations; ++n) {
                lock(id);
                ++counter;
                unlock(id);
            }
        });
    }
    for (auto &worker : workers)
        worker.join();
    REQUIRE(counter == iterations * workers.size());
    REQUIRE(mt_count(slot.state) == 0 && !(slot.state & kMtLwMutexSlowBit));

    const auto wait_for_queue = [](auto &object) {
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        for (;;) {
            {
                const std::lock_guard guard(object.mutex);
                if (!object.waiting_threads->empty())
                    return;
            }
            REQUIRE(std::chrono::steady_clock::now() < deadline);
            std::this_thread::yield();
        }
    };
    REQUIRE(slot.try_change(address, uid, owner, 1, false));
    REQUIRE(mutex_lock(kernel, mem, "test", owner, uid, 1, nullptr, light) == SCE_KERNEL_ERROR_LW_MUTEX_RECURSIVE);
    REQUIRE(mutex_lock(kernel, mem, "test", owner, uid, 2, nullptr, light) == SCE_KERNEL_ERROR_ILLEGAL_COUNT);
    REQUIRE(mutex_unlock(kernel, "test", waiter, uid, 1, light) == SCE_KERNEL_ERROR_LW_MUTEX_NOT_OWNED);
    auto handoff = std::async(std::launch::async, [&] { lock(waiter); });
    wait_for_queue(*kernel.lwmutexes.at(uid));
    REQUIRE(slot.state & kMtLwMutexSlowBit);
    unlock(owner);
    REQUIRE(handoff.wait_for(5s) == std::future_status::ready);
    handoff.get();
    REQUIRE(mt_owner(slot.state) == uint32_t(waiter));
    SceUID cond;
    REQUIRE(condvar_create(&cond, kernel, "test", "cond", waiter, 0, uid, Ptr<SceKernelLwCondWork>(address + 64), light) == 0);
    SceUInt timeout = 1000;
    REQUIRE(condvar_wait(kernel, mem, "test", waiter, cond, &timeout, light) == SCE_KERNEL_ERROR_WAIT_TIMEOUT);
    REQUIRE(mt_owner(slot.state) == uint32_t(waiter) && !timeout);
    const auto old_uid = uid;
    auto waiting = std::async(std::launch::async, [&] {
        return condvar_wait(kernel, mem, "test", waiter, cond, nullptr, light);
    });
    wait_for_queue(*kernel.lwcondvars.at(cond));
    REQUIRE(slot.state & kMtLwMutexSlowBit);
    close();
    create(kInlineMutexRecursive);
    REQUIRE(waiting.wait_for(5s) == std::future_status::ready);
    REQUIRE(waiting.get() == SCE_KERNEL_ERROR_WAIT_DELETE_LW_MUTEX);
    REQUIRE(condvar_delete(kernel, "test", owner, cond, light) == 0);
    REQUIRE(!slot.try_change(address, old_uid, waiter, 1, false));
    REQUIRE(slot.try_change(address, uid, owner, UINT16_MAX, false));
    REQUIRE(!slot.try_change(address, uid, owner, 1, false));
    REQUIRE(mutex_lock(kernel, mem, "test", owner, uid, 1, nullptr, light) == 0);
    REQUIRE(slot.state & kMtLwMutexSlowBit);
    unlock(owner);
    REQUIRE(slot.try_change(address, uid, owner, UINT16_MAX, true));
    std::weak_ptr<ThreadState> exited = kernel.threads.at(owner);
    const auto refs = exited.use_count();
    REQUIRE(mutex_lock(kernel, mem, "test", owner, uid, 1, nullptr, light) == 0);
    REQUIRE(slot.try_change(address, uid, owner, 1, true));
    REQUIRE(exited.use_count() == refs);

    REQUIRE(slot.try_change(address, uid, owner, 1, false));
    auto blocked = std::async(std::launch::async, [&, held = uid] {
        return mutex_lock(kernel, mem, "test", waiter, held, 1, nullptr, light);
    });
    wait_for_queue(*kernel.lwmutexes.at(uid));
    close();
    create(0);
    REQUIRE(blocked.wait_for(5s) == std::future_status::ready);
    REQUIRE(blocked.get() == SCE_KERNEL_ERROR_WAIT_DELETE);
    REQUIRE(!mt_count(slot.state) && !(slot.state & kMtLwMutexSlowBit));

    // A CAS already past the UID check must fail even when the new lock
    // has exactly the same owner and count at exactly the same address.
    std::barrier reuse(2);
    std::thread stale([&] {
        for (int i = 0; i < 500; ++i) {
            auto old = slot.state.load();
            reuse.arrive_and_wait();
            reuse.arrive_and_wait();
            REQUIRE(!slot.state.compare_exchange_strong(old, mt_pack(old, waiter, 1)));
        }
    });
    for (int i = 0; i < 500; ++i) {
        reuse.arrive_and_wait();
        close();
        create(0);
        reuse.arrive_and_wait();
    }
    stale.join();
    REQUIRE(slot.try_change(address, uid, owner, 1, false));
    kernel.threads.erase(owner);
    REQUIRE(exited.expired());
    REQUIRE(mutex_try_lock(kernel, mem, "test", waiter, uid, 1, light) == SCE_KERNEL_ERROR_LW_MUTEX_FAILED_TO_OWN);
    REQUIRE(mt_owner(slot.state) == uint32_t(owner));
    close();
    for (auto id : ids)
        kernel.threads.erase(id);
    free(mem, address);
    std::puts("MT LwMutex: close revocation, 20000 increments, handoff, condition waits, recursive overflow, reuse and dead owner passed");
}
} // namespace mt_lwmutex_tests
