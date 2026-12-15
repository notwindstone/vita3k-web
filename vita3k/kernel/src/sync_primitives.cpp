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

#include <cpu/functions.h>
#include <kernel/state.h>
#include <kernel/sync_primitives.h>

#include <kernel/types.h>
#include <util/lock_and_find.h>
#include <util/log.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

static constexpr bool LOG_SYNC_PRIMITIVES = false;

// ***********
// * Helpers *
// ***********

inline static int unknown_mutex_id(const char *export_name, SyncWeight weight) {
    if (weight == SyncWeight::Light)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_LW_MUTEX_ID);
    return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID);
}

inline static int unknown_cond_id(const char *export_name, SyncWeight weight) {
    if (weight == SyncWeight::Light)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_LW_COND_ID);
    return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
}

inline static MutexPtrs &get_mutexes(KernelState &kernel, SyncWeight weight) {
    return weight == SyncWeight::Light ? kernel.lwmutexes : kernel.mutexes;
}

inline static CondvarPtrs &get_condvars(KernelState &kernel, SyncWeight weight) {
    return weight == SyncWeight::Light ? kernel.lwcondvars : kernel.condvars;
}

inline static int find_mutex(MutexPtr &mutex_out, KernelState &kernel, const char *export_name, SceUID mutexid, SyncWeight weight,
    ThreadStatePtr *caller = nullptr, SceUID thread_id = 0) {
    {
        const std::lock_guard<std::mutex> guard(kernel.mutex);
        mutex_out = util::find(mutexid, get_mutexes(kernel, weight));
        if (mutex_out && caller)
            *caller = util::find(thread_id, kernel.threads);
    }
    return mutex_out ? SCE_KERNEL_OK : unknown_mutex_id(export_name, weight);
}

inline static int find_condvar(CondvarPtr &condvar_out, CondvarPtrs **condvars_out, KernelState &kernel, const char *export_name, SceUID condid, SyncWeight weight) {
    CondvarPtrs &condvars = get_condvars(kernel, weight);
    condvar_out = lock_and_find(condid, condvars, kernel.mutex);
    if (!condvar_out) {
        return unknown_cond_id(export_name, weight);
    }

    if (condvars_out)
        *condvars_out = &condvars;

    return SCE_KERNEL_OK;
}

// exit_delete can wake a waiter before it unlinks itself. Check under
// the primitive and thread locks before consuming a signal or assigning ownership.
static bool skip_cancelled_waiter(const WaitingThreadData &data) {
    if (data.thread->status == ThreadStatus::wait)
        return false;
    if (data.wake_error)
        *data.wake_error = SCE_KERNEL_ERROR_WAIT_CANCEL;
    return true;
}

// Dequeues every waiter and wakes it with `error`, returning how many were
// still waiting. The caller holds the primitive lock. Firmware deletes and
// cancels waitable objects with this one wake-all (WAIT_DELETE, WAIT_CANCEL).
static SceUInt32 wake_waiters_with_error(ThreadDataQueue<WaitingThreadData> &queue, SceInt32 error) {
    SceUInt32 woken = 0;
    while (!queue.empty()) {
        const auto data = *queue.begin();
        const std::lock_guard<std::mutex> thread_lock(data.thread->mutex);
        queue.pop();
        if (skip_cancelled_waiter(data))
            continue;
        if (data.wake_error)
            *data.wake_error = error;
        data.thread->update_status(ThreadStatus::run);
        ++woken;
    }
    return woken;
}

// How Open looks a name up (SceKernelThreadMgr 3.74).
enum class NameLookup {
    // Among every object whose name is registered: a single one of another
    // class is DIFFERENT_UID_CLASS; a name several objects share is not found.
    Any,
    // Among the objects of the opened class only.
    Class,
};

// Only objects created OPENABLE register their name, for as long as the
// object lives, whichever of its handles remain. A deleted timer keeps its
// opened handles but not its name.
template <typename T>
static void add_named(const std::map<SceUID, std::shared_ptr<T>> &objects, const char *name, std::vector<std::pair<SceUID, const SyncPrimitive *>> &found) {
    for (const auto &[uid, object] : objects) {
        const bool counted = std::any_of(found.begin(), found.end(), [&](const auto &entry) { return entry.second == object.get(); });
        if (!counted && (object->attr & SCE_KERNEL_ATTR_OPENABLE) && !object->deleted
            && strncmp(object->name, name, KERNELOBJECT_MAX_NAME_LENGTH + 1) == 0)
            found.emplace_back(uid, object.get());
    }
}

// SceKernelThreadMgr 3.74 Open: the name copy rejects a null name and one
// longer than 31 characters; the object found by name gets a new handle.
template <typename T>
static SceUID open_handle(KernelState &kernel, const char *export_name, std::map<SceUID, std::shared_ptr<T>> &objects, const char *name, NameLookup lookup) {
    if (!name)
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_ADDR);
    if (strlen(name) > KERNELOBJECT_MAX_NAME_LENGTH)
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);

    if (LOG_SYNC_PRIMITIVES)
        LOG_DEBUG("{}: name: \"{}\"", export_name, name);

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    std::vector<std::pair<SceUID, const SyncPrimitive *>> found;
    if (lookup == NameLookup::Class) {
        add_named(objects, name, found);
        found.resize(std::min<size_t>(found.size(), 1));
    } else {
        add_named(kernel.semaphores, name, found);
        add_named(kernel.mutexes, name, found);
        add_named(kernel.condvars, name, found);
        add_named(kernel.rwlocks, name, found);
        add_named(kernel.eventflags, name, found);
        add_named(kernel.msgpipes, name, found);
        add_named(kernel.simple_events, name, found);
        add_named(kernel.timers, name, found);
    }
    if (found.size() != 1)
        return RET_ERROR(SCE_KERNEL_ERROR_UID_CANNOT_FIND_BY_NAME);
    const auto it = objects.find(found.front().first);
    if (it == objects.end() || it->second.get() != found.front().second)
        return RET_ERROR(SCE_KERNEL_ERROR_DIFFERENT_UID_CLASS);

    const std::shared_ptr<T> object = it->second;
    const SceUID uid = kernel.get_next_uid();
    objects.emplace(uid, object);
    ++object->handles;
    return uid;
}

// SceKernelThreadMgr 3.74 Delete and Close close one handle of `objects`
// (the uid stops resolving); `object` is the handle's object and `last` tells
// whether that was its last handle, for the caller to destroy it.
template <typename T>
static int close_handle(KernelState &kernel, const char *export_name, std::map<SceUID, std::shared_ptr<T>> &objects,
    SceUID uid, HandleClose how, SceInt32 unknown_id, std::shared_ptr<T> &object, bool &last) {
    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    const auto it = objects.find(uid);
    if (it == objects.end())
        return RET_ERROR(unknown_id);
    const bool opened = is_opened_handle(*it->second, uid);
    if (how != HandleClose::Any && opened == (how == HandleClose::Delete) && kernel.process_sdk_version >= 0x03100000)
        return RET_ERROR(unknown_id);
    object = it->second;
    if constexpr (std::is_same_v<T, Mutex>) {
        // Revoke before the UID disappears. Leave the slow bit to the
        // guard that imports owner/count under Mutex::mutex.
        if (object->mt_fast_slot)
            object->mt_fast_slot->state.fetch_or(vita3k::wasmjit::kMtLwMutexRevokedBit, std::memory_order_acq_rel);
    }
    objects.erase(it);
    last = --object->handles == 0;
    return SCE_KERNEL_OK;
}

// SceKernelThreadMgr 3.74 lock/unlock (kernel 0x810232c8/0x8102356c and
// 0x8100e5dc, SceLibKernel sceKernelUnlockLwMutex 0x81000436) reject a count
// that is not positive, or above one on a non-recursive mutex, first.
static bool mutex_count_is_illegal(const Mutex &mutex, int count) {
    return count <= 0 || (count > 1 && !(mutex.attr & SCE_KERNEL_MUTEX_ATTR_RECURSIVE));
}

// Assumes primitive_lock is locked and thread_lock is unlocked
inline static int handle_timeout(KernelState &kernel, const ThreadStatePtr &thread, std::unique_lock<std::mutex> &thread_lock,
    std::unique_lock<std::mutex> &primitive_lock, WaitingThreadQueuePtr &queue,
    const ThreadDataQueueInterator<WaitingThreadData> &data_it, const char *export_name,
    SceUInt *const timeout) {
    // Waits without a cooperative path (rwlock, simple event) reach here.
    // Roll back the queue/status before returning an explicit unsupported-context
    // error; never fall through to a host condition-variable wait in the browser.
    if (kernel.execution_host) {
        queue->erase(data_it);
        thread_lock.lock();
        thread->update_status(ThreadStatus::run);
        thread_lock.unlock();
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_CONTEXT);
    }
    if (timeout && *timeout == 0) {
        queue->erase(data_it);
        thread_lock.lock();
        const bool cancelled = thread->status != ThreadStatus::wait;
        if (!cancelled)
            thread->update_status(ThreadStatus::run, ThreadStatus::wait);
        thread_lock.unlock();
        return cancelled ? SCE_KERNEL_ERROR_WAIT_CANCEL : RET_ERROR(SCE_KERNEL_ERROR_WAIT_TIMEOUT);
    }
    // exit_delete changes the predicate under the thread mutex alone.
    thread_lock.lock();
    primitive_lock.unlock();
    const auto running = [&] { return thread->status == ThreadStatus::run; };
    std::chrono::steady_clock::time_point start;
    bool timed_out = false;
    if (timeout) {
        start = std::chrono::steady_clock::now();
        timed_out = !thread->status_cond.wait_for(thread_lock, std::chrono::microseconds{ *timeout }, running);
    } else {
        thread->status_cond.wait(thread_lock, running);
    }
    thread_lock.unlock();
    primitive_lock.lock();

    // A signaler can dequeue us after wait_for expires but before we relock.
    const auto pending = queue->find(thread);
    if (pending != queue->end()) {
        queue->erase(pending);
        if (!timed_out)
            return SCE_KERNEL_ERROR_WAIT_CANCEL;

        *timeout = 0;
        thread_lock.lock();
        // exit_delete may already have set us running while we relocked.
        if (thread->status == ThreadStatus::wait)
            thread->update_status(ThreadStatus::run, ThreadStatus::wait);
        thread_lock.unlock();
        return RET_ERROR(SCE_KERNEL_ERROR_WAIT_TIMEOUT);
    }
    if (timeout) {
        const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count();
        *timeout = elapsed >= *timeout ? 0 : *timeout - static_cast<uint32_t>(elapsed);
    }
    return SCE_KERNEL_OK;
}

// Opt-in only: primitive_lock is held, thread_lock is not. The caller's
// cancellation flag (if any) lives on the parked fiber until we unlink it.
inline static int handle_cooperative_wait(KernelState &kernel, const ThreadStatePtr &thread,
    std::unique_lock<std::mutex> &thread_lock, std::unique_lock<std::mutex> &primitive_lock,
    WaitingThreadQueuePtr &queue, SceUInt *timeout, KernelExecutionHost::WaitResult *wait_result = nullptr) {
    const auto start = std::chrono::steady_clock::now();
    const auto duration = timeout ? std::optional<uint32_t>(*timeout) : std::nullopt;
    primitive_lock.unlock();
    KernelExecutionHost::WaitResult result;
    try {
        result = kernel.execution_host->wait_sync(*thread, duration);
    } catch (...) {
        // Never retain a pointer to the unwinding fiber's cancellation flag.
        primitive_lock.lock();
        const auto pending = queue->find(thread);
        if (pending != queue->end())
            queue->erase(pending);
        thread_lock.lock();
        thread->update_status(ThreadStatus::run);
        thread_lock.unlock();
        throw;
    }
    if (wait_result)
        *wait_result = result;
    primitive_lock.lock();
    // Unlock/signal/cancel may already have erased the original iterator.
    const auto pending = queue->find(thread);
    const bool still_queued = pending != queue->end();
    if (still_queued)
        queue->erase(pending);
    thread_lock.lock();
    thread->update_status(ThreadStatus::run);
    thread_lock.unlock();
    if (timeout) {
        const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count();
        *timeout = elapsed >= *duration ? 0 : *duration - static_cast<uint32_t>(elapsed);
    }
    if (still_queued)
        return result == KernelExecutionHost::WaitResult::timeout
            ? SCE_KERNEL_ERROR_WAIT_TIMEOUT : SCE_KERNEL_ERROR_WAIT_CANCEL;
    return SCE_KERNEL_OK; // caller checks its explicit cancellation flag
}

// *****************
// * Simple events *
// *****************

SceUID simple_event_create(KernelState &kernel, MemState &mem, const char *export_name, const char *name, SceUID thread_id, SceUInt32 attr, SceUInt32 init_pattern) {
    if ((strlen(name) > 31) && ((attr & 0x80) == 0x80)) {
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);
    }

    const SceUID uid = kernel.get_next_uid();

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} pattern: {:#b}",
            export_name, uid, thread_id, name, attr, init_pattern);
    }

    const SimpleEventPtr event = std::make_shared<SimpleEvent>();
    event->uid = uid;
    event->pattern = init_pattern;
    strncpy(event->name, name, KERNELOBJECT_MAX_NAME_LENGTH);
    event->attr = attr;
    if (event->attr & SCE_KERNEL_ATTR_TH_PRIO) {
        event->waiting_threads = std::make_unique<PriorityThreadDataQueue<WaitingThreadData>>();
    } else {
        event->waiting_threads = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();
    }

    event->last_user_data = 0;
    event->auto_reset = (event->attr & SCE_KERNEL_EVENT_ATTR_AUTO_RESET);
    event->cb_wakeup_only = (event->attr & SCE_KERNEL_ATTR_NOTIFY_CB_WAKEUP_ONLY);

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    kernel.simple_events.emplace(uid, event);

    return uid;
}

SceInt32 simple_event_waitorpoll(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, SceUInt32 wait_pattern, SceUInt32 *result_pattern, SceUInt64 *user_data, SceUInt32 *timeout, bool is_wait) {
    const SimpleEventPtr event = lock_and_find(event_id, kernel.simple_events, kernel.mutex);
    if (!event) {
        // this may also be a timer event
        return timer_waitorpoll(kernel, export_name, thread_id, event_id, wait_pattern, result_pattern, user_data, timeout, is_wait);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} existing_pattern: {:#b} wait_pattern: {:#b} timeout: {}"
                  " waiting_threads: {}",
            export_name, event->uid, thread_id, event->name, event->attr, event->pattern, wait_pattern, timeout ? *timeout : 0,
            event->waiting_threads->size());
    }

    const ThreadStatePtr thread = kernel.get_thread(thread_id);

    std::unique_lock<std::mutex> event_lock(event->mutex);
    if (event->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVENT_ID);

    if (result_pattern)
        *result_pattern = event->pattern;

    if (event->pattern & wait_pattern) {
        if (event->auto_reset)
            // all common bits are zeroed
            event->pattern &= ~wait_pattern;

        if (user_data)
            *user_data = event->last_user_data;

        return SCE_KERNEL_OK;
    } else if (is_wait) {
        std::unique_lock<std::mutex> thread_lock(thread->mutex);
        thread->update_status(ThreadStatus::wait, ThreadStatus::run);

        WaitingThreadData data;
        data.thread = thread;
        data.result_pattern = result_pattern;
        data.user_data = user_data;
        data.pattern = wait_pattern;
        data.priority = thread->priority;
        SceInt32 wake_error = SCE_KERNEL_OK;
        data.wake_error = &wake_error;

        const auto data_it = event->waiting_threads->push(data);
        thread_lock.unlock();

        int err = handle_timeout(kernel, thread, thread_lock, event_lock, event->waiting_threads, data_it, export_name, timeout);
        if (err == SCE_KERNEL_OK)
            err = wake_error;
        if (err < 0) {
            // set it only if a timeout occurs
            // otherwise set in simple_event_setorpulse
            if (user_data)
                *user_data = event->last_user_data;
            if (result_pattern)
                *result_pattern = event->pattern;
        }
        return err;
    } else {
        return SCE_KERNEL_ERROR_EVENT_COND;
    }
}

// SceKernelThreadMgr 3.74 event set: the bits join the pattern with their
// user data, and every waiter whose pattern they meet wakes with them. The
// caller holds the event's mutex.
static void set_simple_event(SimpleEvent &event, SceUInt32 pattern, SceUInt64 user_data) {
    const SceUInt32 new_pattern = event.pattern | pattern;
    event.pattern = new_pattern;
    event.last_user_data = user_data;

    for (auto it = event.waiting_threads->begin(); it != event.waiting_threads->end();) {
        const auto waiting_thread_data = *it;
        const auto waiting_thread = waiting_thread_data.thread;
        const auto waiting_pattern = waiting_thread_data.pattern;

        if (event.pattern & waiting_pattern) {
            const std::lock_guard<std::mutex> waiting_thread_lock(waiting_thread->mutex);
            if (skip_cancelled_waiter(waiting_thread_data)) {
                event.waiting_threads->erase(it++);
                continue;
            }
            if (waiting_thread_data.result_pattern)
                *waiting_thread_data.result_pattern = new_pattern;

            if (waiting_thread_data.user_data)
                *waiting_thread_data.user_data = event.last_user_data;

            if (event.auto_reset)
                // all common bit are zeroed
                event.pattern &= ~waiting_pattern;

            waiting_thread->update_status(ThreadStatus::run, ThreadStatus::wait);

            event.waiting_threads->erase(it++);
        } else {
            ++it;
        }
    }
}

// The user data of the OPEN, CLOSE and DELETE bits: the calling thread's uid
// in the high word, the process's in the low one.
static SceUInt64 handle_event_user_data(SceUID thread_id) {
    return (static_cast<SceUInt64>(static_cast<SceUInt32>(thread_id)) << 32) | static_cast<SceUInt32>(KernelState::process_id);
}

SceInt32 simple_event_setorpulse(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, SceUInt32 pattern, SceUInt64 user_data, bool is_set) {
    const SimpleEventPtr event = lock_and_find(event_id, kernel.simple_events, kernel.mutex);
    if (!event) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVENT_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} existing_pattern: {:#b} set_pattern: {:#b}"
                  " waiting_threads: {}",
            export_name, event->uid, thread_id, event->name, event->attr, event->pattern, pattern,
            event->waiting_threads->size());
    }

    const std::lock_guard<std::mutex> event_lock(event->mutex);
    if (event->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVENT_ID);
    const SceUInt32 old_pattern = event->pattern;
    const SceUInt64 old_user_data = event->last_user_data;
    set_simple_event(*event, pattern, user_data);

    if (!is_set) {
        event->pattern = old_pattern;
        event->last_user_data = old_user_data;
    }

    return SCE_KERNEL_OK;
}

SceInt32 simple_event_clear(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, SceUInt32 clear_pattern) {
    const SimpleEventPtr event = lock_and_find(event_id, kernel.simple_events, kernel.mutex);
    if (!event) {
        // this may also be a timer event
        return timer_clear(kernel, export_name, thread_id, event_id, clear_pattern);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} clear_pattern: {:#b}",
            export_name, event_id, thread_id, clear_pattern);
    }

    const std::lock_guard<std::mutex> event_lock(event->mutex);
    if (event->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVENT_ID);

    event->pattern &= clear_pattern;

    return SCE_KERNEL_OK;
}

// SceKernelThreadMgr 3.74 raises OPEN on an event object it opens, CLOSE or
// DELETE on one whose handle it closes, before the last handle destroys it.
SceUID simple_event_open(KernelState &kernel, const char *export_name, SceUID thread_id, const char *name) {
    const SceUID uid = open_handle(kernel, export_name, kernel.simple_events, name, NameLookup::Class);
    if (uid < 0)
        return uid;
    const SimpleEventPtr event = lock_and_find(uid, kernel.simple_events, kernel.mutex);
    const std::lock_guard<std::mutex> event_lock(event->mutex);
    set_simple_event(*event, SCE_KERNEL_EVENT_OPEN, handle_event_user_data(thread_id));
    return uid;
}

SceInt32 simple_event_close(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, HandleClose how) {
    SimpleEventPtr event;
    bool last = false;
    if (auto error = close_handle(kernel, export_name, kernel.simple_events, event_id, how, SCE_KERNEL_ERROR_UNKNOWN_EVENT_ID, event, last))
        return error;

    const std::lock_guard<std::mutex> event_lock(event->mutex);
    set_simple_event(*event, how == HandleClose::Delete ? SCE_KERNEL_EVENT_DELETE : SCE_KERNEL_EVENT_CLOSE, handle_event_user_data(thread_id));
    if (!last)
        return SCE_KERNEL_OK;

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} existing_pattern: {:#b} waiting_threads: {}",
            export_name, event->uid, thread_id, event->name, event->attr, event->pattern, event->waiting_threads->size());
    }

    event->deleted = true;
    wake_waiters_with_error(*event->waiting_threads, SCE_KERNEL_ERROR_WAIT_DELETE);
    return SCE_KERNEL_OK;
}

// *********
// * Timer *
// *********

inline uint64_t get_current_time() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now().time_since_epoch())
        .count();
}

SceUID timer_create(KernelState &kernel, MemState &mem, const char *export_name, const char *name, SceUID thread_id, SceUInt32 attr) {
    if ((strlen(name) > 31) && ((attr & 0x80) == 0x80)) {
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);
    }

    const SceUID uid = kernel.get_next_uid();

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {}",
            export_name, uid, thread_id, name, attr);
    }

    const TimerPtr timer = std::make_shared<Timer>();
    timer->uid = uid;
    timer->next_event = std::numeric_limits<uint64_t>::max();
    strncpy(timer->name, name, KERNELOBJECT_MAX_NAME_LENGTH);
    timer->attr = attr;
    if (attr & SCE_KERNEL_ATTR_TH_PRIO) {
        timer->waiting_threads = std::make_unique<PriorityThreadDataQueue<WaitingThreadData>>();
    } else {
        timer->waiting_threads = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();
    }

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    kernel.timers.emplace(uid, timer);

    return uid;
}

// The timer's pattern: its event bits and, while set, SCE_KERNEL_EVENT_TIMER.
static SceUInt32 timer_pattern(const Timer &timer) {
    return timer.pattern | (timer.event_set ? SCE_KERNEL_EVENT_TIMER : 0);
}

// An event set on a timer (see set_simple_event); the timer's own bit is not
// raised this way. The caller holds the timer's mutex.
static void set_timer_event(Timer &timer, SceUInt32 pattern, SceUInt64 user_data) {
    timer.pattern |= pattern;
    timer.last_user_data = user_data;
    for (auto it = timer.waiting_threads->begin(); it != timer.waiting_threads->end();) {
        const auto data = *it;
        const SceUInt32 matched = timer_pattern(timer) & data.pattern;
        if (!matched) {
            ++it;
            continue;
        }
        const std::lock_guard<std::mutex> thread_lock(data.thread->mutex);
        if (skip_cancelled_waiter(data)) {
            timer.waiting_threads->erase(it++);
            continue;
        }
        if (data.result_pattern)
            *data.result_pattern = timer_pattern(timer);
        if (data.user_data)
            *data.user_data = timer.last_user_data;
        if (timer.attr & SCE_KERNEL_EVENT_ATTR_AUTO_RESET) {
            timer.pattern &= ~matched;
            if (matched & SCE_KERNEL_EVENT_TIMER)
                timer.event_set = false;
        }
        data.thread->update_status(ThreadStatus::run);
        timer.waiting_threads->erase(it++);
    }
    timer.condvar.notify_all();
}

SceUID timer_open(KernelState &kernel, const char *export_name, SceUID thread_id, const char *pName) {
    const SceUID uid = open_handle(kernel, export_name, kernel.timers, pName, NameLookup::Class);
    if (uid < 0)
        return uid;
    const TimerPtr timer = lock_and_find(uid, kernel.timers, kernel.mutex);
    const std::lock_guard<std::mutex> timer_lock(timer->mutex);
    set_timer_event(*timer, SCE_KERNEL_EVENT_OPEN, handle_event_user_data(thread_id));
    return uid;
}

TimerPtr timer_find(KernelState &kernel, SceUID timer_handle) {
    const TimerPtr timer = lock_and_find(timer_handle, kernel.timers, kernel.mutex);
    return timer && !timer->deleted ? timer : nullptr;
}

// SceKernelThreadMgr 3.74 DeleteTimer stops and deletes the timer even while
// opened handles remain; they then only close. CloseTimer closes a handle.
// The timer is destroyed with its last handle: the threads still waiting on
// it wake with WAIT_DELETE (the event destructor).
SceInt32 timer_close(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID timer_handle, HandleClose how) {
    if (how == HandleClose::Delete && !timer_find(kernel, timer_handle))
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID);
    TimerPtr timer;
    bool last = false;
    if (auto error = close_handle(kernel, export_name, kernel.timers, timer_handle, how, SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID, timer, last))
        return error;

    if (LOG_SYNC_PRIMITIVES)
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\"", export_name, timer->uid, thread_id, timer->name);

    const std::lock_guard<std::mutex> timer_lock(timer->mutex);
    if (how == HandleClose::Delete) {
        timer->deleted = true;
        timer->is_started = false;
        timer->next_event = std::numeric_limits<uint64_t>::max();
    }
    set_timer_event(*timer, how == HandleClose::Delete ? SCE_KERNEL_EVENT_DELETE : SCE_KERNEL_EVENT_CLOSE, handle_event_user_data(thread_id));
    if (last) {
        timer->deleted = true;
        timer->is_started = false;
        timer->next_event = std::numeric_limits<uint64_t>::max();
        wake_waiters_with_error(*timer->waiting_threads, SCE_KERNEL_ERROR_WAIT_DELETE);
        timer->condvar.notify_all();
    }
    return SCE_KERNEL_OK;
}

static void timer_schedule_event(TimerPtr &timer) {
    uint64_t curr_time = get_current_time();
    timer->next_event = curr_time + timer->event_interval;

    timer->condvar.notify_all();
}

SceInt32 timer_set(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID timer_handle, SceUID type, SceKernelSysClock *interval, SceInt32 repeats) {
    TimerPtr timer = timer_find(kernel, timer_handle);
    if (!timer)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID);

    if (!interval)
        return RET_ERROR(SCE_KERNEL_ERROR_INVALID_ARGUMENT);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} type: {} interval: {} repeats: {}"
                  " waiting_threads: {}",
            export_name, timer->uid, thread_id, timer->name, timer->attr, type, *interval,
            repeats, timer->waiting_threads->size());
    }

    const std::lock_guard<std::mutex> timer_lock(timer->mutex);
    timer->is_pulse = type != 0;
    timer->is_repeat = repeats != 0;
    timer->event_interval = *interval;

    if (timer->is_started)
        timer_schedule_event(timer);

    return SCE_KERNEL_OK;
}

// Only simple_event_waitorpoll calls this: a timer is waited on as an event.
// Waiters are served in queue order: only the first one times the next
// expiry. An event bit set on the timer (set_timer_event) or its destruction
// dequeues a waiter and sets it running with its result.
SceInt32 timer_waitorpoll(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, SceUInt32 bit_pattern, SceUInt32 *result_pattern, SceUInt64 *user_data, SceUInt32 *timeout, bool is_wait) {
    TimerPtr timer = timer_find(kernel, event_id);
    if (!timer) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVENT_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} timeout: {}"
                  " waiting_threads: {}",
            export_name, timer->uid, thread_id, timer->name, timer->attr, timeout ? *timeout : 0,
            timer->waiting_threads->size());
    }

    if (timeout)
        LOG_WARN_ONCE("Ignoring timeout");

    const ThreadStatePtr thread = kernel.get_thread(thread_id);

    std::unique_lock<std::mutex> lock(timer->mutex);
    // Deleted meanwhile: its waiters were already woken.
    if (timer->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVENT_ID);
    const bool auto_reset = timer->attr & SCE_KERNEL_EVENT_ATTR_AUTO_RESET;

    uint64_t current_time = get_current_time();
    auto set_next_event = [&]() {
        if (timer->is_repeat) {
            // the event repeats every timer->event_interval, go to the next one after current_time
            timer->next_event += ((current_time - timer->next_event - 1) / timer->event_interval + 1) * timer->event_interval;
        } else {
            timer->next_event = std::numeric_limits<uint64_t>::max();
        }
    };
    // The timer bit is set once the expiry passed; a pulse timer only wakes
    // the waiter already waiting.
    const auto fire = [&](bool waiting) {
        if (timer->next_event >= current_time)
            return false;
        if (!timer->is_pulse)
            timer->event_set = true;
        set_next_event();
        return waiting || !timer->is_pulse;
    };
    const auto report = [&](SceUInt32 matched) {
        if (result_pattern)
            *result_pattern = timer_pattern(*timer) | (matched & SCE_KERNEL_EVENT_TIMER);
        if (user_data)
            *user_data = (matched & ~SCE_KERNEL_EVENT_TIMER) ? timer->last_user_data : 0;
        if (auto_reset) {
            timer->pattern &= ~matched;
            if (matched & SCE_KERNEL_EVENT_TIMER)
                timer->event_set = false;
        }
    };

    fire(false);
    if (const SceUInt32 matched = timer_pattern(*timer) & bit_pattern) {
        report(matched);
        return SCE_KERNEL_OK;
    }
    if (!is_wait) {
        if (result_pattern)
            *result_pattern = timer_pattern(*timer);
        return SCE_KERNEL_ERROR_EVENT_COND;
    }
    if (kernel.execution_host)
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_CONTEXT);

    thread->update_status(ThreadStatus::wait, ThreadStatus::run);
    WaitingThreadData data;
    data.thread = thread;
    data.result_pattern = result_pattern;
    data.user_data = user_data;
    data.pattern = bit_pattern;
    data.priority = thread->priority;
    SceInt32 wake_error = SCE_KERNEL_OK;
    data.wake_error = &wake_error;
    timer->waiting_threads->push(data);

    while (true) {
        const auto queued = timer->waiting_threads->find(thread);
        if (queued == timer->waiting_threads->end())
            return wake_error; // woken by an event bit or the timer's destruction
        if (thread->status == ThreadStatus::run) {
            // The waiting thread itself was deleted.
            timer->waiting_threads->erase(queued);
            timer->condvar.notify_all();
            return SCE_KERNEL_ERROR_WAIT_CANCEL;
        }
        current_time = get_current_time();
        // Whether this is the first waiter for the timer's own bit.
        bool first = false;
        for (auto it = timer->waiting_threads->begin(); it != timer->waiting_threads->end(); ++it) {
            const auto waiting = *it;
            if (waiting.pattern & SCE_KERNEL_EVENT_TIMER) {
                first = waiting.thread == thread;
                break;
            }
        }
        if (first && (timer->event_set || current_time >= timer->next_event)) {
            std::unique_lock<std::mutex> thread_lock(thread->mutex);
            if (thread->status != ThreadStatus::wait) {
                timer->waiting_threads->erase(queued);
                thread_lock.unlock();
                timer->condvar.notify_all();
                return SCE_KERNEL_ERROR_WAIT_CANCEL;
            }
            if (timer->event_set || fire(true)) {
                timer->waiting_threads->erase(queued);
                thread->update_status(ThreadStatus::run, ThreadStatus::wait);
                thread_lock.unlock();
                break;
            }
        }
        if (first && timer->next_event != std::numeric_limits<uint64_t>::max())
            timer->condvar.wait_for(lock, std::chrono::microseconds(timer->next_event - current_time));
        else
            timer->condvar.wait(lock);
    }

    report(SCE_KERNEL_EVENT_TIMER);
    if (!auto_reset && timer->is_pulse)
        timer->event_set = false;
    // The next waiter becomes first.
    timer->condvar.notify_all();
    return SCE_KERNEL_OK;
}

// this function is actually only called by simple_event_clear
SceInt32 timer_clear(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, SceUInt32 clear_pattern) {
    TimerPtr timer = timer_find(kernel, event_id);
    if (!timer) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVENT_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {}",
            export_name, event_id, thread_id);
    }

    // ClearEvent keeps the bits of clear_pattern.
    std::lock_guard<std::mutex> guard(timer->mutex);
    timer->pattern &= clear_pattern;
    if (!(clear_pattern & SCE_KERNEL_EVENT_TIMER))
        timer->event_set = false;
    return SCE_KERNEL_OK;
}

SceInt32 timer_start(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID timer_handle) {
    TimerPtr timer = timer_find(kernel, timer_handle);
    if (!timer)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID);

    if (timer->is_started)
        return 1;

    const std::lock_guard<std::mutex> guard(timer->mutex);
    timer->is_started = true;
    timer->time = get_current_time();

    if (timer->event_interval != 0)
        timer_schedule_event(timer);

    return SCE_KERNEL_OK;
}

SceInt32 timer_stop(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID timer_handle) {
    const TimerPtr timer = timer_find(kernel, timer_handle);
    if (!timer)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID);

    const std::lock_guard<std::mutex> timer_lock(timer->mutex);
    bool was_stopped = !timer->is_started;
    timer->is_started = false;
    timer->time = get_current_time();
    timer->next_event = std::numeric_limits<uint64_t>::max();

    return static_cast<int>(was_stopped);
}

// *********
// * Mutex *
// *********

namespace {
// Keep the guest workarea words used by the generated probe an explicit ABI.
static_assert(sizeof(SceKernelLwMutexWork) == 32);
static_assert(offsetof(SceKernelLwMutexWork, owner) == 0);
static_assert(offsetof(SceKernelLwMutexWork, lockCount) == 8);
static_assert(offsetof(SceKernelLwMutexWork, attr) == 12);
static_assert(offsetof(SceKernelLwMutexWork, uid) == 16);
static_assert(SCE_KERNEL_MUTEX_ATTR_RECURSIVE == vita3k::wasmjit::kInlineMutexRecursive);

// These helpers are only used between generated phases, on the cooperative
// host's single OS thread. Never overwrite dirty state to "recover": doing so
// would let HLE/scheduling observe stale kernel owners after an inline update.
[[noreturn]] void mutex_inline_corruption(const char *reason) noexcept {
    std::fprintf(stderr, "[inline-mutex] invariant failure: %s\n", reason);
    std::abort();
}

vita3k::wasmjit::InlineMutexEntry *find_inline_mutex_entry(KernelState &kernel, const Mutex &mutex) noexcept {
    if (!kernel.execution_host || !kernel.inline_mutex_table || !mutex.workarea)
        return nullptr;
    auto &table = *kernel.inline_mutex_table;
    if (table.dirty_head)
        mutex_inline_corruption("HLE entered before committing generated updates");
    auto &entry = table.entries[vita3k::wasmjit::inline_mutex_index(mutex.workarea.address())];
    // A suspended old guard may outlive deletion and reuse of this slot. A
    // refresh must neither resurrect that lifetime nor overwrite a collision.
    if (entry.uid != static_cast<uint32_t>(mutex.uid) || entry.workarea != mutex.workarea.address())
        return nullptr;
    if (entry.dirty || entry.next_dirty)
        mutex_inline_corruption("dirty slot at an HLE boundary");
    return &entry;
}

void refresh_inline_mutex(KernelState &kernel, const Mutex &mutex) noexcept {
    auto *entry = find_inline_mutex_entry(kernel, mutex);
    if (!entry)
        return;
    entry->enabled = 0;
    entry->owner = mutex.owner ? static_cast<uint32_t>(mutex.owner->id) : vita3k::wasmjit::kInlineMutexNoOwner;
    entry->count = static_cast<uint32_t>(mutex.lock_count);
    entry->attr = mutex.attr;
    // Preserve unusual HLE counts/owners exactly, but never accelerate them.
    entry->enabled = mutex.inline_access_depth == 0 && mutex.waiting_threads
        && mutex.waiting_threads->empty() && mutex.lock_count >= 0
        && ((mutex.lock_count == 0) == !mutex.owner)
        && (!mutex.owner || mutex.owner->id > 0);
}

void register_inline_mutex(KernelState &kernel, const Mutex &mutex) noexcept {
    if (!kernel.execution_host || !kernel.inline_mutex_table || !mutex.workarea || mutex.uid <= 0)
        return;
    auto &table = *kernel.inline_mutex_table;
    if (table.dirty_head)
        mutex_inline_corruption("mutex created before committing generated updates");
    auto &entry = table.entries[vita3k::wasmjit::inline_mutex_index(mutex.workarea.address())];
    if (entry.uid != 0)
        return; // Never evict a live slot, even if its inline access is disabled.
    if (entry.dirty || entry.next_dirty)
        mutex_inline_corruption("dirty slot registered as a new mutex");
    entry = {};
    entry.workarea = mutex.workarea.address();
    entry.uid = static_cast<uint32_t>(mutex.uid);
    refresh_inline_mutex(kernel, mutex);
}

void clear_inline_mutex(KernelState &kernel, const Mutex &mutex) noexcept {
    if (auto *entry = find_inline_mutex_entry(kernel, mutex))
        *entry = {}; // Clear both lifetime tags and enabled before map erasure.
}

// Registration and releasing a detached slot are serialized by kernel.mutex.
void register_mt_lwmutex(vita3k::wasmjit::MtLwMutexTable &table, Mutex &mutex) noexcept {
    using namespace vita3k::wasmjit;
    static_assert(kInlineMutexRecursive == SCE_KERNEL_MUTEX_ATTR_RECURSIVE);
    static_assert(offsetof(SceKernelLwMutexWork, uid) == 16);
    const auto address = mutex.workarea.address();
    auto &slot = table.entries[mt_lwmutex_index(address)];
    if (slot.uid.load(std::memory_order_relaxed) || mutex.uid <= 0)
        return;
    const auto generation = (slot.state.load(std::memory_order_relaxed) & kMtGenerationMask) + kMtGenerationStep;
    if (!generation) // Never recycle a generation an outstanding CAS might still hold.
        return;
    slot.workarea.store(address, std::memory_order_relaxed);
    slot.attr.store(mutex.attr, std::memory_order_relaxed);
    slot.uid.store(mutex.uid, std::memory_order_relaxed);
    mutex.mt_fast_slot = &slot;
    const bool eligible = mutex.mt_fast_eligible();
    if (eligible)
        mutex.owner.reset();
    slot.state.store(eligible ? mt_pack(generation, mutex.owner_id, mutex.lock_count) : generation | kMtLwMutexSlowBit,
        std::memory_order_release);
}

class InlineMutexAccessGuard {
    MtLwMutexHleGuard mt_access;
    KernelState &kernel;
    Mutex &mutex;
    const bool active;

public:
    // The caller holds mutex.mutex on entry and again at destruction. Only
    // handle_cooperative_wait releases it meanwhile; this guard stays on the
    // parked fiber, so a second HLE operation cannot prematurely re-enable it.
    InlineMutexAccessGuard(KernelState &kernel, Mutex &mutex) noexcept
        : mt_access(mutex)
        , kernel(kernel)
        , mutex(mutex)
        , active(kernel.execution_host && kernel.inline_mutex_table) {
        if (!active)
            return; // Desktop does not even change the access depth.
        if (mutex.inline_access_depth == std::numeric_limits<unsigned>::max())
            mutex_inline_corruption("HLE access depth overflow");
        ++mutex.inline_access_depth;
        if (auto *entry = find_inline_mutex_entry(kernel, mutex))
            entry->enabled = 0;
    }

    ~InlineMutexAccessGuard() noexcept {
        if (!active)
            return;
        if (mutex.inline_access_depth == 0)
            mutex_inline_corruption("unbalanced HLE access depth");
        --mutex.inline_access_depth;
        refresh_inline_mutex(kernel, mutex);
    }

    InlineMutexAccessGuard(const InlineMutexAccessGuard &) = delete;
    InlineMutexAccessGuard &operator=(const InlineMutexAccessGuard &) = delete;
};
} // namespace

void mutex_inline_commit(KernelState &kernel, const ThreadStatePtr &running_thread) noexcept {
    auto *table = kernel.inline_mutex_table.get();
    if (!table || !table->dirty_head)
        return;
    if (!kernel.execution_host || !running_thread || running_thread->id <= 0)
        mutex_inline_corruption("generated updates without a running cooperative thread");

    // No allocation, locks, callbacks or stack switches: no observer may run
    // until ALL dirty slots are committed. Work is proportional to distinct
    // changed slots, not inline calls or table capacity. Clearing dirty also
    // detects duplicate/cyclic links without a table-sized visited scan.
    uint32_t remaining = vita3k::wasmjit::kInlineMutexEntries;
    while (table->dirty_head) {
        const uint32_t link = table->dirty_head;
        if (remaining == 0 || link > vita3k::wasmjit::kInlineMutexEntries)
            mutex_inline_corruption("invalid or cyclic dirty list");
        --remaining;
        auto &entry = table->entries[link - 1];
        if (entry.dirty != 1 || entry.enabled != 1 || entry.uid == 0
            || entry.uid > static_cast<uint32_t>(std::numeric_limits<SceUID>::max())
            || !entry.workarea || vita3k::wasmjit::inline_mutex_index(entry.workarea) != link - 1
            || entry.next_dirty > vita3k::wasmjit::kInlineMutexEntries)
            mutex_inline_corruption("invalid dirty slot metadata");

        const auto found = kernel.lwmutexes.find(static_cast<SceUID>(entry.uid));
        if (found == kernel.lwmutexes.end() || !found->second)
            mutex_inline_corruption("dirty slot refers to a deleted mutex");
        auto &mutex = *found->second;
        if (static_cast<uint32_t>(mutex.uid) != entry.uid || mutex.workarea.address() != entry.workarea
            || mutex.attr != entry.attr || mutex.inline_access_depth != 0
            || !mutex.waiting_threads || !mutex.waiting_threads->empty())
            mutex_inline_corruption("dirty slot lifetime or HLE state mismatch");

        const bool free = entry.owner == vita3k::wasmjit::kInlineMutexNoOwner;
        if ((!free && entry.owner != static_cast<uint32_t>(running_thread->id))
            || (entry.count == 0) != free
            || entry.count > static_cast<uint32_t>(std::numeric_limits<int>::max())
            || mutex.lock_count < 0 || ((mutex.lock_count == 0) != !mutex.owner)
            || (mutex.owner && mutex.owner != running_thread))
            mutex_inline_corruption("invalid inline owner or count");

        mutex.lock_count = static_cast<int>(entry.count);
        mutex.owner = free ? ThreadStatePtr{} : running_thread;
        mutex.owner_id = free ? 0 : running_thread->id;
        table->dirty_head = entry.next_dirty;
        entry.dirty = 0;
        entry.next_dirty = 0;
    }
}

// SceKernelThreadMgr 3.74: the owner of a priority-ceiling mutex runs at its
// ceiling priority at least. The caller holds the mutex's lock.
static void set_mutex_owner(Mutex &mutex, ThreadStatePtr owner) {
    if (mutex.ceiling_priority && mutex.owner != owner) {
        if (mutex.owner)
            mutex.owner->remove_ceiling(mutex.ceiling_priority);
        if (owner)
            owner->add_ceiling(mutex.ceiling_priority);
    }
    mutex.owner_id = owner ? owner->id : 0;
    mutex.owner = std::move(owner);
}

SceUID mutex_create(SceUID *uid_out, KernelState &kernel, MemState &mem, const char *export_name, const char *mutex_name, SceUID thread_id, SceUInt attr, int init_count, Ptr<SceKernelLwMutexWork> workarea, SyncWeight weight, int ceiling_priority) {
    if ((strlen(mutex_name) > 31) && ((attr & 0x80) == 0x80)) {
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);
    }
    // Only a recursive mutex starts locked more than once.
    if (init_count < 0 || (init_count > 1 && !(attr & SCE_KERNEL_MUTEX_ATTR_RECURSIVE)))
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_COUNT);

    const MutexPtr mutex = std::make_shared<Mutex>();
    const SceUID uid = kernel.get_next_uid();
    mutex->uid = uid;
    mutex->init_count = init_count;
    mutex->lock_count = init_count;
    mutex->workarea = workarea;
    strncpy(mutex->name, mutex_name, KERNELOBJECT_MAX_NAME_LENGTH);
    mutex->attr = attr;
    mutex->ceiling_priority = ceiling_priority;
    if (init_count > 0)
        set_mutex_owner(*mutex, kernel.get_thread(thread_id));
    if (mutex->attr & SCE_KERNEL_ATTR_TH_PRIO) {
        mutex->waiting_threads = std::make_unique<PriorityThreadDataQueue<WaitingThreadData>>();
    } else {
        mutex->waiting_threads = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();
    }

    if (weight == SyncWeight::Light) {
        SceKernelLwMutexWork *workarea_mem = workarea.get(mem);
        workarea_mem->lockCount = init_count;
        if (workarea_mem->lockCount)
            workarea_mem->owner = thread_id;
        else if (kernel.execution_host)
            workarea_mem->owner = static_cast<uint32_t>(-1);
        workarea_mem->attr = attr;
    }

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    auto &mutexes = get_mutexes(kernel, weight);
    mutexes.emplace(uid, mutex);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} init_count: {}",
            export_name, uid, thread_id, mutex_name, attr, init_count);
    }

    if (weight == SyncWeight::Light && kernel.mt_lwmutex_table && !(workarea.address() & 3)) {
        auto *guest_uid = &workarea.get(mem)->uid;
        std::atomic_ref(*guest_uid).store(uid, std::memory_order_relaxed);
        if (uid_out && uid_out != guest_uid)
            *uid_out = uid;
        register_mt_lwmutex(*kernel.mt_lwmutex_table, *mutex);
    } else if (uid_out) {
        *uid_out = uid;
    }

    if (weight == SyncWeight::Light && kernel.execution_host && kernel.inline_mutex_table) {
        // The module normally aliases uid_out to workarea.uid. Also initialize
        // it for direct kernel callers before publishing the slot's lifetime.
        workarea.get(mem)->uid = uid;
        register_inline_mutex(kernel, *mutex);
    }

    return SCE_KERNEL_OK;
}

SceUID mutex_open(KernelState &kernel, const char *export_name, const char *pName) {
    return open_handle(kernel, export_name, kernel.mutexes, pName, NameLookup::Any);
}

inline static void mutex_release_locked(KernelState &kernel, Mutex &mutex, int unlock_count);

inline static int mutex_lock_impl(KernelState &kernel, MemState &mem, const char *export_name, SceUID thread_id, const ThreadStatePtr &thread, int lock_count, MutexPtr &mutex, SyncWeight weight, SceUInt *timeout, bool only_try, SceUID relock_cond = 0) {
    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} lock_count: {} timeout: {} waiting_threads: {}",
            export_name, mutex->uid, thread_id, mutex->name, mutex->attr, mutex->lock_count, timeout ? *timeout : 0,
            mutex->waiting_threads->size());
    }

    std::unique_lock<std::mutex> mutex_lock(mutex->mutex);
    if (mutex->deleted)
        return unknown_mutex_id(export_name, weight);
    const InlineMutexAccessGuard inline_access(kernel, *mutex);

    bool is_recursive = (mutex->attr & SCE_KERNEL_MUTEX_ATTR_RECURSIVE);
    // SceLibKernel sceKernelTryLockLwMutex (0x810003c0) checks ownership
    // before a count above one; every other entry validates the count first.
    const bool owned = mutex->lock_count != 0;
    if (mutex_count_is_illegal(*mutex, lock_count) && !(only_try && weight == SyncWeight::Light && owned && lock_count > 0))
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_COUNT);

    // Uncontended fast path: the mutex is free, so take ownership inline.
    // No wait-queue entry, no thread-status transition and — on the
    // cooperative (browser) runtime — no fiber park/wake round-trip through
    // the scheduler. The workarea mirror update is plain guest-memory writes.
    // A free mutex has no waiters at an HLE boundary (mutex_unlock always
    // transfers ownership directly to the next waiter instead of freeing),
    // so taking it here cannot disturb wake order.
    if (mutex->lock_count == 0) {
        mutex->lock_count += lock_count;
        set_mutex_owner(*mutex, thread);

        if (weight == SyncWeight::Light) {
            mutex->workarea.get(mem)->lockCount = mutex->lock_count;
            if (mutex->owner_id == thread_id) {
                mutex->workarea.get(mem)->owner = thread_id;
            }
        }

        return SCE_KERNEL_OK;
    }

    // Owned by ourselves: recursive take (or a recursion error on a
    // non-recursive mutex). Also completes inline, same as above.
    if (mutex->owner_id == thread_id) {
        if (is_recursive) {
            if (mutex->lock_count > std::numeric_limits<int>::max() - lock_count)
                return RET_ERROR(weight == SyncWeight::Light ? SCE_KERNEL_ERROR_LW_MUTEX_LOCK_OVF : SCE_KERNEL_ERROR_MUTEX_LOCK_OVF);
            mutex->lock_count += lock_count;
            if (weight == SyncWeight::Light)
                mutex->workarea.get(mem)->lockCount = mutex->lock_count;

            return SCE_KERNEL_OK;
        }
        if (weight == SyncWeight::Light)
            return RET_ERROR(SCE_KERNEL_ERROR_LW_MUTEX_RECURSIVE);

        return RET_ERROR(SCE_KERNEL_ERROR_MUTEX_RECURSIVE);
    }

    // Contended slow path: held by another thread. Semantics unchanged:
    // only_try fails without sleeping, otherwise the thread is queued
    // (FIFO/priority order) and parked until mutex_unlock hands ownership
    // to it directly. Wake order is owned entirely by this queue.
    // Don't sleep if only_try is set
    if (only_try) {
        if (weight == SyncWeight::Light)
            return RET_ERROR(SCE_KERNEL_ERROR_LW_MUTEX_FAILED_TO_OWN);

        return RET_ERROR(SCE_KERNEL_ERROR_MUTEX_FAILED_TO_OWN);
    }

    // Sleep thread!
    std::unique_lock<std::mutex> thread_lock(thread->mutex);
    thread->update_status(ThreadStatus::wait, ThreadStatus::run);

    WaitingThreadData data;
    data.thread = thread;
    data.lock_count = lock_count;
    data.relock_cond = relock_cond;
    data.priority = thread->priority;
    SceInt32 wake_error = SCE_KERNEL_OK;
    data.wake_error = &wake_error;

    const auto data_it = mutex->waiting_threads->push(data);
    thread_lock.unlock();

    auto wait_result = KernelExecutionHost::WaitResult::ready;
    int res = kernel.execution_host
        ? handle_cooperative_wait(kernel, thread, thread_lock, mutex_lock, mutex->waiting_threads, timeout, &wait_result)
        : handle_timeout(kernel, thread, thread_lock, mutex_lock, mutex->waiting_threads, data_it, export_name, timeout);
    if (res == SCE_KERNEL_OK)
        res = wake_error;
    // Unlock may hand ownership to this waiter after it was deleted but
    // before it resumed; a dying thread must not keep the mutex.
    if (kernel.execution_host && wait_result == KernelExecutionHost::WaitResult::cancelled) {
        if (mutex->owner_id == thread_id)
            mutex_release_locked(kernel, *mutex, lock_count);
        res = SCE_KERNEL_ERROR_WAIT_CANCEL;
    }

    // A deleted mutex no longer owns its workarea.
    if (weight == SyncWeight::Light && !mutex->deleted) {
        auto *work = mutex->workarea.get(mem);
        work->lockCount = mutex->lock_count;
        if (mutex->owner_id == thread_id)
            work->owner = thread_id;
        else if (kernel.execution_host) // the release above may have handed it on
            work->owner = mutex->owner ? static_cast<uint32_t>(mutex->owner->id) : static_cast<uint32_t>(-1);
    }

    return res;
}

int mutex_lock(KernelState &kernel, MemState &mem, const char *export_name, SceUID thread_id, SceUID mutexid, int lock_count, unsigned int *timeout, SyncWeight weight) {
    assert(mutexid >= 0);

    MutexPtr mutex;
    ThreadStatePtr thread;
    if (auto error = find_mutex(mutex, kernel, export_name, mutexid, weight, &thread, thread_id))
        return error;

    return mutex_lock_impl(kernel, mem, export_name, thread_id, thread, lock_count, mutex, weight, timeout, false);
}

int mutex_try_lock(KernelState &kernel, MemState &mem, const char *export_name, SceUID thread_id, SceUID mutexid, int lock_count, SyncWeight weight) {
    assert(mutexid >= 0);

    MutexPtr mutex;
    ThreadStatePtr thread;
    if (auto error = find_mutex(mutex, kernel, export_name, mutexid, weight, &thread, thread_id))
        return error;

    return mutex_lock_impl(kernel, mem, export_name, thread_id, thread, lock_count, mutex, weight, nullptr, true);
}

// The caller holds mutex.mutex and an InlineMutexAccessGuard, and has checked
// that the count does not underflow.
inline static void mutex_release_locked(KernelState &kernel, Mutex &mutex, int unlock_count) {
    mutex.lock_count -= unlock_count;

    if (mutex.lock_count == 0) {
        set_mutex_owner(mutex, nullptr);

        while (!mutex.waiting_threads->empty()) {
            const auto waiting_thread_data = *mutex.waiting_threads->begin();
            const auto waiting_thread = waiting_thread_data.thread;
            const auto waiting_lock_count = waiting_thread_data.lock_count;

            const std::lock_guard<std::mutex> waiting_thread_lock(waiting_thread->mutex);
            if (skip_cancelled_waiter(waiting_thread_data)) {
                mutex.waiting_threads->pop();
                continue;
            }
            if (!kernel.execution_host)
                waiting_thread->update_status(ThreadStatus::run, ThreadStatus::wait);
            mutex.waiting_threads->pop();
            mutex.lock_count += waiting_lock_count;
            set_mutex_owner(mutex, waiting_thread);
            if (kernel.execution_host)
                waiting_thread->update_status(ThreadStatus::run, ThreadStatus::wait);
            break;
        }
    }
}

// Error order of SceKernelThreadMgr 3.74 ksceKernelUnlockMutex (0x8100e5dc)
// and SceLibKernel sceKernelUnlockLwMutex (0x81000436): count, owner, underflow.
inline static int mutex_unlock_impl(KernelState &kernel, const char *export_name, const ThreadStatePtr &current_thread, int unlock_count, MutexPtr &mutex, SyncWeight weight) {
    const std::lock_guard<std::mutex> mutex_lock(mutex->mutex);
    if (mutex->deleted)
        return unknown_mutex_id(export_name, weight);
    const InlineMutexAccessGuard inline_access(kernel, *mutex);

    const bool light = weight == SyncWeight::Light;
    if (mutex_count_is_illegal(*mutex, unlock_count))
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_COUNT);
    if (!current_thread || current_thread->id != mutex->owner_id)
        return RET_ERROR(light ? SCE_KERNEL_ERROR_LW_MUTEX_NOT_OWNED : SCE_KERNEL_ERROR_MUTEX_NOT_OWNED);
    if (unlock_count > mutex->lock_count)
        return RET_ERROR(light ? SCE_KERNEL_ERROR_LW_MUTEX_UNLOCK_UDF : SCE_KERNEL_ERROR_MUTEX_UNLOCK_UDF);

    mutex_release_locked(kernel, *mutex, unlock_count);
    return SCE_KERNEL_OK;
}

int mutex_unlock(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID mutexid, int unlock_count, SyncWeight weight) {
    assert(mutexid >= 0);

    MutexPtr mutex;
    ThreadStatePtr thread;
    if (auto error = find_mutex(mutex, kernel, export_name, mutexid, weight, &thread, thread_id))
        return error;

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} lock_count: {} waiting_threads: {}",
            export_name, mutexid, thread_id, mutex->name, mutex->attr, mutex->lock_count, unlock_count,
            mutex->waiting_threads->size());
    }

    const int result = mutex_unlock_impl(kernel, export_name, thread, unlock_count, mutex, weight);
    if (result == SCE_KERNEL_OK && kernel.execution_host && weight == SyncWeight::Light) {
        // The unlock API has no MemState argument. The calling CPU belongs to
        // this runtime's memory. No swap occurs during unlock or notification.
        const std::lock_guard<std::mutex> lock(mutex->mutex);
        auto *work = mutex->workarea.get(*thread->cpu->mem);
        work->lockCount = mutex->lock_count;
        work->owner = mutex->owner ? static_cast<uint32_t>(mutex->owner->id) : static_cast<uint32_t>(-1);
    }
    return result;
}

int mutex_close(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID mutexid, SyncWeight weight, HandleClose how) {
    MutexPtr mutex;
    bool last = false;
    const SceInt32 unknown_id = weight == SyncWeight::Light ? SCE_KERNEL_ERROR_UNKNOWN_LW_MUTEX_ID : SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID;
    if (auto error = close_handle(kernel, export_name, get_mutexes(kernel, weight), mutexid, how, unknown_id, mutex, last))
        return error;
    if (!last)
        return SCE_KERNEL_OK;

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} lock_count: {} waiting_threads: {}",
            export_name, mutexid, thread_id, mutex->name, mutex->attr, mutex->lock_count,
            mutex->waiting_threads->size());
    }

    // SceKernelThreadMgr 3.74 (_sceKernelDeleteLwMutex 0x810227b4, Mutex
    // destructor 0x8100db84): the waiters of every associated condition wake
    // with WAIT_DELETE_(LW_)MUTEX and the condition is dissociated; then the
    // mutex's own waiters wake with WAIT_DELETE. Deletion succeeds.
    {
        // Closed first: condvar_create cannot associate a new condition now.
        const std::lock_guard<std::mutex> mutex_lock(mutex->mutex);
        const MtLwMutexHleGuard mt_access(*mutex);
        mutex->deleted = true;
        // The owner no longer holds the ceiling; an ownership change still
        // under way (a waiter the mutex was handed to) must not drop it again.
        if (mutex->ceiling_priority && mutex->owner)
            mutex->owner->remove_ceiling(mutex->ceiling_priority);
        mutex->ceiling_priority = 0;
    }
    std::vector<CondvarPtr> condvars;
    {
        const std::lock_guard<std::mutex> kernel_guard(kernel.mutex);
        for (const auto &[_, condvar] : get_condvars(kernel, weight))
            condvars.push_back(condvar);
    }
    const SceInt32 cond_error = weight == SyncWeight::Light ? SCE_KERNEL_ERROR_WAIT_DELETE_LW_MUTEX : SCE_KERNEL_ERROR_WAIT_DELETE_MUTEX;
    for (const auto &condvar : condvars) {
        const std::lock_guard<std::mutex> condvar_lock(condvar->mutex);
        if (condvar->associated_mutex != mutex)
            continue;
        wake_waiters_with_error(*condvar->waiting_threads, cond_error);
        condvar->associated_mutex.reset();
    }
    vita3k::wasmjit::MtLwMutexSlot *slot;
    {
        const std::lock_guard<std::mutex> mutex_lock(mutex->mutex);
        wake_waiters_with_error(*mutex->waiting_threads, SCE_KERNEL_ERROR_WAIT_DELETE);
        slot = std::exchange(mutex->mt_fast_slot, nullptr);
    }
    if (weight == SyncWeight::Light) {
        const std::lock_guard<std::mutex> kernel_guard(kernel.mutex);
        if (slot)
            slot->uid.store(0, std::memory_order_release);
        clear_inline_mutex(kernel, *mutex);
    }
    return SCE_KERNEL_OK;
}

int mutex_cancel(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID mutexid, int new_count, SceUInt32 *num_wait_threads) {
    // Only a thread can become the new owner.
    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    if (!thread && new_count != 0)
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_CONTEXT);

    MutexPtr mutex;
    if (auto error = find_mutex(mutex, kernel, export_name, mutexid, SyncWeight::Heavy))
        return error;

    const std::lock_guard<std::mutex> mutex_lock(mutex->mutex);
    if (mutex->deleted)
        return unknown_mutex_id(export_name, SyncWeight::Heavy);
    const InlineMutexAccessGuard inline_access(kernel, *mutex);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} lock_count: {} new_count: {} waiting_threads: {}",
            export_name, mutexid, thread_id, mutex->name, mutex->attr, mutex->lock_count, new_count,
            mutex->waiting_threads->size());
    }

    // A negative count restores the initial one.
    if (new_count < 0)
        new_count = mutex->init_count;
    if (new_count > 1 && !(mutex->attr & SCE_KERNEL_MUTEX_ATTR_RECURSIVE))
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_COUNT);

    // The owner loses the mutex without handing it on; every waiter fails and
    // the caller owns it with the new count, if any.
    set_mutex_owner(*mutex, nullptr);
    mutex->lock_count = 0;
    const SceUInt32 woken = wake_waiters_with_error(*mutex->waiting_threads, SCE_KERNEL_ERROR_WAIT_CANCEL);
    if (new_count > 0) {
        set_mutex_owner(*mutex, thread);
        mutex->lock_count = new_count;
    }
    if (num_wait_threads)
        *num_wait_threads = woken;
    return SCE_KERNEL_OK;
}

MutexPtr mutex_get(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID mutexid, SyncWeight weight) {
    assert(mutexid >= 0);

    MutexPtr mutex;
    if (auto error = find_mutex(mutex, kernel, export_name, mutexid, weight))
        return nullptr;

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} lock_count: {} waiting_threads: {}",
            export_name, mutexid, thread_id, mutex->name, mutex->attr, mutex->lock_count,
            mutex->waiting_threads->size());
    }
    return mutex;
}

// **************
// * RWLock *
// **************

SceUID rwlock_create(KernelState &kernel, MemState &mem, const char *export_name, const char *name, SceUID thread_id, SceUInt32 attr) {
    if ((strlen(name) > 31) && ((attr & 0x80) == 0x80)) {
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);
    }

    const RWLockPtr rwlock = std::make_shared<RWLock>();
    const SceUID uid = kernel.get_next_uid();
    rwlock->uid = uid;
    strncpy(rwlock->name, name, KERNELOBJECT_MAX_NAME_LENGTH);
    rwlock->attr = attr;

    if (rwlock->attr & SCE_KERNEL_ATTR_TH_PRIO) {
        rwlock->waiting_threads = std::make_unique<PriorityThreadDataQueue<WaitingThreadData>>();
    } else {
        rwlock->waiting_threads = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();
    }

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    kernel.rwlocks.emplace(uid, rwlock);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {}",
            export_name, uid, thread_id, name, attr);
    }

    return uid;
}

SceInt32 rwlock_lock(KernelState &kernel, MemState &mem, const char *export_name, SceUID thread_id, SceUID lock_id, uint32_t *timeout, bool is_write) {
    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    const RWLockPtr rwlock = lock_and_find(lock_id, kernel.rwlocks, kernel.mutex);

    if (!rwlock)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} timeout: {} waiting_threads: {}",
            export_name, lock_id, thread_id, rwlock->name, rwlock->attr, timeout ? *timeout : 0,
            rwlock->waiting_threads->size());
    }

    std::unique_lock<std::mutex> rwlock_lock(rwlock->mutex);
    if (rwlock->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);

    // if it is a read lock, it is always recursive
    bool is_recursive = !is_write || (rwlock->attr & SCE_KERNEL_MUTEX_ATTR_RECURSIVE);

    // cases where we don't need to wait :
    if (rwlock->state == RWLockState::Unlocked // the lock is unlocked
        || (!is_write && rwlock->state == RWLockState::ReadLocked) // we want a read lock when the lock is readlocked
        || (is_recursive && rwlock->owners.contains(thread))) { // the thread asking has already locked this lock

        auto it = rwlock->owners.find(thread);
        if (it != rwlock->owners.end()) {
            // increase the count
            it->second++;
        } else {
            rwlock->owners.emplace(thread, 1);
        }

        rwlock->state = is_write ? RWLockState::WriteLocked : RWLockState::ReadLocked;

        return SCE_KERNEL_OK;
    } else if (!is_recursive && rwlock->owners.contains(thread)) {
        return RET_ERROR(SCE_KERNEL_ERROR_RW_LOCK_RECURSIVE);
    } else {
        // we need to wait

        std::unique_lock<std::mutex> thread_lock(thread->mutex);
        thread->update_status(ThreadStatus::wait, ThreadStatus::run);

        WaitingThreadData data;
        data.thread = thread;
        data.is_write = is_write;
        data.priority = thread->priority;
        SceInt32 wake_error = SCE_KERNEL_OK;
        data.wake_error = &wake_error;

        const auto data_it = rwlock->waiting_threads->push(data);
        thread_lock.unlock();

        const int res = handle_timeout(kernel, thread, thread_lock, rwlock_lock, rwlock->waiting_threads, data_it, export_name, timeout);
        return res == SCE_KERNEL_OK ? wake_error : res;
    }
}

SceInt32 rwlock_unlock(KernelState &kernel, MemState &mem, const char *export_name, SceUID thread_id, SceUID lock_id, bool is_write) {
    const ThreadStatePtr current_thread = kernel.get_thread(thread_id);
    const RWLockPtr rwlock = lock_and_find(lock_id, kernel.rwlocks, kernel.mutex);

    if (!rwlock)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} waiting_threads: {}",
            export_name, lock_id, thread_id, rwlock->name, rwlock->attr,
            rwlock->waiting_threads->size());
    }

    const std::lock_guard<std::mutex> rwlock_lock(rwlock->mutex);
    if (rwlock->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);

    auto it = rwlock->owners.find(current_thread);
    if (it == rwlock->owners.end()) {
        return RET_ERROR(SCE_KERNEL_ERROR_RW_LOCK_FAILED_TO_UNLOCK);
    }

    // decrease the lock count
    it->second--;
    if (it->second == 0)
        rwlock->owners.erase(current_thread);

    // if it is still locked
    if (!rwlock->owners.empty())
        return SCE_KERNEL_OK;

    rwlock->state = RWLockState::Unlocked;

    if (!rwlock->waiting_threads->empty()) {
        for (auto it = rwlock->waiting_threads->begin(); it != rwlock->waiting_threads->end();) {
            const auto waiting_thread_data = *it;
            const auto waiting_thread = waiting_thread_data.thread;
            const auto waiting_is_write = waiting_thread_data.is_write;

            if (rwlock->state == RWLockState::ReadLocked && waiting_is_write) {
                // only awaken read threads
                ++it;
                continue;
            }

            const std::lock_guard<std::mutex> waiting_thread_lock(waiting_thread->mutex);
            rwlock->waiting_threads->erase(it++);
            if (skip_cancelled_waiter(waiting_thread_data))
                continue;
            waiting_thread->update_status(ThreadStatus::run, ThreadStatus::wait);
            rwlock->owners.emplace(waiting_thread, 1);

            if (waiting_is_write) {
                rwlock->state = RWLockState::WriteLocked;
                break;
            }
            rwlock->state = RWLockState::ReadLocked;
        }
    }

    return SCE_KERNEL_OK;
}

SceUID rwlock_open(KernelState &kernel, const char *export_name, const char *pName) {
    return open_handle(kernel, export_name, kernel.rwlocks, pName, NameLookup::Any);
}

SceInt32 rwlock_close(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID lock_id, HandleClose how) {
    RWLockPtr rwlock;
    bool last = false;
    if (auto error = close_handle(kernel, export_name, kernel.rwlocks, lock_id, how, SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID, rwlock, last))
        return error;
    if (!last)
        return SCE_KERNEL_OK;

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} waiting_threads: {}",
            export_name, lock_id, thread_id, rwlock->name, rwlock->attr,
            rwlock->waiting_threads->size());
    }

    const std::lock_guard<std::mutex> rwlock_lock(rwlock->mutex);
    rwlock->deleted = true;
    wake_waiters_with_error(*rwlock->waiting_threads, SCE_KERNEL_ERROR_WAIT_DELETE);
    return SCE_KERNEL_OK;
}

// **************
// * Semaphore *
// **************

SceUID semaphore_create(KernelState &kernel, const char *export_name, const char *name, SceUID thread_id, SceUInt attr, int init_val, int max_val) {
    if ((strlen(name) > 31) && ((attr & 0x80) == 0x80)) {
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);
    }

    const SemaphorePtr semaphore = std::make_shared<Semaphore>();
    const SceUID uid = kernel.get_next_uid();
    semaphore->uid = uid;
    semaphore->init_val = init_val;
    semaphore->val = init_val;
    semaphore->max = max_val;
    semaphore->attr = attr;
    strncpy(semaphore->name, name, KERNELOBJECT_MAX_NAME_LENGTH);

    if (semaphore->attr & SCE_KERNEL_ATTR_TH_PRIO) {
        semaphore->waiting_threads = std::make_unique<PriorityThreadDataQueue<WaitingThreadData>>();
    } else {
        semaphore->waiting_threads = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} init_val: {} max_val: {}",
            export_name, uid, thread_id, name, attr, init_val, max_val);
    }

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    kernel.semaphores.emplace(uid, semaphore);

    return uid;
}

SceUID semaphore_open(KernelState &kernel, const char *export_name, const char *pName) {
    return open_handle(kernel, export_name, kernel.semaphores, pName, NameLookup::Any);
}

SceInt32 semaphore_wait(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID semaId, SceInt32 needCount, SceUInt32 *pTimeout) {
    assert(semaId >= 0);

    // TODO Don't lock twice.
    const SemaphorePtr semaphore = lock_and_find(semaId, kernel.semaphores, kernel.mutex);
    if (!semaphore) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} val: {} timeout: {} waiting_threads: {}",
            export_name, semaphore->uid, thread_id, semaphore->name, semaphore->attr, semaphore->val,
            pTimeout ? *pTimeout : 0, semaphore->waiting_threads->size());
    }

    const ThreadStatePtr thread = kernel.get_thread(thread_id);

    std::unique_lock<std::mutex> semaphore_lock(semaphore->mutex);
    if (semaphore->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);

    if (semaphore->val < needCount) {
        std::unique_lock<std::mutex> thread_lock(thread->mutex);
        thread->update_status(ThreadStatus::wait, ThreadStatus::run);

        WaitingThreadData data;
        data.thread = thread;
        data.priority = thread->priority;
        data.signal = needCount;

        SceInt32 wake_error = SCE_KERNEL_OK;
        data.wake_error = &wake_error;

        const auto data_it = semaphore->waiting_threads->push(data);
        thread_lock.unlock();

        int res;
        if (kernel.execution_host) {
            res = handle_cooperative_wait(kernel, thread, thread_lock, semaphore_lock, semaphore->waiting_threads, pTimeout);
        } else {
            res = handle_timeout(kernel, thread, thread_lock, semaphore_lock, semaphore->waiting_threads, data_it, export_name, pTimeout);
        }
        if (res == SCE_KERNEL_OK)
            res = wake_error;
        return res;
    } else {
        semaphore->val -= needCount;
    }

    return SCE_KERNEL_OK;
}

int semaphore_signal(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID semaid, int signal) {
    assert(semaid >= 0);

    // TODO Don't lock twice.
    const SemaphorePtr semaphore = lock_and_find(semaid, kernel.semaphores, kernel.mutex);
    if (!semaphore) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} val: {} signal: {} waiting_threads: {}",
            export_name, semaphore->uid, thread_id, semaphore->name, semaphore->attr, semaphore->val, signal,
            semaphore->waiting_threads->size());
    }

    const std::lock_guard<std::mutex> semaphore_lock(semaphore->mutex);
    if (semaphore->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);

    if (semaphore->val + signal > semaphore->max) {
        return RET_ERROR(SCE_KERNEL_ERROR_SEMA_OVF);
    }
    semaphore->val += signal;

    while (!semaphore->waiting_threads->empty()) {
        const auto waiting_thread_data = *semaphore->waiting_threads->begin();
        const auto waiting_thread = waiting_thread_data.thread;
        const auto waiting_signal_count = waiting_thread_data.signal;

        const std::lock_guard<std::mutex> waiting_thread_lock(waiting_thread->mutex);
        if (skip_cancelled_waiter(waiting_thread_data)) {
            semaphore->waiting_threads->pop();
            continue;
        }
        if (semaphore->val < waiting_signal_count)
            break;

        waiting_thread->update_status(ThreadStatus::run, ThreadStatus::wait);

        semaphore->waiting_threads->pop();
        semaphore->val -= waiting_signal_count;
    }

    return SCE_KERNEL_OK;
}

int semaphore_close(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID semaid, HandleClose how) {
    SemaphorePtr semaphore;
    bool last = false;
    if (auto error = close_handle(kernel, export_name, kernel.semaphores, semaid, how, SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID, semaphore, last))
        return error;
    if (!last)
        return SCE_KERNEL_OK;

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} val: {} waiting_threads: {}",
            export_name, semaphore->uid, thread_id, semaphore->name, semaphore->attr, semaphore->val,
            semaphore->waiting_threads->size());
    }

    const std::lock_guard<std::mutex> semaphore_lock(semaphore->mutex);
    semaphore->deleted = true;
    wake_waiters_with_error(*semaphore->waiting_threads, SCE_KERNEL_ERROR_WAIT_DELETE);
    return SCE_KERNEL_OK;
}

int semaphore_cancel(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID semaid, SceInt32 setCount, SceUInt32 *pNumWaitThreads) {
    assert(semaid >= 0);

    // TODO: Don't lock twice
    const SemaphorePtr semaphore = lock_and_find(semaid, kernel.semaphores, kernel.mutex);
    if (!semaphore) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} val: {} waiting_threads: {}",
            export_name, semaphore->uid, thread_id, semaphore->name, semaphore->attr, semaphore->val,
            semaphore->waiting_threads->size());
    }

    const std::lock_guard<std::mutex> semaphore_lock(semaphore->mutex);
    if (semaphore->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
    // SceKernelThreadMgr 3.74 CancelSema (0x81012768) rejects a count above
    // the maximum before waking anyone; a negative count restores the initial one.
    if (setCount > semaphore->max)
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_COUNT);
    const SceUInt32 nb_threads = wake_waiters_with_error(*semaphore->waiting_threads, SCE_KERNEL_ERROR_WAIT_CANCEL);

    if (setCount < 0) {
        semaphore->val = semaphore->init_val;
    } else {
        semaphore->val = setCount;
    }
    if (pNumWaitThreads)
        *pNumWaitThreads = nb_threads;
    return SCE_KERNEL_OK;
}

// **********************
// * Condition Variable *
// **********************

SceUID condvar_create(SceUID *uid_out, KernelState &kernel, const char *export_name, const char *name, SceUID thread_id, SceUInt attr, SceUID assoc_mutexid, Ptr<SceKernelLwCondWork> workarea, SyncWeight weight) {
    if ((strlen(name) > 31) && ((attr & 0x80) == 0x80)) {
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);
    }
    MutexPtr assoc_mutex;
    if (auto error = find_mutex(assoc_mutex, kernel, export_name, assoc_mutexid, weight))
        return error;

    const SceUID uid = kernel.get_next_uid();

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} assoc_mutexid: {}",
            export_name, uid, thread_id, name, attr, assoc_mutexid);
    }

    const CondvarPtr condvar = std::make_shared<Condvar>();
    condvar->uid = uid;
    condvar->attr = attr;
    condvar->workarea = workarea;
    condvar->lwmutex_workarea = assoc_mutex->workarea;
    condvar->associated_mutex = std::move(assoc_mutex);
    strncpy(condvar->name, name, KERNELOBJECT_MAX_NAME_LENGTH);

    if (condvar->attr & SCE_KERNEL_ATTR_TH_PRIO) {
        condvar->waiting_threads = std::make_unique<PriorityThreadDataQueue<WaitingThreadData>>();
    } else {
        condvar->waiting_threads = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();
    }

    // Publish under the mutex lock so a concurrent mutex_close either sees
    // this condition or makes the association fail.
    const std::lock_guard<std::mutex> mutex_lock(condvar->associated_mutex->mutex);
    if (condvar->associated_mutex->deleted)
        return unknown_mutex_id(export_name, weight);
    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    auto &condvars = get_condvars(kernel, weight);
    condvars.emplace(uid, condvar);

    if (uid_out)
        *uid_out = uid;
    return SCE_KERNEL_OK;
}

static SceUID associated_mutex_uid(const Condvar &condvar) {
    return condvar.associated_mutex ? condvar.associated_mutex->uid : -1;
}

// Follows SceKernelThreadMgr 3.74 (LwCond wait core 0x81023f60, Cond wait
// core 0x8101fab4): release one count of the mutex, wait, then re-acquire it
// without a timeout both when signalled and when the wait timed out (the
// timeout result is returned after re-acquiring). Deleting the condition or
// its mutex wakes waiters with WAIT_DELETE_(LW_)COND / WAIT_DELETE_(LW_)MUTEX
// and they return without re-acquiring; so does a waiter whose condition was
// deleted after it was woken.
int condvar_wait(KernelState &kernel, MemState &mem, const char *export_name, SceUID thread_id, SceUID condid, SceUInt *timeout, SyncWeight weight) {
    assert(condid >= 0);

    CondvarPtr condvar;
    CondvarPtrs *condvars;
    if (auto error = find_condvar(condvar, &condvars, kernel, export_name, condid, weight))
        return error;

    const bool light = weight == SyncWeight::Light;
    const ThreadStatePtr thread = kernel.get_thread(thread_id);

    std::unique_lock<std::mutex> condition_variable_lock(condvar->mutex);
    if (condvar->deleted)
        return unknown_cond_id(export_name, weight);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} name: \"{}\" attr: {} assoc_mutexid: {} timeout: {} waiting_threads: {}",
            export_name, condvar->uid, condvar->name, condvar->attr, associated_mutex_uid(*condvar),
            timeout ? *timeout : 0, condvar->waiting_threads->size());
    }

    // The deleted mutex's handle no longer resolves.
    MutexPtr mutex = condvar->associated_mutex;
    if (!mutex)
        return unknown_mutex_id(export_name, weight);
    // Keep the slot slow across the gap between unlock and relock, even
    // while the condition queue (rather than the mutex queue) owns the wait.
    struct CondMutexAccess {
        Mutex &mutex;
        std::optional<MtLwMutexHleGuard> guard;
        ~CondMutexAccess() {
            if (guard) {
                const std::lock_guard lock(mutex.mutex);
                guard.reset();
            }
        }
    } access{*mutex, {}};
    if (light && kernel.mt_lwmutex_table) {
        const std::lock_guard lock(mutex->mutex);
        access.guard.emplace(*mutex);
    }
    if (auto error = mutex_unlock_impl(kernel, export_name, thread, 1, mutex, weight))
        return error;
    if (kernel.execution_host && light) {
        // The inline fast paths compare this mirror with the kernel object;
        // publish the release as the public unlock does.
        const std::lock_guard<std::mutex> mutex_lock(mutex->mutex);
        auto *work = mutex->workarea.get(mem);
        work->lockCount = mutex->lock_count;
        work->owner = mutex->owner ? static_cast<uint32_t>(mutex->owner->id) : static_cast<uint32_t>(-1);
    }

    std::unique_lock<std::mutex> thread_lock(thread->mutex);
    thread->update_status(ThreadStatus::wait, ThreadStatus::run);

    WaitingThreadData data;
    data.thread = thread;
    data.priority = thread->priority;
    SceInt32 wake_error = SCE_KERNEL_OK;
    data.wake_error = &wake_error;

    const auto data_it = condvar->waiting_threads->push(data);
    thread_lock.unlock();

    int res;
    if (kernel.execution_host) {
        auto result = KernelExecutionHost::WaitResult::ready;
        res = handle_cooperative_wait(kernel, thread, thread_lock, condition_variable_lock, condvar->waiting_threads, timeout, &result);
        // A deleted thread never takes the mutex with it.
        if (result == KernelExecutionHost::WaitResult::cancelled)
            return SCE_KERNEL_ERROR_WAIT_CANCEL;
    } else {
        res = handle_timeout(kernel, thread, thread_lock, condition_variable_lock, condvar->waiting_threads, data_it, export_name, timeout);
    }
    if (res == SCE_KERNEL_OK && wake_error != SCE_KERNEL_OK)
        return wake_error;
    if (res != SCE_KERNEL_OK && res != SCE_KERNEL_ERROR_WAIT_TIMEOUT)
        return res;
    if (condvar->deleted)
        return res;
    condition_variable_lock.unlock();

    const int relock = mutex_lock_impl(kernel, mem, export_name, thread_id, thread, 1, mutex, weight, nullptr, false, condvar->uid);
    if (relock == SCE_KERNEL_ERROR_WAIT_DELETE)
        return light ? SCE_KERNEL_ERROR_WAIT_DELETE_LW_MUTEX : SCE_KERNEL_ERROR_WAIT_DELETE_MUTEX;
    return relock < 0 ? relock : res;
}

static bool wake_condvar_waiter(ThreadDataQueue<WaitingThreadData> &waiting_threads, ThreadDataQueueInterator<WaitingThreadData> it) {
    const auto data = *it;
    const std::lock_guard<std::mutex> waiting_thread_lock(data.thread->mutex);
    waiting_threads.erase(it);
    if (skip_cancelled_waiter(data))
        return false;
    data.thread->update_status(ThreadStatus::run, ThreadStatus::wait);
    return true;
}

// SceKernelThreadMgr 3.74 SignalCondTo/SignalLwCondTo (0x810244b8) report
// -1 instead of an error for a target that is not waiting when the process
// was built with an SDK older than 0x02000000.
static bool legacy_signal_to(const KernelState &kernel) {
    return kernel.process_sdk_version < 0x02000000;
}

// SceKernelThreadMgr 3.74: Signal (0x810242a0) wakes the first waiter in
// queue order, SignalAll (0x810243a8) every waiter; both succeed with no
// waiters. SignalTo (0x8102dee4/0x810244b8) wakes exactly the target.
int condvar_signal(KernelState &kernel, MemState &mem, const char *export_name, SceUID thread_id, SceUID condid, Condvar::SignalTarget signal_target, SyncWeight weight) {
    assert(condid >= 0);

    const auto target_type = signal_target.type;
    if (target_type == Condvar::SignalTarget::Type::Specific && signal_target.thread_id == 0)
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_THREAD_ID);

    CondvarPtr condvar;
    CondvarPtrs *condvars;
    if (auto error = find_condvar(condvar, &condvars, kernel, export_name, condid, weight))
        return error;

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} name: \"{}\" attr: {} assoc_mutexid: {} waiting_threads: {}",
            export_name, condvar->uid, condvar->name, condvar->attr, associated_mutex_uid(*condvar),
            condvar->waiting_threads->size());
    }

    ThreadStatePtr target;
    if (target_type == Condvar::SignalTarget::Type::Specific) {
        target = lock_and_find(signal_target.thread_id, kernel.threads, kernel.mutex);
        if (!target)
            return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);
        if (signal_target.thread_id == thread_id)
            return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_THREAD_ID);
    }

    const std::lock_guard<std::mutex> condvar_lock(condvar->mutex);
    if (condvar->deleted)
        return unknown_cond_id(export_name, weight);
    auto &waiting_threads = *condvar->waiting_threads;

    if (target_type == Condvar::SignalTarget::Type::Specific) {
        const auto it = waiting_threads.find(target);
        if (it == waiting_threads.end() || !wake_condvar_waiter(waiting_threads, it))
            return legacy_signal_to(kernel) ? -1 : RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_THREAD_ID);
        return SCE_KERNEL_OK;
    }

    // Signal-one skips waiters that cannot be woken; the next one gets it.
    while (!waiting_threads.empty()) {
        if (wake_condvar_waiter(waiting_threads, waiting_threads.begin())
            && target_type == Condvar::SignalTarget::Type::Any)
            break;
    }

    return SCE_KERNEL_OK;
}

// SceKernelThreadMgr 3.74 (_sceKernelDeleteLwCond 0x8102dda4 closes the
// handle; the LwCond destructor 0x81023880 and Cond destructor 0x8101f8b0
// run): waiters re-acquiring the mutex for this condition and the condition's
// own waiters wake with WAIT_DELETE_(LW_)COND without the mutex. The deletion
// succeeds.
SceUID condvar_open(KernelState &kernel, const char *export_name, const char *pName) {
    return open_handle(kernel, export_name, kernel.condvars, pName, NameLookup::Any);
}

int condvar_delete(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID condid, SyncWeight weight) {
    // Any handle closes, so the SDK version is not needed.
    CondvarPtr condvar;
    bool last = false;
    {
        const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
        CondvarPtrs &condvars = get_condvars(kernel, weight);
        const auto it = condvars.find(condid);
        if (it == condvars.end())
            return unknown_cond_id(export_name, weight);
        condvar = it->second;
        condvars.erase(it);
        last = --condvar->handles == 0;
    }
    if (!last)
        return SCE_KERNEL_OK;

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} assoc_mutexid: {} waiting_threads: {}",
            export_name, condvar->uid, thread_id, condvar->name, condvar->attr, associated_mutex_uid(*condvar),
            condvar->waiting_threads->size());
    }

    const SceInt32 error = weight == SyncWeight::Light ? SCE_KERNEL_ERROR_WAIT_DELETE_LW_COND : SCE_KERNEL_ERROR_WAIT_DELETE_COND;
    {
        const std::lock_guard<std::mutex> condvar_lock(condvar->mutex);
        condvar->deleted = true;
        if (const MutexPtr &mutex = condvar->associated_mutex) {
            const std::lock_guard<std::mutex> mutex_lock(mutex->mutex);
            const InlineMutexAccessGuard inline_access(kernel, *mutex);
            std::vector<WaitingThreadData> relocking;
            for (auto it = mutex->waiting_threads->begin(); it != mutex->waiting_threads->end(); ++it) {
                const auto data = *it;
                if (data.relock_cond == condvar->uid)
                    relocking.push_back(data);
            }
            for (const auto &data : relocking) {
                const std::lock_guard<std::mutex> thread_lock(data.thread->mutex);
                mutex->waiting_threads->erase(mutex->waiting_threads->find(data.thread));
                if (skip_cancelled_waiter(data))
                    continue;
                *data.wake_error = error;
                data.thread->update_status(ThreadStatus::run);
            }
        }
        wake_waiters_with_error(*condvar->waiting_threads, error);
    }
    return SCE_KERNEL_OK;
}

// **************
// * Event Flag *
// **************

SceUID eventflag_clear(KernelState &kernel, const char *export_name, SceUID evfId, SceUInt32 bitPattern) {
    const EventFlagPtr event = lock_and_find(evfId, kernel.eventflags, kernel.mutex);
    if (!event) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} bitPattern: {:#b}",
            export_name, evfId, bitPattern);
    }

    const std::lock_guard<std::mutex> event_lock(event->mutex);
    if (event->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);

    event->flags &= bitPattern;

    return SCE_KERNEL_OK;
}

SceUID eventflag_create(KernelState &kernel, const char *export_name, SceUID thread_id, const char *pName, SceUInt32 attr, SceUInt32 initPattern) {
    if (((attr & 0x80) == 0x80) && (strlen(pName) > KERNELOBJECT_MAX_NAME_LENGTH)) {
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);
    }

    const SceUID uid = kernel.get_next_uid();

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} bitPattern: {:#b}",
            export_name, uid, thread_id, pName, attr, initPattern);
    }

    const EventFlagPtr event = std::make_shared<EventFlag>();
    event->uid = uid;
    event->flags = initPattern;
    event->init_pattern = initPattern;
    strncpy(event->name, pName, KERNELOBJECT_MAX_NAME_LENGTH);
    event->attr = attr;
    if (event->attr & SCE_KERNEL_ATTR_TH_PRIO) {
        event->waiting_threads = std::make_unique<PriorityThreadDataQueue<WaitingThreadData>>();
    } else {
        event->waiting_threads = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();
    }

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    kernel.eventflags.emplace(uid, event);

    return uid;
}

SceUID eventflag_open(KernelState &kernel, const char *export_name, const char *pName) {
    return open_handle(kernel, export_name, kernel.eventflags, pName, NameLookup::Any);
}

static int eventflag_waitorpoll(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, unsigned int flags, unsigned int wait, unsigned int *outBits, SceUInt *timeout, bool dowait) {
    assert(event_id >= 0);

    // TODO Don't lock twice.
    const EventFlagPtr event = lock_and_find(event_id, kernel.eventflags, kernel.mutex);
    if (!event) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} existing_flags: {:#b} wait_flags: {:#b} timeout: {}"
                  " waiting_threads: {}",
            export_name, event->uid, thread_id, event->name, event->attr, event->flags, flags, timeout ? *timeout : 0,
            event->waiting_threads->size());
    }

    const ThreadStatePtr thread = kernel.get_thread(thread_id);

    std::unique_lock<std::mutex> event_lock(event->mutex);
    if (event->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
    if ((event->attr & 0x1000) == 0 && event->waiting_threads->size() > 0) {
        return RET_ERROR(SCE_KERNEL_ERROR_EVF_MULTI);
    }

    bool condition;
    if (wait & SCE_EVENT_WAITOR) {
        condition = event->flags & flags;
    } else {
        condition = (event->flags & flags) == flags;
    }

    if (outBits) {
        *outBits = event->flags;
    }

    if (condition) {
        if (wait & SCE_EVENT_WAITCLEAR) {
            event->flags = 0;
        }

        if (wait & SCE_EVENT_WAITCLEAR_PAT) {
            event->flags &= ~flags;
        }

        return SCE_KERNEL_OK;
    } else if (dowait) {
        std::unique_lock<std::mutex> thread_lock(thread->mutex);
        thread->update_status(ThreadStatus::wait, ThreadStatus::run);

        WaitingThreadData data;
        data.thread = thread;
        data.wait = wait;
        data.flags = flags;
        data.outBits = outBits;
        data.priority = thread->priority;

        SceInt32 wake_error = SCE_KERNEL_OK;
        data.wake_error = &wake_error;

        const auto data_it = event->waiting_threads->push(data);
        thread_lock.unlock();

        // Browser fiber runtime: park cooperatively instead of blocking the
        // host thread (same contract as semaphore/mutex waits). The
        // set/cancel paths unlink the queue entry and flip status to run,
        // which both resumes the fiber (via update_status -> notify) and
        // reports readiness back through handle_cooperative_wait.
        int err;
        if (kernel.execution_host)
            err = handle_cooperative_wait(kernel, thread, thread_lock, event_lock, event->waiting_threads, timeout);
        else
            err = handle_timeout(kernel, thread, thread_lock, event_lock, event->waiting_threads, data_it, export_name, timeout);
        if (err < 0 && outBits) {
            // set it only if a timeout occurs
            // otherwise set in eventflag_set
            *outBits = event->flags;
        }
        // Cancel stored its pattern in outBits; deletion leaves it as is.
        if (err == SCE_KERNEL_OK)
            err = wake_error;

        return err;
    } else {
        return SCE_KERNEL_ERROR_EVF_COND;
    }
}

SceInt32 eventflag_wait(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID evfId, SceUInt32 bitPattern, SceUInt32 waitMode, SceUInt32 *pResultPat, SceUInt32 *pTimeout) {
    return eventflag_waitorpoll(kernel, export_name, thread_id, evfId, bitPattern, waitMode, pResultPat, pTimeout, true);
}

int eventflag_poll(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, unsigned int flags, unsigned int wait, unsigned int *outBits) {
    return eventflag_waitorpoll(kernel, export_name, thread_id, event_id, flags, wait, outBits, 0, false);
}

SceInt32 eventflag_set(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID evfId, SceUInt32 bitPattern) {
    assert(evfId >= 0);

    // TODO Don't lock twice.
    const EventFlagPtr event = lock_and_find(evfId, kernel.eventflags, kernel.mutex);
    if (!event) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} existing_flags: {:#b} set_flags: {:#b}"
                  " waiting_threads: {}",
            export_name, event->uid, thread_id, event->name, event->attr, event->flags, bitPattern,
            event->waiting_threads->size());
    }

    const std::lock_guard<std::mutex> event_lock(event->mutex);
    if (event->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
    event->flags |= bitPattern;

    for (auto it = event->waiting_threads->begin(); it != event->waiting_threads->end();) {
        const auto waiting_thread_data = *it;
        const auto waiting_thread = waiting_thread_data.thread;
        const auto waiting_flags = waiting_thread_data.flags;

        const std::lock_guard<std::mutex> waiting_thread_lock(waiting_thread->mutex);
        if (skip_cancelled_waiter(waiting_thread_data)) {
            event->waiting_threads->erase(it++);
            continue;
        }

        bool condition;
        if (waiting_thread_data.wait & SCE_EVENT_WAITOR) {
            condition = event->flags & waiting_flags;
        } else {
            condition = (event->flags & waiting_flags) == waiting_flags;
        }

        if (condition) {
            if (waiting_thread_data.outBits) {
                *waiting_thread_data.outBits = event->flags;
            }

            if (waiting_thread_data.wait & SCE_EVENT_WAITCLEAR) {
                event->flags = 0;
            }

            if (waiting_thread_data.wait & SCE_EVENT_WAITCLEAR_PAT) {
                event->flags &= ~waiting_flags;
            }

            waiting_thread->update_status(ThreadStatus::run, ThreadStatus::wait);

            event->waiting_threads->erase(it++);
        } else {
            ++it;
        }
    }

    return 0;
}

SceInt32 eventflag_cancel(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, SceUInt32 pattern, SceUInt32 *num_wait_threads) {
    assert(event_id >= 0);

    const EventFlagPtr event = lock_and_find(event_id, kernel.eventflags, kernel.mutex);
    if (!event) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} existing_flags: {:#b} waiting_threads: {}",
            export_name, event->uid, thread_id, event->name, event->attr, event->flags, event->waiting_threads->size());
    }

    SceUInt32 nb_threads = 0;

    const std::lock_guard<std::mutex> event_lock(event->mutex);
    if (event->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);

    while (!event->waiting_threads->empty()) {
        const auto waiting_thread_data = *event->waiting_threads->begin();
        const auto waiting_thread = waiting_thread_data.thread;

        const std::lock_guard<std::mutex> waiting_thread_lock(waiting_thread->mutex);

        event->waiting_threads->pop();
        if (skip_cancelled_waiter(waiting_thread_data))
            continue;
        *waiting_thread_data.wake_error = SCE_KERNEL_ERROR_WAIT_CANCEL;
        if (waiting_thread_data.outBits)
            *waiting_thread_data.outBits = pattern;

        waiting_thread->update_status(ThreadStatus::run, ThreadStatus::wait);
        nb_threads++;
    }

    event->flags = pattern;

    if (num_wait_threads)
        *num_wait_threads = nb_threads;

    return SCE_KERNEL_OK;
}

int eventflag_close(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, HandleClose how) {
    EventFlagPtr event;
    bool last = false;
    if (auto error = close_handle(kernel, export_name, kernel.eventflags, event_id, how, SCE_KERNEL_ERROR_UNKNOWN_EVF_ID, event, last))
        return error;
    if (!last)
        return SCE_KERNEL_OK;

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} existing_flags: {:#b} waiting_threads: {}",
            export_name, event->uid, thread_id, event->name, event->attr, event->flags, event->waiting_threads->size());
    }

    // The last handle destroys the flag.
    const std::lock_guard<std::mutex> event_lock(event->mutex);
    event->deleted = true;
    wake_waiters_with_error(*event->waiting_threads, SCE_KERNEL_ERROR_WAIT_DELETE);
    return SCE_KERNEL_OK;
}

// *************
// * Msg Pipe  *
// *************

SceUID msgpipe_create(KernelState &kernel, const char *export_name, const char *name, SceUID thread_id, SceUInt attr, SceSize bufSize) {
    if ((strlen(name) > 31) && ((attr & 0x80) == 0x80)) {
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);
    }

    const SceUID uid = kernel.get_next_uid();

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {}",
            export_name, uid, thread_id, name, attr);
    }

    const MsgPipePtr msgpipe = std::make_shared<MsgPipe>(bufSize);

    msgpipe->attr = attr;
    msgpipe->uid = uid;
    strncpy(msgpipe->name, name, KERNELOBJECT_MAX_NAME_LENGTH);

    if (msgpipe->attr & SCE_KERNEL_ATTR_TH_PRIO) {
        msgpipe->receivers = std::make_unique<PriorityThreadDataQueue<WaitingThreadData>>();
    } else {
        msgpipe->receivers = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();
    }

    // TODO do senders respect priority?
    msgpipe->senders = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    kernel.msgpipes.emplace(uid, msgpipe);

    return uid;
}

SceUID msgpipe_open(KernelState &kernel, const char *export_name, const char *pName) {
    return open_handle(kernel, export_name, kernel.msgpipes, pName, NameLookup::Class);
}

static void wake_msgpipe_waiter(ThreadDataQueue<WaitingThreadData> &queue, size_t available) {
    if (queue.empty())
        return;
    for (auto it = queue.begin(); it != queue.end(); ++it) {
        const auto data = *it;
        if (data.mp.request_size > available)
            continue;
        const std::lock_guard thread_lock(data.thread->mutex);
        if (skip_cancelled_waiter(data))
            continue;
        queue.erase(it);
        data.thread->update_status(ThreadStatus::run, ThreadStatus::wait);
        break;
    }
}

static int wait_msgpipe(KernelState &kernel, const char *export_name, const ThreadStatePtr &thread,
    MsgPipe &pipe, std::unique_lock<std::mutex> &pipe_lock, WaitingThreadQueuePtr &queue,
    SceSize required, SceUInt32 *timeout) {
    WaitingThreadData data;
    data.thread = thread;
    data.priority = thread->priority;
    data.mp.request_size = required;
    std::unique_lock thread_lock(thread->mutex);
    thread->update_status(ThreadStatus::wait, ThreadStatus::run);
    const auto it = queue->push(data);
    thread_lock.unlock();

    const int result = handle_timeout(kernel, thread, thread_lock, pipe_lock, queue, it, export_name, timeout);
    if (pipe.deleted)
        return SCE_KERNEL_ERROR_WAIT_DELETE;
    if (thread->is_delete_requested())
        return SCE_KERNEL_ERROR_WAIT_CANCEL;
    return result;
}

SceSize msgpipe_recv(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID msgPipeId, SceUInt32 waitMode, void *pRecvBuf, SceSize recvSize, SceUInt32 *pTimeout) {
    assert(msgPipeId >= 0);

    const bool ASAP = !(waitMode & SCE_KERNEL_MSG_PIPE_MODE_FULL);

    const MsgPipePtr msgpipe = lock_and_find(msgPipeId, kernel.msgpipes, kernel.mutex);
    if (!msgpipe) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" pipe attr: {} wait_mode: {:#b} ({})"
                  " senders: {} receivers: {}",
            export_name, msgpipe->uid, thread_id, msgpipe->name, msgpipe->attr, waitMode, ASAP ? "ASAP" : "FULL",
            msgpipe->senders->size(), msgpipe->receivers->size());
    }

    if (recvSize > msgpipe->data_buffer.Capacity())
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_SIZE);

    const auto copyOut = [&] {
        if (waitMode & SCE_KERNEL_MSG_PIPE_MODE_DONT_REMOVE) {
            return msgpipe->data_buffer.Peek(pRecvBuf, recvSize);
        } else {
            return msgpipe->data_buffer.Remove(pRecvBuf, recvSize);
        }
    };

    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    std::unique_lock msgpipe_lock(msgpipe->mutex);
    if (msgpipe->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);

    const SceSize required = ASAP && recvSize ? 1 : recvSize;
    if (msgpipe->data_buffer.Used() < required) {
        if (waitMode & SCE_KERNEL_MSG_PIPE_MODE_DONT_WAIT)
            return 0;
        if (kernel.execution_host)
            return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_CONTEXT);
        SceUInt32 remaining = pTimeout ? *pTimeout : 0;
        do {
            if (const int error = wait_msgpipe(kernel, export_name, thread, *msgpipe, msgpipe_lock,
                    msgpipe->receivers, required, pTimeout ? &remaining : nullptr))
                return error;
        } while (msgpipe->data_buffer.Used() < required);
    }

    const SceSize copied_size = copyOut();
    wake_msgpipe_waiter(*msgpipe->senders, msgpipe->data_buffer.Free());
    wake_msgpipe_waiter(*msgpipe->receivers, msgpipe->data_buffer.Used());
    return copied_size;
}

// FIXME this should be SendVector!
SceSize msgpipe_send(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID msgPipeId, SceUInt32 waitMode, const void *pSendBuf, SceSize sendSize, SceUInt32 *pTimeout) {
    assert(msgPipeId >= 0);

    const bool ASAP = !(waitMode & SCE_KERNEL_MSG_PIPE_MODE_FULL);

    const MsgPipePtr msgpipe = lock_and_find(msgPipeId, kernel.msgpipes, kernel.mutex);
    if (!msgpipe) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" pipe attr: {} wait_mode: {:#b}"
                  " senders: {} receivers: {}",
            export_name, msgpipe->uid, thread_id, msgpipe->name, msgpipe->attr, waitMode,
            msgpipe->senders->size(), msgpipe->receivers->size());
    }

    if (sendSize > msgpipe->data_buffer.Capacity())
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_SIZE);

    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    std::unique_lock<std::mutex> msgpipe_lock(msgpipe->mutex);
    if (msgpipe->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);

    const SceSize required = ASAP && sendSize ? 1 : sendSize;
    if (msgpipe->data_buffer.Free() < required) {
        if (waitMode & SCE_KERNEL_MSG_PIPE_MODE_DONT_WAIT)
            return 0;
        if (kernel.execution_host)
            return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_CONTEXT);
        SceUInt32 remaining = pTimeout ? *pTimeout : 0;
        do {
            if (const int error = wait_msgpipe(kernel, export_name, thread, *msgpipe, msgpipe_lock,
                    msgpipe->senders, required, pTimeout ? &remaining : nullptr))
                return error;
        } while (msgpipe->data_buffer.Free() < required);
    }

    const SceSize copied_size = msgpipe->data_buffer.Insert(pSendBuf, sendSize);
    wake_msgpipe_waiter(*msgpipe->receivers, msgpipe->data_buffer.Used());
    wake_msgpipe_waiter(*msgpipe->senders, msgpipe->data_buffer.Free());
    return copied_size;
}

SceInt32 msgpipe_close(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID msgpipe_id, HandleClose how) {
    MsgPipePtr msgpipe;
    bool last = false;
    if (auto error = close_handle(kernel, export_name, kernel.msgpipes, msgpipe_id, how, SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID, msgpipe, last))
        return error;
    if (!last)
        return SCE_KERNEL_OK;

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {}",
            export_name, msgpipe->uid, thread_id, msgpipe->name, msgpipe->attr);
    }

    const std::lock_guard pipe_lock(msgpipe->mutex);
    msgpipe->deleted = true;
    wake_waiters_with_error(*msgpipe->senders, SCE_KERNEL_ERROR_WAIT_DELETE);
    wake_waiters_with_error(*msgpipe->receivers, SCE_KERNEL_ERROR_WAIT_DELETE);
    return SCE_KERNEL_OK;
}
