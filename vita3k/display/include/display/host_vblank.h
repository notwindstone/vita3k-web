// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <chrono>
#include <cstdint>

#ifdef __EMSCRIPTEN_SHARED_MEMORY__
void wake_vblank_host_waiters();
#endif

class HostVblankClock {
    using Time = std::chrono::steady_clock::time_point;
    static constexpr auto period = std::chrono::nanoseconds(1'000'000'000 / 60);
    static constexpr auto min_gap = std::chrono::milliseconds(8);
    Time epoch;
    int64_t tick = 1;
    Time next;

public:
    explicit HostVblankClock(Time now)
        : epoch(now), next(now + period) {}

    Time deadline() const { return next; }

    bool advance(Time now) {
        if (now < next)
            return false;
        // A late wake delivers one tick without squeezing in a catch-up tick.
        if (now > next + period - min_gap) {
            epoch = now;
            tick = 0;
        }
        ++tick;
        next = epoch + std::chrono::seconds(tick / 60)
            + std::chrono::nanoseconds((tick % 60) * 1'000'000'000LL / 60);
        return true;
    }
};
