// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace browser {
// Execute a browser operation on the coordinator. Only the calling pthread
// waits; a JS promise may finish the operation on a later event-loop turn.
int coordinator_call(const char *operation, std::array<uint64_t, 8> arguments = {});
int web_gxm_init(uint32_t protocol);
int web_gxm_submit(const uint32_t *words, uint32_t count, const uint8_t *buf, uint32_t buf_size,
    const uint8_t *tex, uint32_t tex_size, uint32_t *wait_us, uint32_t *submit_us);
// One line of per-operation totals since the last call: calls and the time the
// calling threads spent blocked in them (threaded diagnostics).
std::string coordinator_report();
}
