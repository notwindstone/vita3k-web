// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <stdexcept>
struct EmuEnvState;
struct MemState;
namespace browser {
// A texture is rehashed only when a page of its guest bytes was written
// (MemState write epochs) since the submission that last checked it.
struct CachedTexture {
    uint32_t id = 0;
    uint64_t hash = 0;
    uint64_t verified_serial = 0;
    uint32_t checked_epoch = 0; // 0 = never checked
    uint32_t source = 0;
    uint32_t footprint = 0;
    uint32_t palette = 0;
    uint32_t palette_size = 0;
    bool unchanged(const MemState &mem, uint32_t epoch) const;
};
inline constexpr uint32_t gxm_submission_protocol = 2;
void set_gxm_failure_callback(void (*callback)());
void abort_gxm_waits(EmuEnvState &env);
void drain_gxm_scenes(EmuEnvState &env);
// Uniform bytes can be reused once copied, before the GPU ring drains.
void gxm_drain_scene_thread();
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
void close_gxm_session();
#endif
void wait_gxm_notification(EmuEnvState &env, const volatile uint32_t *value, uint32_t target);
void fail_gxm(EmuEnvState &env);
int gxm_initialize(EmuEnvState &env);
// VITA3K_GXM_SURVEY: print the skipped-command histogram (no-op otherwise).
void gxm_survey_report();
// Cumulative host time of scene building, texture decoding and JS submission.
void gxm_timing_report(std::string &out);

template <typename... Args>
void append_report(std::string &out, const char *format, Args... args) {
    const auto offset = out.size();
    const int size = std::snprintf(nullptr, 0, format, args...);
    if (size < 0)
        throw std::runtime_error("report formatting failed");
    out.resize(offset + size);
    std::snprintf(out.data() + offset, size + 1, format, args...);
}
// Presents the GPU render target at `base`; false when none exists there.
bool gxm_present_gpu_target(EmuEnvState &env, uint32_t base);
int gxm_terminate(EmuEnvState &env);
}
