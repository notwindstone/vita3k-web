// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <cstdint>
struct EmuEnvState;
namespace browser {
inline constexpr uint32_t gxm_submission_protocol = 2;
void set_gxm_failure_callback(void (*callback)());
void abort_gxm_waits(EmuEnvState &env);
void drain_gxm_scenes();
void wait_gxm_notification(EmuEnvState &env, const volatile uint32_t *value, uint32_t target);
void fail_gxm(EmuEnvState &env);
int gxm_initialize(EmuEnvState &env);
// VITA3K_GXM_SURVEY: print the skipped-command histogram (no-op otherwise).
void gxm_survey_report();
// Cumulative host time of scene building, texture decoding and JS submission.
void gxm_timing_report();
// Presents the GPU render target at `base`; false when none exists there.
bool gxm_present_gpu_target(EmuEnvState &env, uint32_t base);
int gxm_terminate(EmuEnvState &env);
}
