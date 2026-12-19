// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <shader/usse_translator_entry.h>
#include <shader/usse_types.h>
#include <string_view>

namespace shader::usse {
struct WebGPUBlend {
    uint32_t state = 0;
    Operand source;
    bool complement = false;
    Operand separate_alpha{};

    bool lowered() const { return (state & 3) == 2; }
};

std::string_view decoded_usse_name(uint64_t instruction);
WebGPUBlend analyze_webgpu_blend(const SceGxmProgram &program);

void convert_gxp_usse_to_spirv(spv::Builder &b, const SceGxmProgram &program, const FeatureState &features, const SpirvShaderParameters &parameters, utils::SpirvUtilFunctions &utils,
    spv::Function *begin_hook_func, spv::Function *end_hook_func, const NonDependentTextureQueryCallInfos &queries, uint32_t render_info_id, spv::Function *spv_func_main,
    std::vector<uint32_t> &interfaces, const WebGPUBlend &blend);
} // namespace shader::usse
