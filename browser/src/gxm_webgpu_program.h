// SPDX-License-Identifier: GPL-2.0-or-later
// WebGPU-owned shader program state.
//
// renderer::create(FragmentProgram, ...) receives the guest blend descriptor
// exactly once, at sceGxmShaderPatcherCreateFragmentProgram time. The browser
// consumer needs it again on every draw, and the guest SceGxmBlendInfo pointer
// is not retained, so the descriptor is copied onto a WebGPU-owned
// FragmentProgram subclass in *guest* units. Translation to WebGPU happens
// where the scene stream is consumed (browser/web/gxm_scene.js), like the
// sampler and vertex format fields, so no WebGPU enum value is stored in state
// that guest code can observe.
#pragma once

#include <gxm/types.h>
#include <renderer/types.h>

#include <atomic>
#include <cstdint>
#include <vector>

namespace browser {

// Guest blend descriptor, mirroring SceGxmBlendInfo field semantics without the
// bitfield layout (the scene stream carries plain u32 words).
struct WebGPUBlendState {
    uint32_t color_mask; // SceGxmColorMask bits (A=1, R=2, G=4, B=8)
    uint32_t color_func; // SceGxmBlendFunc
    uint32_t alpha_func; // SceGxmBlendFunc
    uint32_t color_src; // SceGxmBlendFactor
    uint32_t color_dst;
    uint32_t alpha_src;
    uint32_t alpha_dst;
};

// The default sceGxmShaderPatcherCreateFragmentProgram documents for a null
// blendInfo (same value SceGxm.cpp hashes into its program cache key): write
// every channel, blending disabled for both color and alpha.
constexpr WebGPUBlendState webgpu_default_blend_state() {
    return { SCE_GXM_COLOR_MASK_ALL, SCE_GXM_BLEND_FUNC_NONE, SCE_GXM_BLEND_FUNC_NONE,
        SCE_GXM_BLEND_FACTOR_ONE, SCE_GXM_BLEND_FACTOR_ZERO,
        SCE_GXM_BLEND_FACTOR_ONE, SCE_GXM_BLEND_FACTOR_ZERO };
}

constexpr WebGPUBlendState webgpu_blend_state_from_guest(const SceGxmBlendInfo *blend) {
    if (!blend)
        return webgpu_default_blend_state();
    return { static_cast<uint32_t>(blend->colorMask), static_cast<uint32_t>(blend->colorFunc),
        static_cast<uint32_t>(blend->alphaFunc), static_cast<uint32_t>(blend->colorSrc),
        static_cast<uint32_t>(blend->colorDst), static_cast<uint32_t>(blend->alphaSrc),
        static_cast<uint32_t>(blend->alphaDst) };
}

// Shapes the WebGPU blend state cannot express, rejected at program creation so
// the guest keeps seeing SCE_GXM_ERROR_DRIVER for state no consumer can render
// (the same fail-closed contract the previous whole-descriptor rejection had).
// WebGPU has no per-channel "blend disabled", so a NONE func is translated as
// ADD by both this consumer and the desktop backends (translate_blend_func).
constexpr bool webgpu_blend_state_supported(const WebGPUBlendState &blend) {
    if (blend.color_mask & ~uint32_t(SCE_GXM_COLOR_MASK_ALL))
        return false;
    for (uint32_t func : { blend.color_func, blend.alpha_func })
        if (func > uint32_t(SCE_GXM_BLEND_FUNC_MAX))
            return false;
    for (uint32_t factor : { blend.color_src, blend.color_dst, blend.alpha_src, blend.alpha_dst })
        if (factor > uint32_t(SCE_GXM_BLEND_FACTOR_DST_ALPHA_SATURATE))
            return false;
    // WebGPU accepts src-alpha-saturated only as the color source factor
    // (GPUBlendComponent validation); desktop maps it to eDstAlpha as a TODO.
    return blend.color_dst != SCE_GXM_BLEND_FACTOR_SRC_ALPHA_SATURATE
        && blend.alpha_src != SCE_GXM_BLEND_FACTOR_SRC_ALPHA_SATURATE
        && blend.alpha_dst != SCE_GXM_BLEND_FACTOR_SRC_ALPHA_SATURATE
        && blend.color_src != SCE_GXM_BLEND_FACTOR_DST_ALPHA_SATURATE
        && blend.color_dst != SCE_GXM_BLEND_FACTOR_DST_ALPHA_SATURATE
        && blend.alpha_src != SCE_GXM_BLEND_FACTOR_DST_ALPHA_SATURATE
        && blend.alpha_dst != SCE_GXM_BLEND_FACTOR_DST_ALPHA_SATURATE;
}

struct WebGPUProgramData : renderer::ShaderProgram {
    std::atomic<uint32_t> refs{1};

    void retain() noexcept { refs.fetch_add(1, std::memory_order_relaxed); }
    void release() noexcept {
        if (refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
            delete this;
    }

    // Translation can happen after the patcher returns guest storage.
    std::vector<uint8_t> gxp_bytes;
    void save_gxp(const SceGxmProgram &gxp) {
        const auto *bytes = reinterpret_cast<const uint8_t *>(&gxp);
        gxp_bytes.assign(bytes, bytes + gxp.size);
    }

    int gpu_program_id = 0;
    uint64_t generation = 0;
};

struct WebGPUVertexProgramData final : WebGPUProgramData {
    shader::usse::AttributeInformationMap attribute_infos;
    static constexpr uint32_t stream_limit = 16u << 20;
    uint32_t max_contiguous_index = UINT32_MAX;
    // GXS2 extends the typed guest formats with both interpretations of UNTYPED.
    static constexpr uint32_t uint32_format = 10, sint32_format = 11;
    struct Attribute {
        uint32_t location, stream, offset, format, components, output_format;
        bool needs_conversion;
        uint32_t slot, converted_stride;

        uint64_t converted_size(uint32_t highest) const {
            return uint64_t(highest) * converted_stride + components * 4;
        }
        void convert(uint8_t *dest, const uint8_t *source, uint32_t stride, uint32_t size) const;
    };
    std::array<Attribute, 16> attributes;
    static constexpr uint32_t max_vertex_buffers = 8;
    uint32_t attribute_count = 0, slot_count = 0;
    uint32_t used_streams = 0, direct_streams = 0;
    struct DirectRange {
        uint32_t begin = UINT32_MAX, end = 0;
        uint32_t width() const { return end - begin; }
    };
    std::array<DirectRange, SCE_GXM_MAX_VERTEX_STREAMS> direct_ranges{};
    std::array<uint32_t, SCE_GXM_MAX_VERTEX_STREAMS> vertex_extent{};
    std::array<SceGxmVertexStream, SCE_GXM_MAX_VERTEX_STREAMS> streams{};
    bool uses_vertex_id = false;
    bool prepare(const SceGxmVertexProgram &vp, const SceGxmProgram &gxp);
};

struct WebGPUFragmentProgramData final : WebGPUProgramData {
    bool reads_color = false, no_effect = false;
    WebGPUBlendState blend = webgpu_default_blend_state();
};

template <typename Base, typename Data>
struct WebGPUProgram final : Base {
    Data *const data = new Data{};
    WebGPUProgram() = default;
    WebGPUProgram(const WebGPUProgram &) = delete;
    ~WebGPUProgram() override { data->release(); }
};

using WebGPUVertexProgram = WebGPUProgram<renderer::VertexProgram, WebGPUVertexProgramData>;
using WebGPUFragmentProgram = WebGPUProgram<renderer::FragmentProgram, WebGPUFragmentProgramData>;

} // namespace browser
