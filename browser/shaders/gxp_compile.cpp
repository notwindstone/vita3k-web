// Production USSE compiler adapter, shared by the native oracle and browser Wasm.
// Trusted GXP only: header checks do not validate every self-relative GXP table.
#include <shader/spirv_recompiler.h>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define EXPORT
#endif

static shader::GeneratedShader result;
static std::string error;
extern "C" {
// Formats is either null (RGBA8), or 32 uint32 values: vertex[16], fragment[16].
// Return 0 on success. Output/error remain owned here until the next compile.
static int compile(const uint8_t *bytes, uint32_t size, const uint32_t *formats, bool require_snapshot) {
    result = {}; error.clear();
    try {
        if (!bytes || size < sizeof(SceGxmProgram) || size > 16*1024*1024)
            throw std::runtime_error("GXP size out of range");
        std::vector<uint64_t> storage((size+7)/8);
        std::memcpy(storage.data(), bytes, size);
        const auto &program = *reinterpret_cast<const SceGxmProgram *>(storage.data());
        if (program.magic != 0x00505847 || program.size != size)
            throw std::runtime_error("GXP header magic/size mismatch");
        FeatureState features{};
        features.sampled_fragcolor = true;
        shader::Hints hints{};
        hints.require_color_snapshot = require_snapshot;
        hints.color_format = SCE_GXM_COLOR_FORMAT_A8B8G8R8;
        for (size_t i = 0; i < SCE_GXM_MAX_TEXTURE_UNITS; ++i) {
            hints.vertex_textures[i] = formats ? static_cast<SceGxmTextureFormat>(formats[i]) : SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR;
            hints.fragment_textures[i] = formats ? static_cast<SceGxmTextureFormat>(formats[SCE_GXM_MAX_TEXTURE_UNITS+i]) : SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR;
        }
        result = shader::convert_gxp(program, "webgpu-runtime", features, shader::Target::SpirVWebGPU, hints);
        if (result.spirv.empty()) throw std::runtime_error("Compiler produced no SPIR-V");
        return 0;
    } catch (const std::exception &e) { error = e.what(); return 1; }
}
EXPORT int gxp_compile(const uint8_t *bytes, uint32_t size, const uint32_t *formats) {
    return compile(bytes, size, formats, false);
}
EXPORT int gxp_compile_snapshot(const uint8_t *bytes, uint32_t size, const uint32_t *formats) {
    return compile(bytes, size, formats, true);
}
EXPORT const uint32_t *gxp_output_data() { return result.spirv.data(); }
EXPORT uint32_t gxp_output_size() { return result.spirv.size()*4; }
EXPORT uint32_t gxp_output_blend_state() { return result.webgpu_blend_state; }
EXPORT const char *gxp_error() { return error.c_str(); }
}
#ifndef __EMSCRIPTEN__
int main(int argc, char **argv) {
    const bool snapshot = argc > 1 && std::strcmp(argv[1], "--snapshot") == 0;
    if (argc != (snapshot ? 4 : 3)) { std::cerr << "usage: gxp_compile [--snapshot] input.gxp output.spv\n"; return 2; }
    if (snapshot) ++argv;
    std::ifstream in(argv[1], std::ios::binary | std::ios::ate);
    if (!in || in.tellg() < 0 || in.tellg() > 16*1024*1024) return 2;
    std::vector<uint8_t> bytes(static_cast<size_t>(in.tellg()));
    in.seekg(0); in.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
    if (!in || compile(bytes.data(), bytes.size(), nullptr, snapshot)) {
        std::cerr << error << '\n'; return 1;
    }
    std::string disassembly;
    shader::spirv_disasm_print(result.spirv, &disassembly);
    std::ofstream(std::string(argv[2])+".txt") << disassembly;
    std::ofstream out(argv[2], std::ios::binary);
    out.write(reinterpret_cast<const char *>(result.spirv.data()), result.spirv.size()*4);
    std::cout << "Translated GXP to " << result.spirv.size() << " SPIR-V words";
    if (snapshot || result.webgpu_blend_state)
        std::cout << " (blendState=0x" << std::hex << result.webgpu_blend_state << ')';
    std::cout << '\n';
    return out ? 0 : 1;
}
#endif
